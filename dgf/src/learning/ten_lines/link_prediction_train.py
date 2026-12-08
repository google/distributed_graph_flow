# Copyright 2022 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The logic to train a link prediction model."""

from collections.abc import Callable, Iterator
import itertools
import os
import time
from typing import Literal

from dgf.src.analyse import print_schema as print_schema_lib
from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.generate import edge_neighbor_generator as edge_neighbor_generator_lib
from dgf.src.io import jax as jax_lib
from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax import flax_train
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.ten_lines import common
from dgf.src.learning.ten_lines import evaluation
from dgf.src.learning.ten_lines import link_prediction_core_model
from dgf.src.learning.ten_lines import link_prediction_dataset
from dgf.src.learning.ten_lines import link_prediction_model
from dgf.src.learning.ten_lines import training
from dgf.src.plot import network as network_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.transform import normalize_text as normalize_text_lib
from dgf.src.util import filesystem as fs
from dgf.src.util import log
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util

from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import jax
import jax.numpy as jnp
import numpy as np
import optax

Batch = link_prediction_core_model.Batch
EdgeBatch = tuple[
    in_memory_graph.InMemoryGraph, jax.Array, jax.Array, jax.Array
]
LinkPredictionModel = link_prediction_model.LinkPredictionModel
ModelData = link_prediction_model.ModelData
TrainingStats = link_prediction_model.TrainingStats
CoreModelConfig = link_prediction_core_model.CoreModelConfig
EncoderConfig = link_prediction_core_model.EncoderConfig
LinkPredictionTask = link_prediction_model.LinkPredictionTask
HParam = link_prediction_model.HParam

# Range of the automatic batch size. See `common.select_batch_size`.
_AUTO_BATCH_SIZE_RANGE = (4, 8)
# Default learning rate divided by the batch size (i.e. 1e-3 for a batch of 8).
_LEARNING_RATE_PER_EXAMPLE = 1e-3 / 8


def _estimate_num_train_seed_edges(
    graph: in_memory_graph.InMemoryGraph,
    valid_graph: in_memory_graph.InMemoryGraph | None,
    target_edgeset: str,
    train_seed_edges: common.SeedNodeIdxs | None,
    validation_ratio: float,
) -> int | None:
  """Estimates the number of training seed edges, or None if unknown."""
  if train_seed_edges is not None:
    return len(train_seed_edges)
  # TODO(gbm): Add support for training on pre-computed graph samples.
  num_edges = graph.edge_sets[target_edgeset].num_edges()
  if num_edges is None or valid_graph is not None:
    return num_edges
  return int(num_edges * (1 - validation_ratio))


def compute_train_and_valid_edge_idxs(
    graph: in_memory_graph.InMemoryGraph,
    valid_graph: in_memory_graph.InMemoryGraph | None,
    hparams: HParam,
    task: LinkPredictionTask,
    validation_ratio: float,
    train_seed_edges: common.SeedNodeIdxs | None,
    valid_seed_edges: common.SeedNodeIdxs | None,
    max_num_valid_examples: int | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Computes the training and validation seed edges indices.

  Logics:
    - If `train_seed_edges` is provided, use it as training seed edges.
    - Else if `valid_seed_edges` is provided, use it as validation seed edges.
    - Else if `validation_ratio` is 0 or `valid_graph` is None, use the full
      dataset for training.
    - Else, split the dataset into training and validation seed edges.

  Args:
    graph: The input graph data structure.
    valid_graph: An optional graph for validation. If None, `graph` is used.
    hparams: Hyperparameters for the model.
    task: The link prediction task configuration.
    validation_ratio: The ratio of edges to use for validation when splitting
      from the training graph.
    train_seed_edges: Optional list of edge indices to use for training.
    valid_seed_edges: Optional list of edge indices to use for validation.
    max_num_valid_examples: Optional maximum number of validation examples to
      generate.

  Returns:
    The effective `train_seed_edges` and `valid_seed_edges` to use for
  training.
  """

  # Number of available edges.
  num_graph_seed_edges = graph.edge_sets[task.target_edgeset].num_edges()
  if valid_graph is None:
    num_valid_graph_seed_edges = num_graph_seed_edges
  else:
    num_valid_graph_seed_edges = valid_graph.edge_sets[
        task.target_edgeset
    ].num_edges()

  assert num_graph_seed_edges is not None
  assert num_valid_graph_seed_edges is not None

  if train_seed_edges is not None:
    # The user provided the seed edges. We directly return them.
    return np.array(train_seed_edges), (
        np.array(valid_seed_edges) if valid_seed_edges is not None else None
    )

  if valid_seed_edges is not None:
    # Validation idxs but not training idxs.
    if valid_graph is None:
      raise ValueError(
          "`valid_seed_edges` can only be specified when `train_seed_edges` is"
          " also specified if not validation graph (valid_graph) is provided."
      )
    return None, np.array(valid_seed_edges)

  # The user did not provide any seed edges.

  if validation_ratio == 0 or valid_graph is not None:
    # Use the full dataset for training.
    log.info(
        "Train model on the full provided graphs. Num training seed edges:"
        " %d. Num validation seed edges: %d",
        num_graph_seed_edges,
        num_valid_graph_seed_edges,
    )
    return None, None

  # The user only provided a train graph (no valid graph) and no seed edges.
  train_seed_edge_idxs, valid_seed_edge_idxs = util.split_train_valid(
      num_graph_seed_edges,
      validation_ratio,
      hparams.random_seed,
      batch_size=hparams.batch_size,
      max_num_valid_examples=max_num_valid_examples,
  )
  log.info(
      "Num. training seed edges: %d, Num. validation seed edges: %d",
      len(train_seed_edge_idxs),
      len(valid_seed_edge_idxs),
  )
  return train_seed_edge_idxs, valid_seed_edge_idxs


def prepare_datasets(
    graph: in_memory_graph.InMemoryGraph,
    valid_graph: in_memory_graph.InMemoryGraph | None,
    schema: schema_lib.GraphSchema,
    hparams: HParam,
    task: LinkPredictionTask,
    verbose: int,
    validation_ratio: float,
    train_seed_edges: common.SeedNodeIdxs | None,
    valid_seed_edges: common.SeedNodeIdxs | None,
    num_valid_steps: int | None,
    cache_valid_dataset: bool,
    batch_size: int,
    cache_normalized_features: bool,
    cache_normalized_features_device: Literal["host", "device"],
    source_sampling_plan: sampling_config_lib.SamplingPlan | None,
    target_sampling_plan: sampling_config_lib.SamplingPlan | None,
    temporal_sampling: bool,
    edgeset_timestamp_features: dict[str, str],
    text_embedder: str | normalize_text_lib.TextEmbedderConfig,
) -> tuple[
    link_prediction_dataset.GNNLinkDatasetPreparator,
    link_prediction_dataset.GNNLinkDatasetPreparator | None,
]:
  """Builds generators of batches of training and validation graph samples."""

  if not cache_valid_dataset or num_valid_steps is None:
    max_num_valid_examples = None
  else:
    max_num_valid_examples = num_valid_steps * batch_size

  train_seed_edge_idxs, valid_seed_edge_idxs = (
      compute_train_and_valid_edge_idxs(
          graph,
          valid_graph,
          hparams=hparams,
          task=task,
          validation_ratio=validation_ratio,
          train_seed_edges=train_seed_edges,
          valid_seed_edges=valid_seed_edges,
          max_num_valid_examples=max_num_valid_examples,
      )
  )

  sampling_config = sampling_config_lib.SimpleSamplingConfig(
      seed_nodeset=schema.edge_sets[task.target_edgeset].source,
      num_hops=hparams.num_sampling_hops,
      hop_width=hparams.sampling_width,
      reverse=True,
      temporal_sampling=temporal_sampling,
      temporal_strategy=sampling_config_lib.TemporalStrategy.AUTO,
  )

  # TODO(gbm): Parametrize.
  if hparams.negative_edges == "random":
    edge_neighbor_generator = (
        edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig()
    )
  elif hparams.negative_edges == "random-walk":
    edge_neighbor_generator = (
        edge_neighbor_generator_lib.RandomWalkEdgeNeighborGeneratorConfig(
            num_walks_per_negative=hparams.random_walk_num_walks_per_negative
        )
    )
  else:
    raise ValueError(f"Unknown negative_edges type: {hparams.negative_edges}")

  # TODO(gbm): Should we allow for the training and validation graphs to be in
  # different format?
  common_kwargs = {
      "schema": schema,
      "sampling_config": sampling_config,
      "source_sampling_plan": source_sampling_plan,
      "target_sampling_plan": target_sampling_plan,
      "batch_size": hparams.batch_size,
      "drop_remainder": True,
      "target_edgeset": task.target_edgeset,
      "verbose_preparation": verbose >= 2,
      "num_negative_nodes": hparams.num_negative_nodes,
      "auto_normalize_config": normalize_lib.AutoNormalizeConfig(
          keep_raw_features=set(),
          ignore_features_without_stats=True,
          timestamp_normalize=temporal_sampling,
          calendar_normalize=True,
          text_embedder=text_embedder,
      ),
      "skip_overflow_padding_error": True,
      "mask_seed_edge": hparams.message_passing_on_target_edgeset,
      "mask_target_edgeset": not hparams.message_passing_on_target_edgeset,
      "edge_neighbor_generator": edge_neighbor_generator,
      "cache_normalized_features": cache_normalized_features,
      "cache_normalized_features_device": cache_normalized_features_device,
      "temporal_sampling": temporal_sampling,
      "edgeset_timestamp_features": edgeset_timestamp_features,
  }

  train_dataset = link_prediction_dataset.GNNLinkDatasetPreparator(
      graph=graph,
      seed_edge_idxs=train_seed_edge_idxs,
      shuffle=True,
      **common_kwargs,
  )
  # Note: This stage computes the feature statistics and the padder.
  train_dataset.prepare()

  valid_dataset = link_prediction_dataset.GNNLinkDatasetPreparator(
      graph=valid_graph if valid_graph is not None else graph,
      seed_edge_idxs=valid_seed_edge_idxs,
      # We shuffle the validation iff. it is not cached.
      shuffle=not cache_valid_dataset,
      **common_kwargs,
  )
  valid_dataset.prepare_from_existing_one(train_dataset)

  common.check_number_of_seeds(
      batch_size=hparams.batch_size,
      num_training=train_dataset.num_edge_in_seed_edgeset(),
      num_validation=valid_dataset.num_edge_in_seed_edgeset(),
      key="edge",
  )

  return train_dataset, valid_dataset


def create_core_model_config(
    hparams: HParam,
    task: LinkPredictionTask,
    schema: schema_lib.GraphSchema,
    max_timeseries_len: int,
) -> CoreModelConfig:
  """Creates the core model architecture from the user inputs.

  Args:
    hparams: Hyperparameters for the model.
    task: The link prediction task.
    schema: The graph schema.
    max_timeseries_len: Maximum sequence length from the sampling plans. The
      encoder config is shared by the source and target towers, so this should
      cover both plans.

  Returns:
    The core model config.
  """
  return CoreModelConfig(
      source_nodeset=schema.edge_sets[task.target_edgeset].source,
      target_nodeset=schema.edge_sets[task.target_edgeset].target,
      encoder_config=EncoderConfig(
          embbed_graph=preprocess.EmbedGraphConfig(
              feature_embedder=preprocess.EmbedFeatureSetConfig(
                  timeseries_encoder=common.build_timeseries_encoder_config(
                      hparams,
                      max_timeseries_len=max_timeseries_len,
                  ),
              )
          ),
          pre_mlp=standard.ingest_feature(
              dims=hparams.node_embedding_dim,
          ),
          graph_conv=common.build_gnn_config(hparams),  # pyrefly: ignore[bad-argument-type]
          post_mlp=standard.identity(),
          num_layers=hparams.num_layers,
          dropout=hparams.dropout,
      ),
  )


def train_link_model(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    target_edgeset: str | None = None,
    *,
    max_training_time_seconds: int | None = None,
    work_dir: str | None = None,
    checkpoint_every_n_minutes: float | None = 10.0,
    verbose: int = 2,
    check_graph: bool = True,
    validation_ratio: float = 0.1,
    train_seed_edges: list[int] | None = None,
    valid_seed_edges: list[int] | None = None,
    num_train_steps: int | None = 10_000,
    num_valid_steps: int | None = 1_000,
    valid_every_n_steps: int = 1000,
    valid_graph: in_memory_graph.InMemoryGraph | None = None,
    num_sampling_hops: int = 2,
    sampling_width: int = 15,
    num_layers: int = 2,
    batch_size: int | None = None,
    node_embedding_dim: int = 128,
    learning_rate: float | None = None,
    cache_valid_dataset: bool = True,
    time_aware: bool = False,
    num_negative_nodes: int = 8,
    message_passing_on_target_edgeset: bool = True,
    negative_edges: Literal["random", "random-walk"] = "random",
    random_walk_num_walks_per_negative: int = 10,
    diagnostic_dir: str | None = None,
    message_aggregation: hetero_gnn.MessageAggregation | str | None = None,
    experimental_preprocess_core_model_config: (
        Callable[[CoreModelConfig], CoreModelConfig] | None
    ) = None,
    cache_normalized_features: bool = False,
    cache_normalized_features_device: Literal["host", "device"] = "device",
    export_metrics_to_xm: bool = False,
    architecture: common.Architecture | str = common.DEFAULT_ARCHITECTURE,
    timeseries_encoder: common.TimeseriesEncoder | str = (
        common.DEFAULT_TIMESERIES_ENCODER
    ),
    timeseries_embedding_dim: int = 64,
    source_sampling_plan: common.SamplingPlanOrConfig | None = None,
    target_sampling_plan: common.SamplingPlanOrConfig | None = None,
    early_stopping: bool | int = True,
    fast_compile: bool = False,
    random_seed: int = 42,
    text_embedder: (
        str | normalize_text_lib.TextEmbedderConfig
    ) = "nnlm-en-dim128",
) -> LinkPredictionModel:
  """Trains a supervised Graph Neural Network model for edge prediction.

  Usage example:

    ```python
    model = dgf.learning.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="cites",
    )
    ```

  The model is trained to predict the existence probability of an edge.

  Args:
    graph: The input graph data structure. Training training data, as well as
      the validation data if `valid_graph` is not specified.
    schema: The schema of the graph.
    target_edgeset: The name of the edgeset to predict. If not specified,
      inferred if only one exists. The model is trained as a recommender system
      where the target edgset contains edges from queries to documents.
    max_training_time_seconds: Maximum training time in seconds. If not
      provided, does not limit training time.
    work_dir: Working directory to store checkpoints.
    checkpoint_every_n_minutes: Interval, in minutes, between periodic
      checkpoints when `work_dir` is set. Periodic checkpoints are written
      asynchronously and skipped if the previous one is still being written. If
      None, only the final checkpoint is written at the end of training. Ignored
      if `work_dir` is not set.
    verbose: Verbosity level. From 0 (no logs) to 2 (lots of logs).
    check_graph: If True (default), validates the input graph and
      the validation graph, if any, against the schema before training.
    validation_ratio: Ratio of edges to use for validation. Only used if the
      "valid_graph" and "valid_seed_edges" arguments are not provided.
    train_seed_edges: List of edge indices to use for training. If not provided,
      uses all the edges (modulo the extraction of validation edges).
    valid_seed_edges: List of edge indices to use for validation.
    num_train_steps: Number of training steps.
    num_valid_steps: Optional. Maximum number of validation steps. If validation
      caching is enabled (cache_valid_dataset=True), the same validation batch
      will be used each time. Otherwise, the validation batch will be sampled
      without replacement for each validation.
    valid_every_n_steps: Validate every n steps.
    valid_graph: An optional graph for validation. If None, `graph` is used.
    num_sampling_hops: Number of sampling hops.
    sampling_width: Sampling width.
    num_layers: Number of GNN layers.
    batch_size: Batch size. If None, it is selected automatically: 8, or 4 for
      small training sets (see `common.select_batch_size`). Note: This is
      different from the node prediction models.
    node_embedding_dim: Node embedding dimension.
    learning_rate: Learning rate. If None, it scales linearly with the batch
      size (1e-3 for a batch size of 8).
    cache_valid_dataset: If True, the validation dataset is cached in memory.
    time_aware: Enables temporal-aware training. If `False` (default), no
      temporal sampling is applied. If `True`, timestamp features are inferred
      from the schema (via features marked as creation timestamps).
    num_negative_nodes: Number of negative target nodes to sample for each edge.
    message_passing_on_target_edgeset: If True, message passing is allowed to
      use edges from the `target_edgeset`. Otherwise, these edges are excluded
      from the GNN message passing. Note: If
      `message_passing_on_target_edgeset=true` the seed edge used to generate
      positive samples is still masked.
    negative_edges: The strategy to use for sampling negative edges. Can be
      "random" or "random-walk".
    random_walk_num_walks_per_negative: Number of random walks to perform per
      negative sample when `negative_edges` is "random-walk".
    diagnostic_dir: If provided, creates this directory and export to it
      artefacts that can be useful to understand and debug the model training.
    message_aggregation: How the messages received by a node are aggregated.
      One of hetero_gnn.MessageAggregation, its string value ("sum", "mean",
      "mean|sum", "mean|std|count", or "symmetric"), or None to use the
      architecture default.
    experimental_preprocess_core_model_config: An optional function to
      preprocess the `CoreModelConfig` before it is used to create the core
      model.
    cache_normalized_features: If True, pre-compute the normalized features
      during the preparation stage instead of computing them on the fly in the
      generator. This option can speed up data generation/training but increases
      memory consumption.
    cache_normalized_features_device: Specifies the device ("host" for RAM or
      "device" for GPU/TPU) to store the cached normalized features. Caching
      features on the same device used for training reduces host-device
      communication, potentially speeding up training, but increases memory
      consumption on the device.
    export_metrics_to_xm: If True, export training and validation metrics to
      XManager.
    architecture: The architecture of the GNN model. Either an `Architecture`
      value or its name as a string (e.g. "hmpnn", "hgat", "graphsage", "gcn").
    timeseries_encoder: The encoder used to turn the timeseries features of a
      node into a fixed sized embedding. Either a `TimeseriesEncoder` value or
      its name as a string (e.g. "cnn", "transformer").
    timeseries_embedding_dim: The dimension of the embedding computed by
      `timeseries_encoder` for each timeseries feature group of a node.
    source_sampling_plan: An advanced option to provide a custom plan for the
      sampler of the source node, as a `SamplingPlan` or a
      `SimpleSamplingConfig`. When you use this option, the sampler ignores
      standard graph sampling arguments and validation checks e.g.,
      num_sampling_hops, sampling_width.
    target_sampling_plan: An advanced option to provide a custom plan for the
      sampler of the target node, as a `SamplingPlan` or a
      `SimpleSamplingConfig`. When you use this option, the sampler ignores
      standard graph sampling arguments and validation checks e.g.,
      num_sampling_hops, sampling_width.
    early_stopping: If True, use early stopping with default parameters
      (patience=5). If an integer, use early stopping with the given patience.
      If False, do not use early stopping.
    fast_compile: If True, optimizes compilation speed at the expense of slight
      runtime execution speed. Useful for fast iteration, interactive debugging,
      and unit tests. Specifically, this disables expensive XLA GEMM autotuning
      (--xla_gpu_autotune_level=0).
    random_seed: Seed of the random split between the training and validation
      sets, of the initialization of the model weights, and of the random
      operations of the model (e.g. dropout). Must be an integer in
      [0, 2**63). The sampling of the graph is not seeded: two trainings with
      the same seed can give slightly different models.
    text_embedder: Pre-trained frozen text embedding model used to normalize
      `TEXT` features. Can be a built-in name (e.g. `"nnlm-en-dim128"`), a model
      handle/path, or a `TextEmbedderConfig`.

  Returns:
    A LinkPredictionModel instance.
  """

  # TODO(gbm): Add support for decomposable and non-decomposable decoders.
  # TODO(gbm): Add support for other type of graph inputs.

  with log.capture_logs() as captured_logs:

    common.check_random_seed(random_seed)

    if fast_compile:
      common.enable_fast_compile()

    architecture = common.parse_architecture(architecture)
    timeseries_encoder = common.parse_timeseries_encoder(timeseries_encoder)
    begin_train_time = time.time()

    if diagnostic_dir is not None:
      fs.makedirs(diagnostic_dir)

    common.log_jax_backend(verbose)

    if target_edgeset is None:
      if len(schema.edge_sets) == 1:
        target_edgeset = list(schema.edge_sets.keys())[0]
      else:
        raise ValueError(
            "`target_edgeset` must be specified when the schema contains more"
            " than one edgeset."
        )

    sampling_schema = link_prediction_dataset.sampling_schema(
        schema,
        target_edgeset,
        mask_target_edgeset=not message_passing_on_target_edgeset,
    )
    source_sampling_plan = common.resolve_sampling_plan(
        source_sampling_plan, sampling_schema
    )
    target_sampling_plan = common.resolve_sampling_plan(
        target_sampling_plan, sampling_schema
    )

    if time_aware:
      nodeset_ts_features = temporal_util.nodeset_timestamp_features(schema)
      edgeset_ts_features = temporal_util.edgeset_timestamp_features(schema)
      if target_edgeset not in edgeset_ts_features:
        raise ValueError(
            f"The target edgeset '{target_edgeset}' must have a creation time"
            " feature. Set is_creation_time=True on the creation time feature"
            f" (e.g. `schema.edge_sets['{target_edgeset}'].features[<creation"
            " time feature>].is_creation_time = True`)."
        )
    else:
      nodeset_ts_features = {}
      edgeset_ts_features = {}

    if verbose >= 2:
      log.info(
          "Graph input schema:\n%s",
          print_schema_lib.print_schema(
              schema, return_output=True, header=False
          ),
      )
    if check_graph:
      with util.print_timer("Validating graph", verbose >= 1):
        in_memory_graph_validate_lib.validate_graph(
            graph, schema, raise_on_warning=False
        )
        if valid_graph is not None:
          in_memory_graph_validate_lib.validate_graph(
              valid_graph, schema, raise_on_warning=False
          )

    batch_size, learning_rate = common.resolve_batch_size_and_learning_rate(
        batch_size,
        learning_rate,
        num_train_examples=_estimate_num_train_seed_edges(
            graph,
            valid_graph,
            target_edgeset,
            train_seed_edges,
            validation_ratio,
        ),
        num_train_steps=num_train_steps,
        batch_size_range=_AUTO_BATCH_SIZE_RANGE,
        learning_rate_per_example=_LEARNING_RATE_PER_EXAMPLE,
    )

    # TODO(gbm): Parametrize.
    hparams = HParam(
        random_seed=random_seed,
        max_training_time_seconds=max_training_time_seconds,
        num_train_steps=num_train_steps,
        num_sampling_hops=num_sampling_hops,
        sampling_width=sampling_width,
        batch_size=batch_size,
        node_embedding_dim=node_embedding_dim,
        learning_rate=learning_rate,
        num_layers=num_layers,
        num_negative_nodes=num_negative_nodes,
        message_passing_on_target_edgeset=message_passing_on_target_edgeset,
        negative_edges=negative_edges,
        random_walk_num_walks_per_negative=random_walk_num_walks_per_negative,
        message_aggregation=common.resolve_message_aggregation(
            architecture, message_aggregation
        ),
        architecture=architecture,
        timeseries_encoder=timeseries_encoder,
        timeseries_embedding_dim=timeseries_embedding_dim,
        early_stopping=early_stopping_monitor.normalize_early_stopping_config(
            early_stopping
        ),
    )

    task = LinkPredictionTask(target_edgeset=target_edgeset)

    with util.print_timer("Preparing dataset", verbose >= 1):
      train_dataset, valid_dataset = prepare_datasets(
          graph=graph,
          valid_graph=valid_graph,
          schema=schema,
          hparams=hparams,
          task=task,
          verbose=verbose,
          validation_ratio=validation_ratio,
          train_seed_edges=train_seed_edges,
          valid_seed_edges=valid_seed_edges,
          num_valid_steps=num_valid_steps,
          batch_size=batch_size,
          cache_valid_dataset=cache_valid_dataset,
          cache_normalized_features=cache_normalized_features,
          cache_normalized_features_device=cache_normalized_features_device,
          source_sampling_plan=source_sampling_plan,
          target_sampling_plan=target_sampling_plan,
          temporal_sampling=time_aware,
          edgeset_timestamp_features=edgeset_ts_features,
          text_embedder=text_embedder,
      )
    source_normalized_schema = (
        train_dataset.get_live().source_normalizer.output_schema()
    )
    target_normalized_schema = (
        train_dataset.get_live().target_normalizer.output_schema()
    )

    if verbose >= 2:
      # TODO(gbm): Also print the edge sets normalizer when available.
      log.info(
          "Source normalizer:\n%s",
          train_dataset.get_live().source_normalizer.config.nice_print(
              return_output=True
          ),
      )
      log.info(
          "Target normalizer:\n%s",
          train_dataset.get_live().target_normalizer.config.nice_print(
              return_output=True
          ),
      )
      log.info(
          "Source normalized graph schema:\n%s",
          print_schema_lib.print_schema(
              source_normalized_schema, return_output=True, header=False
          ),
      )
      log.info(
          "Target normalized graph schema:\n%s",
          print_schema_lib.print_schema(
              target_normalized_schema, return_output=True, header=False
          ),
      )

    opt = training.build_optimizer(hparams, num_train_steps)

    train_live = train_dataset.get_live()
    core_model_config = create_core_model_config(
        hparams,
        task,
        schema,
        max_timeseries_len=max(
            train_live.source_sampling_plan.max_timeseries_len,
            train_live.target_sampling_plan.max_timeseries_len,
        ),
    )
    if experimental_preprocess_core_model_config is not None:
      core_model_config = experimental_preprocess_core_model_config(
          core_model_config
      )
    core_model = core_model_config.make(
        source_schema=source_normalized_schema,
        target_schema=target_normalized_schema,
    )

    source_nodeset = schema.edge_sets[task.target_edgeset].source
    target_nodeset = schema.edge_sets[task.target_edgeset].target

    def jax_sample_to_batch(
        batch: link_prediction_dataset.GNNLinkDatasetPreparatorJaxSample,
    ) -> Batch:
      return Batch(
          positive_source_graph=batch.positive_source_graph,
          positive_target_graph=batch.positive_target_graph,
          negative_target_graph=batch.negative_target_graph,
          positive_source_offset=batch.positive_source_offsets[source_nodeset][
              :-1
          ],
          positive_target_offset=batch.positive_target_offsets[target_nodeset][
              :-1
          ],
          negative_target_offset=batch.negative_target_offsets[target_nodeset][
              :-1
          ],
      )

    def compute_loss(
        output: tuple[jax.Array, jax.Array], batch: Batch
    ) -> tuple[jax.Array, dict[str, jax.Array | np.ndarray]]:
      del batch  # Unused.
      pos_logits, neg_logits = output

      # Ranking metrics
      neg_logits_reshaped = neg_logits.reshape(pos_logits.shape[0], -1)  # pyrefly: ignore[missing-attribute]
      num_positives = neg_logits_reshaped.shape[0]
      num_negatives = neg_logits_reshaped.shape[1]

      # Binary classification loss.
      loss = (
          jnp.mean(
              optax.sigmoid_binary_cross_entropy(
                  pos_logits, jnp.ones_like(pos_logits)
              )
          )
          / num_positives
          + jnp.mean(
              optax.sigmoid_binary_cross_entropy(
                  neg_logits, jnp.zeros_like(neg_logits)  # pyrefly: ignore[bad-argument-type]
              )
          )
          / num_negatives
      )

      # Ranking metrics
      ranking_metrics = evaluation.compute_ranking_metrics(pos_logits, neg_logits)  # pyrefly: ignore[bad-argument-type]
      return loss, ranking_metrics

    train_step = training.build_train_step(core_model, opt, compute_loss)

    def infinite_train_iterator() -> Iterator[Batch]:
      num_diagnostic_plots = 0
      while True:
        for batch in train_dataset.generate_jax():

          if diagnostic_dir is not None and num_diagnostic_plots < 5:
            _diagnose_train_batch(
                batch,
                diagnostic_dir,
                source_normalized_schema,
                target_normalized_schema,
                num_diagnostic_plots,
            )
            num_diagnostic_plots += 1

          yield jax_sample_to_batch(batch)

    train_kwargs = {}
    if valid_dataset is not None:
      common.warn_if_no_validation(num_train_steps, valid_every_n_steps)

      def valid_dataset_iterator_fn() -> Iterator[Batch]:

        valid_generator = valid_dataset.generate_jax()
        if num_valid_steps is not None:
          valid_generator = itertools.islice(valid_generator, num_valid_steps)
        for batch in valid_generator:
          yield jax_sample_to_batch(batch)

      if cache_valid_dataset:
        valid_dataset_iterator_fn = training.cache_valid_dataset(
            valid_dataset_iterator_fn,
            num_examples=valid_dataset.num_edge_in_seed_edgeset(),
            batch_size=valid_dataset.batch_size,
            drop_remainder=valid_dataset.drop_remainder,
            num_valid_steps=num_valid_steps,
            verbose=verbose,
        )

      train_kwargs["valid_dataset_iterator_fn"] = valid_dataset_iterator_fn
      train_kwargs["valid_step"] = training.build_valid_step(
          core_model, compute_loss
      )

    with (
        util.print_timer("Training model", verbose >= 1),
        common.recommend_smaller_batch_size_on_oom(hparams.batch_size),
    ):
      checkpoint_dir = (
          os.path.join(work_dir, "checkpoint") if work_dir else None
      )
      train_results = flax_train.train(
          model=core_model,
          opt=opt,
          train_step=train_step,
          dataset_iterator=infinite_train_iterator(),
          num_train_steps=num_train_steps,  # pyrefly: ignore[bad-argument-type]
          rng_key=jax.random.PRNGKey(hparams.random_seed),
          working_path=checkpoint_dir,
          checkpoint_every_n_minutes=checkpoint_every_n_minutes,
          disable_progress_bar=verbose == 0,
          display_model_structure=verbose >= 3,
          train_log_every_n_steps=100,
          valid_every_n_steps=valid_every_n_steps,
          print_logs=verbose >= 2,
          max_training_time_seconds=max_training_time_seconds,
          export_metrics_to_xm=export_metrics_to_xm,
          early_stopping=hparams.early_stopping,
          **train_kwargs,
      )

    end_train_time = time.time()
    train_duration = end_train_time - begin_train_time

    model = LinkPredictionModel(
        data=ModelData(
            model_params=train_results.model_params,
            core_model_config=core_model_config,
            task=task,
            hparams=hparams,
            schema=schema,
            source_normalizer_config=train_dataset.get_live().source_normalizer.config,
            target_normalizer_config=train_dataset.get_live().target_normalizer.config,
            positive_source_padding=train_dataset.get_live().positive_source_padding,
            positive_target_padding=train_dataset.get_live().positive_target_padding,
            negative_target_padding=train_dataset.get_live().negative_target_padding,
            source_feature_stats=train_dataset.get_live().source_feature_stats,
            target_feature_stats=train_dataset.get_live().target_feature_stats,
            source_sampling_plan=train_dataset.get_live().source_sampling_plan,
            target_sampling_plan=train_dataset.get_live().target_sampling_plan,
            temporal_sampling=time_aware,
            nodeset_timestamp_features=nodeset_ts_features,
            edgeset_timestamp_features=edgeset_ts_features,
            training_stats=TrainingStats(
                num_train_seed_edges=train_dataset.num_edge_in_seed_edgeset(),
                num_valid_seed_edges=valid_dataset.num_edge_in_seed_edgeset()
                if valid_dataset is not None
                else None,
                train_duration_seconds=train_duration,
            ),
        )
    )
    model.metadata.trainig_logs = common.TrainingLogs(
        train=train_results.train_logs,
        valid=train_results.valid_logs,
        num_train_step=train_results.num_train_step,
        stop_reason=train_results.stop_reason,
    )
    common.warn_if_not_converged(model.metadata.trainig_logs, hparams)

  model.metadata.captured_logs = captured_logs
  return model


def _diagnose_train_batch(
    batch: link_prediction_dataset.GNNLinkDatasetPreparatorJaxSample,
    diagnostic_dir: str,
    source_normalized_schema: schema_lib.GraphSchema,
    target_normalized_schema: schema_lib.GraphSchema,
    batch_idx: int,
):
  """Exports diagnostic information about a training batch."""

  def render_graph_diagnostic(
      graph: jax_in_memory_graph.JaxInMemoryGraph,
      offsets: dict[str, jax.Array],
      schema: schema_lib.GraphSchema,
      name: str,
  ):
    graph_np = jax_lib.jax_graph_to_graph(graph)
    offsets_np = {k: np.asarray(v) for k, v in offsets.items()}
    graph = merge_lib.remove_padding_sentinels(graph_np, schema, offsets_np)  # pyrefly: ignore[bad-assignment]
    network_lib.plot_graph(graph, schema).render(  # pyrefly: ignore[bad-argument-type]
        os.path.join(
            diagnostic_dir,
            f"{name}_{batch_idx}",
        ),
        format="png",
        cleanup=True,
    )

  render_graph_diagnostic(
      batch.positive_source_graph,
      batch.positive_source_offsets,
      source_normalized_schema,
      "positive_source_graph",
  )
  render_graph_diagnostic(
      batch.positive_target_graph,
      batch.positive_target_offsets,
      target_normalized_schema,
      "positive_target_graph",
  )
  render_graph_diagnostic(
      batch.negative_target_graph,
      batch.negative_target_offsets,
      target_normalized_schema,
      "negative_target_graph",
  )


common.register_model(LinkPredictionModel, ModelData)

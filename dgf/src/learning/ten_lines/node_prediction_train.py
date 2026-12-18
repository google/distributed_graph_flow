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

"""The logic to train a node prediction model.

Takes a training dataset and return a model (node_prediction_model).
"""

from collections.abc import Callable, Sequence
import dataclasses
import itertools
import os
import textwrap
import time
from typing import Literal
from dgf.src.analyse import print_schema as print_schema_lib
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.io import jax as jax_lib
from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax import flax_train
from dgf.src.learning.jax.layers import classification as classification_lib
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import regression as regression_lib
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.ten_lines import common
from dgf.src.learning.ten_lines import dataset
from dgf.src.learning.ten_lines import node_prediction_core_model
from dgf.src.learning.ten_lines import node_prediction_dataset
from dgf.src.learning.ten_lines import node_prediction_model
from dgf.src.learning.ten_lines import training
from dgf.src.plot import network as network_lib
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

Batch = node_prediction_core_model.Batch
HParam = node_prediction_model.HParam
NodePredictionTask = node_prediction_model.NodePredictionTask
NodePredictionModel = node_prediction_model.NodePredictionModel
ModelData = node_prediction_model.ModelData
TrainingStats = node_prediction_model.TrainingStats
CoreModelConfig = node_prediction_core_model.CoreModelConfig


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentalTrainNodeModel:
  """Experimental hooks for train_node_model.

  Attributes:
    preprocess_core_model_config: Optional callable to modify the core model
      config before model instantiation.
    preprocess_train_graph: Optional callable applied to each training graph
      sample before merging and normalization (for example, data augmentation).
    preprocess_train_merged_graph: Optional callable applied to each merged
      batch of training graph samples before normalization. It receives the
      merged graph and the node offsets of its graph samples. Unlike
      preprocess_train_graph, it keeps the fast C++ reading and merging of the
      graph samples. During the training, the batches are already padded: The
      callable should keep the number of nodes and edges of each set (for
      example, by moving the removed edges to the padding nodes). It is also
      applied, on batches without padding, to compute the feature statistics.
    preprocess_serialized_examples: Optional callable applied to each batch of
      serialized tf.train.Example bytes before parsing (for PATH_TF_SAMPLE_*
      formats). It can be called from several threads at the same time, so it
      should be thread-safe.
  """

  preprocess_core_model_config: (
      Callable[[CoreModelConfig], CoreModelConfig] | None
  ) = None
  preprocess_train_graph: (
      Callable[[in_memory_graph.InMemoryGraph], in_memory_graph.InMemoryGraph]
      | None
  ) = None
  preprocess_train_merged_graph: (
      Callable[
          [in_memory_graph.InMemoryGraph, dict[str, np.ndarray]],
          in_memory_graph.InMemoryGraph,
      ]
      | None
  ) = None
  preprocess_serialized_examples: (
      Callable[[Sequence[bytes]], Sequence[bytes]] | None
  ) = None


# Range of the automatic batch size. See common.select_batch_size.
_AUTO_BATCH_SIZE_RANGE = (64, 128)
# Default learning rate divided by the batch size (i.e. 4e-3 for a batch of 128).
_LEARNING_RATE_PER_EXAMPLE = 4e-3 / 128


def _select_node_num_train_steps(
    num_train_examples: int | None, batch_size: int
) -> int:
  """Returns an epoch-proportional training step budget.

  Targets 60 epochs clamped to [2000, 20000] steps so small graphs stop before
  heavy overfitting while large graphs stay within a bounded compute budget.
  """
  if num_train_examples is None:
    return 20_000
  steps_per_epoch = max(1, num_train_examples // max(1, batch_size))
  return max(2_000, min(20_000, 60 * steps_per_epoch))


def _select_node_valid_every_n_steps(
    num_train_examples: int | None,
    batch_size: int,
    num_train_steps: int | None,
) -> int:
  """Returns a validation interval aligned with approximately two epochs.

  Validates every ~2 epochs rounded to 50 and clamped to [50, 2000] (and at most
  a quarter of num_train_steps) so early stopping reacts promptly without
  validation dominating training time.
  """
  if num_train_examples is None:
    base_interval = 1_000
  else:
    two_epochs = max(1, (2 * num_train_examples) // max(1, batch_size))
    rounded = max(50, ((two_epochs + 25) // 50) * 50)
    base_interval = min(2_000, rounded)
  if num_train_steps is not None:
    return min(base_interval, max(1, num_train_steps // 4))
  return base_interval


def _select_node_dropout(
    num_train_examples: int | None, *, has_edges: bool
) -> float:
  """Returns a dataset-size-aware default dropout rate.

  Uses heavier dropout on small graphs where GNN message passing overfits
  quickly, and lighter dropout on larger graphs or zero-edge tabular inputs.
  """
  if not has_edges:
    # Zero-edge tabular MLPs do not aggregate neighbors and need light dropout.
    return 0.1
  if num_train_examples is None:
    return 0.2
  if num_train_examples < 10_000:
    return 0.25
  if num_train_examples < 100_000:
    return 0.2
  return 0.1


def create_core_model_config(
    hparams: HParam,
    task: NodePredictionTask,
    label_spec: schema_lib.FeatureSchema,
    max_timeseries_len: int,
    label_stats: statistics_lib.FeatureStatistics | None,
    *,
    schema: schema_lib.GraphSchema,
    jumping_knowledge: bool,
    include_node_degrees: bool,
) -> CoreModelConfig:
  """Creates the FLAX core model config from the hyper-parameters.

  This function is intended to be used during training. The resulting
  CoreModelConfig is serialized with the model, so this function is not called
  when the model is reconstructed (e.g., after deserialization).

  Args:
    hparams: Hyperparameters for the model.
    task: The node prediction task.
    label_spec: The schema of the label feature.
    max_timeseries_len: Maximum sequence length from the sampling plan.
    label_stats: For regression tasks, the statistics of the label used to
      standardize it. If None, the label is not standardized.
    schema: Input-feature schema used to enable vector embedding normalization.
    jumping_knowledge: Whether to concatenate seed embeddings across ego and
      message-passing layers before post_mlp.
    include_node_degrees: Whether to append per-relation log1p node degree
      features in EmbedGraph.

  Returns:
    The core model config.
  """

  if task.task_type == node_prediction_model.TaskType.NODE_CLASSIFICATION:
    head = classification_lib.ClassificationHeadConfig(
        num_classes=label_spec.num_categorical_values,  # pyrefly: ignore[bad-argument-type]
    )
  elif task.task_type == node_prediction_model.TaskType.NODE_REGRESSION:
    label_mean, label_std = 0.0, 1.0
    if label_stats is not None:
      # Trim the extreme tail quantiles so outliers do not distort the scaling.
      # With few quantiles, this would remove most of the distribution. Note:
      # The number of quantiles is generally 100.
      quantiles = np.asarray(label_stats.quantiles)
      trimmed = quantiles[2:-2] if len(quantiles) > 20 else quantiles
      label_mean = float(np.mean(trimmed))
      label_std = float(np.std(trimmed)) or 1.0
    head = regression_lib.RegressionHeadConfig(
        num_outputs=label_spec.static_size(),
        label_mean=label_mean,
        label_std=label_std,
    )
  else:
    raise ValueError(f"Unsupported task type: {task.task_type}")

  normalize_embeddings = common.should_normalize_vector_embeddings(schema)
  is_tabular_mlp = hparams.num_layers == 0
  if is_tabular_mlp:
    post_mlp = standard.identity()
  else:
    post_mlp = standard.residual_ingest_feature(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
        num_blocks=1,
    )
  pbld = preprocess.PBLDConfig() if hparams.pbld else None
  return CoreModelConfig(
      embbed_graph=preprocess.EmbedGraphConfig(
          feature_embedder=preprocess.EmbedFeatureSetConfig(
              timeseries_encoder=common.build_timeseries_encoder_config(
                  hparams,
                  max_timeseries_len=max_timeseries_len,
              ),
              normalize_embeddings=normalize_embeddings,
              pbld=pbld,
          ),
          include_node_degrees=include_node_degrees,
      ),
      pre_mlp=standard.residual_ingest_feature(
          dims=hparams.node_embedding_dim,
          dropout_rate=hparams.dropout,
          num_blocks=2 if is_tabular_mlp else 0,
      ),
      graph_conv=common.build_gnn_config(hparams),
      post_mlp=post_mlp,
      head=head,
      target_nodeset=task.target_nodeset,
      num_layers=hparams.num_layers,
      dropout=hparams.dropout,
      jumping_knowledge=jumping_knowledge and hparams.num_layers > 0,
  )


def infer_task_type(
    schema: schema_lib.GraphSchema,
    target_nodeset: str,
    target_column: str,
) -> node_prediction_model.TaskType:
  """Infers the task type from the schema and the target column."""

  nodeset_schema = schema.node_sets[target_nodeset]
  feature_schema = nodeset_schema.features[target_column]
  if feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
    if not (
        feature_schema.format.is_integer()
        or feature_schema.format == schema_lib.FeatureFormat.BYTES
    ):
      raise ValueError(
          f"Categorical feature '{target_column}' in nodeset"
          f" '{target_nodeset}' must have an integer or bytes format, but"
          f" found {feature_schema.format.name}."
      )
    return node_prediction_model.TaskType.NODE_CLASSIFICATION
  elif feature_schema.semantic == schema_lib.FeatureSemantic.NUMERICAL:
    if not feature_schema.format.is_numerical():
      raise ValueError(
          f"Numerical feature '{target_column}' in nodeset"
          f" '{target_nodeset}' must have a float or integer format, but"
          f" found {feature_schema.format.name}."
      )
    return node_prediction_model.TaskType.NODE_REGRESSION
  else:
    raise ValueError(
        f"Cannot infer task type for column '{target_column}' in nodeset"
        f" '{target_nodeset}' with semantic {feature_schema.semantic}. "
        "Please specify the task type explicitly or use CATEGORICAL or "
        "NUMERICAL semantic."
    )


def train_node_model(
    graph: common.Graph,
    schema: schema_lib.GraphSchema,
    target_column: str,
    *,
    target_nodeset: str | None = None,
    max_training_time_seconds: int | None = None,
    work_dir: str | None = None,
    checkpoint_every_n_minutes: float | None = 10.0,
    verbose: int = 2,
    check_graph: bool = True,
    validation_ratio: float = 0.1,
    train_seed_nodes: common.SeedNodeIdxs | None = None,
    valid_seed_nodes: common.SeedNodeIdxs | None = None,
    num_train_steps: int | None = None,
    num_valid_steps: int | None = 128,
    valid_every_n_steps: int | None = None,
    graph_format: dataset.GraphFormat | str = dataset.GraphFormat.AUTO,
    valid_graph: common.Graph | None = None,
    num_sampling_hops: int | None = None,
    sampling_width: int = 15,
    num_layers: int | None = None,
    batch_size: int | None = None,
    node_embedding_dim: int = 128,
    learning_rate: float | None = None,
    dropout: float | None = None,
    weight_decay: float = 1e-4,
    warmup_steps: int | None = None,
    gradient_clip_norm: float | None = 1.0,
    cache_valid_dataset: bool = True,
    time_aware: bool = False,
    message_aggregation: hetero_gnn.MessageAggregation | str | None = None,
    jumping_knowledge: bool = True,
    include_node_degrees: bool | None = None,
    pbld: bool = True,
    experimental: ExperimentalTrainNodeModel | None = None,
    experimental_preprocess_core_model_config: (
        Callable[[CoreModelConfig], CoreModelConfig] | None
    ) = None,
    cache_normalized_features: bool = False,
    cache_normalized_features_device: Literal["host", "device"] = "device",
    export_metrics_to_xm: bool = False,
    monitoring_port: int | None = None,
    architecture: common.Architecture | str = (
        common.DEFAULT_NODE_PREDICTION_ARCHITECTURE
    ),
    timeseries_encoder: common.TimeseriesEncoder | str = (
        common.DEFAULT_TIMESERIES_ENCODER
    ),
    timeseries_embedding_dim: int = 64,
    sampling_plan: common.SamplingPlanOrConfig | None = None,
    diagnostic_dir: str | None = None,
    early_stopping: bool | int = True,
    evaluate_final_model: bool = True,
    padding_margin: float = 0.1,
    fast_compile: bool = False,
    random_seed: int = 42,
    text_embedder: (
        str | normalize_text_lib.TextEmbedderConfig
    ) = "nnlm-en-dim128",
) -> NodePredictionModel:
  """Trains a supervised Graph Neural Network model for node-level prediction.

  This function trains a GNN to predict a specific target column within a
  designated nodeset of the provided graph.

  Args:
    graph: The input graph data structure.
    schema: The schema of the graph.
    target_column: The name of the node feature column to be predicted.
    target_nodeset: The name of the nodeset containing the target nodes. If not
      provided, it's inferred if there is only one nodeset.
    max_training_time_seconds: Optional. The maximum duration for training in
      seconds. If None, training runs until convergence or default limits.
    work_dir: Optional. Directory to store model checkpoints. If not provided,
      the training is not checkpointed.
    checkpoint_every_n_minutes: Interval, in minutes, between periodic
      checkpoints when `work_dir` is set. Periodic checkpoints are written
      asynchronously and skipped if the previous one is still being written. If
      None, only the final checkpoint is written at the end of training. Ignored
      if `work_dir` is not set.
    verbose: The verbosity level. Higher values provide more output.
    check_graph: If True (default), validates the input graph and the validation
      graph, if any, against the schema before training.
    validation_ratio: Ratio of the training dataset used to create the
      validation dataset in case no validation dataset is manually provided
      e.g., train_seed_nodes and valid_seed_nodes are provided. If `time_aware`
      is True, the split is temporal (past nodes for training, future nodes for
      validation) instead of random. If set to 0, the entire dataset is used for
      training, and the tree is not pruned.
    train_seed_nodes: Optional. A np.ndarray or list of integer indices
      specifying the subset of nodes within the `target_nodeset` to be used for
      training. If None, the training nodes are determined based on
      `validation_ratio` and `valid_nodes`.
    valid_seed_nodes: Optional. A np.ndarray or list of integer indices
      specifying the subset of nodes within the `target_nodeset` to be used for
      validation. If None, the validation set is determined based on
      `validation_ratio` and `train_nodes`. If both `train_nodes` and
      `valid_nodes` are None, the data is split according to `validation_ratio`.
    num_train_steps: Optional. The number of training steps to perform. If None,
      scaled to approximately 60 epochs and clamped to [2000, 20000].
    num_valid_steps: Optional. Maximum number of validation steps. If validation
      caching is enabled (cache_valid_dataset=True), the same validation batch
      will be used each time. Otherwise, the validation batch will be sampled
      without replacement for each validation.
    valid_every_n_steps: The number of training steps between each validation.
      If None, aligned with approximately two training epochs and clamped to
      [50, 2000] (or 1000 when the training set size is unknown, e.g. for
      pre-sampled graphs).
    graph_format: Optional. The format of the input graph. If set to AUTO, the
      format is inferred automatically.
    valid_graph: Optional. The graph to use for validation. If not provided, the
      validation set is split from the training graph.
    num_sampling_hops: The number of hops to sample around the seed nodes. If
      None, uses 0 for zero-edge tabular graphs and 2 otherwise.
    sampling_width: The number of nodes to sample at each hop.
    num_layers: The number of message passing layers in the GNN. If None, uses 0
      for zero-edge tabular graphs and max(3, num_sampling_hops) otherwise.
    batch_size: The batch size to use for training. If None, it is selected
      automatically: 128, or 64 for small training sets (see
        common.select_batch_size).
    node_embedding_dim: The dimension of the node embeddings.
    learning_rate: The learning rate to use for training. If None, it scales
      linearly with the batch size (4e-3 for a batch size of 128).
    dropout: Dropout rate applied to hidden layers. If None, selected from the
      training set size (0.1 for zero-edge tabular inputs or >=100k examples,
      0.25 for <10k examples, 0.2 otherwise).
    weight_decay: The decoupled weight decay of the AdamW optimizer.
    warmup_steps: The number of linear learning rate warmup steps. If None,
      capped by min(200, max(1, min(num_train_steps // 10,
      valid_every_n_steps))). If 0, there is no warmup.
    gradient_clip_norm: The maximum global norm of the gradients. If None, the
      gradients are not clipped.
    cache_valid_dataset: Whether to cache the validation dataset in memory. This
      can speed up validation if sample generation and normalization are
      time-consuming, but it will increase memory usage.
    time_aware: Enables temporal-aware training. If False (default), no temporal
      masking is applied. If True, timestamp features are inferred from the
      schema (via features marked as creation timestamps), the target nodeset is
      required to have a creation timestamp, and the train and validation sets
      are split temporally instead of randomly.
    message_aggregation: How the messages received by a node are aggregated. One
      of hetero_gnn.MessageAggregation or its string value (e.g. "sum", "mean",
      "mean|sum", "mean|std|count", or "symmetric"). If None, defaults to
      "mean|sum" for mtalbis and "sum" for other architectures.
    jumping_knowledge: Whether to concatenate ego and intermediate layer seed
      embeddings before post_mlp when num_layers > 0.
    include_node_degrees: Whether to append per-relation log1p node degree
      features in EmbedGraph. If None, enabled automatically for multi-nodeset
      graphs with edges when num_sampling_hops > 0.
    pbld: Whether to enable learned periodic embeddings (PBLD:
      Periodic-Bias-Linear-DenseNet) for scalar numerical features in each node
      set.
    experimental: Optional experimental hooks for customizing training. See
      ExperimentalTrainNodeModel.
    experimental_preprocess_core_model_config: Deprecated. Use
      experimental.preprocess_core_model_config instead.
    cache_normalized_features: If True, pre-compute the normalized features
      during the preparation stage instead of computing them on the fly in the
      generator. This option can speed up data generation/training but increases
      memory consumption.
    cache_normalized_features_device: Specifies the device ("host" for RAM or
      "device" for GPU/TPU) to store the cached normalized features. Caching
      features on the same device used for training reduces host-device
      communication, potentially speeding up training, but increases memory
      consumption on the device.
    export_metrics_to_xm: If True, metrics from the training and validation
      steps will be exported to XManager.
    monitoring_port: Optional localhost TCP port for a live HTTP monitoring
      server displaying training and validation metrics (0 picks an ephemeral
      free port; None disables the server).
    architecture: The architecture of the GNN model. Either an `Architecture`
      value or its name as a string (e.g. "mtalbis", "hmpnn", "hgat",
      "graphsage", "gcn").
    timeseries_encoder: The encoder used to turn the timeseries features of a
      node into a fixed sized embedding. Either a `TimeseriesEncoder` value or
      its name as a string (e.g. "cnn", "transformer").
    timeseries_embedding_dim: The dimension of the embedding computed by
      `timeseries_encoder` for each timeseries feature group of a node.
    sampling_plan: An advanced option to provide a custom plan for the sampler,
      as a `SamplingPlan` or a `SimpleSamplingConfig`. When you use this option,
      the sampler ignores standard graph sampling arguments and validation
      checks e.g., num_sampling_hops, sampling_width. If `graph` contains
      already sampled graph samples (instead of a full graph) and
      `sampling_plan` is not provided, the sampling plan used to generate those
      samples is unknown: the model does not contain any sampling plan (i.e.,
      `model.data().sampling_plan` is None) and it cannot generate predictions
      from a full graph (e.g. `model.predict`, `model.evaluate` raise an error).
      In this case, it is recommended to provide the sampling plan used to
      generate the graph samples.
    diagnostic_dir: If provided, creates this directory and export to it
      artefacts that can be useful to understand and debug the model training.
    early_stopping: If True, use early stopping with default parameters
      (patience=5). If an integer, use early stopping with the given patience.
      If False, do not use early stopping.
    evaluate_final_model: If True, performs a full final evaluation of the model
      on the validation dataset after training completes. This is in addition to
      the periodic evaluations done during training.
    padding_margin: Relative margin added to observed maximum node and edge
      counts when estimating static graph padding.
    fast_compile: If True, optimizes compilation speed at the expense of slight
      runtime execution speed. Useful for fast iteration, interactive debugging,
      and unit tests. Specifically, this disables expensive XLA GEMM autotuning
      (--xla_gpu_autotune_level=0).
    random_seed: Seed of the random split between the training and validation
      sets, of the initialization of the model weights, and of the random
      operations of the model (e.g. dropout). Must be an integer in [0, 2**63).
      The sampling of the graph is not seeded: two trainings with the same seed
      can give slightly different models.
    text_embedder: Pre-trained frozen text embedding model used to normalize
      `TEXT` features. Can be a built-in name (e.g. `"nnlm-en-dim128"`,
      `"use-en-dim512"`, `"bert-tiny-en-dim128"`, `"bge-base-en-dim768"`), a
      model handle/path, or a `TextEmbedderConfig`.

  Returns:
    A trained `NodePredictionModel` instance.
  """

  # TODO(gbm): Surface / abstract / determine better default parameters.
  # TODO(gbm): Early stopping.
  # TODO(gbm): Configure the loss, task, and metrics.
  # TODO(gbm): Add support for regression.
  # TODO(gbm): Add an "auto" logic for "cache_normalized_features" and
  # "cache_normalized_features_device".

  with log.capture_logs() as captured_logs:

    common.check_random_seed(random_seed)

    if (
        experimental_preprocess_core_model_config is not None
        and experimental is not None
        and experimental.preprocess_core_model_config is not None
    ):
      raise ValueError(
          "Cannot set both experimental_preprocess_core_model_config and"
          " experimental.preprocess_core_model_config."
      )
    preprocess_core_model_config = (
        experimental.preprocess_core_model_config
        if experimental is not None
        and experimental.preprocess_core_model_config is not None
        else experimental_preprocess_core_model_config
    )

    if fast_compile:
      common.enable_fast_compile()

    architecture = common.parse_architecture(architecture)
    timeseries_encoder = common.parse_timeseries_encoder(timeseries_encoder)
    sampling_plan = common.resolve_sampling_plan(sampling_plan, schema)
    begin_train_time = time.time()

    if diagnostic_dir is not None:
      fs.makedirs(diagnostic_dir)

    common.log_jax_backend(verbose)

    if target_nodeset is None:
      if len(schema.node_sets) == 1:
        target_nodeset = list(schema.node_sets.keys())[0]
      else:
        raise ValueError(
            "`target_nodeset` must be specified when the schema contains more"
            " than one nodeset. Found nodesets:"
            f" {list(schema.node_sets.keys())}"
        )

    graph_is_snapshots = (
        dataset.resolve_graph_format(graph, graph_format)
        == dataset.GraphFormat.GRAPH_SNAPSHOTS
    )
    if graph_is_snapshots or isinstance(
        valid_graph, graph_snapshots.GraphSnapshots
    ):
      raise ValueError(
          "Training a node prediction model on graph snapshots is not"
          " supported yet. Graph snapshots are only supported by"
          " train_node_embedding_model."
      )

    # The user provides already sampled graph samples instead of a full graph.
    graph_is_pre_sampled = (
        dataset.resolve_graph_format(graph, graph_format)
        != dataset.GraphFormat.IN_MEMORY_GRAPH
    )
    # The samples were generated by a third party, and the user did not tell
    # how: The sampling plan of those samples cannot be known.
    unknown_sampling_plan = graph_is_pre_sampled and sampling_plan is None
    if unknown_sampling_plan:
      log.warning(
          "The model is trained on graph samples and no `sampling_plan` is"
          " provided. This is fine, but it is recommended to provide the"
          " `sampling_plan` used to generate those samples to make the model"
          " easier to use later (e.g. to generate predictions from a full"
          " graph)."
      )

    # Note: Maybe one day, the timestamp features will be used for something else.
    if time_aware:
      nodeset_ts_features = temporal_util.nodeset_timestamp_features(schema)
      edgeset_ts_features = temporal_util.edgeset_timestamp_features(schema)
      if target_nodeset not in nodeset_ts_features:
        raise ValueError(
            f"The target nodeset '{target_nodeset}' must have a creation time"
            " feature. Set is_creation_time=True on the creation time feature"
            " (e.g. `schema.node_sets[<target nodeset>].features[<creation time"
            " feature>].is_creation_time = True`)."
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
        if isinstance(graph, in_memory_graph.InMemoryGraph):
          in_memory_graph_validate_lib.validate_graph(
              graph, schema, raise_on_warning=False
          )
        if isinstance(valid_graph, in_memory_graph.InMemoryGraph):
          in_memory_graph_validate_lib.validate_graph(
              valid_graph, schema, raise_on_warning=False
          )

    num_train_examples = common.estimate_num_train_seed_nodes(
        graph,
        valid_graph,
        target_nodeset,
        train_seed_nodes,
        validation_ratio,
    )
    if num_sampling_hops is None:
      if not schema.edge_sets:
        # Zero-edge tabular input needs no graph neighborhood sampling.
        num_sampling_hops = 0
      else:
        num_sampling_hops = 2

    if num_layers is None:
      if not schema.edge_sets or num_sampling_hops == 0:
        num_layers = 0
      else:
        num_layers = max(3, num_sampling_hops)

    batch_size, learning_rate = common.resolve_batch_size_and_learning_rate(
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_examples=num_train_examples,
        num_train_steps=(
            num_train_steps if num_train_steps is not None else 20_000
        ),
        batch_size_range=_AUTO_BATCH_SIZE_RANGE,
        learning_rate_per_example=_LEARNING_RATE_PER_EXAMPLE,
    )
    if num_train_steps is None:
      num_train_steps = _select_node_num_train_steps(
          num_train_examples, batch_size
      )
    if valid_every_n_steps is None:
      valid_every_n_steps = _select_node_valid_every_n_steps(
          num_train_examples, batch_size, num_train_steps
      )
    warmup_steps = training.resolve_warmup_steps(
        warmup_steps, num_train_steps, valid_every_n_steps
    )
    if dropout is None:
      dropout = _select_node_dropout(
          num_train_examples, has_edges=bool(schema.edge_sets)
      )
    effective_message_aggregation = common.resolve_message_aggregation(
        architecture, message_aggregation
    )

    if include_node_degrees is not None:
      effective_include_node_degrees = include_node_degrees
    else:
      effective_include_node_degrees = (
          num_sampling_hops > 0
          and len(schema.node_sets) > 1
          and bool(schema.edge_sets)
      )

    hparams = HParam(
        random_seed=random_seed,
        max_training_time_seconds=max_training_time_seconds,
        num_train_steps=num_train_steps,
        num_sampling_hops=num_sampling_hops,
        sampling_width=sampling_width,
        batch_size=batch_size,
        node_embedding_dim=node_embedding_dim,
        learning_rate=learning_rate,
        dropout=dropout,
        opt_weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        gradient_clip_norm=gradient_clip_norm,
        num_layers=num_layers,
        message_aggregation=effective_message_aggregation,
        architecture=architecture,
        timeseries_encoder=timeseries_encoder,
        timeseries_embedding_dim=timeseries_embedding_dim,
        early_stopping=early_stopping_monitor.normalize_early_stopping_config(
            early_stopping
        ),
        padding_margin=padding_margin,
        pbld=pbld,
    )

    task = NodePredictionTask(
        target_nodeset=target_nodeset,
        target_column=target_column,
        normalized_target_column=None,
        task_type=infer_task_type(schema, target_nodeset, target_column),
    )

    with util.print_timer("Preparing dataset", verbose >= 1):
      with jax.profiler.TraceAnnotation("prepare dataset"):
        train_dataset, valid_dataset = node_prediction_dataset.prepare_datasets(
            graph=graph,
            valid_graph=valid_graph,  # pyrefly: ignore[bad-argument-type]
            schema=schema,
            target_nodeset=task.target_nodeset,
            random_seed=hparams.random_seed,
            batch_size=hparams.batch_size,
            num_sampling_hops=hparams.num_sampling_hops,
            sampling_width=hparams.sampling_width,
            keep_raw_features={(task.target_nodeset, task.target_column)}
            if task.task_type == node_prediction_model.TaskType.NODE_REGRESSION
            else set(),
            verbose=verbose,
            graph_format=graph_format,
            validation_ratio=validation_ratio,
            train_seed_nodes=train_seed_nodes,
            valid_seed_nodes=valid_seed_nodes,
            temporal_sampling=time_aware,
            nodeset_timestamp_features=nodeset_ts_features,
            edgeset_timestamp_features=edgeset_ts_features,
            num_valid_steps=num_valid_steps,
            cache_valid_dataset=cache_valid_dataset,
            cache_normalized_features=cache_normalized_features,
            cache_normalized_features_device=cache_normalized_features_device,
            sampling_plan=sampling_plan,
            padding_margin=hparams.padding_margin,
            target_column=task.target_column,
            text_embedder=text_embedder,
            preprocess_train_graph=(
                experimental.preprocess_train_graph
                if experimental is not None
                else None
            ),
            preprocess_train_merged_graph=(
                experimental.preprocess_train_merged_graph
                if experimental is not None
                else None
            ),
            preprocess_serialized_examples=(
                experimental.preprocess_serialized_examples
                if experimental is not None
                else None
            ),
        )
    normalized_schema = train_dataset.generated_schema()

    if verbose >= 2:
      # TODO(gbm): Also print the edge sets normalizer when available.
      log.info(
          "Normalizer:\n%s",
          train_dataset.get_live().normalizer.config.nice_print(
              return_output=True
          ),
      )
      log.info(
          "Normalized graph schema:\n%s",
          print_schema_lib.print_schema(
              normalized_schema, return_output=True, header=False
          ),
      )
    dataset_preparator = train_dataset.get_live()
    normalized_target_columns = (
        dataset_preparator.normalizer.get_normalized_feature_names(
            task.target_nodeset, task.target_column
        )
    )
    if len(normalized_target_columns) != 1:
      raise ValueError(
          "Expected exactly one normalized feature for target column"
          f" '{task.target_column}', but got {len(normalized_target_columns)}:"
          f" {normalized_target_columns}"
      )
    task.normalized_target_column = normalized_target_columns[0]
    label_spec = normalized_schema.node_sets[task.target_nodeset].features[
        task.normalized_target_column
    ]
    if task.task_type == node_prediction_model.TaskType.NODE_CLASSIFICATION:
      if label_spec.semantic != schema_lib.FeatureSemantic.CATEGORICAL:
        raise ValueError(
            f"Target column '{task.target_column}' in nodeset"
            f" '{task.target_nodeset}' must have a CATEGORICAL semantic, but"
            f" found {label_spec.semantic.name}."
        )
      if not label_spec.format.is_integer():
        raise ValueError(
            f"Target column '{task.target_column}' in nodeset"
            f" '{task.target_nodeset}' must have an integer format, but found"
            f" {label_spec.format.name}."
        )
      if label_spec.num_categorical_values is None:
        raise ValueError(
            f"Target column '{task.target_column}' in nodeset"
            f" '{task.target_nodeset}' must have `num_categorical_values`"
            " defined for classification tasks."
        )
      if (
          schema.node_sets[task.target_nodeset]
          .features[task.target_column]
          .format.is_integer()
      ):
        label_stats = dataset_preparator.feature_stats.node_sets[
            task.target_nodeset
        ].features[task.target_column]
        min_label = label_stats.minimum
        for ds in (train_dataset, valid_dataset):
          if (
              min_label >= 0
              and ds is not None
              and isinstance(ds.graph, in_memory_graph.InMemoryGraph)
          ):
            # Validate all train/valid seed labels directly (never test nodes).
            ds_labels = ds.graph.node_sets[task.target_nodeset].features[
                task.target_column
            ]
            if ds.seed_node_idxs is not None:
              ds_labels = ds_labels[ds.seed_node_idxs]
            if len(ds_labels) > 0:
              min_label = min(min_label, float(np.min(ds_labels)))
        if min_label < 0:
          raise ValueError(
              f"Target column '{task.target_column}' in nodeset"
              f" '{task.target_nodeset}' is an integer categorical feature, so"
              " its values should be non-negative. However, its minimum value"
              f" is {min_label:g}. Negative values generally indicate"
              " missing labels. Make sure that all the nodes have a valid"
              " label."
          )
    elif task.task_type == node_prediction_model.TaskType.NODE_REGRESSION:
      if label_spec.semantic != schema_lib.FeatureSemantic.NUMERICAL:
        raise ValueError(
            f"Target column '{task.target_column}' in nodeset"
            f" '{task.target_nodeset}' must have a NUMERICAL semantic, but"
            f" found {label_spec.semantic.name}."
        )
      if not label_spec.format.is_numerical():
        raise ValueError(
            f"Target column '{task.target_column}' in nodeset"
            f" '{task.target_nodeset}' must have a numerical format, but found"
            f" {label_spec.format.name}."
        )
    else:
      raise ValueError(f"Unsupported task type: {task.task_type}")

    opt = training.build_optimizer(hparams, num_train_steps)

    def process_batch(
        graph: jax_in_memory_graph.JaxInMemoryGraph,
        merge_offsets: dict[str, jnp.ndarray],
    ) -> Batch:
      return graph, merge_offsets[task.target_nodeset][:-1]

    input_feature_schema = node_prediction_model.schema_to_input_feature_schema(
        schema=schema,
        task=task,
    )
    core_model_config = create_core_model_config(
        hparams,
        task,
        label_spec,
        max_timeseries_len=train_dataset.sampling_plan.max_timeseries_len,
        label_stats=dataset_preparator.feature_stats.node_sets[
            task.target_nodeset
        ].features[task.target_column],
        schema=input_feature_schema,
        jumping_knowledge=jumping_knowledge,
        include_node_degrees=effective_include_node_degrees,
    )
    if preprocess_core_model_config is not None:
      core_model_config = preprocess_core_model_config(core_model_config)

    if verbose >= 2:
      log.info(
          "Core model config:\n%s",
          textwrap.indent(core_model_config.architecture(), prefix="    "),
      )

    normalized_input_feature_schema = node_prediction_model.normalized_schema_to_normalized_input_feature_schema(
        schema=normalized_schema,
        task=task,
    )
    core_model = core_model_config.make(schema=normalized_input_feature_schema)

    if verbose >= 2:
      log.info(
          "Normalized input features:\n%s",
          print_schema_lib.print_schema(
              normalized_input_feature_schema, return_output=True, header=False
          ),
      )

    def compute_loss(
        logits: jax.Array, batch: Batch
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
      graph, seed_node_idxs = batch
      labels = graph.node_sets[task.target_nodeset].features[
          task.normalized_target_column  # pyrefly: ignore[bad-index]
      ][seed_node_idxs]

      if task.task_type == node_prediction_model.TaskType.NODE_CLASSIFICATION:
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)  # pyrefly: ignore[bad-argument-type]
        accuracy = jnp.argmax(logits, axis=-1) == labels  # pyrefly: ignore[bad-argument-type]
        metrics = {"accuracy": accuracy.mean()}
      elif task.task_type == node_prediction_model.TaskType.NODE_REGRESSION:
        head_config = core_model_config.head
        assert isinstance(head_config, regression_lib.RegressionHeadConfig)
        # The loss is computed on the standardized labels, and the metric on
        # the (un-standardized) labels.
        standardized_preds = (
            regression_lib.RegressionHead.logits_to_predictions(
                logits  # pyrefly: ignore[bad-argument-type]
            )
        )
        standardized_labels = head_config.standardize_labels(labels)  # pyrefly: ignore[bad-argument-type]
        loss = optax.squared_error(standardized_preds, standardized_labels)
        predictions = head_config.logits_to_predictions(logits)  # pyrefly: ignore[bad-argument-type]
        metrics = {"rmse": jnp.sqrt(jnp.mean(jnp.square(predictions - labels)))}
      else:
        raise ValueError(f"Unknown task type: {task.task_type}")
      return jnp.mean(loss), metrics

    train_step = training.build_train_step(core_model, opt, compute_loss)

    num_steps = 0

    def infinite_train_dataset_iterator():
      nonlocal num_steps
      num_diagnostic_plots = 0
      while True:
        for sample, merge_offset in train_dataset.generate_jax():
          with jax.profiler.TraceAnnotation("process_batch"):

            if diagnostic_dir is not None and num_diagnostic_plots < 5:
              _diagnose_train_batch(
                  sample,
                  merge_offset,
                  diagnostic_dir,
                  normalized_schema,
                  num_diagnostic_plots,
              )
              num_diagnostic_plots += 1

            num_steps += 1
            if num_steps == common.SKIPPED_SAMPLES_CHECK_STEP:
              # Fail early (i.e., not at the end of training) if too many
              # samples are skipped due to insufficient padding.
              common.check_skipped_training_samples(
                  num_skipped_samples=train_dataset.num_skipped_samples(),
                  num_generated_samples=num_steps * hparams.batch_size,
              )

            yield process_batch(sample, merge_offset)

    train_kwargs = {}
    if valid_dataset is not None:
      common.warn_if_no_validation(num_train_steps, valid_every_n_steps)

      def valid_dataset_iterator_fn():
        valid_generator = valid_dataset.generate_jax()
        if num_valid_steps is not None:
          valid_generator = itertools.islice(valid_generator, num_valid_steps)
        for sample, merge_offset in valid_generator:
          # TODO(gbm): Should we store the JAX arrays on device (this version), or
          # the Numpy array on host?
          yield process_batch(sample, merge_offset)

      if cache_valid_dataset:
        valid_dataset_iterator_fn = training.cache_valid_dataset(
            valid_dataset_iterator_fn,
            num_examples=valid_dataset.num_nodes_in_seed_nodeset(),
            batch_size=valid_dataset.batch_size,
            drop_remainder=valid_dataset.drop_remainder,
            num_valid_steps=num_valid_steps,
            verbose=verbose,
        )

      train_kwargs["valid_dataset_iterator_fn"] = valid_dataset_iterator_fn
      train_kwargs["valid_step"] = training.build_valid_step(
          core_model, compute_loss
      )

    with util.print_timer("Training model", verbose >= 1):
      with (
          jax.profiler.TraceAnnotation("train model"),
          common.recommend_smaller_batch_size_on_oom(hparams.batch_size),
      ):
        checkpoint_dir = (
            os.path.join(work_dir, "checkpoint") if work_dir else None
        )
        train_results = flax_train.train(
            model=core_model,
            opt=opt,
            train_step=train_step,
            dataset_iterator=infinite_train_dataset_iterator(),
            num_train_steps=num_train_steps,  # pyrefly: ignore[bad-argument-type]
            rng_key=jax.random.PRNGKey(hparams.random_seed),
            working_path=checkpoint_dir,
            checkpoint_every_n_minutes=checkpoint_every_n_minutes,
            disable_progress_bar=verbose == 0,
            display_model_structure=verbose >= 3,
            train_log_every_n_steps=min(100, valid_every_n_steps),
            valid_every_n_steps=valid_every_n_steps,
            print_logs=verbose >= 2,
            max_training_time_seconds=max_training_time_seconds,
            export_metrics_to_xm=export_metrics_to_xm,
            monitoring_port=monitoring_port,
            early_stopping=hparams.early_stopping,
            **train_kwargs,
        )

    num_skipped_train_samples = train_dataset.num_skipped_samples()
    num_generated_train_samples = num_steps * hparams.batch_size
    # Check again at the end, in case training stopped before
    # `SKIPPED_SAMPLES_CHECK_STEP` (e.g., short training or early stopping).
    common.check_skipped_training_samples(
        num_skipped_samples=num_skipped_train_samples,
        num_generated_samples=num_generated_train_samples,
    )
    if num_skipped_train_samples > 0:
      log.warning(
          "Skipped %d out of %d training samples due to insufficient padding."
          " Consider increasing `padding_margin`.",
          num_skipped_train_samples,
          num_skipped_train_samples + num_generated_train_samples,
      )

    end_train_time = time.time()
    train_duration = end_train_time - begin_train_time

    model = NodePredictionModel(
        data=ModelData(
            model_params=train_results.model_params,
            core_model_config=core_model_config,
            task=task,
            hparams=hparams,
            schema=schema,
            normalizer_config=dataset_preparator.normalizer.config,
            padding=dataset_preparator.padding,
            sampling_plan=(
                None
                if unknown_sampling_plan
                else dataset_preparator.sampling_plan
            ),
            feature_stats=dataset_preparator.feature_stats,
            temporal_sampling=time_aware,
            nodeset_timestamp_features=nodeset_ts_features,
            edgeset_timestamp_features=edgeset_ts_features,
            training_stats=TrainingStats(
                num_train_seed_nodes=train_dataset.num_nodes_in_seed_nodeset(),
                num_valid_seed_nodes=valid_dataset.num_nodes_in_seed_nodeset()
                if valid_dataset is not None
                else None,
                train_duration_seconds=train_duration,
                num_skipped_train_samples=num_skipped_train_samples,
            ),
        ),
    )
    model.metadata.trainig_logs = common.TrainingLogs(
        train=train_results.train_logs,
        valid=train_results.valid_logs,
        num_train_step=train_results.num_train_step,
        stop_reason=train_results.stop_reason,
    )
    common.warn_if_not_converged(model.metadata.trainig_logs, hparams)

    if evaluate_final_model and valid_dataset is not None:
      if verbose >= 1:
        log.info("Final model evaluation")
      valid_dataset.get_live().sample_generator.set_sampler_returns_node_idxs_only(
          False, edge_idx_sets=frozenset()
      )
      model.data().final_evaluation = model.evaluate_generator(
          valid_dataset.get_live().sample_generator.single_iterator()
      )

  model.metadata.captured_logs = captured_logs
  return model


def _diagnose_train_batch(
    graph: jax_in_memory_graph.JaxInMemoryGraph,
    offsets: dict[str, jnp.ndarray],
    diagnostic_dir: str,
    schema: schema_lib.GraphSchema,
    batch_idx: int,
):
  """Exports diagnostic information about a training batch."""
  graph_np = jax_lib.jax_graph_to_graph(graph)
  offsets_np = {k: np.asarray(v) for k, v in offsets.items()}
  graph = merge_lib.remove_padding_sentinels(graph_np, schema, offsets_np)  # pyrefly: ignore[bad-assignment]
  network_lib.plot_graph(graph, schema).render(  # pyrefly: ignore[bad-argument-type]
      os.path.join(diagnostic_dir, f"graph_{batch_idx}"),
      format="png",
      cleanup=True,
  )


common.register_model(NodePredictionModel, ModelData)

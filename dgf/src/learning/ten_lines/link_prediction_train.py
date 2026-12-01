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

from collections.abc import Callable, Iterator, Mapping
import dataclasses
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

_MULTI_RELATIONAL_EDGESET_THRESHOLD = 3
_MIN_AUTO_VALID_STEPS = 16


@dataclasses.dataclass(frozen=True)
class _LinkEdgeCounts:
  """Estimated train, validation, and full-graph target edge counts."""

  train: int | None
  valid: int | None
  total: int | None


def _estimate_num_train_and_valid_seed_edges(
    graph: in_memory_graph.InMemoryGraph,
    valid_graph: in_memory_graph.InMemoryGraph | None,
    target_edgeset: str,
    train_seed_edges: common.SeedNodeIdxs | None,
    valid_seed_edges: common.SeedNodeIdxs | None,
    validation_ratio: float,
) -> _LinkEdgeCounts:
  """Estimates training, validation, and full-graph target edge counts."""
  num_graph_edges = graph.edge_sets[target_edgeset].num_edges()
  num_valid_graph_edges = (
      valid_graph.edge_sets[target_edgeset].num_edges()
      if valid_graph is not None
      else num_graph_edges
  )

  if train_seed_edges is not None:
    num_train = len(train_seed_edges)
    if valid_seed_edges is not None:
      num_valid = len(valid_seed_edges)
    else:
      num_valid = num_valid_graph_edges
    return _LinkEdgeCounts(
        train=num_train, valid=num_valid, total=num_graph_edges
    )

  if valid_seed_edges is not None:
    return _LinkEdgeCounts(
        train=num_graph_edges,
        valid=len(valid_seed_edges),
        total=num_graph_edges,
    )

  if num_graph_edges is None:
    return _LinkEdgeCounts(train=None, valid=num_valid_graph_edges, total=None)

  if valid_graph is not None or validation_ratio == 0:
    return _LinkEdgeCounts(
        train=num_graph_edges,
        valid=num_valid_graph_edges,
        total=num_graph_edges,
    )

  est_valid = max(1, int(num_graph_edges * validation_ratio))
  est_train = max(1, num_graph_edges - est_valid)
  return _LinkEdgeCounts(
      train=est_train, valid=est_valid, total=num_graph_edges
  )


def _select_link_batch_size(
    num_train_edges: int | None,
    num_valid_edges: int | None,
    num_graph_edges: int | None,
    *,
    num_sampling_edgesets: int,
    uses_internal_split: bool,
) -> int:
  """Selects an automatic link prediction batch size from split sizes.

  Caps batch size at 64 on multi-relational graphs (where subgraph fan-out
  raises memory use) and 128 otherwise, and shrinks to powers of two on tiny
  splits so both train and validation splits fit full batches.
  """
  max_batch_size = (
      64
      if num_sampling_edgesets >= _MULTI_RELATIONAL_EDGESET_THRESHOLD
      else 128
  )
  if num_train_edges is None:
    return max_batch_size

  if num_train_edges < 256:
    raw_batch_size = max(4, min(32, num_train_edges // 4))
    batch_size = 1 << (raw_batch_size.bit_length() - 1)
  elif num_train_edges < 2048:
    batch_size = 64
  else:
    batch_size = max_batch_size

  batch_size = min(batch_size, max_batch_size, max(1, num_train_edges))
  if num_valid_edges is not None and num_valid_edges > 0:
    batch_size = min(batch_size, num_valid_edges)
  if (
      uses_internal_split
      and num_graph_edges is not None
      and num_graph_edges >= 2
  ):
    batch_size = min(batch_size, num_graph_edges // 2)
  return max(1, batch_size)


def _select_link_num_train_steps(
    num_train_edges: int | None,
    batch_size: int,
    *,
    num_sampling_edgesets: int,
    time_aware: bool,
) -> int:
  """Selects an automatic number of link training steps.

  Targets 8 epochs clamped between 200 and a topology cap (1200 for
  multi-relational graphs, 2000 for temporal graphs, 3500 otherwise) so small
  splits converge without overfitting while expensive subgraphs stay bounded.
  """
  if time_aware:
    max_steps = 2000
  elif num_sampling_edgesets >= _MULTI_RELATIONAL_EDGESET_THRESHOLD:
    max_steps = 1200
  else:
    max_steps = 3500

  if num_train_edges is None:
    return max_steps
  target_steps = (8 * max(1, num_train_edges)) // batch_size
  return max(200, min(max_steps, target_steps))


def _select_link_learning_rate(batch_size: int) -> float:
  """Selects a square-root-scaled learning rate for the given batch size.

  Scales 1e-3 at batch size 16 by sqrt(batch_size / 16) clamped to [5e-4, 3e-3]
  to keep Adam update noise roughly stable across auto-selected batch sizes.
  """
  scaled_lr = 1e-3 * float(np.sqrt(batch_size / 16.0))
  return float(np.clip(scaled_lr, 5e-4, 3e-3))


def _resolve_warmup_steps(
    warmup_steps: int | None, num_train_steps: int | None
) -> int | None:
  """Selects and clamps link prediction warmup steps.

  Defaults to ~10% of num_train_steps capped at 200 (and strictly below
  num_train_steps) so early updates stabilize without dominating short runs.
  """
  if warmup_steps is None and num_train_steps is not None:
    warmup_steps = min(200, 1 + num_train_steps // 10)
  return common.clamp_warmup_steps(warmup_steps, num_train_steps)


def _compute_link_bce_loss(
    pos_logits: jax.Array,
    neg_logits: jax.Array,
    positive_target_node_idxs: jax.Array | None,
    negative_target_node_idxs: jax.Array | None,
) -> jax.Array:
  """Computes balanced binary cross-entropy masking colliding negative targets."""
  neg_logits_2d = neg_logits.reshape(pos_logits.shape[0], -1)
  if (
      positive_target_node_idxs is not None
      and negative_target_node_idxs is not None
  ):
    explicit_valid_mask = (
        negative_target_node_idxs != positive_target_node_idxs[:, None]
    )
  else:
    explicit_valid_mask = jnp.ones_like(neg_logits_2d, dtype=jnp.bool_)

  pos_bce = jnp.mean(
      optax.sigmoid_binary_cross_entropy(pos_logits, jnp.ones_like(pos_logits))
  )
  neg_bce_per_item = optax.sigmoid_binary_cross_entropy(
      neg_logits_2d, jnp.zeros_like(neg_logits_2d)
  )
  valid_neg_count = jnp.maximum(jnp.sum(explicit_valid_mask), 1.0)
  neg_bce = (
      jnp.sum(jnp.where(explicit_valid_mask, neg_bce_per_item, 0.0))
      / valid_neg_count
  )
  return 0.5 * (pos_bce + neg_bce)


def _resolve_target_edge_creation_times(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema | None,
    target_edgeset: str,
    edgeset_timestamp_features: Mapping[str, str] | None,
) -> np.ndarray | None:
  """Resolves direct or node-propagated creation timestamps for target edges."""
  target_edge_data = graph.edge_sets[target_edgeset]
  ts_feature = (
      edgeset_timestamp_features.get(target_edgeset)
      if edgeset_timestamp_features is not None
      else None
  )
  if ts_feature is None and schema is not None:
    ts_feature = temporal_util.edgeset_creation_time_feature_name(
        schema.edge_sets[target_edgeset], schema
    )
  if ts_feature is not None and ts_feature in target_edge_data.features:
    return np.asarray(target_edge_data.features[ts_feature], dtype=np.int64)

  if schema is None:
    return None
  edgeset_schema = schema.edge_sets[target_edgeset]
  src_ts_name = temporal_util.creation_time_feature_name(
      schema.node_sets[edgeset_schema.source].features
  )
  tgt_ts_name = temporal_util.creation_time_feature_name(
      schema.node_sets[edgeset_schema.target].features
  )
  src_features = graph.node_sets[edgeset_schema.source].features
  tgt_features = graph.node_sets[edgeset_schema.target].features
  src_ts = (
      src_features[src_ts_name]
      if src_ts_name is not None and src_ts_name in src_features
      else None
  )
  tgt_ts = (
      tgt_features[tgt_ts_name]
      if tgt_ts_name is not None and tgt_ts_name in tgt_features
      else None
  )
  src_indices, tgt_indices = target_edge_data.adjacency
  if src_ts is not None and tgt_ts is not None:
    return np.asarray(
        np.maximum(src_ts[src_indices], tgt_ts[tgt_indices]), dtype=np.int64
    )
  if src_ts is not None:
    return np.asarray(src_ts[src_indices], dtype=np.int64)
  if tgt_ts is not None:
    return np.asarray(tgt_ts[tgt_indices], dtype=np.int64)
  return None


def compute_train_and_valid_edge_idxs(
    graph: in_memory_graph.InMemoryGraph,
    valid_graph: in_memory_graph.InMemoryGraph | None,
    hparams: HParam,
    task: LinkPredictionTask,
    validation_ratio: float,
    train_seed_edges: common.SeedNodeIdxs | None,
    valid_seed_edges: common.SeedNodeIdxs | None,
    max_num_valid_examples: int | None,
    *,
    schema: schema_lib.GraphSchema | None = None,
    temporal_sampling: bool = False,
    edgeset_timestamp_features: Mapping[str, str] | None = None,
    verbose: int = 1,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Computes the training and validation seed edge indices.

  Args:
    graph: The input graph data structure.
    valid_graph: An optional graph for validation. If None, graph is used.
    hparams: Hyperparameters for the model.
    task: The link prediction task configuration.
    validation_ratio: The ratio of edges to use for validation when splitting
      from the training graph.
    train_seed_edges: Optional sequence of edge indices to use for training.
    valid_seed_edges: Optional sequence of edge indices to use for validation.
    max_num_valid_examples: Optional maximum number of validation examples to
      generate.
    schema: Optional graph schema used to resolve propagated node timestamps.
    temporal_sampling: If True, splits chronologically by edge creation time.
    edgeset_timestamp_features: Optional mapping from edgeset name to creation
      time feature name.
    verbose: Logging verbosity level.

  Returns:
    A tuple (train_seed_edges, valid_seed_edges), where None indicates using
    all edges in the corresponding graph.
  """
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
    return np.asarray(train_seed_edges, dtype=np.int64), (
        np.asarray(valid_seed_edges, dtype=np.int64)
        if valid_seed_edges is not None
        else None
    )

  if valid_seed_edges is not None:
    if valid_graph is None:
      raise ValueError(
          "valid_seed_edges can only be specified when train_seed_edges is"
          " also specified if no validation graph (valid_graph) is provided."
      )
    return None, np.asarray(valid_seed_edges, dtype=np.int64)

  if validation_ratio == 0 or valid_graph is not None:
    log.info(
        "Train model on the full provided graphs. Num training seed edges:"
        " %d. Num validation seed edges: %d",
        num_graph_seed_edges,
        num_valid_graph_seed_edges,
    )
    return None, None

  if temporal_sampling:
    creation_times = _resolve_target_edge_creation_times(
        graph, schema, task.target_edgeset, edgeset_timestamp_features
    )
  else:
    creation_times = None
  if creation_times is not None:
    train_seed_edge_idxs, valid_seed_edge_idxs = (
        util.split_train_valid_temporal(
            creation_times=creation_times,
            validation_ratio=validation_ratio,
            batch_size=hparams.batch_size,
            max_num_valid_examples=max_num_valid_examples,
            verbose=verbose >= 1,
        )
    )
  else:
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


def _exclude_valid_edges_from_train_graph(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    target_edgeset: str,
    train_seed_edge_idxs: np.ndarray,
    valid_seed_edge_idxs: np.ndarray,
) -> tuple[in_memory_graph.InMemoryGraph, np.ndarray]:
  """Removes validation-only target edges from the training message-passing graph."""
  target_edgeset_data = graph.edge_sets[target_edgeset]
  num_edges = target_edgeset_data.num_edges()
  if num_edges is None:
    raise ValueError(
        f"Target edgeset '{target_edgeset}' has unknown num_edges."
    )
  keep_mask = np.ones(num_edges, dtype=bool)
  keep_mask[valid_seed_edge_idxs] = False
  keep_mask[train_seed_edge_idxs] = True
  if np.all(keep_mask):
    return graph, train_seed_edge_idxs

  old_to_new = np.cumsum(keep_mask) - 1
  remapped_train_idxs = old_to_new[train_seed_edge_idxs]
  sliced_edgeset = in_memory_graph.InMemoryEdgeSet(
      adjacency=np.ascontiguousarray(
          target_edgeset_data.adjacency[:, keep_mask]
      ),
      features={
          feature_name: np.ascontiguousarray(
              target_edgeset_data.features[feature_name][keep_mask]
          )
          for feature_name in schema.edge_sets[target_edgeset].features
      },
  )
  sliced_graph = dataclasses.replace(
      graph,
      edge_sets={**graph.edge_sets, target_edgeset: sliced_edgeset},
  )
  return sliced_graph, remapped_train_idxs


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
          schema=schema,
          temporal_sampling=temporal_sampling,
          edgeset_timestamp_features=edgeset_timestamp_features,
          verbose=verbose,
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

  if hparams.negative_edges == "random":
    edge_neighbor_generator = (
        edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(
            seed=hparams.random_seed
        )
    )
  elif hparams.negative_edges == "random-walk":
    edge_neighbor_generator = (
        edge_neighbor_generator_lib.RandomWalkEdgeNeighborGeneratorConfig(
            num_walks_per_negative=hparams.random_walk_num_walks_per_negative
        )
    )
  else:
    raise ValueError(f"Unknown negative_edges type: {hparams.negative_edges}")

  train_graph = graph
  effective_train_seed_idxs = train_seed_edge_idxs
  if (
      valid_graph is None
      and train_seed_edge_idxs is not None
      and valid_seed_edge_idxs is not None
      and hparams.message_passing_on_target_edgeset
  ):
    train_graph, effective_train_seed_idxs = (
        _exclude_valid_edges_from_train_graph(
            graph,
            schema,
            task.target_edgeset,
            train_seed_edge_idxs,
            valid_seed_edge_idxs,
        )
    )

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
      "padding_margin": hparams.padding_margin,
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
      "strict_temporal_target_masking": hparams.strict_temporal_target_masking,
      "edgeset_timestamp_features": edgeset_timestamp_features,
  }

  train_dataset = link_prediction_dataset.GNNLinkDatasetPreparator(
      graph=train_graph,
      seed_edge_idxs=effective_train_seed_idxs,
      shuffle=True,
      **common_kwargs,
  )
  effective_valid_graph = valid_graph if valid_graph is not None else graph
  effective_valid_seed_idxs = valid_seed_edge_idxs
  if cache_valid_dataset:
    if (
        effective_valid_seed_idxs is None
        and isinstance(effective_valid_graph, in_memory_graph.InMemoryGraph)
    ):
      num_valid_edges = effective_valid_graph.edge_sets[
          task.target_edgeset
      ].num_edges()
      if num_valid_edges > 0:
        # Materialize all validation indices so cached truncation is unbiased.
        effective_valid_seed_idxs = np.arange(num_valid_edges)
    if effective_valid_seed_idxs is not None:
      # Permute cached validation seeds so prefix truncation is unbiased.
      effective_valid_seed_idxs = np.random.default_rng(
          hparams.random_seed
      ).permutation(effective_valid_seed_idxs)

  valid_dataset = link_prediction_dataset.GNNLinkDatasetPreparator(
      graph=effective_valid_graph,
      seed_edge_idxs=effective_valid_seed_idxs,
      shuffle=not cache_valid_dataset,
      **common_kwargs,
  )

  num_training = (
      len(effective_train_seed_idxs)
      if effective_train_seed_idxs is not None
      else train_graph.edge_sets[task.target_edgeset].num_edges()
  )
  num_validation = (
      len(valid_seed_edge_idxs)
      if valid_seed_edge_idxs is not None
      else effective_valid_graph.edge_sets[task.target_edgeset].num_edges()
  )
  common.check_number_of_seeds(
      batch_size=hparams.batch_size,
      num_training=num_training,
      num_validation=num_validation,
      key="edge",
  )

  # Compute feature statistics and static paddings after validating split sizes.
  train_dataset.prepare()
  valid_dataset.prepare_from_existing_one(train_dataset)

  return train_dataset, valid_dataset


def create_core_model_config(
    hparams: HParam,
    task: LinkPredictionTask,
    schema: schema_lib.GraphSchema,
    max_timeseries_len: int,
    *,
    sampling_schema: schema_lib.GraphSchema,
    shared_normalizer: bool,
) -> CoreModelConfig:
  """Creates the core model architecture from the user inputs.

  Args:
    hparams: Hyperparameters for the model.
    task: The link prediction task.
    schema: The graph schema.
    max_timeseries_len: Maximum sequence length from the sampling plans. The
      encoder config is shared by the source and target towers, so this should
      cover both plans.
    sampling_schema: Sampling schema used to determine whether sampled
      subgraphs contain edges for structural degree features.
    shared_normalizer: Whether source and target normalizer configs match so
      sharing a homogeneous GNN backbone is safe.

  Returns:
    The core model config.
  """
  source_nodeset = schema.edge_sets[task.target_edgeset].source
  target_nodeset = schema.edge_sets[task.target_edgeset].target
  has_sampled_edges = hparams.num_sampling_hops > 0 and bool(
      sampling_schema.edge_sets
  )
  return CoreModelConfig(
      source_nodeset=source_nodeset,
      target_nodeset=target_nodeset,
      share_encoder=source_nodeset == target_nodeset and shared_normalizer,
      encoder_config=EncoderConfig(
          embbed_graph=preprocess.EmbedGraphConfig(
              feature_embedder=preprocess.EmbedFeatureSetConfig(
                  timeseries_encoder=common.build_timeseries_encoder_config(
                      hparams,
                      max_timeseries_len=max_timeseries_len,
                  ),
                  normalize_embeddings=common.should_normalize_vector_embeddings(
                      schema
                  ),
              ),
              include_node_degrees=has_sampled_edges,
          ),
          pre_mlp=standard.residual_ingest_feature(
              dims=hparams.node_embedding_dim,
              dropout_rate=hparams.dropout,
              num_blocks=0,
          ),
          graph_conv=common.build_gnn_config(hparams),
          post_mlp=standard.residual_projection(
              dims=hparams.node_embedding_dim,
              dropout_rate=hparams.dropout,
          ),
          num_layers=hparams.num_layers,
          dropout=hparams.dropout,
          scale_embeddings=True,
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
    train_seed_edges: common.SeedNodeIdxs | None = None,
    valid_seed_edges: common.SeedNodeIdxs | None = None,
    num_train_steps: int | None = None,
    num_valid_steps: int | None = None,
    valid_every_n_steps: int | None = None,
    valid_graph: in_memory_graph.InMemoryGraph | None = None,
    num_sampling_hops: int | None = None,
    sampling_width: int | None = None,
    num_layers: int | None = None,
    batch_size: int | None = None,
    node_embedding_dim: int = 128,
    learning_rate: float | None = None,
    dropout: float = 0.1,
    weight_decay: float = 1e-4,
    warmup_steps: int | None = None,
    gradient_clip_norm: float | None = 1.0,
    padding_margin: float = 0.1,
    random_seed: int = 42,
    cache_valid_dataset: bool = True,
    time_aware: bool = False,
    num_negative_nodes: int | None = None,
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
    architecture: common.Architecture | str = common.Architecture.MT_ALBIS,
    timeseries_encoder: common.TimeseriesEncoder | str = (
        common.DEFAULT_TIMESERIES_ENCODER
    ),
    timeseries_embedding_dim: int = 64,
    source_sampling_plan: common.SamplingPlanOrConfig | None = None,
    target_sampling_plan: common.SamplingPlanOrConfig | None = None,
    early_stopping: bool | int = True,
    fast_compile: bool = False,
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
    batch_size: Batch size. If None, selected automatically from training and
      validation split sizes and schema complexity (up to 64 on multi-relational
      graphs or 128 otherwise, clamped for small splits).
    node_embedding_dim: Node embedding dimension.
    learning_rate: Learning rate. If None, selected automatically using bounded
      square-root scaling with batch size.
    dropout: Dropout rate applied in MLPs and graph convolutions.
    weight_decay: Weight decay strength for the AdamW optimizer.
    warmup_steps: Number of linear learning rate warmup steps. If None, selected
      automatically and clamped below num_train_steps.
    gradient_clip_norm: Maximum global gradient norm, or None to disable
      clipping.
    padding_margin: Relative margin added to observed maximum node and edge
      counts when estimating static graph padding.
    random_seed: Random seed used for splits, negative sampling, and model
      initialization.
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
    text_embedder: Pre-trained frozen text embedding model used to normalize
      `TEXT` features. Can be a built-in name (e.g. `"nnlm-en-dim128"`), a model
      handle/path, or a `TextEmbedderConfig`.

  Returns:
    A LinkPredictionModel instance.
  """

  # TODO(gbm): Add support for decomposable and non-decomposable decoders.
  # TODO(gbm): Add support for other type of graph inputs.

  with log.capture_logs() as captured_logs:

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
    _ = schema.edge_sets[target_edgeset]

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

    num_sampling_edgesets = len(sampling_schema.edge_sets)
    edge_counts = _estimate_num_train_and_valid_seed_edges(
        graph,
        valid_graph,
        target_edgeset,
        train_seed_edges,
        valid_seed_edges,
        validation_ratio,
    )
    uses_internal_split = (
        train_seed_edges is None
        and valid_seed_edges is None
        and valid_graph is None
        and validation_ratio > 0
    )

    if batch_size is None:
      batch_size = _select_link_batch_size(
          edge_counts.train,
          edge_counts.valid,
          edge_counts.total,
          num_sampling_edgesets=num_sampling_edgesets,
          uses_internal_split=uses_internal_split,
      )
    if learning_rate is None:
      learning_rate = _select_link_learning_rate(batch_size)
    if num_sampling_hops is None:
      num_sampling_hops = 0 if num_sampling_edgesets == 0 else 2
    if num_layers is None:
      num_layers = num_sampling_hops
    if sampling_width is None:
      sampling_width = (
          10
          if num_sampling_edgesets >= _MULTI_RELATIONAL_EDGESET_THRESHOLD
          else 15
      )

    if num_negative_nodes is None:
      num_negative_nodes = 4 if batch_size >= 64 else 8

    if num_train_steps is None:
      num_train_steps = _select_link_num_train_steps(
          edge_counts.train,
          batch_size,
          num_sampling_edgesets=num_sampling_edgesets,
          time_aware=time_aware,
      )
    if num_valid_steps is None:
      num_valid_steps = max(
          _MIN_AUTO_VALID_STEPS, 64 // max(1, batch_size)
      )
    if valid_every_n_steps is None:
      if num_train_steps < 50:
        valid_every_n_steps = max(1, num_train_steps)
      else:
        valid_every_n_steps = min(
            num_train_steps, max(50, min(500, num_train_steps // 10))
        )

    effective_warmup_steps = _resolve_warmup_steps(
        warmup_steps, num_train_steps
    )
    effective_message_aggregation = common.resolve_message_aggregation(
        architecture, message_aggregation
    )

    hparams = HParam(
        max_training_time_seconds=max_training_time_seconds,
        num_train_steps=num_train_steps,
        num_sampling_hops=num_sampling_hops,
        sampling_width=sampling_width,
        batch_size=batch_size,
        node_embedding_dim=node_embedding_dim,
        learning_rate=learning_rate,
        dropout=dropout,
        opt_weight_decay=weight_decay,
        warmup_steps=effective_warmup_steps,
        gradient_clip_norm=gradient_clip_norm,
        padding_margin=padding_margin,
        random_seed=random_seed,
        num_layers=num_layers,
        num_negative_nodes=num_negative_nodes,
        message_passing_on_target_edgeset=message_passing_on_target_edgeset,
        negative_edges=negative_edges,
        random_walk_num_walks_per_negative=random_walk_num_walks_per_negative,
        strict_temporal_target_masking=time_aware,
        message_aggregation=effective_message_aggregation,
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
        sampling_schema=sampling_schema,
        shared_normalizer=link_prediction_dataset.normalizer_configs_equal(
            train_live.source_normalizer.config,
            train_live.target_normalizer.config,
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

    def host_sample_to_batch(
        batch: link_prediction_dataset.GNNLinkDatasetPreparatorSample,
    ) -> Batch:
      return Batch(
          positive_source_graph=jax_lib.graph_to_jax_graph(
              batch.positive_source_graph
          ),
          positive_target_graph=jax_lib.graph_to_jax_graph(
              batch.positive_target_graph
          ),
          negative_target_graph=jax_lib.graph_to_jax_graph(
              batch.negative_target_graph
          ),
          positive_source_offset=jnp.asarray(
              batch.positive_source_offsets[source_nodeset][:-1]
          ),
          positive_target_offset=jnp.asarray(
              batch.positive_target_offsets[target_nodeset][:-1]
          ),
          negative_target_offset=jnp.asarray(
              batch.negative_target_offsets[target_nodeset][:-1]
          ),
          positive_target_node_idxs=(
              jnp.asarray(batch.positive_target_node_idxs, dtype=jnp.int32)
              if batch.positive_target_node_idxs is not None
              else None
          ),
          negative_target_node_idxs=(
              jnp.asarray(batch.negative_target_node_idxs, dtype=jnp.int32)
              if batch.negative_target_node_idxs is not None
              else None
          ),
      )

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
          positive_target_node_idxs=batch.positive_target_node_idxs,
          negative_target_node_idxs=batch.negative_target_node_idxs,
      )

    def compute_loss(
        output: tuple[jax.Array, jax.Array], batch: Batch
    ) -> tuple[jax.Array, dict[str, jax.Array | np.ndarray]]:
      pos_logits, neg_logits = output
      loss = _compute_link_bce_loss(
          pos_logits,
          neg_logits,
          batch.positive_target_node_idxs,
          batch.negative_target_node_idxs,
      )
      ranking_metrics = evaluation.compute_ranking_metrics(
          pos_logits, neg_logits
      )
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

      can_cache_valid_on_host = (
          not valid_dataset.cache_normalized_features
          or valid_dataset.get_live().normalized_source_graph is not None
      )
      if cache_valid_dataset and can_cache_valid_on_host:

        def raw_valid_iterator_fn() -> (
            Iterator[link_prediction_dataset.GNNLinkDatasetPreparatorSample]
        ):
          valid_generator = valid_dataset.generate()
          if num_valid_steps is not None:
            valid_generator = itertools.islice(valid_generator, num_valid_steps)
          yield from valid_generator

        cached_host_valid_fn = training.cache_valid_dataset(
            raw_valid_iterator_fn,
            num_examples=valid_dataset.num_edge_in_seed_edgeset(),
            batch_size=valid_dataset.batch_size,
            drop_remainder=valid_dataset.drop_remainder,
            num_valid_steps=num_valid_steps,
            verbose=verbose,
        )

        def valid_dataset_iterator_fn() -> Iterator[Batch]:
          for sample in cached_host_valid_fn():
            yield host_sample_to_batch(sample)

      else:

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
            edge_neighbor_generator=train_dataset.edge_neighbor_generator,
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

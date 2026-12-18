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

"""Shared batched subgraph sampling and normalization helpers for inference."""

from collections.abc import Collection, Iterable, Iterator, Sequence
import dataclasses

from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import jax as jax_lib
from dgf.src.learning.ten_lines import common
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util
import jax
import jax.numpy as jnp
import numpy as np
import tqdm

PREDICT_PREFETCH_SIZE = 2
_HOST_COLLECT_FLUSH_BATCHES = 32
_RAW_CREATION_TIME_FEATURE = "#raw_creation_time"


def pad_seed_offsets(offsets: np.ndarray, padded_size: int) -> jax.Array:
  """Pads 1D seed offsets to a fixed length so JAX compiles a single shape."""
  num_seeds = len(offsets)
  if num_seeds == padded_size:
    return jnp.asarray(offsets, dtype=jnp.int32)
  padded = np.zeros(padded_size, dtype=np.int32)
  padded[:num_seeds] = offsets
  return jnp.asarray(padded)


def should_cache_normalized_features(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    *,
    normalizers: Sequence[normalize_lib.GraphNormalizer],
    padded_nodes_per_batch: int,
    batch_size: int,
    num_examples: int,
    temporal_sampling: bool,
    num_cached_graphs: int,
    allow_temporal_edge_only: bool,
) -> bool:
  """Tests if normalizing the entire graph once is valid and worthwhile."""
  if temporal_sampling and not allow_temporal_edge_only:
    return False
  has_temporal_node_timestamps = temporal_sampling and bool(
      temporal_util.nodeset_timestamp_features(schema)
  )
  has_empty_edgeset_with_features = any(
      not graph.edge_sets[edgeset_name].num_edges()
      for normalizer in normalizers
      for edgeset_name, edgeset_schema in normalizer.output_schema().edge_sets.items()
      if edgeset_schema.features
  )
  if (
      num_examples <= batch_size
      or any(
          "seed_timestamps" in normalizer.accepted_kwargs
          for normalizer in normalizers
      )
      or has_temporal_node_timestamps
      or has_empty_edgeset_with_features
      or temporal_util.schema_has_timeseries_features(schema)
      or any(
          not graph.node_sets[nodeset_name].num_nodes
          for nodeset_name in schema.node_sets
      )
  ):
    # Pre-normalizing is either invalid (seed-relative or temporal node
    # features, or empty sets) or slower than per-batch normalization.
    return False
  num_graph_nodes = sum(
      graph.node_sets[nodeset_name].num_nodes or 0
      for nodeset_name in schema.node_sets
  )
  num_sampled_nodes = num_examples * padded_nodes_per_batch / batch_size
  return num_sampled_nodes >= num_cached_graphs * num_graph_nodes


def prepare_prenormalized_graph(
    graph: in_memory_graph.InMemoryGraph,
    normalizer: normalize_lib.GraphNormalizer,
    normalized_schema: schema_lib.GraphSchema,
    sampling_schema: schema_lib.GraphSchema,
    *,
    temporal_sampling: bool,
) -> tuple[in_memory_graph.InMemoryGraph, schema_lib.GraphSchema]:
  """Normalizes the full graph once and attaches edge timestamps if needed."""
  norm_graph = normalizer.normalize_numpy(graph)
  if not temporal_sampling:
    return norm_graph, normalized_schema

  # Keep normalized edge features and attach raw creation timestamps under a
  # dedicated internal key so temporal filtering works without colliding with
  # normalized features.
  edgeset_ts_features = temporal_util.edgeset_timestamp_features(
      sampling_schema
  )
  temporal_edge_sets = {}
  temporal_edge_schemas = {}
  for edgeset_name, edgeset_schema in sampling_schema.edge_sets.items():
    norm_edge_set = norm_graph.edge_sets[edgeset_name]
    norm_edge_schema = normalized_schema.edge_sets[edgeset_name]
    edge_features = dict(norm_edge_set.features)
    schema_features = dict(norm_edge_schema.features)
    ts_feature = edgeset_ts_features.get(edgeset_name)
    if ts_feature is not None:
      already_raw_creation_time = (
          ts_feature in schema_features
          and schema_features[ts_feature].is_creation_time
      )
      if not already_raw_creation_time:
        # Preserve raw timestamps for temporal filtering alongside normalized
        # edge features.
        edge_features[_RAW_CREATION_TIME_FEATURE] = graph.edge_sets[
            edgeset_name
        ].features[ts_feature]
        schema_features[_RAW_CREATION_TIME_FEATURE] = edgeset_schema.features[
            ts_feature
        ]
    temporal_edge_sets[edgeset_name] = in_memory_graph.InMemoryEdgeSet(
        adjacency=graph.edge_sets[edgeset_name].adjacency,
        features=edge_features,
    )
    temporal_edge_schemas[edgeset_name] = dataclasses.replace(
        edgeset_schema, features=schema_features
    )
  return (
      dataclasses.replace(norm_graph, edge_sets=temporal_edge_sets),
      dataclasses.replace(normalized_schema, edge_sets=temporal_edge_schemas),
  )


def collect_arrays_on_host(
    arrays: Iterable[jax.Array | np.ndarray],
    *,
    empty_shape: tuple[int, ...],
    dtype: np.dtype | type[np.floating] = np.float32,
    flush_every_n_batches: int = _HOST_COLLECT_FLUSH_BATCHES,
) -> np.ndarray:
  """Concatenates device or host batch arrays on host with bounded device RAM."""
  host_chunks: list[np.ndarray] = []
  device_buffer: list[jax.Array] = []

  def _flush_device_buffer() -> None:
    if not device_buffer:
      return
    if len(device_buffer) == 1:
      host_chunks.append(np.asarray(device_buffer[0], dtype=dtype))
    else:
      host_chunks.append(
          np.asarray(jnp.concatenate(device_buffer, axis=0), dtype=dtype)
      )
    device_buffer.clear()

  for arr in arrays:
    if isinstance(arr, np.ndarray):
      _flush_device_buffer()
      host_chunks.append(arr.astype(dtype, copy=False))
    else:
      device_buffer.append(arr)
      if len(device_buffer) >= flush_every_n_batches:
        _flush_device_buffer()
  _flush_device_buffer()

  if not host_chunks:
    return np.zeros(empty_shape, dtype=dtype)
  if len(host_chunks) == 1:
    return host_chunks[0]
  return np.concatenate(host_chunks, axis=0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class NormalizedBatch:
  """A normalized merged (sub-)batch ready for core model evaluation.

  Attributes:
    normalized_merged_graph: The merged and normalized `InMemoryGraph` in numpy
      format.
    merged_seed_node_idxs: The indices of the seed nodes inside
      `normalized_merged_graph`.
    jax_batch: Tuple `(jax_normalized_merged_graph, jax_merged_seed_node_idxs)`
      ready to pass to `apply_core_model`.
    batch_seed_node_idxs: Indices of the seed nodes in the input graph, or
      `None` when normalizing pre-sampled subgraphs where input-graph indices
      are unknown.
  """

  normalized_merged_graph: in_memory_graph.InMemoryGraph
  merged_seed_node_idxs: np.ndarray
  jax_batch: tuple[jax_in_memory_graph.JaxInMemoryGraph, jax.Array]
  batch_seed_node_idxs: np.ndarray | None = None


def resolve_normalizer_timestamp_feature(
    normalizer: normalize_lib.GraphNormalizer,
    schema: schema_lib.GraphSchema,
    target_nodeset: str,
) -> str | None:
  """Returns the creation-time feature name if `normalizer` requires `seed_timestamps`."""
  if "seed_timestamps" not in normalizer.accepted_kwargs:
    # Normalizer does not use seed timestamps, nothing to resolve.
    return None
  timestamp_feature = temporal_util.creation_time_feature_name(
      schema.node_sets[target_nodeset].features
  )
  if timestamp_feature is None:
    raise ValueError(
        f"The target nodeset '{target_nodeset}' must have a creation time"
        " feature when the normalizer requires seed_timestamps."
    )
  return timestamp_feature


def normalize_merged_graph(
    merged_graph: in_memory_graph.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    *,
    schema: schema_lib.GraphSchema,
    normalizer: normalize_lib.GraphNormalizer,
    target_nodeset: str,
    timestamp_feature: str | None = None,
    seed_timestamps: np.ndarray | None = None,
) -> in_memory_graph.InMemoryGraph:
  """Normalizes a merged batch sample, expanding seed timestamps if required."""
  normalizer_kwargs = {}
  if "seed_timestamps" in normalizer.accepted_kwargs:
    if seed_timestamps is None:
      if timestamp_feature is None:
        timestamp_feature = resolve_normalizer_timestamp_feature(
            normalizer=normalizer,
            schema=schema,
            target_nodeset=target_nodeset,
        )
      assert timestamp_feature is not None
      # sentinel_offset=True produces N+1 offsets; omit trailing sentinel offset.
      seed_node_idxs = merge_offsets[target_nodeset][:-1]
      seed_timestamps = np.asarray(
          merged_graph.node_sets[target_nodeset].features[timestamp_feature][
              seed_node_idxs
          ]
      ).reshape(-1)
    normalizer_kwargs["seed_timestamps"] = (
        temporal_util.expand_batch_seed_timestamps(
            sample=merged_graph,
            merge_offsets=merge_offsets,
            schema=schema,
            seed_timestamps=seed_timestamps,
        )
    )
  return normalizer.normalize_numpy(merged_graph, **normalizer_kwargs)


def merged_graph_to_normalized_batch(
    merged_graph: in_memory_graph.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    *,
    schema: schema_lib.GraphSchema,
    normalizer: normalize_lib.GraphNormalizer,
    target_nodeset: str,
    batch_seed_node_idxs: np.ndarray | None = None,
    timestamp_feature: str | None = None,
    seed_timestamps: np.ndarray | None = None,
    padded_seed_count: int | None = None,
) -> NormalizedBatch:
  """Normalizes an already-merged sub-batch and converts it to a NormalizedBatch."""
  normalized_merged = normalize_merged_graph(
      merged_graph,
      merge_offsets,
      schema=schema,
      normalizer=normalizer,
      target_nodeset=target_nodeset,
      timestamp_feature=timestamp_feature,
      seed_timestamps=seed_timestamps,
  )
  return _to_normalized_batch(
      normalized_merged,
      merge_offsets,
      target_nodeset=target_nodeset,
      batch_seed_node_idxs=batch_seed_node_idxs,
      padded_seed_count=padded_seed_count,
  )


def _to_normalized_batch(
    normalized_merged: in_memory_graph.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    *,
    target_nodeset: str,
    batch_seed_node_idxs: np.ndarray | None,
    padded_seed_count: int | None,
) -> NormalizedBatch:
  """Converts a merged and normalized sub-batch to a NormalizedBatch."""
  # sentinel_offset=True produces N+1 offsets; omit trailing sentinel offset.
  merged_seed_node_idxs = merge_offsets[target_nodeset][:-1]
  normalized_merged_jax = jax_lib.graph_to_jax_graph(normalized_merged)
  if padded_seed_count is not None:
    jax_seed_node_idxs = pad_seed_offsets(
        merged_seed_node_idxs, padded_seed_count
    )
  else:
    jax_seed_node_idxs = jnp.asarray(merged_seed_node_idxs)
  return NormalizedBatch(
      normalized_merged_graph=normalized_merged,
      merged_seed_node_idxs=merged_seed_node_idxs,
      jax_batch=(normalized_merged_jax, jax_seed_node_idxs),
      batch_seed_node_idxs=batch_seed_node_idxs,
  )


def sample_normalized_sub_batches(
    sampler: in_memory_sampler_lib.Sampler,
    seed_node_idxs: np.ndarray,
    *,
    schema: schema_lib.GraphSchema,
    normalizer: normalize_lib.GraphNormalizer,
    target_nodeset: str,
    temporal_sampling: bool,
    is_normalized: bool,
    seed_timestamps: np.ndarray | None,
    masked_edge_idxs: np.ndarray | None,
    timestamp_feature: str | None,
    padded_seed_count: int | None,
) -> list[NormalizedBatch]:
  """Samples and converts one batch of seeds into NormalizedBatch chunks."""
  batches: list[NormalizedBatch] = []
  for (
      merged_graph,
      merge_offsets,
      sub_slice,
  ) in sampler.sample_merged_sub_batches(
      seed_node_idxs,
      seed_timestamps=seed_timestamps,
      masked_edge_idxs=masked_edge_idxs,
      skip_overflow_padding_error=False,
      split_overflow_padding_error=True,
  ):
    sub_seed_idxs = seed_node_idxs[sub_slice]
    if is_normalized:
      if temporal_sampling and any(
          _RAW_CREATION_TIME_FEATURE in edge_set.features
          for edge_set in merged_graph.edge_sets.values()
      ):
        # Drop only the internal raw creation timestamps attached for temporal
        # filtering while preserving normalized edge features.
        normalized_graph = dataclasses.replace(
            merged_graph,
            edge_sets={
                name: (
                    dataclasses.replace(
                        edge_set,
                        features={
                            feature_name: feature_value
                            for feature_name, feature_value in edge_set.features.items()
                            if feature_name != _RAW_CREATION_TIME_FEATURE
                        },
                    )
                    if _RAW_CREATION_TIME_FEATURE in edge_set.features
                    else edge_set
                )
                for name, edge_set in merged_graph.edge_sets.items()
            },
        )
      else:
        normalized_graph = merged_graph
      batches.append(
          _to_normalized_batch(
              normalized_graph,
              merge_offsets,
              target_nodeset=target_nodeset,
              batch_seed_node_idxs=sub_seed_idxs,
              padded_seed_count=padded_seed_count,
          )
      )
    else:
      sub_timestamps = (
          seed_timestamps[sub_slice] if seed_timestamps is not None else None
      )
      batches.append(
          merged_graph_to_normalized_batch(
              merged_graph,
              merge_offsets,
              schema=schema,
              normalizer=normalizer,
              target_nodeset=target_nodeset,
              batch_seed_node_idxs=sub_seed_idxs,
              timestamp_feature=timestamp_feature,
              seed_timestamps=sub_timestamps,
              padded_seed_count=padded_seed_count,
          )
      )
  return batches


def generate_normalized_batches(
    graph: in_memory_graph.InMemoryGraph,
    seed_node_idxs: common.SeedNodeIdxs,
    *,
    schema: schema_lib.GraphSchema,
    sampling_plan: sampling_config_lib.SamplingPlan,
    padding: padding_data_lib.Padding,
    normalizer: normalize_lib.GraphNormalizer,
    target_nodeset: str,
    batch_size: int,
    random_seed: int | None,
    temporal_sampling: bool = False,
    sampler_schema: schema_lib.GraphSchema | None = None,
    verbose: int = 2,
    progress_bar_desc: str = "Inference",
    is_normalized: bool = False,
    seed_timestamps: np.ndarray | None = None,
    padded_seed_count: int | None = None,
    strict_causal_edgesets: Collection[str] | None = None,
) -> Iterator[NormalizedBatch]:
  """Samples, merges, and normalizes sub-batches from an InMemoryGraph.

  Splits batches that overflow padding into smaller sub-batches so that no
  seed node is dropped during inference.

  Args:
    graph: The full input graph.
    seed_node_idxs: Seed node indices in target_nodeset.
    schema: The full graph schema (used for timestamp resolution and seed
      timestamp expansion).
    sampling_plan: The neighborhood sampling plan.
    padding: The padding specification for merged batches.
    normalizer: The fitted GraphNormalizer.
    target_nodeset: The target nodeset name.
    batch_size: Maximum number of seed nodes per merged batch.
    random_seed: Seed of the neighborhood sampling. If None, the sampling
      differs at each call.
    temporal_sampling: Whether temporal neighborhood sampling is enabled.
    sampler_schema: Optional schema passed to create_sampler (e.g. without the
      target label column during label-free inference). Defaults to schema.
    verbose: Verbosity level (>= 2 shows a tqdm progress bar).
    progress_bar_desc: Description shown on the tqdm progress bar.
    is_normalized: If true, the features of graph are already normalized (and
      sampler_schema is the normalized schema).
    seed_timestamps: Optional explicit 1D timestamps per seed node. When None
      and temporal_sampling is True, timestamps are read from the target nodeset
      creation time feature.
    padded_seed_count: Optional static length to pad JAX seed offsets to.
    strict_causal_edgesets: Optional edge sets filtered strictly before
      seed_timestamps without shifting their returned feature values.

  Yields:
    NormalizedBatch instances in seed-node order.
  """
  if sampler_schema is None:
    sampler_schema = schema

  timestamp_feature = None
  if temporal_sampling and seed_timestamps is None:
    timestamp_feature = temporal_util.creation_time_feature_name(
        schema.node_sets[target_nodeset].features
    )
    if timestamp_feature is None:
      raise ValueError(
          f"The target nodeset '{target_nodeset}' must have a creation time"
          " feature when temporal_sampling=True."
      )

  normalizer_timestamp_feature = (
      None
      if seed_timestamps is not None
      else resolve_normalizer_timestamp_feature(
          normalizer=normalizer,
          schema=schema,
          target_nodeset=target_nodeset,
      )
  )

  np_seed_node_idxs = np.asarray(seed_node_idxs)
  if len(np_seed_node_idxs) == 0:
    return

  sampler = in_memory_sampler_lib.create_sampler(
      graph=graph,
      plan=sampling_plan,
      schema=sampler_schema,
      batch_size=batch_size,
      padding=padding,
      seed=random_seed,
      strict_causal_edgesets=strict_causal_edgesets,
  )

  batch_indices_generator = util.batch_indices_generator(
      np.arange(len(np_seed_node_idxs)),
      batch_size=batch_size,
      drop_remainder=False,
      shuffle=False,
  )

  if verbose >= 2:
    batch_indices_generator = tqdm.tqdm(
        batch_indices_generator,
        desc=progress_bar_desc,
        total=util.num_batches(
            np_seed_node_idxs,
            batch_size=batch_size,
            drop_remainder=False,
        ),
    )

  for batch_indices in batch_indices_generator:
    batch_seed_node_idxs = np_seed_node_idxs[batch_indices]
    batch_seed_timestamps = None
    if seed_timestamps is not None:
      batch_seed_timestamps = seed_timestamps[batch_indices]
    elif temporal_sampling:
      assert timestamp_feature is not None
      timestamps = graph.node_sets[target_nodeset].features[timestamp_feature]
      batch_seed_timestamps = np.asarray(
          timestamps[batch_seed_node_idxs]
      ).reshape(-1)

    yield from sample_normalized_sub_batches(
        sampler,
        batch_seed_node_idxs,
        schema=schema,
        normalizer=normalizer,
        target_nodeset=target_nodeset,
        temporal_sampling=temporal_sampling,
        is_normalized=is_normalized,
        seed_timestamps=batch_seed_timestamps,
        masked_edge_idxs=None,
        timestamp_feature=normalizer_timestamp_feature,
        padded_seed_count=padded_seed_count,
    )


def generate_normalized_batches_from_samples(
    graph_samples: Iterator[in_memory_graph.InMemoryGraph],
    *,
    schema: schema_lib.GraphSchema,
    padding: padding_data_lib.Padding,
    normalizer: normalize_lib.GraphNormalizer,
    target_nodeset: str,
    batch_size: int,
    num_steps: int | None = None,
    verbose: int = 0,
    progress_bar_desc: str = "Evaluation",
) -> Iterator[NormalizedBatch]:
  """Merges and normalizes batches from an iterator of pre-sampled subgraphs.

  Args:
    graph_samples: An iterator of individual subgraph samples.
    schema: The graph schema.
    padding: The padding specification for merged batches.
    normalizer: The fitted `GraphNormalizer`.
    target_nodeset: The target nodeset name.
    batch_size: Maximum number of samples per merged batch.
    num_steps: Optional maximum number of samples to consume from
      `graph_samples` (passed as `total` to tqdm when `verbose >= 2`).
    verbose: Verbosity level (`>= 2` shows a tqdm progress bar).
    progress_bar_desc: Description shown on the tqdm progress bar.

  Yields:
    `NormalizedBatch` instances in sample order.
  """
  graph_merger = merge_lib.GraphMerger(
      schema=schema,
      padding=padding,
  )
  iterator = graph_samples
  if verbose >= 2:
    iterator = tqdm.tqdm(iterator, desc=progress_bar_desc, total=num_steps)

  normalizer_timestamp_feature = resolve_normalizer_timestamp_feature(
      normalizer=normalizer,
      schema=schema,
      target_nodeset=target_nodeset,
  )

  def _merge_and_normalize(
      samples: list[in_memory_graph.InMemoryGraph],
  ) -> Iterator[NormalizedBatch]:
    for (
        merged_graph,
        merge_offsets,
        _,
    ) in graph_merger.merge_sub_batches(
        samples,
        skip_overflow_padding_error=False,
        split_overflow_padding_error=True,
    ):
      yield merged_graph_to_normalized_batch(
          merged_graph,
          merge_offsets,
          schema=schema,
          normalizer=normalizer,
          target_nodeset=target_nodeset,
          timestamp_feature=normalizer_timestamp_feature,
      )

  batch = []
  for sample in iterator:
    batch.append(sample)
    if len(batch) == batch_size:
      yield from _merge_and_normalize(batch)
      batch = []
  if batch:
    yield from _merge_and_normalize(batch)

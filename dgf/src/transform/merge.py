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

"""Batching of graphs for training."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import dataclasses
from typing import TypeVar

from dgf.src.data import in_memory_graph
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.data import tf_in_memory_graph
from dgf.src.transform import timeseries_padding
from dgf.src.util import temporal as temporal_util
from dgf.src.util.weak_dep.weak_dep_tensorflow import tf
import numpy as np
import numpy.typing as npt

T = TypeVar("T")


class InsufficientPaddingError(ValueError):
  pass


def validate_padding(
    schema: schema_lib.GraphSchema, padding: padding_lib.Padding | None
):
  """Checks that `padding` only refers to node / edge sets of `schema`."""
  if padding is None:
    return
  unknown_node_sets = set(padding.node_sets) - set(schema.node_sets)
  if unknown_node_sets:
    raise ValueError(
        f"Padding specifies unknown node sets: {sorted(unknown_node_sets)}."
    )
  unknown_edge_sets = set(padding.edge_sets) - set(schema.edge_sets)
  if unknown_edge_sets:
    raise ValueError(
        f"Padding specifies unknown edge sets: {sorted(unknown_edge_sets)}."
    )


def padded_num_nodes(
    padding: padding_lib.Padding | None, node_set_name: str
) -> int | None:
  """Padded number of nodes of a node set, or None if it is not padded."""
  if padding and node_set_name in padding.node_sets:
    return padding.node_sets[node_set_name].num_nodes
  return None


def padded_num_edges(
    padding: padding_lib.Padding | None, edge_set_name: str
) -> int | None:
  """Padded number of edges of an edge set, or None if it is not padded."""
  if padding and edge_set_name in padding.edge_sets:
    return padding.edge_sets[edge_set_name].num_edges
  return None


def insufficient_node_padding_message(
    node_set_name: str, num_real_nodes: int, num_nodes: int
) -> str:
  return (
      f"Padding for node set '{node_set_name}' is insufficient."
      f" Required at least {num_real_nodes + 1} nodes (including the"
      f" sentinel node), but the padder only defines {num_nodes}."
  )


def insufficient_edge_padding_message(
    edge_set_name: str, num_real_edges: int, num_edges: int
) -> str:
  return (
      f"Padding for edge set '{edge_set_name}' is insufficient. "
      f"Required at least {num_real_edges} edges, but the padder only "
      f"defines {num_edges}."
  )


def missing_sentinel_message(
    edge_set_name: str, edge_set_schema: schema_lib.EdgeSchema
) -> str:
  return (
      f"Padding for edge set '{edge_set_name}' requires sentinel nodes"
      f" on both source '{edge_set_schema.source}' and target"
      f" '{edge_set_schema.target}', but one or both node sets are not"
      " padded with sentinel nodes."
  )


def merged_or_insufficient_padding_error(
    result: tuple[T | None, tuple[bool, str, int, int] | None],
) -> T:
  """Gets the output of a C++ merge, or raises an InsufficientPaddingError.

  Args:
    result: (merged, None), or (None, overflow) if the graphs do not fit in the
      padding. The overflow is: whether the set is a node set (or an edge set),
      the name of the set, the required number of nodes (including the sentinel
      node) or edges, and the padded number of nodes or edges.

  Returns:
    The merged value.
  """
  merged, overflow = result
  if overflow is None:
    assert merged is not None
    return merged
  is_node_set, set_name, required, padded = overflow
  if is_node_set:
    raise InsufficientPaddingError(
        insufficient_node_padding_message(set_name, required - 1, padded)
    )
  raise InsufficientPaddingError(
      insufficient_edge_padding_message(set_name, required, padded)
  )


def merge_range_sub_batches(
    merge_range: Callable[[int, int], T],
    begin: int,
    end: int,
    *,
    skip_overflow_padding_error: bool,
    split_overflow_padding_error: bool,
    on_skip_samples: Callable[[int], None] | None,
) -> Iterator[tuple[T, slice]]:
  """Merges the samples [begin, end) into sub-batches that fit in the padding.

  Args:
    merge_range: Merges the samples of a range given as (begin, end), and fails
      with an InsufficientPaddingError if they do not fit in the padding.
    begin: Index of the first sample to merge.
    end: Index after the last sample to merge.
    skip_overflow_padding_error: See GraphMerger.merge_sub_batches.
    split_overflow_padding_error: See GraphMerger.merge_sub_batches.
    on_skip_samples: See GraphMerger.merge_sub_batches.

  Yields:
    The output of merge_range for each sub-batch, and the slice of its samples.
  """
  try:
    merged = merge_range(begin, end)
  except InsufficientPaddingError:
    if split_overflow_padding_error and end - begin > 1:
      mid = begin + (end - begin) // 2
      for sub_begin, sub_end in ((begin, mid), (mid, end)):
        yield from merge_range_sub_batches(
            merge_range,
            sub_begin,
            sub_end,
            skip_overflow_padding_error=skip_overflow_padding_error,
            split_overflow_padding_error=split_overflow_padding_error,
            on_skip_samples=on_skip_samples,
        )
      return
    if not skip_overflow_padding_error:
      raise
    if on_skip_samples is not None:
      on_skip_samples(end - begin)
    return
  yield merged, slice(begin, end)


@dataclasses.dataclass(frozen=True)
class PaddedSizes:
  """Padded number of nodes / edges of the padded node / edge sets."""

  num_nodes: dict[str, int]
  num_edges: dict[str, int]


def padded_sizes(
    schema: schema_lib.GraphSchema, padding: padding_lib.Padding | None
) -> PaddedSizes:
  """Computes the padded sizes of the node / edge sets padded by a padding."""
  num_nodes = {}
  for node_set_name in schema.node_sets:
    node_set_num_nodes = padded_num_nodes(padding, node_set_name)
    if node_set_num_nodes is not None:
      num_nodes[node_set_name] = node_set_num_nodes

  num_edges = {}
  for edge_set_name, edge_set_schema in schema.edge_sets.items():
    edge_set_num_edges = padded_num_edges(padding, edge_set_name)
    if edge_set_num_edges is None:
      continue
    if (
        edge_set_schema.source not in num_nodes
        or edge_set_schema.target not in num_nodes
    ):
      raise ValueError(missing_sentinel_message(edge_set_name, edge_set_schema))
    num_edges[edge_set_name] = edge_set_num_edges
  return PaddedSizes(num_nodes=num_nodes, num_edges=num_edges)


def padding_edge_endpoints(
    num_padding_edges: int,
    num_nodes: int,
    num_real_nodes: int,
    dtype: npt.DTypeLike,
) -> np.ndarray:
  """Assigns one side of each padding edge to the padding nodes, round-robin.

  Args:
    num_padding_edges: Number of padding edges.
    num_nodes: Number of nodes, including the padding.
    num_real_nodes: Number of non-padding nodes.
    dtype: Dtype of the result.

  Returns:
    The node indices, shape [num_padding_edges].
  """
  num_padding_nodes = num_nodes - num_real_nodes
  assert num_padding_nodes >= 1
  return (
      num_nodes - 1 - np.arange(num_padding_edges) % num_padding_nodes
  ).astype(dtype)


def gather_rows_numpy(src: np.ndarray, idxs: np.ndarray, dst: np.ndarray):
  """Sets dst[:len(idxs)] = src[idxs] and pads the remaining rows of dst.

  The padding value is the same as the one used by `GraphMerger`: None for
  object arrays, b"" for bytes, and 0 otherwise.

  Args:
    src: The array to gather rows from.
    idxs: The row indices to gather.
    dst: The destination array. Should have at least len(idxs) rows.
  """
  num_idxs = len(idxs)
  np.take(src, idxs, axis=0, out=dst[:num_idxs])
  if dst.dtype == np.object_:
    dst[num_idxs:] = None
  else:
    dst[num_idxs:] = np.zeros((), dtype=dst.dtype)


class GraphMerger:
  """Merges multiple `InMemoryGraph` instances into a single graph.

  Graphs are concatenated sequentially. Node and edge indices from each graph
  are offset to prevent collisions in the merged graph.

  Padding nodes and edges are added according to the `padding` configuration.
  Padding edges connect, in round-robin, the padding nodes (a.k.a. sentinel
  nodes) of their source and target node sets. Therefore, ensure that each node
  set's padding size is at least one greater than the maximum number of nodes
  expected before padding.

  If `padding` is None, the edges/nodes are not padded.

  If `padding` is provided, but not large enough to encode all the graphs
  (e.g., the padding has space for 100 nodes but 120 nodes are provided),
  raises an `InsufficientPaddingError` exception.

  If `padding` is provided, sentinel nodes will addeds.

  Attributes:
    schema: The original input GraphSchema.
    padding: The padding configuration to apply.
    sentinel_offset: Where to include the offset of sentinel nodes / edges added
      for the padding. Only used when `padding` is set.
    schema_cache: Pre-computed timeseries schema cache.
  """

  def __init__(
      self,
      schema: schema_lib.GraphSchema,
      padding: padding_lib.Padding | None = None,
      sentinel_offset: bool = True,
      schema_cache: temporal_util.TimeseriesSchemaCache | None = None,
  ):
    self.schema = schema
    self.padding = padding
    self.sentinel_offset = sentinel_offset

    validate_padding(schema, padding)

    self._has_timeseries_padding = timeseries_padding.has_timeseries_padding(
        padding
    ) and temporal_util.schema_has_timeseries_features(schema)

    if self._has_timeseries_padding:
      assert padding is not None
      if schema_cache is None:
        schema_cache = temporal_util.extract_timeseries_schema_cache(schema)
      self._padded_schema = timeseries_padding.pad_timeseries_schema(
          schema,
          padding=padding,
          schema_cache=schema_cache,
      )
    else:
      self._padded_schema = schema

    self.schema_cache = schema_cache

  def output_schema(self) -> schema_lib.GraphSchema:
    """Returns the schema of the merged graph."""
    return self._padded_schema

  def __call__(
      self,
      graphs: list[in_memory_graph.InMemoryGraph],
  ) -> tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray]]:
    """Merges a list of graphs into a single graph.

    Args:
      graphs: A list of graphs to merge.

    Returns:
      A tuple containing:
        - The merged `InMemoryGraph`.
        - A dictionary mapping each node set name to a NumPy array. The array
          at `node_set_offsets[node_set_name][i]` contains the starting node
          index of the `i`-th graph from the input `graphs` list within the
          merged graph's node set named `node_set_name`. If
          sentinel_offset=True, assuming the `graphs` contains `n` values, all
          the `node_set_offsets[node_set_name]` will contain `n+1` values. This
          extra value represents the fake node used to pad edges. If
          sentinel_offset=False, the `node_set_offsets[node_set_name]` will
          contain `n` values.
    """
    if not graphs:
      return in_memory_graph.InMemoryGraph({}, {}), {}

    if self._has_timeseries_padding:
      assert self.padding is not None
      # TODO(simonmeierhans): Avoid additional memory copy for timeseries
      # padding.
      graphs = [
          timeseries_padding.pad_timeseries_graph(
              graph,
              self.schema,
              padding=self.padding,
              schema_cache=self.schema_cache,
          )
          for graph in graphs
      ]

    schema = self._padded_schema
    padding = self.padding
    sentinel_offset = self.sentinel_offset

    # TODO(gbm): Failure / warning / crop if the padding is not enought.
    # TODO(gbm): TF compatible.
    # TODO(gbm): Make padding optionnal.
    # TODO(gbm): Implement the graph merging in c++ as part of the sampler.

    # Index of the first node of each graph in the merged graph, for each
    # nodeset.
    node_set_offsets: dict[str, np.ndarray] = {}
    for node_set_name in schema.node_sets:
      num_nodes = [graph.node_sets[node_set_name].num_nodes for graph in graphs]
      offsets = np.cumsum(np.array(num_nodes, dtype=np.int32))
      node_set_offsets[node_set_name] = np.insert(offsets, 0, 0)

    # Determine the edgeset offsets.
    # Index of the first edge of each graph in the merged graph, for each
    # nodeset.
    edge_set_offsets: dict[str, np.ndarray] = {}
    for edge_set_name in schema.edge_sets:
      num_edges = [
          graph.edge_sets[edge_set_name].adjacency.shape[1] for graph in graphs
      ]
      offsets = np.cumsum(np.array(num_edges, dtype=np.int32))
      edge_set_offsets[edge_set_name] = np.insert(offsets, 0, 0)

    # Merge the nodesets + some more nodeset related compute.
    # (num_nodes, num_real_nodes) of the padded node sets.
    node_set_sentinel_info: dict[str, tuple[int, int]] = {}
    merged_node_sets: dict[str, in_memory_graph.InMemoryNodeSet] = {}
    for node_set_name, node_set_schema in schema.node_sets.items():
      merged_features = {}
      node_offsets = node_set_offsets[node_set_name]
      # Note: node_offsets[-1] is the number of real nodes
      num_real_nodes = node_offsets[-1]
      num_sentinel_nodes = 0

      target_num_nodes = padded_num_nodes(padding, node_set_name)

      # Pad the nodeset with sentinel nodes if a padding configuration is
      # provided.
      if target_num_nodes is not None:
        num_nodes = target_num_nodes
        # Note: node_offsets[-1] is the number of real nodes
        num_sentinel_nodes = num_nodes - num_real_nodes
        node_set_sentinel_info[node_set_name] = (
            int(num_nodes),
            int(num_real_nodes),
        )
        if num_sentinel_nodes < 1:
          raise InsufficientPaddingError(
              insufficient_node_padding_message(
                  node_set_name, num_real_nodes, num_nodes
              )
          )
      else:
        num_nodes = num_real_nodes

      for feature_name, _ in node_set_schema.features.items():
        # Collect the feature values
        merged_values = [
            graph.node_sets[node_set_name].features[feature_name]
            for graph in graphs
        ]

        if target_num_nodes is not None:
          # Create a feature padding item
          first_value = merged_values[0]
          padding_shape = list(first_value.shape)
          padding_shape[0] = num_sentinel_nodes

          if first_value.dtype.type is np.bytes_:
            padding_item = np.full(padding_shape, b"", dtype=first_value.dtype)
          elif first_value.dtype == np.object_:
            padding_item = np.empty(padding_shape, dtype=np.object_)
          else:
            padding_item = np.zeros(
                shape=padding_shape, dtype=first_value.dtype
            )
          merged_values.append(padding_item)

        # Merge together the feature of all the graphs (+ the padding).
        merged_features[feature_name] = np.concatenate(merged_values, axis=0)

      merged_node_sets[node_set_name] = in_memory_graph.InMemoryNodeSet(
          features=merged_features,
          num_nodes=num_nodes,
      )

    # Merge the edges
    merged_edge_sets: dict[str, in_memory_graph.InMemoryEdgeSet] = {}
    for edge_set_name, edge_set_schema in schema.edge_sets.items():
      merged_features = {}
      # Collect the adjacency of all the graph and apply the offset.
      merged_adjacency = []
      for graph_idx, graph in enumerate(graphs):
        adjacency = graph.edge_sets[edge_set_name].adjacency
        adjacency_offset = np.array([
            [node_set_offsets[edge_set_schema.source][graph_idx]],
            [node_set_offsets[edge_set_schema.target][graph_idx]],
        ])
        merged_adjacency.append(adjacency + adjacency_offset)

      edge_offsets = edge_set_offsets[edge_set_name]
      num_real_edges = edge_offsets[-1]
      num_padding = 0

      target_num_edges = padded_num_edges(padding, edge_set_name)

      # Pad the edgeset with sentinel edges if a padding configuration is
      # provided.
      if target_num_edges is not None:
        num_edges = target_num_edges
        num_padding = num_edges - num_real_edges
        if num_padding < 0:
          raise InsufficientPaddingError(
              insufficient_edge_padding_message(
                  edge_set_name, num_real_edges, num_edges
              )
          )

        # Add padding edges pointing to sentinel nodes.
        if (
            edge_set_schema.source not in node_set_sentinel_info
            or edge_set_schema.target not in node_set_sentinel_info
        ):
          raise ValueError(
              missing_sentinel_message(edge_set_name, edge_set_schema)
          )
        adj_dtype = graphs[0].edge_sets[edge_set_name].adjacency.dtype
        padding_block = np.stack([
            padding_edge_endpoints(
                num_padding,
                *node_set_sentinel_info[node_set],
                adj_dtype,
            )
            for node_set in (edge_set_schema.source, edge_set_schema.target)
        ])
        merged_adjacency.append(padding_block)

      for feature_name, _ in edge_set_schema.features.items():
        # TODO(simonmeierhans): Remove this check once the sampler supports
        # edge features. Subgraphs from samplers currently omit edge features.
        if feature_name not in graphs[0].edge_sets[edge_set_name].features:
          continue
        # Collect the feature values
        merged_values = [
            graph.edge_sets[edge_set_name].features[feature_name]
            for graph in graphs
        ]

        if target_num_edges is not None:
          # Create a feature padding item
          first_value = merged_values[0]
          padding_shape = list(first_value.shape)
          padding_shape[0] = num_padding

          if first_value.dtype.type is np.bytes_:
            padding_item = np.full(padding_shape, b"", dtype=first_value.dtype)
          elif first_value.dtype == np.object_:
            padding_item = np.empty(padding_shape, dtype=np.object_)
          else:
            padding_item = np.zeros(
                shape=padding_shape, dtype=first_value.dtype
            )
          merged_values.append(padding_item)

        # Merge together the feature of all the graphs (+ the padding).
        merged_features[feature_name] = np.concatenate(merged_values, axis=0)

      # Merge all the adjacencies + padding.
      merged_adjacency = np.concatenate(merged_adjacency, axis=1)

      merged_edge_sets[edge_set_name] = in_memory_graph.InMemoryEdgeSet(
          adjacency=merged_adjacency,
          features=merged_features,
      )

    if not sentinel_offset:
      node_set_offsets = {k: v[:-1] for k, v in node_set_offsets.items()}

    return (
        in_memory_graph.InMemoryGraph(merged_node_sets, merged_edge_sets),
        node_set_offsets,
    )

  def merge_sub_batches(
      self,
      graph_samples: list[in_memory_graph.InMemoryGraph],
      skip_overflow_padding_error: bool = False,
      split_overflow_padding_error: bool = False,
      start_idx: int = 0,
      on_skip_samples: Callable[[int], None] | None = None,
  ) -> Iterator[
      tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray], slice]
  ]:
    """Merges graph samples into sub-batches, handling padding overflow.

    Args:
      graph_samples: The list of graph samples to merge.
      skip_overflow_padding_error: If True, skips a batch (or single sample when
        `split_overflow_padding_error=True`) that exceeds padding instead of
        raising `InsufficientPaddingError`.
      split_overflow_padding_error: If True, recursively splits `graph_samples`
        in two when `InsufficientPaddingError` is raised until the sub-batches
        fit within the padding.
      start_idx: The starting index of `graph_samples` within the caller's
        batch, used to construct the returned `slice(start_idx, start_idx +
        len)`.
      on_skip_samples: Optional callback invoked with the number of skipped
        samples whenever a sub-batch is skipped due to padding overflow.

    Yields:
      Tuples `(merged_graph, merge_offsets, sub_slice)` where `sub_slice` is a
      `slice` indexing the corresponding elements in the original batch.
    """
    for (merged_graph, merge_offsets), sub_slice in merge_range_sub_batches(
        lambda begin, end: self(
            graph_samples[begin - start_idx : end - start_idx]
        ),
        start_idx,
        start_idx + len(graph_samples),
        skip_overflow_padding_error=skip_overflow_padding_error,
        split_overflow_padding_error=split_overflow_padding_error,
        on_skip_samples=on_skip_samples,
    ):
      yield merged_graph, merge_offsets, sub_slice


def create_padding_item(value, num_padding_items):
  """Creates a padding item for a given value."""
  if isinstance(value, tf.RaggedTensor):
    padding_flat_shape = tf.concat(
        [[0], tf.shape(value.flat_values)[1:]], axis=0
    )
    if value.dtype == tf.string:
      padding_flat_values = tf.fill(padding_flat_shape, "")
    else:
      padding_flat_values = tf.zeros(padding_flat_shape, dtype=value.dtype)

    padding_row_splits = tf.zeros(
        [num_padding_items + 1], dtype=value.row_splits.dtype
    )
    return tf.RaggedTensor.from_row_splits(
        values=padding_flat_values,
        row_splits=padding_row_splits,
    )
  else:
    padding_shape = tf.concat(
        [[num_padding_items], tf.shape(value)[1:]], axis=0
    )

    if value.dtype == tf.string:
      return tf.fill(padding_shape, "")
    else:
      return tf.zeros(padding_shape, dtype=value.dtype)


def _padding_edge_endpoints_tensorflow(
    num_padding_edges: tf.Tensor,
    num_nodes: int,
    num_real_nodes: tf.Tensor,
    dtype: tf.DType,
) -> tf.Tensor:
  """Computes `padding_edge_endpoints` with TensorFlow."""
  num_padding_nodes = tf.maximum(num_nodes - num_real_nodes, 1)
  endpoints = num_nodes - 1 - tf.range(num_padding_edges) % num_padding_nodes
  return tf.cast(endpoints, dtype)


def pad_graph_tensorflow(
    graph: tf_in_memory_graph.TFInMemoryGraph,
    schema: schema_lib.GraphSchema,
    padding: padding_lib.Padding,
) -> tf_in_memory_graph.TFInMemoryGraph:
  """Pads a TFInMemoryGraph with sentinels according to the padding.

  Similar to the padding implemented in GraphMerger with sentinel_offsets and
  padder, but work on TFInMemoryGraph instead of
  (Numpy)InMemoryGraphs.

  Args:
    graph: The graph to pad.
    schema: Graph schema.
    padding: The padding configuration to apply.

  Returns:
    The padded `TFInMemoryGraph`.
  """
  if temporal_util.schema_has_timeseries_features(schema):
    raise NotImplementedError(
        "pad_graph_tensorflow does not support timeseries padding yet."
    )

  assert padding.node_sets
  assert padding.edge_sets

  merged_node_sets: dict[str, tf_in_memory_graph.TFInMemoryNodeSet] = {}
  num_real_nodes_per_node_set: dict[str, tf.Tensor] = {}
  for node_set_name, node_set_schema in schema.node_sets.items():
    merged_features = {}
    node_set_padding = padding.node_sets[node_set_name]
    if node_set_padding.num_nodes is None:
      raise ValueError(
          f"Node set '{node_set_name}' does not have num_nodes defined in"
          " padding."
      )
    num_nodes = node_set_padding.num_nodes
    num_real_nodes = tf.cast(graph.node_sets[node_set_name].num_nodes, tf.int32)
    num_real_nodes_per_node_set[node_set_name] = num_real_nodes

    num_sentinel_nodes = num_nodes - num_real_nodes

    tf.debugging.assert_greater_equal(
        num_sentinel_nodes,
        1,
        message=f"Padding for node set '{node_set_name}' is insufficient.",
    )

    for feature_name, _ in node_set_schema.features.items():
      value = graph.node_sets[node_set_name].features[feature_name]
      padding_item = create_padding_item(value, num_sentinel_nodes)
      merged_feat = tf.concat([value, padding_item], axis=0)
      if not isinstance(merged_feat, tf.RaggedTensor):
        shape = merged_feat.shape.as_list()
        shape[0] = num_nodes
        merged_feat = tf.ensure_shape(merged_feat, shape)
      merged_features[feature_name] = merged_feat

    merged_node_sets[node_set_name] = tf_in_memory_graph.TFInMemoryNodeSet(
        features=merged_features,
        num_nodes=num_nodes,
    )

  merged_edge_sets: dict[str, tf_in_memory_graph.TFInMemoryEdgeSet] = {}
  for edge_set_name, edge_set_schema in schema.edge_sets.items():
    adjacency = graph.edge_sets[edge_set_name].adjacency

    edge_set_padding = padding.edge_sets[edge_set_name]
    if edge_set_padding.num_edges is None:
      raise ValueError(
          f"Edge set '{edge_set_name}' does not have num_edges defined in"
          " padding."
      )
    num_edges = edge_set_padding.num_edges
    num_real_edges = tf.shape(adjacency)[1]
    num_padding = num_edges - num_real_edges

    tf.debugging.assert_greater_equal(
        num_padding,
        0,
        message=f"Padding for edge set '{edge_set_name}' is insufficient.",
    )

    src_padding = padding.node_sets[edge_set_schema.source]
    trg_padding = padding.node_sets[edge_set_schema.target]
    if src_padding.num_nodes is None or trg_padding.num_nodes is None:
      raise ValueError(
          f"Padding for edge set '{edge_set_name}' requires sentinel nodes on"
          f" both source '{edge_set_schema.source}' and target"
          f" '{edge_set_schema.target}'."
      )
    padding_block = tf.stack([
        _padding_edge_endpoints_tensorflow(
            num_padding,
            num_nodes,
            num_real_nodes_per_node_set[node_set],
            adjacency.dtype,
        )
        for node_set, num_nodes in (
            (edge_set_schema.source, src_padding.num_nodes),
            (edge_set_schema.target, trg_padding.num_nodes),
        )
    ])

    merged_adjacency = tf.concat([adjacency, padding_block], axis=1)
    merged_adjacency = tf.ensure_shape(merged_adjacency, [2, num_edges])

    merged_features = {}
    for feature_name, _ in edge_set_schema.features.items():
      # TODO(simonmeierhans): Remove this check once the sampler supports
      # edge features. Subgraphs from samplers currently omit edge features.
      if feature_name not in graph.edge_sets[edge_set_name].features:
        continue
      value = graph.edge_sets[edge_set_name].features[feature_name]
      padding_item = create_padding_item(value, num_padding)
      merged_feat = tf.concat([value, padding_item], axis=0)
      if not isinstance(merged_feat, tf.RaggedTensor):
        shape = merged_feat.shape.as_list()
        shape[0] = num_edges
        merged_feat = tf.ensure_shape(merged_feat, shape)
      merged_features[feature_name] = merged_feat

    merged_edge_sets[edge_set_name] = tf_in_memory_graph.TFInMemoryEdgeSet(
        adjacency=merged_adjacency,
        features=merged_features,
    )

  return tf_in_memory_graph.TFInMemoryGraph(merged_node_sets, merged_edge_sets)


def remove_padding_sentinels(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    offsets: dict[str, np.ndarray],
) -> in_memory_graph.InMemoryGraph:
  """Removes the sentinel nodes and edges added by `GraphMerger`.

  The `graph` and `offsets` arguments are the two return values from
  `GraphMerger`. This method requires `GraphMerger` to have been called with
  `sentinel_offset=True`.

  Usage example:

  ```python
    padded_graph, offsets = GraphMerger(
        schema, padding, sentinel_offset=True
    )([graph])
    unpadded_graph = remove_padding_sentinels(padded_graph, schema, offsets)
    assert unpadded_graph == graph
  ```

  This method can be used to more easily inspect or plot padded graphs, as
  padding makes the interpretation harder.

  Args:
    graph: The padded graph.
    schema: Graph schema.
    offsets: Node set offsets returned by `GraphMerger`.

  Returns:
    A new `InMemoryGraph` with sentinel nodes and edges removed.
  """
  unpadded_node_sets: dict[str, in_memory_graph.InMemoryNodeSet] = {}
  for node_set_name, node_set_schema in schema.node_sets.items():
    node_set = graph.node_sets[node_set_name]
    num_real_nodes = int(offsets[node_set_name][-1])

    unpadded_features = {}
    for feature_name, _ in node_set_schema.features.items():
      feature_value = node_set.features[feature_name]
      unpadded_features[feature_name] = feature_value[:num_real_nodes]

    unpadded_node_sets[node_set_name] = in_memory_graph.InMemoryNodeSet(
        features=unpadded_features,
        num_nodes=num_real_nodes,
    )

  unpadded_edge_sets: dict[str, in_memory_graph.InMemoryEdgeSet] = {}
  for edge_set_name, edge_set_schema in schema.edge_sets.items():
    edge_set = graph.edge_sets[edge_set_name]
    num_real_nodes_src = int(offsets[edge_set_schema.source][-1])
    num_real_nodes_trg = int(offsets[edge_set_schema.target][-1])

    adjacency = edge_set.adjacency
    mask = (adjacency[0] < num_real_nodes_src) & (
        adjacency[1] < num_real_nodes_trg
    )
    num_real_edges = int(np.sum(mask))

    unpadded_adjacency = adjacency[:, :num_real_edges]
    unpadded_features = {}
    for feature_name, _ in edge_set_schema.features.items():
      # TODO(simonmeierhans): Remove this check once the sampler supports
      # edge features. Subgraphs from samplers currently omit edge features.
      if feature_name not in edge_set.features:
        continue
      feature_value = edge_set.features[feature_name]
      unpadded_features[feature_name] = feature_value[:num_real_edges]

    unpadded_edge_sets[edge_set_name] = in_memory_graph.InMemoryEdgeSet(
        adjacency=unpadded_adjacency,
        features=unpadded_features,
    )

  return in_memory_graph.InMemoryGraph(unpadded_node_sets, unpadded_edge_sets)

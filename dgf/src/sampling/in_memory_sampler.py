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

"""In-memory in-process sampler.

This file defines three graph sampling methods. All of them traverse the
sampling plan from the seed nodes. At each expanded node, they pick up to
`hop_width` random edges per edgeset and direction (all the edges if the node
has fewer). With temporal sampling and temporal_strategy=TemporalStrategy.LAST,
the hop_width most recent valid edges are picked instead.

- `sample`: Builds an independent graph sample for each seed node. A node can be
  reached several times through different paths.
  - `multi_visit=True` (default): A node reached again through the same sequence
    of edgesets is expanded again, and its edges are re-sampled independently
    (the new picks can be the same edges or different ones).
  - `multi_visit=False`: A node is expanded only the first time it is reached
    through a given sequence of edgesets. The next visits only add an edge to
    it.
  - `with_replacement=True`: Each visit creates a new node. The sample is a tree
    (the computation tree of a GNN), and `multi_visit` is ignored.
  The samples of different seed nodes are independent: They can contain the
  same nodes and edges of the input graph.
- `multisubgraph`: Same as `sample` with `with_replacement=False` and
  `multi_visit=False`. Ignores the `with_replacement`, `multi_visit`, temporal
  sampling and edge masking options.
- `subgraph`: Same as `multisubgraph`, but returns a single graph for all the
  seed nodes instead of one graph per seed node.

Common properties:

- The seed nodes are the first nodes of the output graphs.
- The nodes reached at the last hop are not expanded. So, an edge between two
  such nodes is not returned, even though both nodes are (i.e., the output is
  not the induced subgraph).
- With `with_replacement=False` (default), a node or an edge of the input graph
  appears at most once in each output graph.
- `multisubgraph` and `subgraph` match `sample` with `multi_visit=False`. They
  can differ from the default `sample` (`multi_visit=True`) when `num_hops >= 3`
  and `hop_width` is smaller than the node degrees. With a large `hop_width`,
  all of them return the same graph.

Randomness: By default, the sampler draws the random seed of each sample from
its own random generator (initialized with the `seed` of `create_sampler`), in
the order of the seed nodes. So, the graph of a seed node depends on its
position in the list of seed nodes, and changes from one call to the next. If
`random_seeds` is provided, the graph of a seed node only depends on the seed
node and on its random seed (and not on its position, the previous calls, or
the seed of the sampler).
"""

from collections.abc import Callable, Collection
import copy
import dataclasses
import math
import os
from typing import overload
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import _in_memory_sampler_ext
from dgf.src.sampling import config as config_lib
from dgf.src.sampling import temporal as sampling_temporal_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.util import temporal as temporal_util
import numpy as np

# Name of the feature containing the node or edge indices in the sampled graphs.
_IDX_KEY = "#idx"

# Numpy dtype kinds gathered in c++ by `Sampler.sample_merged`: boolean,
# signed/unsigned integers, floats, and fixed-size bytes / unicode strings.
_CC_GATHER_DTYPE_KINDS = "biufSU"


class Sampler:
  """Sampler for generating subgraphs from an in-memory graph."""

  def __init__(
      self,
      cc_sampler,
      full_graph: in_memory_graph_lib.InMemoryGraph,
      schema: schema_lib.GraphSchema,
      return_features: bool,
      return_node_idxs: bool,
      slice_timeseries_by_seed: bool,
      max_timeseries_len: int,
      has_temporal_edgesets: bool,
      padding: padding_lib.Padding | None,
      return_edge_idxs: bool | frozenset[str],
      indexed_edge_sets: frozenset[str],
  ):
    self._cc_sampler = cc_sampler
    self._full_graph = full_graph
    self._schema = schema
    self._return_features = return_features
    self._return_node_idxs = return_node_idxs
    self._return_edge_idxs_sets = _resolve_edge_idx_sets(
        return_edge_idxs, self._schema.edge_sets
    )
    self._indexed_edge_sets = indexed_edge_sets
    self._slice_timeseries_by_seed = slice_timeseries_by_seed
    self._max_timeseries_len = max_timeseries_len
    self._has_temporal_edgesets = has_temporal_edgesets
    self._timeseries_schema_cache = (
        temporal_util.extract_timeseries_schema_cache(self._schema)
    )

    if self._max_timeseries_len <= 0:
      raise ValueError("max_timeseries_len must be positive")

    merge_lib.validate_padding(self._schema, padding)
    self._padding = padding
    self._reset_merging()

  def set_return_options(
      self,
      return_features: bool,
      return_node_idxs: bool,
      return_edge_idxs: bool | frozenset[str] = False,
  ):
    """Sets whether to return features and node/edge indices in sampled graphs.

    Args:
      return_features: Whether to include feature values in the returned graph.
      return_node_idxs: Whether to include node indexes in the returned graph as
        a "#idx" node feature.
      return_edge_idxs: Whether to include edge indexes in the returned graph as
        a "#idx" edge feature. May be a bool or a frozenset of edge set names.
    """
    edge_idx_sets = _resolve_edge_idx_sets(
        return_edge_idxs, self._schema.edge_sets
    )
    required_edge_sets = set(edge_idx_sets)
    if return_features:
      required_edge_sets.update(
          edgeset_name
          for edgeset_name, edgeset_schema in self._schema.edge_sets.items()
          if edgeset_schema.features
      )
    missing = sorted(required_edge_sets - self._indexed_edge_sets)
    if missing:
      raise ValueError(
          f"Edge sets {missing} were not indexed with edge indices. Create the"
          " sampler with return_features=True or return_edge_idxs=True."
      )
    self._return_features = return_features
    self._return_node_idxs = return_node_idxs
    self._return_edge_idxs_sets = edge_idx_sets
    self._reset_merging()

  @property
  def padding(self) -> padding_lib.Padding | None:
    """The padding of the graphs returned by `sample_merged`."""
    return self._padding

  def with_padding(self, padding: padding_lib.Padding | None) -> "Sampler":
    """Returns a copy of the sampler with a different `sample_merged` padding.

    The copy shares the underlying C++ sampler (including the sampling index and
    random number generator) with this sampler, so the two samplers are not
    thread-safe and must not be called concurrently.

    Args:
      padding: Padding of the graphs returned by `sample_merged`.

    Returns:
      A new sampler.
    """
    merge_lib.validate_padding(self._schema, padding)
    sampler = copy.copy(self)
    sampler._padding = padding  # pylint: disable=protected-access
    sampler._reset_merging()  # pylint: disable=protected-access
    return sampler

  @overload
  def sample(
      self,
      seed_node_idxs: int,
      seed_timestamps: int | None = None,
      masked_edge_idxs: int | None = None,
      random_seeds: int | None = None,
  ) -> in_memory_graph_lib.InMemoryGraph:
    ...

  @overload
  def sample(
      self,
      seed_node_idxs: np.ndarray | list[int],
      seed_timestamps: list[int] | np.ndarray | None = None,
      masked_edge_idxs: list[int] | np.ndarray | None = None,
      random_seeds: list[int] | np.ndarray | None = None,
  ) -> list[in_memory_graph_lib.InMemoryGraph]:
    ...

  def sample(
      self,
      seed_node_idxs: int | list[int] | np.ndarray,
      seed_timestamps: int | list[int] | np.ndarray | None = None,
      masked_edge_idxs: int | list[int] | np.ndarray | None = None,
      random_seeds: int | list[int] | np.ndarray | None = None,
  ) -> (
      in_memory_graph_lib.InMemoryGraph
      | list[in_memory_graph_lib.InMemoryGraph]
  ):
    """Samples one (or multiple) subgraphs.

    Grows one or more graph samples starting from the provided seed nodes. Each
    graph sample is constructed by randomly traversing edges and aggregating all
    visited edges and nodes.

    Args:
      seed_node_idxs: The index or indexes of the nodes to start sampling from.
        Sampling multiple nodes at the same time is more efficient that calling
        "sample" multiple times.
      seed_timestamps: Optional timestamps for time-aware sampling. If
        specified, only sample edges with a timestamp anterior (non strict) to
        the provided seed_timestamp. Should have the same length as
        "seed_node_idxs". Requires for the sampler to be initialized with some
        timestamps.
      masked_edge_idxs: Optional edge indices to mask during sampling. If
        specified, masks the specified edge. Should have the same length as
        "seed_node_idxs". Requires for the sampler to be initialized with a
        masked edgeset. If a seed node idx is -1, not edge filtering is done.
      random_seeds: Optional non-negative random seeds, one for each seed node.
        If specified, the sample of `seed_node_idxs[i]` is generated with the
        random seed `random_seeds[i]` (instead of a random seed drawn from the
        random generator of the sampler). See the module docstring.

    Returns:
      An `InMemoryGraph` or list of `InMemoryGraph`
      representing the sampled subgraph.
    """

    return_single_graph = isinstance(seed_node_idxs, int)
    seed_node_idxs, seed_timestamps, masked_edge_idxs = (
        self._convert_sample_inputs(
            seed_node_idxs, seed_timestamps, masked_edge_idxs
        )
    )

    # Sample a graph structure.
    graphs = self._cc_sampler.Sample(
        seed_node_idxs,
        seed_timestamps if self._has_temporal_edgesets else None,
        masked_edge_idxs,
        _normalized_random_seeds(random_seeds, len(seed_node_idxs)),
    )

    self._add_finalize_graphs(graphs, seed_timestamps=seed_timestamps)

    if return_single_graph:
      return graphs[0]
    else:
      return graphs

  def sample_merged(
      self,
      seed_node_idxs: int | list[int] | np.ndarray,
      seed_timestamps: int | list[int] | np.ndarray | None = None,
      masked_edge_idxs: int | list[int] | np.ndarray | None = None,
      random_seeds: int | list[int] | np.ndarray | None = None,
  ) -> tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]:
    """Samples subgraphs and merges them into a single (padded) graph.

    Functionally equivalent to (but much faster than) merging the graphs
    returned by `sample` with `dgf.transform.GraphMerger(schema, padding)`.

    Usage example:

    ```python
    sampler = dgf.sampling.create_sampler(graph, config, schema, batch_size=64,
                                          padding=padding)
    merged_graph, offsets = sampler.sample_merged(seed_node_idxs)
    # The seed nodes of the samples in the merged graph.
    merged_seed_node_idxs = offsets[config.seed_nodeset][:-1]
    ```

    The returned graph contains the node sets and edge sets of the sampler
    schema. If the sampler is configured with `return_features=True`, the node
    features of the schema are returned. If the sampler is configured with
    `return_node_idxs=True`, the node indices are returned in the "#idx"
    feature.

    Args:
      seed_node_idxs: The index or indexes of the nodes to start sampling from.
      seed_timestamps: Optional timestamps for time-aware sampling. See
        `sample`.
      masked_edge_idxs: Optional edge indices to mask during sampling. See
        `sample`.
      random_seeds: Optional random seeds, one for each seed node. See `sample`.

    Returns:
      The merged graph, and the node offsets of each sample for each node set
      (with an extra sentinel value). See `GraphMerger` for details.
    """
    ((merged, offsets, _),) = self.sample_merged_sub_batches(
        seed_node_idxs, seed_timestamps, masked_edge_idxs, random_seeds
    )
    return merged, offsets

  def sample_merged_sub_batches(
      self,
      seed_node_idxs: int | list[int] | np.ndarray,
      seed_timestamps: int | list[int] | np.ndarray | None = None,
      masked_edge_idxs: int | list[int] | np.ndarray | None = None,
      random_seeds: int | list[int] | np.ndarray | None = None,
      *,
      skip_overflow_padding_error: bool = False,
      split_overflow_padding_error: bool = False,
      on_skip_samples: Callable[[int], None] | None = None,
  ) -> list[
      tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray], slice]
  ]:
    """Same as `sample_merged`, but splits / skips samples exceeding the padding.

    Equivalent to `GraphMerger.merge_sub_batches` applied on the output of
    `sample`.

    Args:
      seed_node_idxs: See `sample_merged`.
      seed_timestamps: See `sample_merged`.
      masked_edge_idxs: See `sample_merged`.
      random_seeds: See `sample_merged`.
      skip_overflow_padding_error: See `GraphMerger.merge_sub_batches`.
      split_overflow_padding_error: See `GraphMerger.merge_sub_batches`.
      on_skip_samples: See `GraphMerger.merge_sub_batches`.

    Returns:
      A list of `(merged_graph, offsets, sub_slice)`.
    """
    return self._merged_sub_batches(
        seed_node_idxs,
        seed_timestamps,
        masked_edge_idxs,
        random_seeds,
        subgraph=False,
        skip_overflow_padding_error=skip_overflow_padding_error,
        split_overflow_padding_error=split_overflow_padding_error,
        on_skip_samples=on_skip_samples,
    )

  def _merged_sub_batches(
      self,
      seed_node_idxs: int | list[int] | np.ndarray,
      seed_timestamps: int | list[int] | np.ndarray | None,
      masked_edge_idxs: int | list[int] | np.ndarray | None,
      random_seeds: int | list[int] | np.ndarray | None,
      *,
      subgraph: bool,
      skip_overflow_padding_error: bool,
      split_overflow_padding_error: bool,
      on_skip_samples: Callable[[int], None] | None,
  ) -> list[
      tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray], slice]
  ]:
    """Implementation of `sample_merged_sub_batches` and `multisubgraph_merged`.

    Args:
      seed_node_idxs: See `sample_merged`.
      seed_timestamps: See `sample_merged`. Should be None if `subgraph`.
      masked_edge_idxs: See `sample_merged`. Should be None if `subgraph`.
      random_seeds: See `sample_merged`.
      subgraph: If true, merges the subgraphs of `multisubgraph`. Otherwise,
        merges the samples of `sample`.
      skip_overflow_padding_error: See `GraphMerger.merge_sub_batches`.
      split_overflow_padding_error: See `GraphMerger.merge_sub_batches`.
      on_skip_samples: See `GraphMerger.merge_sub_batches`.

    Returns:
      A list of `(merged_graph, offsets, sub_slice)`.
    """
    if subgraph:
      assert seed_timestamps is None and masked_edge_idxs is None
    seed_node_idxs, seed_timestamps, masked_edge_idxs = (
        self._convert_sample_inputs(
            seed_node_idxs, seed_timestamps, masked_edge_idxs
        )
    )
    random_seeds = _normalized_random_seeds(random_seeds, len(seed_node_idxs))
    if not self._merging_configured:
      self._configure_merging()

    if self._python_merger is not None:
      if subgraph:
        graphs = self.multisubgraph(seed_node_idxs, random_seeds)
      else:
        graphs = self.sample(
            seed_node_idxs, seed_timestamps, masked_edge_idxs, random_seeds
        )
      return list(
          self._python_merger.merge_sub_batches(
              graphs,
              skip_overflow_padding_error=skip_overflow_padding_error,
              split_overflow_padding_error=split_overflow_padding_error,
              on_skip_samples=on_skip_samples,
          )
      )

    if subgraph:
      res, batch, overflow = self._cc_sampler.MultiSubGraphsMerged(
          seed_node_idxs, self._merge_config, random_seeds
      )
    else:
      res, batch, overflow = self._cc_sampler.SampleMerged(
          seed_node_idxs,
          seed_timestamps if self._has_temporal_edgesets else None,
          masked_edge_idxs,
          self._merge_config,
          random_seeds,
      )
    if overflow is None:
      merged, offsets = self._finalize_merged(*res)
      return [(merged, offsets, slice(0, len(seed_node_idxs)))]

    def merge_range(
        begin: int, end: int
    ) -> tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]:
      return self._finalize_merged(
          *merge_lib.merged_or_insufficient_padding_error(
              batch.Merge(begin, end, self._merge_config)
          )
      )

    return [
        (merged, offsets, sub_slice)
        for (merged, offsets), sub_slice in merge_lib.merge_range_sub_batches(
            merge_range,
            0,
            len(seed_node_idxs),
            skip_overflow_padding_error=skip_overflow_padding_error,
            split_overflow_padding_error=split_overflow_padding_error,
            on_skip_samples=on_skip_samples,
        )
    ]

  def _finalize_python_gathered_features(
      self,
      sets: (
          dict[str, in_memory_graph_lib.InMemoryNodeSet]
          | dict[str, in_memory_graph_lib.InMemoryEdgeSet]
      ),
      python_gathered: list[tuple[str, str, np.ndarray]],
      idxs_to_remove: list[str],
      get_num_real: Callable[[str], int],
      get_total: Callable[[str], int],
  ) -> None:
    """Gathers non-C++ features in Python and strips temporary #idx arrays."""
    for set_name, feature_name, src in python_gathered:
      target_set = sets[set_name]
      num_real = get_num_real(set_name)
      dst = np.empty((get_total(set_name),) + src.shape[1:], dtype=src.dtype)
      merge_lib.gather_rows_numpy(
          src, target_set.features[_IDX_KEY][:num_real], dst
      )
      target_set.features[feature_name] = dst
    for set_name in idxs_to_remove:
      del sets[set_name].features[_IDX_KEY]

  def _finalize_merged(
      self,
      merged: in_memory_graph_lib.InMemoryGraph,
      offsets: dict[str, np.ndarray],
      num_real_edges: dict[str, int],
  ) -> tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]:
    """Finalizes a merged graph exported by C++."""
    # Features not gathered in c++ (e.g. object arrays).
    self._finalize_python_gathered_features(
        merged.node_sets,
        self._python_gathered_features,
        self._node_idxs_to_remove,
        get_num_real=lambda name: int(offsets[name][-1]),
        get_total=lambda name: merged.node_sets[name].num_nodes,
    )
    self._finalize_python_gathered_features(
        merged.edge_sets,
        self._python_gathered_edge_features,
        self._edge_idxs_to_remove,
        get_num_real=num_real_edges.__getitem__,
        get_total=lambda name: merged.edge_sets[name].num_edges(),
    )
    return merged, offsets

  def _reset_merging(self):
    """Invalidates the configuration of `sample_merged`."""
    self._merging_configured = False
    self._python_merger: merge_lib.GraphMerger | None = None
    self._merge_config = None
    self._python_gathered_features: list[tuple[str, str, np.ndarray]] = []
    self._python_gathered_edge_features: list[tuple[str, str, np.ndarray]] = []
    self._node_idxs_to_remove: list[str] = []
    self._edge_idxs_to_remove: list[str] = []

  def _configure_merging(self):
    """Pre-computes the configuration of `sample_merged`."""
    self._reset_merging()
    self._merging_configured = True

    if self._return_features and self._has_timeseries_features():
      # TODO(gbm): Support timeseries features (slicing by seed timestamp,
      # clipping to `max_timeseries_len`, and timeseries padding) in the c++
      # merging, and remove `_python_merger`.
      self._python_merger = merge_lib.GraphMerger(
          schema=self.output_schema(), padding=self._padding
      )
      return

    padded_sizes = merge_lib.padded_sizes(self._schema, self._padding)

    features = self._collect_merge_feature_specs(
        set_kind="node set",
        schema_sets=self._schema.node_sets,
        graph_sets=self._full_graph.node_sets,
        keep_idx_sets=(
            frozenset(self._schema.node_sets)
            if self._return_node_idxs
            else frozenset()
        ),
        python_gathered=self._python_gathered_features,
        idxs_to_remove=self._node_idxs_to_remove,
    )
    edge_features = self._collect_merge_feature_specs(
        set_kind="edge set",
        schema_sets=self._schema.edge_sets,
        graph_sets=self._full_graph.edge_sets,
        keep_idx_sets=self._return_edge_idxs_sets,
        python_gathered=self._python_gathered_edge_features,
        idxs_to_remove=self._edge_idxs_to_remove,
    )

    self._merge_config = self._cc_sampler.CreateMergeConfig(
        padded_sizes.num_nodes,
        padded_sizes.num_edges,
        features,
        self._return_node_idxs,
        edge_features,
        sorted(self._return_edge_idxs_sets),
    )

  def _collect_merge_feature_specs(
      self,
      set_kind: str,
      schema_sets: dict[str, schema_lib.NodeSchema]
      | dict[str, schema_lib.EdgeSchema],
      graph_sets: dict[str, in_memory_graph_lib.InMemoryNodeSet]
      | dict[str, in_memory_graph_lib.InMemoryEdgeSet],
      keep_idx_sets: frozenset[str],
      python_gathered: list[tuple[str, str, np.ndarray]],
      idxs_to_remove: list[str],
  ) -> dict[str, list[tuple[str, np.ndarray | None, np.dtype, tuple[int, ...]]]]:
    """Builds C++ merge feature specs and records Python-gathered features."""
    specs_by_set = {}
    for set_name, set_schema in schema_sets.items():
      feature_specs = []
      has_python_gathered = False
      if self._return_features:
        full_features = graph_sets[set_name].features
        for feature_name in set_schema.features:
          if feature_name == _IDX_KEY:
            continue
          if feature_name not in full_features:
            raise ValueError(
                f"Feature '{feature_name}' of {set_kind} '{set_name}' is"
                " defined in the schema but not in the graph."
            )
          src = full_features[feature_name]
          cc_src = _cc_gather_source(src)
          if cc_src is None:
            python_gathered.append((set_name, feature_name, src))
            has_python_gathered = True
          feature_specs.append(
              (feature_name, cc_src, src.dtype, (-1,) + src.shape[1:])
          )
      specs_by_set[set_name] = feature_specs
      if set_name not in keep_idx_sets and has_python_gathered:
        # C++ exports #idx for Python gathering; strip it after gathering.
        idxs_to_remove.append(set_name)
    return specs_by_set

  def _convert_sample_inputs(
      self,
      seed_node_idxs: int | list[int] | np.ndarray,
      seed_timestamps: int | list[int] | np.ndarray | None,
      masked_edge_idxs: int | list[int] | np.ndarray | None,
  ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Checks and converts the user input into what the c++ sampler expects."""
    assert (
        not (
            self._return_features
            and self._slice_timeseries_by_seed
            and self._has_timeseries_features()
        )
        or seed_timestamps is not None
    ), (
        "`seed_timestamps` must be provided when"
        " `slice_timeseries_by_seed=True` and the schema contains"
        " `is_timeseries=True` features."
    )

    if isinstance(seed_node_idxs, int):
      seed_node_idxs = np.array([seed_node_idxs], dtype=np.int64)
    elif isinstance(seed_node_idxs, list):
      seed_node_idxs = np.array(seed_node_idxs, dtype=np.int64)
    elif not isinstance(seed_node_idxs, np.ndarray):
      raise ValueError(
          "seed_node_idxs must be an int, a list of ints, or a numpy array,"
          f" but got {type(seed_node_idxs)!r}."
      )

    if seed_timestamps is not None:
      if isinstance(seed_timestamps, int):
        seed_timestamps = np.array([seed_timestamps], dtype=np.int64)
      elif isinstance(seed_timestamps, list):
        seed_timestamps = np.array(seed_timestamps, dtype=np.int64)
      elif not isinstance(seed_timestamps, np.ndarray):
        raise ValueError(
            "seed_timestamps must be an int, a list of ints, or a numpy array,"
            f" but got {type(seed_timestamps)!r}."
        )
      if len(seed_timestamps) != len(seed_node_idxs):
        raise ValueError(
            "seed_timestamps must have the same length as seed_node_idxs"
        )

    if masked_edge_idxs is not None:
      if isinstance(masked_edge_idxs, int):
        masked_edge_idxs = np.array([masked_edge_idxs], dtype=np.int64)
      elif isinstance(masked_edge_idxs, list):
        masked_edge_idxs = np.array(masked_edge_idxs, dtype=np.int64)
      elif not isinstance(masked_edge_idxs, np.ndarray):
        raise ValueError(
            "masked_edge_idxs must be an int, a list of ints, or a numpy array,"
            f" but got {type(masked_edge_idxs)!r}."
        )
      if len(masked_edge_idxs) != len(seed_node_idxs):
        raise ValueError(
            "masked_edge_idxs must have the same length as seed_node_idxs"
        )
    return seed_node_idxs, seed_timestamps, masked_edge_idxs

  def output_schema(self) -> schema_lib.GraphSchema:
    """Returns the schema of the sampled graphs.

    The output schema is the sampler schema reduced to what the sampled graphs
    actually contain: Node and edge features are only present with
    return_features, the "#idx" node feature is only present with
    return_node_idxs, and the "#idx" edge feature is only present with
    return_edge_idxs.

    Usage example:
    ```python
    sampler = dgf.sampling.create_sampler(graph, config, schema)
    output_schema = sampler.output_schema()
    ```

    Returns:
      The schema of the graphs returned by the sampling methods.
    """
    node_sets = {
        nodeset_name: dataclasses.replace(
            nodeset_schema,
            features=self._output_features_schema(
                nodeset_schema.features, self._return_node_idxs
            ),
        )
        for nodeset_name, nodeset_schema in self._schema.node_sets.items()
    }
    edge_sets = {
        edgeset_name: dataclasses.replace(
            edgeset_schema,
            features=self._output_features_schema(
                edgeset_schema.features,
                edgeset_name in self._return_edge_idxs_sets,
            ),
        )
        for edgeset_name, edgeset_schema in self._schema.edge_sets.items()
    }
    return dataclasses.replace(
        self._schema, node_sets=node_sets, edge_sets=edge_sets
    )

  def _output_features_schema(
      self,
      input_features: schema_lib.FeatureSetSchema,
      include_idx: bool,
  ) -> schema_lib.FeatureSetSchema:
    """Gets the output feature schemas for a single node or edge set."""
    features: schema_lib.FeatureSetSchema = {}
    if self._return_features:
      features.update({
          feature_name: feature_schema
          for feature_name, feature_schema in input_features.items()
          if feature_name != _IDX_KEY
      })
    if include_idx:
      features[_IDX_KEY] = schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_64
      )
    return features

  def subgraph(
      self,
      seed_node_idxs: list[int],
      check_unique_seeds: bool = True,
      random_seed: int | None = None,
  ) -> in_memory_graph_lib.InMemoryGraph:
    """Extracts the subgraph around the provided seed nodes.

    This method returns a graph containing the nodes and edges reached from
    the provided `seed_node_idxs` by following the sampling plan, with up to
    `hop_width` neighbors per expanded node (see the module docstring). With
    `hop_width >= degree`, this is all the nodes and edges within `num_hops`
    hops.

    The seed nodes are always the first nodes of their respective node set in
    the returned `InMemoryGraph`. For example, if `seed_node_idxs` contains 3
    elements from a specific node set, these will correspond to the first 3
    nodes of that same node set in the extracted graph.

    Warning: Unlike "sample" that returns a different graph for each seed-node,
    "subgraph" returns a single possibly connected graph. To compute independent
    subgraphs, use `multisubgraph` instead.

    Usage example:
    ```python
    graph, schema = dgf.io.read_graph(<path to graph>)
    config = dgf.sampling.SimpleSamplingConfig(
        seed_nodeset="client",
        num_hops=4,
        hop_width=1000,
        reverse=True,
    )
    sampler = dgf.sampling.create_sampler(graph, config, schema)

    subgraph = sampler.subgraph([0,1,2])
    print(subgraph)
    ```

    Args:
      seed_node_idxs: The indexes of the nodes to start sampling from.
      check_unique_seeds: If true, raises an error if `seed_node_idxs` contains
        the same node several times. If false, a repeated seed node appears
        several times in the output, but only its last copy is connected.
      random_seed: Optional non-negative random seed of the subgraph. If
        specified, it is used instead of a random seed drawn from the random
        generator of the sampler.

    Returns:
      The resulting graph.
    """

    if check_unique_seeds and len(set(seed_node_idxs)) != len(seed_node_idxs):
      raise ValueError(
          "`seed_node_idxs` contains repeated seed nodes, which is not"
          " supported by `subgraph`. Remove the duplicates, or set"
          " `check_unique_seeds=False`."
      )
    if random_seed is not None:
      random_seeds = _normalized_random_seeds(random_seed, 1)
      assert random_seeds is not None
      random_seed = int(random_seeds[0])
    graph = self._cc_sampler.SubGraph(seed_node_idxs, random_seed)
    self._add_finalize_graphs([graph])
    return graph

  def multisubgraph(
      self,
      seed_node_idxs: list[int] | np.ndarray,
      random_seeds: list[int] | np.ndarray | None = None,
  ) -> list[in_memory_graph_lib.InMemoryGraph]:
    """Extracts the subgraphs around the provided seed nodes.

    This method returns the graphs containing all the nodes and edges at a
    distance less than or equal to the configured number of hops from the
    provided `seed_node_idxs` (up to `hop_width` neighbors per node and edge
    set). Each seed-node leads to the creation of a different sub-graph
    independently.

    The seed nodes are always the first node of the extracted graph.

    Functionally, `multisubgraph` returns the same results as `sample` with
    `with_replacement=False` and `multi_visit=False`. With a large enough
    `hop_width`, the subgraphs contain all the neighbors.

    To train a model, prefer `multisubgraph_merged` which merges (and pads) the
    sub-graphs and gathers the features in c++.

    Usage example:
    ```python
    graph, schema = dgf.io.read_graph(<path to graph>)
    config = dgf.sampling.SimpleSamplingConfig(
        seed_nodeset="client",
        num_hops=4,
        hop_width=1000,  # Large enough to cover all the neighbors.
        reverse=True,
    )
    sampler = dgf.sampling.create_sampler(graph, config, schema, batch_size=3)

    subgraphs = sampler.multisubgraph([0,1,2])
    print(subgraphs)
    ```

    Args:
      seed_node_idxs: The indexes of the nodes to start sampling from.
      random_seeds: Optional random seeds, one for each seed node. See `sample`.

    Returns:
      A list of graphs. One for each "seed_node_idxs" value.
    """

    graphs = self._cc_sampler.MultiSubGraphs(
        np.asarray(seed_node_idxs, dtype=np.int64),
        _normalized_random_seeds(random_seeds, len(seed_node_idxs)),
    )
    self._add_finalize_graphs(graphs)
    return graphs

  def multisubgraph_merged(
      self,
      seed_node_idxs: list[int] | np.ndarray,
      random_seeds: list[int] | np.ndarray | None = None,
  ) -> tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]:
    """Extracts subgraphs and merges them into a single (padded) graph.

    Functionally equivalent to (but much faster than) merging the graphs
    returned by `multisubgraph` with `dgf.transform.GraphMerger(schema,
    padding)`. See `sample_merged` for details about the returned graph.

    Usage example:

    ```python
    sampler = dgf.sampling.create_sampler(graph, config, schema, batch_size=64,
                                          padding=padding)
    merged_graph, offsets = sampler.multisubgraph_merged(seed_node_idxs)
    # The seed nodes of the subgraphs in the merged graph.
    merged_seed_node_idxs = offsets[config.seed_nodeset][:-1]
    ```

    Args:
      seed_node_idxs: The indexes of the nodes to start sampling from.
      random_seeds: Optional random seeds, one for each seed node. See `sample`.

    Returns:
      The merged graph, and the node offsets of each subgraph for each node set
      (with an extra sentinel value). See `GraphMerger` for details.
    """
    ((merged, offsets, _),) = self._merged_sub_batches(
        seed_node_idxs,
        seed_timestamps=None,
        masked_edge_idxs=None,
        random_seeds=random_seeds,
        subgraph=True,
        skip_overflow_padding_error=False,
        split_overflow_padding_error=False,
        on_skip_samples=None,
    )
    return merged, offsets

  def __str__(self) -> str:
    return str(self._cc_sampler)

  def _has_timeseries_features(self) -> bool:
    if self._timeseries_schema_cache is None:
      return False
    return self._timeseries_schema_cache.has_timeseries

  def _add_finalize_graphs(
      self,
      graphs: list[in_memory_graph_lib.InMemoryGraph],
      seed_timestamps: np.ndarray | None = None,
  ):
    """Adds features and removes temporary node indices based on settings.

    If `_return_features` is True, full feature values are added.
    If `_return_node_idxs` is False, the "#idx" feature is removed.
    If `_return_features` is True and the schema has timeseries features:
    - If `_slice_timeseries_by_seed` is True, timeseries features are causally
      filtered by the seed node timestamp and clipped to `max_timeseries_len`.
    - Otherwise, timeseries features are clipped to `max_timeseries_len`.

    Args:
      graphs: A list of `InMemoryGraph` objects to be finalized.
      seed_timestamps: Optional timestamps for causal timeseries filtering.
    """
    add_features_to_samples(
        self._full_graph,
        graphs,
        self._return_features,
        self._return_node_idxs,
        return_edge_idxs=self._return_edge_idxs_sets,
        schema=self._schema,
    )
    if self._has_timeseries_features() and self._return_features:
      if self._slice_timeseries_by_seed and seed_timestamps is None:
        raise ValueError(
            "`seed_timestamps` must be provided when"
            " `slice_timeseries_by_seed=True` and the schema contains"
            " `is_timeseries=True` features."
        )
      for i, sample in enumerate(graphs):
        target_timestamp = (
            int(seed_timestamps[i])
            if (self._slice_timeseries_by_seed and seed_timestamps is not None)
            else None
        )
        sampling_temporal_lib.extract_features_timeseries(
            graph=sample,
            timeseries_schema_cache=self._timeseries_schema_cache,
            target_timestamp=target_timestamp,
            max_timeseries_len=self._max_timeseries_len,
        )


def _normalized_random_seeds(
    random_seeds: int | list[int] | np.ndarray | None, num_seeds: int
) -> np.ndarray | None:
  """Checks and converts the random seeds into a uint64 array."""
  if random_seeds is None:
    return None
  if isinstance(random_seeds, int):
    random_seeds = [random_seeds]
  array = np.asarray(random_seeds)
  if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
    raise ValueError(
        "random_seeds must be an int, a list of ints, or a 1D integer numpy"
        f" array, but got {random_seeds!r}."
    )
  if array.dtype.kind == "i" and np.any(array < 0):
    raise ValueError(
        f"random_seeds must be non-negative, got {random_seeds!r}."
    )
  if len(array) != num_seeds:
    raise ValueError(
        "random_seeds must have the same length as the seed nodes"
        f" ({num_seeds}), but got {len(array)} values."
    )
  return array.astype(np.uint64)


def _cc_gather_source(src: np.ndarray) -> np.ndarray | None:
  """Returns the array to gather in c++ instead of `src`, or None.

  Fixed-size bytes / unicode arrays are viewed as uint8 arrays since DLPack does
  not support them. Other unsupported arrays (e.g. object arrays) return None.
  """
  if (
      not isinstance(src, np.ndarray)
      or src.ndim < 1
      or not src.flags.c_contiguous
      or src.dtype.kind not in _CC_GATHER_DTYPE_KINDS
  ):
    return None
  row_bytes = src.itemsize * math.prod(src.shape[1:])
  if row_bytes == 0:
    return None
  if src.dtype.kind in "SU":
    return src.view(np.uint8).reshape(src.shape[0], row_bytes)
  return src


def _resolve_edge_idx_sets(
    return_edge_idxs: bool | frozenset[str],
    all_edgesets: dict[str, schema_lib.EdgeSchema]
    | dict[str, in_memory_graph_lib.InMemoryEdgeSet],
) -> frozenset[str]:
  """Resolves return_edge_idxs into the frozenset of edge set names."""
  if isinstance(return_edge_idxs, bool):
    return frozenset(all_edgesets) if return_edge_idxs else frozenset()
  elif isinstance(return_edge_idxs, frozenset):
    unknown = sorted(return_edge_idxs - set(all_edgesets))
    if unknown:
      raise ValueError(f"Unknown edge set(s) in return_edge_idxs: {unknown}.")
    return return_edge_idxs
  else:
    raise TypeError(
        "return_edge_idxs must be a bool or frozenset[str], got"
        f" {type(return_edge_idxs).__name__}."
    )


def add_features_to_samples(
    full_graph: in_memory_graph_lib.InMemoryGraph,
    samples: list[in_memory_graph_lib.InMemoryGraph],
    return_features: bool,
    return_node_idxs: bool,
    return_edge_idxs: bool | frozenset[str] = False,
    schema: schema_lib.GraphSchema | None = None,
):
  """Adds features and removes temporary node/edge indices from sampled graphs.

  If return_features is True, feature values are copied from full_graph to the
  corresponding nodes and edges in each graph within samples. If
  return_node_idxs or return_edge_idxs is False, the "#idx" feature is removed.

  Args:
    full_graph: The complete InMemoryGraph from which features are extracted.
    samples: A list of InMemoryGraph objects representing the sampled subgraphs.
      These graphs are modified in place.
    return_features: Whether to populate the sampled graphs with full feature
      values from full_graph.
    return_node_idxs: Whether to keep the "#idx" node feature.
    return_edge_idxs: Whether to keep the "#idx" edge feature (a bool, or the
      set of edge set names for which to keep it).
    schema: Optional graph schema used to select which edge features to copy.
  """
  edge_idx_sets = _resolve_edge_idx_sets(
      return_edge_idxs,
      schema.edge_sets if schema is not None else full_graph.edge_sets,
  )
  for sample in samples:
    if return_features or not return_node_idxs:
      # Extract node feature values.
      nodeset_names = (
          schema.node_sets if schema is not None else sample.node_sets
      )
      for nodeset_name in nodeset_names:
        nodeset = sample.node_sets[nodeset_name]
        node_idxs = nodeset.features[_IDX_KEY]
        if not return_node_idxs:
          del nodeset.features[_IDX_KEY]
        if return_features:
          features = full_graph.node_sets[nodeset_name].features
          for feature_name, full_feature_value in features.items():
            nodeset.features[feature_name] = full_feature_value[node_idxs]

    edgeset_names = (
        schema.edge_sets if schema is not None else sample.edge_sets
    )
    for edgeset_name in edgeset_names:
      edgeset = sample.edge_sets[edgeset_name]
      full_features = full_graph.edge_sets[edgeset_name].features
      feature_names = (
          schema.edge_sets[edgeset_name].features
          if schema is not None
          else full_features
      )
      need_edge_features = return_features and any(
          feature_name != _IDX_KEY for feature_name in feature_names
      )
      if _IDX_KEY not in edgeset.features:
        if edgeset_name in edge_idx_sets or need_edge_features:
          raise ValueError(
              f"Edge set '{edgeset_name}' is missing '{_IDX_KEY}' in sampled"
              " graph, cannot populate edge features or indices."
          )
        continue
      edge_idxs = edgeset.features[_IDX_KEY]
      if edgeset_name not in edge_idx_sets:
        del edgeset.features[_IDX_KEY]
      if return_features:
        for feature_name in feature_names:
          if feature_name == _IDX_KEY:
            continue
          if feature_name not in full_features:
            raise ValueError(
                f"Feature '{feature_name}' of edge set '{edgeset_name}' is"
                " defined in the schema but not in the graph."
            )
          edgeset.features[feature_name] = full_features[feature_name][
              edge_idxs
          ]


def create_sampler(
    graph: in_memory_graph_lib.InMemoryGraph,
    plan: config_lib.SimpleSamplingConfig | config_lib.SamplingPlan,
    schema: schema_lib.GraphSchema,
    *,
    batch_size: int | None = None,
    return_features: bool = True,
    return_node_idxs: bool = False,
    return_edge_idxs: bool | frozenset[str] = False,
    debug_sampling: bool = False,
    num_threads: int | None = None,
    seed: int | None = None,
    edgeset_to_mask: str | None = None,
    strict_causal_edgesets: Collection[str] | None = None,
    slice_timeseries_by_seed: bool | None = None,
    padding: padding_lib.Padding | None = None,
) -> Sampler:
  """Creates an in-memory sampler.

  If temporal sampling is enabled and `plan.propagate_timestamp_to_edges` is
  true, the edgesets without a creation time get one derived from their
  connected nodes. `graph` and `schema` are not modified.

  Args:
    graph: The in-memory heterogeneous graph to sample from.
    plan: The sampling plan configuration. Can be a `SimpleSamplingConfig` or a
      `SamplingPlan`.
    schema: Graph schema. Required if `plan` is a `SimpleSamplingConfig`.
    batch_size: Number of samples you will sample each time. Sampling more /
      less samples at the same time is possible but possibly less efficient..
    return_features: Whether to include feature values in the returned graph.
    return_node_idxs: Whether to include node indexes in the returned graph as a
      "#idx" node feature.
    return_edge_idxs: Whether to include edge indexes in the returned graph as a
      "#idx" edge feature. May be a bool or a frozenset of edge set names.
    debug_sampling: If true, enables a deterministic debug mode. In this mode,
      sampling always selects the first available edges, making the process
      fully reproducible.
    num_threads: Number of sampling threads. If None, select the number of
      threads automatically. Set num_threads=0 to disable multi-threading.
    seed: A positive integer to use as random seed for the sampler. If not
      provided, the seed is randomly initialized. Note that variation in the
      compilation can lead to variation (e.g., recompiling the binary might lead
      to different results--though this should be rare). Note: For writing unit
      tests,using debug_sampling=True is better.
    edgeset_to_mask: Optional edgeset name to mask during sampling.
    strict_causal_edgesets: Optional edge sets that require strictly anterior
      timestamps (edge_timestamp < seed_timestamp) instead of <= seed_timestamp.
      Returned edge timestamp feature values remain unshifted.
    slice_timeseries_by_seed: Whether to causally slice `is_timeseries=True`
      sequence features by the seed node timestamp. Defaults to
      `plan.temporal_sampling`.
    padding: Padding of the graphs returned by `Sampler.sample_merged`.

  TODO(gbm): Should we remove the compilation variations (e.g., change in random
    number generator, change in hashmaps).

  Returns:
    A `Sampler` instance.
  """

  if isinstance(plan, config_lib.SimpleSamplingConfig):
    plan = config_lib.simple_sampling_config_to_sampling_plan(plan, schema)

  if slice_timeseries_by_seed is None:
    slice_timeseries_by_seed = plan.temporal_sampling

  # The creation time features are inferred from the schema: they are never
  # provided by the user.
  edgeset_timestamp_features = {}
  if plan.temporal_sampling:
    edgeset_timestamp_features = temporal_util.edgeset_timestamp_features(
        schema
    )

  if plan.temporal_sampling and edgeset_to_mask is not None:
    raise ValueError(
        "Temporal filtering and edge masking cannot be used at the same time"
        " (yet)."
    )

  if strict_causal_edgesets:
    if not plan.temporal_sampling:
      raise ValueError(
          "strict_causal_edgesets requires temporal_sampling=True."
      )
    unknown_edgesets = sorted(
        set(strict_causal_edgesets) - set(schema.edge_sets)
    )
    if unknown_edgesets:
      raise ValueError(
          f"Unknown edge sets in strict_causal_edgesets: {unknown_edgesets}."
      )

  if plan.temporal_sampling and plan.propagate_timestamp_to_edges:
    sampling_graph, edgeset_timestamp_features = (
        sampling_temporal_lib.propagate_timestamps_to_edges(
            graph=graph,
            schema=schema,
            edgeset_timestamp_features=edgeset_timestamp_features,
            edgesets=config_lib.edgesets_in_plan(plan),
        )
    )
  else:
    sampling_graph = graph

  if strict_causal_edgesets:
    sampling_graph = sampling_temporal_lib.shift_edgeset_timestamps(
        sampling_graph, edgeset_timestamp_features, strict_causal_edgesets
    )

  config_lib.check_temporal_strategies(plan, edgeset_timestamp_features.keys())

  if seed is None:
    seed = -1

  if batch_size is None and num_threads is None:
    raise ValueError(
        "At least one of 'batch_size' or 'num_threads' must be specified."
    )

  # TODO(gbm): Use batch_size for async sampling.
  if num_threads is None:
    num_threads = min(batch_size, os.cpu_count())  # pyrefly: ignore[bad-specialization]

  return_edge_idxs_sets = _resolve_edge_idx_sets(
      return_edge_idxs, schema.edge_sets
  )
  edgesets_with_edge_idxs_set = set(return_edge_idxs_sets)
  if return_features:
    for edgeset_name, edgeset_schema in schema.edge_sets.items():
      if edgeset_schema.features:
        edgesets_with_edge_idxs_set.add(edgeset_name)
  edgesets_with_edge_idxs = sorted(edgesets_with_edge_idxs_set)
  indexed_edge_sets = frozenset(edgesets_with_edge_idxs) | (
      frozenset([edgeset_to_mask])
      if edgeset_to_mask is not None
      else frozenset()
  )
  cc_sampler = _in_memory_sampler_ext.CreateSampler(
      sampling_graph,
      plan,
      debug_sampling,
      num_threads,
      seed,
      schema,
      edgeset_to_mask,
      edgeset_timestamp_features,
      edgesets_with_edge_idxs,
  )
  return Sampler(
      cc_sampler,
      full_graph=graph,  # The user graph, without the propagated timestamps.
      return_features=return_features,
      return_node_idxs=return_node_idxs,
      return_edge_idxs=return_edge_idxs,
      indexed_edge_sets=indexed_edge_sets,
      schema=schema,
      slice_timeseries_by_seed=slice_timeseries_by_seed,
      max_timeseries_len=plan.max_timeseries_len,
      has_temporal_edgesets=bool(edgeset_timestamp_features),
      padding=padding,
  )

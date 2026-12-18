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

"""Prepare training dataset for the 10-line link prediction model.

The main utility GNNLinkDatasetPreparator generates normalized, padded and
batched graph samples for link prediction.

Mirrors the in_memory_gnn_dataset_preparator.py utility.
"""

from collections.abc import Iterator, Mapping
import copy
import dataclasses
import itertools
from typing import Literal
from dgf.src.analyse import in_process_feature_statistics as in_process_feature_statistics_lib
from dgf.src.analyse import padding as padding_lib
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.generate import edge_neighbor_generator as edge_neighbor_generator_lib
from dgf.src.io import jax as jax_lib
from dgf.src.learning.ten_lines import dataset as dataset_lib
from dgf.src.learning.ten_lines import node_prediction_dataset as node_prediction_dataset_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.transform import timeseries_padding
from dgf.src.util import log
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util
import jax
import jax.numpy as jnp
import numpy as np

_MIN_PADDING_ESTIMATION_BATCHES = 16
_NUM_LATE_TEMPORAL_PADDING_BATCHES = 4
_MIN_TEMPORAL_PADDING_MARGIN = 0.25


@dataclasses.dataclass
class LiveData:
  """Data computed during the "preparation" stage of the dataset preparator."""

  source_feature_stats: statistics_lib.GraphFeatureStatistics
  target_feature_stats: statistics_lib.GraphFeatureStatistics

  source_normalizer: normalize_lib.GraphNormalizer
  target_normalizer: normalize_lib.GraphNormalizer

  positive_source_padding: padding_data_lib.Padding
  positive_target_padding: padding_data_lib.Padding
  negative_target_padding: padding_data_lib.Padding

  source_sampling_plan: sampling_config_lib.SamplingPlan
  target_sampling_plan: sampling_config_lib.SamplingPlan

  source_sampler: in_memory_sampler_lib.Sampler
  target_sampler: in_memory_sampler_lib.Sampler

  num_edges_in_seed_edgeset: int | None

  normalized_source_graph: in_memory_graph_lib.InMemoryGraph | None = None
  normalized_target_graph: in_memory_graph_lib.InMemoryGraph | None = None
  normalized_jax_source_graph: (
      jax_in_memory_graph_lib.JaxInMemoryGraph | None
  ) = None
  normalized_jax_target_graph: (
      jax_in_memory_graph_lib.JaxInMemoryGraph | None
  ) = None

  sampling_schema: schema_lib.GraphSchema | None = None

  # Copies of the samplers configured with the paddings: (positive source,
  # positive target, negative target). Created on first use, once the sampler
  # output options are final.
  padded_samplers: (
      tuple[
          in_memory_sampler_lib.Sampler,
          in_memory_sampler_lib.Sampler,
          in_memory_sampler_lib.Sampler,
      ]
      | None
  ) = None


@dataclasses.dataclass(kw_only=True)
class GNNLinkDatasetPreparatorSample:
  positive_source_graph: in_memory_graph_lib.InMemoryGraph
  positive_target_graph: in_memory_graph_lib.InMemoryGraph
  negative_target_graph: in_memory_graph_lib.InMemoryGraph

  positive_source_offsets: dict[str, np.ndarray]
  positive_target_offsets: dict[str, np.ndarray]
  negative_target_offsets: dict[str, np.ndarray]

  positive_target_node_idxs: np.ndarray | None = None
  negative_target_node_idxs: np.ndarray | None = None


@dataclasses.dataclass(kw_only=True)
class GNNLinkDatasetPreparatorJaxSample:
  positive_source_graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  positive_target_graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  negative_target_graph: jax_in_memory_graph_lib.JaxInMemoryGraph

  positive_source_offsets: dict[str, jnp.ndarray]
  positive_target_offsets: dict[str, jnp.ndarray]
  negative_target_offsets: dict[str, jnp.ndarray]

  positive_target_node_idxs: jnp.ndarray | None = None
  negative_target_node_idxs: jnp.ndarray | None = None


@dataclasses.dataclass
class NodeIdsBatch:
  pos_src_node_idxs: np.ndarray
  pos_trg_node_idxs: np.ndarray
  neg_trg_node_idxs: np.ndarray
  edge_idxs: np.ndarray
  seed_timestamps: np.ndarray | None = None


def sampling_schema(
    schema: schema_lib.GraphSchema,
    target_edgeset: str,
    mask_target_edgeset: bool,
) -> schema_lib.GraphSchema:
  """Returns the schema used for sampling, without the masked target edgeset."""
  if mask_target_edgeset:
    schema = copy.deepcopy(schema)
    del schema.edge_sets[target_edgeset]
  return schema


def _shares_features(
    first_graph: in_memory_graph_lib.InMemoryGraph,
    second_graph: in_memory_graph_lib.InMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> bool:
  """Returns True if both graphs share identical feature buffers."""
  if first_graph is second_graph:
    return True
  for nodeset_name, nodeset_schema in schema.node_sets.items():
    first_nodeset = first_graph.node_sets[nodeset_name]
    second_nodeset = second_graph.node_sets[nodeset_name]
    if first_nodeset.num_nodes != second_nodeset.num_nodes:
      return False
    for feature_name in nodeset_schema.features:
      if (
          first_nodeset.features[feature_name]
          is not second_nodeset.features[feature_name]
      ):
        return False
  for edgeset_name, edgeset_schema in schema.edge_sets.items():
    if not edgeset_schema.features:
      continue
    first_edgeset = first_graph.edge_sets[edgeset_name]
    second_edgeset = second_graph.edge_sets[edgeset_name]
    if first_edgeset.num_edges() != second_edgeset.num_edges():
      return False
    for feature_name in edgeset_schema.features:
      if (
          first_edgeset.features[feature_name]
          is not second_edgeset.features[feature_name]
      ):
        return False
  return True


def strict_causal_target_edgeset_graph(
    graph: in_memory_graph_lib.InMemoryGraph,
    target_edgeset: str,
    edgeset_timestamp_features: Mapping[str, str],
) -> in_memory_graph_lib.InMemoryGraph:
  """Shifts target_edgeset timestamps by +1 so <= seed_ts enforces < seed_ts."""
  ts_feature = edgeset_timestamp_features.get(target_edgeset)
  if ts_feature is None or target_edgeset not in graph.edge_sets:
    return graph
  target_edgeset_data = graph.edge_sets[target_edgeset]
  if ts_feature not in target_edgeset_data.features:
    raise ValueError(
        f"Timestamp feature '{ts_feature}' not found in target edgeset"
        f" '{target_edgeset}'."
    )
  raw_ts = np.asarray(target_edgeset_data.features[ts_feature], dtype=np.int64)
  max_i64 = np.iinfo(np.int64).max
  shifted_ts = np.where(raw_ts < max_i64, raw_ts + 1, raw_ts)
  shifted_edgeset = in_memory_graph_lib.InMemoryEdgeSet(
      adjacency=target_edgeset_data.adjacency,
      features={**target_edgeset_data.features, ts_feature: shifted_ts},
  )
  return dataclasses.replace(
      graph, edge_sets={**graph.edge_sets, target_edgeset: shifted_edgeset}
  )


@dataclasses.dataclass(kw_only=True)
class GNNLinkDatasetPreparator:
  """Generates graph samples to train link prediction models.

  Before batching, each sample is composed of a positive source node, a positive
  target node, and "num_negative_nodes" negative target nodes.

  The available negative sampling strategies are:
  - Uniform negative.

  TODO(gbm): Add other negative sampling strategies.

  The following transformations are applied:
  - Feature normalization (e.g., soft quantile, indexing) using
    `dgf.analyse.feature_statistics_from_graphs` and
    `dgf.transform.AutoNormalizer`.
  - Padding graphs using `dgf.analyse.padding_from_graph_generator`.
  - Merging of batches of graphs using `dgf.transform.GraphMerger`.

  Attributes:
    graph: One of the graph format defined in data.Graph e.g. in-memory graph,
      generator of graph samples, path to graph samples.
    schema: The schema of the graph. The semantics of the features should be
      configured.
    batch_size: The desired size of each batch of seed edges. Set batch_size=1
      to avoid batching / merging.
    sampling_config: Configuration for sampling subgraphs around the seed nodes.
    source_sampling_plan: Configuration for sampling subgraphs around the seed
      nodes. If specified, replaces sampling_config for the source node.
    target_sampling_plan: Configuration for sampling subgraphs around the seed
      nodes. If specified, replaces sampling_config for the target node.
    drop_remainder: If `True`, the last batch of seed edges will be dropped if
      it contains fewer than `batch_size` elements.
    shuffle: If `True`, the seed edges are shuffled before batching.
    target_edgeset: The name of the edgeset in the schema that represents the
      links for which predictions are made.
    num_negative_nodes: The number of negative target nodes to sample for each
      positive target node.
    edge_neighbor_generator: Configuration for generating edge neighbors,
      including negative sampling strategies.
    seed_edge_idxs: Optional array of edge indices from `target_edgeset` to use
      as seeds. If None, all edges in `target_edgeset` are used.
    mask_seed_edge: Mask the seed edge from the sampling.
    mask_target_edgeset: Mask the seed egdgeset from the sampling.
    num_samples_for_stats: Number of graph samples used to compute feature and
      graph statistics, which are required for feature normalization and
      padding. Larger values lead to more precise statistics but increase the
      time taken during the initial preparation phase. If set to `None`,
      statistics will be computed using one sample for each edge in the seed
      edgeset.
    auto_normalize_config: Configuration for automatic feature normalization.
      Defaults to `normalize_lib.AutoNormalizeConfig()`.
    verbose_preparation: If true, display a progress bar during the preparation
      stage that appears only the first time `generate` is called.
    skip_overflow_padding_error: If padding is set, the merging stage can fail
      if the "padding" is not large enought. If
      skip_overflow_padding_error=True, such batch is skipped. If
      skip_overflow_padding_error=False, and error is raised.
    padding_margin: Extra fractional margin added to estimated padding sizes.
    strict_temporal_target_masking: When temporal_sampling is True, shifts
      target edgeset timestamps by +1 so edges at t == seed_ts are excluded.
  """

  # Required arguments
  graph: in_memory_graph_lib.InMemoryGraph
  schema: schema_lib.GraphSchema
  batch_size: int
  sampling_config: sampling_config_lib.SimpleSamplingConfig
  source_sampling_plan: sampling_config_lib.SamplingPlan | None = None
  target_sampling_plan: sampling_config_lib.SamplingPlan | None = None
  drop_remainder: bool
  shuffle: bool
  target_edgeset: str
  num_negative_nodes: int
  edge_neighbor_generator: (
      edge_neighbor_generator_lib.EdgeNeighborGeneratorConfig
  )
  seed_edge_idxs: np.ndarray | None = None
  mask_seed_edge: bool = False
  mask_target_edgeset: bool = False

  cache_normalized_features: bool = False
  cache_normalized_features_device: Literal["host", "device"] = "device"

  # Optional arguments
  num_samples_for_stats: int | None = 10000
  padding_margin: float = 0.1
  auto_normalize_config: normalize_lib.AutoNormalizeConfig = dataclasses.field(
      default_factory=normalize_lib.AutoNormalizeConfig
  )
  verbose_preparation: bool = True
  skip_overflow_padding_error: bool = False
  temporal_sampling: bool = False
  strict_temporal_target_masking: bool = True
  edgeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )

  # The is_prepared data computed by the `prepare()` method.
  live: LiveData | None = dataclasses.field(init=False, default=None)
  _generator_call_idx: int = dataclasses.field(init=False, default=0)

  def __post_init__(self):
    if self.batch_size <= 0:
      raise ValueError(f"batch_size must be positive, got {self.batch_size}")
    if self.mask_seed_edge and self.mask_target_edgeset:
      raise ValueError(
          "`mask_seed_edge` and `mask_target_edgeset` cannot both be True. If"
          " `mask_target_edgeset` is True, the entire target edgeset is removed"
          " from the sampling schema, making `mask_seed_edge` redundant."
      )
    if self.cache_normalized_features and (
        self.temporal_sampling
        or temporal_util.schema_has_dynamic_timeseries_features(self.schema)
    ):
      raise ValueError(
          "`cache_normalized_features=True` is not currently supported with"
          " `temporal_sampling=True` or dynamic timeseries features."
      )
    if self.temporal_sampling:
      if self.target_edgeset not in self.edgeset_timestamp_features:
        raise ValueError(
            f"The target edgeset '{self.target_edgeset}' must have a creation"
            " time feature when temporal_sampling=True. Set"
            " is_creation_time=True on the creation time feature in"
            f" schema.edge_sets['{self.target_edgeset}']."
        )

  def get_live(self) -> LiveData:
    if self.live is None:
      raise RuntimeError(
          "The dataset preparator has not been is_prepared yet. Call"
          " `prepare()` or `generate()` at least once before calling"
          " `generated_schema()`."
      )
    return self.live

  def is_prepared(self) -> bool:
    return self.live is not None

  def num_edge_in_seed_edgeset(self) -> int | None:
    """Number of nodes in the seed nodeset."""
    return self.get_live().num_edges_in_seed_edgeset

  def _compute_cache_plans(
      self,
      source_normalizer: normalize_lib.GraphNormalizer,
      target_normalizer: normalize_lib.GraphNormalizer,
  ) -> tuple[
      dataset_lib.NormalizedFeatureCachePlan,
      dataset_lib.NormalizedFeatureCachePlan,
  ]:
    """Computes normalized feature cache plans for source and target towers."""
    source_plan = dataset_lib.compute_normalized_feature_cache_plan(
        self.graph,
        self.schema,
        source_normalizer,
        has_sample_preprocessing=False,
    )
    target_plan = dataset_lib.compute_normalized_feature_cache_plan(
        self.graph,
        self.schema,
        target_normalizer,
        has_sample_preprocessing=False,
    )
    return source_plan, target_plan

  def prepare_from_existing_one(self, other: "GNNLinkDatasetPreparator"):
    """Pre-compute data (same as "prepare") but with an already computed cache.

    Instead of being recomputed, the following are grabbed from "other":
      - Feature statistics
      - Normalizer
      - Padding
      - Sampling plan

    Args:
      other: Another dataset preparator from which to copy the data.
    """
    other_live = other.get_live()

    source_cache_plan, target_cache_plan = self._compute_cache_plans(
        other_live.source_normalizer, other_live.target_normalizer
    )
    if self.cache_normalized_features and not (
        source_cache_plan.can_cache and target_cache_plan.can_cache
    ):
      self.cache_normalized_features = False

    sampling_schema = self._sampling_schema()
    edgeset_to_mask = self._edgeset_to_mask()

    # TODO(gbm): Don't instantiate a new sampler if this is using the same data
    # as the "other" preparator.

    sampler_graph = self._sampler_graph()
    source_sampler = in_memory_sampler_lib.create_sampler(
        graph=sampler_graph,
        plan=other_live.source_sampling_plan,
        schema=sampling_schema,
        batch_size=self.batch_size,
        edgeset_to_mask=edgeset_to_mask,
        return_features=not self.cache_normalized_features,
        return_node_idxs=self.cache_normalized_features,
        return_edge_idxs=(
            source_cache_plan.cached_edge_sets
            if self.cache_normalized_features
            else False
        ),
    )
    target_sampler = in_memory_sampler_lib.create_sampler(
        graph=sampler_graph,
        plan=other_live.target_sampling_plan,
        schema=sampling_schema,
        batch_size=self.batch_size * self.num_negative_nodes,
        edgeset_to_mask=edgeset_to_mask,
        return_features=not self.cache_normalized_features,
        return_node_idxs=self.cache_normalized_features,
        return_edge_idxs=(
            target_cache_plan.cached_edge_sets
            if self.cache_normalized_features
            else False
        ),
    )

    self.live = LiveData(
        source_feature_stats=other_live.source_feature_stats,
        target_feature_stats=other_live.target_feature_stats,
        source_normalizer=other_live.source_normalizer,
        target_normalizer=other_live.target_normalizer,
        positive_source_padding=other_live.positive_source_padding,
        positive_target_padding=other_live.positive_target_padding,
        negative_target_padding=other_live.negative_target_padding,
        source_sampling_plan=other_live.source_sampling_plan,
        target_sampling_plan=other_live.target_sampling_plan,
        source_sampler=source_sampler,
        target_sampler=target_sampler,
        num_edges_in_seed_edgeset=len(self.seed_edge_idxs)
        if self.seed_edge_idxs is not None
        else self.graph.edge_sets[self.target_edgeset].num_edges(),
        sampling_schema=sampling_schema,
    )

    if self.cache_normalized_features:
      if other.cache_normalized_features and _shares_features(
          self.graph, other.graph, sampling_schema
      ):
        self.cache_normalized_features_device = (
            other.cache_normalized_features_device
        )
        self.live.normalized_source_graph = other_live.normalized_source_graph
        self.live.normalized_target_graph = other_live.normalized_target_graph
        self.live.normalized_jax_source_graph = (
            other_live.normalized_jax_source_graph
        )
        self.live.normalized_jax_target_graph = (
            other_live.normalized_jax_target_graph
        )
      else:
        self._populate_normalized_feature_cache(
            self.live,
            other_live.source_normalizer,
            other_live.target_normalizer,
        )

  def _populate_normalized_feature_cache(
      self,
      live: LiveData,
      source_normalizer: normalize_lib.GraphNormalizer,
      target_normalizer: normalize_lib.GraphNormalizer,
  ) -> None:
    """Populates host or device normalized feature caches on live."""
    same_norm_cfg = normalize_lib.normalizer_configs_equal(
        source_normalizer.config, target_normalizer.config
    )
    if self.cache_normalized_features_device == "device":
      try:
        live.normalized_jax_source_graph = (
            source_normalizer.normalize_numpy_to_jax(
                self.graph, include_adjacencies=False
            )
        )
        if same_norm_cfg:
          live.normalized_jax_target_graph = live.normalized_jax_source_graph
        else:
          live.normalized_jax_target_graph = (
              target_normalizer.normalize_numpy_to_jax(
                  self.graph, include_adjacencies=False
              )
          )
        return
      except (jax.errors.JaxRuntimeError, RuntimeError) as e:
        if "RESOURCE_EXHAUSTED" not in str(e):
          raise
        log.warning(
            "Out of device memory caching normalized graph features; falling"
            " back to host cache."
        )
        self.cache_normalized_features_device = "host"
        live.normalized_jax_source_graph = None
        live.normalized_jax_target_graph = None

    if self.cache_normalized_features_device == "host":
      live.normalized_source_graph = source_normalizer.normalize_numpy(
          self.graph
      )
      live.normalized_target_graph = (
          live.normalized_source_graph
          if same_norm_cfg
          else target_normalizer.normalize_numpy(self.graph)
      )
    else:
      raise ValueError(
          "Unsupported cache_normalized_features_device:"
          f" {self.cache_normalized_features_device}"
      )

  def _build_neighbor_generator(
      self, sampler: in_memory_sampler_lib.Sampler | None
  ) -> edge_neighbor_generator_lib.EdgeNeighborGenerator:
    """Creates a per-call EdgeNeighborGenerator with incremented seed."""
    config = self.edge_neighbor_generator
    if (
        isinstance(
            config,
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig,
        )
        and config.seed is not None
    ):
      config = dataclasses.replace(
          config, seed=config.seed + self._generator_call_idx
      )
      self._generator_call_idx += 1
    return edge_neighbor_generator_lib.EdgeNeighborGenerator(
        self.graph,
        self.schema,
        self.target_edgeset,
        self.num_negative_nodes,
        config=config,
        sampler=sampler,
    )

  def _sampler_graph(self) -> in_memory_graph_lib.InMemoryGraph:
    if (
        self.temporal_sampling
        and self.mask_seed_edge
        and self.strict_temporal_target_masking
    ):
      return strict_causal_target_edgeset_graph(
          self.graph, self.target_edgeset, self.edgeset_timestamp_features
      )
    return self.graph

  def _sampling_schema(self) -> schema_lib.GraphSchema:
    return sampling_schema(
        self.schema, self.target_edgeset, self.mask_target_edgeset
    )

  def _edgeset_to_mask(self) -> str | None:
    return (
        self.target_edgeset
        if self.mask_seed_edge and not self.temporal_sampling
        else None
    )

  def prepare(self):
    """Pre-compute and prepare what is necessary for the generation.

    Can only be called once. Called automatically the first time "generate" is
    called.
    """
    if self.live is not None:
      raise ValueError("prepare() can only be called once.")

    # TODO(gbm): Add support for pre-generated graph samples.
    self._prepare_on_in_memory_graph()

  def _in_memory_generate_node_ids(
      self,
      nei_generator: edge_neighbor_generator_lib.EdgeNeighborGenerator,
  ) -> Iterator[NodeIdsBatch]:
    """Generates batches of pos src nodes, pos trg nodes, and neg trg nodes."""

    target_edgeset_data = self.graph.edge_sets[self.target_edgeset]

    for batch_edge_idxs in util.batch_indices_generator(
        self.seed_edge_idxs
        if self.seed_edge_idxs is not None
        else target_edgeset_data.num_edges(),
        batch_size=self.batch_size,
        drop_remainder=self.drop_remainder,
        shuffle=self.shuffle,
    ):
      nei = nei_generator.generate(batch_edge_idxs)
      seed_timestamps = None
      if self.temporal_sampling:
        ts_feature = self.edgeset_timestamp_features[self.target_edgeset]
        seed_timestamps = target_edgeset_data.features[ts_feature][
            batch_edge_idxs
        ]
      yield NodeIdsBatch(
          pos_src_node_idxs=nei.pos_src_node_idxs,
          pos_trg_node_idxs=nei.pos_trg_node_idxs,
          neg_trg_node_idxs=nei.neg_trg_node_idxs,
          edge_idxs=batch_edge_idxs,
          seed_timestamps=seed_timestamps,
      )

  def _prepare_on_in_memory_graph(self):
    """Prepares the dataset from an in-memory graph."""

    # Create sampler
    if self.verbose_preparation:
      log.info("Create graph sampler")

    if (
        self.sampling_config.seed_nodeset
        != self.schema.edge_sets[self.target_edgeset].source
    ):
      raise ValueError(
          "The `sampling_config.seed_nodeset` must match the source nodeset of "
          "the `target_edgeset` when preparing for link prediction. "
          f"Expected '{self.schema.edge_sets[self.target_edgeset].source}', "
          f"but got '{self.sampling_config.seed_nodeset}'."
      )

    # TODO(gbm): Require to either exclude the target edgeset from the sampling,
    # enable temporal aware sampling on the target edgeset, or mask the target
    # edge in the sampling.

    sampling_schema = self._sampling_schema()
    edgeset_to_mask = self._edgeset_to_mask()

    source_plan = (
        self.source_sampling_plan
        if self.source_sampling_plan is not None
        else sampling_config_lib.simple_sampling_config_to_sampling_plan(
            self.sampling_config, sampling_schema
        )
        if isinstance(
            self.sampling_config, sampling_config_lib.SimpleSamplingConfig
        )
        else self.sampling_config
    )
    target_plan_config = dataclasses.replace(
        self.sampling_config,
        seed_nodeset=self.schema.edge_sets[self.target_edgeset].target,
    )
    target_plan = (
        self.target_sampling_plan
        if self.target_sampling_plan is not None
        else sampling_config_lib.simple_sampling_config_to_sampling_plan(
            target_plan_config, sampling_schema
        )
        if isinstance(
            target_plan_config, sampling_config_lib.SimpleSamplingConfig
        )
        else target_plan_config
    )

    sampler_graph = self._sampler_graph()
    source_sampler = in_memory_sampler_lib.create_sampler(
        graph=sampler_graph,
        plan=source_plan,
        schema=sampling_schema,
        batch_size=self.batch_size,
        edgeset_to_mask=edgeset_to_mask,
    )
    target_sampler = in_memory_sampler_lib.create_sampler(
        graph=sampler_graph,
        plan=target_plan,
        schema=sampling_schema,
        batch_size=self.batch_size * self.num_negative_nodes,
        edgeset_to_mask=edgeset_to_mask,
    )

    nei_generator = self._build_neighbor_generator(source_sampler)

    # Generate raw samples to compute feature statistics and data normalization.

    def gen_raw_source_samples() -> Iterator[in_memory_graph_lib.InMemoryGraph]:
      """Generate graph samples for the source nodeset."""
      while True:
        for batch_seed in self._in_memory_generate_node_ids(nei_generator):
          masked_edge_idxs = (
              batch_seed.edge_idxs
              if self.mask_seed_edge and batch_seed.seed_timestamps is None
              else None
          )
          samples = source_sampler.sample(
              batch_seed.pos_src_node_idxs,
              masked_edge_idxs=masked_edge_idxs,
              seed_timestamps=batch_seed.seed_timestamps,
          )
          for sample in samples:
            yield sample

    def gen_raw_target_samples() -> Iterator[in_memory_graph_lib.InMemoryGraph]:
      """Generate graph samples for the target nodeset."""
      while True:
        for batch_seed in self._in_memory_generate_node_ids(nei_generator):
          masked_edge_idxs = (
              batch_seed.edge_idxs
              if self.mask_seed_edge and batch_seed.seed_timestamps is None
              else None
          )
          # We generate both positive and negative samples.
          pos_trg_samples = target_sampler.sample(
              batch_seed.pos_trg_node_idxs,
              masked_edge_idxs=masked_edge_idxs,
              seed_timestamps=batch_seed.seed_timestamps,
          )
          neg_seed_timestamps = (
              np.repeat(batch_seed.seed_timestamps, self.num_negative_nodes)
              if batch_seed.seed_timestamps is not None
              else None
          )
          neg_masked_edge_idxs = (
              np.repeat(batch_seed.edge_idxs, self.num_negative_nodes, axis=0)
              if self.mask_seed_edge and batch_seed.seed_timestamps is None
              else None
          )
          neg_trg_samples = target_sampler.sample(
              batch_seed.neg_trg_node_idxs.flatten(),
              masked_edge_idxs=neg_masked_edge_idxs,
              seed_timestamps=neg_seed_timestamps,
          )
          for sample in pos_trg_samples:
            yield sample
          for sample in neg_trg_samples:
            yield sample

    gen_raw_source_samples_iter = gen_raw_source_samples()
    gen_raw_target_samples_iter = gen_raw_target_samples()
    if self.num_samples_for_stats is not None:
      # Note: The generators above yield individual samples, not batches.
      gen_raw_source_samples_iter = itertools.islice(
          gen_raw_source_samples_iter,
          self.num_samples_for_stats,
      )
      gen_raw_target_samples_iter = itertools.islice(
          gen_raw_target_samples_iter,
          self.num_samples_for_stats,
      )

    # Compute the feature statistics (for the feature normalization)
    if self.verbose_preparation:
      log.info("Compute feature statistics")
    if source_plan == target_plan:
      # Homogeneous source and target views share one pooled stats pass so both
      # towers receive identical normalizer configs and can share encoders/caches.
      shared_feature_stats = (
          in_process_feature_statistics_lib.feature_statistics_from_graphs(
              itertools.chain(
                  gen_raw_source_samples_iter, gen_raw_target_samples_iter
              ),
              sampling_schema,
          )
      )
      source_feature_stats = shared_feature_stats
      target_feature_stats = shared_feature_stats
    else:
      source_feature_stats = (
          in_process_feature_statistics_lib.feature_statistics_from_graphs(
              gen_raw_source_samples_iter, sampling_schema
          )
      )
      target_feature_stats = (
          in_process_feature_statistics_lib.feature_statistics_from_graphs(
              gen_raw_target_samples_iter, sampling_schema
          )
      )

    if self.verbose_preparation:
      log.info("  Source stats:\n%s", source_feature_stats)
      log.info("  Target stats:\n%s", target_feature_stats)

    # Generate samples to estimate padding.
    # Note: Unlike feature statistics, positive and negative target samples are
    # processed independently for padding, requiring separate padding
    # calculations.

    graph_merger = merge_lib.GraphMerger(
        schema=sampling_schema, padding=None, sentinel_offset=True
    )

    late_temporal_batches: list[NodeIdsBatch] = []
    if self.temporal_sampling:
      target_edgeset_data = self.graph.edge_sets[self.target_edgeset]
      ts_feature = self.edgeset_timestamp_features[self.target_edgeset]
      num_total_edges = target_edgeset_data.num_edges()
      assert num_total_edges is not None
      candidate_idxs = (
          np.asarray(self.seed_edge_idxs, dtype=np.int64)
          if self.seed_edge_idxs is not None
          else np.arange(num_total_edges, dtype=np.int64)
      )
      if len(candidate_idxs) >= self.batch_size:
        candidate_ts = target_edgeset_data.features[ts_feature][candidate_idxs]
        tail_count = min(
            len(candidate_idxs),
            _NUM_LATE_TEMPORAL_PADDING_BATCHES * self.batch_size,
        )
        tail_pos = np.argpartition(
            candidate_ts, len(candidate_ts) - tail_count
        )[-tail_count:]
        late_edge_idxs = candidate_idxs[tail_pos]
        for start in range(
            0, tail_count - self.batch_size + 1, self.batch_size
        ):
          batch_edge_idxs = late_edge_idxs[start : start + self.batch_size]
          nei = nei_generator.generate(batch_edge_idxs)
          late_temporal_batches.append(
              NodeIdsBatch(
                  pos_src_node_idxs=nei.pos_src_node_idxs,
                  pos_trg_node_idxs=nei.pos_trg_node_idxs,
                  neg_trg_node_idxs=nei.neg_trg_node_idxs,
                  edge_idxs=batch_edge_idxs,
                  seed_timestamps=target_edgeset_data.features[ts_feature][
                      batch_edge_idxs
                  ],
              )
          )

    def _iter_padding_seed_batches() -> Iterator[NodeIdsBatch]:
      yield from late_temporal_batches
      while True:
        yield from self._in_memory_generate_node_ids(nei_generator)

    def gen_merged_positive_source_samples() -> (
        Iterator[in_memory_graph_lib.InMemoryGraph]
    ):
      for batch_seed in _iter_padding_seed_batches():
        masked_edge_idxs = (
            batch_seed.edge_idxs
            if self.mask_seed_edge and batch_seed.seed_timestamps is None
            else None
        )
        samples = source_sampler.sample(
            batch_seed.pos_src_node_idxs,
            masked_edge_idxs=masked_edge_idxs,
            seed_timestamps=batch_seed.seed_timestamps,
        )
        merged_samples, _ = graph_merger(samples)
        yield merged_samples

    def gen_merged_positive_target_samples() -> (
        Iterator[in_memory_graph_lib.InMemoryGraph]
    ):
      for batch_seed in _iter_padding_seed_batches():
        masked_edge_idxs = (
            batch_seed.edge_idxs
            if self.mask_seed_edge and batch_seed.seed_timestamps is None
            else None
        )
        samples = target_sampler.sample(
            batch_seed.pos_trg_node_idxs,
            masked_edge_idxs=masked_edge_idxs,
            seed_timestamps=batch_seed.seed_timestamps,
        )
        merged_samples, _ = graph_merger(samples)
        yield merged_samples

    def gen_merged_negative_target_samples() -> (
        Iterator[in_memory_graph_lib.InMemoryGraph]
    ):
      for batch_seed in _iter_padding_seed_batches():
        neg_seed_timestamps = (
            np.repeat(batch_seed.seed_timestamps, self.num_negative_nodes)
            if batch_seed.seed_timestamps is not None
            else None
        )
        neg_masked_edge_idxs = (
            np.repeat(batch_seed.edge_idxs, self.num_negative_nodes, axis=0)
            if self.mask_seed_edge and batch_seed.seed_timestamps is None
            else None
        )
        samples = target_sampler.sample(
            batch_seed.neg_trg_node_idxs.flatten(),
            masked_edge_idxs=neg_masked_edge_idxs,
            seed_timestamps=neg_seed_timestamps,
        )
        merged_samples, _ = graph_merger(samples)
        yield merged_samples

    gen_merged_positive_source_samples_iter = (
        gen_merged_positive_source_samples()
    )
    gen_merged_positive_target_samples_iter = (
        gen_merged_positive_target_samples()
    )
    gen_merged_negative_target_samples_iter = (
        gen_merged_negative_target_samples()
    )
    if self.num_samples_for_stats is not None:
      # Limit the number of merged batches used to compute the paddings while
      # ensuring at least a minimum number of batches are observed.
      min_pad_batches = min(
          max(1, self.num_samples_for_stats), _MIN_PADDING_ESTIMATION_BATCHES
      )
      num_pos_pad_batches = max(
          min_pad_batches, self.num_samples_for_stats // self.batch_size
      )
      num_neg_pad_batches = max(
          min_pad_batches,
          self.num_samples_for_stats
          // max(1, self.batch_size * max(1, self.num_negative_nodes)),
      )
      gen_merged_positive_source_samples_iter = itertools.islice(
          gen_merged_positive_source_samples_iter,
          num_pos_pad_batches,
      )
      gen_merged_positive_target_samples_iter = itertools.islice(
          gen_merged_positive_target_samples_iter,
          num_pos_pad_batches,
      )
      gen_merged_negative_target_samples_iter = itertools.islice(
          gen_merged_negative_target_samples_iter,
          num_neg_pad_batches,
      )

    # Compute the batched graph statistics (for the padding)
    if self.verbose_preparation:
      log.info("Compute graph statistics for padding")

    effective_padding_margin = (
        max(self.padding_margin, _MIN_TEMPORAL_PADDING_MARGIN)
        if self.temporal_sampling
        else self.padding_margin
    )
    positive_source_padding = padding_lib.padding_from_graph_generator(
        sampling_schema,
        gen_merged_positive_source_samples_iter,
        relative_margin=effective_padding_margin,
        max_timeseries_len=source_plan.max_timeseries_len,
    )
    positive_target_padding = padding_lib.padding_from_graph_generator(
        sampling_schema,
        gen_merged_positive_target_samples_iter,
        relative_margin=effective_padding_margin,
        max_timeseries_len=target_plan.max_timeseries_len,
    )
    negative_target_padding = padding_lib.padding_from_graph_generator(
        sampling_schema,
        gen_merged_negative_target_samples_iter,
        relative_margin=effective_padding_margin,
        max_timeseries_len=target_plan.max_timeseries_len,
    )

    if self.verbose_preparation:
      log.info(
          "  positive source padding: %s",
          padding_lib.print_padding(
              positive_source_padding, return_output=True, header=False
          ),
      )
      log.info(
          "  positive target padding: %s",
          padding_lib.print_padding(
              positive_target_padding, return_output=True, header=False
          ),
      )
      log.info(
          "  negative target padding: %s",
          padding_lib.print_padding(
              negative_target_padding, return_output=True, header=False
          ),
      )

    source_padded_schema = sampling_schema
    if timeseries_padding.has_timeseries_padding(positive_source_padding):
      source_padded_schema = timeseries_padding.pad_timeseries_schema(
          sampling_schema, padding=positive_source_padding
      )
    target_padded_schema = sampling_schema
    if timeseries_padding.has_timeseries_padding(positive_target_padding):
      target_padded_schema = timeseries_padding.pad_timeseries_schema(
          sampling_schema, padding=positive_target_padding
      )

    self.auto_normalize_config.has_seed_timestamps = (
        self._target_edgeset_timestamp_feature() is not None
    )

    source_normalizer = normalize_lib.auto_normalize(
        schema=source_padded_schema,
        stats=source_feature_stats,
        config=self.auto_normalize_config,
    )
    if (
        target_feature_stats is source_feature_stats
        and target_padded_schema == source_padded_schema
    ):
      target_normalizer = source_normalizer
    else:
      target_normalizer = normalize_lib.auto_normalize(
          schema=target_padded_schema,
          stats=target_feature_stats,
          config=self.auto_normalize_config,
      )

    source_cache_plan, target_cache_plan = self._compute_cache_plans(
        source_normalizer, target_normalizer
    )
    if self.cache_normalized_features and not (
        source_cache_plan.can_cache and target_cache_plan.can_cache
    ):
      self.cache_normalized_features = False

    self.live = LiveData(
        source_feature_stats=source_feature_stats,
        target_feature_stats=target_feature_stats,
        source_normalizer=source_normalizer,
        target_normalizer=target_normalizer,
        positive_source_padding=positive_source_padding,
        positive_target_padding=positive_target_padding,
        negative_target_padding=negative_target_padding,
        source_sampling_plan=source_plan,
        target_sampling_plan=target_plan,
        source_sampler=source_sampler,
        target_sampler=target_sampler,
        num_edges_in_seed_edgeset=len(self.seed_edge_idxs)
        if self.seed_edge_idxs is not None
        else self.graph.edge_sets[self.target_edgeset].num_edges(),
        sampling_schema=sampling_schema,
    )

    if self.cache_normalized_features:
      # Configure samplers to return node idxs and cached edge-set idxs only.
      source_sampler.set_return_options(
          return_features=False,
          return_node_idxs=True,
          return_edge_idxs=source_cache_plan.cached_edge_sets,
      )
      target_sampler.set_return_options(
          return_features=False,
          return_node_idxs=True,
          return_edge_idxs=target_cache_plan.cached_edge_sets,
      )
      self._populate_normalized_feature_cache(
          self.live, source_normalizer, target_normalizer
      )

  def _sample_and_merge(
      self,
      live: LiveData,
      batch_seed: NodeIdsBatch,
      padding: bool = True,
  ) -> GNNLinkDatasetPreparatorSample:
    """Samples subgraphs and merges them into batched graphs.

    Args:
      live: The live data computed during preparation.
      batch_seed: The seed nodes and edge indices for sampling.
      padding: Whether to pad the merged graphs.

    Returns:
      A tuple containing:
        - A tuple of merged graphs: positive source, positive target, negative
          target.
        - A tuple of merge offsets dictionaries for each merged graph.
    """
    if padding:
      if live.padded_samplers is None:
        live.padded_samplers = (
            live.source_sampler.with_padding(live.positive_source_padding),
            live.target_sampler.with_padding(live.positive_target_padding),
            live.target_sampler.with_padding(live.negative_target_padding),
        )
      pos_src_sampler, pos_trg_sampler, neg_trg_sampler = live.padded_samplers
    else:
      pos_src_sampler = live.source_sampler
      pos_trg_sampler = neg_trg_sampler = live.target_sampler

    masked_edge_idxs = (
        batch_seed.edge_idxs
        if self.mask_seed_edge and batch_seed.seed_timestamps is None
        else None
    )
    # Positive source
    pos_src_merged, pos_src_offsets = pos_src_sampler.sample_merged(
        batch_seed.pos_src_node_idxs,
        masked_edge_idxs=masked_edge_idxs,
        seed_timestamps=batch_seed.seed_timestamps,
    )

    # Positive target
    pos_trg_merged, pos_trg_offsets = pos_trg_sampler.sample_merged(
        batch_seed.pos_trg_node_idxs,
        masked_edge_idxs=masked_edge_idxs,
        seed_timestamps=batch_seed.seed_timestamps,
    )

    # Negative target
    neg_seed_timestamps = (
        np.repeat(batch_seed.seed_timestamps, self.num_negative_nodes)
        if batch_seed.seed_timestamps is not None
        else None
    )
    neg_masked_edge_idxs = (
        np.repeat(batch_seed.edge_idxs, self.num_negative_nodes, axis=0)
        if self.mask_seed_edge and batch_seed.seed_timestamps is None
        else None
    )
    neg_trg_merged, neg_trg_offsets = neg_trg_sampler.sample_merged(
        batch_seed.neg_trg_node_idxs.flatten(),
        masked_edge_idxs=neg_masked_edge_idxs,
        seed_timestamps=neg_seed_timestamps,
    )

    return GNNLinkDatasetPreparatorSample(
        positive_source_graph=pos_src_merged,
        positive_target_graph=pos_trg_merged,
        negative_target_graph=neg_trg_merged,
        positive_source_offsets=pos_src_offsets,
        positive_target_offsets=pos_trg_offsets,
        negative_target_offsets=neg_trg_offsets,
    )

  def _target_edgeset_timestamp_feature(self) -> str | None:
    if self.target_edgeset in self.edgeset_timestamp_features:
      return self.edgeset_timestamp_features[self.target_edgeset]
    return temporal_util.creation_time_feature_name(
        self.schema.edge_sets[self.target_edgeset].features
    )

  def _get_batch_seed_timestamps(
      self, batch_seed: NodeIdsBatch
  ) -> np.ndarray:
    if batch_seed.seed_timestamps is not None:
      return np.asarray(batch_seed.seed_timestamps).reshape(-1)
    ts_feature = self._target_edgeset_timestamp_feature()
    if ts_feature is None:
      raise ValueError(
          f"The target edgeset '{self.target_edgeset}' must have a creation"
          " time feature when the normalizer requires seed_timestamps."
      )
    return np.asarray(
        self.graph.edge_sets[self.target_edgeset].features[ts_feature][
            batch_seed.edge_idxs
        ]
    ).reshape(-1)

  def _normalize_batch_sample(
      self,
      sample: in_memory_graph_lib.InMemoryGraph,
      merge_offsets: dict[str, np.ndarray],
      normalizer: normalize_lib.GraphNormalizer,
      sampling_schema: schema_lib.GraphSchema,
      seed_timestamps: np.ndarray | None,
  ) -> in_memory_graph_lib.InMemoryGraph:
    normalizer_kwargs = {}
    if "seed_timestamps" in normalizer.accepted_kwargs:
      assert seed_timestamps is not None
      normalizer_kwargs["seed_timestamps"] = (
          temporal_util.expand_batch_seed_timestamps(
              sample=sample,
              merge_offsets=merge_offsets,
              schema=sampling_schema,
              seed_timestamps=seed_timestamps,
          )
      )
    return normalizer.normalize_numpy(sample, **normalizer_kwargs)

  def _normalize_raw_sample(
      self,
      live: LiveData,
      raw: GNNLinkDatasetPreparatorSample,
      batch_seed: NodeIdsBatch,
  ) -> tuple[
      in_memory_graph_lib.InMemoryGraph,
      in_memory_graph_lib.InMemoryGraph,
      in_memory_graph_lib.InMemoryGraph,
  ]:
    sampling_schema = live.sampling_schema or self._sampling_schema()
    needs_seed_timestamps = (
        "seed_timestamps" in live.source_normalizer.accepted_kwargs
        or "seed_timestamps" in live.target_normalizer.accepted_kwargs
    )
    seed_timestamps = (
        self._get_batch_seed_timestamps(batch_seed)
        if needs_seed_timestamps
        else None
    )
    neg_seed_timestamps = (
        np.repeat(seed_timestamps, self.num_negative_nodes)
        if seed_timestamps is not None
        else None
    )
    pos_src_graph = self._normalize_batch_sample(
        sample=raw.positive_source_graph,
        merge_offsets=raw.positive_source_offsets,
        normalizer=live.source_normalizer,
        sampling_schema=sampling_schema,
        seed_timestamps=seed_timestamps,
    )
    pos_trg_graph = self._normalize_batch_sample(
        sample=raw.positive_target_graph,
        merge_offsets=raw.positive_target_offsets,
        normalizer=live.target_normalizer,
        sampling_schema=sampling_schema,
        seed_timestamps=seed_timestamps,
    )
    neg_trg_graph = self._normalize_batch_sample(
        sample=raw.negative_target_graph,
        merge_offsets=raw.negative_target_offsets,
        normalizer=live.target_normalizer,
        sampling_schema=sampling_schema,
        seed_timestamps=neg_seed_timestamps,
    )
    return pos_src_graph, pos_trg_graph, neg_trg_graph

  def _generate_one(
      self,
      live: LiveData,
      batch_seed: NodeIdsBatch,
      padding: bool = True,
  ) -> GNNLinkDatasetPreparatorSample:
    raw = self._sample_and_merge(live, batch_seed, padding)

    if self.cache_normalized_features:
      if (
          live.normalized_source_graph is None
          or live.normalized_target_graph is None
      ):
        raise RuntimeError(
            "Cached normalized graph is not available in numpy format. If using"
            " device cache, use generate_jax()."
        )
      sampling_schema = live.sampling_schema or self._sampling_schema()
      pos_src_graph = (
          node_prediction_dataset_lib.attach_features_from_numpy_graph(
              live.normalized_source_graph,
              raw.positive_source_graph,
              sampling_schema,
          )
      )
      pos_trg_graph = (
          node_prediction_dataset_lib.attach_features_from_numpy_graph(
              live.normalized_target_graph,
              raw.positive_target_graph,
              sampling_schema,
          )
      )
      neg_trg_graph = (
          node_prediction_dataset_lib.attach_features_from_numpy_graph(
              live.normalized_target_graph,
              raw.negative_target_graph,
              sampling_schema,
          )
      )
    else:
      pos_src_graph, pos_trg_graph, neg_trg_graph = self._normalize_raw_sample(
          live, raw, batch_seed
      )

    return GNNLinkDatasetPreparatorSample(
        positive_source_graph=pos_src_graph,
        positive_target_graph=pos_trg_graph,
        negative_target_graph=neg_trg_graph,
        positive_source_offsets=raw.positive_source_offsets,
        positive_target_offsets=raw.positive_target_offsets,
        negative_target_offsets=raw.negative_target_offsets,
        positive_target_node_idxs=batch_seed.pos_trg_node_idxs,
        negative_target_node_idxs=batch_seed.neg_trg_node_idxs,
    )

  def generate(
      self,
  ) -> Iterator[GNNLinkDatasetPreparatorSample]:
    """Generates graph samples and the merging node offsets.

    Yields:
      A tuple containing the normalized, merged, and padded graph sample, and
      the merging node offsets.
    """

    live = self.get_live()
    nei_generator = self._build_neighbor_generator(live.source_sampler)
    for batch_seed in self._in_memory_generate_node_ids(nei_generator):

      try:
        yield self._generate_one(live, batch_seed)

      except ValueError as e:
        if self.skip_overflow_padding_error:
          log.warning(
              (
                  "Skipping batch due to padding overflow. Consider increasing"
                  " num_samples_for_stats. Error: %s"
              ),
              e,
          )
          continue
        raise e

  def _generate_one_jax(
      self,
      live: LiveData,
      batch_seed: NodeIdsBatch,
      padding: bool = True,
  ) -> GNNLinkDatasetPreparatorJaxSample:
    raw = self._sample_and_merge(live, batch_seed, padding)

    if self.cache_normalized_features:
      norm_src = (
          live.normalized_jax_source_graph or live.normalized_source_graph
      )
      norm_trg = (
          live.normalized_jax_target_graph or live.normalized_target_graph
      )
      (
          pos_src_jax,
          pos_src_offsets,
      ) = node_prediction_dataset_lib.attach_features_from_jax_graph_and_cast_to_jax(
          norm_src, raw.positive_source_graph, raw.positive_source_offsets  # pyrefly: ignore[bad-argument-type]
      )
      (
          pos_trg_jax,
          pos_trg_offsets,
      ) = node_prediction_dataset_lib.attach_features_from_jax_graph_and_cast_to_jax(
          norm_trg, raw.positive_target_graph, raw.positive_target_offsets  # pyrefly: ignore[bad-argument-type]
      )
      (
          neg_trg_jax,
          neg_trg_offsets,
      ) = node_prediction_dataset_lib.attach_features_from_jax_graph_and_cast_to_jax(
          norm_trg, raw.negative_target_graph, raw.negative_target_offsets  # pyrefly: ignore[bad-argument-type]
      )
    else:
      pos_src_norm, pos_trg_norm, neg_trg_norm = self._normalize_raw_sample(
          live, raw, batch_seed
      )

      pos_src_jax, pos_src_offsets = jax_lib.graph_and_arrays_to_jax(
          pos_src_norm, raw.positive_source_offsets, may_alias=False
      )
      pos_trg_jax, pos_trg_offsets = jax_lib.graph_and_arrays_to_jax(
          pos_trg_norm, raw.positive_target_offsets, may_alias=False
      )
      neg_trg_jax, neg_trg_offsets = jax_lib.graph_and_arrays_to_jax(
          neg_trg_norm, raw.negative_target_offsets, may_alias=False
      )

    return GNNLinkDatasetPreparatorJaxSample(
        positive_source_graph=pos_src_jax,
        positive_target_graph=pos_trg_jax,
        negative_target_graph=neg_trg_jax,
        positive_source_offsets=pos_src_offsets,
        positive_target_offsets=pos_trg_offsets,
        negative_target_offsets=neg_trg_offsets,
        positive_target_node_idxs=jnp.asarray(
            batch_seed.pos_trg_node_idxs, dtype=jnp.int32
        ),
        negative_target_node_idxs=jnp.asarray(
            batch_seed.neg_trg_node_idxs, dtype=jnp.int32
        ),
    )

  def generate_jax(
      self,
  ) -> Iterator[GNNLinkDatasetPreparatorJaxSample]:
    """Generates jax batched + normalized graph samples."""

    live = self.get_live()
    nei_generator = self._build_neighbor_generator(live.source_sampler)
    for batch_seed in self._in_memory_generate_node_ids(nei_generator):
      try:
        yield self._generate_one_jax(live, batch_seed)

      except ValueError as e:
        if self.skip_overflow_padding_error:
          log.warning(
              (
                  "Skipping batch due to padding overflow. Consider increasing"
                  " num_samples_for_stats. Error: %s"
              ),
              e,
          )
          continue
        raise e

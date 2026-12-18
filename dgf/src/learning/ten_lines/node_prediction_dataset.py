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

"""Prepare training datast for the 10-line node prediction model.

The main utility GNNDatasetPreparator generates normalized, padded and batched
graph samples for node prediction.
"""

from collections.abc import Callable, Iterator, Sequence
from collections.abc import Iterator, Mapping
import dataclasses
import itertools
from typing import Literal
from dgf.src.analyse import in_process_feature_statistics as in_process_feature_statistics_lib
from dgf.src.analyse import padding as padding_lib
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.io import jax as jax_lib
from dgf.src.learning.jax import common as jax_common_lib
from dgf.src.learning.ten_lines import common
from dgf.src.learning.ten_lines import dataset
from dgf.src.learning.ten_lines import inference
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import temporal as sampling_temporal_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.transform import normalize_text as normalize_text_lib
from dgf.src.transform import timeseries_padding
from dgf.src.util import log
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util
import jax
import jax.numpy as jnp
import numpy as np


# TODO(gbm): Rename to better class name.
@dataclasses.dataclass
class LiveData:
  """Data computed during the "preparation" stage of the dataset preparator."""

  feature_stats: statistics_lib.GraphFeatureStatistics
  normalizer: normalize_lib.GraphNormalizer
  padding: padding_data_lib.Padding
  sampling_plan: sampling_config_lib.SamplingPlan
  num_nodes_in_seed_nodeset: int | None
  sample_generator: dataset.SampleGeneratorFromAnything
  normalized_graph: in_memory_graph_lib.InMemoryGraph | None = None
  normalized_jax_graph: jax_in_memory_graph.JaxInMemoryGraph | None = None
  timeseries_schema_cache: temporal_util.TimeseriesSchemaCache | None = None


@dataclasses.dataclass(kw_only=True)
class GNNDatasetPreparator:
  """Generates graph samples to train node prediction models.

  The following transformations are applied:
  - Feature normalization (e.g., soft quantile, indexing) using
    `dgf.analyse.feature_statistics_from_graphs` and
    `dgf.transform.AutoNormalizer`.
  - Padding graphs using `dgf.analyse.padding_from_graph_generator`.
  - Merging of batches of graphs using `dgf.transform.GraphMerger`.

  This class is intended for basic GNN pipelines. For advanced GNN pipelines,
  users should apply those transformations manually.

  Usage example:

  ```python
  graph, schema = dgf.io.read_graph(DATASET_DIR)

  train_dataset = dgf.transform.GNNDatasetPreparator(
      graph=raw_graph,
      schema=raw_schema,
      sampling_config=dgf.sampling.SimpleSamplingConfig(
          seed_nodeset="nodes",
          num_hops=2,
          hop_width=3,
          reverse=True,
      ),
      batch_size=10,
      drop_remainder=True,
      shuffle=True,
  )

  # Generate batched, normalized, padded graphs.
  for graph_sample, merge_offsets in train_dataset.generate():
    print(graph_sample)
    print(merge_offsets)
    break
  ```

  Attributes:
    graph: One of the graph format defined in data.Graph e.g. in-memory graph,
      generator of graph samples, path to graph samples.
    schema: The schema of the graph. The semantics of the features should be
      configured.
    batch_size: The desired size of each batch of seed nodes. Set batch_size=1
      to avoid batching / merging.
    sampling_plan: Configuration for sampling subgraphs around the seed nodes.
    drop_remainder: If `True`, the last batch of seed nodes will be dropped if
      it contains fewer than `batch_size` elements.
    shuffle: If `True`, the seed nodes are shuffled before batching.
    num_samples_for_stats: Number of graph samples used to compute feature and
      graph statistics, which are required for feature normalization and
      padding. Larger values lead to more precise statistics but increase the
      time taken during the initial preparation phase. If set to `None`,
      statistics will be computed using one sample for each node in the seed
      nodeset.
    auto_normalize_config: Configuration for automatic feature normalization.
      Defaults to `normalize_lib.AutoNormalizeConfig()`.
    verbose_preparation: If true, display a progress bar during the preparation
      stage that appears only the first time `generate` is called.
    skip_overflow_padding_error: If padding is set, the merging stage can fail
      if the "padding" is not large enought. If
      skip_overflow_padding_error=True, such batch is skipped. If
      skip_overflow_padding_error=False, and error is raised.
    format: The format of the graph. If set to AUTO, the format will be inferred
      from the graph object.
    seed_node_idxs: Optional array of node indices to use as seeds for sampling.
      If None, all nodes in the seed nodeset are used.
    temporal_sampling: True if the sampling relies on timestamp features to
      condition the sampling.
    edgeset_timestamp_features: Optional dictionary mapping edgeset names to the
      feature name containing timestamp information.
    nodeset_timestamp_features: Optional dictionary mapping nodeset names to the
      feature name containing timestamp information.
    cache_normalized_features: If True, pre-compute the normalized features
      during the preparation stage instead of computing them on the fly in the
      generator. This optioncan speeds up data generation/training but increases
      memory consumption. This option is only available for in memory graph
      inputs.
    cache_normalized_features_device: Specifies the device ("host" for RAM or
      "device" for GPU/TPU) to store the cached normalized features. Caching
      features on the same device used for training reduces host-device
      communication, potentially speeding up training, but increases memory
      consumption on the device.
    target_column: Optional name of the target feature column on the seed
      nodeset. When specified, feature statistics for this column are computed
      over seed nodes only rather than all sampled neighbor nodes.
  """

  # Required arguments
  graph: dataset.Graph
  schema: schema_lib.GraphSchema
  batch_size: int
  sampling_plan: sampling_config_lib.SamplingPlan
  drop_remainder: bool
  shuffle: bool
  format: dataset.GraphFormat | str = dataset.GraphFormat.AUTO
  seed_node_idxs: np.ndarray | None = None

  # Optional arguments
  num_samples_for_stats: int | None = 10000
  auto_normalize_config: normalize_lib.AutoNormalizeConfig = dataclasses.field(
      default_factory=normalize_lib.AutoNormalizeConfig
  )
  verbose_preparation: bool = True
  skip_overflow_padding_error: bool = False
  split_overflow_padding_error: bool = False
  temporal_sampling: bool = False
  edgeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  nodeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  cache_normalized_features: bool = True
  cache_normalized_features_device: Literal["host", "device"] = "device"
  padding_margin: float = 0.1
  target_column: str | None = None
  preprocess_graph: (
      Callable[
          [in_memory_graph_lib.InMemoryGraph],
          in_memory_graph_lib.InMemoryGraph,
      ]
      | None
  ) = None
  preprocess_merged_graph: (
      Callable[
          [in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]],
          in_memory_graph_lib.InMemoryGraph,
      ]
      | None
  ) = None
  preprocess_serialized_examples: (
      Callable[[Sequence[bytes]], Sequence[bytes]] | None
  ) = None

  # The is_prepared data computed by the `prepare()` method.
  live: LiveData | None = dataclasses.field(init=False, default=None)

  def __post_init__(self):
    if self.batch_size <= 0:
      raise ValueError(f"batch_size must be positive, got {self.batch_size}")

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

  def num_nodes_in_seed_nodeset(self) -> int | None:
    """Number of nodes in the seed nodeset."""
    return self.get_live().num_nodes_in_seed_nodeset

  def num_skipped_samples(self) -> int:
    """Number of samples skipped due to padding overflow."""
    return self.get_live().sample_generator.num_skipped_samples

  def generated_schema(self) -> schema_lib.GraphSchema:
    """Returns the schema of the generated samples."""
    return self.get_live().normalizer.output_schema()

  def prepare_from_existing_one(self, other: "GNNDatasetPreparator"):
    """Pre-compute data (same as "prepare") but with an already computed cache.

    Instead of beeing recomputed, the following are grabbed from "other":
      - Feature statistics
      - Normalier
      - Padding
      - Sampling plan

    Args:
      other: Another dataset preparator from which to copy the data.
    """
    other_live = other.get_live()

    sample_generator = dataset.SampleGeneratorFromAnything(
        graph=self.graph,
        schema=self.schema,
        batch_size=self.batch_size,
        seed_node_idxs=self.seed_node_idxs,
        sampling_config=other_live.sampling_plan,  # from other
        drop_remainder=self.drop_remainder,
        shuffle=self.shuffle,
        format=self.format,
        skip_overflow_padding_error=self.skip_overflow_padding_error,
        split_overflow_padding_error=self.split_overflow_padding_error,
        padding=other_live.padding,
        temporal=self.temporal_sampling,
        edgeset_timestamp_features=self.edgeset_timestamp_features,
        nodeset_timestamp_features=self.nodeset_timestamp_features,
        preprocess_graph=self.preprocess_graph,
        preprocess_merged_graph=self.preprocess_merged_graph,
        preprocess_serialized_examples=self.preprocess_serialized_examples,
    )

    self.live = LiveData(
        feature_stats=other_live.feature_stats,  # from other
        normalizer=other_live.normalizer,  # from other
        padding=other_live.padding,  # from other
        sampling_plan=sample_generator.sampling_config,  # pyrefly: ignore[bad-argument-type]
        num_nodes_in_seed_nodeset=sample_generator.num_seed_nodes,
        sample_generator=sample_generator,
        timeseries_schema_cache=temporal_util.extract_timeseries_schema_cache(
            self.schema
        ),
    )
    self._configure_normalized_feature_cache(
        sample_generator=sample_generator,
        normalizer=other_live.normalizer,
        other=other,
        other_live=other_live,
    )

  def _configure_normalized_feature_cache(
      self,
      *,
      sample_generator: dataset.SampleGeneratorFromAnything,
      normalizer: normalize_lib.GraphNormalizer,
      other: "GNNDatasetPreparator | None" = None,
      other_live: LiveData | None = None,
  ) -> None:
    """Configures normalized feature caching on the full in-memory graph."""
    assert self.live is not None
    cache_plan = dataset.compute_normalized_feature_cache_plan(
        self.graph,
        self.schema,
        normalizer,
        has_sample_preprocessing=(
            self.preprocess_graph is not None
            or self.preprocess_merged_graph is not None
        ),
    )
    if self.cache_normalized_features and not cache_plan.can_cache:
      self.cache_normalized_features = False
    if not self.cache_normalized_features:
      return

    assert isinstance(self.graph, in_memory_graph_lib.InMemoryGraph)
    sample_generator.set_sampler_returns_node_idxs_only(
        True, edge_idx_sets=cache_plan.cached_edge_sets
    )
    if (
        other is not None
        and other_live is not None
        and self.graph is other.graph
        and other.cache_normalized_features
    ):
      self.live.normalized_graph = other_live.normalized_graph
      self.live.normalized_jax_graph = other_live.normalized_jax_graph
      return
    if self.cache_normalized_features_device == "host":
      self.live.normalized_graph = normalizer.normalize_numpy(self.graph)
    elif self.cache_normalized_features_device == "device":
      self.live.normalized_jax_graph = normalizer.normalize_numpy_to_jax(
          self.graph
      )
    else:
      raise ValueError(
          "Unsupported cache_normalized_features_device: "
          f"{self.cache_normalized_features_device}"
      )

  def prepare(self):
    """Pre-compute and pre-pare what is necessary for the generation.

    Can only be called once. Called automatically the first time "generate" is
    called.
    """
    if self.live is not None:
      raise ValueError("prepare() can only be called once.")

    # Create sampler
    if self.verbose_preparation:
      log.info("Create graph sampler")

    # Convert the user input graph into a generator of batched graph samples.
    # Note: Those samples are neither normalized not padded.
    sample_generator = dataset.SampleGeneratorFromAnything(
        graph=self.graph,
        schema=self.schema,
        batch_size=self.batch_size,
        seed_node_idxs=self.seed_node_idxs,
        sampling_config=self.sampling_plan,
        drop_remainder=self.drop_remainder,
        shuffle=self.shuffle,
        format=self.format,
        skip_overflow_padding_error=self.skip_overflow_padding_error,
        split_overflow_padding_error=self.split_overflow_padding_error,
        temporal=self.temporal_sampling,
        edgeset_timestamp_features=self.edgeset_timestamp_features,
        nodeset_timestamp_features=self.nodeset_timestamp_features,
        preprocess_graph=self.preprocess_graph,
        preprocess_merged_graph=self.preprocess_merged_graph,
        preprocess_serialized_examples=self.preprocess_serialized_examples,
    )

    target_nodeset = sample_generator.sampling_config.root.nodeset  # pyrefly: ignore[missing-attribute]

    # A generator of non-normalized graph samples.
    def gen_raw_samples():
      for sample, _ in sample_generator.batch_iterator():
        yield sample

    def gen_raw_samples_for_stats():
      # The statistics of the target/label column are computed only on
      # the target nodes i.e., where they are actually used.
      for sample, merge_offsets in sample_generator.batch_iterator():
        # We slice every feature (not just the target column), so that
        # validation and test target nodes reached through hops do not leak
        # into the normalizer statistics.
        seed_node_idxs = merge_offsets[target_nodeset][:-1]
        target_ns = sample.node_sets[target_nodeset]
        target_features = {
            column: features[seed_node_idxs]
            for column, features in target_ns.features.items()
        }
        node_sets = dict(sample.node_sets)
        node_sets[target_nodeset] = in_memory_graph_lib.InMemoryNodeSet(
            num_nodes=len(seed_node_idxs),
            features=target_features,
        )
        yield in_memory_graph_lib.InMemoryGraph(
            node_sets=node_sets,
            edge_sets=sample.edge_sets,
            timestamp=sample.timestamp,
        )

    gen_raw_samples_iter = gen_raw_samples_for_stats()
    if self.num_samples_for_stats is not None:
      gen_raw_samples_iter = itertools.islice(
          gen_raw_samples_iter,
          self.num_samples_for_stats // self.batch_size,
      )

    # Compute the feature statistics (for the feature normalization)
    if self.verbose_preparation:
      log.info("Compute feature statistics")
    feature_stats = (
        in_process_feature_statistics_lib.feature_statistics_from_graphs(
            gen_raw_samples_iter, self.schema
        )
    )
    if self.verbose_preparation:
      log.info("  %s", feature_stats)

    gen_raw_samples_iter = gen_raw_samples()
    if self.num_samples_for_stats is not None:
      gen_raw_samples_iter = itertools.islice(
          gen_raw_samples_iter,
          self.num_samples_for_stats // self.batch_size,
      )

    # Compute the batched graph statistics (for the padding)
    if self.verbose_preparation:
      log.info("Compute graph statistics for padding")
    # The batches are padded before preprocess_merged_graph is applied: The
    # padding is computed on the batches without it.
    sample_generator.preprocess_merged_graph = None
    padding = padding_lib.padding_from_graph_generator(
        self.schema,
        gen_raw_samples_iter,
        relative_margin=self.padding_margin,
        max_timeseries_len=getattr(
            sample_generator.sampling_config, "max_timeseries_len", None
        ),
    )
    sample_generator.preprocess_merged_graph = self.preprocess_merged_graph
    if self.verbose_preparation:
      log.info(
          "  padding: %s",
          padding_lib.print_padding(padding, return_output=True, header=False),
      )
    sample_generator.padding = padding

    padded_schema = (
        timeseries_padding.pad_timeseries_schema(self.schema, padding=padding)
        if timeseries_padding.has_timeseries_padding(padding)
        else self.schema
    )

    target_nodeset = self.sampling_plan.root.nodeset
    target_has_creation_time = (
        temporal_util.creation_time_feature_name(
            self.schema.node_sets[target_nodeset].features
        )
        is not None
    )
    self.auto_normalize_config.has_seed_timestamps = target_has_creation_time

    normalizer = normalize_lib.auto_normalize(
        schema=padded_schema,
        stats=feature_stats,
        config=self.auto_normalize_config,
    )

    self.live = LiveData(
        feature_stats=feature_stats,
        normalizer=normalizer,
        padding=padding,
        sampling_plan=sample_generator.sampling_config,  # pyrefly: ignore[bad-argument-type]
        num_nodes_in_seed_nodeset=sample_generator.num_seed_nodes,
        sample_generator=sample_generator,
        timeseries_schema_cache=temporal_util.extract_timeseries_schema_cache(
            self.schema
        ),
    )
    self._configure_normalized_feature_cache(
        sample_generator=sample_generator, normalizer=normalizer
    )

  def generate(
      self,
  ) -> Iterator[
      tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]
  ]:
    """Generates batched + normalized graph samples.

    Yields:
      A tuple containing the normalized, merged, and padded graph sample, and
      the merging node offsets.
    """

    live = self.get_live()
    target_nodeset, timestamp_feature = (
        _get_target_nodeset_and_timestamp_feature(live, self.schema)
    )

    for sample, merge_offsets in live.sample_generator.batch_iterator():
      if self.cache_normalized_features:
        if live.normalized_graph is None:
          raise RuntimeError(
              "Cached normalized graph is not available. This should have been "
              "prepared in `prepare()`."
          )
        normalized_sample = attach_features_from_numpy_graph(
            live.normalized_graph,
            sample,
            live.timeseries_schema_cache or self.schema,
        )
      else:
        normalized_sample = _normalize_batch_sample(
            sample=sample,
            merge_offsets=merge_offsets,
            live=live,
            schema=self.schema,
            target_nodeset=target_nodeset,
            timestamp_feature=timestamp_feature,
        )
      yield normalized_sample, merge_offsets

  def generate_jax(
      self,
  ) -> Iterator[
      tuple[jax_in_memory_graph.JaxInMemoryGraph, dict[str, jnp.ndarray]]
  ]:
    """Generates jax batched + normalized graph samples.

    Yields:
      A tuple containing the normalized, merged, and padded graph sample, and
      the merging node offsets.
    """

    live = self.get_live()
    target_nodeset, timestamp_feature = (
        _get_target_nodeset_and_timestamp_feature(live, self.schema)
    )

    for sample, merge_offsets in live.sample_generator.batch_iterator():
      if self.cache_normalized_features:
        normalized_graph = live.normalized_jax_graph or live.normalized_graph
        assert normalized_graph is not None
        yield attach_features_from_jax_graph_and_cast_to_jax(
            normalized_graph, sample, merge_offsets
        )
      else:
        normalized_sample = _normalize_batch_sample(
            sample=sample,
            merge_offsets=merge_offsets,
            live=live,
            schema=self.schema,
            target_nodeset=target_nodeset,
            timestamp_feature=timestamp_feature,
        )
        # The arrays of the batch are not modified after this point.
        yield jax_lib.graph_and_arrays_to_jax(
            normalized_sample, merge_offsets, may_alias=True
        )


def _get_target_nodeset_and_timestamp_feature(
    live: LiveData,
    schema: schema_lib.GraphSchema,
) -> tuple[str | None, str | None]:
  """Resolves target nodeset and timestamp feature if normalizer requires seed_timestamps."""
  if "seed_timestamps" not in live.normalizer.accepted_kwargs:
    return None, None
  target_nodeset = live.sampling_plan.root.nodeset
  timestamp_feature = inference.resolve_normalizer_timestamp_feature(
      normalizer=live.normalizer,
      schema=schema,
      target_nodeset=target_nodeset,
  )
  return target_nodeset, timestamp_feature


def _normalize_batch_sample(
    sample: in_memory_graph_lib.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    live: LiveData,
    schema: schema_lib.GraphSchema,
    target_nodeset: str | None = None,
    timestamp_feature: str | None = None,
) -> in_memory_graph_lib.InMemoryGraph:
  """Normalizes a merged batch sample, expanding root timestamps if supported."""
  if target_nodeset is None:
    target_nodeset = live.sampling_plan.root.nodeset
  return inference.normalize_merged_graph(
      sample,
      merge_offsets,
      schema=schema,
      normalizer=live.normalizer,
      target_nodeset=target_nodeset,
      timestamp_feature=timestamp_feature,
  )


def attach_features_from_numpy_graph(
    graph: in_memory_graph_lib.InMemoryGraph,
    sample: in_memory_graph_lib.InMemoryGraph,
    schema_or_cache: (
        schema_lib.GraphSchema | temporal_util.TimeseriesSchemaCache
    ),
) -> in_memory_graph_lib.InMemoryGraph:
  """Attaches the numpy features from `graph` to the `sample`."""
  if isinstance(schema_or_cache, schema_lib.GraphSchema):
    cache = temporal_util.extract_timeseries_schema_cache(schema_or_cache)
  else:
    cache = schema_or_cache
  sampling_temporal_lib.extract_features_timeseries(
      graph=sample,
      source_graph=graph,
      timeseries_schema_cache=cache,
  )
  for node_set in sample.node_sets.values():
    if "#idx" in node_set.features:
      del node_set.features["#idx"]
  for edgeset_name, edgeset in sample.edge_sets.items():
    cached_features = (
        graph.edge_sets[edgeset_name].features
        if edgeset_name in graph.edge_sets
        else {}
    )
    if cached_features:
      # Cached normalized edge features require #idx on the sampled edge set.
      edge_idxs = edgeset.features.pop("#idx")
      for feature_name, feature_value in cached_features.items():
        edgeset.features[feature_name] = feature_value[edge_idxs]
    elif "#idx" in edgeset.features:
      del edgeset.features["#idx"]
  return sample


def attach_features_from_jax_graph_and_cast_to_jax(
    graph: (
        in_memory_graph_lib.InMemoryGraph | jax_in_memory_graph.JaxInMemoryGraph
    ),
    sample: in_memory_graph_lib.InMemoryGraph,
    arrays: Mapping[str, np.ndarray],
) -> tuple[jax_in_memory_graph.JaxInMemoryGraph, dict[str, jax.Array]]:
  """Attaches the features of graph to sample, and converts the result to JAX.

  Similar but more efficient than attach_features_from_numpy_graph followed by
  graph_to_jax_graph: The node and edge indices, the adjacencies and the extra
  arrays are sent to the device in a single transfer, and the features of a JAX
  graph are gathered on the device.

  Args:
    graph: The graph containing the features.
    sample: A sample of graph, with the indices of its nodes (and edges with
      features) in graph.
    arrays: Extra arrays to convert to JAX e.g. the node offsets of sample.

  Returns:
    The sample with its features, and the extra arrays, in JAX.
  """
  if not isinstance(graph, jax_in_memory_graph.JaxInMemoryGraph):
    # The features are gathered on the host.
    gathered_sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            node_set_name: in_memory_graph_lib.InMemoryNodeSet(
                features={
                    feature_name: feature_value[node_set.features["#idx"]]
                    for feature_name, feature_value in graph.node_sets[
                        node_set_name
                    ].features.items()
                },
                num_nodes=node_set.num_nodes,
            )
            for node_set_name, node_set in sample.node_sets.items()
        },
        edge_sets={
            edge_set_name: in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=edge_set.adjacency,
                features=(
                    {
                        feature_name: feature_value[edge_set.features["#idx"]]
                        for feature_name, feature_value in graph.edge_sets[
                            edge_set_name
                        ].features.items()
                    }
                    if edge_set_name in graph.edge_sets
                    and graph.edge_sets[edge_set_name].features
                    else {}
                ),
            )
            for edge_set_name, edge_set in sample.edge_sets.items()
        },
    )
    return jax_lib.graph_and_arrays_to_jax(
        gathered_sample, arrays, may_alias=False
    )

  num_node_sets = len(sample.node_sets)
  num_edge_sets = len(sample.edge_sets)
  edge_sets_with_features = [
      name
      for name in sample.edge_sets
      if name in graph.edge_sets and graph.edge_sets[name].features
  ]
  num_featured_edge_sets = len(edge_sets_with_features)
  jax_arrays = jax_lib.arrays_to_jax(
      [
          *(
              node_set.features["#idx"]
              for node_set in sample.node_sets.values()
          ),
          *(
              sample.edge_sets[name].features["#idx"]
              for name in edge_sets_with_features
          ),
          *(edge_set.adjacency for edge_set in sample.edge_sets.values()),
          *arrays.values(),
      ],
      may_alias=False,
  )
  features = jax_common_lib.jit_gather_node_set_features(
      {
          node_set_name: graph.node_sets[node_set_name].features
          for node_set_name in sample.node_sets
      },
      dict(zip(sample.node_sets, jax_arrays[:num_node_sets])),
  )
  edge_features: dict[str, dict[str, jax.Array]] = {}
  if edge_sets_with_features:
    # Gather normalized edge features on device for edge sets that have them.
    edge_features = jax_common_lib.jit_gather_node_set_features(
        {
            name: graph.edge_sets[name].features
            for name in edge_sets_with_features
        },
        dict(
            zip(
                edge_sets_with_features,
                jax_arrays[
                    num_node_sets : num_node_sets + num_featured_edge_sets
                ],
            )
        ),
    )
  adj_start = num_node_sets + num_featured_edge_sets
  jax_sample = jax_in_memory_graph.JaxInMemoryGraph(
      node_sets={
          node_set_name: jax_in_memory_graph.JaxInMemoryNodeSet(
              features=features[node_set_name], num_nodes=node_set.num_nodes
          )
          for node_set_name, node_set in sample.node_sets.items()
      },
      edge_sets={
          edge_set_name: jax_in_memory_graph.JaxInMemoryEdgeSet(
              adjacency=adjacency,
              features=edge_features.get(edge_set_name, {}),
          )
          for edge_set_name, adjacency in zip(
              sample.edge_sets,
              jax_arrays[adj_start : adj_start + num_edge_sets],
          )
      },
  )
  return jax_sample, dict(zip(arrays, jax_arrays[adj_start + num_edge_sets :]))


def compute_train_and_valid_node_idxs(
    graph: common.Graph,
    valid_graph: common.Graph | None,
    graph_format: dataset.GraphFormat | str,
    target_nodeset: str,
    random_seed: int,
    validation_ratio: float,
    train_seed_nodes: common.SeedNodeIdxs | None,
    valid_seed_nodes: common.SeedNodeIdxs | None,
    max_num_valid_examples: int | None,
    temporal_split: bool = False,
    ts_feature: str | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Computes the training and validation seed node indices."""
  if not isinstance(graph, in_memory_graph_lib.InMemoryGraph) or (
      valid_graph is not None
      and not isinstance(valid_graph, in_memory_graph_lib.InMemoryGraph)
  ):
    if train_seed_nodes is not None or valid_seed_nodes is not None:
      raise ValueError(
          "Specifying 'train_seed_nodes' or 'valid_seed_nodes' is not supported"
          f" for the current graph format ({graph_format}). Currently, only"
          " the InMemoryGraph format is supported."
      )
    return None, None

  num_graph_seed_nodes = graph.node_sets[target_nodeset].num_nodes
  if valid_graph is None:
    num_valid_graph_seed_nodes = num_graph_seed_nodes
  else:
    assert isinstance(valid_graph, in_memory_graph_lib.InMemoryGraph)
    num_valid_graph_seed_nodes = valid_graph.node_sets[target_nodeset].num_nodes
  assert num_graph_seed_nodes is not None
  assert num_valid_graph_seed_nodes is not None

  if train_seed_nodes is not None:
    return np.array(train_seed_nodes), (
        np.array(valid_seed_nodes) if valid_seed_nodes is not None else None
    )

  if valid_seed_nodes is not None:
    if valid_graph is None:
      raise ValueError(
          "`valid_seed_nodes` can only be specified when `train_seed_nodes` is"
          " also specified if not validation graph (valid_graph) is provided."
      )
    return None, np.array(valid_seed_nodes)

  if validation_ratio == 0 or valid_graph is not None:
    log.info(
        "Train model on the full provided graphs. Num training seed nodes:"
        " %d. Num validation seed nodes: %d",
        num_graph_seed_nodes,
        num_valid_graph_seed_nodes,
    )
    return None, None

  if temporal_split:
    if ts_feature is None:
      raise ValueError(
          "`ts_feature` must be specified when `temporal_split` is True."
      )
    if ts_feature not in graph.node_sets[target_nodeset].features:
      raise ValueError(
          f"Timestamp feature '{ts_feature}' not found in"
          f" target nodeset '{target_nodeset}'."
      )
    log.info(
        "Splitting the train and validation sets temporally on the creation"
        " timestamp feature %r of nodeset %r: the oldest nodes are used for"
        " training and the most recent ones for validation (instead of a"
        " random split).",
        ts_feature,
        target_nodeset,
    )
    timestamps = graph.node_sets[target_nodeset].features[ts_feature]
    train_seed_node_idxs, valid_seed_node_idxs = (
        util.split_train_valid_temporal(
            creation_times=timestamps,
            validation_ratio=validation_ratio,
            max_num_valid_examples=max_num_valid_examples,
        )
    )
  else:
    train_seed_node_idxs, valid_seed_node_idxs = util.split_train_valid(
        num_graph_seed_nodes,
        validation_ratio,
        random_seed,
        max_num_valid_examples=max_num_valid_examples,
    )
  log.info(
      "Num. training seed nodes: %d, Num. validation seed nodes: %d",
      len(train_seed_node_idxs),
      len(valid_seed_node_idxs),
  )
  return train_seed_node_idxs, valid_seed_node_idxs


def _split_train_valid_snapshots(
    snapshots: graph_snapshots.GraphSnapshots, validation_ratio: float
) -> tuple[
    graph_snapshots.GraphSnapshots, graph_snapshots.GraphSnapshots
]:
  """Splits snapshots into the oldest ones, for training, and the other ones."""
  train_snapshot_idxs, valid_snapshot_idxs = util.split_train_valid_temporal(
      snapshots.timestamps, validation_ratio, verbose=False
  )
  log.info(
      "Splitting the graph snapshots chronologically: the %d oldest snapshots"
      " are used for training and the %d most recent ones for validation.",
      len(train_snapshot_idxs),
      len(valid_snapshot_idxs),
  )
  # The snapshots are sorted by increasing timestamp.
  return (
      snapshots[: len(train_snapshot_idxs)],
      snapshots[len(train_snapshot_idxs) :],
  )


def prepare_datasets(
    graph: common.Graph,
    valid_graph: common.Graph | None,
    schema: schema_lib.GraphSchema,
    target_nodeset: str,
    random_seed: int,
    batch_size: int,
    num_sampling_hops: int,
    sampling_width: int,
    verbose: int,
    graph_format: dataset.GraphFormat | str,
    validation_ratio: float,
    train_seed_nodes: common.SeedNodeIdxs | None,
    valid_seed_nodes: common.SeedNodeIdxs | None,
    temporal_sampling: bool,
    nodeset_timestamp_features: dict[str, str],
    edgeset_timestamp_features: dict[str, str],
    num_valid_steps: int | None,
    cache_valid_dataset: bool,
    cache_normalized_features: bool,
    cache_normalized_features_device: Literal["host", "device"],
    sampling_plan: sampling_config_lib.SamplingPlan | None,
    padding_margin: float,
    text_embedder: str | normalize_text_lib.TextEmbedderConfig,
    auto_normalize_config: normalize_lib.AutoNormalizeConfig | None = None,
    keep_raw_features: set[tuple[str, str]] | None = None,
    target_column: str | None = None,
    preprocess_train_graph: (
        Callable[
            [in_memory_graph_lib.InMemoryGraph],
            in_memory_graph_lib.InMemoryGraph,
        ]
        | None
    ) = None,
    preprocess_train_merged_graph: (
        Callable[
            [in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]],
            in_memory_graph_lib.InMemoryGraph,
        ]
        | None
    ) = None,
    preprocess_serialized_examples: (
        Callable[[Sequence[bytes]], Sequence[bytes]] | None
    ) = None,
) -> tuple[GNNDatasetPreparator, GNNDatasetPreparator | None]:
  """Prepares the training dataset by sampling, normalizing, and padding."""
  if (
      isinstance(graph, graph_snapshots.GraphSnapshots)
      and valid_graph is None
      and validation_ratio > 0
  ):
    graph, valid_graph = _split_train_valid_snapshots(graph, validation_ratio)

  if not cache_valid_dataset or num_valid_steps is None:
    max_num_valid_examples = None
  else:
    max_num_valid_examples = num_valid_steps * batch_size

  target_ts_feature = temporal_util.creation_time_feature_name(
      schema.node_sets[target_nodeset].features
  )
  target_has_creation_time = target_ts_feature is not None

  train_seed_node_idxs, valid_seed_node_idxs = (
      compute_train_and_valid_node_idxs(
          graph,
          valid_graph,
          graph_format,
          target_nodeset=target_nodeset,
          random_seed=random_seed,
          validation_ratio=validation_ratio,
          train_seed_nodes=train_seed_nodes,
          valid_seed_nodes=valid_seed_nodes,
          max_num_valid_examples=max_num_valid_examples,
          temporal_split=temporal_sampling and target_has_creation_time,
          ts_feature=target_ts_feature,
      )
  )
  # Small seed sets are repeated to fill at least one batch.
  train_seed_node_idxs = repeat_to_batch_size(train_seed_node_idxs, batch_size)
  valid_seed_node_idxs = repeat_to_batch_size(valid_seed_node_idxs, batch_size)
  effective_valid_graph = valid_graph if valid_graph is not None else graph
  if cache_valid_dataset:
    num_valid_nodes = (
        effective_valid_graph.node_sets[target_nodeset].num_nodes
        if isinstance(effective_valid_graph, in_memory_graph_lib.InMemoryGraph)
        else None
    )
    # Note: The in-training validation is limited to num_valid_steps batches by
    # the training loop, while the final evaluation uses the entire validation
    # set.
    valid_seed_node_idxs = common.permute_cached_valid_seeds(
        valid_seed_node_idxs,
        num_valid_nodes,
        random_seed=random_seed,
        # No cap: the final model evaluation uses all the validation nodes.
        max_num_seeds=None,
    )

  if sampling_plan is None:
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset=target_nodeset,
        num_hops=num_sampling_hops,
        hop_width=sampling_width,
        reverse=True,
        temporal_sampling=temporal_sampling,
        temporal_strategy=sampling_config_lib.TemporalStrategy.AUTO,
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, schema
    )
  if auto_normalize_config is None:
    auto_normalize_config = normalize_lib.AutoNormalizeConfig(
        keep_raw_features=keep_raw_features or set(),
        ignore_features_without_stats=True,
        timestamp_normalize=temporal_sampling,
        has_seed_timestamps=target_has_creation_time,
        calendar_normalize=True,
        text_embedder=text_embedder,
    )
  else:
    auto_normalize_config.has_seed_timestamps = target_has_creation_time
    if keep_raw_features is not None:
      auto_normalize_config.keep_raw_features.update(keep_raw_features)

  common_kwargs = {
      "format": graph_format,
      "schema": schema,
      "sampling_plan": sampling_plan,
      "batch_size": batch_size,
      "drop_remainder": True,
      "verbose_preparation": verbose >= 2,
      "auto_normalize_config": auto_normalize_config,
      "skip_overflow_padding_error": True,
      "temporal_sampling": temporal_sampling,
      "nodeset_timestamp_features": nodeset_timestamp_features,
      "edgeset_timestamp_features": edgeset_timestamp_features,
      "cache_normalized_features": cache_normalized_features,
      "cache_normalized_features_device": cache_normalized_features_device,
      "padding_margin": padding_margin,
      "target_column": target_column,
      "preprocess_serialized_examples": preprocess_serialized_examples,
  }

  train_dataset = GNNDatasetPreparator(
      graph=graph,
      seed_node_idxs=train_seed_node_idxs,
      shuffle=True,
      preprocess_graph=preprocess_train_graph,
      preprocess_merged_graph=preprocess_train_merged_graph,
      **common_kwargs,
  )
  train_dataset.prepare()

  valid_dataset = GNNDatasetPreparator(
      graph=valid_graph if valid_graph is not None else graph,
      seed_node_idxs=valid_seed_node_idxs,
      shuffle=not cache_valid_dataset,
      split_overflow_padding_error=True,
      **common_kwargs,
  )
  valid_dataset.prepare_from_existing_one(train_dataset)

  common.check_number_of_seeds(
      batch_size=batch_size,
      num_training=train_dataset.num_nodes_in_seed_nodeset(),
      num_validation=valid_dataset.num_nodes_in_seed_nodeset(),
      key="node",
  )

  return train_dataset, valid_dataset


def repeat_to_batch_size(
    seed_node_idxs: np.ndarray | None, batch_size: int
) -> np.ndarray | None:
  """Repeats the seed nodes an integer number of times to fill a batch."""
  if seed_node_idxs is None or not 0 < len(seed_node_idxs) < batch_size:
    return seed_node_idxs
  return np.tile(seed_node_idxs, -(-batch_size // len(seed_node_idxs)))

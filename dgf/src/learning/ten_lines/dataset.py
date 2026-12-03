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

"""Utilities to convert user input data into batched graph samples."""

import collections
from collections.abc import Callable, Iterator, Sequence
import concurrent.futures
import dataclasses
import enum
import itertools
from typing import TypeAlias
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import tf_graph_sample
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util
import numpy as np

# Default number of snapshots of a GraphSnapshots the nodes of a batch come
# from, if the batch has at least this number of nodes. The batch size is not
# changed. The samples of a batch are independent: Each one is the neighborhood
# of a node in its snapshot, and there are no edges between two snapshots.
# Twice this number of snapshots can be in memory: The snapshots of the batch,
# and the next ones, which are read in parallel ahead of their sampling.
DEFAULT_NUM_SNAPSHOTS_PER_BATCH = 16

# Generator of batched graph samples.
BatchSampleGeneratorIteratorFn = Callable[
    [], Iterator[tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray]]]
]

# Generator of individual graph samples.
SingleSampleGeneratorIteratorFn = Callable[
    [], Iterator[in_memory_graph.InMemoryGraph]
]

# The types of graphs supported.
Graph: TypeAlias = (
    in_memory_graph.InMemoryGraph
    | graph_snapshots.GraphSnapshots
    | str
    | Sequence[str]
    | SingleSampleGeneratorIteratorFn
)


class GraphFormat(enum.Enum):
  """The format of the input graph.

  Attributes:
    AUTO: Automatically infer the format from the input graph.
    IN_MEMORY_GRAPH: The input graph is an InMemoryGraph e.g. the result of
      dgf.io.read_graph.
    GRAPH_SNAPSHOTS: The input is a GraphSnapshots e.g. the result of
      dgf.io.read_graph_snapshots. Each snapshot is sampled as an independent
      graph, a few snapshots in memory at a time.
    GRAPH_SAMPLE_GENERATOR: The input graph is a function that yields graph
      samples, e.g. the result of dgf.io.read_tfgnn_graphs.
    PATH_TF_SAMPLE_BAGZ: The input is a path to a bagz file (or sharded set of
      files) containing graph samples in the tfgnn format.
    PATH_TF_SAMPLE_TF_RECORD: The input is a path to a tfrecord file (or sharded
      set of files) containing graph samples in the tfgnn format.
  """

  AUTO = "AUTO"
  IN_MEMORY_GRAPH = "IN_MEMORY_GRAPH"
  GRAPH_SNAPSHOTS = "GRAPH_SNAPSHOTS"
  GRAPH_SAMPLE_GENERATOR = "GRAPH_SAMPLE_GENERATOR"
  PATH_TF_SAMPLE_BAGZ = "PATH_TF_SAMPLE_BAGZ"
  PATH_TF_SAMPLE_TF_RECORD = "PATH_TF_SAMPLE_TF_RECORD"
  PATH_TF_SAMPLE_RECORDIO = "PATH_TF_SAMPLE_RECORDIO"
  PATH_TF_SAMPLE_SSTABLE = "PATH_TF_SAMPLE_SSTABLE"
  # TODO(gbm): Add support for pygrain dataset / iter-dataset.


def resolve_graph_format(
    graph: Graph,
    format: GraphFormat | str = GraphFormat.AUTO,  # pylint: disable=redefined-builtin
) -> GraphFormat:
  """Returns the format of a graph, inferring it if the format is AUTO.

  Usage example:

  ```python
    format = dataset.resolve_graph_format("/path/to/samples@10.tfrecord")
    # format == GraphFormat.PATH_TF_SAMPLE_TF_RECORD
  ```

  Args:
    graph: The input graph.
    format: The format of the input graph. If AUTO, the format is inferred from
      the graph.

  Returns:
    The resolved format of the graph.
  """

  if isinstance(format, str):
    format = GraphFormat[format.upper()]
  if format != GraphFormat.AUTO:
    return format

  if isinstance(graph, (list, tuple)):
    if not graph:
      raise ValueError(
          "Cannot resolve graph format from empty sequence of paths."
      )
    return resolve_graph_format(graph[0], format=format)
  if isinstance(graph, in_memory_graph.InMemoryGraph):
    return GraphFormat.IN_MEMORY_GRAPH
  if isinstance(graph, graph_snapshots.GraphSnapshots):
    return GraphFormat.GRAPH_SNAPSHOTS
  if callable(graph):
    return GraphFormat.GRAPH_SAMPLE_GENERATOR
  if isinstance(graph, str):
    if ".bagz" in graph:
      return GraphFormat.PATH_TF_SAMPLE_BAGZ
    if ".tfrecord" in graph:
      return GraphFormat.PATH_TF_SAMPLE_TF_RECORD
    if ".tfrecord.gz" in graph:
      return GraphFormat.PATH_TF_SAMPLE_TF_RECORD
    if ".recordio" in graph:
      return GraphFormat.PATH_TF_SAMPLE_RECORDIO
    if ".sstable" in graph or ".sst" in graph:
      return GraphFormat.PATH_TF_SAMPLE_SSTABLE

    return GraphFormat.PATH_TF_SAMPLE_TF_RECORD

  options = [f.name for f in GraphFormat if f != GraphFormat.AUTO]
  raise ValueError(
      "Could not infer format from graph. Specify it manually with 'format' ="
      f" one of: {options}"
  )


@dataclasses.dataclass(frozen=True)
class _SnapshotSampler:
  """Samples the neighborhood of nodes of a snapshot of a GraphSnapshots.

  Attributes:
    sampler: Sampler of the graph of the snapshot.
    num_seed_nodes: Number of nodes of the snapshot in the seed nodeset.
    rng: Selects the seed nodes.
  """

  sampler: in_memory_sampler_lib.Sampler
  num_seed_nodes: int
  rng: np.random.Generator

  def sample(self, num_samples: int) -> list[in_memory_graph.InMemoryGraph]:
    """Samples the neighborhood of random seed nodes of the snapshot."""
    return self.sampler.sample(
        self.rng.choice(
            self.num_seed_nodes,
            num_samples,
            # A snapshot can have fewer seed nodes than samples.
            replace=self.num_seed_nodes < num_samples,
        )
    )


@dataclasses.dataclass
class SampleGeneratorFromAnything:
  """Converts a user input graph into a generator of batched graph samples.

  If the user input object already represent graph samples, no sampling is
  performed. Not all the arguments are used in all situations. For example,
  the sampling config and seed_node_idxs if the input graph is a generator of
  graph
  samples.

  The format is inferred automatically if format="AUTO". The possible formats
  are:
    - AUTO: Automatically infer the format from the input graph.
    - IN_MEMORY_GRAPH: The input graph is an InMemoryGraph e.g. the result of
      dgf.io.read_graph.
    - GRAPH_SNAPSHOTS: The input is a GraphSnapshots e.g. the result of
      dgf.io.read_graph_snapshots. Each snapshot is sampled as an independent
      graph, and a batch mixes the nodes of several snapshots. A few snapshots
      are read in parallel and are in memory at the same time.
    - PATH_TF_SAMPLE_BAGZ: The input is a path to a bagz file (or sharded set of
      files) containing graph samples in the tfgnn format.
    - PATH_TF_SAMPLE_TF_RECORD: The input is a path to a tfrecord file (or
    sharded set
      of files) containing graph samples in the tfgnn format.

  Attributes:
    graph: The input graph.
    schema: The schema of the input graph.
    batch_size: The batch size of the output graph samples.
    seed_node_idxs: The seed nodes to use for sampling.
    sampling_config: The sampling config to use for sampling.
    drop_remainder: Whether to drop the last batch if it is smaller than
      batch_size.
    shuffle: Whether to shuffle the seed nodes before sampling.
    format: The format of the input graph.
    padding: The padding strategy to use for the output graph samples. To change
      the padding after initialization, use "set_padding".
    skip_overflow_padding_error: If padding is set, the merging stage can fail
      if the "padding" is not large enough. If skip_overflow_padding_error=True,
      such batch is skipped. If skip_overflow_padding_error=False, an error is
      raised. This has no effect if "padding" is None.
    split_overflow_padding_error: If True, batches that exceed "padding" are
      recursively split in half until they fit within the padding (falling back
      to skip_overflow_padding_error when a single sample still exceeds the
      padding).
    temporal: True if the data sample should be temporally aware.
    edgeset_timestamp_features: A mapping from edge set name to the feature name
      containing timestamps. Only used if temporal=true.
    nodeset_timestamp_features: A mapping from node set name to the feature name
      containing timestamps. Only used if temporal=true.
    num_seed_nodes: The number of seed nodes in the graph.
    batch_iterator: An iterator yielding batches of graph samples.
    in_memory_sampler: The in-memory sampler used when sampling from an
      `InMemoryGraph`.
    sampler_returns_node_idxs_only: If `True`, the sampler returns only node
      indices without feature values. If `False` (default), the sampler returns
      feature values.
    num_snapshots_per_batch: For GRAPH_SNAPSHOTS, the number of snapshots whose
      nodes are mixed in each batch (capped at batch_size). Up to twice this
      number of snapshots can be in memory at a time: the snapshots of the
      batch and the next ones read in parallel ahead of sampling.
  """

  graph: Graph
  schema: schema_lib.GraphSchema
  batch_size: int
  seed_node_idxs: np.ndarray | None
  sampling_config: (
      sampling_config_lib.SimpleSamplingConfig
      | sampling_config_lib.SamplingPlan
  )
  drop_remainder: bool
  shuffle: bool
  format: GraphFormat | str = GraphFormat.AUTO
  padding: padding_lib.Padding | None = None
  skip_overflow_padding_error: bool = False
  split_overflow_padding_error: bool = False
  temporal: bool = False
  edgeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  nodeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  sampler_returns_node_idxs_only: bool = False
  num_snapshots_per_batch: int = DEFAULT_NUM_SNAPSHOTS_PER_BATCH

  num_seed_nodes: int | None = dataclasses.field(init=False)
  num_skipped_samples: int = dataclasses.field(init=False, default=0)
  batch_iterator: BatchSampleGeneratorIteratorFn = dataclasses.field(init=False)
  single_iterator: SingleSampleGeneratorIteratorFn = dataclasses.field(
      init=False
  )
  in_memory_sampler: in_memory_sampler_lib.Sampler | None = None
  _output_schema: schema_lib.GraphSchema = dataclasses.field(init=False)
  _target_nodeset: str | None = dataclasses.field(init=False, default=None)
  _ts_feature: str | None = dataclasses.field(init=False, default=None)
  _seed_timestamps_all: np.ndarray | None = dataclasses.field(
      init=False, default=None
  )

  def _record_skipped_samples(self, count: int) -> None:
    self.num_skipped_samples += count

  def __post_init__(self):
    if self.seed_node_idxs is not None:
      self.seed_node_idxs = np.asarray(self.seed_node_idxs, dtype=np.int64)

    self.format = resolve_graph_format(self.graph, self.format)

    if isinstance(
        self.sampling_config, sampling_config_lib.SimpleSamplingConfig
    ):
      self.sampling_config = (
          sampling_config_lib.simple_sampling_config_to_sampling_plan(
              self.sampling_config, self.schema
          )
      )

    self._target_nodeset = self.sampling_config.root.nodeset
    self._ts_feature = temporal_util.creation_time_feature_name(
        self.schema.node_sets[self._target_nodeset].features
    )
    if self.temporal and self._ts_feature is None:
      raise ValueError(
          "Temporal sampling (`temporal=True`) is configured, but no creation"
          " timestamp feature was found in node set"
          f" '{self._target_nodeset}'."
      )

    if self.format == GraphFormat.IN_MEMORY_GRAPH:
      assert isinstance(self.graph, in_memory_graph.InMemoryGraph)
      if self.seed_node_idxs is not None:
        self.num_seed_nodes = len(self.seed_node_idxs)
      else:
        self.num_seed_nodes = self.graph.node_sets[
            self._target_nodeset
        ].num_nodes

      if self._ts_feature is not None:
        self._seed_timestamps_all = self.graph.node_sets[
            self._target_nodeset
        ].features[self._ts_feature]

      # Creating the sampler is expensive.
      self.in_memory_sampler = in_memory_sampler_lib.create_sampler(
          graph=self.graph,
          plan=self.sampling_config,
          schema=self.schema,
          batch_size=self.batch_size,
          return_features=not self.sampler_returns_node_idxs_only,
          return_node_idxs=self.sampler_returns_node_idxs_only,
      )
    else:
      self.num_seed_nodes = (
          len(self.seed_node_idxs) if self.seed_node_idxs is not None else None
      )

    if self.temporal and self.format != GraphFormat.IN_MEMORY_GRAPH:
      raise ValueError(
          "Temporal sampling (`temporal=True`) is"
          " only supported for GraphFormat.IN_MEMORY_GRAPH, but got format:"
          f" {self.format}"
      )

    self._output_schema = self.schema

    self.batch_iterator, self.single_iterator = self.iterator_builder()

  def output_schema(self) -> schema_lib.GraphSchema:
    """Returns the schema of the generated graph samples."""
    return self._output_schema

  def set_sampler_returns_node_idxs_only(
      self, sampler_returns_node_idxs_only: bool
  ):
    """Changes whether the sampler returns only node indices."""
    self.sampler_returns_node_idxs_only = sampler_returns_node_idxs_only
    if self.in_memory_sampler is not None:
      self.in_memory_sampler.set_return_options(
          return_features=not self.sampler_returns_node_idxs_only,
          return_node_idxs=self.sampler_returns_node_idxs_only,
      )
    self.batch_iterator, self.single_iterator = self.iterator_builder()

  def _get_merge_schema(self) -> schema_lib.GraphSchema:
    """Creates schema for merging samples with only node indices."""
    node_sets = {}
    for name, _ in self.schema.node_sets.items():
      node_sets[name] = schema_lib.NodeSchema(
          features={
              "#idx": schema_lib.FeatureSchema(
                  format=schema_lib.FeatureFormat.INTEGER_64
              )
          }
      )

    edge_sets = {}
    for name, edge_schema in self.schema.edge_sets.items():
      edge_sets[name] = schema_lib.EdgeSchema(
          source=edge_schema.source, target=edge_schema.target
      )

    return schema_lib.GraphSchema(node_sets=node_sets, edge_sets=edge_sets)

  def _generator_from_in_memory_graph(
      self,
  ) -> tuple[BatchSampleGeneratorIteratorFn, SingleSampleGeneratorIteratorFn]:
    """Creates a SampleGenerator from an InMemoryGraph."""
    assert isinstance(self.graph, in_memory_graph.InMemoryGraph)
    assert self.num_seed_nodes is not None

    def batch_generator():
      assert self.in_memory_sampler is not None
      # Note: The padding can change after the creation of the generator.
      sampler = self.in_memory_sampler.with_padding(self.padding)
      for node_idxs in util.batch_indices_generator(
          self.seed_node_idxs
          if self.seed_node_idxs is not None
          else self.num_seed_nodes,
          batch_size=self.batch_size,
          drop_remainder=self.drop_remainder,
          shuffle=self.shuffle,
      ):
        seed_timestamps = None
        if self.temporal and self._seed_timestamps_all is not None:
          seed_timestamps = self._seed_timestamps_all[node_idxs]

        for (
            merged_graph,
            merge_offsets,
            _,
        ) in sampler.sample_merged_sub_batches(
            node_idxs,
            seed_timestamps=seed_timestamps,
            skip_overflow_padding_error=self.skip_overflow_padding_error,
            split_overflow_padding_error=self.split_overflow_padding_error,
            on_skip_samples=self._record_skipped_samples,
        ):
          yield merged_graph, merge_offsets

    def single_generator():
      assert self.in_memory_sampler is not None
      for node_idxs in util.batch_indices_generator(
          self.seed_node_idxs
          if self.seed_node_idxs is not None
          else self.num_seed_nodes,
          batch_size=1,
          drop_remainder=False,
          shuffle=self.shuffle,
      ):
        node_idx = int(node_idxs[0])
        if self.temporal:
          # Get the seed node timestamp
          seed_timestamp = None
          if self._seed_timestamps_all is not None:
            seed_timestamp = int(self._seed_timestamps_all[node_idx])

          yield self.in_memory_sampler.sample(
              node_idx, seed_timestamps=seed_timestamp
          )
        else:
          yield self.in_memory_sampler.sample(node_idx)

    return batch_generator, single_generator

  def _generator_from_graph_snapshots(
      self,
  ) -> tuple[BatchSampleGeneratorIteratorFn, SingleSampleGeneratorIteratorFn]:
    """Creates a SampleGenerator from a GraphSnapshots.

    A batch mixes the nodes of num_snapshots_per_batch snapshots, or of one
    snapshot for each of its nodes if the batch is smaller. After each batch,
    the oldest of these snapshots is replaced by the next snapshot, so that a
    snapshot is sampled in this number of consecutive batches. The next
    snapshots are read in parallel, ahead of their sampling.

    Returns:
      The generators of batched and of individual graph samples.
    """
    snapshots = self.graph
    if not isinstance(snapshots, graph_snapshots.GraphSnapshots):
      raise TypeError(
          "GraphFormat.GRAPH_SNAPSHOTS requires a GraphSnapshots, got"
          f" {type(snapshots).__name__}."
      )
    if self.seed_node_idxs is not None:
      raise ValueError(
          "seed_node_idxs is not supported with graph snapshots: The nodes of"
          " two snapshots do not have the same indices."
      )
    if not snapshots:
      raise ValueError("There are no graph snapshots to sample from.")
    if self.num_snapshots_per_batch < 1:
      raise ValueError(
          "num_snapshots_per_batch must be positive, got"
          f" {self.num_snapshots_per_batch}."
      )
    target_nodeset = self._target_nodeset
    assert target_nodeset is not None

    def num_snapshots_per_batch() -> int:
      # Each snapshot of a batch is sampled.
      return min(self.num_snapshots_per_batch, self.batch_size)

    def read_snapshot(snapshot_idx: int) -> _SnapshotSampler:
      graph = snapshots.graphs[snapshot_idx]
      return _SnapshotSampler(
          sampler=in_memory_sampler_lib.create_sampler(
              graph=graph,
              plan=self.sampling_config,
              schema=self.schema,
              batch_size=self.batch_size,
              # The sampler of each of the snapshots in memory would have its
              # own threads, to sample a few nodes in a batch.
              num_threads=0,
          ),
          num_seed_nodes=graph.node_sets[target_nodeset].num_nodes,
          # Without shuffling, each iteration samples the same seed nodes.
          rng=np.random.default_rng(None if self.shuffle else snapshot_idx),
      )

    def snapshot_samplers() -> Iterator[_SnapshotSampler]:
      """Yields the sampler of each snapshot, read ahead of time."""
      snapshot_idxs = np.arange(len(snapshots))
      if self.shuffle:
        np.random.shuffle(snapshot_idxs)
      num_pending_snapshots = num_snapshots_per_batch()
      executor = concurrent.futures.ThreadPoolExecutor(
          max_workers=num_pending_snapshots
      )
      # The snapshots being read and the ones waiting to be sampled.
      pending: collections.deque[
          concurrent.futures.Future[_SnapshotSampler]
      ] = collections.deque()
      try:
        for snapshot_idx in snapshot_idxs:
          if len(pending) == num_pending_snapshots:
            yield pending.popleft().result()
          pending.append(executor.submit(read_snapshot, int(snapshot_idx)))
        while pending:
          yield pending.popleft().result()
      finally:
        # The iteration can stop before the last snapshot.
        executor.shutdown(wait=False, cancel_futures=True)

    def snapshots_of_batches() -> Iterator[Sequence[_SnapshotSampler]]:
      """Yields the snapshots whose nodes are mixed in each batch."""
      num_batch_snapshots = num_snapshots_per_batch()
      batch_snapshots: collections.deque[_SnapshotSampler] = collections.deque(
          maxlen=num_batch_snapshots
      )
      for snapshot_sampler in snapshot_samplers():
        if not snapshot_sampler.num_seed_nodes:
          continue
        batch_snapshots.append(snapshot_sampler)
        if len(batch_snapshots) == num_batch_snapshots:
          yield batch_snapshots
      if 0 < len(batch_snapshots) < num_batch_snapshots:
        # There are fewer snapshots than in a batch: They make a single batch.
        yield batch_snapshots

    def sample_batch(
        batch_snapshots: Sequence[_SnapshotSampler],
    ) -> list[in_memory_graph.InMemoryGraph]:
      """Samples a batch split evenly between the snapshots."""
      num_samples, num_extra_samples = divmod(
          self.batch_size, len(batch_snapshots)
      )
      samples = []
      for index, snapshot_sampler in enumerate(batch_snapshots):
        samples.extend(
            snapshot_sampler.sample(
                num_samples + 1 if index < num_extra_samples else num_samples
            )
        )
      return samples

    def batch_generator():
      graph_merger = None
      for batch_snapshots in snapshots_of_batches():
        if graph_merger is None:
          # Note: The padding can change after the creation of the generator.
          graph_merger = merge_lib.GraphMerger(
              schema=batch_snapshots[0].sampler.output_schema(),
              padding=self.padding,
          )
        yield from self._merge_batch(
            graph_merger, sample_batch(batch_snapshots)
        )

    def single_generator():
      for batch_snapshots in snapshots_of_batches():
        yield from sample_batch(batch_snapshots)

    return batch_generator, single_generator

  def _merge_batch(
      self,
      graph_merger: merge_lib.GraphMerger,
      batch: list[in_memory_graph.InMemoryGraph],
  ) -> Iterator[tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray]]]:
    """Merges one batch of graph samples with configured overflow handling."""
    for merged_graph, merge_offsets, _ in graph_merger.merge_sub_batches(
        batch,
        skip_overflow_padding_error=self.skip_overflow_padding_error,
        split_overflow_padding_error=self.split_overflow_padding_error,
        on_skip_samples=self._record_skipped_samples,
    ):
      yield merged_graph, merge_offsets

  def _generator_from_single_sample_iterator_fn(
      self, single_generator: SingleSampleGeneratorIteratorFn
  ) -> tuple[BatchSampleGeneratorIteratorFn, SingleSampleGeneratorIteratorFn]:
    """Wraps a single-sample iterator factory with batch merging and padding."""

    def batch_generator():
      it = single_generator()
      graph_merger = merge_lib.GraphMerger(
          schema=self.schema, padding=self.padding
      )
      try:
        while batch := list(itertools.islice(it, self.batch_size)):
          if len(batch) < self.batch_size and self.drop_remainder:
            return
          yield from self._merge_batch(graph_merger, batch)
      finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
          close_fn()

    return batch_generator, single_generator

  def _generator_from_path_tf_sample(
      self, container_type
  ) -> tuple[BatchSampleGeneratorIteratorFn, SingleSampleGeneratorIteratorFn]:
    """Creates a SampleGenerator from a path to a bagz/tfrecord/sstable file."""
    assert isinstance(self.graph, (str, list, tuple))

    def single_generator():
      # TODO(gbm): Use pygrain and add shuffling?
      return tf_graph_sample.read_tfgnn_graphs(
          self.graph, self.schema, container_type=container_type
      )

    return self._generator_from_single_sample_iterator_fn(single_generator)

  def iterator_builder(
      self,
  ) -> tuple[BatchSampleGeneratorIteratorFn, SingleSampleGeneratorIteratorFn]:
    if self.temporal and self.format != GraphFormat.IN_MEMORY_GRAPH:
      raise ValueError(
          "Temporal sampling is only supported for GraphFormat.IN_MEMORY_GRAPH,"
          f" but got format: {self.format}"
      )

    if self.format == GraphFormat.IN_MEMORY_GRAPH:
      return self._generator_from_in_memory_graph()

    elif self.format == GraphFormat.GRAPH_SNAPSHOTS:
      return self._generator_from_graph_snapshots()

    elif self.format == GraphFormat.GRAPH_SAMPLE_GENERATOR:
      if not callable(self.graph):
        raise TypeError(
            "GraphFormat.GRAPH_SAMPLE_GENERATOR requires a callable returning"
            " an iterator of InMemoryGraph samples, got"
            f" {type(self.graph).__name__}."
        )
      return self._generator_from_single_sample_iterator_fn(self.graph)

    elif self.format == GraphFormat.PATH_TF_SAMPLE_BAGZ:
      return self._generator_from_path_tf_sample("BAGZ")

    elif self.format == GraphFormat.PATH_TF_SAMPLE_TF_RECORD:
      return self._generator_from_path_tf_sample("TF_RECORD")

    elif self.format == GraphFormat.PATH_TF_SAMPLE_RECORDIO:
      return self._generator_from_path_tf_sample("RECORDIO")

    elif self.format == GraphFormat.PATH_TF_SAMPLE_SSTABLE:
      return self._generator_from_path_tf_sample("SSTABLE")

    else:
      raise ValueError(f"Unsupported format: {self.format}")

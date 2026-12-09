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

from collections.abc import Sequence
import dataclasses
import os
import threading
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.io import tf_graph_sample
from dgf.src.learning.ten_lines import dataset
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.util import gen_test_graph
from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import numpy as np


def _toy_snapshots(
    num_snapshots: int, num_n1_nodes: int
) -> graph_snapshots.GraphSnapshots:
  """Returns snapshots of toy graphs with different features and edges."""
  graphs_and_schemas = [
      gen_test_graph.gen_toy_classification_dataset(
          num_n1_nodes=num_n1_nodes, num_n2_nodes=20, random_seed=index
      )
      for index in range(num_snapshots)
  ]
  return graph_snapshots.GraphSnapshots(
      timestamps=np.arange(num_snapshots, dtype=np.int64),
      snapshot_ids=[str(index) for index in range(num_snapshots)],
      schema=graphs_and_schemas[0][1],
      graphs=[graph for graph, _ in graphs_and_schemas],
  )


def _make_snapshots_sample_generator(
    snapshots: graph_snapshots.GraphSnapshots,
    batch_size: int,
    **kwargs,
) -> dataset.SampleGeneratorFromAnything:
  """Returns a generator sampling the "N1" seed nodes of snapshots.

  Unless set in kwargs, each snapshot is evicted after one batch-equivalent of
  samples.

  Args:
    snapshots: The snapshots to sample.
    batch_size: The number of seed nodes of a batch.
    **kwargs: Other arguments of the SampleGeneratorFromAnything.
  """
  kwargs.setdefault("snapshot_reuse", 1)
  return dataset.SampleGeneratorFromAnything(
      graph=snapshots,
      schema=snapshots.schema,
      batch_size=batch_size,
      seed_node_idxs=None,
      sampling_config=sampling_config_lib.SimpleSamplingConfig(
          seed_nodeset="N1"
      ),
      **kwargs,
  )


def _num_seed_nodes_per_batch(
    generator: dataset.SampleGeneratorFromAnything,
) -> list[int]:
  """Returns the number of "N1" seed nodes of each batch of `generator`."""
  return [len(offsets["N1"]) - 1 for _, offsets in generator.batch_iterator()]


class _RecordingGraphs(Sequence[in_memory_graph.InMemoryGraph]):
  """Graphs that record the indices at which they are accessed."""

  def __init__(self, graphs: Sequence[in_memory_graph.InMemoryGraph]):
    self._graphs = graphs
    self.accessed_indices: list[int] = []

  def __len__(self) -> int:
    return len(self._graphs)

  def __getitem__(self, index):
    self.accessed_indices.append(index)
    return self._graphs[index]


def _make_sample_generator(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    batch_size: int,
    **kwargs,
) -> dataset.SampleGeneratorFromAnything:
  """Returns a generator sampling the "n1" seed nodes of `graph`."""
  return dataset.SampleGeneratorFromAnything(
      graph=graph,
      schema=schema,
      batch_size=batch_size,
      seed_node_idxs=None,
      sampling_config=sampling_config_lib.SimpleSamplingConfig(
          seed_nodeset="n1"
      ),
      format=dataset.GraphFormat.AUTO,
      drop_remainder=False,
      shuffle=False,
      **kwargs,
  )


def _single_sample_padding(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> dataset.padding_lib.Padding:
  """Returns a padding that fits a single sample, but not a merged pair.

  The padding is the size of the largest individual sample (plus one for the
  sentinel node / edge), so merging two samples always overflows it.

  Args:
    graph: The graph to sample from.
    schema: The schema of `graph`.

  Returns:
    A padding fitting the largest individual sample.
  """
  single_samples = [
      sample
      for sample, _ in _make_sample_generator(
          graph, schema, batch_size=1
      ).batch_iterator()
  ]
  node_sets = {}
  for name in schema.node_sets:
    max_num_nodes = max(s.node_sets[name].num_nodes for s in single_samples)
    node_sets[name] = dataset.padding_lib.NodeSetPadding(
        num_nodes=max_num_nodes + 1
    )

  edge_sets = {}
  for name in schema.edge_sets:
    max_num_edges = max(s.edge_sets[name].num_edges() for s in single_samples)
    edge_sets[name] = dataset.padding_lib.EdgeSetPadding(
        num_edges=max_num_edges + 1
    )

  return dataset.padding_lib.Padding(
      node_sets=node_sets, edge_sets=edge_sets
  )


class EvaluationTest(parameterized.TestCase):

  def test_in_memory_graph(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(generator.num_seed_nodes, 2)
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_in_memory_graph_with_list_seed_node_idxs(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=np.array([0, 1]),
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(generator.num_seed_nodes, 2)
    self.assertIsInstance(generator.seed_node_idxs, np.ndarray)
    np.testing.assert_array_equal(generator.seed_node_idxs, np.array([0, 1]))
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_sampler_returns_node_idxs_only(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    generator.set_sampler_returns_node_idxs_only(True)
    self.assertEqual(generator.num_seed_nodes, 2)
    num_batches = 0
    num_graphs = 0
    merge_schema = generator._get_merge_schema()
    for sample, offsets in generator.batch_iterator():
      self.assertEqual(list(sample.node_sets["n1"].features.keys()), ["#idx"])
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
      in_memory_graph_validate_lib.validate_graph(
          sample, merge_schema, raise_on_warning=False
      )
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_tf_gnn_samples_tfrecord(self):
    tmpdir = self.create_tempdir().full_path
    path = os.path.join(tmpdir, "samples@5.tfrecord")
    schema = gen_test_graph.generate_schema(variable_length=True)
    subgraph = gen_test_graph.generate_in_memory_graph(variable_length=True)

    def in_mem_graphs():
      for _ in range(21):
        yield subgraph

    tf_graph_sample.write_tfgnn_graphs(
        in_mem_graphs(),
        path,
        schema=schema,
        container_type="TF_RECORD",
    )

    generator = dataset.SampleGeneratorFromAnything(
        graph=path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.PATH_TF_SAMPLE_TF_RECORD,
        drop_remainder=False,
        shuffle=True,
    )

    self.assertIsNone(generator.num_seed_nodes, 21)
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 11)
    self.assertEqual(num_graphs, 21)

  def test_graph_sample_generator(self):
    schema = gen_test_graph.generate_schema()
    samples = [gen_test_graph.generate_in_memory_graph() for _ in range(5)]
    closed = False

    def _sample_iter():
      nonlocal closed
      try:
        yield from samples
      finally:
        closed = True

    self.assertEqual(
        dataset.resolve_graph_format(_sample_iter),
        dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
    )
    generator = dataset.SampleGeneratorFromAnything(
        graph=_sample_iter,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(
        generator.format, dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR
    )
    batches = list(generator.batch_iterator())
    self.assertLen(batches, 3)
    self.assertEqual(sum(len(offsets["n1"]) - 1 for _, offsets in batches), 5)
    self.assertLen(list(generator.single_iterator()), 5)

    # Verify early close of batch_iterator closes the underlying iterator.
    closed = False
    batch_it = generator.batch_iterator()
    next(batch_it)
    batch_it.close()  # pyrefly: ignore[missing-attribute]
    self.assertTrue(closed)

    with self.assertRaises(TypeError):
      dataset.SampleGeneratorFromAnything(
          graph="/not/a/callable",
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="n1"
          ),
          format=dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
          drop_remainder=False,
          shuffle=False,
      )

  def test_not_supported(self):
    schema = gen_test_graph.generate_schema()
    with self.assertRaises(ValueError):
      dataset.SampleGeneratorFromAnything(
          graph=[1, 2, 3],  # pyrefly: ignore[bad-argument-type]
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="N1"
          ),
          format=dataset.GraphFormat.AUTO,
          drop_remainder=False,
          shuffle=False,
      )

  def _create_temporal_test_graph_and_schema(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "alerts": schema_lib.NodeSchema(
                features={
                    "creation_time": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_creation_time=True,
                    ),
                    "label": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.NUMERICAL,
                    ),
                }
            ),
            "hardware": schema_lib.NodeSchema(
                features={
                    "time": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_timeseries=True,
                        is_creation_time=True,
                        shape=(None,),
                    ),
                    "signal": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.NUMERICAL,
                        is_timeseries=True,
                        shape=(None,),
                    ),
                }
            ),
        },
        edge_sets={
            "alert_to_hw": schema_lib.EdgeSchema(
                source="alerts",
                target="hardware",
                features={},
            ),
            "hw_to_alert": schema_lib.EdgeSchema(
                source="hardware",
                target="alerts",
                features={},
            ),
        },
    )

    alerts_nodes = in_memory_graph.InMemoryNodeSet(
        num_nodes=4,
        features={
            "creation_time": np.array([100, 200, 300, 400], dtype=np.int64),
            "label": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        },
    )
    hardware_nodes = in_memory_graph.InMemoryNodeSet(
        num_nodes=2,
        features={
            "time": np.array(
                [
                    np.array([50, 80, 120], dtype=np.int64),
                    np.array([150, 250], dtype=np.int64),
                ],
                dtype=object,
            ),
            "signal": np.array(
                [
                    np.array([1.5, 2.5, 3.5], dtype=np.float32),
                    np.array([4.5, 5.5], dtype=np.float32),
                ],
                dtype=object,
            ),
        },
    )
    alert_to_hw = in_memory_graph.InMemoryEdgeSet(
        adjacency=np.array([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=np.int64),
        features={},
    )
    hw_to_alert = in_memory_graph.InMemoryEdgeSet(
        adjacency=np.array([[0, 0, 1, 1], [0, 1, 2, 3]], dtype=np.int64),
        features={},
    )
    graph = in_memory_graph.InMemoryGraph(
        node_sets={"alerts": alerts_nodes, "hardware": hardware_nodes},
        edge_sets={"alert_to_hw": alert_to_hw, "hw_to_alert": hw_to_alert},
    )
    return graph, schema

  def test_temporal_sampling(self):
    graph, schema = self._create_temporal_test_graph_and_schema()

    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="alerts",
            num_hops=1,
            hop_width=2,
            temporal_sampling=True,
            max_timeseries_len=3,
        ),
        temporal=True,
        drop_remainder=False,
        shuffle=False,
    )

    self.assertNotIn(
        "time_mask", generator.output_schema().node_sets["hardware"].features
    )
    num_batches = 0
    for sample, _ in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, generator.output_schema(), raise_on_warning=False
      )
      num_batches += 1

    self.assertEqual(num_batches, 2)

  def test_temporal_sampling_requires_seed_timestamps(self):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    with self.assertRaisesRegex(
        ValueError, "no creation timestamp feature was found"
    ):
      dataset.SampleGeneratorFromAnything(
          graph=graph,
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              num_hops=1,
              hop_width=2,
          ),
          temporal=True,
          drop_remainder=False,
          shuffle=False,
      )

  def test_non_in_memory_format_temporal_raises(self):
    _, schema = self._create_temporal_test_graph_and_schema()
    with self.assertRaisesRegex(
        ValueError,
        "only supported for GraphFormat.IN_MEMORY_GRAPH",
    ):
      dataset.SampleGeneratorFromAnything(
          graph="dummy.bagz",
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="alerts",
              num_hops=1,
              hop_width=2,
              temporal_sampling=True,
          ),
          temporal=True,
          drop_remainder=False,
          shuffle=False,
      )

  def test_skip_overflow_padding_error_splits_batch(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    padding = _single_sample_padding(graph, schema)

    generator_split = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=padding,
        skip_overflow_padding_error=True,
        split_overflow_padding_error=True,
    )
    batches = list(generator_split.batch_iterator())
    self.assertLen(batches, 2)
    total_graphs = sum(len(offsets["n1"]) - 1 for _, offsets in batches)
    self.assertEqual(total_graphs, 2)

    generator_skip_only = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=padding,
        skip_overflow_padding_error=True,
        split_overflow_padding_error=False,
    )
    self.assertEmpty(list(generator_skip_only.batch_iterator()))

  def test_skip_overflow_padding_error_false_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=_single_sample_padding(graph, schema),
        skip_overflow_padding_error=False,
    )
    with self.assertRaises(dataset.merge_lib.InsufficientPaddingError):
      list(generator.batch_iterator())


class GraphSnapshotsTest(absltest.TestCase):

  def _seed_feature(self, batch) -> np.ndarray:
    """Returns the "f3" feature of the seed nodes of a batch."""
    sample, offsets = batch
    return sample.node_sets["N1"].features["f3"][offsets["N1"][:-1]]

  def _assert_seeds_are_in_snapshot(self, seed_feature, snapshots, index):
    self.assertTrue(
        np.all(
            np.isin(
                seed_feature,
                snapshots.graphs[index].node_sets["N1"].features["f3"],
            )
        )
    )

  def test_batches_mix_the_nodes_of_active_snapshots(self):
    snapshots = _toy_snapshots(num_snapshots=4, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots,
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=2,
    )
    self.assertEqual(generator.format, dataset.GraphFormat.GRAPH_SNAPSHOTS)
    self.assertIsNone(generator.num_seed_nodes)

    batches = list(generator.batch_iterator())
    num_samples = len(list(generator.single_iterator()))

    # Snapshots 0 and 1 are each sampled 4 times across the first 2 batches,
    # then evicted and replaced by snapshots 2 and 3 for the next 2 batches.
    self.assertLen(batches, 4)
    self.assertEqual(num_samples, 16)
    for batch_idx, batch in enumerate(batches):
      in_memory_graph_validate_lib.validate_graph(
          batch[0], snapshots.schema, raise_on_warning=False
      )
      seed_feature = self._seed_feature(batch)
      self.assertLen(seed_feature, 4)
      pair_start = (batch_idx // 2) * 2
      self._assert_seeds_are_in_snapshot(
          seed_feature[:2], snapshots, pair_start
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:], snapshots, pair_start + 1
      )

  def test_without_shuffle_each_iteration_samples_the_same_seed_nodes(self):
    snapshots = _toy_snapshots(num_snapshots=4, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots,
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=2,
    )

    first_batches = list(generator.batch_iterator())
    second_batches = list(generator.batch_iterator())

    for first_batch, second_batch in zip(
        first_batches, second_batches, strict=True
    ):
      np.testing.assert_array_equal(
          self._seed_feature(first_batch), self._seed_feature(second_batch)
      )

  def test_shuffle_makes_full_batches_and_reuses_all_snapshots(self):
    snapshots = _toy_snapshots(num_snapshots=4, num_n1_nodes=10)
    graphs = _RecordingGraphs(snapshots.graphs)
    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=graphs),
        batch_size=8,
        drop_remainder=True,
        shuffle=True,
        num_snapshots_per_batch=2,
        snapshot_reuse=3,
    )

    batches = list(generator.batch_iterator())

    self.assertGreaterEqual(len(batches), 4 * 3)
    for batch in batches:
      self.assertLen(self._seed_feature(batch), 8)
    # Every snapshot is read once and sampled at least snapshot_reuse *
    # batch_size times before eviction.
    self.assertCountEqual(graphs.accessed_indices, [0, 1, 2, 3])
    all_seeds = np.concatenate([self._seed_feature(b) for b in batches])
    for index in range(4):
      snapshot_seeds = snapshots.graphs[index].node_sets["N1"].features["f3"]
      count = int(np.sum(np.isin(all_seeds, snapshot_seeds)))
      self.assertGreaterEqual(count, 3 * 8)

  def test_shuffle_prefetch_does_not_head_of_line_block(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    release = threading.Event()
    blocked_first = False
    lock = threading.Lock()

    class _StragglerFirstGraphs(Sequence[in_memory_graph.InMemoryGraph]):

      def __len__(self) -> int:
        return len(snapshots)

      def __getitem__(self, index):
        nonlocal blocked_first
        should_block = False
        with lock:
          if not blocked_first:
            blocked_first = True
            should_block = True
        if should_block:
          if not release.wait(timeout=30):
            raise TimeoutError("Prefetch blocked on straggler snapshot.")
        return snapshots.graphs[index]

    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=_StragglerFirstGraphs()),
        batch_size=4,
        drop_remainder=True,
        shuffle=True,
        num_snapshots_per_batch=2,
    )

    batch_iterator = generator.batch_iterator()
    try:
      # The other 2 snapshots fill the active pool while the first is blocked.
      first_batch = next(batch_iterator)
      self.assertLen(self._seed_feature(first_batch), 4)
    finally:
      release.set()
      batch_iterator.close()  # pyrefly: ignore[missing-attribute]

  def test_fewer_snapshots_than_in_a_batch_samples_all_snapshots(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots, batch_size=4, drop_remainder=True, shuffle=False
    )

    batches = list(generator.batch_iterator())

    # Each of the 3 snapshots contributes 4 samples across 3 batches.
    self.assertLen(batches, 3)
    for batch_idx in (0, 1):
      seed_feature = self._seed_feature(batches[batch_idx])
      self.assertLen(seed_feature, 4)
      self._assert_seeds_are_in_snapshot(seed_feature[:2], snapshots, 0)
      self._assert_seeds_are_in_snapshot(seed_feature[2:3], snapshots, 1)
      self._assert_seeds_are_in_snapshot(seed_feature[3:], snapshots, 2)
    last_seed_feature = self._seed_feature(batches[2])
    self.assertLen(last_seed_feature, 4)
    self._assert_seeds_are_in_snapshot(last_seed_feature[:2], snapshots, 1)
    self._assert_seeds_are_in_snapshot(last_seed_feature[2:], snapshots, 2)

  def test_batch_smaller_than_the_snapshots_per_batch_samples_all_snapshots(
      self,
  ):
    snapshots = _toy_snapshots(num_snapshots=4, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots,
        batch_size=2,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=3,
    )

    batches = list(generator.batch_iterator())

    # Pool size is capped at batch_size (2): snapshots 0 and 1 are sampled in
    # the first 2 batches, then replaced by snapshots 2 and 3.
    self.assertLen(batches, 4)
    for batch_idx, batch in enumerate(batches):
      seed_feature = self._seed_feature(batch)
      self.assertLen(seed_feature, 2)
      pair_start = (batch_idx // 2) * 2
      self._assert_seeds_are_in_snapshot(
          seed_feature[:1], snapshots, pair_start
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[1:], snapshots, pair_start + 1
      )

  def test_snapshot_reuse_samples_each_snapshot_before_eviction(self):
    snapshots = _toy_snapshots(num_snapshots=4, num_n1_nodes=10)
    graphs = _RecordingGraphs(snapshots.graphs)
    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=graphs),
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=2,
        snapshot_reuse=3,
    )

    batches = list(generator.batch_iterator())

    # Snapshots 0 and 1 each get 3 * 4 = 12 samples across 6 batches, then
    # snapshots 2 and 3 get 12 samples across the next 6 batches.
    self.assertLen(batches, 12)
    for batch_idx, batch in enumerate(batches):
      seed_feature = self._seed_feature(batch)
      self.assertLen(seed_feature, 4)
      pair_start = (batch_idx // 6) * 2
      self._assert_seeds_are_in_snapshot(
          seed_feature[:2], snapshots, pair_start
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:], snapshots, pair_start + 1
      )
    # Each snapshot is read once.
    self.assertCountEqual(graphs.accessed_indices, [0, 1, 2, 3])

  def test_snapshot_reuse_with_fewer_snapshots_than_in_a_batch(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots,
        batch_size=4,
        drop_remainder=True,
        shuffle=False,
        snapshot_reuse=2,
    )

    self.assertEqual(_num_seed_nodes_per_batch(generator), [4] * 6)

  def test_default_snapshot_reuse(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    generator = dataset.SampleGeneratorFromAnything(
        graph=snapshots,
        schema=snapshots.schema,
        batch_size=4,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="N1"
        ),
        drop_remainder=True,
        shuffle=False,
    )

    self.assertEqual(generator.snapshot_reuse, 8)
    self.assertLen(_num_seed_nodes_per_batch(generator), 3 * 8)

  def test_snapshot_with_fewer_nodes_than_samples_fills_the_batch(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=3)
    generator = _make_snapshots_sample_generator(
        snapshots, batch_size=8, drop_remainder=True, shuffle=True
    )

    batch_sizes = _num_seed_nodes_per_batch(generator)
    self.assertGreaterEqual(len(batch_sizes), 2)
    self.assertEqual(batch_sizes, [8] * len(batch_sizes))

  def test_snapshot_without_seed_nodes_is_not_sampled(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    graph = snapshots.graphs[1]
    empty_graph = in_memory_graph.InMemoryGraph(
        node_sets={
            "N1": in_memory_graph.InMemoryNodeSet(
                num_nodes=0,
                features={
                    name: value[:0]
                    for name, value in graph.node_sets["N1"].features.items()
                },
            ),
            "N2": graph.node_sets["N2"],
        },
        edge_sets={
            name: in_memory_graph.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64), features={}
            )
            for name in graph.edge_sets
        },
    )
    generator = _make_snapshots_sample_generator(
        dataclasses.replace(
            snapshots,
            graphs=[snapshots.graphs[0], empty_graph, snapshots.graphs[2]],
        ),
        batch_size=4,
        drop_remainder=True,
        shuffle=False,
    )

    batches = list(generator.batch_iterator())
    self.assertLen(batches, 2)
    for batch in batches:
      seed_feature = self._seed_feature(batch)
      self._assert_seeds_are_in_snapshot(seed_feature[:2], snapshots, 0)
      self._assert_seeds_are_in_snapshot(seed_feature[2:], snapshots, 2)

  def test_reads_each_snapshot_once_per_iteration(self):
    snapshots = _toy_snapshots(num_snapshots=3, num_n1_nodes=10)
    graphs = _RecordingGraphs(snapshots.graphs)
    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=graphs),
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEmpty(graphs.accessed_indices)

    list(generator.batch_iterator())

    self.assertCountEqual(graphs.accessed_indices, [0, 1, 2])

  def test_reads_snapshots_in_parallel(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    # A read waits for the other one: Sequential reads time out.
    barrier = threading.Barrier(2, timeout=60)

    class _GraphsReadTogether(Sequence[in_memory_graph.InMemoryGraph]):

      def __len__(self) -> int:
        return len(snapshots)

      def __getitem__(self, index):
        barrier.wait()
        return snapshots.graphs[index]

    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=_GraphsReadTogether()),
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
    )

    self.assertEqual(_num_seed_nodes_per_batch(generator), [4, 4])

  def test_stopping_the_iteration_early_does_not_block(self):
    snapshots = _toy_snapshots(num_snapshots=6, num_n1_nodes=10)
    generator = _make_snapshots_sample_generator(
        snapshots,
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=2,
    )

    batch_iterator = generator.batch_iterator()
    next(batch_iterator)
    batch_iterator.close()  # pyrefly: ignore[missing-attribute]

  def test_non_positive_num_snapshots_per_batch_raises(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    with self.assertRaisesRegex(
        ValueError, "num_snapshots_per_batch must be positive"
    ):
      _make_snapshots_sample_generator(
          snapshots,
          batch_size=4,
          drop_remainder=False,
          shuffle=False,
          num_snapshots_per_batch=0,
      )

  def test_non_positive_snapshot_reuse_raises(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    with self.assertRaisesRegex(
        ValueError, "snapshot_reuse must be positive"
    ):
      _make_snapshots_sample_generator(
          snapshots,
          batch_size=4,
          drop_remainder=False,
          shuffle=False,
          snapshot_reuse=0,
      )

  def test_seed_node_idxs_raises(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    with self.assertRaisesRegex(ValueError, "seed_node_idxs is not supported"):
      dataset.SampleGeneratorFromAnything(
          graph=snapshots,
          schema=snapshots.schema,
          batch_size=4,
          seed_node_idxs=np.array([0, 1]),
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="N1"
          ),
          drop_remainder=False,
          shuffle=False,
      )

  def test_no_snapshots_raises(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    with self.assertRaisesRegex(ValueError, "no graph snapshots"):
      _make_snapshots_sample_generator(
          snapshots[:0], batch_size=4, drop_remainder=False, shuffle=False
      )

  def test_not_graph_snapshots_raises(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=10, num_n2_nodes=20
    )
    with self.assertRaisesRegex(TypeError, "requires a GraphSnapshots"):
      dataset.SampleGeneratorFromAnything(
          graph=graph,
          schema=schema,
          batch_size=4,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="N1"
          ),
          format=dataset.GraphFormat.GRAPH_SNAPSHOTS,
          drop_remainder=False,
          shuffle=False,
      )


if __name__ == "__main__":
  absltest.main()

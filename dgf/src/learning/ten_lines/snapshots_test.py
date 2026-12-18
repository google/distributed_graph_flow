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
import threading
from absl.testing import absltest
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph
from dgf.src.learning.ten_lines import dataset
from dgf.src.learning.ten_lines import snapshots as snapshots_lib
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
    *,
    drop_remainder: bool,
    shuffle: bool,
    num_snapshots_per_batch: int = 16,
    snapshot_reuse: int | None = None,
) -> dataset.SampleGeneratorFromAnything:
  """Returns a SampleGenerator wrapping sample_iterator_from_graph_snapshots."""
  if snapshot_reuse is None:
    snapshot_reuse = batch_size
  sampling_config = sampling_config_lib.SimpleSamplingConfig(seed_nodeset="N1")
  sample_iter_fn = snapshots_lib.sample_iterator_from_graph_snapshots(
      snapshots=snapshots,
      schema=snapshots.schema,
      sampling_config=sampling_config,
      target_nodeset="N1",
      batch_size=batch_size,
      shuffle=shuffle,
      num_snapshots_per_batch=num_snapshots_per_batch,
      snapshot_reuse=snapshot_reuse,
  )
  return dataset.SampleGeneratorFromAnything(
      graph=sample_iter_fn,
      schema=snapshots.schema,
      batch_size=batch_size,
      seed_node_idxs=None,
      sampling_config=sampling_config,
      drop_remainder=drop_remainder,
      shuffle=shuffle,
      format=dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
  )


def _num_seed_nodes_per_batch(
    generator: dataset.SampleGeneratorFromAnything,
) -> list[int]:
  """Returns the number of "N1" seed nodes of each batch of generator."""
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

    batches = list(generator.batch_iterator())
    num_samples = len(list(generator.single_iterator()))

    # Snapshots are visited in a fixed deterministic permutation: the first two
    # are each sampled 4 times across the first 2 batches, then evicted and
    # replaced by the next two for the last 2 batches.
    order = np.random.default_rng(0).permutation(4)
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
          seed_feature[:2], snapshots, int(order[pair_start])
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:], snapshots, int(order[pair_start + 1])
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
        snapshot_reuse=24,
    )

    batches = list(generator.batch_iterator())

    self.assertGreaterEqual(len(batches), 4 * 3)
    for batch in batches:
      self.assertLen(self._seed_feature(batch), 8)
    # Every snapshot is read once and sampled at least snapshot_reuse times
    # before eviction.
    self.assertCountEqual(graphs.accessed_indices, [0, 1, 2, 3])
    all_seeds = np.concatenate([self._seed_feature(b) for b in batches])
    for index in range(4):
      snapshot_seeds = snapshots.graphs[index].node_sets["N1"].features["f3"]
      count = int(np.sum(np.isin(all_seeds, snapshot_seeds)))
      self.assertGreaterEqual(count, 24)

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
    order = np.random.default_rng(0).permutation(3)
    self.assertLen(batches, 3)
    for batch_idx in (0, 1):
      seed_feature = self._seed_feature(batches[batch_idx])
      self.assertLen(seed_feature, 4)
      self._assert_seeds_are_in_snapshot(
          seed_feature[:2], snapshots, int(order[0])
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:3], snapshots, int(order[1])
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[3:], snapshots, int(order[2])
      )
    last_seed_feature = self._seed_feature(batches[2])
    self.assertLen(last_seed_feature, 4)
    self._assert_seeds_are_in_snapshot(
        last_seed_feature[:2], snapshots, int(order[1])
    )
    self._assert_seeds_are_in_snapshot(
        last_seed_feature[2:], snapshots, int(order[2])
    )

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

    # Pool size is capped at batch_size (2): the first two permuted snapshots
    # are sampled in the first 2 batches, then replaced by the next two.
    order = np.random.default_rng(0).permutation(4)
    self.assertLen(batches, 4)
    for batch_idx, batch in enumerate(batches):
      seed_feature = self._seed_feature(batch)
      self.assertLen(seed_feature, 2)
      pair_start = (batch_idx // 2) * 2
      self._assert_seeds_are_in_snapshot(
          seed_feature[:1], snapshots, int(order[pair_start])
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[1:], snapshots, int(order[pair_start + 1])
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
        snapshot_reuse=12,
    )

    batches = list(generator.batch_iterator())

    # The first two permuted snapshots each get 12 samples across 6 batches,
    # then the next two get 12 samples across the next 6 batches.
    order = np.random.default_rng(0).permutation(4)
    self.assertLen(batches, 12)
    for batch_idx, batch in enumerate(batches):
      seed_feature = self._seed_feature(batch)
      self.assertLen(seed_feature, 4)
      pair_start = (batch_idx // 6) * 2
      self._assert_seeds_are_in_snapshot(
          seed_feature[:2], snapshots, int(order[pair_start])
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:], snapshots, int(order[pair_start + 1])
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
        snapshot_reuse=8,
    )

    self.assertEqual(_num_seed_nodes_per_batch(generator), [4] * 6)

  def test_default_snapshot_reuse(self):
    snapshots = _toy_snapshots(num_snapshots=2, num_n1_nodes=10)
    train_gen = dataset.SampleGeneratorFromAnything(
        graph=snapshots,
        schema=snapshots.schema,
        batch_size=256,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="N1"
        ),
        drop_remainder=True,
        shuffle=True,
    )
    self.assertEqual(train_gen.format, dataset.GraphFormat.GRAPH_SNAPSHOTS)
    self.assertIsNone(train_gen.num_seed_nodes)
    # Default snapshot_reuse=2048 when shuffle=True -> at least 2 * 2048 // 256.
    self.assertGreaterEqual(
        len(_num_seed_nodes_per_batch(train_gen)), 2 * 2048 // 256
    )

    valid_gen = dataset.SampleGeneratorFromAnything(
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
    # Default snapshot_reuse=batch_size when shuffle=False -> 2 batches.
    self.assertLen(_num_seed_nodes_per_batch(valid_gen), 2)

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
    non_empty_order = [
        int(i) for i in np.random.default_rng(0).permutation(3) if i != 1
    ]
    self.assertLen(batches, 2)
    for batch in batches:
      seed_feature = self._seed_feature(batch)
      self._assert_seeds_are_in_snapshot(
          seed_feature[:2], snapshots, non_empty_order[0]
      )
      self._assert_seeds_are_in_snapshot(
          seed_feature[2:], snapshots, non_empty_order[1]
      )

  def test_without_shuffle_prefix_samples_across_all_snapshots(self):
    snapshots = _toy_snapshots(num_snapshots=10, num_n1_nodes=10)
    graphs = _RecordingGraphs(snapshots.graphs)
    generator = _make_snapshots_sample_generator(
        dataclasses.replace(snapshots, graphs=graphs),
        batch_size=4,
        drop_remainder=False,
        shuffle=False,
        num_snapshots_per_batch=4,
    )

    batch_iterator = generator.batch_iterator()
    try:
      next(batch_iterator)
    finally:
      batch_iterator.close()  # pyrefly: ignore[missing-attribute]

    # The first batch should draw from across the 10 snapshots, not just 0..3.
    self.assertNotEqual(sorted(graphs.accessed_indices[:4]), [0, 1, 2, 3])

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
    with self.assertRaisesRegex(ValueError, "snapshot_reuse must be positive"):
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

  def test_snapshots_preserve_edge_features(self):
    graphs = [
        gen_test_graph.generate_in_memory_graph(
            edge_features=True, variable_length=False
        )
        for _ in range(2)
    ]
    schema = gen_test_graph.generate_schema(
        edge_features=True, variable_length=False
    )
    snapshots = graph_snapshots.GraphSnapshots(
        timestamps=np.arange(2, dtype=np.int64),
        snapshot_ids=["0", "1"],
        schema=schema,
        graphs=graphs,
    )
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2
    )
    sample_iter_fn = snapshots_lib.sample_iterator_from_graph_snapshots(
        snapshots=snapshots,
        schema=schema,
        sampling_config=sampling_config,
        target_nodeset="n1",
        batch_size=2,
        shuffle=False,
        num_snapshots_per_batch=2,
        snapshot_reuse=2,
    )
    generator = dataset.SampleGeneratorFromAnything(
        graph=sample_iter_fn,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config,
        drop_remainder=False,
        shuffle=False,
        format=dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
    )
    batches = list(generator.batch_iterator())
    self.assertNotEmpty(batches)
    for batch_graph, _ in batches:
      in_memory_graph_validate_lib.validate_graph(
          batch_graph, schema, raise_on_error=True, raise_on_warning=False
      )
      e1_features = batch_graph.edge_sets["e1"].features
      self.assertEqual(set(e1_features), {"weight", "kind"})
      self.assertTrue(np.all(np.isin(e1_features["weight"], [0.5, 1.5])))
      self.assertTrue(np.all(np.isin(e1_features["kind"], [3, 7])))
      e2_features = batch_graph.edge_sets["e2"].features
      self.assertEqual(set(e2_features), {"pair"})
      self.assertGreater(e2_features["pair"].shape[0], 0)
      self.assertTrue(np.all(np.isin(e2_features["pair"], [1, 2, 3, 4])))


if __name__ == "__main__":
  absltest.main()

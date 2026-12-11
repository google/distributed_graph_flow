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

"""Unit tests for graph_snapshots."""

from collections.abc import Sequence
import copy
import dataclasses
import os
from unittest import mock

from absl.testing import absltest
from dgf.src.data import graph_snapshots as data_graph_snapshots
from dgf.src.data import graph_snapshots_metadata as data_snapshot_metadata
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import graph_constants
from dgf.src.io import graph_in_memory
from dgf.src.io import graph_snapshots
from dgf.src.io import graph_snapshots_metadata as io_snapshot_metadata
from dgf.src.io import schema as io_schema
from dgf.src.transform import combine_graph_snapshots as combine_lib
from dgf.src.util import filesystem
from dgf.src.util import test_util
import numpy as np


def _create_schema() -> schema_lib.GraphSchema:
  """Builds the schema shared by all the test snapshots."""
  return schema_lib.GraphSchema(
      node_sets={
          "n1": schema_lib.NodeSchema(
              features={
                  "#id": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.BYTES,
                      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                  ),
                  "f1": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.NUMERICAL,
                  ),
              }
          )
      },
      edge_sets={},
  )


def _create_graph(
    ids: list[bytes], f1: list[float], timestamp: int
) -> in_memory_graph_lib.InMemoryGraph:
  """Builds a single-node-set in-memory graph for testing."""
  return in_memory_graph_lib.InMemoryGraph(
      timestamp=timestamp,
      node_sets={
          "n1": in_memory_graph_lib.InMemoryNodeSet(
              num_nodes=len(ids),
              features={
                  "#id": np.array(ids, dtype=np.bytes_),
                  "f1": np.array(f1, dtype=np.float32),
              },
          )
      },
      edge_sets={},
  )


def _create_two_snapshots(
    graphs: Sequence[in_memory_graph_lib.InMemoryGraph],
) -> data_graph_snapshots.GraphSnapshots:
  """Builds the snapshots "first" and "second" from their two graphs."""
  return data_graph_snapshots.GraphSnapshots(
      timestamps=np.array([100, 200], dtype=np.int64),
      snapshot_ids=["first", "second"],
      schema=_create_schema(),
      graphs=graphs,
  )


class _RecordingGraphs(Sequence[in_memory_graph_lib.InMemoryGraph]):
  """Graphs that record the indices at which they are accessed."""

  def __init__(self, graphs: list[in_memory_graph_lib.InMemoryGraph]):
    self._graphs = graphs
    self.accessed_indices: list[int] = []

  def __len__(self) -> int:
    return len(self._graphs)

  def __getitem__(self, index):
    self.accessed_indices.append(index)
    return self._graphs[index]


class GraphSnapshotsTest(absltest.TestCase):

  def _write_dataset(
      self,
      root_dir: str,
      schema: schema_lib.GraphSchema,
      snapshots: list[tuple[str, in_memory_graph_lib.InMemoryGraph]],
  ) -> None:
    """Writes metadata.json, schema.json and snapshot graphs to root_dir."""
    metadata = data_snapshot_metadata.GraphSnapshotsMetadata(
        format=data_snapshot_metadata.GraphSnapshotsFormat.GRAPH_SNAPSHOTS,
        version=0,
    )
    io_snapshot_metadata.write_metadata(
        metadata, os.path.join(root_dir, graph_constants.FILENAME_METADATA)
    )
    io_schema.write_schema(
        schema, os.path.join(root_dir, graph_constants.FILENAME_SCHEMA)
    )
    for snapshot_id, graph in snapshots:
      graph_in_memory.write_graph(
          graph,
          schema,
          path=os.path.join(
              root_dir, graph_constants.DIRNAME_SNAPSHOTS, snapshot_id
          ),
          verbose=False,
      )

  def _create_sample_dataset(
      self, root_dir: str, include_duplicate: bool = False
  ) -> schema_lib.GraphSchema:
    """Creates a sample dataset whose 3 snapshots are not sorted by name."""
    schema = _create_schema()
    # The snapshot ids are deliberately not in chronological order, so that
    # sorting by timestamp differs from sorting by id.
    snapshots = [
        ("snap_beta", _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100)),
        (
            "snap_alpha",
            _create_graph(
                [b"1", b"3"],
                [1.5, 3.0],
                timestamp=100 if include_duplicate else 200,
            ),
        ),
        (
            "snap_gamma",
            _create_graph([b"1", b"2", b"3"], [2.0, 2.5, 3.5], timestamp=300),
        ),
    ]
    self._write_dataset(root_dir, schema, snapshots)
    return schema

  def _create_two_datasets(self, root_dir: str) -> schema_lib.GraphSchema:
    """Creates the datasets "a" and "b", with a snapshot each at timestamp 100."""
    schema = _create_schema()
    snapshots_by_dataset = {
        "a": [
            ("late", _create_graph([b"1"], [1.0], timestamp=200)),
            ("early", _create_graph([b"1", b"2"], [2.0, 3.0], timestamp=100)),
        ],
        "b": [
            ("first", _create_graph([b"7"], [4.0], timestamp=100)),
            ("second", _create_graph([b"7", b"8"], [5.0, 6.0], timestamp=300)),
        ],
    }
    for name, snapshots in snapshots_by_dataset.items():
      filesystem.makedirs(os.path.join(root_dir, name))
      self._write_dataset(os.path.join(root_dir, name), schema, snapshots)
    return schema

  def test_read_several_datasets_as_one(self):
    root_dir = self.create_tempdir().full_path
    expected_schema = self._create_two_datasets(root_dir)

    for lazy in (False, True):
      snapshots = graph_snapshots.read_graph_snapshots(
          root_dir, multi=["b", "a"], lazy=lazy
      )

      # The snapshots of the two datasets are sorted together by timestamp,
      # then by id.
      test_util.assert_are_equal(
          self,
          snapshots.timestamps,
          np.array([100, 100, 200, 300], dtype=np.int64),
      )
      self.assertEqual(
          list(snapshots.snapshot_ids),
          ["a/early", "b/first", "a/late", "b/second"],
      )
      test_util.assert_are_equal(self, snapshots.schema, expected_schema)
      self.assertLen(snapshots.graphs, 4)
      self.assertEqual(
          [
              graph.node_sets["n1"].features["f1"].tolist()
              for graph in snapshots.graphs
          ],
          [[2.0, 3.0], [4.0], [1.0], [5.0, 6.0]],
      )
      self.assertEqual(
          [graph.timestamp for graph in snapshots.graphs], [100, 100, 200, 300]
      )

  def test_read_several_datasets_validates_each_dataset(self):
    root_dir = self.create_tempdir().full_path
    self._create_two_datasets(root_dir)

    with mock.patch.object(
        graph_snapshots.snapshots_validate_lib,
        "validate_snapshots",
        wraps=graph_snapshots.snapshots_validate_lib.validate_snapshots,
    ) as validate_mock:
      graph_snapshots.read_graph_snapshots(
          root_dir, multi=["a", "b"], lazy=True, validate=True
      )

    self.assertEqual(
        [call.args[0] for call in validate_mock.call_args_list],
        [os.path.join(root_dir, "a"), os.path.join(root_dir, "b")],
    )

  def test_read_datasets_with_different_schemas_raises(self):
    root_dir = self.create_tempdir().full_path
    schema = self._create_two_datasets(root_dir)
    del schema.node_sets["n1"].features["f1"]
    io_schema.write_schema(
        schema, os.path.join(root_dir, "b", graph_constants.FILENAME_SCHEMA)
    )

    with self.assertRaisesRegex(
        ValueError, "The schema of .*/b is not the schema of .*/a"
    ):
      graph_snapshots.read_graph_snapshots(root_dir, multi=["a", "b"])

  def test_read_invalid_dataset_names_raises(self):
    root_dir = self.create_tempdir().full_path
    self._create_two_datasets(root_dir)

    for multi in ([], ["a", "a"], "ab"):
      with self.assertRaisesRegex(
          ValueError, "non-empty list of different dataset names"
      ):
        graph_snapshots.read_graph_snapshots(root_dir, multi=multi)

  def test_read_dataset_names_that_are_not_directory_names_raises(self):
    root_dir = self.create_tempdir().full_path
    self._create_two_datasets(root_dir)

    for name in ("", ".", "..", "../a", "a/", "./a", "a\\b", "/abs"):
      with self.subTest(name=name):
        with self.assertRaisesRegex(
            ValueError, "A dataset name should be the name of a directory"
        ):
          graph_snapshots.read_graph_snapshots(root_dir, multi=["b", name])

  def test_write_snapshots_with_the_same_timestamp_raises(self):
    snapshots = data_graph_snapshots.GraphSnapshots(
        timestamps=np.array([100, 100], dtype=np.int64),
        snapshot_ids=["first", "second"],
        schema=_create_schema(),
        graphs=[_create_graph([b"1"], [1.0], timestamp=100)] * 2,
    )
    path = os.path.join(self.create_tempdir().full_path, "dataset")

    with self.assertRaisesRegex(
        ValueError, "Cannot write snapshots with the same timestamp"
    ):
      graph_snapshots.write_graph_snapshots(snapshots, path)
    self.assertFalse(filesystem.exists(path))

  def test_read_graph_snapshots_sorts_by_timestamp(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir)

    self.assertLen(snapshots, 3)
    test_util.assert_are_equal(
        self, snapshots.timestamps, np.array([100, 200, 300], dtype=np.int64)
    )
    self.assertEqual(
        list(snapshots.snapshot_ids),
        ["snap_beta", "snap_alpha", "snap_gamma"],
    )

  def test_read_graph_snapshots_returns_graphs_in_timestamp_order(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir)

    self.assertLen(snapshots.graphs, 3)
    num_nodes = [g.node_sets["n1"].num_nodes for g in snapshots.graphs]
    self.assertEqual(num_nodes, [2, 2, 3])
    test_util.assert_are_equal(
        self,
        snapshots.graphs[0].node_sets["n1"].features["#id"],
        np.array([b"1", b"2"], dtype=np.bytes_),
    )
    test_util.assert_are_equal(
        self,
        snapshots.graphs[2].node_sets["n1"].features["f1"],
        np.array([2.0, 2.5, 3.5], dtype=np.float32),
    )

  def test_read_graph_snapshots_returns_root_schema(self):
    dataset_dir = self.create_tempdir().full_path
    expected_schema = self._create_sample_dataset(dataset_dir)

    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir)

    test_util.assert_are_equal(self, snapshots.schema, expected_schema)

  def test_read_graph_snapshots_single_worker(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir, num_workers=1)

    test_util.assert_are_equal(
        self, snapshots.timestamps, np.array([100, 200, 300], dtype=np.int64)
    )
    self.assertEqual(
        list(snapshots.snapshot_ids),
        ["snap_beta", "snap_alpha", "snap_gamma"],
    )

  def test_read_graph_snapshots_missing_metadata_raises_error(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    bad_snapshot_dir = os.path.join(
        dataset_dir, graph_constants.DIRNAME_SNAPSHOTS, "snap_corrupt"
    )
    filesystem.makedirs(bad_snapshot_dir)

    with self.assertRaisesRegex(ValueError, "missing metadata.json"):
      graph_snapshots.read_graph_snapshots(dataset_dir)
    with self.assertRaisesRegex(ValueError, "errors found"):
      graph_snapshots.read_graph_snapshots(dataset_dir, validate=True)

  def test_read_graph_snapshots_duplicate_timestamps_raises_error(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir, include_duplicate=True)

    with self.assertRaisesRegex(
        ValueError,
        "'snap_alpha' and 'snap_beta' of .* have the same timestamp 100",
    ):
      graph_snapshots.read_graph_snapshots(dataset_dir)
    with self.assertRaisesRegex(ValueError, "errors found"):
      graph_snapshots.read_graph_snapshots(dataset_dir, validate=True)

  def test_read_graph_snapshots_missing_root_schema_raises_error(self):
    dataset_dir = self.create_tempdir().full_path
    snapshot_dir = os.path.join(
        dataset_dir, graph_constants.DIRNAME_SNAPSHOTS, "s1"
    )
    filesystem.makedirs(snapshot_dir)
    with filesystem.open_write(
        os.path.join(snapshot_dir, graph_constants.FILENAME_METADATA)
    ) as f:
      f.write('{"version": 0, "timestamp": 100}')

    with self.assertRaisesRegex(ValueError, "Root schema.json missing"):
      graph_snapshots.read_graph_snapshots(dataset_dir)

  def test_read_graph_snapshots_missing_snapshots_dir_raises_error(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    filesystem.rmtree(
        os.path.join(dataset_dir, graph_constants.DIRNAME_SNAPSHOTS)
    )

    with self.assertRaisesRegex(ValueError, "Snapshots directory missing"):
      graph_snapshots.read_graph_snapshots(dataset_dir)
    with self.assertRaisesRegex(ValueError, "errors found"):
      graph_snapshots.read_graph_snapshots(dataset_dir, validate=True)

  def test_read_graph_snapshots_empty_snapshots_dir_raises_error(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    filesystem.rmtree(
        os.path.join(dataset_dir, graph_constants.DIRNAME_SNAPSHOTS)
    )
    filesystem.makedirs(
        os.path.join(dataset_dir, graph_constants.DIRNAME_SNAPSHOTS)
    )

    with self.assertRaisesRegex(ValueError, "No snapshot directories found"):
      graph_snapshots.read_graph_snapshots(dataset_dir)

  def test_graph_snapshots_invariants(self):
    schema = _create_schema()
    g1 = _create_graph([b"1"], [1.0], timestamp=100)
    g2 = _create_graph([b"1"], [2.0], timestamp=200)

    with self.assertRaisesRegex(
        ValueError, "timestamps, snapshot_ids and graphs must have the same"
    ):
      data_graph_snapshots.GraphSnapshots(
          timestamps=np.array([100], dtype=np.int64),
          snapshot_ids=["s1", "s2"],
          schema=schema,
          graphs=[g1, g2],
      )

    with self.assertRaisesRegex(
        ValueError, "timestamps must be sorted in increasing order"
    ):
      data_graph_snapshots.GraphSnapshots(
          timestamps=np.array([200, 100], dtype=np.int64),
          snapshot_ids=["s2", "s1"],
          schema=schema,
          graphs=[g2, g1],
      )

    # Two snapshots of two datasets can have the same timestamp.
    snapshots = data_graph_snapshots.GraphSnapshots(
        timestamps=np.array([100, 100], dtype=np.int64),
        snapshot_ids=["a/s1", "b/s1"],
        schema=schema,
        graphs=[g1, g1],
    )
    self.assertLen(snapshots, 2)

  def test_slicing_snapshots(self):
    graphs = [
        _create_graph([b"1"], [float(index)], timestamp=100 * index)
        for index in range(1, 5)
    ]
    snapshots = data_graph_snapshots.GraphSnapshots(
        timestamps=np.array([100, 200, 300, 400], dtype=np.int64),
        snapshot_ids=["s1", "s2", "s3", "s4"],
        schema=_create_schema(),
        graphs=graphs,
    )

    sliced_snapshots = snapshots[1:][:-1]

    self.assertLen(sliced_snapshots, 2)
    test_util.assert_are_equal(
        self, sliced_snapshots.timestamps, np.array([200, 300], dtype=np.int64)
    )
    self.assertEqual(list(sliced_snapshots.snapshot_ids), ["s2", "s3"])
    test_util.assert_are_equal(self, sliced_snapshots.schema, snapshots.schema)
    self.assertLen(sliced_snapshots.graphs, 2)
    self.assertIs(sliced_snapshots.graphs[0], graphs[1])
    self.assertIs(sliced_snapshots.graphs[1], graphs[2])
    self.assertEmpty(snapshots[:0])

  def test_slicing_lazy_snapshots_does_not_read_the_graphs(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    expected = graph_snapshots.read_graph_snapshots(dataset_dir)
    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)

    with mock.patch.object(
        graph_in_memory, "read_graph", wraps=graph_in_memory.read_graph
    ) as read_graph:
      sliced_snapshots = snapshots[1:][:1]
      self.assertLen(sliced_snapshots, 1)
      self.assertLen(sliced_snapshots.graphs, 1)
      self.assertLen(snapshots.graphs[1:], 2)
      self.assertEqual(read_graph.call_count, 0)

      # The graph is read when it is accessed.
      test_util.assert_are_equal(
          self, sliced_snapshots.graphs[0], expected.graphs[1]
      )
      self.assertEqual(read_graph.call_count, 1)

  def test_indexing_snapshots_without_a_slice_raises(self):
    snapshots = _create_two_snapshots([
        _create_graph([b"1"], [1.0], timestamp=100),
        _create_graph([b"1"], [2.0], timestamp=200),
    ])
    with self.assertRaisesRegex(TypeError, "only be indexed with a slice"):
      _ = snapshots[0]  # pyrefly: ignore[bad-index]

  def test_read_graph_snapshots_lazy_reads_the_graphs_when_accessed(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    expected = graph_snapshots.read_graph_snapshots(dataset_dir)

    with mock.patch.object(
        graph_in_memory, "read_graph", wraps=graph_in_memory.read_graph
    ) as read_graph:
      snapshots = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)
      self.assertEqual(read_graph.call_count, 0)
      self.assertLen(snapshots, 3)
      self.assertLen(snapshots.graphs, 3)
      test_util.assert_are_equal(
          self, snapshots.timestamps, expected.timestamps
      )
      self.assertEqual(
          list(snapshots.snapshot_ids), list(expected.snapshot_ids)
      )
      test_util.assert_are_equal(self, snapshots.schema, expected.schema)

      test_util.assert_are_equal(self, snapshots.graphs[1], expected.graphs[1])
      self.assertEqual(read_graph.call_count, 1)
      # The graphs are not kept: Each access reads the graph again.
      test_util.assert_are_equal(self, snapshots.graphs[1], expected.graphs[1])
      self.assertEqual(read_graph.call_count, 2)

    for graph, expected_graph in zip(snapshots.graphs, expected.graphs):
      test_util.assert_are_equal(self, graph, expected_graph)

  def test_read_graph_snapshots_with_schema_filter_reads_matching_features(
      self,
  ):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    schema_filter = schema_lib.GraphSchemaFilter(
        feature_fn=lambda name, feature_schema: name != "f1"
    )

    for lazy in (False, True):
      snapshots = graph_snapshots.read_graph_snapshots(
          dataset_dir, lazy=lazy, schema_filter=schema_filter
      )
      self.assertEqual(list(snapshots.schema.node_sets["n1"].features), ["#id"])
      self.assertLen(snapshots, 3)
      for graph in snapshots.graphs:
        self.assertEqual(list(graph.node_sets["n1"].features), ["#id"])

  def test_read_graph_snapshots_fixes_the_schema_before_reading_graphs(self):
    dataset_dir = self.create_tempdir().full_path
    schema = self._create_sample_dataset(dataset_dir)
    # Reading a graph with a schema without primary ID sets it in the schema.
    schema.node_sets["n1"].features["#id"].semantic = (
        schema_lib.FeatureSemantic.UNKNOWN
    )
    io_schema.write_schema(
        schema, os.path.join(dataset_dir, graph_constants.FILENAME_SCHEMA)
    )

    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)

    self.assertEqual(
        snapshots.schema.node_sets["n1"].features["#id"].semantic,
        schema_lib.FeatureSemantic.PRIMARY_ID,
    )
    schema_before_reading = copy.deepcopy(snapshots.schema)
    self.assertLen(snapshots.graphs[0].node_sets["n1"].features, 2)
    test_util.assert_are_equal(self, snapshots.schema, schema_before_reading)

  def test_lazy_snapshots_combine_into_the_same_temporal_graph(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    graph, schema = combine_lib.combine_graph_snapshots(
        graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)
    )

    expected_graph, expected_schema = combine_lib.combine_graph_snapshots(
        graph_snapshots.read_graph_snapshots(dataset_dir)
    )
    test_util.assert_are_equal(self, graph, expected_graph)
    test_util.assert_are_equal(self, schema, expected_schema)

  def test_write_and_read_graph_snapshots(self):
    schema = _create_schema()
    snapshots = data_graph_snapshots.GraphSnapshots(
        timestamps=np.array([100, 200], dtype=np.int64),
        snapshot_ids=["first", "second"],
        schema=schema,
        graphs=[
            # The timestamp of a graph is optional.
            _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
            dataclasses.replace(
                _create_graph([b"1"], [3.0], timestamp=200), timestamp=None
            ),
        ],
    )
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")

    graph_snapshots.write_graph_snapshots(snapshots, dataset_dir)

    for lazy in (False, True):
      with self.subTest(lazy=lazy):
        loaded = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=lazy)
        self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])
        test_util.assert_are_equal(
            self, loaded.timestamps, np.array([100, 200], dtype=np.int64)
        )
        test_util.assert_are_equal(self, loaded.schema, schema)
        self.assertEqual(loaded.graphs[1].timestamp, 200)
        test_util.assert_are_equal(
            self,
            loaded.graphs[1].node_sets["n1"].features["f1"],
            np.array([3.0], dtype=np.float32),
        )

  def test_write_graph_snapshots_with_inconsistent_timestamp_raises(self):
    snapshots = data_graph_snapshots.GraphSnapshots(
        timestamps=np.array([100], dtype=np.int64),
        snapshot_ids=["first"],
        schema=_create_schema(),
        graphs=[_create_graph([b"1"], [1.0], timestamp=150)],
    )
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graph_snapshots.write_graph_snapshots(
        dataclasses.replace(
            snapshots, graphs=[_create_graph([b"1"], [1.0], timestamp=100)]
        ),
        dataset_dir,
    )

    with self.assertRaisesRegex(ValueError, "has timestamp 150"):
      graph_snapshots.write_graph_snapshots(snapshots, dataset_dir)

    # The snapshot that was not replaced is kept.
    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first"])

  def test_write_graph_snapshots_with_invalid_snapshot_id_raises(self):
    root = self.create_tempdir().full_path
    dataset_dir = os.path.join(root, "dataset")
    for snapshot_id in ("", ".", "..", "../outside", "a/b", "a\\b", "/abs"):
      with self.subTest(snapshot_id=snapshot_id):
        snapshots = data_graph_snapshots.GraphSnapshots(
            timestamps=np.array([100], dtype=np.int64),
            snapshot_ids=[snapshot_id],
            schema=_create_schema(),
            graphs=[_create_graph([b"1"], [1.0], timestamp=100)],
        )
        with self.assertRaisesRegex(ValueError, "name of a directory"):
          graph_snapshots.write_graph_snapshots(snapshots, dataset_dir)
        # Nothing is written.
        self.assertEqual(os.listdir(root), [])

  def test_write_graph_snapshots_replaces_the_written_snapshots(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots([
            _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
            _create_graph([b"1"], [3.0], timestamp=200),
        ]),
        dataset_dir,
    )
    graphs = _RecordingGraphs([
        _create_graph([b"1"], [4.0], timestamp=100),
        _create_graph([b"1"], [5.0], timestamp=200),
    ])

    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir
    )

    self.assertEqual(graphs.accessed_indices, [0, 1])
    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])
    test_util.assert_are_equal(
        self,
        loaded.graphs[0].node_sets["n1"].features["f1"],
        np.array([4.0], dtype=np.float32),
    )
    test_util.assert_are_equal(
        self,
        loaded.graphs[1].node_sets["n1"].features["f1"],
        np.array([5.0], dtype=np.float32),
    )

  def test_write_graph_snapshots_adds_snapshots_to_a_dataset(self):
    root_dir = self.create_tempdir().full_path
    for resume in (False, True):
      with self.subTest(resume=resume):
        dataset_dir = os.path.join(root_dir, str(resume))
        graph_snapshots.write_graph_snapshots(
            _create_two_snapshots([
                _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
                _create_graph([b"1"], [3.0], timestamp=200),
            ]),
            dataset_dir,
        )

        # Only the new snapshot is given. It is not the last one in time.
        graph_snapshots.write_graph_snapshots(
            data_graph_snapshots.GraphSnapshots(
                timestamps=np.array([150], dtype=np.int64),
                snapshot_ids=["added"],
                schema=_create_schema(),
                graphs=[_create_graph([b"7"], [7.0], timestamp=150)],
            ),
            dataset_dir,
            resume=resume,
        )

        loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
        self.assertEqual(
            list(loaded.snapshot_ids), ["first", "added", "second"]
        )
        test_util.assert_are_equal(
            self, loaded.timestamps, np.array([100, 150, 200], dtype=np.int64)
        )
        for graph, expected_f1 in zip(
            loaded.graphs, ([1.0, 2.0], [7.0], [3.0])
        ):
          test_util.assert_are_equal(
              self,
              graph.node_sets["n1"].features["f1"],
              np.array(expected_f1, dtype=np.float32),
          )

  def test_write_graph_snapshots_replaces_the_snapshots_it_reads(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots([
            _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
            _create_graph([b"1"], [3.0], timestamp=200),
        ]),
        dataset_dir,
    )
    lazy = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)

    # Each graph is read from the snapshot directory that it replaces.
    graph_snapshots.write_graph_snapshots(lazy, dataset_dir)

    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])
    test_util.assert_are_equal(
        self,
        loaded.graphs[0].node_sets["n1"].features["f1"],
        np.array([1.0, 2.0], dtype=np.float32),
    )

  def test_write_graph_snapshots_interrupted_before_the_schema(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graphs = [
        _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
        _create_graph([b"1"], [3.0], timestamp=200),
    ]
    with mock.patch.object(
        graph_snapshots.filesystem,
        "replace",
        autospec=True,
        side_effect=RuntimeError("interrupted"),
    ):
      with self.assertRaisesRegex(RuntimeError, "interrupted"):
        graph_snapshots.write_graph_snapshots(
            _create_two_snapshots(graphs), dataset_dir
        )
    # The schema file only appears when the temporary file is renamed.
    self.assertFalse(
        filesystem.exists(
            os.path.join(dataset_dir, graph_constants.FILENAME_SCHEMA)
        )
    )

    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir, resume=True
    )

    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])

  def test_write_graph_snapshots_resume_writes_a_new_dataset(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graphs = _RecordingGraphs([
        _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
        _create_graph([b"1"], [3.0], timestamp=200),
    ])

    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir, resume=True
    )

    self.assertEqual(graphs.accessed_indices, [0, 1])
    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])

  def test_write_graph_snapshots_resume_skips_the_written_snapshots(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    first = _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100)
    second = _create_graph([b"1"], [3.0], timestamp=200)
    graph_snapshots.write_graph_snapshots(
        data_graph_snapshots.GraphSnapshots(
            timestamps=np.array([100], dtype=np.int64),
            snapshot_ids=["first"],
            schema=_create_schema(),
            graphs=[first],
        ),
        dataset_dir,
    )
    graphs = _RecordingGraphs([first, second])

    with mock.patch.object(
        graph_in_memory, "write_graph", wraps=graph_in_memory.write_graph
    ) as write_graph:
      graph_snapshots.write_graph_snapshots(
          _create_two_snapshots(graphs), dataset_dir, resume=True
      )

    # The graph of the snapshot that is already written is not accessed.
    self.assertEqual(graphs.accessed_indices, [1])
    self.assertEqual(write_graph.call_count, 1)
    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])
    test_util.assert_are_equal(
        self,
        loaded.graphs[0].node_sets["n1"].features["f1"],
        np.array([1.0, 2.0], dtype=np.float32),
    )
    test_util.assert_are_equal(
        self,
        loaded.graphs[1].node_sets["n1"].features["f1"],
        np.array([3.0], dtype=np.float32),
    )

  def test_write_graph_snapshots_resume_writes_interrupted_snapshot_again(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    first = _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100)
    second = _create_graph([b"1"], [3.0], timestamp=200)
    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots([first, second]), dataset_dir
    )
    # An interrupted writing leaves a snapshot directory without metadata file,
    # that holds a part of the files of the graph.
    second_dir = os.path.join(
        dataset_dir, graph_constants.DIRNAME_SNAPSHOTS, "second"
    )
    os.remove(os.path.join(second_dir, graph_constants.FILENAME_METADATA))
    leftover_path = os.path.join(second_dir, "leftover")
    with filesystem.open_write(leftover_path) as f:
      f.write("")
    with self.assertRaisesRegex(ValueError, "missing metadata.json"):
      graph_snapshots.read_graph_snapshots(dataset_dir)
    with self.assertRaisesRegex(ValueError, "errors found"):
      graph_snapshots.read_graph_snapshots(dataset_dir, validate=True)
    graphs = _RecordingGraphs([first, second])

    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir, resume=True
    )

    self.assertEqual(graphs.accessed_indices, [1])
    self.assertFalse(filesystem.exists(leftover_path))
    loaded = graph_snapshots.read_graph_snapshots(dataset_dir)
    self.assertEqual(list(loaded.snapshot_ids), ["first", "second"])
    test_util.assert_are_equal(
        self,
        loaded.graphs[1].node_sets["n1"].features["f1"],
        np.array([3.0], dtype=np.float32),
    )

  def test_write_graph_snapshots_to_a_dataset_of_another_schema_raises(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graphs = [
        _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
        _create_graph([b"1"], [3.0], timestamp=200),
    ]
    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir
    )
    other_schema = _create_schema()
    other_schema.node_sets["n1"].features["f2"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.FLOAT_32,
        semantic=schema_lib.FeatureSemantic.NUMERICAL,
    )

    for resume in (False, True):
      with self.subTest(resume=resume):
        with self.assertRaisesRegex(ValueError, "Its schema is not the schema"):
          graph_snapshots.write_graph_snapshots(
              dataclasses.replace(
                  _create_two_snapshots(graphs), schema=other_schema
              ),
              dataset_dir,
              resume=resume,
          )

    # The dataset is not modified.
    test_util.assert_are_equal(
        self,
        graph_snapshots.read_graph_snapshots(dataset_dir).schema,
        _create_schema(),
    )

  def test_write_graph_snapshots_resume_with_another_timestamp_raises(self):
    dataset_dir = os.path.join(self.create_tempdir().full_path, "dataset")
    graphs = [
        _create_graph([b"1", b"2"], [1.0, 2.0], timestamp=100),
        _create_graph([b"1"], [3.0], timestamp=200),
    ]
    graph_snapshots.write_graph_snapshots(
        _create_two_snapshots(graphs), dataset_dir
    )

    with self.assertRaisesRegex(
        ValueError, "'second' has timestamp 200, but .* is 250"
    ):
      graph_snapshots.write_graph_snapshots(
          dataclasses.replace(
              _create_two_snapshots(graphs),
              timestamps=np.array([100, 250], dtype=np.int64),
          ),
          dataset_dir,
          resume=True,
      )

  def test_read_graph_snapshots_single_pass_metadata_read(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    with (
        mock.patch.object(
            graph_snapshots.snapshots_validate_lib,
            "validate_snapshots",
            wraps=graph_snapshots.snapshots_validate_lib.validate_snapshots,
        ) as validate_mock,
        mock.patch.object(
            filesystem, "open_read", wraps=filesystem.open_read
        ) as open_read,
    ):
      snapshots = graph_snapshots.read_graph_snapshots(dataset_dir, lazy=True)

    self.assertEqual(validate_mock.call_count, 0)
    self.assertLen(snapshots, 3)
    snapshot_meta_reads = [
        call.args[0]
        for call in open_read.call_args_list
        if call.args[0].endswith(graph_constants.FILENAME_METADATA)
        and graph_constants.DIRNAME_SNAPSHOTS in call.args[0]
    ]
    # Each snapshot metadata.json is read once, not twice.
    self.assertLen(snapshot_meta_reads, 3)

  def test_read_graph_snapshots_regular_file_in_snapshots_dir_raises(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)
    with filesystem.open_write(
        os.path.join(dataset_dir, graph_constants.DIRNAME_SNAPSHOTS, "README")
    ) as f:
      f.write("")

    with self.assertRaisesRegex(
        ValueError, "Snapshot 'README' missing metadata.json"
    ):
      graph_snapshots.read_graph_snapshots(dataset_dir)
    with self.assertRaisesRegex(ValueError, "errors found"):
      graph_snapshots.read_graph_snapshots(dataset_dir, validate=True)

  def test_read_graph_snapshots_as_temporal_graph(self):
    dataset_dir = self.create_tempdir().full_path
    self._create_sample_dataset(dataset_dir)

    graph, schema = graph_snapshots.read_graph_snapshots_as_temporal_graph(
        dataset_dir
    )

    # The wrapper must be exactly equivalent to the explicit two-step.
    snapshots = graph_snapshots.read_graph_snapshots(dataset_dir)
    expected_graph, expected_schema = combine_lib.combine_graph_snapshots(
        snapshots
    )
    test_util.assert_are_equal(self, graph, expected_graph)
    test_util.assert_are_equal(self, schema, expected_schema)

    # Nodes b"1", b"2", b"3" are merged across the three snapshots.
    self.assertEqual(graph.node_sets["n1"].num_nodes, 3)
    self.assertIn("creation_time", schema.node_sets["n1"].features)


if __name__ == "__main__":
  absltest.main()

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

"""IO functions to read and write a DGF Graph Snapshots dataset."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import functools
import os
from typing import TypeVar, overload

from dgf.src.analyse import schema as analyse_schema
from dgf.src.data import gf_metadata as gf_metadata_lib
from dgf.src.data import graph_snapshots as graph_snapshots_lib
from dgf.src.data import graph_snapshots_metadata as snapshots_metadata_lib
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import graph_constants
from dgf.src.io import graph_in_memory
from dgf.src.io import graph_snapshots_metadata as io_snapshots_metadata
from dgf.src.io import schema as io_schema
from dgf.src.transform import combine_graph_snapshots as combine_lib
from dgf.src.transform import schema as transform_schema
from dgf.src.util import filesystem
from dgf.src.util import log
from dgf.src.validate import graph_snapshots as snapshots_validate_lib
import numpy as np

_DEFAULT_NUM_WORKERS = 32

# Version of the Graph Snapshots format written by `write_graph_snapshots`.
_GRAPH_SNAPSHOTS_VERSION = 0

_T = TypeVar("_T")
_R = TypeVar("_R")


def _parallel_map(
    fn: Callable[[_T], _R], items: Sequence[_T], num_workers: int
) -> list[_R]:
  """Applies `fn` to each item on a thread pool, preserving the input order."""
  if not items:
    return []
  max_workers = max(1, min(num_workers, len(items)))
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=max_workers
  ) as executor:
    return list(executor.map(fn, items))


def _read_snapshot_metadata(
    snapshot_path: str,
) -> gf_metadata_lib.GFGraphMetadata:
  """Reads the metadata of a single snapshot."""
  meta_path = os.path.join(snapshot_path, graph_constants.FILENAME_METADATA)
  with filesystem.open_read(meta_path) as f:
    # pyrefly: ignore[missing-attribute]
    meta = gf_metadata_lib.GFGraphMetadata.from_json(f.read())
  assert meta.timestamp is not None
  return meta


@dataclasses.dataclass(frozen=True)
class _SnapshotOnDisk:
  """A snapshot of a dataset on disk.

  Attributes:
    timestamp: Timestamp of the snapshot.
    snapshot_id: Name of the snapshot directory, after the name of its dataset
      when several datasets are read.
    path: Path of the snapshot directory.
    metadata: Metadata of the graph of the snapshot.
  """

  timestamp: int
  snapshot_id: str
  path: str
  metadata: gf_metadata_lib.GFGraphMetadata


def _discover_snapshot(
    snapshot_path: str, snapshot_id_prefix: str
) -> _SnapshotOnDisk:
  """Reads the metadata of the snapshot in a directory."""
  snapshot_id = snapshot_id_prefix + os.path.basename(snapshot_path)
  meta_path = os.path.join(snapshot_path, graph_constants.FILENAME_METADATA)
  missing_metadata_error = ValueError(
      f"Snapshot {snapshot_id!r} missing metadata.json at {meta_path}"
  )
  # On GCS, reading a missing file is retried several times: Check it first.
  if filesystem.is_gcs_path(snapshot_path) and not filesystem.exists(meta_path):
    raise missing_metadata_error
  try:
    meta = _read_snapshot_metadata(snapshot_path)
    assert meta.timestamp is not None
    return _SnapshotOnDisk(
        timestamp=meta.timestamp,
        snapshot_id=snapshot_id,
        path=snapshot_path,
        metadata=meta,
    )
  except OSError:
    if not filesystem.exists(meta_path):
      raise missing_metadata_error from None
    raise


def _discover_snapshots(
    dataset_path: str, snapshot_id_prefix: str, num_workers: int
) -> list[_SnapshotOnDisk]:
  """Lists the snapshots of a dataset, whose timestamps are all different."""
  snapshots_dir = os.path.join(dataset_path, graph_constants.DIRNAME_SNAPSHOTS)
  if not filesystem.exists(snapshots_dir):
    raise ValueError(f"Snapshots directory missing at {snapshots_dir}")
  # Each entry of the snapshots directory is a snapshot.
  snapshot_paths = sorted(filesystem.glob(os.path.join(snapshots_dir, "*")))
  snapshots = _parallel_map(
      functools.partial(
          _discover_snapshot, snapshot_id_prefix=snapshot_id_prefix
      ),
      snapshot_paths,
      num_workers,
  )
  if not snapshots:
    raise ValueError(f"No snapshot directories found in {snapshots_dir}")
  snapshot_by_timestamp: dict[int, _SnapshotOnDisk] = {}
  for snapshot in snapshots:
    other = snapshot_by_timestamp.setdefault(snapshot.timestamp, snapshot)
    if other is not snapshot:
      # Two snapshots of a dataset are states of the same graph at two times.
      raise ValueError(
          f"The snapshots {other.snapshot_id!r} and {snapshot.snapshot_id!r}"
          f" of {dataset_path} have the same timestamp {snapshot.timestamp}."
      )
  return snapshots


def _read_dataset_schema(dataset_path: str) -> schema_lib.GraphSchema:
  """Reads the schema of a dataset."""
  schema_path = os.path.join(dataset_path, graph_constants.FILENAME_SCHEMA)
  if not filesystem.exists(schema_path):
    raise ValueError(f"Root schema.json missing at {schema_path}")
  return io_schema.read_schema(schema_path)


def _read_snapshot_graph(
    snapshot: _SnapshotOnDisk, schema: schema_lib.GraphSchema
) -> in_memory_graph_lib.InMemoryGraph:
  """Reads the in-memory graph of a single snapshot."""
  return graph_in_memory.read_graph(
      snapshot.path,
      override_schema=schema,
      override_metadata=snapshot.metadata,
      verbose=False,
  )[0]


class _SnapshotGraphsOnDisk(Sequence[in_memory_graph_lib.InMemoryGraph]):
  """The graphs of snapshots on disk, read from disk when accessed.

  A graph is read each time it is accessed and it is not kept: Only the graphs
  held by the caller are in memory. A slice of the graphs does not read them.
  """

  def __init__(
      self, snapshots: Sequence[_SnapshotOnDisk], schema: schema_lib.GraphSchema
  ):
    self._snapshots = snapshots
    self._schema = schema

  def __len__(self) -> int:
    return len(self._snapshots)

  @overload
  def __getitem__(self, index: int) -> in_memory_graph_lib.InMemoryGraph:
    ...

  @overload
  def __getitem__(self, index: slice) -> _SnapshotGraphsOnDisk:
    ...

  def __getitem__(self, index):
    if isinstance(index, slice):
      return _SnapshotGraphsOnDisk(self._snapshots[index], self._schema)
    return _read_snapshot_graph(self._snapshots[index], self._schema)


def read_graph_snapshots(
    path: str,
    verbose: bool = False,
    num_workers: int = _DEFAULT_NUM_WORKERS,
    lazy: bool = False,
    validate: bool = False,
    schema_filter: schema_lib.GraphSchemaFilter | None = None,
    multi: Sequence[str] | None = None,
) -> graph_snapshots_lib.GraphSnapshots:
  """Reads a DGF Graph Snapshots dataset from disk.

  A Graph Snapshots dataset is a directory of independent graphs, each one
  capturing the state of the same graph at a different point in time. The
  snapshots are returned sorted by increasing timestamp.

  By default, all the snapshot graphs are loaded into memory. With lazy=True,
  only the schema and the timestamps are read: each graph is read from disk
  when it is accessed, e.g. with snapshots.graphs[i], and it is not kept. Use
  it for snapshots that do not fit in memory together.

  Use dgf.transform.combine_graph_snapshots to convert the snapshots into a
  single Temporal Graph.

  Usage example:

  ```python
  dgf.validate.validate_snapshots("/path/to/snapshot_dataset")

  snapshots = dgf.io.read_graph_snapshots("/path/to/snapshot_dataset")
  graph, schema = dgf.transform.combine_graph_snapshots(snapshots)

  # One snapshot in memory at a time.
  snapshots = dgf.io.read_graph_snapshots(
      "/path/to/snapshot_dataset", lazy=True
  )
  for timestamp, graph in zip(snapshots.timestamps, snapshots.graphs):
    ...

  # Only reads the features that are used, which is faster.
  snapshots = dgf.io.read_graph_snapshots(
      "/path/to/snapshot_dataset",
      lazy=True,
      schema_filter=dgf.data.GraphSchemaFilter(
          feature_fn=lambda name, feature_schema: name != "description"
      ),
  )

  # The datasets /path/to/datasets/a and /path/to/datasets/b as a single one.
  snapshots = dgf.io.read_graph_snapshots(
      "/path/to/datasets", multi=["a", "b"], lazy=True
  )
  ```

  Args:
    path: Path to the dataset directory containing 'schema.json' and a
      'snapshots/' sub-directory. If multi is set, path to the directory of the
      datasets.
    verbose: If True, print progress information.
    num_workers: Number of threads used to read the snapshots.
    lazy: If True, the graphs are not loaded: each one is read from disk each
      time it is accessed.
    validate: If True, validates the dataset layout before returning. Set to
      False for a faster loading.
    schema_filter: Optional filter of the schema of the dataset. Only the
      matching nodesets, edgesets and features are read, and they are the schema
      of the returned snapshots. The primary ID feature of each nodeset should
      be kept.
    multi: Names of the sub-directories of path that are each a dataset. The
      datasets should have the same schema. Their snapshots are returned
      together, with ids of the form <dataset name>/<snapshot directory>. If
      None, path is a single dataset.

  Returns:
    The graph snapshots, sorted by increasing timestamp.
  """
  if multi is None:
    # A single dataset: Its snapshot ids are the names of its snapshot
    # directories.
    dataset_paths = [path]
    snapshot_id_prefixes = [""]
  else:
    # Several datasets: The snapshot ids start with the name of the dataset.
    if isinstance(multi, str) or not multi or len(set(multi)) != len(multi):
      raise ValueError(
          "multi should be a non-empty list of different dataset names. Got"
          f" {multi!r}."
      )
    # The datasets are sub-directories of path, each one read once.
    for name in multi:
      _check_directory_name(name, "A dataset name")
    dataset_paths = [os.path.join(path, name) for name in multi]
    snapshot_id_prefixes = [f"{name}/" for name in multi]

  if verbose:
    log.info("Reading the schema of %s", dataset_paths[0])
  schema = _read_dataset_schema(dataset_paths[0])
  for dataset_path in dataset_paths[1:]:
    if _read_dataset_schema(dataset_path) != schema:
      raise ValueError(
          f"The schema of {dataset_path} is not the schema of"
          f" {dataset_paths[0]}: Datasets read together should have the same"
          " schema."
      )
  if schema_filter is not None:
    schema = transform_schema.filter_schema(schema, schema_filter)
  # Reading a graph fixes its schema in place: The schema is fixed before it is
  # shared by the snapshots, whose graphs can be read in parallel.
  analyse_schema.fix_schema(schema)

  snapshots: list[_SnapshotOnDisk] = []
  for dataset_path, snapshot_id_prefix in zip(
      dataset_paths, snapshot_id_prefixes, strict=True
  ):
    if validate:
      if verbose:
        log.info("Validating the layout of %s", dataset_path)
      snapshots_validate_lib.validate_snapshots(
          dataset_path, validate_contents=False
      )
    if verbose:
      log.info("Discovering snapshots in %s", dataset_path)
    snapshots.extend(
        _discover_snapshots(dataset_path, snapshot_id_prefix, num_workers)
    )
  snapshots.sort(
      key=lambda snapshot: (snapshot.timestamp, snapshot.snapshot_id)
  )
  timestamps = np.array([s.timestamp for s in snapshots], dtype=np.int64)
  if verbose:
    log.info(
        "Discovered %d snapshot(s) with timestamps: %s",
        len(snapshots),
        timestamps,
    )

  if lazy:
    graphs = _SnapshotGraphsOnDisk(snapshots, schema)
  else:
    if verbose:
      log.info("Loading %d snapshot graphs...", len(snapshots))
    graphs = _parallel_map(
        lambda snapshot: _read_snapshot_graph(snapshot, schema),
        snapshots,
        num_workers,
    )
    if verbose:
      log.info("Loaded %d snapshot graphs.", len(graphs))

  return graph_snapshots_lib.GraphSnapshots(
      timestamps=timestamps,
      snapshot_ids=[snapshot.snapshot_id for snapshot in snapshots],
      schema=schema,
      graphs=graphs,
  )


def _check_directory_name(name: str, description: str) -> None:
  """Raises a ValueError if name is not the name of a single directory."""
  if (
      not name
      or name in (".", "..")
      or "/" in name
      or "\\" in name
      or os.path.basename(name) != name
  ):
    raise ValueError(
        f"{description} should be the name of a directory, without path"
        f" separators. Got {name!r}."
    )


def write_graph_snapshots(
    snapshots: graph_snapshots_lib.GraphSnapshots,
    path: str,
    verbose: bool = False,
    *,
    resume: bool = False,
) -> None:
  """Writes graph snapshots to disk as a DGF Graph Snapshots dataset.

  The graphs are read from `snapshots.graphs` and written one at a time, such
  that snapshots that do not fit in memory together can be written from a
  sequence that creates each graph when it is accessed.

  If the dataset exists, the snapshots are added to it: The snapshots of the
  dataset that are not in `snapshots` are kept. The timestamps of the snapshots
  of a dataset should be different: `read_graph_snapshots` fails on a dataset
  with two snapshots of the same timestamp.

  The metadata file of a snapshot is written last. If the writing is
  interrupted, the dataset has a snapshot directory without metadata file, and
  `read_graph_snapshots` fails on it. Call this function again with
  `resume=True` to write the missing snapshots.

  Usage example:

  ```python
  snapshots = dgf.data.GraphSnapshots(
      timestamps=np.array([100, 200], dtype=np.int64),
      snapshot_ids=["first", "second"],
      schema=schema,
      graphs=[first_graph, second_graph],
  )
  dgf.io.write_graph_snapshots(snapshots, "/path/to/snapshot_dataset")

  # Adds a snapshot to the dataset.
  new_snapshots = dgf.data.GraphSnapshots(
      timestamps=np.array([300], dtype=np.int64),
      snapshot_ids=["third"],
      schema=schema,
      graphs=[third_graph],
  )
  dgf.io.write_graph_snapshots(new_snapshots, "/path/to/snapshot_dataset")

  snapshots = dgf.io.read_graph_snapshots("/path/to/snapshot_dataset")
  ```

  Args:
    snapshots: The graph snapshots. The timestamp of a graph, if it has one,
      should be the timestamp of its snapshot.
    path: Path to the dataset directory to create, or to the dataset to add the
      snapshots to. An existing dataset should have the schema of `snapshots`.
    verbose: If True, print progress information.
    resume: If True, the snapshots that are already in the dataset are not
      written again, and their graphs are not read from `snapshots.graphs`. A
      snapshot whose writing was interrupted is written again. If False, all the
      snapshots are written, and replace the ones of the dataset with the same
      id.

  Raises:
    ValueError: If a snapshot id is not a valid directory name, if the
      timestamp of a graph is not the timestamp of its snapshot, or if the
      dataset exists and has another schema. With `resume=True`, also if a
      snapshot that is already in the dataset has another timestamp.
  """
  # The snapshot ids are directory names: They are checked before anything is
  # written, so that a dataset is never written outside of `path`.
  for snapshot_id in snapshots.snapshot_ids:
    _check_directory_name(snapshot_id, "A snapshot id")
  if len(np.unique(snapshots.timestamps)) != len(snapshots):
    raise ValueError(
        "Cannot write snapshots with the same timestamp in a dataset: The"
        " snapshots of a dataset are the states of the same graph at different"
        " times."
    )
  schema_path = os.path.join(path, graph_constants.FILENAME_SCHEMA)
  if filesystem.exists(schema_path):
    # The dataset exists: The snapshots are added to it. The schema of the
    # dataset was converted to JSON and back.
    schema_json = snapshots.schema.to_json()  # pyrefly: ignore[missing-attribute]
    if io_schema.read_schema(schema_path) != (
        schema_lib.GraphSchema.from_json(schema_json)  # pyrefly: ignore[missing-attribute]
    ):
      raise ValueError(
          f"Cannot write the snapshots to the dataset {path}: Its schema is"
          " not the schema of `snapshots`."
      )
  else:
    # The schema is written last, to a temporary file that is then renamed: A
    # dataset with a schema file has its metadata, and its schema file is
    # complete.
    filesystem.makedirs(path)
    io_snapshots_metadata.write_metadata(
        snapshots_metadata_lib.GraphSnapshotsMetadata(
            format=snapshots_metadata_lib.GraphSnapshotsFormat.GRAPH_SNAPSHOTS,
            version=_GRAPH_SNAPSHOTS_VERSION,
        ),
        os.path.join(path, graph_constants.FILENAME_METADATA),
    )
    tmp_schema_path = f"{schema_path}.tmp"
    io_schema.write_schema(snapshots.schema, tmp_schema_path)
    filesystem.replace(tmp_schema_path, schema_path)
  for index, snapshot_id in enumerate(snapshots.snapshot_ids):
    timestamp = int(snapshots.timestamps[index])
    snapshot_path = os.path.join(
        path, graph_constants.DIRNAME_SNAPSHOTS, snapshot_id
    )
    if filesystem.exists(snapshot_path):
      # A snapshot directory with a metadata file was written completely.
      if resume and filesystem.exists(
          os.path.join(snapshot_path, graph_constants.FILENAME_METADATA)
      ):
        written_timestamp = _read_snapshot_metadata(snapshot_path).timestamp
        if written_timestamp != timestamp:
          raise ValueError(
              f"Cannot resume the writing of the dataset {path}: Its snapshot"
              f" {snapshot_id!r} has timestamp {written_timestamp}, but the"
              f" timestamp of the snapshot is {timestamp}."
          )
        if verbose:
          log.info(
              "Snapshot %d / %d (%s) is already written",
              index + 1,
              len(snapshots),
              snapshot_id,
          )
        continue
    graph = snapshots.graphs[index]
    if graph.timestamp is not None and graph.timestamp != timestamp:
      raise ValueError(
          f"The graph of snapshot {snapshot_id!r} has timestamp"
          f" {graph.timestamp}, but the timestamp of the snapshot is"
          f" {timestamp}."
      )
    if filesystem.exists(snapshot_path):
      # The snapshot is replaced, or its writing was interrupted. Removing the
      # directory ensures that it never mixes the files of two writings. It is
      # removed after the graph is read, which can be from this directory.
      filesystem.rmtree(snapshot_path)
    if verbose:
      log.info(
          "Writing snapshot %d / %d (%s)",
          index + 1,
          len(snapshots),
          snapshot_id,
      )
    graph_in_memory.write_graph(
        dataclasses.replace(graph, timestamp=timestamp),
        snapshots.schema,
        path=snapshot_path,
        verbose=False,
    )


def read_graph_snapshots_as_temporal_graph(
    path: str,
    verbose: bool = False,
    num_workers: int = _DEFAULT_NUM_WORKERS,
) -> tuple[in_memory_graph_lib.InMemoryGraph, schema_lib.GraphSchema]:
  """Reads a DGF Graph Snapshots dataset and combines it into a Temporal Graph.

  Convenience wrapper that reads the snapshots with
  `dgf.io.read_graph_snapshots` and combines them with
  `dgf.transform.combine_graph_snapshots`. Call those two directly if you need
  to inspect or modify the snapshots in between.

  This function validates the dataset layout, but not the contents of the
  snapshot graphs. Call `dgf.validate.validate_snapshots` to also check the
  graphs against the schema.

  Usage example:

  ```python
  dgf.validate.validate_snapshots("/path/to/snapshot_dataset")

  graph, schema = dgf.io.read_graph_snapshots_as_temporal_graph(
      "/path/to/snapshot_dataset"
  )
  ```

  Args:
    path: Path to the dataset directory containing 'schema.json' and a
      'snapshots/' sub-directory.
    verbose: If True, print progress information.
    num_workers: Number of threads used to read the snapshots.

  Returns:
    A tuple (temporal_graph, temporal_schema) where temporal_graph is an
    InMemoryGraph and temporal_schema is a GraphSchema.
  """
  snapshots = read_graph_snapshots(
      path, verbose=verbose, num_workers=num_workers
  )
  return combine_lib.combine_graph_snapshots(snapshots, verbose=verbose)

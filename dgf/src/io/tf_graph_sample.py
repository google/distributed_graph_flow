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

"""Import TF GNN Graph Samples."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import enum
import itertools
import os
import typing
from typing import Any

from dgf.src.data import distributed_graph as distributed_graph_lib
from dgf.src.data import in_memory_graph
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import feature_format as feature_format_lib
from dgf.src.io import tf as io_tf_lib
from dgf.src.io import tf_graph_sample_ext
from dgf.src.transform import merge as merge_lib
from dgf.src.util import shard as shard_lib
from dgf.src.util import util
from dgf.src.util.weak_dep.weak_dep_apache_beam import PTransform, beam
from dgf.src.util.weak_dep.weak_dep_bagz import bag_io, bagz
from dgf.src.util.weak_dep.weak_dep_tensorflow import tf
import numpy as np

# Number of serialized graph samples parsed together by the C++ parser.
_CPP_BATCH_SIZE = 128
# Number of batches parsed in advance by the C++ parser.
_CPP_NUM_BATCHES_IN_FLIGHT = 16
_CPP_DEFAULT_MAX_NUM_THREADS = 8


class TFGraphSampleContainerType(enum.Enum):
  TF_RECORD = 1
  SSTABLE = 2
  BAGZ = 3
  RECORDIO = 4


def tfgnn_graph_to_graph(
    example: tf.train.Example,
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None = None,
    import_edge_ids: str | None = None,
) -> in_memory_graph.InMemoryGraph:
  """Converts a TF GNN Graph Sample to an InMemoryGraph."""
  feature_dict = {}
  for key, value in example.features.feature.items():
    if value.HasField("bytes_list"):
      feature_dict[key] = np.array(value.bytes_list.value)
    elif value.HasField("float_list"):
      feature_dict[key] = np.array(value.float_list.value)
    elif value.HasField("int64_list"):
      feature_dict[key] = np.array(value.int64_list.value)
  return graph_dict_to_graph(
      feature_dict, schema, import_node_ids, import_edge_ids
  )


def _check_at_most_one_ragged_dim(
    feature_key: str, shape: list[int | None]
) -> None:
  """Fails if the feature has more than one variable-length dimension.

  Nesting the arrays of objects that encode a ragged dimension would need a
  convention DGF does not define. The TensorFlow conversions use
  `tf.RaggedTensor` and have no such limit.

  Args:
    feature_key: The feature name, used in the error message.
    shape: The feature shape, excluding the item dimension.

  Raises:
    ValueError: If more than one dimension is variable-length.
  """
  num_ragged_dims = sum(1 for dim in shape if dim is None)
  if num_ragged_dims > 1:
    raise ValueError(
        f"The feature '{feature_key}' has {num_ragged_dims} variable-length"
        f" dimensions (shape {tuple(shape)}). The NumPy in-memory format"
        " supports at most one. Use the TensorFlow conversion"
        " (`serialized_tfgnn_graph_to_tf_graph` or"
        " `tfgnn_graph_dict_to_tf_graph`) for such a feature."
    )


def _split_ragged_dim(
    values: np.ndarray, row_lengths: np.ndarray
) -> np.ndarray:
  """Splits the outer-most dimension of `values` into rows.

  Args:
    values: An array (possibly an array of objects) of shape [total_rows, ...].
    row_lengths: The length of each of the returned rows. Sums to `total_rows`.

  Returns:
    An array of objects of length `len(row_lengths)`.
  """
  offsets = np.cumsum(row_lengths)
  if offsets.size and offsets[-1] != len(values):
    raise ValueError(
        f"The row lengths sum to {offsets[-1]} while the value contains"
        f" {len(values)} rows."
    )
  rows = np.split(values, offsets[:-1]) if offsets.size else []
  # Note: Make sure numpy does not merge the arrays.
  result = np.empty(len(rows), dtype=np.object_)
  result[:] = rows
  return result


def _group_static_dims(values: np.ndarray, dims: list[int]) -> np.ndarray:
  """Groups the outer-most dimension of `values` into the `dims` dimensions.

  For example, if `values` is of shape [12] and `dims` is [3], the result is of
  shape [4, 3].

  Args:
    values: An array (possibly an array of objects).
    dims: The static dimensions to extract from the outer-most dimension of
      `values`, from the outer-most to the inner-most one.

  Returns:
    The re-grouped array.
  """
  if not dims:
    return values
  if values.dtype == np.object_:
    # The values are ragged: group them without merging the sub-arrays.
    num_items = len(values) // int(np.prod(dims))
    result = np.empty([num_items] + list(dims), dtype=np.object_)
    result[:] = values.reshape([num_items] + list(dims))
    return result
  return values.reshape([-1] + list(dims))


def _tfgnn_feature_to_array(
    example: dict[str, np.ndarray],
    feature_key: str,
    feature_schema: schema_lib.FeatureSchema,
    num_items: int,
) -> np.ndarray:
  """Converts a TF GNN Graph Sample feature into a numpy array."""

  values = np.asarray(example[feature_key])
  target_dtype = feature_format_lib.FEATURE_FORMAT_TO_NP_DTYPE[
      feature_schema.format
  ]
  if values.dtype != target_dtype:
    values = values.astype(target_dtype)

  shape = list(feature_schema.shape) if feature_schema.shape else []
  if feature_schema.is_static_shape():
    static_shape = typing.cast(list[int], shape)
    return values.reshape([num_items] + static_shape)

  _check_at_most_one_ragged_dim(feature_key, shape)

  # Re-build the feature values, from the inner-most dimension to the outer-most
  # one. `pending_static_dims` contains the static dimensions that are not yet
  # applied on the accumulated `result`.
  result = values
  pending_static_dims: list[int] = []
  for dim_idx in range(len(shape), 0, -1):
    dim = shape[dim_idx - 1]
    if dim is None:
      result = _group_static_dims(result, pending_static_dims)
      pending_static_dims = []
      # Note: The 0-th dimension of a feature value is the item dimension.
      row_lengths = example[
          io_tf_lib.tfgnn_ragged_dim_key(feature_key, dim_idx)
      ]
      result = _split_ragged_dim(result, row_lengths)
    else:
      pending_static_dims.insert(0, dim)
  # Note: The remaining outer-most dimension is the item dimension.
  result = _group_static_dims(result, pending_static_dims)
  if len(result) != num_items:
    raise ValueError(
        f"The feature '{feature_key}' contains {len(result)} items while the"
        f" node/edge set contains {num_items} items."
    )
  return result


def graph_dict_to_graph(
    example: dict[str, np.ndarray],
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None = None,
    import_edge_ids: str | None = None,
) -> in_memory_graph.InMemoryGraph:
  """Converts a TF GNN Graph Sample Dict to an InMemoryGraph.

  This function is the NumPy equivalent of
  `dgf.convert.tfgnn_graph_dict_to_tf_graph` (which only uses TensorFlow
  operations, and can therefore be exported in a TF SavedModel).

  Args:
    example: A TF GNN Graph Sample Dict i.e. a dictionary of flat numpy arrays.
    schema: The schema of the graph.
    import_node_ids: If set, name of the node feature containing the node ids.
    import_edge_ids: If set, name of the edge feature containing the edge ids.

  Returns:
    An `InMemoryGraph`.
  """
  node_sets = {}
  edge_sets = {}

  for node_set_name, node_set in schema.node_sets.items():
    node_features = {}
    num_nodes = example[
        io_tf_lib.tfgnn_node_key(node_set_name, io_tf_lib.TFGNN_SIZE_KEY)
    ][0].item()
    for feature_name, feature_schema in node_set.features.items():
      node_features[feature_name] = _tfgnn_feature_to_array(
          example,
          io_tf_lib.tfgnn_node_key(node_set_name, feature_name),
          feature_schema,
          num_nodes,
      )
    if import_node_ids:
      node_features[import_node_ids] = example[
          io_tf_lib.tfgnn_node_key(node_set_name, import_node_ids)
      ]
    node_sets[node_set_name] = in_memory_graph.InMemoryNodeSet(
        features=node_features,
        num_nodes=num_nodes,
    )

  for edge_set_name, edge_set in schema.edge_sets.items():
    adjacency = np.array([
        example[
            io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_SOURCE_KEY)
        ],
        example[
            io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_TARGET_KEY)
        ],
    ])
    edge_features = {}
    num_edges = example[
        io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_SIZE_KEY)
    ][0].item()
    for feature_name, feature_schema in edge_set.features.items():
      edge_features[feature_name] = _tfgnn_feature_to_array(
          example,
          io_tf_lib.tfgnn_edge_key(edge_set_name, feature_name),
          feature_schema,
          num_edges,
      )
    if import_edge_ids:
      edge_features[import_edge_ids] = example[
          io_tf_lib.tfgnn_edge_key(edge_set_name, import_edge_ids)
      ]
    edge_sets[edge_set_name] = in_memory_graph.InMemoryEdgeSet(
        adjacency=adjacency, features=edge_features
    )

  return in_memory_graph.InMemoryGraph(node_sets=node_sets, edge_sets=edge_sets)


def graph_to_tfgnn_graph(
    graph: in_memory_graph.InMemoryGraph, schema: schema_lib.GraphSchema
) -> tf.train.Example:
  """Converts an InMemoryGraph to a TF GNN Graph Sample."""
  feature_dict = graph_to_tfgnn_graph_dict(graph, schema)

  example = tf.train.Example()
  for key, value in feature_dict.items():
    flat_values = value.flatten().tolist()
    if np.issubdtype(value.dtype, np.floating):
      example.features.feature[key].float_list.value.extend(flat_values)
    elif np.issubdtype(value.dtype, np.integer):
      example.features.feature[key].int64_list.value.extend(flat_values)
    elif value.dtype.kind == "S":
      example.features.feature[key].bytes_list.value.extend(flat_values)
    else:
      raise ValueError(f"Unsupported dtype: {value.dtype} for key {key}")
  return example


def _flatten_feature_value(value: Any, np_dtype: Any) -> np.ndarray:
  """Flattens a (possibly nested) feature value into a 1D `np_dtype` array."""
  array = np.asarray(value)
  if array.dtype == np.object_:
    # Note: The nested arrays are merged (which is only possible if the nested
    # values all have the same shape).
    array = np.asarray(array.tolist(), dtype=np_dtype)
  return np.ravel(array).astype(np_dtype, copy=False)


def _feature_to_tfgnn_values(
    feature_value: np.ndarray,
    feature_schema: schema_lib.FeatureSchema,
    feature_key: str,
) -> dict[str, np.ndarray]:
  """Converts a feature of an InMemoryGraph into TF GNN Graph Sample values.

  Args:
    feature_value: The feature values of shape [num_items, *shape].
    feature_schema: The schema of the feature.
    feature_key: The key of the feature in the TF GNN Graph Sample e.g.
      "nodes/n1.f1".

  Returns:
    A dictionary containing the flat feature values and, for variable-length
    features, the row lengths of each of the ragged dimensions.
  """
  np_dtype = feature_format_lib.FEATURE_FORMAT_TO_TFGNN_NP_DTYPE[
      feature_schema.format
  ]

  if feature_schema.is_static_shape():
    return {feature_key: _flatten_feature_value(feature_value, np_dtype)}

  if feature_value.dtype != np.object_:
    raise ValueError(
        f"The feature '{feature_key}' has a dynamic shape"
        f" {feature_schema.shape} but its values are not a numpy array of"
        f" dtype object. Found dtype: {feature_value.dtype}."
    )

  shape = list(feature_schema.shape or [])
  flat_values: list[np.ndarray] = []
  row_lengths: dict[int, list[int]] = {}

  def collect(rows: Any, dim_idx: int) -> None:
    """Collects the row lengths and flat values of the `dim_idx`-th dim."""
    # Note: The 0-th dimension of a feature value is the item dimension, so
    # `dim_idx` is in [1, len(shape)].
    dim = shape[dim_idx - 1]
    if dim is None:
      row_lengths.setdefault(dim_idx, []).extend(len(row) for row in rows)
    else:
      for row in rows:
        if len(row) != dim:
          raise ValueError(
              f"The dimension {dim_idx} of the feature '{feature_key}' is"
              f" expected to be of size {dim}, but a value of size"
              f" {len(row)} was found."
          )
    if all(sub_dim is not None for sub_dim in shape[dim_idx:]):
      # All the deeper dimensions are static: the rows can be flattened.
      for row in rows:
        flat_values.append(_flatten_feature_value(row, np_dtype))
      return
    collect([item for row in rows for item in row], dim_idx + 1)

  _check_at_most_one_ragged_dim(feature_key, shape)
  collect(feature_value, 1)

  result = {
      feature_key: (
          np.concatenate(flat_values, axis=0, dtype=np_dtype)
          if flat_values
          else np.array([], dtype=np_dtype)
      )
  }
  for dim_idx, lengths in row_lengths.items():
    result[io_tf_lib.tfgnn_ragged_dim_key(feature_key, dim_idx)] = np.array(
        lengths, dtype=np.int64
    )
  return result


def graph_to_tfgnn_graph_dict(
    graph: in_memory_graph.InMemoryGraph, schema: schema_lib.GraphSchema
) -> dict[str, np.ndarray]:
  """Converts an InMemoryGraph to a TF GNN Graph Sample Dict.

  The values are stored with the dtype used in a `tf.train.Example` proto (i.e.
  int64, float32 or bytes), and not with the dtype of the schema (e.g. int32,
  bool). Multi-dimensional features are flattened, and variable-length features
  are accompanied by the row lengths of each of their ragged dimensions.

  Args:
    graph: The graph to convert.
    schema: The schema of the graph.

  Returns:
    A TF GNN Graph Sample Dict i.e. a dictionary of flat numpy arrays.
  """
  feature_dict = {}
  for nodeset_name, nodeset_schema in schema.node_sets.items():
    node_set = graph.node_sets[nodeset_name]
    feature_dict[
        io_tf_lib.tfgnn_node_key(nodeset_name, io_tf_lib.TFGNN_SIZE_KEY)
    ] = np.array([node_set.num_nodes], dtype=np.int64)
    for feature_name, feature_schema in nodeset_schema.features.items():
      feature_dict.update(
          _feature_to_tfgnn_values(
              node_set.features[feature_name],
              feature_schema,
              io_tf_lib.tfgnn_node_key(nodeset_name, feature_name),
          )
      )

  for edge_set_name, edge_set_schema in schema.edge_sets.items():
    edge_set = graph.edge_sets[edge_set_name]
    feature_dict[
        io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_SIZE_KEY)
    ] = np.array([edge_set.adjacency.shape[1]], dtype=np.int64)
    feature_dict[
        io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_SOURCE_KEY)
    ] = np.asarray(edge_set.adjacency[0], dtype=np.int64)
    feature_dict[
        io_tf_lib.tfgnn_edge_key(edge_set_name, io_tf_lib.TFGNN_TARGET_KEY)
    ] = np.asarray(edge_set.adjacency[1], dtype=np.int64)
    for feature_name, feature_schema in edge_set_schema.features.items():
      feature_dict.update(
          _feature_to_tfgnn_values(
              edge_set.features[feature_name],
              feature_schema,
              io_tf_lib.tfgnn_edge_key(edge_set_name, feature_name),
          )
      )

  return feature_dict


def read_tfgnn_graphs_beam(
    pbegin: beam.Pipeline,
    path: str,
    schema: schema_lib.GraphSchema,
    *,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
    import_node_ids: str | None = None,
    import_edge_ids: str | None = None,
) -> distributed_graph_lib.PKeyedInMemoryGraph:
  """Read a collection of TF GNN Graphs.

  Usage example:

  ```python
  with beam.Pipeline() as p:
    schema = dgf.io.read_schema("/cns/../schema.json")
    graphs = dgf.io.beam.read_tfgnn_graphs(
        p,
        path="/cns/../data@.tfr",
        schema=schema)
  ```

  Args:
    pbegin: A beam pbegin.
    path: The path to the HGraph directory.
    schema: Schema.
    container_type: The type of container for the HGraph data.
    import_node_ids: Whether to import the ids of the nodes.
    import_edge_ids: Whether to import the ids of the edges. If a list, only
      import the ids of the specified edgeset names.

  Returns:
    A PCollection of keyyed in memory graphs.
  """
  return pbegin | f"Read {path}" >> ReadFromTFGraphSample(
      path=path,
      schema=schema,
      container_type=container_type,
      import_node_ids=import_node_ids,
      import_edge_ids=import_edge_ids,
  )


class ReadFromTFGraphSample(PTransform):
  """Read a collection of TF GNN Graphs."""

  def __init__(
      self,
      path: str,
      schema: schema_lib.GraphSchema,
      container_type: TFGraphSampleContainerType | str,
      import_node_ids: str | None,
      import_edge_ids: str | None,
  ):
    """Initializes the PTransform."""
    if isinstance(container_type, str):
      container_type = TFGraphSampleContainerType[container_type]
    self.path = shard_lib.shard_path_to_glob(path)
    self.container_type = container_type
    self.schema = schema
    self.import_node_ids = import_node_ids
    self.import_edge_ids = import_edge_ids

  def expand(
      self, pbegin: beam.pvalue.PBegin
  ) -> distributed_graph_lib.PKeyedInMemoryGraph:

    coder = beam.coders.ProtoCoder(tf.train.Example)
    if self.container_type == TFGraphSampleContainerType.TF_RECORD:
      keyed_tf_examples = (
          pbegin
          | f"Read TF Record {self.path}"
          >> beam.io.ReadFromTFRecord(
              self.path,
              coder=coder,
              compression_type=beam.io.filesystem.CompressionTypes.GZIP,
          )
          # Note: The examples are not keyyed.
          | "Add None Keys" >> beam.Map(lambda x: (None, x))
      )
    elif self.container_type == TFGraphSampleContainerType.BAGZ:

      keyed_tf_examples = (
          pbegin
          | f"Read Bagz {self.path}"
          >> bag_io.ReadFromBag(
              self.path,
              columns=(bag_io.Column(coder=coder),),
          )
          # Note: The examples are not keyyed.
          # TODO(gbm): Create a separate beam function / argument to extract a
          # key from one of the feature.
          | "Add None Keys" >> beam.Map(lambda x: (None, x))
      )
    else:
      raise ValueError(f"Unsupported container type: {self.container_type}")

    return keyed_tf_examples | "ToInMemoryGraph" >> beam.MapTuple(
        lambda key, example: distributed_graph_lib.KeyedInMemoryGraph(
            key,
            tfgnn_graph_to_graph(
                example,
                schema=self.schema,
                import_node_ids=self.import_node_ids,
                import_edge_ids=self.import_edge_ids,
            ),
        )
    )


def _feature_schemas(
    schema: schema_lib.GraphSchema,
) -> Iterator[schema_lib.FeatureSchema]:
  """Iterates over the feature schemas of all the node sets and edge sets."""
  for set_schema in itertools.chain(
      schema.node_sets.values(), schema.edge_sets.values()
  ):
    yield from set_schema.features.values()


def write_tfgnn_graphs_beam(
    graphs: distributed_graph_lib.PKeyedInMemoryGraph,
    path: str,
    schema: schema_lib.GraphSchema,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
) -> beam.PTransform:
  """Writes a collection of TF Graph Samples on disk.

  This function does not add a reshuffeling stage. Don't forget to add a
  reshuffle beam operation before the write if the data is unevenly
  distributed. If you are only doing a format conversion, or are only applying
  some 1:1 maps, reshuffeling is likely not benefitial.

  Args:
    graphs: A PCollection of `KeyedInMemoryGraph` to write.
    path: The sharded path to write the TF Graph Samples to. Supports sharding
      (e.g., "/path/to/data@10", "/path/to/data@*.sst").
    schema: The graph schema.
    container_type: The container format to use. Can be a
      `TFGraphSampleContainerType` enum or a string ("TF_RECORD", "SSTABLE",
      "BAGZ").
  """
  if isinstance(container_type, str):
    container_type = TFGraphSampleContainerType[container_type]

  # The C++ serializer only supports the features with a static shape and
  # whose values are stored as is in a TF GNN Graph Sample.
  use_cpp_serializer = all(
      feature_schema.is_static_shape()
      and feature_format_lib.FEATURE_FORMAT_TO_TFGNN_STORAGE_FORMAT[
          feature_schema.format
      ]
      == feature_schema.format
      for feature_schema in _feature_schemas(schema)
  )

  if use_cpp_serializer:
    coder = beam.coders.BytesCoder()
    tf_examples = graphs | "ToSerializedBytes" >> beam.MapTuple(
        lambda key, graph: (key, tf_graph_sample_ext.serialize_graph(graph))
    )
  else:
    coder = beam.coders.ProtoCoder(tf.train.Example)
    tf_examples = graphs | "ToTFExample" >> beam.MapTuple(
        lambda key, graph: (key, graph_to_tfgnn_graph(graph, schema=schema))
    )
  basepath, num_shards, extension = shard_lib.parse_sharded_filename(path)
  if container_type == TFGraphSampleContainerType.TF_RECORD:
    return (
        tf_examples
        | "Remove Keys" >> beam.Values()
        | f"Write TF Record {path}"
        >> beam.io.WriteToTFRecord(
            file_path_prefix=basepath,
            file_name_suffix=extension,
            num_shards=num_shards or 0,
            coder=coder,
            compression_type=beam.io.filesystem.CompressionTypes.GZIP,
        )
    )
  elif container_type == TFGraphSampleContainerType.BAGZ:

    return (
        tf_examples
        | "Remove Keys" >> beam.Values()
        | f"Write Bagz {path}"
        >> bag_io.WriteToBag(
            path,
            columns=(bag_io.Column(coder=coder),),
        )
    )
  else:
    raise ValueError(f"Unsupported container type: {container_type}")


def write_tfgnn_graphs(
    graphs: Generator[in_memory_graph.InMemoryGraph, None, None],
    path: str,
    *,
    schema: schema_lib.GraphSchema,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
    compression: str = "GZIP",
    num_shards: int = 10,
):
  """Writes a set of in-memory graphs to disk as TF Examples.

  The writing is done in process, which is different from
  "write_tfgnn_graphs" which runs with Beam.

  Usage example:

  ```python
  # A generator of in-memory-graphs
  def generator():
    for _ in range(10):
      # You can use the graph sampler here.
      yield dgf.data.InMemoryGraph(...)

  # Generates the in memory graphs and write them to disk.
  write_tfgnn_graphs(generator(),
  "/my/data@10")

  # The examples can then be reloaded
  for graph in read_tfgnn_graphs(
        "/my/data@10"):
    pass
  ```

  Note that TF Graph Samples are very slow to read/write. For temporary storage
  of `InMemoryGraph` batches, using pickle is significantly faster.

  Args:
    graphs: An iterator of `InMemoryGraph` to write.
    path: The sharded path to write the TF Graph Samples to. Support sharding.
    schema: The graph schema.
    container_type: Container format.
    compression: TFRecord compression level. Can be "ZLIB", "GZIP", or "" (no
      compression).
    num_shards: Number of shards if the "path" is a sharded path without defined
      number of shards e.g. data@*.rio.  Ignored for other container types.
  """

  if isinstance(container_type, str):
    container_type = TFGraphSampleContainerType[container_type]

  paths = shard_lib.expand_output_paths(path, num_shards=num_shards)

  if container_type == TFGraphSampleContainerType.TF_RECORD:
    writers = [
        tf.io.TFRecordWriter(
            p, options=tf.io.TFRecordOptions(compression_type=compression)
        )
        for p in paths
    ]
  elif container_type == TFGraphSampleContainerType.BAGZ:

    writers = [bagz.Writer(p) for p in paths]
  else:
    raise ValueError("Non supported container type")

  try:
    for i, graph in enumerate(graphs):
      example = graph_to_tfgnn_graph(graph, schema=schema)
      serialized_example = example.SerializeToString()
      writer_idx = i % len(writers)
      writers[writer_idx].write(serialized_example)
  finally:
    for writer in writers:
      writer.close()


def write_tfgnn_graphs_single_file(
    graphs: Generator[in_memory_graph.InMemoryGraph, None, None],
    path: str,
    schema: schema_lib.GraphSchema,
    *,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
    compression: str = "GZIP",
):
  """Writes a set of graphs to a single file on disk as TF Examples."""

  if isinstance(container_type, str):
    container_type = TFGraphSampleContainerType[container_type]

  if container_type == TFGraphSampleContainerType.TF_RECORD:
    writer = tf.io.TFRecordWriter(
        path, options=tf.io.TFRecordOptions(compression_type=compression)
    )
  elif container_type == TFGraphSampleContainerType.BAGZ:

    writer = bagz.Writer(path)
  else:
    raise ValueError("Non supported container type")

  try:
    for graph in graphs:
      example = graph_to_tfgnn_graph(graph, schema=schema)
      serialized_example = example.SerializeToString()
      writer.write(serialized_example)
  finally:
    writer.close()


# The parsing spec of a TF GNN Graph Sample is defined in `dgf.src.io.tf` (so
# that it can be used for model inference without depending on this module and
# its heavy dependencies e.g. beam).
schema_to_tfgnn_graph_parsing_spec = (
    io_tf_lib.schema_to_tfgnn_graph_parsing_spec
)


class ReadImplementation(enum.Enum):
  """Implementation used to parse the TF GNN Graph Samples.

  Attributes:
    AUTO: Selects the fastest available implementation.
    PYTHON: Parses the samples with `tf.io.parse_example` and converts the
      result into `InMemoryGraph`s with NumPy.
    CPP: Parses the samples directly into their final NumPy arrays with a
      multi-threaded C++ parser. Significantly faster than PYTHON, and returns
      exactly the same graphs.
  """

  AUTO = "auto"
  PYTHON = "python"
  CPP = "cpp"


def _check_imported_ids(
    set_schemas: (
        Mapping[str, schema_lib.NodeSchema]
        | Mapping[str, schema_lib.EdgeSchema]
    ),
    feature_name: str | None,
    set_type: str,
) -> None:
  """Checks that an imported id feature is defined in all the sets."""
  if feature_name is None:
    return
  for set_name, set_schema in set_schemas.items():
    if feature_name not in set_schema.features:
      raise ValueError(
          f"The {set_type} id feature {feature_name!r} is not defined in the"
          f" schema of the {set_type} set {set_name!r}. Available features:"
          f" {list(set_schema.features)}."
      )


def _serialized_tfgnn_graph_dataset(
    paths: Sequence[str],
    container_type: TFGraphSampleContainerType,
    compression: str,
    deterministic: bool,
) -> tf.data.Dataset:
  """Dataset of the serialized TF GNN Graph Samples in a set of files."""

  if container_type == TFGraphSampleContainerType.TF_RECORD:

    def read_file(path):
      # 16 MiB read buffer aggregates CNS/remote reads into larger, more
      # efficient network requests.
      return tf.data.TFRecordDataset(
          path, compression_type=compression, buffer_size=16 * 1024 * 1024
      )

  else:
    raise ValueError("Non supported container type")

  def read_file_with_prefetch(path):
    # Hides the latency of remote file systems (e.g. CNS, GCS) without
    # blocking the interleaving on the slowest file.
    return read_file(path).prefetch(64)

  # For sharded remote files, interleaving across multiple files in parallel
  # saturates the network pipe.
  cycle_length = min(len(paths), 16) if len(paths) > 1 else 1

  path_dataset = tf.data.Dataset.from_tensor_slices(list(paths))
  return path_dataset.interleave(
      read_file_with_prefetch,
      cycle_length=cycle_length,
      num_parallel_calls=tf.data.AUTOTUNE,
      deterministic=deterministic,
  )


def _parse_tfgnn_graphs_python(
    dataset: tf.data.Dataset,
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None,
    import_edge_ids: str | None,
    deterministic: bool,
) -> Iterator[in_memory_graph.InMemoryGraph]:
  """Parses serialized TF GNN Graph Samples with TensorFlow and NumPy."""
  feature_spec = schema_to_tfgnn_graph_parsing_spec(schema)

  def parse_examples(x):
    x = tf.io.parse_example(x, feature_spec)
    x = {k: tf.sparse.to_dense(v) for k, v in x.items()}
    return x

  dataset = dataset.map(
      parse_examples,
      num_parallel_calls=tf.data.AUTOTUNE,
      deterministic=deterministic,
  )

  dataset = dataset.prefetch(tf.data.AUTOTUNE)
  for tf_dict in dataset:
    np_dict = {}
    for key, tf_value in tf_dict.items():
      np_value = tf_value.numpy()
      if np_value.dtype == object:
        np_value = np_value.astype(np.bytes_)
      np_dict[key] = np_value

    yield graph_dict_to_graph(
        np_dict,
        schema,
        import_node_ids=import_node_ids,
        import_edge_ids=import_edge_ids,
    )


def _build_ragged_feature(
    values: np.ndarray,
    row_lengths: list[np.ndarray],
    num_items: int,
    feature_key: str,
    feature_schema: schema_lib.FeatureSchema,
) -> np.ndarray:
  """Builds a variable-length feature from the output of the C++ parser.

  Args:
    values: The flat feature values, with the schema dtype.
    row_lengths: The row lengths of each variable-length dimension, from the
      outer-most to the inner-most dimension.
    num_items: The number of nodes or edges.
    feature_key: The key of the feature in the TF GNN Graph Sample.
    feature_schema: The schema of the feature.

  Returns:
    The feature value, as returned by the Python implementation.
  """
  # Delegates to the Python implementation to guarantee the same results.
  example = {feature_key: values}
  ragged_dim_idxs = [
      dim_idx + 1
      for dim_idx, dim in enumerate(feature_schema.shape or [])
      if dim is None
  ]
  for dim_idx, dim_row_lengths in zip(
      ragged_dim_idxs, row_lengths, strict=True
  ):
    example[io_tf_lib.tfgnn_ragged_dim_key(feature_key, dim_idx)] = (
        dim_row_lengths
    )
  return _tfgnn_feature_to_array(
      example, feature_key, feature_schema, num_items
  )


def _check_ragged_features(
    feature_sets: Iterable[tuple[str, Mapping[str, schema_lib.FeatureSchema]]],
    feature_key_fn: Callable[[str, str], str],
    import_ids: str | None,
) -> None:
  """Checks the variable-length features supported by the C++ parser."""
  for set_name, features in feature_sets:
    for feature_name, feature_schema in features.items():
      if feature_name != import_ids and feature_schema.shape:
        _check_at_most_one_ragged_dim(
            feature_key_fn(set_name, feature_name), list(feature_schema.shape)
        )


def create_tfgnn_graph_parser(
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None = None,
    import_edge_ids: str | None = None,
    num_threads: int = 0,
) -> Any:
  """Creates a C++ parser of serialized TF GNN Graph Samples.

  The parser converts serialized TF GNN Graph Samples (i.e. `tf.train.Example`
  protos) into `InMemoryGraph`s. It is equivalent to (but significantly faster
  than) `graph_dict_to_graph(tf.io.parse_example(...))`.

  Usage example:

  ```python
  parser = create_tfgnn_graph_parser(schema, num_threads=4)
  # Synchronous parsing.
  graphs = parser.parse([serialized_1, serialized_2])
  # Asynchronous parsing.
  future = parser.submit([serialized_1, serialized_2])
  graphs = future.result()
  ```

  Args:
    schema: The graph schema.
    import_node_ids: If set, name of the node feature containing the node ids.
    import_edge_ids: If set, name of the edge feature containing the edge ids.
    num_threads: Number of parsing threads. If 0, the parsing is done in the
      calling thread (with the GIL released).

  Returns:
    A `tf_graph_sample_ext.GraphSampleParser`.
  """
  _check_imported_ids(schema.node_sets, import_node_ids, "node")
  _check_imported_ids(schema.edge_sets, import_edge_ids, "edge")
  _check_ragged_features(
      ((name, s.features) for name, s in schema.node_sets.items()),
      io_tf_lib.tfgnn_node_key,
      import_node_ids,
  )
  _check_ragged_features(
      ((name, s.features) for name, s in schema.edge_sets.items()),
      io_tf_lib.tfgnn_edge_key,
      import_edge_ids,
  )
  return tf_graph_sample_ext.GraphSampleParser.create(
      schema=schema,
      import_node_ids=import_node_ids,
      import_edge_ids=import_edge_ids,
      build_ragged_feature=_build_ragged_feature,
      graph_cls=in_memory_graph.InMemoryGraph,
      node_set_cls=in_memory_graph.InMemoryNodeSet,
      edge_set_cls=in_memory_graph.InMemoryEdgeSet,
      num_threads=num_threads,
  )


def _cpp_num_threads(num_threads: int | None) -> int:
  """Gets the number of threads of the C++ parser."""
  if num_threads is None:
    return min(_CPP_DEFAULT_MAX_NUM_THREADS, os.cpu_count() or 1)
  return num_threads


def _parse_tfgnn_graphs_cpp(
    dataset: tf.data.Dataset,
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None,
    import_edge_ids: str | None,
    num_threads: int,
    preprocess_serialized_examples: (
        Callable[[Sequence[bytes]], Sequence[bytes]] | None
    ) = None,
) -> Iterator[in_memory_graph.InMemoryGraph]:
  """Parses serialized TF GNN Graph Samples with the C++ parser."""
  parser = create_tfgnn_graph_parser(
      schema,
      import_node_ids=import_node_ids,
      import_edge_ids=import_edge_ids,
      num_threads=num_threads,
  )
  dataset = dataset.batch(_CPP_BATCH_SIZE).prefetch(_CPP_NUM_BATCHES_IN_FLIGHT)
  raw_batches = (batch.numpy().tolist() for batch in dataset)
  if preprocess_serialized_examples is not None:
    raw_batches = map(preprocess_serialized_examples, raw_batches)
  # Batches are parsed in the background, a few batches ahead.
  futures = map(parser.submit, raw_batches)
  for future in util.lookahead_iterator(
      futures, _CPP_NUM_BATCHES_IN_FLIGHT - 1
  ):
    yield from future.result()


def read_tfgnn_graphs(
    path: str | Sequence[str],
    schema: schema_lib.GraphSchema,
    import_node_ids: str | None = None,
    import_edge_ids: str | None = None,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
    compression: str = "GZIP",
    *,
    implementation: ReadImplementation | str = ReadImplementation.AUTO,
    deterministic: bool = False,
    num_threads: int | None = None,
    preprocess_serialized_examples: (
        Callable[[Sequence[bytes]], Sequence[bytes]] | None
    ) = None,
) -> Generator[in_memory_graph.InMemoryGraph, None, None]:
  """Reads a set of in-memory graphs from disk stored as TF Examples.

  The reading is done in process, which is different from
  "ReadFromTFGraphSample" which runs with Beam. The files are read with
  TensorFlow (and therefore support all the TensorFlow file systems e.g.
  local, CNS, GCS), and the graph samples are parsed in parallel.

  Usage example:

  ```python
  # A generator of in-memory-graphs
  def generator():
    for _ in range(10):
      # You can use the graph sampler here.
      yield dgf.data.InMemoryGraph(...)

  # Generates the in memory graphs and write them to disk.
  write_tfgnn_graphs_from_in_memory_graphs_in_process(generator(),
  "/my/data@10")

  # Reads the graphs
  for graph in read_tfgnn_graphs(
        "/my/data@10"):
    pass
  ```

  Note that TF Graph Samples are very slow to read/write. For temporary storage
  of `InMemoryGraph` batches, using pickle is significantly faster.

  Args:
    path: The sharded path to read the TF Graph Samples from. Supports sharding.
    schema: TF GNN schema.
    import_node_ids: Whether to import the ids of the nodes.
    import_edge_ids: Whether to import the ids of the edges.
    container_type: Container format.
    compression: TFRecord compression level. Can be "ZLIB", "GZIP", or "" (no
      compression). Ignored for other container types.
    implementation: Implementation used to parse the graph samples. See
      `ReadImplementation`. All the implementations return the same graphs.
    deterministic: If True, the graphs are returned in a deterministic order
      (i.e. the files are interleaved in a round-robin fashion). If False, the
      graphs are returned as soon as they are available, which can be faster
      when the files are read from a remote file system with a variable latency.
    num_threads: Number of threads used by the C++ parser. If None, uses min(8,
      number of CPUs). Ignored by the Python implementation.
    preprocess_serialized_examples: Optional callable applied to each batch of
      serialized tf.train.Example bytes before parsing.

  Yields:
    The `InMemoryGraph`s.
  """

  if isinstance(container_type, str):
    container_type = TFGraphSampleContainerType[container_type]
  if isinstance(implementation, str):
    implementation = ReadImplementation(implementation)
  _check_imported_ids(schema.node_sets, import_node_ids, "node")
  _check_imported_ids(schema.edge_sets, import_edge_ids, "edge")

  paths = shard_lib.expand_input_paths(path)
  # TODO(gbm): Add an option to shuffle the files and the graph samples.
  dataset = _serialized_tfgnn_graph_dataset(
      paths, container_type, compression, deterministic
  )

  if implementation == ReadImplementation.PYTHON:
    if preprocess_serialized_examples is not None:

      def _preprocess_batch(batch_tensor):
        return tf.constant(
            list(preprocess_serialized_examples(batch_tensor.numpy().tolist())),
            dtype=tf.string,
        )

      dataset = (
          dataset.batch(_CPP_BATCH_SIZE)
          .map(
              lambda b: tf.ensure_shape(
                  tf.py_function(_preprocess_batch, [b], tf.string), [None]
              ),
              num_parallel_calls=tf.data.AUTOTUNE,
              deterministic=deterministic,
          )
          .unbatch()
      )
    yield from _parse_tfgnn_graphs_python(
        dataset, schema, import_node_ids, import_edge_ids, deterministic
    )
  elif implementation in (ReadImplementation.AUTO, ReadImplementation.CPP):
    yield from _parse_tfgnn_graphs_cpp(
        dataset,
        schema,
        import_node_ids,
        import_edge_ids,
        _cpp_num_threads(num_threads),
        preprocess_serialized_examples=preprocess_serialized_examples,
    )
  else:
    raise ValueError(f"Unsupported implementation: {implementation}")


def can_read_merged_tfgnn_graphs(schema: schema_lib.GraphSchema) -> bool:
  """Checks if read_merged_tfgnn_graphs supports the features of a schema."""
  return all(
      feature_schema.is_static_shape() and not feature_schema.is_timeseries
      for feature_schema in _feature_schemas(schema)
  )


def read_merged_tfgnn_graphs(
    path: str | Sequence[str],
    schema: schema_lib.GraphSchema,
    batch_size: int,
    padding: padding_lib.Padding | None = None,
    container_type: (
        TFGraphSampleContainerType | str
    ) = TFGraphSampleContainerType.TF_RECORD,
    compression: str = "GZIP",
    *,
    drop_remainder: bool = False,
    skip_overflow_padding_error: bool = False,
    split_overflow_padding_error: bool = False,
    on_skip_samples: Callable[[int], None] | None = None,
    deterministic: bool = False,
    num_threads: int | None = None,
    preprocess_serialized_examples: (
        Callable[[Sequence[bytes]], Sequence[bytes]] | None
    ) = None,
) -> Iterator[tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray]]]:
  """Reads TF Graph Samples from disk and merges them into batches.

  Returns the same batches as merging the graphs of read_tfgnn_graphs with
  dgf.transform.GraphMerger(schema, padding).merge_sub_batches, but much faster:
  The graph samples of several batches are parsed and merged in parallel in C++.

  Usage example:

  ```python
  for merged_graph, node_offsets in dgf.io.read_merged_tfgnn_graphs(
      "/my/data@10", schema, batch_size=256, padding=padding
  ):
    pass
  ```

  Only supports the schemas accepted by can_read_merged_tfgnn_graphs.

  Args:
    path: The sharded path to read the TF Graph Samples from.
    schema: Schema of the graph samples.
    batch_size: Number of graph samples in a batch.
    padding: Padding of the batches. If None, the batches are not padded.
    container_type: Container format.
    compression: TFRecord compression. See read_tfgnn_graphs.
    drop_remainder: Whether to drop the last batch if it has less than
      batch_size graph samples.
    skip_overflow_padding_error: See GraphMerger.merge_sub_batches.
    split_overflow_padding_error: See GraphMerger.merge_sub_batches.
    on_skip_samples: See GraphMerger.merge_sub_batches.
    deterministic: See read_tfgnn_graphs.
    num_threads: Number of parsing and merging threads. If None, uses min(8,
      number of CPUs).
    preprocess_serialized_examples: Optional callable applied to each batch of
      serialized tf.train.Example bytes before C++ parsing and merging. It is
      called from background threads, possibly on several batches at the same
      time, so it should be thread-safe. If it removes graph samples, the
      batch is smaller than batch_size (the batches are not refilled), and it
      is skipped if it is empty.

  Yields:
    The merged graph and the node offsets of each batch, as returned by
    GraphMerger.
  """
  if isinstance(container_type, str):
    container_type = TFGraphSampleContainerType[container_type]
  if not can_read_merged_tfgnn_graphs(schema):
    raise ValueError(
        "read_merged_tfgnn_graphs does not support variable-length or"
        " timeseries features."
    )
  merge_lib.validate_padding(schema, padding)
  padded_sizes = merge_lib.padded_sizes(schema, padding)
  num_threads = _cpp_num_threads(num_threads)
  merger = create_tfgnn_graph_parser(
      schema, num_threads=num_threads
  ).create_merger(padded_sizes.num_nodes, padded_sizes.num_edges)

  def merge_sub_batches(
      batch: Any,
  ) -> Iterator[tuple[in_memory_graph.InMemoryGraph, dict[str, np.ndarray]]]:
    """Merges the sub-batches of a decoded batch exceeding the padding."""
    for merged, _ in merge_lib.merge_range_sub_batches(
        lambda begin, end: merge_lib.merged_or_insufficient_padding_error(
            batch.merge(begin, end)
        ),
        0,
        len(batch),
        skip_overflow_padding_error=skip_overflow_padding_error,
        split_overflow_padding_error=split_overflow_padding_error,
        on_skip_samples=on_skip_samples,
    ):
      yield merged

  # Keeps the threads busy, with at most as many graph samples in memory as
  # _parse_tfgnn_graphs_cpp for the large batches.
  num_batches_in_flight = max(
      1, num_threads, _CPP_NUM_BATCHES_IN_FLIGHT * _CPP_BATCH_SIZE // batch_size
  )
  # TODO(gbm): Add an option to shuffle the files and the graph samples.
  dataset = (
      _serialized_tfgnn_graph_dataset(
          shard_lib.expand_input_paths(path),
          container_type,
          compression,
          deterministic,
      )
      .batch(batch_size, drop_remainder=drop_remainder)
      .prefetch(num_batches_in_flight)
  )
  def submit_batch(raw_batch):
    """Starts parsing and merging a batch. Returns None if it is empty."""
    examples = raw_batch.numpy().tolist()
    if preprocess_serialized_examples is not None:
      examples = preprocess_serialized_examples(examples)
    return merger.submit(examples) if examples else None

  def merged_batches(futures):
    for future in futures:
      if future is None:
        # preprocess_serialized_examples removed all the graph samples.
        continue
      merged, decoded_batch = future.result()
      if decoded_batch is None:
        yield merged
      else:
        yield from merge_sub_batches(decoded_batch)

  if preprocess_serialized_examples is None:
    futures = (submit_batch(batch) for batch in dataset)
    yield from merged_batches(
        util.lookahead_iterator(futures, num_batches_in_flight)
    )
    return

  # The preprocessing runs in two background threads, to overlap with the
  # parsing and with the consumer of the batches. The batches are yielded in the
  # order of the dataset, whatever the order in which the threads finish: The
  # output is the same as with a preprocessing in the calling thread.
  executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
  try:
    submitted = (executor.submit(submit_batch, batch) for batch in dataset)
    yield from merged_batches(
        future.result()
        for future in util.lookahead_iterator(submitted, num_batches_in_flight)
    )
  finally:
    executor.shutdown(wait=True, cancel_futures=True)


def graph_to_serialized_tfgnn_graph(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema | None = None,
) -> bytes:
  """Converts an InMemoryGraph into a serialized TF-GNN graph sample proto.

  This function is equivalent to, but significantly faster than, calling:
  `graph_to_tfgnn_graph(graph, schema).SerializeToString()`.
  The performance improvement comes from reduced data copies and the
  implementation being entirely in C++.

  When serializing multiple graphs (e.g., a collection of graph samples), use
  the `graphs_to_serialized_tfgnn_graphs` method for even faster computation.

  Usage example:

  ```python
  graph, schema = gdf.io.read_graph("/tmp/my_graph")
  serialized_graph = dgf.convert.graph_to_serialized_tfgnn_graph(graph,schema)
  ```

  Args:
    graph: The input InMemoryGraph.
    schema: An optional and currently unused graph schema. This argument is
      included to ensure API consistency with other graph serialization
      functions, and it may be used in future implementations.

  Returns:
    Bytes of a serialized `tf.train.Example` proto containing the graph data
    in the TF-GNN format.
  """
  del schema
  return tf_graph_sample_ext.serialize_graph(graph)


def graphs_to_serialized_tfgnn_graphs(
    graphs: Sequence[in_memory_graph.InMemoryGraph],
    schema: schema_lib.GraphSchema | None = None,
    *,
    num_threads: int = os.cpu_count() * 2,  # pyrefly: ignore[unsupported-operation]
) -> list[bytes]:
  """Converts a sequence of InMemoryGraphs into serialized TF-GNN graph sample protos.

  This function is significantly faster than calling
  `graph_to_tfgnn_graph(graph, schema).SerializeToString()` or
  `graph_to_tfgnn_graph` in a loop.

  ```python
  def graph_generator():
    for graph in <sampler>:
      yield graph
  serialized_graphs =
  dgf.convert.graphs_to_serialized_tfgnn_graphs(graph_generator,schema)
  ```

  Args:
    graphs: The input sequence of InMemoryGraphs.
    schema: An optional and currently unused graph schema. This argument is
      included to ensure API consistency with other graph serialization
      functions, and it may be used in future implementations.
    num_threads: The number of threads to use for serialization. If negative,
      the GIL will be released, but a single thread will be used.

  Returns:
    A list of bytes, where each element is a serialized `tf.train.Example` proto
    containing the data for one graph in the TF-GNN format.
  """

  del schema
  return tf_graph_sample_ext.serialize_graphs(graphs, num_threads)


# TODO(gbm): Add efficient serialized proto TF-gnn graph into a GF graph?

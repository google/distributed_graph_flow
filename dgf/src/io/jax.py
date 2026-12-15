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

"""Conversion to JAX related graph objects."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import tf_in_memory_graph as tf_in_memory_graph_lib
import jax
import numpy as np


def arrays_to_jax(arrays: Sequence[Any], may_alias: bool) -> list[jax.Array]:
  """Converts arrays to JAX arrays on the default device.

  Equivalent to calling jax.numpy.asarray on each array, but significantly
  faster: All the arrays are transferred in a single call.

  Args:
    arrays: The arrays to convert e.g. NumPy arrays. The JAX arrays are returned
      as is.
    may_alias: If false, the NumPy arrays are copied. If true, the returned
      arrays may share the memory of the NumPy arrays, which should not be
      modified afterward. This is faster.

  Returns:
    The JAX arrays, with the JAX default precision.
  """
  to_numpy = np.asarray if may_alias else np.array
  return jax.device_put([
      array if isinstance(array, jax.Array) else to_numpy(array)
      for array in arrays
  ])


def _graph_arrays(
    src: (
        in_memory_graph_lib.InMemoryGraph
        | tf_in_memory_graph_lib.TFInMemoryGraph
    ),
) -> list[Any]:
  """Lists the arrays of a graph: Node features, then edge adjacencies and features."""
  arrays = []
  for node_set in src.node_sets.values():
    arrays.extend(node_set.features.values())
  for edge_set in src.edge_sets.values():
    arrays.append(edge_set.adjacency)
    arrays.extend(edge_set.features.values())
  return arrays


def _graph_from_arrays(
    src: (
        in_memory_graph_lib.InMemoryGraph
        | tf_in_memory_graph_lib.TFInMemoryGraph
    ),
    arrays: Iterator[Any],
) -> jax_in_memory_graph_lib.JaxInMemoryGraph:
  """Builds a graph like src from arrays, consumed in the order of _graph_arrays."""
  node_sets = {}
  for node_set_name, node_set in src.node_sets.items():
    node_sets[node_set_name] = jax_in_memory_graph_lib.JaxInMemoryNodeSet(
        features=dict(zip(node_set.features, arrays)),
        num_nodes=node_set.num_nodes,
    )
  edge_sets = {}
  for edge_set_name, edge_set in src.edge_sets.items():
    edge_sets[edge_set_name] = jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
        adjacency=next(arrays),
        features=dict(zip(edge_set.features, arrays)),
    )
  return jax_in_memory_graph_lib.JaxInMemoryGraph(
      node_sets=node_sets, edge_sets=edge_sets
  )


def graph_to_jax_graph(
    src: (
        in_memory_graph_lib.InMemoryGraph
        | tf_in_memory_graph_lib.TFInMemoryGraph
    ),
    cast_arrays: bool = True,
    may_alias: bool = False,
) -> jax_in_memory_graph_lib.JaxInMemoryGraph:
  """Converts a (NumPy) in-memory graph into a JAX in-memory graph.

  Args:
    src: The source graph to convert.
    cast_arrays: Whether to cast the arrays to jax array. If False, the original
      arrays are returned. This can be used to interact with jax2tf.
    may_alias: If false, the arrays of src are copied. If true, the JAX arrays
      may share the memory of the arrays of src, which should not be modified
      afterward. This is faster. Only used if cast_arrays is true.

  Returns:
    The JAX in-memory graph, with the JAX default precision.
  """
  # TODO(gbm): Add control for the device placement of features and adjacencies.

  arrays = _graph_arrays(src)
  if cast_arrays:
    arrays = arrays_to_jax(arrays, may_alias)
  return _graph_from_arrays(src, iter(arrays))


def graph_and_arrays_to_jax(
    src: in_memory_graph_lib.InMemoryGraph,
    arrays: Mapping[str, Any],
    may_alias: bool,
) -> tuple[jax_in_memory_graph_lib.JaxInMemoryGraph, dict[str, jax.Array]]:
  """Converts a graph and a dictionary of arrays to JAX in a single transfer.

  Faster than calling graph_to_jax_graph and arrays_to_jax, e.g. to convert a
  batch and its node offsets.

  Args:
    src: The source graph to convert.
    arrays: The arrays to convert.
    may_alias: See arrays_to_jax.

  Returns:
    The JAX in-memory graph and the JAX arrays.
  """
  jax_arrays = iter(
      arrays_to_jax([*_graph_arrays(src), *arrays.values()], may_alias)
  )
  jax_graph = _graph_from_arrays(src, jax_arrays)
  return jax_graph, dict(zip(arrays, jax_arrays))


def jax_graph_to_graph(
    src: jax_in_memory_graph_lib.JaxInMemoryGraph,
) -> in_memory_graph_lib.InMemoryGraph:
  """Converts a jax in memory graph into a (Numpy) in memory graph."""
  node_sets = {}
  for node_set_name, node_set in src.node_sets.items():
    features = {k: np.asarray(v) for k, v in node_set.features.items()}
    node_sets[node_set_name] = in_memory_graph_lib.InMemoryNodeSet(
        features=features, num_nodes=node_set.num_nodes
    )

  edge_sets = {}
  for edge_set_name, edge_set in src.edge_sets.items():
    adjacency = np.asarray(edge_set.adjacency)
    features = {k: np.asarray(v) for k, v in edge_set.features.items()}
    edge_sets[edge_set_name] = in_memory_graph_lib.InMemoryEdgeSet(
        adjacency=adjacency, features=features
    )

  return in_memory_graph_lib.InMemoryGraph(
      node_sets=node_sets, edge_sets=edge_sets
  )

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

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import tf_in_memory_graph as tf_in_memory_graph_lib
from dgf.src.io import jax as jax_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import test_util
import jax
import jax.numpy as jnp
import numpy as np


class JaxTest(parameterized.TestCase):

  def test_graph_to_jax_graph(self):
    in_memory_graph = gen_test_graph.generate_in_memory_graph(
        variable_length=False
    )
    del in_memory_graph.node_sets["n1"].features["f1"]
    del in_memory_graph.node_sets["n2"].features["f4"]
    expected_jax_in_memory_graph = jax_in_memory_graph_lib.JaxInMemoryGraph(
        node_sets={
            "n1": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={
                    "f2": jnp.array([[0.0, 1.0], [2.0, 3.0]]),
                },
                num_nodes=2,
            ),
            "n2": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={"f3": jnp.array([4, 5])}, num_nodes=2
            ),
        },
        edge_sets={
            "e2": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
            "e1": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
        },
    )
    jax_in_memory_graph = jax_lib.graph_to_jax_graph(in_memory_graph)
    test_util.assert_are_equal(
        self, jax_in_memory_graph, expected_jax_in_memory_graph
    )
    # The arrays are JAX arrays with the JAX default precision.
    n2_f3 = jax_in_memory_graph.node_sets["n2"].features["f3"]
    self.assertIsInstance(n2_f3, jax.Array)
    self.assertEqual(
        in_memory_graph.node_sets["n2"].features["f3"].dtype, np.int64
    )
    self.assertEqual(n2_f3.dtype, jnp.int32)
    self.assertIsInstance(
        jax_in_memory_graph.edge_sets["e1"].adjacency, jax.Array
    )

    numpy_graph = jax_lib.graph_to_jax_graph(in_memory_graph, cast_arrays=False)
    self.assertIs(
        numpy_graph.node_sets["n2"].features["f3"],
        in_memory_graph.node_sets["n2"].features["f3"],
    )
    self.assertIs(
        numpy_graph.edge_sets["e1"].adjacency,
        in_memory_graph.edge_sets["e1"].adjacency,
    )

  def test_graph_to_jax_graph_features(self):
    float32_feature = np.array([3.0, 4.0], dtype=np.float32)
    in_memory_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                # The features are not in the alphabetical order.
                features={
                    "float32": float32_feature,
                    "float64": np.array([5.0, 6.0], dtype=np.float64),
                    "bool": np.array([True, False]),
                },
                num_nodes=2,
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1, 1], [1, 0, 1]]),
                features={
                    "w": np.array([1, 2, 3], dtype=np.int32),
                    "a": np.array([[1.0], [2.0], [3.0]], dtype=np.float32),
                },
            )
        },
    )
    jax_graph = jax_lib.graph_to_jax_graph(in_memory_graph)

    node_features = jax_graph.node_sets["n"].features
    self.assertEqual(list(node_features), ["float32", "float64", "bool"])
    self.assertEqual(
        [feature.dtype for feature in node_features.values()],
        [jnp.float32, jnp.float32, jnp.bool_],
    )
    for feature in node_features.values():
      self.assertIsInstance(feature, jax.Array)
    np.testing.assert_array_equal(node_features["float64"], [5.0, 6.0])
    np.testing.assert_array_equal(node_features["bool"], [True, False])

    edge_set = jax_graph.edge_sets["e"]
    self.assertEqual(list(edge_set.features), ["w", "a"])
    np.testing.assert_array_equal(edge_set.adjacency, [[0, 1, 1], [1, 0, 1]])
    np.testing.assert_array_equal(edge_set.features["w"], [1, 2, 3])
    np.testing.assert_array_equal(edge_set.features["a"], [[1.0], [2.0], [3.0]])

    # By default, the JAX arrays do not share the memory of the NumPy arrays.
    float32_feature[:] = 0.0
    np.testing.assert_array_equal(node_features["float32"], [3.0, 4.0])

    float32_feature[:] = [3.0, 4.0]
    test_util.assert_are_equal(
        self,
        jax_lib.graph_to_jax_graph(in_memory_graph, may_alias=True),
        jax_lib.graph_to_jax_graph(in_memory_graph),
    )

  def test_graph_to_jax_graph_without_arrays(self):
    jax_graph = jax_lib.graph_to_jax_graph(
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n": in_memory_graph_lib.InMemoryNodeSet(
                    features={}, num_nodes=2
                )
            },
            edge_sets={},
        )
    )
    self.assertEqual(jax_graph.node_sets["n"].num_nodes, 2)
    self.assertEmpty(jax_graph.node_sets["n"].features)

  @parameterized.parameters(False, True)
  def test_graph_and_arrays_to_jax(self, may_alias):
    in_memory_graph = gen_test_graph.generate_in_memory_graph(
        variable_length=False
    )
    del in_memory_graph.node_sets["n1"].features["f1"]
    arrays = {"b": np.array([1, 2]), "a": np.array([3.5], dtype=np.float64)}
    jax_graph, jax_arrays = jax_lib.graph_and_arrays_to_jax(
        in_memory_graph, arrays, may_alias=may_alias
    )
    test_util.assert_are_equal(
        self, jax_graph, jax_lib.graph_to_jax_graph(in_memory_graph)
    )
    self.assertEqual(list(jax_arrays), ["b", "a"])
    self.assertEqual(jax_arrays["b"].dtype, jnp.int32)
    np.testing.assert_array_equal(jax_arrays["b"], [1, 2])
    self.assertEqual(jax_arrays["a"].dtype, jnp.float32)
    np.testing.assert_array_equal(jax_arrays["a"], [3.5])

  @parameterized.parameters(False, True)
  def test_arrays_to_jax(self, may_alias):
    jax_array = jnp.array([1, 2])
    arrays = jax_lib.arrays_to_jax(
        [np.array([1.5, 2.5], dtype=np.float64), jax_array, [3, 4]],
        may_alias=may_alias,
    )
    self.assertLen(arrays, 3)
    self.assertEqual(arrays[0].dtype, jnp.float32)
    np.testing.assert_array_equal(arrays[0], [1.5, 2.5])
    self.assertIs(arrays[1], jax_array)
    self.assertEqual(arrays[2].dtype, jnp.int32)
    np.testing.assert_array_equal(arrays[2], [3, 4])
    self.assertEmpty(jax_lib.arrays_to_jax([], may_alias=may_alias))

  def test_arrays_to_jax_copies_numpy_arrays(self):
    numpy_array = np.array([1.5, 2.5], dtype=np.float32)
    (array,) = jax_lib.arrays_to_jax([numpy_array], may_alias=False)
    numpy_array[:] = 0.0
    np.testing.assert_array_equal(array, [1.5, 2.5])

  def test_jax_graph_to_graph(self):
    # Create a JaxInMemoryGraph to convert.
    jax_in_memory_graph = jax_in_memory_graph_lib.JaxInMemoryGraph(
        node_sets={
            "n1": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={
                    "f2": jnp.array([[0.0, 1.0], [2.0, 3.0]]),
                },
                num_nodes=2,
            ),
            "n2": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={"f3": jnp.array([4, 5])}, num_nodes=2
            ),
        },
        edge_sets={
            "e2": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
            "e1": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
        },
    )

    # Define the expected InMemoryGraph after conversion.
    expected_in_memory_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={
                    "f2": np.array([[0.0, 1.0], [2.0, 3.0]]),
                },
                num_nodes=2,
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                features={"f3": np.array([4, 5])}, num_nodes=2
            ),
        },
        edge_sets={
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0], [0, 1]]), features={}
            ),
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0], [0, 1]]), features={}
            ),
        },
    )

    # Perform the conversion.
    in_memory_graph = jax_lib.jax_graph_to_graph(jax_in_memory_graph)

    # Assert that the converted graph matches the expected graph.
    test_util.assert_are_equal(self, in_memory_graph, expected_in_memory_graph)

  def test_tf_graph_to_jax_graph(self):
    tf_in_memory_graph = gen_test_graph.generate_tf_in_memory_graph(
        tensor_type="DENSE",
        num_nodes_as_tensor=True,
        variable_length=False,
    )
    new_features = dict(tf_in_memory_graph.node_sets["n1"].features)
    del new_features["f1"]
    new_node_set = tf_in_memory_graph_lib.TFInMemoryNodeSet(
        num_nodes=tf_in_memory_graph.node_sets["n1"].num_nodes,
        features=new_features,
    )
    new_node_sets = dict(tf_in_memory_graph.node_sets)
    new_node_sets["n1"] = new_node_set
    tf_in_memory_graph = tf_in_memory_graph_lib.TFInMemoryGraph(
        node_sets=new_node_sets, edge_sets=tf_in_memory_graph.edge_sets
    )

    expected_jax_in_memory_graph = jax_in_memory_graph_lib.JaxInMemoryGraph(
        node_sets={
            "n1": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={
                    "f2": jnp.array([[0.0, 1.0], [2.0, 3.0]]),
                },
                num_nodes=2,
            ),
            "n2": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                features={
                    "f3": jnp.array([4, 5]),
                    "f4": jnp.array([10, 11], dtype=jnp.int32),
                },
                num_nodes=2,
            ),
        },
        edge_sets={
            "e2": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
            "e1": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0], [0, 1]]), features={}
            ),
        },
    )
    jax_in_memory_graph = jax_lib.graph_to_jax_graph(tf_in_memory_graph)
    test_util.assert_are_equal(
        self, jax_in_memory_graph, expected_jax_in_memory_graph
    )


if __name__ == "__main__":
  absltest.main()

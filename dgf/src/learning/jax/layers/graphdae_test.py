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

"""Tests for the graph denoising auto-encoder layer."""

from collections.abc import Mapping
import dataclasses
from typing import Any

from absl.testing import absltest
from dgf.src.data import jax_in_memory_graph as jax_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax.layers import graphdae
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import ssl_common
from dgf.src.util import gen_test_graph
from dgf.src.util import log
from dgf.src.util import test_util
import jax
import jax.numpy as jnp
import numpy as np
import optax

_DIMS = 8
_NUM_NODES = 7

_NUMERICAL = graphdae._TargetType.NUMERICAL
_CATEGORICAL = graphdae._TargetType.CATEGORICAL


@dataclasses.dataclass
class _Graphs:
  """Two views of the same graph.

  Attributes:
    embedded_graph: The graph with an embedding for each node.
    embedded_schema: The schema of embedded_graph.
    feature_graph: The graph with the input features.
    feature_schema: The schema of feature_graph.
  """

  embedded_graph: jax_graph_lib.JaxInMemoryGraph
  embedded_schema: schema_lib.GraphSchema
  feature_graph: jax_graph_lib.JaxInMemoryGraph
  feature_schema: schema_lib.GraphSchema


def _rngs() -> dict[str, jax.Array]:
  return {"dropout": jax.random.PRNGKey(3), "masking": jax.random.PRNGKey(4)}


def _make_graphs() -> _Graphs:
  """Creates a graph with the nodesets n1 and n2 of 7 nodes."""
  # Both graphs have the same edges. The last node of each nodeset is a padding
  # node, and the last edge of each edgeset is a padding edge.
  feature_schema = gen_test_graph.generate_schema_for_tfgnn_classification()
  embedded_schema = preprocess.EmbedGraphConfig().output_schema(feature_schema)
  for nodeset_schema in embedded_schema.node_sets.values():
    nodeset_schema.features["embedding"].shape = (_DIMS,)

  rng = np.random.RandomState(42)
  embedded_node_sets = {}
  feature_node_sets = {}
  for nodeset_name, nodeset_schema in feature_schema.node_sets.items():
    embedding = rng.randn(_NUM_NODES, _DIMS).astype(np.float32)
    embedding[-1] = 0.0
    embedded_node_sets[nodeset_name] = jax_graph_lib.JaxInMemoryNodeSet(
        features={"embedding": jnp.asarray(embedding)}, num_nodes=_NUM_NODES
    )
    features = {}
    for feature_name, feature_schema_item in nodeset_schema.features.items():
      semantic = feature_schema_item.semantic
      if semantic == schema_lib.FeatureSemantic.EMBEDDING:
        features[feature_name] = jnp.asarray(
            rng.randn(_NUM_NODES, *feature_schema_item.shape).astype(np.float32)
        )
      elif semantic == schema_lib.FeatureSemantic.CATEGORICAL:
        features[feature_name] = jnp.asarray(
            rng.randint(
                0, feature_schema_item.num_categorical_values, size=_NUM_NODES
            ).astype(np.int32)
        )
      else:
        raise ValueError(f"Unexpected semantic: {semantic}")
    feature_node_sets[nodeset_name] = jax_graph_lib.JaxInMemoryNodeSet(
        features=features, num_nodes=_NUM_NODES
    )

  adjacency = jnp.array([
      [0, 1, 2, 3, 4, 5, 0, _NUM_NODES - 1],
      [1, 2, 3, 4, 5, 0, 3, _NUM_NODES - 1],
  ])
  edge_sets = {
      edgeset_name: jax_graph_lib.JaxInMemoryEdgeSet(adjacency=adjacency)
      for edgeset_name in feature_schema.edge_sets
  }
  return _Graphs(
      embedded_graph=jax_graph_lib.JaxInMemoryGraph(
          node_sets=embedded_node_sets, edge_sets=edge_sets
      ),
      embedded_schema=embedded_schema,
      feature_graph=jax_graph_lib.JaxInMemoryGraph(
          node_sets=feature_node_sets, edge_sets=edge_sets
      ),
      feature_schema=feature_schema,
  )


def _numerical_feature(dims: int) -> schema_lib.FeatureSchema:
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.FLOAT_32,
      semantic=schema_lib.FeatureSemantic.EMBEDDING,
      shape=(dims,),
  )


def _categorical_feature(
    num_categorical_values: int | None,
) -> schema_lib.FeatureSchema:
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_32,
      semantic=schema_lib.FeatureSemantic.CATEGORICAL,
      num_categorical_values=num_categorical_values,
  )


def _make_two_nodeset_graph() -> (
    tuple[jax_graph_lib.JaxInMemoryGraph, schema_lib.GraphSchema]
):
  """Creates a bipartite graph with 2 real target nodes t and 2 source nodes s.

  The edges, from s to t, are s0-t0, s0-t1 and s1-t1. The feature y of t is 5
  for t0 and 7 for t1; the feature x of s is 1 for s0 and 3 for s1. The last
  node of each nodeset and the last edge are padding.

  Returns:
    The graph and its schema.
  """
  schema = schema_lib.GraphSchema(
      node_sets={
          "t": schema_lib.NodeSchema(features={"y": _numerical_feature(1)}),
          "s": schema_lib.NodeSchema(features={"x": _numerical_feature(1)}),
      },
      edge_sets={"s_to_t": schema_lib.EdgeSchema(source="s", target="t")},
  )
  graph = jax_graph_lib.JaxInMemoryGraph(
      node_sets={
          "t": jax_graph_lib.JaxInMemoryNodeSet(
              features={"y": jnp.array([[5.0], [7.0], [0.0]])}, num_nodes=3
          ),
          "s": jax_graph_lib.JaxInMemoryNodeSet(
              features={"x": jnp.array([[1.0], [3.0], [0.0]])}, num_nodes=3
          ),
      },
      edge_sets={
          "s_to_t": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 0, 1, 2], [0, 1, 1, 2]])
          )
      },
  )
  return graph, schema


def _make_config(
    target_nodeset: str, neighbor_hop_weights: list[float], **kwargs
) -> graphdae.GraphDAEConfig:
  config_kwargs: dict[str, Any] = {
      "norm": "layer_norm",
      "clean_rate": 0.15,
      "full_mask_rate": 0.35,
      "drop_edge_rate": 0.2,
      "variance_regularization_weight": 0.5,
      "covariance_regularization_weight": 0.08,
      **kwargs,
  }
  return graphdae.GraphDAEConfig(
      encoder_conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(
          dims=_DIMS, message_pooling="sum"
      ),
      num_encoder_layers=1,
      target_nodeset=target_nodeset,
      neighbor_hop_weights=neighbor_hop_weights,
      **config_kwargs,
  )


def _make_two_relation_graph() -> (
    tuple[jax_graph_lib.JaxInMemoryGraph, schema_lib.GraphSchema]
):
  """Creates a graph with 3 target nodes t and 2 source nodes s.

  The target nodes form the path t0 - t1 - t2. The edges from s to t are
  s0-t0, s1-t1 and s1-t2. The feature y of t is 1, 2 and 4. The categorical
  feature c of s is 0 for s0 and 1 for s1. There is no padding.

  Returns:
    The graph and its schema.
  """
  schema = schema_lib.GraphSchema(
      node_sets={
          "t": schema_lib.NodeSchema(features={"y": _numerical_feature(1)}),
          "s": schema_lib.NodeSchema(features={"c": _categorical_feature(2)}),
      },
      edge_sets={
          "t_to_t": schema_lib.EdgeSchema(source="t", target="t"),
          "s_to_t": schema_lib.EdgeSchema(source="s", target="t"),
      },
  )
  graph = jax_graph_lib.JaxInMemoryGraph(
      node_sets={
          "t": jax_graph_lib.JaxInMemoryNodeSet(
              features={"y": jnp.array([[1.0], [2.0], [4.0]])}, num_nodes=3
          ),
          "s": jax_graph_lib.JaxInMemoryNodeSet(
              features={"c": jnp.array([0, 1], dtype=jnp.int32)}, num_nodes=2
          ),
      },
      edge_sets={
          "t_to_t": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 1], [1, 2]])
          ),
          "s_to_t": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 1, 1], [0, 1, 2]])
          ),
      },
  )
  return graph, schema


def _make_chain_graph() -> (
    tuple[jax_graph_lib.JaxInMemoryGraph, schema_lib.GraphSchema]
):
  """Creates a 3-nodeset chain a - b - c where c is 2 edges away from a.

  Nodes: a0, a1; b0, b1; c0, c1.
  Edges: a0-b0, a1-b1, b0-c0, b1-c0, b1-c1.
  Features: a.x = [1, 3], b has no features, c.z = [10, 30].

  Returns:
    The graph and its schema.
  """
  schema = schema_lib.GraphSchema(
      node_sets={
          "a": schema_lib.NodeSchema(features={"x": _numerical_feature(1)}),
          "b": schema_lib.NodeSchema(features={}),
          "c": schema_lib.NodeSchema(features={"z": _numerical_feature(1)}),
      },
      edge_sets={
          "a_to_b": schema_lib.EdgeSchema(source="a", target="b"),
          "b_to_c": schema_lib.EdgeSchema(source="b", target="c"),
      },
  )
  graph = jax_graph_lib.JaxInMemoryGraph(
      node_sets={
          "a": jax_graph_lib.JaxInMemoryNodeSet(
              features={"x": jnp.array([[1.0], [3.0]])}, num_nodes=2
          ),
          "b": jax_graph_lib.JaxInMemoryNodeSet(features={}, num_nodes=2),
          "c": jax_graph_lib.JaxInMemoryNodeSet(
              features={"z": jnp.array([[10.0], [30.0]])}, num_nodes=2
          ),
      },
      edge_sets={
          "a_to_b": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 1], [0, 1]])
          ),
          "b_to_c": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 1, 1], [0, 0, 1]])
          ),
      },
  )
  return graph, schema


def _make_mag_like_graph() -> (
    tuple[jax_graph_lib.JaxInMemoryGraph, schema_lib.GraphSchema]
):
  """Creates a MAG-like graph: paper (featured), author and fos (featureless).

  Papers: p0 (feat=1), p1 (feat=2), p2 (feat=4).
  Edges:
    cites (paper -> paper): p0-p1
    writes (author -> paper): a0-p0, a0-p2
    has_topic (paper -> fos): p1-f0, p2-f0

  Returns:
    The graph and its schema.
  """
  schema = schema_lib.GraphSchema(
      node_sets={
          "paper": schema_lib.NodeSchema(features={"f": _numerical_feature(1)}),
          "author": schema_lib.NodeSchema(features={}),
          "fos": schema_lib.NodeSchema(features={}),
      },
      edge_sets={
          "cites": schema_lib.EdgeSchema(source="paper", target="paper"),
          "writes": schema_lib.EdgeSchema(source="author", target="paper"),
          "has_topic": schema_lib.EdgeSchema(source="paper", target="fos"),
      },
  )
  graph = jax_graph_lib.JaxInMemoryGraph(
      node_sets={
          "paper": jax_graph_lib.JaxInMemoryNodeSet(
              features={"f": jnp.array([[1.0], [2.0], [4.0]])}, num_nodes=3
          ),
          "author": jax_graph_lib.JaxInMemoryNodeSet(features={}, num_nodes=1),
          "fos": jax_graph_lib.JaxInMemoryNodeSet(features={}, num_nodes=1),
      },
      edge_sets={
          "cites": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0], [1]])
          ),
          "writes": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[0, 0], [0, 2]])
          ),
          "has_topic": jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.array([[1, 2], [0, 0]])
          ),
      },
  )
  return graph, schema


def _pad_graph(
    graph: jax_graph_lib.JaxInMemoryGraph,
    schema: schema_lib.GraphSchema,
    num_padding_nodes: int,
) -> jax_graph_lib.JaxInMemoryGraph:
  """Adds padding nodes, connected to each other, like GraphMerger."""
  node_sets = {}
  for nodeset_name in schema.node_sets:
    nodeset = graph.node_sets[nodeset_name]
    node_sets[nodeset_name] = jax_graph_lib.JaxInMemoryNodeSet(
        features={
            feature_name: jnp.concatenate([
                value,
                jnp.zeros(
                    (num_padding_nodes, *value.shape[1:]), dtype=value.dtype
                ),
            ])
            for feature_name, value in nodeset.features.items()
        },
        num_nodes=nodeset.num_nodes + num_padding_nodes,
    )
  edge_sets = {}
  for edgeset_name, edgeset_schema in schema.edge_sets.items():
    edgeset = graph.edge_sets[edgeset_name]
    num_sources = graph.node_sets[edgeset_schema.source].num_nodes
    num_targets = graph.node_sets[edgeset_schema.target].num_nodes
    padding_idxs = jnp.arange(2 * num_padding_nodes) % num_padding_nodes
    edge_sets[edgeset_name] = jax_graph_lib.JaxInMemoryEdgeSet(
        adjacency=jnp.concatenate(
            [
                edgeset.adjacency,
                jnp.stack(
                    [num_sources + padding_idxs, num_targets + padding_idxs]
                ),
            ],
            axis=1,
        )
    )
  return jax_graph_lib.JaxInMemoryGraph(
      node_sets=node_sets, edge_sets=edge_sets
  )


def _standardize_block(x: np.ndarray) -> np.ndarray:
  centered = x - x.mean(axis=0, keepdims=True)
  block_var = (centered**2).mean(axis=0).sum()
  return centered / np.sqrt(block_var + graphdae._EPSILON**2)


def _init(
    model: graphdae.GraphDAE,
    batch: graphdae.Batch,
    feature_graph: jax_graph_lib.JaxInMemoryGraph,
) -> Mapping[str, Any]:
  return model.init(
      {"params": jax.random.PRNGKey(0), **_rngs()},
      batch,
      feature_graph=feature_graph,
      training=True,
  )


def _reconstruction_loss(
    config: graphdae.GraphDAEConfig, graphs: _Graphs
) -> float:
  """Computes the reconstruction loss of config on graphs with fixed seeds."""
  model = config.make(
      graphs.embedded_schema, feature_schema=graphs.feature_schema
  )
  batch = (graphs.embedded_graph, jnp.array([0, 1, 2, 3], dtype=jnp.int32))
  params = _init(model, batch, graphs.feature_graph)
  output = model.apply(
      params,
      batch,
      feature_graph=graphs.feature_graph,
      training=False,
      rngs=_rngs(),
  )
  return float(output.reconstruction_loss)


class GraphDAEHelpersTest(absltest.TestCase):

  def test_target_features(self):
    timeseries = _numerical_feature(2)
    timeseries.is_timeseries = True
    mask = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BOOL,
        semantic=schema_lib.FeatureSemantic.MASK,
    )
    matrix = _numerical_feature(1)
    matrix.shape = (2, 3)
    scalar = _numerical_feature(1)
    scalar.shape = None
    features = graphdae._target_features(
        schema_lib.NodeSchema(
            features={
                "d_numerical": _numerical_feature(3),
                "c_many": _categorical_feature(10),
                "b_few": _categorical_feature(3),
                "a_single": _categorical_feature(1),
                "e_matrix": matrix,
                "f_scalar": scalar,
                "timeseries": timeseries,
                "mask": mask,
            }
        ),
        max_categorical_dims=4,
    )
    # The features are sorted by name. The timeseries and the mask are
    # skipped.
    self.assertEqual(
        features,
        [
            graphdae._TargetFeature("a_single", _CATEGORICAL, 1),
            graphdae._TargetFeature("b_few", _CATEGORICAL, 3),
            graphdae._TargetFeature("c_many", _CATEGORICAL, 4),
            graphdae._TargetFeature("d_numerical", _NUMERICAL, 3),
            graphdae._TargetFeature("e_matrix", _NUMERICAL, 6),
            graphdae._TargetFeature("f_scalar", _NUMERICAL, 1),
        ],
    )

  def test_target_features_invalid_schema(self):
    with self.assertRaisesRegex(ValueError, "num_categorical_values"):
      graphdae._target_features(
          schema_lib.NodeSchema(features={"f": _categorical_feature(None)}),
          max_categorical_dims=4,
      )
    with self.assertRaisesRegex(ValueError, "TEXT is not supported"):
      graphdae._target_features(
          schema_lib.NodeSchema(
              features={
                  "f": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.BYTES,
                      semantic=schema_lib.FeatureSemantic.TEXT,
                  )
              }
          ),
          max_categorical_dims=4,
      )
    with self.assertRaisesRegex(ValueError, "must have a fixed shape"):
      graphdae._target_features(
          schema_lib.NodeSchema(
              features={
                  "f": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.EMBEDDING,
                      shape=(None,),
                  )
              }
          ),
          max_categorical_dims=4,
      )

  def test_has_reachable_neighbor_features(self):
    _, schema = _make_chain_graph()
    # At 1 hop from a, only b is reached, and b has no features.
    self.assertFalse(
        graphdae._has_reachable_neighbor_features(
            schema, "a", num_hops=1, max_categorical_dims=4
        )
    )
    # At 2 hops from a, both a and c are reached and have features.
    self.assertTrue(
        graphdae._has_reachable_neighbor_features(
            schema, "a", num_hops=2, max_categorical_dims=4
        )
    )
    self.assertFalse(
        graphdae._has_reachable_neighbor_features(
            schema, "a", num_hops=0, max_categorical_dims=4
        )
    )

  def test_block_ids(self):
    self.assertEqual(
        graphdae._block_ids([
            graphdae._TargetFeature("a", _NUMERICAL, 2),
            graphdae._TargetFeature("b", _CATEGORICAL, 3),
            graphdae._TargetFeature("c", _NUMERICAL, 1),
        ]),
        [0, 1, 2, 2, 2, 3],
    )

  def test_feature_matrix(self):
    nodeset = jax_graph_lib.JaxInMemoryNodeSet(
        features={
            "num": jnp.array([[1.0, 2.0], [3.0, 4.0]]),
            "scalar": jnp.array([7.0, 8.0]),
            # 5 is hashed to 5 % 3 = 2.
            "cat": jnp.array([5, 1], dtype=jnp.int32),
        },
        num_nodes=2,
    )
    np.testing.assert_array_equal(
        graphdae._feature_matrix(
            nodeset,
            [
                graphdae._TargetFeature("cat", _CATEGORICAL, 3),
                graphdae._TargetFeature("num", _NUMERICAL, 2),
                graphdae._TargetFeature("scalar", _NUMERICAL, 1),
            ],
        ),
        [[0.0, 0.0, 1.0, 1.0, 2.0, 7.0], [0.0, 1.0, 0.0, 3.0, 4.0, 8.0]],
    )

  def test_standardize(self):
    x = jnp.array([[1.0, 1.0, 0.0], [3.0, 0.0, 1.0], [100.0, 1.0, 0.0]])
    # The last row is not used to compute the statistics.
    standardized = graphdae._standardize(
        x, weights=jnp.array([1.0, 1.0, 0.0]), block_ids=[0, 1, 1]
    )
    # The first column has mean 2 and variance 1.
    np.testing.assert_allclose(standardized[:, 0], [-1.0, 1.0, 98.0], rtol=1e-4)
    # The two other columns form a block: each has variance 0.25, and they are
    # scaled by the square root of the variance of the block, 0.5.
    np.testing.assert_allclose(
        standardized[:2, 1:],
        np.array([[0.5, -0.5], [-0.5, 0.5]]) / np.sqrt(0.5),
        rtol=1e-4,
    )

  def test_standardize_constant_column(self):
    standardized = graphdae._standardize(
        jnp.array([[3.0], [3.0]]), weights=jnp.ones(2), block_ids=[0]
    )
    np.testing.assert_array_equal(standardized, [[0.0], [0.0]])

  def test_standardize_without_weights(self):
    standardized = graphdae._standardize(
        jnp.array([[1.0], [3.0]]), weights=jnp.zeros(2), block_ids=[0]
    )
    np.testing.assert_array_equal(standardized, [[0.0], [0.0]])

  def test_neighbor_mean(self):
    mean = graphdae._neighbor_mean(
        values=jnp.array([[1.0, 10.0], [3.0, 30.0], [100.0, 100.0]]),
        source_idxs=jnp.array([0, 1, 1]),
        target_idxs=jnp.array([0, 0, 1]),
        num_targets=3,
    )
    # The last node has no neighbor.
    np.testing.assert_allclose(mean, [[2.0, 20.0], [3.0, 30.0], [0.0, 0.0]])

  def test_all_relations(self):
    graphs = _make_graphs()
    relations = graphdae._all_relations(
        graphs.feature_graph, graphs.feature_schema
    )
    # Sorted edgesets: e1 (n1 -> n1, undirected) and e2 (n1 -> n2, both ways).
    self.assertEqual(
        [(r.source_nodeset, r.target_nodeset) for r in relations],
        [("n1", "n1"), ("n1", "n2"), ("n2", "n1")],
    )
    np.testing.assert_array_equal(
        relations[0].source_idxs,
        [0, 1, 2, 3, 4, 5, 0, 6, 1, 2, 3, 4, 5, 0, 3, 6],
    )
    np.testing.assert_array_equal(
        relations[0].target_idxs,
        [1, 2, 3, 4, 5, 0, 3, 6, 0, 1, 2, 3, 4, 5, 0, 6],
    )
    np.testing.assert_array_equal(
        relations[1].source_idxs, [0, 1, 2, 3, 4, 5, 0, 6]
    )
    np.testing.assert_array_equal(
        relations[2].source_idxs, [1, 2, 3, 4, 5, 0, 3, 6]
    )

  def test_reachable_nodes_in_chain_excludes_padding(self):
    graph, schema = _make_chain_graph()
    padded = _pad_graph(graph, schema, num_padding_nodes=2)
    relations = graphdae._all_relations(padded, schema)
    num_nodes = {"a": 4, "b": 4, "c": 4}
    # Only a0 is a seed: a0-b0-c0 are reachable; a1, b1, c1 and padding are not.
    reachable = graphdae._reachable_nodes(
        relations,
        num_nodes,
        is_seed=jnp.array([1.0, 0.0, 0.0, 0.0]),
        target_nodeset="a",
        num_hops=2,
    )
    np.testing.assert_array_equal(reachable["a"], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(reachable["b"], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(reachable["c"], [1.0, 0.0, 0.0, 0.0])

  def test_neighbor_hop_means_homogeneous_path(self):
    # A path 0 - 1 - 2, and a padding node 3.
    relation = graphdae._Relation(
        source_nodeset="t",
        target_nodeset="t",
        source_idxs=jnp.array([0, 1, 1, 2, 3]),
        target_idxs=jnp.array([1, 0, 2, 1, 3]),
    )
    hop_targets = graphdae._neighbor_hop_means(
        features={"t": jnp.array([[1.0], [2.0], [4.0], [0.0]])},
        block_ids={"t": [0]},
        relations=[relation],
        num_nodes={"t": 4},
        distances={"t": 0},
        target_nodeset="t",
        seed_idxs=jnp.array([0, 1, 2]),
        num_hops=3,
    )
    self.assertLen(hop_targets, 3)
    assert (
        hop_targets[0] is not None
        and hop_targets[1] is not None
        and hop_targets[2] is not None
    )
    np.testing.assert_allclose(hop_targets[0].values[:, 0], [2.0, 2.5, 2.0])
    np.testing.assert_allclose(hop_targets[1].values[:, 0], [2.5, 2.0, 2.5])
    np.testing.assert_allclose(hop_targets[2].values[:, 0], [2.0, 2.5, 2.0])

  def test_neighbor_hop_means_bipartite_graph(self):
    graph, schema = _make_two_nodeset_graph()
    relations = graphdae._all_relations(graph, schema)
    hop_targets = graphdae._neighbor_hop_means(
        features={
            "t": graph.node_sets["t"].features["y"],
            "s": graph.node_sets["s"].features["x"],
        },
        block_ids={"t": [0], "s": [0]},
        relations=relations,
        num_nodes={"t": 3, "s": 3},
        distances={"t": 0, "s": 1},
        target_nodeset="t",
        seed_idxs=jnp.array([0, 1]),
        num_hops=2,
    )
    self.assertLen(hop_targets, 2)
    assert hop_targets[0] is not None and hop_targets[1] is not None
    # Hop 1 from t lands on s: t0 -> s0 (1.0), t1 -> mean(s0, s1) (2.0).
    np.testing.assert_allclose(hop_targets[0].values[:, 0], [1.0, 2.0])
    # Hop 2 from t goes t -> s -> t: s0 sees mean(t0, t1) = 6.0, s1 sees t1 = 7;
    # t0 sees s0 (6.0), t1 sees mean(s0, s1) (6.5).
    np.testing.assert_allclose(hop_targets[1].values[:, 0], [6.0, 6.5])

  def test_neighbor_hop_means_bipartite_featureless_neighbor(self):
    graph, schema = _make_two_nodeset_graph()
    relations = graphdae._all_relations(graph, schema)
    hop_targets = graphdae._neighbor_hop_means(
        features={"t": graph.node_sets["t"].features["y"]},
        block_ids={"t": [0]},
        relations=relations,
        num_nodes={"t": 3, "s": 3},
        distances={"t": 0, "s": 1},
        target_nodeset="t",
        seed_idxs=jnp.array([0, 1]),
        num_hops=2,
    )
    self.assertLen(hop_targets, 2)
    # Hop 1 lands on featureless s, so it is skipped; hop 2 lands back on t.
    self.assertIsNone(hop_targets[0])
    assert hop_targets[1] is not None
    np.testing.assert_allclose(hop_targets[1].values[:, 0], [6.0, 6.5])

  def test_neighbor_hop_means_three_nodeset_chain(self):
    graph, schema = _make_chain_graph()
    relations = graphdae._all_relations(graph, schema)
    hop_targets = graphdae._neighbor_hop_means(
        features={
            "a": graph.node_sets["a"].features["x"],
            "c": graph.node_sets["c"].features["z"],
        },
        block_ids={"a": [0], "c": [0]},
        relations=relations,
        num_nodes={"a": 2, "b": 2, "c": 2},
        distances={"a": 0, "b": 1, "c": 2},
        target_nodeset="a",
        seed_idxs=jnp.array([0, 1]),
        num_hops=2,
    )
    self.assertLen(hop_targets, 2)
    # Hop 1 lands on featureless b.
    self.assertIsNone(hop_targets[0])
    assert hop_targets[1] is not None
    # Hop 2 reaches both a (via b) and c (via b), sorted by source nodeset:
    # a0 -> b0 -> (a0=1, c0=10); a1 -> b1 -> (a1=3, mean(c0, c1)=20).
    np.testing.assert_allclose(
        hop_targets[1].values, [[1.0, 10.0], [3.0, 20.0]]
    )
    self.assertEqual(hop_targets[1].block_ids, [0, 1])

  def test_neighbor_hop_means_mag_like_graph(self):
    graph, schema = _make_mag_like_graph()
    relations = graphdae._all_relations(graph, schema)
    hop_targets = graphdae._neighbor_hop_means(
        features={"paper": graph.node_sets["paper"].features["f"]},
        block_ids={"paper": [0]},
        relations=relations,
        num_nodes={"paper": 3, "author": 1, "fos": 1},
        distances={"paper": 0, "author": 1, "fos": 1},
        target_nodeset="paper",
        seed_idxs=jnp.array([0, 1, 2]),
        num_hops=2,
    )
    self.assertLen(hop_targets, 2)
    assert hop_targets[0] is not None and hop_targets[1] is not None
    # Hop 1: only cites reaches featured paper (p0-p1; p2 has no citation).
    np.testing.assert_allclose(hop_targets[0].values, [[2.0], [1.0], [0.0]])
    # Hop 2 (sorted edgesets: cites, has_topic, writes):
    # - cites: p0 -> p1 (1.0), p1 -> p0 (2.0), p2 -> none (0.0)
    # - has_topic (via f0={p1, p2}, mean=3.0): p0=0, p1=3, p2=3
    # - writes (via a0={p0, p2}, mean=2.5): p0=2.5, p1=0, p2=2.5
    np.testing.assert_allclose(
        hop_targets[1].values,
        [[1.0, 0.0, 2.5], [2.0, 3.0, 0.0], [0.0, 3.0, 2.5]],
    )
    self.assertEqual(hop_targets[1].block_ids, [0, 1, 2])

  def test_neighbor_hop_means_multi_relational_keeps_relations_separate(self):
    schema = schema_lib.GraphSchema(
        node_sets={"t": schema_lib.NodeSchema(features={"x": _numerical_feature(1)})},
        edge_sets={
            "r1": schema_lib.EdgeSchema(source="t", target="t"),
            "r2": schema_lib.EdgeSchema(source="t", target="t"),
        },
    )
    # r1 connects t0-t1; r2 connects t0-t2.
    graph = jax_graph_lib.JaxInMemoryGraph(
        node_sets={
            "t": jax_graph_lib.JaxInMemoryNodeSet(
                features={"x": jnp.array([[1.0], [2.0], [4.0]])}, num_nodes=3
            )
        },
        edge_sets={
            "r1": jax_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0], [1]])
            ),
            "r2": jax_graph_lib.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0], [2]])
            ),
        },
    )
    relations = graphdae._all_relations(graph, schema)
    hop_targets = graphdae._neighbor_hop_means(
        features={"t": graph.node_sets["t"].features["x"]},
        block_ids={"t": [0]},
        relations=relations,
        num_nodes={"t": 3},
        distances={"t": 0},
        target_nodeset="t",
        seed_idxs=jnp.array([0, 1, 2]),
        num_hops=2,
    )
    assert hop_targets[0] is not None and hop_targets[1] is not None
    # Hop 1: [r1_mean, r2_mean].
    np.testing.assert_allclose(
        hop_targets[0].values, [[2.0, 4.0], [1.0, 0.0], [0.0, 1.0]]
    )
    # Intermediate state averages r1 and r2: h1 = [3.0, 0.5, 0.5].
    # Hop 2 readout keeps r1 and r2 separate:
    # t0: [h1[1], h1[2]] = [0.5, 0.5]; t1: [h1[0], 0] = [3.0, 0.0];
    # t2: [0, h1[0]] = [0.0, 3.0].
    np.testing.assert_allclose(
        hop_targets[1].values, [[0.5, 0.5], [3.0, 0.0], [0.0, 3.0]]
    )

  def test_compute_targets_bipartite(self):
    graph, schema = _make_two_nodeset_graph()
    targets = graphdae._compute_targets(
        graph,
        schema,
        seed_idxs=jnp.array([0, 1]),
        target_nodeset="t",
        num_hops=2,
        max_categorical_dims=4,
    )
    # The features of the seed nodes, 5 and 7, are standardized.
    np.testing.assert_allclose(targets.features, [[-1.0], [1.0]], rtol=1e-4)
    self.assertLen(targets.neighbor_means, 2)
    # Hop 1 (s features) and hop 2 (t features via s) are strictly increasing
    # from t0 to t1, so both standardize to [-1, 1].
    for neighbor_mean in targets.neighbor_means:
      assert neighbor_mean is not None
      np.testing.assert_allclose(neighbor_mean, [[-1.0], [1.0]], rtol=1e-3)

  def test_compute_targets_of_heterogeneous_graph(self):
    graphs = _make_graphs()
    seed_idxs = jnp.array([0, 1, 2, 3])
    targets = graphdae._compute_targets(
        graphs.feature_graph,
        graphs.feature_schema,
        seed_idxs=seed_idxs,
        target_nodeset="n1",
        num_hops=3,
        max_categorical_dims=32,
    )
    # n1 has 12 columns (2 numerical + 10-way cat); n2 has 3 columns.
    self.assertEqual(targets.features.shape, (4, 12))
    np.testing.assert_allclose(targets.features.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        targets.features[:, :2].std(axis=0), 1.0, rtol=1e-3
    )
    # Hop 1: e1->n1 (12) + e2->n2 (3) = 15.
    # Hop 2: e1->(n1, n2) (15) + e2->n1 (12) = 27.
    # Hop 3: e1->(n1, n2) (15) + e2->(n1, n2) (15) = 30.
    self.assertLen(targets.neighbor_means, 3)
    for neighbor_mean, expected_dims in zip(
        targets.neighbor_means, [15, 27, 30], strict=True
    ):
      assert neighbor_mean is not None
      self.assertEqual(neighbor_mean.shape, (4, expected_dims))
      np.testing.assert_allclose(neighbor_mean.mean(axis=0), 0.0, atol=1e-5)

  def test_compute_targets_with_few_categorical_dims(self):
    graphs = _make_graphs()
    targets = graphdae._compute_targets(
        graphs.feature_graph,
        graphs.feature_schema,
        seed_idxs=jnp.array([0, 1, 2, 3]),
        target_nodeset="n1",
        num_hops=0,
        max_categorical_dims=4,
    )
    self.assertEqual(targets.features.shape, (4, 6))
    self.assertEmpty(targets.neighbor_means)

  def test_compute_targets_with_two_relations(self):
    graph, schema = _make_two_relation_graph()
    targets = graphdae._compute_targets(
        graph,
        schema,
        seed_idxs=jnp.array([0, 1, 2]),
        target_nodeset="t",
        num_hops=2,
        max_categorical_dims=4,
    )
    y = _standardize_block(np.array([[1.0], [2.0], [4.0]]))
    np.testing.assert_allclose(targets.features, y, rtol=1e-3)

    # Sorted edgesets: s_to_t (s -> t) then t_to_t (t -> t).
    c = np.array([[0.5, -0.5], [-0.5, 0.5]]) / np.sqrt(0.5)
    hop_1_s = np.stack([c[0], c[1], c[1]])
    hop_1_t = np.stack([y[1], (y[0] + y[2]) / 2, y[1]])
    # Hop 2:
    # - via s_to_t: s has t features: s0=y[0], s1=(y[1]+y[2])/2 -> t gets y
    # - via t_to_t: t has s (hop_1_s) and t (hop_1_t) -> t gets s then t
    s_t_mean = np.stack([y[0], (y[1] + y[2]) / 2])
    hop_2_from_s_of_t = np.stack([s_t_mean[0], s_t_mean[1], s_t_mean[1]])
    hop_2_from_t_of_s = np.stack(
        [hop_1_s[1], (hop_1_s[0] + hop_1_s[2]) / 2, hop_1_s[1]]
    )
    hop_2_from_t_of_t = np.stack(
        [hop_1_t[1], (hop_1_t[0] + hop_1_t[2]) / 2, hop_1_t[1]]
    )

    self.assertLen(targets.neighbor_means, 2)
    assert (
        targets.neighbor_means[0] is not None
        and targets.neighbor_means[1] is not None
    )
    np.testing.assert_allclose(
        targets.neighbor_means[0],
        np.concatenate(
            [_standardize_block(hop_1_s), _standardize_block(hop_1_t)], axis=1
        ),
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        targets.neighbor_means[1],
        np.concatenate(
            [
                _standardize_block(hop_2_from_s_of_t),
                _standardize_block(hop_2_from_t_of_s),
                _standardize_block(hop_2_from_t_of_t),
            ],
            axis=1,
        ),
        rtol=1e-3,
    )

  def test_compute_targets_do_not_depend_on_padding(self):
    for graph, schema, target_nodeset, seed_idxs in [
        (*_make_two_relation_graph(), "t", jnp.array([0, 2])),
        (*_make_chain_graph(), "a", jnp.array([0, 1])),
    ]:
      def compute(
          num_padding_nodes: int,
          g=graph,
          s=schema,
          t=target_nodeset,
          seeds=seed_idxs,
      ) -> graphdae._Targets:
        return graphdae._compute_targets(
            _pad_graph(g, s, num_padding_nodes),
            s,
            seed_idxs=seeds,
            target_nodeset=t,
            num_hops=2,
            max_categorical_dims=4,
        )

      targets = compute(num_padding_nodes=1)
      padded_targets = compute(num_padding_nodes=5)
      np.testing.assert_allclose(
          targets.features, padded_targets.features, rtol=1e-5
      )
      for neighbor_mean, padded_neighbor_mean in zip(
          targets.neighbor_means, padded_targets.neighbor_means, strict=True
      ):
        if neighbor_mean is None:
          self.assertIsNone(padded_neighbor_mean)
        else:
          assert padded_neighbor_mean is not None
          np.testing.assert_allclose(
              neighbor_mean, padded_neighbor_mean, rtol=1e-5
          )

  def test_compute_targets_ignores_unconnected_and_distant_nodesets(self):
    graph, schema = _make_chain_graph()
    # Add an unconnected nodeset with an unsupported feature, and verify c (at
    # distance 2) is also ignored when num_hops=1.
    schema.node_sets["other"] = schema_lib.NodeSchema(
        features={
            "text": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.BYTES,
                semantic=schema_lib.FeatureSemantic.TEXT,
            )
        }
    )
    schema.node_sets["c"].features["bad"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BYTES,
        semantic=schema_lib.FeatureSemantic.TEXT,
    )
    targets = graphdae._compute_targets(
        graph,
        schema,
        seed_idxs=jnp.array([0, 1]),
        target_nodeset="a",
        num_hops=1,
        max_categorical_dims=4,
    )
    self.assertEqual(targets.neighbor_means, [None])

  def test_corruption_strength(self):
    strength = graphdae._corruption_strength(
        jax.random.PRNGKey(0),
        num_nodes=10_000,
        clean_rate=0.2,
        full_mask_rate=0.3,
    )
    self.assertEqual(strength.shape, (10_000, 1))
    self.assertAlmostEqual(float((strength == 0.0).mean()), 0.2, delta=0.02)
    self.assertAlmostEqual(float((strength == 1.0).mean()), 0.3, delta=0.02)
    partial = strength[(strength > 0.0) & (strength < 1.0)]
    self.assertGreaterEqual(float(partial.min()), 0.15)
    self.assertLessEqual(float(partial.max()), 0.95)

    np.testing.assert_array_equal(
        graphdae._corruption_strength(
            jax.random.PRNGKey(0),
            num_nodes=5,
            clean_rate=1.0,
            full_mask_rate=0.0,
        ),
        np.zeros((5, 1)),
    )
    np.testing.assert_array_equal(
        graphdae._corruption_strength(
            jax.random.PRNGKey(0),
            num_nodes=5,
            clean_rate=0.0,
            full_mask_rate=1.0,
        ),
        np.ones((5, 1)),
    )

  def test_reconstruction_error(self):
    target = jnp.array([[1.0, 0.0], [0.0, 2.0]])
    self.assertAlmostEqual(
        float(
            graphdae._reconstruction_error(
                target, target, row_weights=jnp.ones((2, 1))
            )
        ),
        0.0,
    )
    self.assertAlmostEqual(
        float(
            graphdae._reconstruction_error(
                -target / jnp.array([[1.0], [2.0]]),
                target / jnp.array([[1.0], [2.0]]),
                row_weights=jnp.ones((2, 1)),
            )
        ),
        0.5 * 2.0 + 0.5 * 4.0,
        places=4,
    )
    self.assertAlmostEqual(
        float(
            graphdae._reconstruction_error(
                -target / jnp.array([[1.0], [2.0]]),
                target / jnp.array([[1.0], [2.0]]),
                row_weights=jnp.array([[3.0], [0.0]]),
            )
        ),
        0.5 * 3.0 + 0.5 * 4.0,
        places=4,
    )


class GraphDAETest(absltest.TestCase):

  def test_forward_losses_and_embed(self):
    graphs = _make_graphs()
    config = _make_config("n1", [1.0, 0.5])
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    seed_idxs = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    batch = (graphs.embedded_graph, seed_idxs)
    params = _init(model, batch, graphs.feature_graph)
    self.assertCountEqual(
        params["params"],
        [
            "encoder",
            "mask_token",
            "feature_head",
            "neighbor_head_1",
            "neighbor_head_2",
        ],
    )

    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=True,
        rngs=_rngs(),
    )
    # n1 features: 2 numerical columns and a categorical with 10 values.
    self.assertEqual(output.recon.shape, (4, 12))
    self.assertEqual(output.target.shape, (4, 12))
    self.assertEqual(output.enc_rep.shape, (4, _DIMS))
    np.testing.assert_allclose(output.target.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(output.target[:, :2].std(axis=0), 1.0, rtol=1e-3)

    losses = config.compute_losses(output)
    self.assertEqual(losses.reconstruction, output.reconstruction_loss)
    variance_loss, covariance_loss = ssl_common.vicreg_loss(output.enc_rep)
    self.assertAlmostEqual(
        float(losses.variance),
        config.variance_regularization_weight * float(variance_loss),
        places=5,
    )
    self.assertAlmostEqual(
        float(losses.covariance),
        config.covariance_regularization_weight * float(covariance_loss),
        places=5,
    )
    metrics = config.compute_metrics(output)
    self.assertBetween(float(metrics.reconstruction_cosine), -1.0, 1.0)
    self.assertBetween(float(metrics.embedding_rank_ratio), 0.0, 1.0)

    # The embedding does not use the corruption random streams, and is
    # computed on the non-corrupted graph.
    embedding = model.apply(params, graphs.embedded_graph, method=model.embed)
    self.assertEqual(embedding.shape, (_NUM_NODES, _DIMS))
    self.assertTrue(np.all(np.isfinite(np.asarray(embedding))))

  def test_evaluation_without_corruption(self):
    graphs = _make_graphs()
    config = _make_config("n1", [], clean_rate=1.0, full_mask_rate=0.0)
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    seed_idxs = jnp.array([0, 2, 3], dtype=jnp.int32)
    batch = (graphs.embedded_graph, seed_idxs)
    params = _init(model, batch, graphs.feature_graph)
    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=False,
        rngs=_rngs(),
    )
    embedding = model.apply(params, graphs.embedded_graph, method=model.embed)
    np.testing.assert_allclose(output.enc_rep, embedding[seed_idxs], rtol=1e-5)
    head = params["params"]["feature_head"]
    np.testing.assert_allclose(
        output.recon, output.enc_rep @ head["kernel"] + head["bias"], rtol=1e-5
    )
    self.assertAlmostEqual(
        float(output.reconstruction_loss),
        float(
            graphdae._reconstruction_error(
                output.recon, output.target, row_weights=jnp.full((3, 1), 0.25)
            )
        ),
        places=5,
    )

  def test_evaluation_with_full_corruption(self):
    graphs = _make_graphs()
    config = _make_config("n1", [], clean_rate=0.0, full_mask_rate=1.0)
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    seed_idxs = jnp.array([0, 2, 3], dtype=jnp.int32)
    batch = (graphs.embedded_graph, seed_idxs)
    params = _init(model, batch, graphs.feature_graph)
    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=False,
        rngs=_rngs(),
    )
    n1 = graphs.embedded_graph.node_sets["n1"]
    masked_graph = dataclasses.replace(
        graphs.embedded_graph,
        node_sets={
            **graphs.embedded_graph.node_sets,
            "n1": dataclasses.replace(
                n1,
                features={
                    "embedding": jnp.broadcast_to(
                        params["params"]["mask_token"],
                        n1.features["embedding"].shape,
                    )
                },
            ),
        },
    )
    np.testing.assert_allclose(
        output.enc_rep,
        model.apply(params, masked_graph, method=model.embed)[seed_idxs],
        rtol=1e-5,
        atol=1e-6,
    )
    self.assertAlmostEqual(
        float(output.reconstruction_loss),
        float(
            graphdae._reconstruction_error(
                output.recon, output.target, row_weights=jnp.full((3, 1), 1.25)
            )
        ),
        places=5,
    )

  def test_metrics(self):
    graphs = _make_graphs()
    config = _make_config("n1", [1.0, 0.5])
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2, 3], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=False,
        rngs=_rngs(),
    )
    metrics = config.compute_metrics(output)
    recon = np.asarray(output.recon)
    target = np.asarray(output.target)
    cosine = (recon * target).sum(axis=1) / (
        np.linalg.norm(recon, axis=1) * np.linalg.norm(target, axis=1)
    )
    self.assertAlmostEqual(
        float(metrics.reconstruction_cosine), cosine.mean(), places=4
    )
    self.assertAlmostEqual(
        float(metrics.embedding_rank_ratio),
        float(ssl_common.effective_rank_ratio(output.enc_rep)),
        places=5,
    )
    self.assertAlmostEqual(
        float(metrics.target_rank_ratio),
        float(ssl_common.effective_rank_ratio(output.target)),
        places=5,
    )

  def test_single_seed_node(self):
    graphs = _make_graphs()
    model = _make_config("n1", [1.0, 0.5]).make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=True,
        rngs=_rngs(),
    )
    np.testing.assert_array_equal(output.target, np.zeros((1, 12)))
    self.assertTrue(np.isfinite(float(output.reconstruction_loss)))

  def test_neighbor_hop_weights(self):
    graphs = _make_graphs()
    model = _make_config("n1", [0.5, 0.2, 0.1]).make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2, 3], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    self.assertContainsSubset(
        ["neighbor_head_1", "neighbor_head_2", "neighbor_head_3"],
        params["params"],
    )
    self.assertEqual(
        params["params"]["neighbor_head_1"]["kernel"].shape, (_DIMS, 15)
    )
    self.assertEqual(
        params["params"]["neighbor_head_2"]["kernel"].shape, (_DIMS, 27)
    )
    self.assertEqual(
        params["params"]["neighbor_head_3"]["kernel"].shape, (_DIMS, 30)
    )

    feature_loss = _reconstruction_loss(_make_config("n1", []), graphs)
    self.assertAlmostEqual(
        _reconstruction_loss(_make_config("n1", [0.0]), graphs),
        feature_loss,
        places=5,
    )
    one_hop_loss = _reconstruction_loss(_make_config("n1", [1.0]), graphs)
    self.assertGreater(one_hop_loss, feature_loss)
    self.assertAlmostEqual(
        _reconstruction_loss(_make_config("n1", [3.0]), graphs) - feature_loss,
        3.0 * (one_hop_loss - feature_loss),
        places=4,
    )
    self.assertGreater(
        _reconstruction_loss(_make_config("n1", [1.0, 1.0]), graphs),
        one_hop_loss,
    )

  def test_evaluation_only_depends_on_masking_rng(self):
    graphs = _make_graphs()
    model = _make_config("n1", [1.0, 0.5]).make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)

    def evaluate(masking_seed: int) -> jax.Array:
      return model.apply(
          params,
          batch,
          feature_graph=graphs.feature_graph,
          training=False,
          rngs={"masking": jax.random.PRNGKey(masking_seed)},
      ).reconstruction_loss

    self.assertEqual(float(evaluate(0)), float(evaluate(0)))
    self.assertNotEqual(float(evaluate(0)), float(evaluate(1)))

  def test_target_nodeset_without_incoming_features(self):
    """Reconstructs the features of n2 and its 1-hop and 2-hop neighbors."""
    graphs = _make_graphs()
    model = _make_config("n2", [1.0, 0.5]).make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=True,
        rngs=_rngs(),
    )
    # n2 has a single categorical feature with 3 values.
    self.assertEqual(output.target.shape, (3, 3))
    # Hop 1 reaches n1 (12 cols); hop 2 reaches n1 via n1-n1 (12) and n2 (3).
    self.assertEqual(
        params["params"]["neighbor_head_1"]["kernel"].shape, (_DIMS, 12)
    )
    self.assertEqual(
        params["params"]["neighbor_head_2"]["kernel"].shape, (_DIMS, 15)
    )
    self.assertTrue(np.isfinite(float(output.reconstruction_loss)))

  def test_bipartite_empty_hop_1_reconstructs_hop_2(self):
    """Skips hop 1 when direct neighbors lack features, but keeps hop 2."""
    graphs = _make_graphs()
    graphs.feature_schema.node_sets["n1"].features.clear()
    with log.capture_logs() as logs:
      model = _make_config("n2", [1.0, 0.5]).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )
    # Hop 2 reaches n2 via n2 -> n1 -> n2, so no warning is logged.
    self.assertEmpty(logs)
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    self.assertCountEqual(
        params["params"],
        ["encoder", "mask_token", "feature_head", "neighbor_head_2"],
    )
    self.assertEqual(
        params["params"]["neighbor_head_2"]["kernel"].shape, (_DIMS, 3)
    )

  def test_no_reachable_neighbor_features_warns(self):
    """Warns and reconstructs only node features when no hop has features."""
    graphs = _make_graphs()
    graphs.feature_schema.node_sets["n1"].features.clear()
    # With only 1 hop, n2 only reaches featureless n1.
    with log.capture_logs() as logs:
      model = _make_config("n2", [1.0]).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )
    self.assertLen(logs, 1)
    self.assertIn("neighbor_hop_weights is ignored", logs[0].text)
    with log.capture_logs() as logs:
      _make_config("n2", []).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )
    self.assertEmpty(logs)
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    self.assertCountEqual(
        params["params"], ["encoder", "mask_token", "feature_head"]
    )

  def test_loss_decreases_with_training(self):
    graphs = _make_graphs()
    config = _make_config("n1", [1.0, 0.5])
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (
        graphs.embedded_graph,
        jnp.arange(_NUM_NODES - 1, dtype=jnp.int32),
    )
    params = _init(model, batch, graphs.feature_graph)

    def loss_fn(params: Mapping[str, Any]) -> jax.Array:
      output = model.apply(
          params,
          batch,
          feature_graph=graphs.feature_graph,
          training=False,
          rngs=_rngs(),
      )
      return graphdae.compute_losses(output, config).total()

    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(params)
    initial_loss = float(loss_fn(params))
    for _ in range(30):
      grads = jax.grad(loss_fn)(params)
      updates, opt_state = optimizer.update(grads, opt_state)
      params = optax.apply_updates(params, updates)
    self.assertLess(float(loss_fn(params)), initial_loss)

  def test_serialization(self):
    config = _make_config("n1", [2.0, 0.5, 0.25])
    test_util.assert_are_equal(
        self,
        config,
        graphdae.GraphDAEConfig.from_json(config.to_json()),
    )

  def test_architecture(self):
    config = _make_config("n1", [2.0, 0.5])
    self.assertEqual(config.get_gnn_dims(), _DIMS)
    self.assertEqual(config.encoder_config().num_layers, 1)
    architecture = config.architecture()
    self.assertStartsWith(
        architecture,
        "SoftMaskNodeFeatures(nodeset='n1', clean_rate=0.15,"
        " full_mask_rate=0.35)\nDropEdges(drop_rate=0.2)\nEncoder GNN Block"
        " x1:\n",
    )
    self.assertEndsWith(
        architecture,
        "\nLinear reconstruction heads: features, neighbors at hop 1"
        " (weight=2.0), neighbors at hop 2 (weight=0.5)",
    )

  def test_invalid_config_raises(self):
    graphs = _make_graphs()
    with self.assertRaisesRegex(ValueError, "clean_rate and full_mask_rate"):
      _make_config("n1", [1.0, 0.5], clean_rate=0.6, full_mask_rate=0.6)
    with self.assertRaisesRegex(ValueError, "clean_rate and full_mask_rate"):
      _make_config("n1", [1.0, 0.5], clean_rate=-0.1)
    with self.assertRaisesRegex(ValueError, "clean_rate and full_mask_rate"):
      _make_config("n1", [1.0, 0.5], clean_rate=float("nan"))
    with self.assertRaisesRegex(ValueError, "clean_rate and full_mask_rate"):
      _make_config("n1", [1.0, 0.5], full_mask_rate=float("nan"))
    with self.assertRaisesRegex(ValueError, "cannot be negative"):
      _make_config("n1", [1.0, -0.5])
    with self.assertRaisesRegex(ValueError, "cannot be negative"):
      _make_config("n1", [1.0, float("nan")])
    with self.assertRaisesRegex(ValueError, "'unknown' not found"):
      _make_config("unknown", [1.0, 0.5]).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )
    with self.assertRaisesRegex(ValueError, "num_encoder_layers"):
      dataclasses.replace(_make_config("n1", [1.0]), num_encoder_layers=0)
    with self.assertRaisesRegex(ValueError, "drop_edge_rate"):
      _make_config("n1", [1.0], drop_edge_rate=1.1)
    for bad_weight in (-0.1, float("nan")):
      with self.assertRaisesRegex(ValueError, "variance_regularization_weight"):
        _make_config("n1", [1.0], variance_regularization_weight=bad_weight)
      with self.assertRaisesRegex(
          ValueError, "covariance_regularization_weight"
      ):
        _make_config("n1", [1.0], covariance_regularization_weight=bad_weight)
    with self.assertRaisesRegex(ValueError, "max_categorical_target_dims"):
      _make_config("n1", [1.0], max_categorical_target_dims=0)

  def test_featureless_target_nodeset_reconstructs_neighbors(self):
    """Omits feature_head and reconstructs neighbor hops for featureless target."""
    graphs = _make_graphs()
    graphs.feature_schema.node_sets["n2"].features.clear()
    config = _make_config("n2", [1.0, 0.5])
    model = config.make(
        graphs.embedded_schema, feature_schema=graphs.feature_schema
    )
    batch = (graphs.embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, graphs.feature_graph)
    self.assertCountEqual(
        params["params"],
        ["encoder", "mask_token", "neighbor_head_1", "neighbor_head_2"],
    )
    self.assertEqual(
        params["params"]["neighbor_head_1"]["kernel"].shape, (_DIMS, 12)
    )
    self.assertEqual(
        params["params"]["neighbor_head_2"]["kernel"].shape, (_DIMS, 12)
    )

    output = model.apply(
        params,
        batch,
        feature_graph=graphs.feature_graph,
        training=True,
        rngs=_rngs(),
    )
    # Metrics fall back to the first reconstructed neighbor hop (n1, 12 cols).
    self.assertEqual(output.recon.shape, (3, 12))
    self.assertEqual(output.target.shape, (3, 12))
    self.assertTrue(np.isfinite(float(output.reconstruction_loss)))

    metrics = graphdae.compute_metrics(output)
    self.assertTrue(np.isfinite(float(metrics.reconstruction_cosine)))
    self.assertTrue(np.isfinite(float(metrics.reconstruction_relative_error)))
    self.assertTrue(np.isfinite(float(metrics.embedding_rank_ratio)))

    def loss_fn(p: Mapping[str, Any]) -> jax.Array:
      out = model.apply(
          p,
          batch,
          feature_graph=graphs.feature_graph,
          training=False,
          rngs=_rngs(),
      )
      return graphdae.compute_losses(out, config).total()

    grads = jax.grad(loss_fn)(params)
    self.assertTrue(
        all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
    )
    embeddings = model.apply(params, graphs.embedded_graph, method=model.embed)
    self.assertEqual(embeddings.shape, (_NUM_NODES, _DIMS))

  def test_featureless_target_with_featureless_hop_1_reconstructs_hop_2(self):
    """Reconstructs hop 2 when both target and 1-hop neighbors are featureless."""
    feature_graph, feature_schema = _make_chain_graph()
    feature_schema.node_sets["a"].features.clear()
    embedded_schema = preprocess.EmbedGraphConfig().output_schema(
        feature_schema
    )
    for nodeset_schema in embedded_schema.node_sets.values():
      nodeset_schema.features["embedding"].shape = (_DIMS,)
    rng = np.random.RandomState(42)
    embedded_node_sets = {}
    for nodeset_name, nodeset in feature_graph.node_sets.items():
      assert nodeset.num_nodes is not None
      embedding = rng.randn(nodeset.num_nodes, _DIMS).astype(np.float32)
      embedding[-1] = 0.0
      embedded_node_sets[nodeset_name] = jax_graph_lib.JaxInMemoryNodeSet(
          features={"embedding": jnp.asarray(embedding)},
          num_nodes=nodeset.num_nodes,
      )
    embedded_graph = jax_graph_lib.JaxInMemoryGraph(
        node_sets=embedded_node_sets, edge_sets=feature_graph.edge_sets
    )
    model = _make_config("a", [1.0, 2.0]).make(
        embedded_schema, feature_schema=feature_schema
    )
    batch = (embedded_graph, jnp.array([0, 1, 2], dtype=jnp.int32))
    params = _init(model, batch, feature_graph)
    self.assertCountEqual(
        params["params"],
        ["encoder", "mask_token", "neighbor_head_2"],
    )
    output = model.apply(
        params,
        batch,
        feature_graph=feature_graph,
        training=False,
        rngs=_rngs(),
    )
    # Hop 2 reaches c (1 col), which also backs output.recon and output.target.
    self.assertEqual(output.recon.shape, (3, 1))
    self.assertEqual(output.target.shape, (3, 1))
    self.assertTrue(np.isfinite(float(output.reconstruction_loss)))

  def _embed_for_test(self, feature_graph, feature_schema):
    schema = preprocess.EmbedGraphConfig().output_schema(feature_schema)
    for nodeset_schema in schema.node_sets.values():
      nodeset_schema.features["embedding"].shape = (_DIMS,)
    rng = np.random.RandomState(42)
    node_sets = {
        nodeset_name: jax_graph_lib.JaxInMemoryNodeSet(
            features={"embedding": jnp.asarray(
                rng.randn(nodeset.num_nodes, _DIMS).astype(np.float32))},
            num_nodes=nodeset.num_nodes)
        for nodeset_name, nodeset in feature_graph.node_sets.items()
    }
    return jax_graph_lib.JaxInMemoryGraph(
        node_sets, feature_graph.edge_sets), schema

  def test_predict_reconstruction_errors_parity_subset_and_empty(self):
    feature_graph, feature_schema = _make_two_relation_graph()
    embedded_graph, embedded_schema = self._embed_for_test(
        feature_graph, feature_schema
    )
    config = _make_config("t", [1.0, 0.5])
    model = config.make(embedded_schema, feature_schema=feature_schema)
    all_indices = jnp.array([0, 1, 2], dtype=jnp.int32)
    params = _init(model, (embedded_graph, all_indices), feature_graph)
    all_embeddings = model.apply(params, embedded_graph, method=model.embed)

    def compute_errors(embeddings, seed_indices):
      return model.apply(
          params,
          embeddings,
          feature_graph=feature_graph,
          seed_idxs=seed_indices,
          method=model.predict_reconstruction_errors,
      )

    all_errors = compute_errors(all_embeddings, all_indices)
    targets = graphdae._compute_targets(
        feature_graph,
        feature_schema,
        all_indices,
        "t",
        num_hops=2,
        max_categorical_dims=config.max_categorical_target_dims,
    )
    algorithm_params = params["params"]

    def head_error(head_name, target):
      prediction = (
          all_embeddings @ algorithm_params[head_name]["kernel"]
          + algorithm_params[head_name]["bias"]
      )
      return graphdae._per_node_reconstruction_error(prediction, target)

    assert targets.features is not None
    expected = head_error("feature_head", targets.features) + sum(
        hop_weight * head_error(f"neighbor_head_{hop_index + 1}", neighbor_mean)
        for hop_index, (hop_weight, neighbor_mean) in enumerate(
            zip([1.0, 0.5], targets.neighbor_means)
        )
        if neighbor_mean is not None
    )
    np.testing.assert_allclose(all_errors, expected, rtol=1e-5, atol=1e-6)
    subset_indices = jnp.array([0, 2], dtype=jnp.int32)
    np.testing.assert_allclose(
        compute_errors(all_embeddings[subset_indices], subset_indices),
        all_errors[subset_indices],
        rtol=1e-5,
        atol=1e-6,
    )
    self.assertEqual(
        compute_errors(
            all_embeddings[:0], jnp.array([], dtype=jnp.int32)
        ).shape,
        (0,),
    )

  def test_predict_reconstruction_errors_featureless_target_and_skipped_hop(
      self,
  ):
    feature_graph, feature_schema = _make_chain_graph()
    feature_schema.node_sets["a"].features.clear()
    embedded_graph, embedded_schema = self._embed_for_test(
        feature_graph, feature_schema
    )
    model = _make_config(
        "a", [1.0, 2.0], clean_rate=1.0, full_mask_rate=0.0, drop_edge_rate=0.0
    ).make(embedded_schema, feature_schema=feature_schema)
    seed_indices = jnp.array([0, 1], dtype=jnp.int32)
    params = _init(model, (embedded_graph, seed_indices), feature_graph)
    embeddings = model.apply(params, embedded_graph, method=model.embed)[
        seed_indices
    ]
    errors = model.apply(
        params,
        embeddings,
        feature_graph=feature_graph,
        seed_idxs=seed_indices,
        method=model.predict_reconstruction_errors,
    )
    output = model.apply(
        params,
        (embedded_graph, seed_indices),
        feature_graph=feature_graph,
        training=False,
        rngs=_rngs(),
    )
    self.assertAlmostEqual(
        float(jnp.mean(errors)), float(output.reconstruction_loss), places=5
    )

  def test_no_reconstructible_features_raises(self):
    graphs = _make_graphs()
    graphs.feature_schema.node_sets["n2"].features.clear()
    # Featureless target with no neighbor hops configured cannot train.
    with self.assertRaisesRegex(ValueError, "Neither the target nodeset"):
      _make_config("n2", []).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )
    # Featureless target with all reachable neighbors also featureless.
    graphs.feature_schema.node_sets["n1"].features.clear()
    with self.assertRaisesRegex(ValueError, "Neither the target nodeset"):
      _make_config("n2", [1.0, 0.5]).make(
          graphs.embedded_schema, feature_schema=graphs.feature_schema
      )


if __name__ == "__main__":
  absltest.main()

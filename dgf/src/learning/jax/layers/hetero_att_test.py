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

"""Tests for the heterogeneous graph transformer layer."""

import dataclasses
from absl.testing import absltest
from absl.testing import parameterized
import dataclasses_json
from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import jax as io_jax
from dgf.src.learning.jax.layers import hetero_att
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from dgf.src.transform import merge as merge_lib
from dgf.src.util import test_util
from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

Config = hetero_att.HeterogeneousGraphTransformerConfig

DIMS = 16


def _make_schema() -> schema_lib.GraphSchema:
  emb = schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.FLOAT_32,
      semantic=schema_lib.FeatureSemantic.EMBEDDING,
      shape=(DIMS,),
  )
  return schema_lib.GraphSchema(
      node_sets={
          "n1": schema_lib.NodeSchema(features={"embedding": emb}),
          "n2": schema_lib.NodeSchema(features={"embedding": emb}),
      },
      edge_sets={
          "e1": schema_lib.EdgeSchema(source="n1", target="n2"),
          "e2": schema_lib.EdgeSchema(source="n2", target="n2"),
      },
  )


def _make_np_graph(
    num_n1_nodes: int,
    num_n2_nodes: int,
    e1_edges: tuple[list[int], list[int]],
    e2_edges: tuple[list[int], list[int]],
    seed: int,
) -> in_memory_graph.InMemoryGraph:
  rng = np.random.default_rng(seed)
  return in_memory_graph.InMemoryGraph(
      node_sets={
          "n1": in_memory_graph.InMemoryNodeSet(
              num_nodes=num_n1_nodes,
              features={
                  "embedding": rng.standard_normal((num_n1_nodes, DIMS)).astype(
                      np.float32
                  )
              },
          ),
          "n2": in_memory_graph.InMemoryNodeSet(
              num_nodes=num_n2_nodes,
              features={
                  "embedding": rng.standard_normal((num_n2_nodes, DIMS)).astype(
                      np.float32
                  )
              },
          ),
      },
      edge_sets={
          "e1": in_memory_graph.InMemoryEdgeSet(
              adjacency=np.array(e1_edges, dtype=np.int32).reshape(2, -1)
          ),
          "e2": in_memory_graph.InMemoryEdgeSet(
              adjacency=np.array(e2_edges, dtype=np.int32).reshape(2, -1)
          ),
      },
  )


def _make_merged_samples():
  schema = _make_schema()
  # Sample 0: 2 n1 nodes, 3 n2 nodes.
  sample_0 = _make_np_graph(
      num_n1_nodes=2,
      num_n2_nodes=3,
      e1_edges=([0, 1], [0, 2]),
      e2_edges=([0, 1], [1, 2]),
      seed=1,
  )
  # Sample 1: 0 n1 nodes (empty nodeset), 2 n2 nodes.
  sample_1 = _make_np_graph(
      num_n1_nodes=0,
      num_n2_nodes=2,
      e1_edges=([], []),
      e2_edges=([0], [1]),
      seed=2,
  )
  # Sample 2: 3 n1 nodes (with disconnected node 2), 1 n2 node.
  sample_2 = _make_np_graph(
      num_n1_nodes=3,
      num_n2_nodes=1,
      e1_edges=([0, 1], [0, 0]),
      e2_edges=([], []),
      seed=3,
  )
  padding = padding_lib.Padding(
      node_sets={
          "n1": padding_lib.NodeSetPadding(num_nodes=8),
          "n2": padding_lib.NodeSetPadding(num_nodes=9),
      },
      edge_sets={
          "e1": padding_lib.EdgeSetPadding(num_edges=7),
          "e2": padding_lib.EdgeSetPadding(num_edges=6),
      },
  )
  samples = [sample_0, sample_1, sample_2]
  merged_np, offsets_np = merge_lib.GraphMerger(schema, padding=padding)(
      samples
  )
  merged_jax, offsets_jax = io_jax.graph_and_arrays_to_jax(
      merged_np, offsets_np, may_alias=False
  )
  jax_samples = [io_jax.graph_to_jax_graph(sample) for sample in samples]
  return schema, jax_samples, merged_jax, offsets_jax


def _single_sample_offsets(
    schema: schema_lib.GraphSchema,
    graph: jax_in_memory_graph.JaxInMemoryGraph,
) -> dict[str, jax.Array]:
  """Returns the merge offsets of a graph with one sample and no padding."""
  return {
      nodeset_name: jnp.array([0, graph.node_sets[nodeset_name].num_nodes])
      for nodeset_name in schema.node_sets
  }


def _non_zero_bias_variables(variables):
  """Sets non-zero spatial and relation bias params so bias paths are active."""
  params = dict(variables["params"])
  if "spatial_distance_bias" in params:
    shape = params["spatial_distance_bias"].shape
    params["spatial_distance_bias"] = jnp.linspace(
        -0.5, 0.7, int(np.prod(shape)), dtype=jnp.float32
    ).reshape(shape)
  for key in list(params):
    if key.startswith("rel_bias_"):
      shape = params[key].shape
      offset = 0.25 if key.endswith("_fwd") else -0.35
      params[key] = jnp.linspace(
          offset, offset + 0.4, shape[0], dtype=jnp.float32
      )
  return {"params": params}


def _with_changed_embedding(
    graph: jax_in_memory_graph.JaxInMemoryGraph,
    nodeset_name: str,
    node_idx: int,
) -> jax_in_memory_graph.JaxInMemoryGraph:
  """Returns the graph with another embedding for one node."""
  nodeset = graph.node_sets[nodeset_name]
  # Not proportional to the replaced embedding: The pre-attention RMSNorm would
  # remove a rescaling.
  embedding = (
      nodeset.features["embedding"]
      .at[node_idx]
      .set(jnp.linspace(-2.0, 2.0, DIMS, dtype=jnp.float32))
  )
  return dataclasses.replace(
      graph,
      node_sets={
          **graph.node_sets,
          nodeset_name: dataclasses.replace(
              nodeset, features={**nodeset.features, "embedding": embedding}
          ),
      },
  )


def _embedding_change(
    graph_a: jax_in_memory_graph.JaxInMemoryGraph,
    graph_b: jax_in_memory_graph.JaxInMemoryGraph,
    nodeset_name: str,
    node_idx: int,
) -> float:
  """Returns the largest embedding difference of a node between two graphs."""
  embedding_a = graph_a.node_sets[nodeset_name].features["embedding"][node_idx]
  embedding_b = graph_b.node_sets[nodeset_name].features["embedding"][node_idx]
  return float(jnp.max(jnp.abs(embedding_a - embedding_b)))


class ShortestPathDistanceTest(absltest.TestCase):

  def test_path_and_disconnected_graph(self):
    # Path 0 - 1 - 2 - 3, plus isolated node 4.
    distances = hetero_att._compute_shortest_path_distances(
        edge_source=jnp.array([0, 1, 1, 2, 2, 3], dtype=jnp.int32),
        edge_target=jnp.array([1, 0, 2, 1, 3, 2], dtype=jnp.int32),
        num_nodes=5,
        max_distance=2,
    )
    expected = np.array(
        [
            [0, 1, 2, 3, 3],
            [1, 0, 1, 2, 3],
            [2, 1, 0, 1, 3],
            [3, 2, 1, 0, 3],
            [3, 3, 3, 3, 0],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(np.asarray(distances), expected)


class HeterogeneousGraphTransformerTest(parameterized.TestCase):

  def test_other_node_features_are_kept(self):
    schema = _make_schema()
    graph = io_jax.graph_to_jax_graph(
        _make_np_graph(
            num_n1_nodes=3,
            num_n2_nodes=4,
            e1_edges=([0, 1, 2], [0, 1, 3]),
            e2_edges=([0, 1], [1, 2]),
            seed=0,
        )
    )
    # Add an extra unrelated feature to verify it is preserved untouched.
    extra_feature = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    graph = dataclasses.replace(
        graph,
        node_sets={
            **graph.node_sets,
            "n2": dataclasses.replace(
                graph.node_sets["n2"],
                features={
                    **graph.node_sets["n2"].features,
                    "f1": extra_feature,
                },
            ),
        },
    )
    layer = Config(dims=DIMS, num_heads=4, max_spatial_distance=3).make(schema)
    offsets = _single_sample_offsets(schema, graph)
    variables = layer.init(
        jax.random.PRNGKey(0), graph, training=False, merge_offsets=offsets
    )
    output = layer.apply(
        variables, graph, training=False, merge_offsets=offsets
    )

    np.testing.assert_array_equal(
        np.asarray(output.node_sets["n2"].features["f1"]),
        np.asarray(extra_feature),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="spd_and_rel",
          max_spatial_distance=3,
          use_relation_bias=True,
      ),
      dict(
          testcase_name="spd_only",
          max_spatial_distance=3,
          use_relation_bias=False,
      ),
      dict(
          testcase_name="rel_only",
          max_spatial_distance=None,
          use_relation_bias=True,
      ),
      dict(
          testcase_name="no_bias",
          max_spatial_distance=None,
          use_relation_bias=False,
      ),
  )
  def test_merged_batch_matches_individual_samples(
      self,
      max_spatial_distance: int | None,
      use_relation_bias: bool,
  ):
    schema, jax_samples, merged_jax, offsets_jax = _make_merged_samples()
    layer = Config(
        dims=DIMS,
        num_heads=4,
        dropout_rate=0.0,
        max_spatial_distance=max_spatial_distance,
        use_relation_bias=use_relation_bias,
    ).make(schema)
    variables = layer.init(
        jax.random.PRNGKey(7),
        merged_jax,
        training=False,
        merge_offsets=offsets_jax,
    )
    variables = _non_zero_bias_variables(variables)

    merged_out = layer.apply(
        variables, merged_jax, training=False, merge_offsets=offsets_jax
    )
    for sample_idx, sample in enumerate(jax_samples):
      expected = layer.apply(
          variables,
          sample,
          training=False,
          merge_offsets=_single_sample_offsets(schema, sample),
      )
      for nodeset_name in ("n1", "n2"):
        start = int(offsets_jax[nodeset_name][sample_idx])
        end = int(offsets_jax[nodeset_name][sample_idx + 1])
        actual_slice = merged_out.node_sets[nodeset_name].features["embedding"][
            start:end
        ]
        expected_slice = expected.node_sets[nodeset_name].features["embedding"]
        np.testing.assert_allclose(
            np.asarray(actual_slice), np.asarray(expected_slice), atol=1e-5
        )

  def test_padding_invariance_and_empty_trailing_sample(self):
    schema, _, merged_jax, offsets_jax = _make_merged_samples()
    # Append an empty trailing sample (like a split sub-batch padded to static
    # batch size).
    offsets_with_empty = {
        name: jnp.concatenate([offsets, offsets[-1:]])
        for name, offsets in offsets_jax.items()
    }
    layer = Config(
        dims=DIMS,
        num_heads=4,
        dropout_rate=0.0,
        max_spatial_distance=3,
        use_relation_bias=True,
    ).make(schema)
    variables = layer.init(
        jax.random.PRNGKey(3),
        merged_jax,
        training=False,
        merge_offsets=offsets_with_empty,
    )
    variables = _non_zero_bias_variables(variables)

    # Corrupt sentinel node embeddings with large values.
    corrupted_node_sets = {}
    for name, nodeset in merged_jax.node_sets.items():
      num_real = int(offsets_with_empty[name][-1])
      emb = nodeset.features["embedding"].at[num_real:].set(1e6)
      corrupted_node_sets[name] = dataclasses.replace(
          nodeset, features={"embedding": emb}
      )
    corrupted_graph = dataclasses.replace(
        merged_jax, node_sets=corrupted_node_sets
    )

    out_clean = layer.apply(
        variables, merged_jax, training=False, merge_offsets=offsets_with_empty
    )
    out_corrupt = layer.apply(
        variables,
        corrupted_graph,
        training=False,
        merge_offsets=offsets_with_empty,
    )

    for name in ("n1", "n2"):
      num_real = int(offsets_with_empty[name][-1])
      np.testing.assert_allclose(
          np.asarray(out_clean.node_sets[name].features["embedding"]),
          np.asarray(out_corrupt.node_sets[name].features["embedding"]),
          atol=1e-5,
      )
      # Sentinel outputs must be exactly zero.
      np.testing.assert_array_equal(
          np.asarray(
              out_corrupt.node_sets[name].features["embedding"][num_real:]
          ),
          0.0,
      )

  def test_all_to_all_reaches_disconnected_nodes_within_sample(self):
    schema = _make_schema()
    # Two n1 nodes and two n2 nodes with NO edges at all.
    graph = io_jax.graph_to_jax_graph(
        _make_np_graph(2, 2, ([], []), ([], []), seed=5)
    )
    layer = Config(
        dims=DIMS,
        num_heads=4,
        dropout_rate=0.0,
        max_spatial_distance=None,
        use_relation_bias=False,
    ).make(schema)
    offsets = _single_sample_offsets(schema, graph)
    variables = layer.init(
        jax.random.PRNGKey(0), graph, training=False, merge_offsets=offsets
    )
    out = layer.apply(variables, graph, training=False, merge_offsets=offsets)
    out_changed = layer.apply(
        variables,
        _with_changed_embedding(graph, "n1", 0),
        training=False,
        merge_offsets=offsets,
    )

    # Changing n1[0] must affect disconnected n2[1] via global attention.
    self.assertGreater(_embedding_change(out, out_changed, "n2", 1), 1e-4)

  @parameterized.named_parameters(
      dict(
          testcase_name="forward",
          direction="fwd",
          changed_nodeset="n2",
          unchanged_nodeset="n1",
      ),
      dict(
          testcase_name="reverse",
          direction="rev",
          changed_nodeset="n1",
          unchanged_nodeset="n2",
      ),
  )
  def test_directed_relation_bias_and_duplicate_edge_idempotence(
      self, direction: str, changed_nodeset: str, unchanged_nodeset: str
  ):
    schema = _make_schema()
    single_edge_graph = io_jax.graph_to_jax_graph(
        _make_np_graph(2, 2, ([0], [0]), ([], []), seed=9)
    )
    dup_edge_graph = io_jax.graph_to_jax_graph(
        _make_np_graph(2, 2, ([0, 0, 0], [0, 0, 0]), ([], []), seed=9)
    )
    layer = Config(
        dims=DIMS,
        num_heads=4,
        dropout_rate=0.0,
        max_spatial_distance=None,
        use_relation_bias=True,
    ).make(schema)
    offsets = _single_sample_offsets(schema, single_edge_graph)
    variables = layer.init(
        jax.random.PRNGKey(0),
        single_edge_graph,
        training=False,
        merge_offsets=offsets,
    )

    # Set the relation bias of one direction of the edge n1[0] -> n2[0]. The
    # other relation biases keep their zero initialization.
    biased = {
        "params": {
            **variables["params"],
            f"rel_bias_e1_{direction}": jnp.full((4,), 2.0, dtype=jnp.float32),
        }
    }
    out_zero = layer.apply(
        variables, single_edge_graph, training=False, merge_offsets=offsets
    )
    out_biased = layer.apply(
        biased, single_edge_graph, training=False, merge_offsets=offsets
    )
    out_dup = layer.apply(
        biased, dup_edge_graph, training=False, merge_offsets=offsets
    )

    # The forward bias applies when the edge target n2[0] attends to the edge
    # source n1[0], and the reverse bias when n1[0] attends to n2[0]. The
    # attention logits of the other node of the edge get no bias.
    self.assertGreater(
        _embedding_change(out_zero, out_biased, changed_nodeset, 0), 1e-3
    )
    self.assertLess(
        _embedding_change(out_zero, out_biased, unchanged_nodeset, 0), 1e-6
    )

    # Parallel duplicate edges produce identical output to a single edge.
    for name in ("n1", "n2"):
      np.testing.assert_allclose(
          np.asarray(out_biased.node_sets[name].features["embedding"]),
          np.asarray(out_dup.node_sets[name].features["embedding"]),
          atol=1e-6,
      )

  def test_spatial_bias_follows_edges_in_both_directions(self):
    schema = _make_schema()
    # n1[0] -> n2[0] -> n2[1], and n2[2] without edges.
    graph = io_jax.graph_to_jax_graph(
        _make_np_graph(1, 3, ([0], [0]), ([0], [1]), seed=13)
    )
    layer = Config(
        dims=DIMS,
        num_heads=4,
        dropout_rate=0.0,
        max_spatial_distance=1,
        use_relation_bias=False,
    ).make(schema)
    offsets = _single_sample_offsets(schema, graph)
    variables = layer.init(
        jax.random.PRNGKey(0), graph, training=False, merge_offsets=offsets
    )
    self.assertEqual(variables["params"]["spatial_distance_bias"].shape, (4, 3))
    # The bias is indexed by the distances 0 (self), 1, and 2 (farther or
    # unreachable): Block the attention between the nodes farther than one edge.
    variables = {
        "params": {
            **variables["params"],
            "spatial_distance_bias": jnp.array(
                [[0.0, 0.0, -1e9]] * 4, dtype=jnp.float32
            ),
        }
    }
    out = layer.apply(variables, graph, training=False, merge_offsets=offsets)
    out_changed = layer.apply(
        variables,
        _with_changed_embedding(graph, "n2", 0),
        training=False,
        merge_offsets=offsets,
    )

    # n1[0] reaches n2[0] along its edge, and n2[1] reaches n2[0] against its
    # edge. n2[2] does not reach n2[0].
    self.assertGreater(_embedding_change(out, out_changed, "n1", 0), 1e-4)
    self.assertGreater(_embedding_change(out, out_changed, "n2", 1), 1e-4)
    self.assertLess(_embedding_change(out, out_changed, "n2", 2), 1e-6)

  def test_interleaved_with_gat_and_jit(self):
    schema, _, merged_jax, offsets_jax = _make_merged_samples()

    class InterleavedModel(nn.Module):

      @nn.compact
      def __call__(self, graph, merge_offsets, training: bool):
        graph = hetero_gnn.HeterogeneousGraphConvolutionConfig.gatv2(
            dims=DIMS, num_heads=4, dropout_rate=0.1
        ).make(schema, name="gat_0")(graph, training=training)
        graph = Config(
            dims=DIMS, num_heads=4, dropout_rate=0.1, max_spatial_distance=3
        ).make(schema, name="gt_0")(
            graph, training=training, merge_offsets=merge_offsets
        )
        graph = hetero_gnn.HeterogeneousGraphConvolutionConfig.gatv2(
            dims=DIMS, num_heads=4, dropout_rate=0.1
        ).make(schema, name="gat_1")(graph, training=training)
        return graph

    model = InterleavedModel()
    variables = model.init(
        {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
        merged_jax,
        offsets_jax,
        training=True,
    )

    @jax.jit
    def step(params, graph, offsets):
      def loss_fn(p):
        out = model.apply(
            p,
            graph,
            offsets,
            training=True,
            rngs={"dropout": jax.random.PRNGKey(2)},
        )
        return jnp.sum(out.node_sets["n2"].features["embedding"] ** 2)

      return jax.value_and_grad(loss_fn)(params)

    loss, grads = step(variables, merged_jax, offsets_jax)
    self.assertTrue(bool(jnp.isfinite(loss)))
    for leaf in jax.tree_util.tree_leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_zero_edgeset_schema(self):
    emb = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.FLOAT_32,
        semantic=schema_lib.FeatureSemantic.EMBEDDING,
        shape=(DIMS,),
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={"embedding": emb})},
        edge_sets={},
    )
    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "n1": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=4,
                features={"embedding": jnp.ones((4, DIMS), dtype=jnp.float32)},
            )
        },
        edge_sets={},
    )
    layer = Config(dims=DIMS, num_heads=4, dropout_rate=0.0).make(schema)
    offsets = _single_sample_offsets(schema, graph)
    variables = layer.init(
        jax.random.PRNGKey(0), graph, training=False, merge_offsets=offsets
    )
    output = layer.apply(
        variables, graph, training=False, merge_offsets=offsets
    )
    self.assertEqual(
        output.node_sets["n1"].features["embedding"].shape, (4, DIMS)
    )

  def test_serialization_and_architecture(self):
    @dataclasses_json.dataclass_json
    @dataclasses.dataclass
    class Wrapper:
      layer: Config = layer_registry.field()

    config = Config(
        dims=32,
        num_heads=4,
        dropout_rate=0.2,
        max_spatial_distance=4,
        use_relation_bias=True,
        post=standard.modern_residual_mlp(dims=32, dropout_rate=0.2),
    )
    restored = Wrapper.from_json(Wrapper(layer=config).to_json())
    test_util.assert_are_equal(self, restored.layer, config)
    default_post_config = Config(dims=32, num_heads=4)
    test_util.assert_are_equal(
        self,
        Wrapper.from_json(Wrapper(layer=default_post_config).to_json()).layer,
        default_post_config,
    )
    self.assertEqual(
        config.architecture(),
        "X = ...\n"
        "Norm(rms_norm)\n"
        "GraphTransformerAttention(heads=4, dims=32,"
        " max_spatial_distance=4, relation_bias=True)\n"
        "Dropout(0.2)\n"
        "Residual(X)\n"
        "# Post Attention\n"
        "X = ...\n"
        "Norm(rms_norm)\n"
        "Dense(128)\n"
        "Activation(silu)\n"
        "Dense(32)\n"
        "Dropout(0.2)\n"
        "Residual(X)",
    )

  def test_default_post_follows_replaced_dims_and_dropout_rate(self):
    config = Config(dims=32, num_heads=4, dropout_rate=0.2)

    test_util.assert_are_equal(
        self,
        dataclasses.replace(config, dims=64).resolved_post(),
        standard.modern_residual_mlp(dims=64, dropout_rate=0.2),
    )
    test_util.assert_are_equal(
        self,
        dataclasses.replace(config, dropout_rate=0.0).resolved_post(),
        standard.modern_residual_mlp(dims=32, dropout_rate=0.0),
    )

  def test_explicit_post_is_kept_when_replacing_dims(self):
    config = Config(dims=32, num_heads=4, post=standard.identity())

    test_util.assert_are_equal(
        self,
        dataclasses.replace(config, dims=64).resolved_post(),
        standard.identity(),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="non_positive_dims",
          kwargs=dict(dims=0),
          regex="dims must be positive",
      ),
      dict(
          testcase_name="non_positive_heads",
          kwargs=dict(num_heads=0),
          regex="num_heads must be positive",
      ),
      dict(
          testcase_name="dims_not_divisible",
          kwargs=dict(dims=10, num_heads=4),
          regex="must be divisible by num_heads",
      ),
      dict(
          testcase_name="invalid_dropout",
          kwargs=dict(dropout_rate=1.0),
          regex="dropout_rate must be in",
      ),
      dict(
          testcase_name="invalid_max_spatial_distance",
          kwargs=dict(max_spatial_distance=0),
          regex="max_spatial_distance must be None or >= 1",
      ),
  )
  def test_invalid_config_raises(self, kwargs, regex: str):
    with self.assertRaisesRegex(ValueError, regex):
      Config(**kwargs)

  def test_invalid_runtime_inputs_raise(self):
    schema, _, merged_jax, offsets_jax = _make_merged_samples()
    layer = Config(dims=DIMS, num_heads=4).make(schema)
    with self.assertRaisesRegex(ValueError, "same length"):
      layer.init(
          jax.random.PRNGKey(0),
          merged_jax,
          training=False,
          merge_offsets={
              "n1": offsets_jax["n1"],
              "n2": offsets_jax["n2"][:-1],
          },
      )
    with self.assertRaisesRegex(ValueError, "is missing feature 'f1'"):
      Config(dims=DIMS, num_heads=4, embedding_feature="f1").make(schema).init(
          jax.random.PRNGKey(0),
          merged_jax,
          training=False,
          merge_offsets=offsets_jax,
      )
    with self.assertRaisesRegex(ValueError, "must have shape"):
      Config(dims=2 * DIMS, num_heads=4).make(schema).init(
          jax.random.PRNGKey(0),
          merged_jax,
          training=False,
          merge_offsets=offsets_jax,
      )

  def test_invalid_schema_raises(self):
    config = Config(dims=DIMS, num_heads=4)
    node_sets = _make_schema().node_sets
    with self.assertRaisesRegex(ValueError, "must not be empty"):
      config.make(schema_lib.GraphSchema(node_sets={}, edge_sets={}))
    with self.assertRaisesRegex(ValueError, "source 'n3' is not in"):
      config.make(
          schema_lib.GraphSchema(
              node_sets=node_sets,
              edge_sets={"e1": schema_lib.EdgeSchema(source="n3", target="n1")},
          )
      )
    with self.assertRaisesRegex(ValueError, "target 'n3' is not in"):
      config.make(
          schema_lib.GraphSchema(
              node_sets=node_sets,
              edge_sets={"e1": schema_lib.EdgeSchema(source="n1", target="n3")},
          )
      )


if __name__ == "__main__":
  absltest.main()

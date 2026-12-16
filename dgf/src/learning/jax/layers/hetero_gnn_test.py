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

"""Tests for the heterogeneous graph convolution layer.

The tests of the message passing operations are in `message_passing_ops_test`,
the tests of the attention scores in `graph_attention_test`, and the
comparisons against dense reference implementations in
`hetero_gnn_reference_test`.
"""

from collections.abc import Callable
import logging
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax.layers import graph_attention
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import message_passing_ops
from dgf.src.learning.jax.layers import standard
import jax
import jax.numpy as jnp
import numpy as np

Config = hetero_gnn.HeterogeneousGraphConvolutionConfig
MessageAggregation = hetero_gnn.MessageAggregation
RelationAggregation = hetero_gnn.RelationAggregation

DIMS = 16
NUM_N1_NODES = 6
NUM_N2_NODES = 5

# "e1": n1 -> n2, "e2": n2 -> n2. With the default plan, "n2" receives
# messages from two relations ("e1_fwd" and "e2_fwd"/"e2_rev").
SCHEMA = schema_lib.GraphSchema(
    node_sets={},
    edge_sets={
        "e1": schema_lib.EdgeSchema(source="n1", target="n2"),
        "e2": schema_lib.EdgeSchema(source="n2", target="n2"),
    },
)

# A single relation "e1_fwd": n1 -> n2. "n1" is not a target.
SINGLE_RELATION_PLAN = [("e1", False)]

# Configurations covering every `MessageAggregation` (and attention score).
CONFIGS: dict[
    str, Callable[..., hetero_gnn.HeterogeneousGraphConvolutionConfig]
] = {
    "sum": lambda **kw: Config(dims=DIMS, **kw),
    "mean": lambda **kw: Config(
        dims=DIMS, message_aggregation=MessageAggregation.MEAN, **kw
    ),
    "mean_sum": lambda **kw: Config(
        dims=DIMS, message_aggregation=MessageAggregation.MEAN_SUM, **kw
    ),
    "mean_std_count": lambda **kw: Config(
        dims=DIMS, message_aggregation=MessageAggregation.MEAN_STD_COUNT, **kw
    ),
    "symmetric": lambda **kw: Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.SYMMETRIC,
        message_consumes_target=False,
        **kw,
    ),
    "dot_product_attention": lambda **kw: Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.ATTENTION,
        attention=graph_attention.DotProductAttentionConfig(
            num_heads=4, dims=DIMS
        ),
        **kw,
    ),
    "gat": lambda **kw: Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.ATTENTION,
        message_consumes_target=False,
        attention=graph_attention.GatAttentionConfig(num_heads=4),
        **kw,
    ),
    "gatv2": lambda **kw: Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.ATTENTION,
        attention=graph_attention.Gatv2AttentionConfig(num_heads=4, dims=DIMS),
        **kw,
    ),
}

TEMPLATES: dict[
    str, Callable[..., hetero_gnn.HeterogeneousGraphConvolutionConfig]
] = {
    "graphsage": Config.graphsage,
    "gcn": Config.gcn,
    "gat": Config.gat,
    "gatv2": Config.gatv2,
    "dot_product_attention": Config.dot_product_attention,
    "mtalbis": Config.mtalbis,
}


def make_graph(
    num_edges: int, seed: int = 3
) -> jax_in_memory_graph.JaxInMemoryGraph:
  """Random graph following `SCHEMA` with `num_edges` edges per edge set."""
  keys = iter(jax.random.split(jax.random.PRNGKey(seed), 6))
  return jax_in_memory_graph.JaxInMemoryGraph(
      node_sets={
          "n1": jax_in_memory_graph.JaxInMemoryNodeSet(
              features={
                  "embedding": jax.random.normal(
                      next(keys), (NUM_N1_NODES, DIMS)
                  )
              },
              num_nodes=NUM_N1_NODES,
          ),
          "n2": jax_in_memory_graph.JaxInMemoryNodeSet(
              features={
                  "embedding": jax.random.normal(
                      next(keys), (NUM_N2_NODES, DIMS)
                  )
              },
              num_nodes=NUM_N2_NODES,
          ),
      },
      edge_sets={
          "e1": jax_in_memory_graph.JaxInMemoryEdgeSet(
              adjacency=jnp.stack([
                  jax.random.randint(next(keys), (num_edges,), 0, NUM_N1_NODES),
                  jax.random.randint(next(keys), (num_edges,), 0, NUM_N2_NODES),
              ])
          ),
          "e2": jax_in_memory_graph.JaxInMemoryEdgeSet(
              adjacency=jax.random.randint(
                  next(keys), (2, num_edges), 0, NUM_N2_NODES
              )
          ),
      },
  )


def permute_edges(
    graph: jax_in_memory_graph.JaxInMemoryGraph, seed: int = 11
) -> jax_in_memory_graph.JaxInMemoryGraph:
  """Returns the graph with the edges of each edge set shuffled."""
  edge_sets = {}
  for name, edge_set in graph.edge_sets.items():
    perm = jax.random.permutation(
        jax.random.PRNGKey(seed), edge_set.adjacency.shape[1]
    )
    edge_sets[name] = jax_in_memory_graph.JaxInMemoryEdgeSet(
        adjacency=edge_set.adjacency[:, perm],
        features={k: v[perm] for k, v in edge_set.features.items()},
    )
  return jax_in_memory_graph.JaxInMemoryGraph(
      node_sets=graph.node_sets, edge_sets=edge_sets
  )


def loss_and_grads(
    model: hetero_gnn.HeterogeneousGraphConvolution,
    variables: dict[str, dict[str, jax.Array]],
    graph: jax_in_memory_graph.JaxInMemoryGraph,
) -> tuple[
    jax.Array,
    jax_in_memory_graph.JaxInMemoryGraph,
    jax_in_memory_graph.JaxInMemoryGraph,
]:
  """Returns the (loss, output graph, gradient wrt. the input graph)."""

  def loss_fn(g):
    out = model.apply(variables, g, training=False)
    loss = sum(
        jnp.sum(ns.features["embedding"] ** 2) for ns in out.node_sets.values()
    )
    return loss, out

  (loss, out), grads = jax.value_and_grad(
      loss_fn, has_aux=True, allow_int=True
  )(graph)
  return loss, out, grads


def fast_to_basic_params(
    params: dict[str, dict[str, jax.Array]],
    relation_names: list[str],
    use_out_bias: bool,
) -> dict[str, dict[str, jax.Array]]:
  """Maps the parameters of the "LAL" decomposition onto the basic block.

  The optimized implementation applies three dense layers (src, dst, out); the
  basic one applies a single "LAL" block on `concat([src, dst])`.

  Args:
    params: Parameters of the optimized implementation.
    relation_names: Names of the relations.
    use_out_bias: Whether the output dense layer of the optimized implementation
      has a bias (True with attention).

  Returns:
    The parameters of the basic implementation.
  """
  params = dict(params)
  for relation_name in relation_names:
    src = params.pop(f"msg_{relation_name}_src")
    dst = params.pop(f"msg_{relation_name}_dst")
    out = params.pop(f"msg_{relation_name}_out")
    kernels = [src["kernel"], dst["kernel"]]
    edge_key = f"msg_{relation_name}_edge"
    if edge_key in params:
      kernels.append(params.pop(edge_key)["kernel"])
    params[f"msg_{relation_name}"] = {
        "dense_0": {
            "kernel": jnp.concatenate(kernels, axis=0),
            "bias": dst["bias"],
        },
        "dense_2": {
            "kernel": out["kernel"],
            "bias": (
                out["bias"]
                if use_out_bias
                else jnp.zeros(out["kernel"].shape[1])
            ),
        },
    }
  return params


class HeteroGNNTest(parameterized.TestCase):

  def assert_graphs_close(
      self,
      a: jax_in_memory_graph.JaxInMemoryGraph,
      b: jax_in_memory_graph.JaxInMemoryGraph,
      tolerance: float = 1e-5,
  ):
    self.assertEqual(set(a.node_sets), set(b.node_sets))
    for name in a.node_sets:
      np.testing.assert_allclose(
          a.node_sets[name].features["embedding"],
          b.node_sets[name].features["embedding"],
          rtol=tolerance,
          atol=tolerance,
      )

  # Plan and configuration
  # ======================

  def test_default_plan(self):
    self.assertEqual(
        hetero_gnn.default_plan(SCHEMA),
        [("e1", False), ("e1", True), ("e2", False), ("e2", True)],
    )

  def test_plans_for_target_nodeset(self):
    self.assertEqual(
        hetero_gnn.plans_for_target_nodeset(SCHEMA, "n2", num_layers=0),
        [],
    )
    self.assertEqual(
        hetero_gnn.plans_for_target_nodeset(SCHEMA, "n2", num_layers=2),
        [
            [("e1", False), ("e1", True), ("e2", False), ("e2", True)],
            [("e1", False), ("e2", False), ("e2", True)],
        ],
    )
    self.assertEqual(
        hetero_gnn.plans_for_target_nodeset(SCHEMA, "n1", num_layers=2),
        [
            [("e1", False), ("e1", True), ("e2", False), ("e2", True)],
            [("e1", True)],
        ],
    )
    # Custom base plan: only forward edges.
    chain_schema = schema_lib.GraphSchema(
        node_sets={},
        edge_sets={
            "ab": schema_lib.EdgeSchema(source="a", target="b"),
            "bc": schema_lib.EdgeSchema(source="b", target="c"),
            "cd": schema_lib.EdgeSchema(source="c", target="d"),
        },
    )
    forward_only = [("ab", False), ("bc", False), ("cd", False)]
    self.assertEqual(
        hetero_gnn.plans_for_target_nodeset(
            chain_schema, "d", num_layers=2, plan=forward_only
        ),
        [
            [("bc", False), ("cd", False)],
            [("cd", False)],
        ],
    )

  def test_plans_for_target_nodeset_matches_full_plan_output(self):
    graph = make_graph(num_edges=10)
    full_layers = [Config(dims=DIMS).make(SCHEMA) for _ in range(2)]
    pruned_plans = hetero_gnn.plans_for_target_nodeset(
        SCHEMA, "n1", num_layers=2
    )
    pruned_layers = [
        Config(dims=DIMS, plan=plan).make(SCHEMA) for plan in pruned_plans
    ]

    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    full_vars = [
        layer.init(k, graph, training=False)
        for k, layer in zip(keys, full_layers)
    ]
    pruned_vars = [
        {
            "params": {
                k: v
                for k, v in full_v["params"].items()
                if k in layer.init(keys[0], graph, training=False)["params"]
            }
        }
        for full_v, layer in zip(full_vars, pruned_layers)
    ]

    out_full = graph
    for layer, v in zip(full_layers, full_vars):
      out_full = layer.apply(v, out_full, training=False)

    out_pruned = graph
    for layer, v in zip(pruned_layers, pruned_vars):
      out_pruned = layer.apply(v, out_pruned, training=False)

    np.testing.assert_allclose(
        out_pruned.node_sets["n1"].features["embedding"],
        out_full.node_sets["n1"].features["embedding"],
        rtol=1e-5,
        atol=1e-5,
    )

  def test_sort_plan(self):
    plan = [("e1", False), ("e2", False), ("e2", True)]
    self.assertEqual(
        hetero_gnn.sort_plan(plan, SCHEMA),
        {"n2": [("e1", "n1", False), ("e2", "n2", False), ("e2", "n2", True)]},
    )
    self.assertEqual(
        hetero_gnn.sort_plan([("e1", True)], SCHEMA),
        {"n1": [("e1", "n2", True)]},
    )

  def test_config_validation(self):
    with self.assertRaisesRegex(ValueError, "message_consumes_target"):
      Config(
          message_aggregation=MessageAggregation.SYMMETRIC,
          message_consumes_target=True,
      )
    with self.assertRaisesRegex(ValueError, "`attention` must be set"):
      Config(message_aggregation=MessageAggregation.ATTENTION)
    with self.assertRaisesRegex(ValueError, "`attention` must be set"):
      Config(attention=graph_attention.GatAttentionConfig())
    with self.assertRaisesRegex(ValueError, "attention_dropout_rate"):
      Config(attention_dropout_rate=0.1)
    with self.assertRaisesRegex(ValueError, "relation_aggregation='concat'"):
      Config(
          relation_aggregation=RelationAggregation.CONCAT,
          combine=hetero_gnn.Combine.SUM,
      )
    with self.assertRaisesRegex(ValueError, "edge_features='ATTENTION'"):
      Config(edge_features=hetero_gnn.EdgeFeatureUsage.ATTENTION)

    mutated = Config.graphsage(dims=DIMS)
    mutated.edge_features = hetero_gnn.EdgeFeatureUsage.ATTENTION
    with self.assertRaisesRegex(ValueError, "edge_features='ATTENTION'"):
      mutated.make(SCHEMA)

  def test_deprecated_message_pooling_alias(self):
    config = Config(message_pooling="mean")
    self.assertEqual(config.message_aggregation, MessageAggregation.MEAN)
    self.assertIsNone(config.message_pooling)
    # Round-trips through the JSON serialization of the registry.
    restored = Config.from_json(config.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(restored.message_aggregation, MessageAggregation.MEAN)

  @parameterized.parameters(*TEMPLATES)
  def test_template_json_round_trip(self, template: str):
    config = TEMPLATES[template](dims=DIMS)
    config.relation_aggregation = RelationAggregation.MEAN
    restored = Config.from_json(config.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(restored, config)

  def test_architecture(self):
    architecture = Config().architecture()
    logging.info("architecture:\n%s", architecture)
    self.assertIn("X = ...", architecture)
    self.assertIn("MPNN:", architecture)
    self.assertIn("  Message(concat(source, target)):", architecture)
    self.assertIn("    Dense(128)", architecture)
    self.assertIn("  Aggregation(sum)", architecture)
    self.assertIn("  RelationAggregation(sum)", architecture)
    self.assertIn("  Update(concat(X, messages)):", architecture)
    self.assertIn("Residual(X)", architecture)
    self.assertIn("# Post MPNN", architecture)
    self.assertIn("Norm(rms_norm)", architecture)

  @parameterized.named_parameters(
      (
          "graphsage",
          "graphsage",
          ["Message(source):", "Aggregation(mean)", "Activation(relu)"],
      ),
      ("gcn", "gcn", ["Aggregation(symmetric)", "Update(X + messages):"]),
      (
          "gat",
          "gat",
          [
              "Message(source):",
              "Aggregation(attention):",
              "GatAttention(heads=8, negative_slope=0.2)",
              "Activation(elu)",
          ],
      ),
      (
          "gatv2",
          "gatv2",
          ["Aggregation(attention):", "Gatv2Attention(heads=8, dims=16"],
      ),
      (
          "dot_product_attention",
          "dot_product_attention",
          [
              "Message(concat(source, target)):",
              "Aggregation(attention):",
              "DotProductAttention(heads=4, dims=16)",
              "Residual(X)",
          ],
      ),
      (
          "mtalbis",
          "mtalbis",
          [
              "Message(concat(source, target)):",
              "Aggregation(mean|sum)",
              "RelationAggregation(concat)",
              "Residual(X)",
              "Norm(layer_norm)",
          ],
      ),
  )
  def test_templates_architecture(self, template: str, expected: list[str]):
    architecture = TEMPLATES[template](dims=DIMS).architecture()
    logging.info("%s architecture:\n%s", template, architecture)
    for part in expected:
      self.assertIn(part, architecture)

  # Layer behavior
  # ==============

  @parameterized.product(
      config=list(CONFIGS),
      relation_aggregation=list(RelationAggregation),
  )
  def test_message_passing(
      self, config: str, relation_aggregation: RelationAggregation
  ):
    gnn = CONFIGS[config](relation_aggregation=relation_aggregation).make(
        SCHEMA
    )
    graph = make_graph(num_edges=10)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    output = gnn.apply(
        variables,
        graph,
        training=True,
        rngs={"dropout": jax.random.PRNGKey(1)},
    )
    for name, num_nodes in [("n1", NUM_N1_NODES), ("n2", NUM_N2_NODES)]:
      embedding = output.node_sets[name].features["embedding"]
      self.assertEqual(embedding.shape, (num_nodes, DIMS))
      self.assertTrue(np.all(np.isfinite(embedding)))

  @parameterized.parameters(*CONFIGS)
  def test_non_target_nodesets_are_unchanged(self, config: str):
    gnn = CONFIGS[config](plan=SINGLE_RELATION_PLAN).make(SCHEMA)
    graph = make_graph(num_edges=10)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    output = gnn.apply(variables, graph, training=False)
    np.testing.assert_array_equal(
        output.node_sets["n1"].features["embedding"],
        graph.node_sets["n1"].features["embedding"],
    )

  @parameterized.product(
      config=list(CONFIGS),
      relation_aggregation=list(RelationAggregation),
  )
  def test_cross_regime_and_edge_permutation_equivalence(
      self, config: str, relation_aggregation: RelationAggregation
  ):
    gnn = CONFIGS[config](relation_aggregation=relation_aggregation).make(
        SCHEMA
    )
    # Initialize on a sparse graph (few edges, nodes-heavy code paths) and
    # apply on a dense graph (edges-heavy code paths).
    variables = gnn.init(
        jax.random.PRNGKey(7), make_graph(num_edges=2), training=False
    )
    graph = make_graph(num_edges=30)
    loss_a, out_a, grads_a = loss_and_grads(gnn, variables, graph)
    loss_b, out_b, grads_b = loss_and_grads(
        gnn, variables, permute_edges(graph)
    )
    np.testing.assert_allclose(loss_a, loss_b, rtol=1e-5)
    self.assert_graphs_close(out_a, out_b)
    # Permuting the edges changes the float32 summation order of the
    # aggregations: the gradients are only equal up to rounding errors.
    self.assert_graphs_close(grads_a, grads_b, tolerance=1e-4)

  @parameterized.product(
      config=list(CONFIGS) + ["graphsage", "gcn"],
      num_edges=[2, 30],  # Fewer / more edges than nodes.
  )
  def test_optimized_matches_basic_implementation(
      self, config: str, num_edges: int
  ):
    make_config = CONFIGS[config] if config in CONFIGS else TEMPLATES[config]
    fast_config = make_config(plan=SINGLE_RELATION_PLAN)
    basic_config = make_config(plan=SINGLE_RELATION_PLAN)
    basic_config.force_basic_implementation = True
    fast = fast_config.make(SCHEMA)
    basic = basic_config.make(SCHEMA)
    graph = make_graph(num_edges=num_edges)

    fast_vars = fast.init(jax.random.PRNGKey(0), graph, training=False)
    basic_vars = fast_vars
    if fast_config.message_consumes_target:
      basic_vars = {
          **fast_vars,
          "params": fast_to_basic_params(
              fast_vars["params"],
              ["e1_fwd"],
              use_out_bias=fast_config.message_aggregation in (
                  MessageAggregation.ATTENTION,
                  MessageAggregation.MEAN_STD_COUNT,
              ),
          ),
      }

    loss_fast, out_fast, grads_fast = loss_and_grads(fast, fast_vars, graph)
    loss_basic, out_basic, grads_basic = loss_and_grads(
        basic, basic_vars, graph
    )
    np.testing.assert_allclose(loss_fast, loss_basic, rtol=1e-4)
    self.assert_graphs_close(out_fast, out_basic, tolerance=1e-4)
    self.assert_graphs_close(grads_fast, grads_basic, tolerance=1e-4)

  @parameterized.parameters(
      "sum", "mean_std_count", "dot_product_attention", "gatv2"
  )
  def test_non_lal_message_fallback(self, config: str):
    gnn = CONFIGS[config](
        message=standard.GenericBlockConfig("LA", dims=DIMS)
    ).make(SCHEMA)
    graph = make_graph(num_edges=10)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    self.assertIn("msg_e1_fwd", variables["params"])
    output = gnn.apply(variables, graph, training=False)
    self.assertEqual(
        output.node_sets["n2"].features["embedding"].shape,
        (NUM_N2_NODES, DIMS),
    )

  def test_mean_sum_aggregation_concatenates_mean_and_sum(self):
    graph = make_graph(num_edges=30)

    def make(aggregation: MessageAggregation):
      # Without update, residual, and post blocks, the output of the layer is
      # `concat(X, messages)`.
      return Config(
          dims=DIMS,
          message_aggregation=aggregation,
          plan=SINGLE_RELATION_PLAN,
          residual=False,
          update=standard.identity(),
          post=standard.identity(),
      ).make(SCHEMA)

    def messages(aggregation: MessageAggregation, variables):
      output = make(aggregation).apply(variables, graph, training=False)
      return output.node_sets["n2"].features["embedding"][:, DIMS:]

    # The message weights are shared by the three aggregations.
    variables = make(MessageAggregation.MEAN_SUM).init(
        jax.random.PRNGKey(0), graph, training=False
    )
    mean_sum_messages = messages(MessageAggregation.MEAN_SUM, variables)
    self.assertEqual(mean_sum_messages.shape, (NUM_N2_NODES, 2 * DIMS))
    np.testing.assert_allclose(
        mean_sum_messages,
        np.concatenate(
            [
                messages(MessageAggregation.MEAN, variables),
                messages(MessageAggregation.SUM, variables),
            ],
            axis=-1,
        ),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_attention_dropout(self):
    graph = make_graph(num_edges=30)
    gnn = Config.gat(dims=DIMS, attention_dropout_rate=0.5).make(SCHEMA)
    no_dropout_gnn = Config.gat(dims=DIMS).make(SCHEMA)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)

    def apply(model, training, seed=0):
      return model.apply(
          variables,
          graph,
          training=training,
          rngs={"dropout": jax.random.PRNGKey(seed)},
      )

    # Without training, the attention dropout is disabled.
    self.assert_graphs_close(apply(gnn, False), apply(no_dropout_gnn, False))
    # The gat template has no other dropout: Without attention dropout, the
    # training mode does not change the output.
    self.assert_graphs_close(
        apply(no_dropout_gnn, True), apply(no_dropout_gnn, False)
    )
    # With training, the attention dropout changes the output.
    with self.assertRaises(AssertionError):
      self.assert_graphs_close(apply(gnn, True), apply(gnn, False))

  def test_message_dims_must_be_divisible_by_num_heads(self):
    gnn = Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.ATTENTION,
        attention=graph_attention.GatAttentionConfig(num_heads=3),
    ).make(SCHEMA)
    with self.assertRaisesRegex(ValueError, "divisible"):
      gnn.init(jax.random.PRNGKey(0), make_graph(num_edges=4), training=False)

  def test_combine_sum_requires_matching_dims(self):
    gnn = Config(
        dims=DIMS,
        combine=hetero_gnn.Combine.SUM,
        message=standard.GenericBlockConfig("LAL", dims=2 * DIMS),
    ).make(SCHEMA)
    with self.assertRaisesRegex(ValueError, "same dimension"):
      gnn.init(jax.random.PRNGKey(0), make_graph(num_edges=4), training=False)

  @parameterized.parameters(2, 30)
  def test_mean_std_count_aggregation_source_only_matches_basic(
      self, num_edges: int
  ):
    fast = Config(
        dims=DIMS,
        plan=SINGLE_RELATION_PLAN,
        message_aggregation=MessageAggregation.MEAN_STD_COUNT,
        message_consumes_target=False,
    ).make(SCHEMA)
    basic = Config(
        dims=DIMS,
        plan=SINGLE_RELATION_PLAN,
        message_aggregation=MessageAggregation.MEAN_STD_COUNT,
        message_consumes_target=False,
        force_basic_implementation=True,
    ).make(SCHEMA)
    graph = make_graph(num_edges=num_edges)
    variables = fast.init(jax.random.PRNGKey(0), graph, training=False)
    loss_fast, out_fast, grads_fast = loss_and_grads(fast, variables, graph)
    loss_basic, out_basic, grads_basic = loss_and_grads(basic, variables, graph)
    np.testing.assert_allclose(loss_fast, loss_basic, rtol=1e-4)
    self.assert_graphs_close(out_fast, out_basic, tolerance=1e-4)
    self.assert_graphs_close(grads_fast, grads_basic, tolerance=1e-4)

  @parameterized.parameters(*RelationAggregation)
  def test_mean_std_count_aggregation_zero_edges(
      self, relation_aggregation: RelationAggregation
  ):
    gnn = Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.MEAN_STD_COUNT,
        relation_aggregation=relation_aggregation,
    ).make(SCHEMA)
    graph = make_graph(num_edges=0)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    loss, out, grads = loss_and_grads(gnn, variables, graph)
    self.assertTrue(np.isfinite(loss))
    for nodeset_name, num_nodes in [
        ("n1", NUM_N1_NODES),
        ("n2", NUM_N2_NODES),
    ]:
      emb = out.node_sets[nodeset_name].features["embedding"]
      grad_emb = grads.node_sets[nodeset_name].features["embedding"]
      self.assertEqual(emb.shape, (num_nodes, DIMS))
      self.assertTrue(np.all(np.isfinite(emb)))
      self.assertTrue(np.all(np.isfinite(grad_emb)))

  def test_mtalbis_mean_std_count_json_round_trip_and_zero_dropout(self):
    config = Config.mtalbis(
        dims=DIMS,
        dropout_rate=0.0,
        message_aggregation=MessageAggregation.MEAN_STD_COUNT,
    )
    self.assertIn("Aggregation(mean|std|count)", config.architecture())
    restored = Config.from_json(config.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(restored, config)

    graph = make_graph(num_edges=10)
    gnn = restored.make(SCHEMA)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    out = gnn.apply(variables, graph, training=True)
    self.assertEqual(
        out.node_sets["n2"].features["embedding"].shape, (NUM_N2_NODES, DIMS)
    )

    zero_drop_hmpnn = Config(
        dims=DIMS,
        dropout_rate=0.0,
        message_aggregation=MessageAggregation.MEAN_STD_COUNT,
    )
    hmpnn = zero_drop_hmpnn.make(SCHEMA)
    hmpnn_vars = hmpnn.init(jax.random.PRNGKey(1), graph, training=False)
    hmpnn_out = hmpnn.apply(hmpnn_vars, graph, training=True)
    self.assertEqual(
        hmpnn_out.node_sets["n2"].features["embedding"].shape,
        (NUM_N2_NODES, DIMS),
    )

  def test_invalid_dropout_rates_raise(self):
    for bad_rate in (-0.1, 1.0, 1.5):
      with self.assertRaisesRegex(ValueError, "dropout_rate"):
        Config(dims=DIMS, dropout_rate=bad_rate, post=standard.identity())
      with self.assertRaisesRegex(ValueError, "attention_dropout_rate"):
        Config(dims=DIMS, attention_dropout_rate=bad_rate)

  def test_make_does_not_mutate_config_plan(self):
    config = Config(dims=DIMS)
    self.assertIsNone(config.plan)
    _ = config.make(SCHEMA)
    self.assertIsNone(config.plan)

    other_schema = schema_lib.GraphSchema(
        node_sets={},
        edge_sets={"other_edge": schema_lib.EdgeSchema(source="a", target="b")},
    )
    other_layer = config.make(other_schema)
    self.assertEqual(set(other_layer.sorted_plan.keys()), {"a", "b"})

  def _schema_and_graph_with_edge_features(
      self, num_edges: int
  ) -> tuple[schema_lib.GraphSchema, jax_in_memory_graph.JaxInMemoryGraph]:
    """Creates a test schema and graph with edge embeddings on e1."""
    edge_dims = 6
    schema = schema_lib.GraphSchema(
        node_sets={},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n2",
                features={
                    "embedding": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.EMBEDDING,
                        shape=(edge_dims,),
                    )
                },
            ),
            "e2": schema_lib.EdgeSchema(source="n2", target="n2"),
        },
    )
    base = make_graph(num_edges=num_edges, seed=3)
    e1_emb = jax.random.normal(jax.random.PRNGKey(103), (num_edges, edge_dims))
    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets=base.node_sets,
        edge_sets={
            "e1": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=base.edge_sets["e1"].adjacency,
                features={"embedding": e1_emb},
            ),
            "e2": base.edge_sets["e2"],
        },
    )
    return schema, graph

  def test_edge_features_json_round_trip_and_default(self):
    config = Config.gatv2(dims=DIMS)
    self.assertEqual(config.edge_features, hetero_gnn.EdgeFeatureUsage.ALL)
    config.edge_features = hetero_gnn.EdgeFeatureUsage.ATTENTION
    restored = Config.from_json(config.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(restored, config)

    # Old serialized configs without the edge_features key still deserialize.
    raw = config.to_dict()  # pyrefly: ignore[missing-attribute]
    del raw["edge_features"]
    legacy = Config.from_dict(raw)  # pyrefly: ignore[missing-attribute]
    self.assertEqual(legacy.edge_features, hetero_gnn.EdgeFeatureUsage.ALL)

  @parameterized.product(
      config=list(CONFIGS) + ["graphsage", "gcn", "mtalbis"],
      num_edges=[2, 30],
  )
  def test_optimized_matches_basic_with_edge_features(
      self, config: str, num_edges: int
  ):
    schema, graph = self._schema_and_graph_with_edge_features(num_edges)
    if config in CONFIGS:
      fast_config = CONFIGS[config](plan=SINGLE_RELATION_PLAN)
      basic_config = CONFIGS[config](plan=SINGLE_RELATION_PLAN)
    else:
      fast_config = TEMPLATES[config](dims=DIMS, plan=SINGLE_RELATION_PLAN)
      basic_config = TEMPLATES[config](dims=DIMS, plan=SINGLE_RELATION_PLAN)
    basic_config.force_basic_implementation = True
    fast = fast_config.make(schema)
    basic = basic_config.make(schema)

    fast_vars = fast.init(jax.random.PRNGKey(0), graph, training=False)
    basic_vars = fast_vars
    if fast_config.message_consumes_target and (
        isinstance(fast_config.message, standard.GenericBlockConfig)
        and fast_config.message.as_linear_activation_linear() is not None
    ):
      basic_vars = {
          **fast_vars,
          "params": fast_to_basic_params(
              fast_vars["params"],
              ["e1_fwd"],
              use_out_bias=fast_config.message_aggregation in (
                  MessageAggregation.ATTENTION,
                  MessageAggregation.MEAN_STD_COUNT,
              ),
          ),
      }
    loss_fast, out_fast, grads_fast = loss_and_grads(fast, fast_vars, graph)
    loss_basic, out_basic, grads_basic = loss_and_grads(
        basic, basic_vars, graph
    )
    np.testing.assert_allclose(loss_fast, loss_basic, rtol=1e-4)
    self.assert_graphs_close(out_fast, out_basic, tolerance=1e-4)
    self.assert_graphs_close(grads_fast, grads_basic, tolerance=1e-4)
    np.testing.assert_allclose(
        grads_fast.edge_sets["e1"].features["embedding"],
        grads_basic.edge_sets["e1"].features["embedding"],
        rtol=1e-4,
        atol=1e-4,
    )

  @parameterized.parameters(list(CONFIGS) + ["graphsage", "gcn", "mtalbis"])
  def test_zero_edges_with_edge_features(self, config: str):
    schema, graph = self._schema_and_graph_with_edge_features(num_edges=0)
    gnn_config = (
        CONFIGS[config]()
        if config in CONFIGS
        else TEMPLATES[config](dims=DIMS)
    )
    gnn = gnn_config.make(schema)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    out = gnn.apply(variables, graph, training=False)
    for nodeset_name, nodeset in out.node_sets.items():
      self.assertTrue(
          np.all(np.isfinite(np.asarray(nodeset.features["embedding"]))),
          f"Non-finite output for {nodeset_name}",
      )

  @parameterized.parameters("sum", "gatv2", "dot_product_attention", "mtalbis")
  def test_cross_regime_and_edge_permutation_with_edge_features(
      self, config: str
  ):
    schema, small_graph = self._schema_and_graph_with_edge_features(num_edges=2)
    _, large_graph = self._schema_and_graph_with_edge_features(num_edges=30)
    gnn_config = (
        CONFIGS[config]()
        if config in CONFIGS
        else TEMPLATES[config](dims=DIMS)
    )
    gnn = gnn_config.make(schema)
    variables = gnn.init(jax.random.PRNGKey(0), small_graph, training=False)
    out_orig = gnn.apply(variables, large_graph, training=False)
    out_perm = gnn.apply(variables, permute_edges(large_graph), training=False)
    self.assert_graphs_close(out_orig, out_perm, tolerance=1e-4)

  @parameterized.product(
      config=["sum", "gatv2", "dot_product_attention"],
      edge_features=list(hetero_gnn.EdgeFeatureUsage),
  )
  def test_sorted_edges_with_edge_features_matches_unsorted(
      self, config: str, edge_features: hetero_gnn.EdgeFeatureUsage
  ):
    if config == "sum" and edge_features == hetero_gnn.EdgeFeatureUsage.ATTENTION:
      return
    schema, graph = self._schema_and_graph_with_edge_features(num_edges=30)
    gnn_config = CONFIGS[config](edge_features=edge_features)
    gnn = gnn_config.make(schema)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    with mock.patch.object(
        message_passing_ops, "should_sort_edges", return_value=False
    ):
      loss_unsorted, out_unsorted, grads_unsorted = loss_and_grads(
          gnn, variables, graph
      )
    with mock.patch.object(
        message_passing_ops, "should_sort_edges", return_value=True
    ):
      loss_sorted, out_sorted, grads_sorted = loss_and_grads(
          gnn, variables, graph
      )
    np.testing.assert_allclose(loss_unsorted, loss_sorted, rtol=1e-5)
    self.assert_graphs_close(out_unsorted, out_sorted)
    self.assert_graphs_close(grads_unsorted, grads_sorted, tolerance=1e-4)
    np.testing.assert_allclose(
        grads_unsorted.edge_sets["e1"].features["embedding"],
        grads_sorted.edge_sets["e1"].features["embedding"],
        rtol=1e-4,
        atol=1e-4,
    )

  @parameterized.parameters("sum", "mean", "gatv2", "dot_product_attention")
  def test_padding_edges_do_not_affect_real_nodes(self, config: str):
    schema, graph = self._schema_and_graph_with_edge_features(num_edges=10)
    gnn = CONFIGS[config](plan=SINGLE_RELATION_PLAN).make(schema)
    variables = gnn.init(jax.random.PRNGKey(0), graph, training=False)
    out_real = gnn.apply(variables, graph, training=False)

    # Add one padding node to each node set and padding edges connecting them.
    pad_n1 = jnp.concatenate(
        [graph.node_sets["n1"].features["embedding"], jnp.zeros((1, DIMS))]
    )
    pad_n2 = jnp.concatenate(
        [graph.node_sets["n2"].features["embedding"], jnp.zeros((1, DIMS))]
    )
    pad_adj = jnp.concatenate(
        [
            graph.edge_sets["e1"].adjacency,
            jnp.array(
                [[NUM_N1_NODES, NUM_N1_NODES], [NUM_N2_NODES, NUM_N2_NODES]]
            ),
        ],
        axis=1,
    )
    pad_edge_emb = jnp.concatenate(
        [
            graph.edge_sets["e1"].features["embedding"],
            jnp.full((2, 6), 100.0, dtype=jnp.float32),
        ]
    )
    padded_graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "n1": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=NUM_N1_NODES + 1, features={"embedding": pad_n1}
            ),
            "n2": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=NUM_N2_NODES + 1, features={"embedding": pad_n2}
            ),
        },
        edge_sets={
            "e1": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=pad_adj, features={"embedding": pad_edge_emb}
            ),
            "e2": graph.edge_sets["e2"],
        },
    )
    out_padded = gnn.apply(variables, padded_graph, training=False)
    np.testing.assert_allclose(
        out_padded.node_sets["n2"].features["embedding"][:NUM_N2_NODES],
        out_real.node_sets["n2"].features["embedding"],
        rtol=1e-5,
        atol=1e-5,
    )

  def test_no_edge_features_has_no_edge_params(self):
    graph = make_graph(num_edges=10)
    all_configs = [
        ("sum", CONFIGS["sum"]),
        ("mean_std_count", CONFIGS["mean_std_count"]),
        ("gat", CONFIGS["gat"]),
        ("gatv2", CONFIGS["gatv2"]),
        ("dot_product_attention", CONFIGS["dot_product_attention"]),
        ("graphsage", lambda **kw: Config.graphsage(dims=DIMS, **kw)),
        ("gcn", lambda **kw: Config.gcn(dims=DIMS, **kw)),
        ("mtalbis", lambda **kw: Config.mtalbis(dims=DIMS, **kw)),
    ]
    for name, make_config in all_configs:
      usages = [
          hetero_gnn.EdgeFeatureUsage.ALL,
          hetero_gnn.EdgeFeatureUsage.MESSAGE,
      ]
      if name in ("gat", "gatv2", "dot_product_attention"):
        usages.append(hetero_gnn.EdgeFeatureUsage.ATTENTION)
      base_cfg = make_config()
      base_cfg.edge_features = hetero_gnn.EdgeFeatureUsage.ALL
      gnn_all = base_cfg.make(SCHEMA)
      vars_all = gnn_all.init(jax.random.PRNGKey(0), graph, training=False)
      out_all = gnn_all.apply(vars_all, graph, training=False)
      flat_keys = [
          "/".join(str(k) for k in path)
          for path, _ in jax.tree_util.tree_leaves_with_path(vars_all)
      ]
      for key in flat_keys:
        self.assertNotIn("_edge", key)
        self.assertNotIn("k_edge_", key)
      for usage in usages[1:]:
        cfg = make_config()
        cfg.edge_features = usage
        gnn_other = cfg.make(SCHEMA)
        vars_other = gnn_other.init(
            jax.random.PRNGKey(0), graph, training=False
        )
        self.assertEqual(
            jax.tree_util.tree_structure(vars_all),
            jax.tree_util.tree_structure(vars_other),
        )
        for leaf_all, leaf_other in zip(
            jax.tree_util.tree_leaves(vars_all),
            jax.tree_util.tree_leaves(vars_other),
        ):
          np.testing.assert_array_equal(leaf_all, leaf_other)
        self.assert_graphs_close(
            out_all, gnn_other.apply(vars_other, graph, training=False)
        )

  def test_invalid_edge_features_raises(self):
    with self.assertRaisesRegex(ValueError, "EdgeFeatureUsage"):
      Config(dims=DIMS, edge_features="invalid")  # pytype: disable=wrong-arg-types

  def test_architecture_edge_features(self):
    default_arch = Config(dims=DIMS).architecture()
    self.assertNotIn("EdgeFeatures", default_arch)
    msg_only_arch = Config(
        dims=DIMS, edge_features=hetero_gnn.EdgeFeatureUsage.MESSAGE
    ).architecture()
    self.assertIn("EdgeFeatures(MESSAGE)", msg_only_arch)
    attn_only_arch = Config(
        dims=DIMS,
        message_aggregation=MessageAggregation.ATTENTION,
        attention=graph_attention.GatAttentionConfig(num_heads=4),
        edge_features=hetero_gnn.EdgeFeatureUsage.ATTENTION,
    ).architecture()
    self.assertIn("EdgeFeatures(ATTENTION)", attn_only_arch)


if __name__ == "__main__":
  absltest.main()

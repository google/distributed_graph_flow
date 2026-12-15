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

"""Tests for shared self-supervised graph layer primitives."""

from absl.testing import absltest
from dgf.src.data import jax_in_memory_graph as jax_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import ssl_common
from dgf.src.util import gen_test_graph
import jax
import jax.numpy as jnp
import numpy as np


def _make_embedded_graph(
    num_nodes: int = 5, dims: int = 8
) -> tuple[jax_graph_lib.JaxInMemoryGraph, schema_lib.GraphSchema]:
  """Creates a small embedded heterogeneous graph."""
  raw_schema = gen_test_graph.generate_schema(semantic=True)
  embedded_schema = preprocess.EmbedGraphConfig().output_schema(raw_schema)
  for nodeset_schema in embedded_schema.node_sets.values():
    nodeset_schema.features["embedding"].shape = (dims,)

  rng = np.random.RandomState(0)
  src = jnp.array([0, 1, 2, 3])
  dst = jnp.array([1, 2, 3, 0])
  graph = jax_graph_lib.JaxInMemoryGraph(
      node_sets={
          name: jax_graph_lib.JaxInMemoryNodeSet(
              features={
                  "embedding": jnp.asarray(
                      rng.randn(num_nodes, dims).astype(np.float32)
                  )
              },
              num_nodes=num_nodes,
          )
          for name in embedded_schema.node_sets
      },
      edge_sets={
          name: jax_graph_lib.JaxInMemoryEdgeSet(
              adjacency=jnp.stack([src, dst])
          )
          for name in embedded_schema.edge_sets
      },
  )
  return graph, embedded_schema


class SslCommonTest(absltest.TestCase):

  def test_per_node_sce_loss(self):
    x = jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = jnp.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    for alpha, expected in (
        (1.0, [0.0, 1.0, 2.0]),
        (2.0, [0.0, 1.0, 4.0]),
        (3.0, [0.0, 1.0, 8.0]),
    ):
      np.testing.assert_allclose(
          ssl_common.per_node_sce_loss(x, y, alpha=alpha), expected, atol=1e-5
      )

  def test_sce_loss_values_and_mask(self):
    x = jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = jnp.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    # Per-row (1 - cos)^2: [0.0, 1.0, 4.0].
    self.assertAlmostEqual(
        float(ssl_common.sce_loss(x, y, alpha=2.0)), 5.0 / 3.0, places=5
    )
    self.assertAlmostEqual(
        float(
            ssl_common.sce_loss(
                x, y, alpha=2.0, mask=jnp.array([True, False, True])
            )
        ),
        2.0,
        places=5,
    )
    self.assertAlmostEqual(
        float(
            ssl_common.sce_loss(
                x, y, alpha=2.0, mask=jnp.array([False, False, False])
            )
        ),
        0.0,
        places=5,
    )

  def test_vicreg_loss_collapsed_vs_isotropic(self):
    collapsed = jnp.ones((16, 4))
    var_collapsed, cov_collapsed = ssl_common.vicreg_loss(collapsed)
    self.assertGreater(float(var_collapsed), 0.9)
    self.assertAlmostEqual(float(cov_collapsed), 0.0, places=5)

    # Orthonormal basis scaled to unit standard deviation along each axis.
    eye = jnp.eye(4)
    z = jnp.concatenate([eye, -eye], axis=0) * jnp.sqrt(4.0)
    var_iso, cov_iso = ssl_common.vicreg_loss(z)
    self.assertAlmostEqual(float(var_iso), 0.0, places=4)
    self.assertAlmostEqual(float(cov_iso), 0.0, places=4)

  def test_effective_rank_ratio(self):
    # All variance along a single direction -> effective rank 1 / max_rank.
    rank1 = jnp.array([
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ])
    self.assertAlmostEqual(
        float(ssl_common.effective_rank_ratio(rank1)), 1.0 / 3.0, places=4
    )
    # Uniform variance across all 3 orthogonal axes -> effective rank ratio 1.
    eye = jnp.eye(3)
    full_rank = jnp.concatenate([eye, -eye], axis=0)
    self.assertAlmostEqual(
        float(ssl_common.effective_rank_ratio(full_rank)), 1.0, places=4
    )
    # Eigenvalues 8, 2 and 2 -> effective rank (8+2+2)^2 / (8^2+2^2+2^2) = 2.
    scaled = full_rank * jnp.array([2.0, 1.0, 1.0])
    self.assertAlmostEqual(
        float(ssl_common.effective_rank_ratio(scaled)), 2.0 / 3.0, places=5
    )
    # 3 points at the same distance from each other span 2 dimensions.
    simplex = jnp.eye(5)[:3]
    self.assertAlmostEqual(
        float(ssl_common.effective_rank_ratio(simplex)), 1.0, places=5
    )

  def test_effective_rank_ratio_matches_eigenvalues(self):
    rng = np.random.default_rng(seed=1)
    # More rows than dimensions, and the opposite.
    for num_nodes, dims in [(30, 8), (8, 30), (8, 8)]:
      z = rng.normal(size=(num_nodes, dims)) * rng.uniform(0.1, 3.0, size=dims)
      z_centered = z - z.mean(axis=0)
      eigvals = np.linalg.eigvalsh(z_centered.T @ z_centered)
      expected = (
          eigvals.sum() ** 2 / (eigvals**2).sum() / min(dims, num_nodes - 1)
      )
      for rank_ratio_fn in [
          ssl_common.effective_rank_ratio,
          jax.jit(ssl_common.effective_rank_ratio),
      ]:
        self.assertAlmostEqual(
            float(rank_ratio_fn(jnp.asarray(z, dtype=jnp.float32))),
            expected,
            places=4,
        )

  def test_effective_rank_ratio_without_variance(self):
    constant = jnp.ones((16, 8))
    self.assertAlmostEqual(
        float(ssl_common.effective_rank_ratio(constant)), 1.0 / 8
    )
    gradient = jax.grad(ssl_common.effective_rank_ratio)(constant)
    self.assertTrue(np.all(np.isfinite(gradient)))

  def test_effective_rank_ratio_nan(self):
    z = jnp.ones((16, 8)).at[3, 2].set(jnp.nan)
    self.assertTrue(np.isnan(float(ssl_common.effective_rank_ratio(z))))

  def test_losses_total(self):
    losses = ssl_common.Losses(
        reconstruction=jnp.array(1.5),
        variance=jnp.array(0.25),
        covariance=jnp.array(0.1),
    )
    self.assertAlmostEqual(float(losses.total()), 1.85, places=6)

  def test_compute_reconstruction_metrics_unmasked_and_masked(self):
    target = jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    enc_rep = target
    # Perfect reconstruction: cosine = 1, relative error = 0.
    perfect = ssl_common.compute_reconstruction_metrics(
        recon=target, target=target, enc_rep=enc_rep
    )
    self.assertAlmostEqual(float(perfect.reconstruction_cosine), 1.0, places=5)
    self.assertAlmostEqual(
        float(perfect.reconstruction_relative_error), 0.0, places=5
    )
    self.assertAlmostEqual(float(perfect.embedding_rank_ratio), 1.0, places=4)
    self.assertAlmostEqual(float(perfect.target_rank_ratio), 1.0, places=4)

    # Unmasked matches an all-True mask exactly.
    recon = jnp.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    unmasked = ssl_common.compute_reconstruction_metrics(
        recon=recon, target=target, enc_rep=enc_rep
    )
    all_true = ssl_common.compute_reconstruction_metrics(
        recon=recon,
        target=target,
        enc_rep=enc_rep,
        loss_mask=jnp.ones(4, dtype=jnp.bool_),
    )
    self.assertAlmostEqual(
        float(unmasked.reconstruction_cosine),
        float(all_true.reconstruction_cosine),
        places=6,
    )
    self.assertAlmostEqual(
        float(unmasked.reconstruction_relative_error),
        float(all_true.reconstruction_relative_error),
        places=6,
    )

    # Empty mask yields 0 reconstruction metrics without NaN.
    empty_mask = ssl_common.compute_reconstruction_metrics(
        recon=recon,
        target=target,
        enc_rep=enc_rep,
        loss_mask=jnp.zeros(4, dtype=jnp.bool_),
    )
    self.assertAlmostEqual(float(empty_mask.reconstruction_cosine), 0.0)
    self.assertAlmostEqual(float(empty_mask.reconstruction_relative_error), 0.0)

    # Metrics apply stop_gradient on inputs.
    def scalar_metric(r: jax.Array) -> jax.Array:
      return ssl_common.compute_reconstruction_metrics(
          recon=r, target=target, enc_rep=enc_rep
      ).reconstruction_cosine

    np.testing.assert_array_equal(jax.grad(scalar_metric)(recon), 0.0)

  def test_graph_encoder_forward_and_validation(self):
    graph, schema = _make_embedded_graph(num_nodes=5, dims=8)
    config = ssl_common.GraphEncoderConfig(
        conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(
            dims=8, message_pooling="sum"
        ),
        num_layers=2,
        norm="layer_norm",
        target_nodeset="n1",
    )
    encoder = config.make(schema, name="encoder")
    params = encoder.init(
        {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
        graph,
        training=True,
    )
    # Parameter names must stay stable for checkpoint compatibility.
    self.assertContainsSubset(
        {"encoder_layer_00", "encoder_layer_01", "encoder_norm_n1"},
        set(params["params"]),
    )
    enc_rep, enc_graph = encoder.apply(params, graph, training=False)
    self.assertEqual(enc_rep.shape, (5, 8))
    np.testing.assert_array_equal(
        enc_rep, enc_graph.node_sets["n1"].features["embedding"]
    )
    self.assertIn("Encoder GNN Block x2:", config.architecture())
    self.assertIn("Norm(layer_norm)", config.architecture())

    with self.assertRaisesRegex(ValueError, "num_layers must be >= 1"):
      ssl_common.GraphEncoderConfig(
          conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(dims=8),
          num_layers=0,
          norm=None,
          target_nodeset="n1",
      )
    with self.assertRaisesRegex(ValueError, "not found in the schema"):
      ssl_common.GraphEncoderConfig(
          conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(dims=8),
          num_layers=1,
          norm=None,
          target_nodeset="missing",
      ).check_schema(schema)


if __name__ == "__main__":
  absltest.main()

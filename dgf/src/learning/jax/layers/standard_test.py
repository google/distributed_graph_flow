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

"""Tests for standard layers."""

import dataclasses
from absl.testing import absltest
from absl.testing import parameterized
import dataclasses_json
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers.registry import registry as layer_registry
import jax
import jax.numpy as jnp
import numpy as np


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class _LayerHolder:
  block: common.GenericLayer = layer_registry.field()


class StandardTest(parameterized.TestCase):

  def test_ingest_feature_architecture_and_execution(self):
    config = standard.ingest_feature(dims=32)
    expected_arch = "Dense(32)\nActivation(silu)\nNorm(layer_norm)"
    self.assertEqual(config.architecture(), expected_arch)

    model = config.make()
    x = jnp.ones((2, 4, 16))
    variables = model.init(jax.random.PRNGKey(0), x, training=True)
    y = model.apply(variables, x, training=True)
    self.assertEqual(y.shape, (2, 4, 32))

  def test_sequential_mlp_architecture_and_execution(self):
    config = standard.sequential_mlp(dims=32, num_layers=3, dropout_rate=0.1)
    expected_arch = (
        "Norm(rms_norm)\n"
        "Dense(32)\n"
        "Activation(silu)\n"
        "Dropout(0.1)\n"
        "Dense(32)\n"
        "Activation(silu)\n"
        "Dropout(0.1)\n"
        "Dense(32)\n"
        "Activation(silu)\n"
        "Dropout(0.1)\n"
        "Dense(32)"
    )
    self.assertEqual(config.architecture(), expected_arch)

    model = config.make()
    x = jnp.ones((2, 4, 16))
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
    variables = model.init(rngs, x, training=True)
    y = model.apply(variables, x, training=True, rngs=rngs)
    self.assertEqual(y.shape, (2, 4, 32))

  def test_identity_architecture_and_execution(self):
    config = standard.identity()
    self.assertEqual(config.architecture(), "Identity")

    model = config.make()
    x = jnp.ones((2, 4, 16))
    variables = model.init(jax.random.PRNGKey(0), x, training=True)
    y = model.apply(variables, x, training=True)
    self.assertEqual(y.shape, (2, 4, 16))
    self.assertTrue((x == y).all())


class GenericBlockTest(parameterized.TestCase):

  def test_architecture_representation(self):
    # Valid architecture configurations
    config = standard.GenericBlockConfig(
        config="LNADL",
        dims=16,
        dropout_rate=0.1,
        norm="layer_norm",
        activation="silu",
    )
    expected = (
        "Dense(16)\nNorm(layer_norm)\nActivation(silu)\nDropout(0.1)\nDense(16)"
    )
    self.assertEqual(config.architecture(), expected)

    # With multiplier
    config = standard.GenericBlockConfig(
        config="L4AL", dims=16, activation="relu"
    )
    expected = "Dense(64)\nActivation(relu)\nDense(16)"
    self.assertEqual(config.architecture(), expected)

    # Empty config
    config = standard.GenericBlockConfig(config="", dims=16)
    self.assertEqual(config.architecture(), "Identity")

  def test_generic_block_empty_config_execution(self):
    config = standard.GenericBlockConfig(config="", dims=16)
    self.assertEqual(config.architecture(), "Identity")

    model = config.make()
    x = jnp.ones((2, 4, 16))
    variables = model.init(jax.random.PRNGKey(0), x, training=True)
    y = model.apply(variables, x, training=True)
    self.assertEqual(y.shape, (2, 4, 16))
    self.assertTrue((x == y).all())

  def test_robust_parsing(self):
    # Mixed case, embedded spaces, tabs, and newlines.
    config = standard.GenericBlockConfig(
        config="\tl\n4\ta l ", dims=16, activation="relu"
    )
    expected = "Dense(64)\nActivation(relu)\nDense(16)"
    self.assertEqual(config.architecture(), expected)

    # Whitespace-only config behaves identically to an empty identity config.
    ws_config = standard.GenericBlockConfig(config=" \t\n ", dims=16)
    self.assertEqual(ws_config.architecture(), "Identity")
    x = jnp.ones((2, 4, 16))
    ws_model = ws_config.make()
    ws_vars = ws_model.init(jax.random.PRNGKey(0), x, training=False)
    ws_out = ws_model.apply(ws_vars, x, training=False)
    self.assertTrue(bool((ws_out == x).all()))

    with self.assertRaisesRegex(ValueError, "num_layers"):
      standard.sequential_mlp(dims=8, num_layers=-1)

  @parameterized.parameters(
      # Redundant consecutive layers
      ("LL", 16, "layer_norm", "silu", 0.1, "Redundant consecutive layers"),
      ("L4 L", 16, "layer_norm", "silu", 0.1, "Redundant consecutive layers"),
      ("NN", 16, "layer_norm", "silu", 0.1, "Redundant consecutive layers"),
      ("AA", 16, "layer_norm", "silu", 0.1, "Redundant consecutive layers"),
      ("DD", 16, "layer_norm", "silu", 0.1, "Redundant consecutive layers"),
      # Missing parameters
      (
          "N",
          16,
          None,
          "silu",
          0.1,
          (
              "Normalization layer 'N' was requested in config, but 'norm'"
              " parameter is None"
          ),
      ),
      (
          "A",
          16,
          "layer_norm",
          None,
          0.1,
          (
              "Activation layer 'A' was requested in config, but 'activation'"
              " parameter is None"
          ),
      ),
      (
          "D",
          16,
          "layer_norm",
          "silu",
          None,
          (
              "Dropout layer 'D' was requested in config, but 'dropout_rate'"
              " is None"
          ),
      ),
      (
          "D",
          16,
          "layer_norm",
          "silu",
          0.0,
          (
              "Dropout layer 'D' was requested in config, but 'dropout_rate'"
              " is None or <= 0.0"
          ),
      ),
      (
          "D",
          16,
          "layer_norm",
          "silu",
          -0.5,
          (
              "Dropout layer 'D' was requested in config, but 'dropout_rate'"
              " is None or <= 0.0"
          ),
      ),
      (
          "L0",
          16,
          "layer_norm",
          "silu",
          0.1,
          "Linear layer multiplier must be strictly positive",
      ),
      (
          "L-3",
          16,
          "layer_norm",
          "silu",
          0.1,
          (
              "Invalid config string:.*contains unsupported characters or"
              " digits not following 'L'"
          ),
      ),
      # Invalid characters or digits not following 'L'
      (
          "L2X",
          16,
          "layer_norm",
          "silu",
          0.1,
          "unsupported characters or digits not following 'L'",
      ),
      (
          "L234A5",
          16,
          "layer_norm",
          "silu",
          0.1,
          "unsupported characters or digits not following 'L'",
      ),
  )
  def test_validation_errors(
      self, config_str, dims, norm, activation, dropout_rate, error_msg
  ):
    with self.assertRaisesRegex(ValueError, error_msg):
      standard.GenericBlockConfig(
          config=config_str,
          dims=dims,
          norm=norm,
          activation=activation,
          dropout_rate=dropout_rate,
      )

  def test_dims_validation(self):
    with self.assertRaisesRegex(ValueError, "dims must be strictly positive"):
      standard.GenericBlockConfig(config="L", dims=0)
    with self.assertRaisesRegex(ValueError, "dims must be strictly positive"):
      standard.GenericBlockConfig(config="L", dims=-5)
    with self.assertRaisesRegex(ValueError, "dropout_rate must be in"):
      standard.GenericBlockConfig(config="LD", dims=8, dropout_rate=1.0)
    with self.assertRaisesRegex(ValueError, "dropout_rate must be in"):
      standard.GenericBlockConfig(config="L", dims=8, dropout_rate=-0.1)

  def test_execution(self):
    config = standard.GenericBlockConfig(
        config="L2 N A D L",
        dims=8,
        norm="batch_norm",
        activation="relu",
        dropout_rate=0.2,
    )
    model = config.make()
    x = jnp.ones((2, 4, 16))
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}

    variables = model.init(rngs, x, training=True)
    y, _ = model.apply(
        variables, x, training=True, rngs=rngs, mutable=["batch_stats"]
    )
    self.assertEqual(y.shape, (2, 4, 8))

  def test_architecture_representation_with_residual(self):
    config = standard.GenericBlockConfig(
        config="NL4ALDR",
        dims=16,
        dropout_rate=0.1,
        norm="layer_norm",
        activation="silu",
    )
    expected = (
        "X = ...\n"
        "Norm(layer_norm)\n"
        "Dense(64)\n"
        "Activation(silu)\n"
        "Dense(16)\n"
        "Dropout(0.1)\n"
        "Residual(X)"
    )
    self.assertEqual(config.architecture(), expected)

  def test_execution_with_residual(self):
    config = standard.modern_residual_mlp(dims=8, dropout_rate=0.2)
    model = config.make()
    x = jnp.ones((2, 4, 8))
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}

    variables = model.init(rngs, x, training=True)
    y = model.apply(variables, x, training=True, rngs=rngs)
    self.assertEqual(y.shape, (2, 4, 8))


class ResidualHelpersAndSequentialTest(parameterized.TestCase):

  @parameterized.parameters(None, 0.0)
  def test_modern_residual_mlp_without_dropout(
      self, dropout_rate: float | None
  ):
    config = standard.modern_residual_mlp(
        dims=16,
        dropout_rate=dropout_rate,
        expansion_ratio=2,
        norm="layer_norm",
        activation="relu",
    )
    self.assertEqual(
        config.architecture(),
        "X = ...\n"
        "Norm(layer_norm)\n"
        "Dense(32)\n"
        "Activation(relu)\n"
        "Dense(16)\n"
        "Residual(X)",
    )
    model = config.make()
    x = jnp.ones((3, 16))
    variables = model.init(jax.random.PRNGKey(0), x, training=True)
    y = model.apply(variables, x, training=True)
    self.assertEqual(y.shape, (3, 16))

  def test_modern_residual_mlp_negative_dropout_raises(self):
    with self.assertRaisesRegex(ValueError, "dropout_rate must be in"):
      standard.modern_residual_mlp(dims=16, dropout_rate=-0.1)

  def test_sequential_empty_and_multistage_execution_grad_and_json(self):
    empty_cfg = standard.SequentialConfig(layers=[])
    self.assertEqual(empty_cfg.architecture(), "Identity")
    x_in = jax.random.normal(jax.random.PRNGKey(5), (3, 5))
    empty_model = empty_cfg.make()
    empty_vars = empty_model.init(jax.random.PRNGKey(0), x_in, training=False)
    np.testing.assert_array_equal(
        empty_model.apply(empty_vars, x_in, training=False), x_in
    )

    seq_cfg = standard.SequentialConfig(
        layers=[
            standard.GenericBlockConfig(
                "LAND", dims=12, norm="layer_norm", dropout_rate=0.3
            ),
            standard.modern_residual_mlp(
                dims=12, dropout_rate=0.3, expansion_ratio=2
            ),
            standard.GenericBlockConfig("NL", dims=4, norm="layer_norm"),
        ]
    )
    restored = standard.SequentialConfig.from_json(seq_cfg.to_json())
    self.assertEqual(restored, seq_cfg)

    holder = _LayerHolder(block=seq_cfg)
    self.assertEqual(_LayerHolder.from_json(holder.to_json()), holder)

    model = restored.make()
    init_rngs = {
        "params": jax.random.PRNGKey(0),
        "dropout": jax.random.PRNGKey(1),
    }
    variables = model.init(init_rngs, x_in, training=True)
    self.assertEqual(
        set(variables["params"].keys()), {"layer_0", "layer_1", "layer_2"}
    )

    eval_a = model.apply(variables, x_in, training=False)
    eval_b = model.apply(variables, x_in, training=False)
    self.assertEqual(eval_a.shape, (3, 4))
    np.testing.assert_array_equal(eval_a, eval_b)

    train_a = model.apply(
        variables,
        x_in,
        training=True,
        rngs={"dropout": jax.random.PRNGKey(2)},
    )
    train_b = model.apply(
        variables,
        x_in,
        training=True,
        rngs={"dropout": jax.random.PRNGKey(3)},
    )
    self.assertFalse(np.allclose(train_a, train_b))

    grads = jax.grad(
        lambda p: jnp.sum(model.apply({"params": p}, x_in, training=False) ** 2)
    )(variables["params"])
    for leaf in jax.tree_util.tree_leaves(grads):
      self.assertTrue(np.all(np.isfinite(leaf)))

  @parameterized.product(
      num_blocks=[0, 1, 2],
      dropout_rate=[None, 0.0, 0.2],
  )
  def test_residual_ingest_feature(
      self, num_blocks: int, dropout_rate: float | None
  ):
    cfg = standard.residual_ingest_feature(
        dims=16,
        dropout_rate=dropout_rate,
        num_blocks=num_blocks,
        expansion_ratio=2,
    )
    if num_blocks == 0:
      self.assertIsInstance(cfg, standard.GenericBlockConfig)
    else:
      self.assertIsInstance(cfg, standard.SequentialConfig)

    holder = _LayerHolder(block=cfg)
    self.assertEqual(_LayerHolder.from_json(holder.to_json()), holder)

    model = cfg.make()
    x = jax.random.normal(jax.random.PRNGKey(10), (2, 4, 5))
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
    variables = model.init(rngs, x, training=True)
    if num_blocks > 0:
      self.assertEqual(
          set(variables["params"].keys()),
          {f"layer_{i}" for i in range(num_blocks + 1)},
      )
    y = model.apply(variables, x, training=True, rngs=rngs)
    self.assertEqual(y.shape, (2, 4, 16))
    self.assertTrue(np.all(np.isfinite(y)))

  @parameterized.product(
      num_blocks=[0, 1, 2],
      dropout_rate=[0.0, 0.2],
  )
  def test_residual_projection(self, num_blocks: int, dropout_rate: float):
    cfg = standard.residual_projection(
        dims=16,
        dropout_rate=dropout_rate,
        num_blocks=num_blocks,
        expansion_ratio=2,
    )
    if num_blocks == 0:
      self.assertIsInstance(cfg, standard.GenericBlockConfig)
    else:
      self.assertIsInstance(cfg, standard.SequentialConfig)
    self.assertTrue(cfg.architecture().endswith("Norm(layer_norm)\nDense(16)"))

    holder = _LayerHolder(block=cfg)
    self.assertEqual(_LayerHolder.from_json(holder.to_json()), holder)

    model = cfg.make()
    x = jax.random.normal(jax.random.PRNGKey(20), (2, 4, 16))
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
    variables = model.init(rngs, x, training=True)
    y = model.apply(variables, x, training=False)
    self.assertEqual(y.shape, (2, 4, 16))
    self.assertTrue(np.any(y > 0.0))
    self.assertTrue(np.any(y < 0.0))

  def test_residual_helpers_validation_errors(self):
    with self.assertRaisesRegex(ValueError, "num_blocks must be non-negative"):
      standard.residual_ingest_feature(dims=16, num_blocks=-1)
    with self.assertRaisesRegex(ValueError, "dropout_rate"):
      standard.residual_ingest_feature(dims=16, dropout_rate=-0.2)
    with self.assertRaisesRegex(ValueError, "dropout_rate"):
      standard.residual_ingest_feature(dims=16, dropout_rate=1.0)
    with self.assertRaisesRegex(ValueError, "num_blocks must be non-negative"):
      standard.residual_projection(dims=16, num_blocks=-1)
    with self.assertRaisesRegex(ValueError, "dropout_rate"):
      standard.residual_projection(dims=16, num_blocks=0, dropout_rate=-0.2)
    with self.assertRaisesRegex(ValueError, "dropout_rate"):
      standard.residual_projection(dims=16, num_blocks=0, dropout_rate=1.5)
    with self.assertRaisesRegex(ValueError, "dropout_rate"):
      standard.modern_residual_mlp(dims=16, dropout_rate=1.0)

  def test_parametric_activation_execution_init_bf16_and_grads(self):
    x = jax.random.normal(jax.random.PRNGKey(7), (3, 6))
    param_cfg = standard.GenericBlockConfig(
        config="P", dims=6, activation="mish"
    )
    self.assertEqual(param_cfg.architecture(), "ParametricActivation(mish)")
    self.assertEqual(
        standard.GenericBlockConfig.from_json(param_cfg.to_json()), param_cfg
    )
    param_model = param_cfg.make()
    param_vars = param_model.init(jax.random.PRNGKey(0), x, training=False)
    self.assertEqual(param_vars["params"]["act_alpha_0"].shape, (6,))
    self.assertEqual(param_vars["params"]["act_alpha_0"].dtype, jnp.float32)
    np.testing.assert_allclose(
        param_model.apply(param_vars, x, training=False),
        jax.nn.mish(x),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        param_model.apply(
            {"params": {"act_alpha_0": jnp.zeros((6,), dtype=jnp.float32)}},
            x,
            training=False,
        ),
        x,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        param_model.apply(
            {
                "params": {
                    "act_alpha_0": jnp.full((6,), 0.25, dtype=jnp.float32)
                }
            },
            x,
            training=False,
        ),
        0.75 * x + 0.25 * jax.nn.mish(x),
        rtol=1e-6,
        atol=1e-6,
    )

    x_bf16 = x.astype(jnp.bfloat16)
    bf16_vars = param_model.init(jax.random.PRNGKey(0), x_bf16, training=False)
    self.assertEqual(bf16_vars["params"]["act_alpha_0"].dtype, jnp.float32)
    self.assertEqual(
        param_model.apply(bf16_vars, x_bf16, training=False).dtype,
        jnp.bfloat16,
    )

    block_cfg = standard.GenericBlockConfig(
        config="LPN", dims=8, norm="layer_norm", activation="mish"
    )
    block_model = block_cfg.make()
    block_vars = block_model.init(jax.random.PRNGKey(0), x, training=False)
    grads = jax.grad(
        lambda p: jnp.sum(
            block_model.apply({"params": p}, x, training=False) ** 2
        )
    )(block_vars["params"])
    for leaf in jax.tree_util.tree_leaves(grads):
      self.assertTrue(np.all(np.isfinite(leaf)))
    self.assertGreater(
        float(jnp.max(jnp.abs(grads["act_alpha_1"]))), 0.0
    )

  def test_parametric_activation_validation_and_fused_decomposition(self):
    for bad_cfg in ("PP", "AP", "PA"):
      with self.assertRaisesRegex(ValueError, "Redundant consecutive"):
        standard.GenericBlockConfig(config=bad_cfg, dims=8, activation="silu")
    with self.assertRaisesRegex(
        ValueError, "Parametric activation layer 'P'.*activation.*None"
    ):
      standard.GenericBlockConfig(config="LP", dims=8, activation=None)

    for config_str in ("LP", "LPL"):
      cfg = standard.GenericBlockConfig(
          config=config_str, dims=8, activation="silu"
      )
      self.assertIsNone(cfg.as_linear_activation_linear())

  @parameterized.parameters(0, 1)
  def test_residual_helpers_with_parametric_activation(self, num_blocks: int):
    cfg = standard.residual_ingest_feature(
        dims=12,
        dropout_rate=0.1,
        num_blocks=num_blocks,
        expansion_ratio=2,
        activation="mish",
        parametric_activation=True,
    )
    self.assertTrue(
        cfg.architecture().startswith("Dense(12)\nParametricActivation(mish)")
    )
    holder = _LayerHolder(block=cfg)
    self.assertEqual(_LayerHolder.from_json(holder.to_json()), holder)

    x = jax.random.normal(jax.random.PRNGKey(11), (3, 5))
    model = cfg.make()
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
    variables = model.init(rngs, x, training=True)
    y = model.apply(variables, x, training=False)
    self.assertEqual(y.shape, (3, 12))
    self.assertTrue(np.all(np.isfinite(y)))

    proj_cfg = standard.residual_projection(
        dims=12,
        dropout_rate=0.0,
        num_blocks=1,
        activation="mish",
        parametric_activation=True,
    )
    self.assertIn("ParametricActivation(mish)", proj_cfg.architecture())
    proj_model = proj_cfg.make()
    proj_vars = proj_model.init(jax.random.PRNGKey(0), y, training=False)
    proj_out = proj_model.apply(proj_vars, y, training=False)
    self.assertEqual(proj_out.shape, (3, 12))
    self.assertTrue(np.all(np.isfinite(proj_out)))


if __name__ == "__main__":
  absltest.main()

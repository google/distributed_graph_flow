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

"""Tests for shared timeseries encoder helpers."""

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax.layers import timeseries_common
import jax
import jax.numpy as jnp
import numpy as np


class TimeseriesCommonTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.mask_schema = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BOOL,
        semantic=schema_lib.FeatureSemantic.MASK,
        shape=(3,),
        is_timeseries=True,
    )

  def test_prepare_masked_sequence_unmasked(self):
    x = jnp.arange(2 * 3 * 2, dtype=jnp.float32).reshape(2, 3, 2)
    prepared = timeseries_common.prepare_masked_sequence(x, None, None)
    np.testing.assert_array_equal(prepared.x, x)
    self.assertIsNone(prepared.mask_expanded)

  def test_prepare_masked_sequence_zeros_nan_and_inf_with_finite_grads(self):
    mask = jnp.array([[False, True, True], [False, False, True]], dtype=bool)
    x = jnp.array(
        [
            [[jnp.nan, jnp.inf], [1.0, 2.0], [3.0, 4.0]],
            [[-jnp.inf, jnp.nan], [9.0, 9.0], [5.0, 6.0]],
        ],
        dtype=jnp.float32,
    )
    prepared = timeseries_common.prepare_masked_sequence(
        x, mask, self.mask_schema
    )
    expected_x = np.array(
        [
            [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0], [5.0, 6.0]],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(prepared.x, expected_x)
    assert prepared.mask_expanded is not None
    self.assertEqual(prepared.mask_expanded.shape, (2, 3, 1))
    self.assertEqual(prepared.mask_expanded.dtype, jnp.float32)

    def loss_fn(x_in: jax.Array) -> jax.Array:
      return jnp.sum(
          timeseries_common.prepare_masked_sequence(
              x_in, mask, self.mask_schema
          ).x
      )

    grads = jax.grad(loss_fn)(x)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
    np.testing.assert_array_equal(
        grads, np.broadcast_to(mask[..., None].astype(np.float32), x.shape)
    )

  @parameterized.named_parameters(
      ("2d_x", (2, 3), None, False),
      ("4d_x", (2, 3, 2, 1), None, False),
      ("mask_without_schema", (2, 3, 2), (2, 3), False),
      ("schema_without_mask", (2, 3, 2), None, True),
      ("wrong_mask_shape", (2, 3, 2), (2, 4), True),
      ("3d_mask", (2, 3, 2), (2, 3, 2), True),
  )
  def test_prepare_masked_sequence_invalid_inputs_raise(
      self, x_shape, mask_shape, use_schema
  ):
    x = jnp.ones(x_shape, dtype=jnp.float32)
    mask = jnp.ones(mask_shape, dtype=bool) if mask_shape is not None else None
    mask_schema = self.mask_schema if use_schema else None
    with self.assertRaises(AssertionError):
      timeseries_common.prepare_masked_sequence(x, mask, mask_schema)

  def test_prepare_masked_sequence_invalid_mask_schema_raises(self):
    x = jnp.ones((2, 3, 2), dtype=jnp.float32)
    mask = jnp.ones((2, 3), dtype=bool)
    for bad_shape in (None, (3, 2)):
      bad_schema = schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.BOOL,
          semantic=schema_lib.FeatureSemantic.MASK,
          shape=bad_shape,
          is_timeseries=True,
      )
      with self.assertRaises(AssertionError):
        timeseries_common.prepare_masked_sequence(x, mask, bad_schema)

  def test_masked_mean_pool(self):
    x = jnp.array(
        [
            [[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    # Unmasked mean over all 3 steps.
    np.testing.assert_allclose(
        timeseries_common.masked_mean_pool(x, None),
        [[2.0, 4.0], [0.0, 0.0]],
    )
    # Masked mean ignores masked positions even with non-finite values:
    # row 0 averages 2 valid steps; row 1 has 0 valid steps -> 0.
    x_unzeroed = jnp.array(
        [
            [[jnp.nan, jnp.inf], [2.0, 4.0], [4.0, 8.0]],
            [[-jnp.inf, jnp.nan], [9.0, 10.0], [11.0, 12.0]],
        ],
        dtype=jnp.float32,
    )
    mask_expanded = jnp.array(
        [[[0.0], [1.0], [1.0]], [[0.0], [0.0], [0.0]]], dtype=jnp.float32
    )
    np.testing.assert_allclose(
        timeseries_common.masked_mean_pool(x_unzeroed, mask_expanded),
        [[3.0, 6.0], [0.0, 0.0]],
    )
    grads = jax.grad(
        lambda x_in: jnp.sum(
            timeseries_common.masked_mean_pool(x_in, mask_expanded)
        )
    )(x_unzeroed)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
    np.testing.assert_allclose(
        grads,
        [
            [[0.0, 0.0], [0.5, 0.5], [0.5, 0.5]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
    )


if __name__ == "__main__":
  absltest.main()

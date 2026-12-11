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

"""Shared masking and pooling helpers for JAX timeseries encoders."""

import dataclasses

from dgf.src.data import schema as schema_lib
import jax.numpy as jnp
import jaxtyping as jt


@dataclasses.dataclass(frozen=True)
class MaskedSequence:
  """Validated 3D sequence tensor and optional expanded float mask.

  Attributes:
    x: Sequence tensor of shape [N, T, C] with masked positions zeroed.
    mask_expanded: Optional float mask of shape [N, T, 1] matching x.dtype, or
      None when no mask is configured.
  """

  x: jt.Float[jt.Array, "N T C"]
  mask_expanded: jt.Float[jt.Array, "N T 1"] | None


def prepare_masked_sequence(
    x: jt.Float[jt.Array, "N T C"],
    mask: jt.Bool[jt.Array, "N T"] | None,
    mask_schema: schema_lib.FeatureSchema | None,
) -> MaskedSequence:
  """Validates a 3D timeseries tensor and mask, zeroing masked positions.

  Args:
    x: 3D sequence tensor of shape (batch_size, sequence_length, channels).
    mask: Optional boolean mask of shape (batch_size, sequence_length) where
      True marks valid positions. Must be provided if and only if mask_schema is
      not None.
    mask_schema: Optional schema describing mask.

  Returns:
    A MaskedSequence holding the NaN-safe masked tensor and expanded float mask.
  """
  assert x.ndim == 3

  mask_expanded = None
  if mask_schema is not None:
    assert mask is not None
    assert mask_schema.shape is not None
    assert len(mask_schema.shape) == 1
    assert mask.ndim == 2 and mask.shape == (x.shape[0], x.shape[1])
    mask_expanded = jnp.expand_dims(mask.astype(x.dtype), axis=-1)
    # jnp.where rather than x * mask: padded slots may hold NaN or inf,
    # and NaN * 0 = NaN would leak through every later layer.
    x = jnp.where(mask[..., jnp.newaxis], x, 0.0)
  else:
    assert mask is None

  return MaskedSequence(x=x, mask_expanded=mask_expanded)


def masked_mean_pool(
    x: jt.Float[jt.Array, "N T C"],
    mask_expanded: jt.Float[jt.Array, "N T 1"] | None,
) -> jt.Float[jt.Array, "N C"]:
  """Pools sequence x over time by averaging valid (non-masked) positions."""
  if mask_expanded is not None:
    valid_counts = jnp.maximum(jnp.sum(mask_expanded, axis=1), 1.0)
    # jnp.where before multiplying so NaN/inf at masked slots cannot leak
    # (NaN * 0 = NaN) into the pooled output or gradients.
    masked_x = jnp.where(mask_expanded != 0, x, 0.0) * mask_expanded
    return jnp.sum(masked_x, axis=1) / valid_counts
  return jnp.mean(x, axis=1)

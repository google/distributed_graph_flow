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

"""Residual MLP."""

import dataclasses
import dataclasses_json
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers.registry import registry as layer_registry
import flax.linen as nn
import jaxtyping as jt


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass
class ResidualMLPV2Config:
  """A [dense + norm + activation + drop-out + residual] * num_layers MLP layer.

  Use GenericBlockConfig instead.

  Structured as: [dense + norm + activation + drop-out + residual] * num_layers

  If the output dim (dims) is different from the input dim, an extra projection
  is applied to residual.

  Attributes:
    dims: The number of hidden units in each dense layer.
    num_layers: The number of layers in the MLP.
    activation: The activation function to use after the normalization. Supports
      all activations in common.get_activation.
    dropout_rate: The dropout rate to apply after the activation. If None, no
      dropout is applied.
    norm: The normalization layer to use. Supports 'batch_norm', 'layer_norm',
      or None.
    residual: Whether to use a residual connection.

  Usage example:
    ```
    layer = ResidualMLPV2Config(dims=64, num_layers=2).make()
    ```
  """

  dims: int
  num_layers: int = 1
  activation: str = "gelu"
  dropout_rate: float | None = 0.1
  norm: str | None = "batch_norm"
  residual: bool = True

  def make(self, name: str | None = None) -> "ResidualMLPV2":
    return ResidualMLPV2(config=self, name=name)


class ResidualMLPV2(nn.Module):
  """A [dense + norm + activation + drop-out + residual] * num_layers MLP layer.

  Use GenericBlock instead.
  """

  config: ResidualMLPV2Config

  @nn.compact
  def __call__(
      self, x: jt.Float[jt.Array, "... D"], training: bool = False
  ) -> jt.Float[jt.Array, "... D"]:

    if self.config.residual:
      residual = x

      if x.shape[-1] != self.config.dims:
        # Extra dense to match the residual to the output dim.
        residual = nn.Dense(self.config.dims, name="residual_proj")(residual)
    else:
      residual = None

    for layer_idx in range(self.config.num_layers):
      x = nn.Dense(self.config.dims, name=f"dense_{layer_idx}")(x)

      if self.config.norm is None:
        pass
      elif self.config.norm == "batch_norm":
        x = nn.BatchNorm(not training, name=f"batch_norm_{layer_idx}")(x)
      elif self.config.norm == "layer_norm":
        x = nn.LayerNorm(name=f"layer_norm_{layer_idx}")(x)
      else:
        raise ValueError(f"Unsupported norm type: {self.config.norm}")

      x = common.get_activation(self.config.activation)(x)

      if self.config.dropout_rate is not None and self.config.dropout_rate > 0:
        x = nn.Dropout(self.config.dropout_rate, deterministic=not training)(x)

    if self.config.residual:
      assert residual is not None
      x = x + residual

    return x

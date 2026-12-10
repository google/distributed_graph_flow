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

"""A collection of modern standard layers."""

from collections.abc import Callable
import dataclasses
import re
import dataclasses_json
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
import flax.linen as nn
import jax.numpy as jnp
import jaxtyping as jt


def norm(
    x: jnp.ndarray,
    norm_name: str | None,
    training: bool,
    name: str | None = None,
) -> jnp.ndarray:
  """Applies a normalization layer to the input."""
  if norm_name is None:
    return x
  if name is None:
    name = norm_name
  if norm_name == "batch_norm":
    return nn.BatchNorm(name=name)(x, use_running_average=not training)
  elif norm_name == "layer_norm":
    return nn.LayerNorm(name=name)(x)
  elif norm_name == "rms_norm":
    return nn.RMSNorm(name=name)(x)
  else:
    raise ValueError(f"Unsupported norm type: {norm_name}")


def _validate_dropout_rate(dropout_rate: float | None) -> None:
  """Validates that dropout_rate is None or in [0.0, 1.0)."""
  if dropout_rate is not None and not 0.0 <= dropout_rate < 1.0:
    raise ValueError(
        f"dropout_rate must be in [0.0, 1.0) or None, got {dropout_rate}."
    )


def modern_residual_mlp(
    dims: int,
    dropout_rate: float | None = 0.1,
    expansion_ratio: int = 4,
    norm: str = "rms_norm",  # pylint: disable=redefined-outer-name
    activation: str = "silu",
    parametric_activation: bool = False,
) -> "GenericBlockConfig":
  """Builds a GenericBlockConfig for a pre-norm residual MLP block."""
  _validate_dropout_rate(dropout_rate)
  has_dropout = dropout_rate is not None and dropout_rate > 0.0
  act_token = "P" if parametric_activation else "A"
  block_str = (
      f"NL{expansion_ratio}{act_token}LDR"
      if has_dropout
      else f"NL{expansion_ratio}{act_token}LR"
  )
  return GenericBlockConfig(
      block_str,
      dims=dims,
      norm=norm,
      activation=activation,
      dropout_rate=dropout_rate if has_dropout else None,
  )


def ingest_feature(dims: int, norm: str = "layer_norm") -> "GenericBlockConfig":
  """Builds a GenericBlockConfig for feature ingestion (config "LAN")."""
  return GenericBlockConfig("LAN", dims=dims, norm=norm)


def sequential_mlp(
    dims: int, num_layers: int = 2, dropout_rate: float | None = None
) -> "GenericBlockConfig":
  """Builds a GenericBlockConfig for a sequential MLP.

  Starts with a leading normalization layer (N), followed by num_layers of
  Linear + Activation (+ optional Dropout), and ends with a final Linear layer.

  Args:
    dims: Hidden and output dimension of each Linear layer.
    num_layers: Number of hidden Linear + Activation (+ Dropout) blocks.
    dropout_rate: Optional dropout rate in [0.0, 1.0).

  Returns:
    A GenericBlockConfig representing the sequential MLP.
  """
  if num_layers < 0:
    raise ValueError(f"num_layers must be >= 0, got {num_layers}.")
  config_parts = ["N"]
  for _ in range(num_layers):
    config_parts.append("LA")
    if dropout_rate is not None and dropout_rate > 0:
      config_parts.append("D")
  config_parts.append("L")
  return GenericBlockConfig(
      "".join(config_parts), dims=dims, dropout_rate=dropout_rate
  )


def identity() -> "GenericBlockConfig":
  """Builds a GenericBlockConfig that acts as an identity block."""
  return GenericBlockConfig("", dims=1)


def parse_config(config_str: str) -> list[tuple[str, int]]:
  """Parses the config string into a list of (layer_type, multiplier) tuples.

  Normalizes whitespace and case. Validates character structure and positive
  multipliers.
  """
  config_str = "".join(config_str.split()).upper()
  if not config_str:
    return []

  # Matches L followed by optional digits, or N, A, P, D, R
  tokens = re.findall(r"(L\d*|N|A|P|D|R)", config_str)

  # If sum of match lengths is not equal to the length of the config string,
  # it means there were invalid characters or invalid digit structures.
  if sum(len(t) for t in tokens) != len(config_str):
    raise ValueError(
        f"Invalid config string: '{config_str}' contains unsupported"
        " characters or digits not following 'L'."
    )

  parsed = []
  for token in tokens:
    char = token[0]
    if char == "L":
      multiplier = int(token[1:]) if len(token) > 1 else 1
      if multiplier <= 0:
        raise ValueError(
            "Linear layer multiplier must be strictly positive, got"
            f" {multiplier}."
        )
      parsed.append(("L", multiplier))
    else:
      parsed.append((char, 1))
  return parsed


def validate_config(layers: list[tuple[str, int]]) -> None:
  """Validates the parsed layers for redundant consecutive steps."""
  for i in range(len(layers) - 1):
    curr_type, _ = layers[i]
    next_type, _ = layers[i + 1]
    if curr_type == next_type:
      raise ValueError(
          f"Redundant consecutive layers of type '{curr_type}' in config."
      )
    if {curr_type, next_type} == {"A", "P"}:
      raise ValueError(
          "Redundant consecutive activation layers"
          f" '{curr_type}' and '{next_type}' in config."
      )


@dataclasses.dataclass(frozen=True)
class LinearActivationLinear:
  """Decomposition of a "LAL" block: Dense(hidden) -> activation -> Dense(out).

  Lets callers apply the two dense layers separately (e.g. on nodes rather
  than on edges) while remaining equivalent to the original block.
  """

  hidden_dims: int
  activation: Callable[[jnp.ndarray], jnp.ndarray]
  output_dims: int


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass
class GenericBlockConfig(common.ArchitectureProvider):
  """Configuration for a generic block parsed from a token string.

  The config string is a case-insensitive sequence of layer tokens (whitespace
  is ignored; an empty string is an identity block; consecutive identical token
  types are rejected):
    - L: Linear (Dense) layer of width dims.
    - L<k>: Linear layer of width dims * k (positive integer multiplier k).
    - N: Normalization layer (configured by norm: rms_norm, layer_norm, or
      batch_norm).
    - A: Activation function (configured by activation).
    - P: Parametric activation (1.0 - alpha) * x + alpha * activation(x), with a
      learned per-channel alpha initialized to 1.0.
    - D: Dropout layer (configured by dropout_rate).
    - R: Residual addition of the block input to the current tensor.

  Usage example:
  ```python
  # A block with normalization, linear, activation, dropout, and linear.
  model = GenericBlockConfig(
      config="NLADL", dims=64, dropout_rate=0.1
  ).make()
  ```
  """

  config: str
  dims: int
  norm: str | None = "rms_norm"
  activation: str | None = "silu"
  dropout_rate: float | None = None

  def __post_init__(self):
    if self.dims <= 0:
      raise ValueError(f"dims must be strictly positive, got {self.dims}.")

    # Validate config on initialization
    parsed = parse_config(self.config)
    validate_config(parsed)

    # Check that requested layers have valid parameters to avoid silent bypasses
    layer_types = {t for t, _ in parsed}
    if "N" in layer_types and self.norm is None:
      raise ValueError(
          "Normalization layer 'N' was requested in config, but 'norm'"
          " parameter is None."
      )
    if "A" in layer_types and self.activation is None:
      raise ValueError(
          "Activation layer 'A' was requested in config, but 'activation'"
          " parameter is None."
      )
    if "P" in layer_types and self.activation is None:
      raise ValueError(
          "Parametric activation layer 'P' was requested in config, but"
          " 'activation' parameter is None."
      )
    if "D" in layer_types and (
        self.dropout_rate is None or self.dropout_rate <= 0.0
    ):
      raise ValueError(
          "Dropout layer 'D' was requested in config, but 'dropout_rate' is"
          " None or <= 0.0."
      )
    _validate_dropout_rate(self.dropout_rate)

  def make(self, name: str | None = None) -> "GenericBlock":
    return GenericBlock(config=self, name=name)

  def as_linear_activation_linear(self) -> LinearActivationLinear | None:
    """Returns the "LAL" decomposition of the block, or None if not applicable.

    Only blocks whose config is exactly "L{a}AL{b}" (Dense, activation, Dense)
    can be decomposed.
    """
    parsed = parse_config(self.config)
    if [t for t, _ in parsed] != ["L", "A", "L"] or self.activation is None:
      return None
    return LinearActivationLinear(
        hidden_dims=self.dims * parsed[0][1],
        activation=common.get_activation(self.activation),
        output_dims=self.dims * parsed[2][1],
    )

  def architecture(self) -> str:
    parsed = parse_config(self.config)
    if not parsed:
      return "Identity"
    parts = []
    has_residual = any(t == "R" for t, _ in parsed)
    if has_residual:
      parts.append("X = ...")

    for layer_type, param in parsed:
      if layer_type == "L":
        parts.append(f"Dense({self.dims * param})")
      elif layer_type == "N":
        parts.append(f"Norm({self.norm})")
      elif layer_type == "A":
        parts.append(f"Activation({self.activation})")
      elif layer_type == "P":
        parts.append(f"ParametricActivation({self.activation})")
      elif layer_type == "D":
        parts.append(f"Dropout({self.dropout_rate})")
      elif layer_type == "R":
        parts.append("Residual(X)")
      else:
        raise ValueError(f"Unknown layer type: {layer_type}")
    return "\n".join(parts)


class GenericBlock(nn.Module):
  """A generic configurable neural network block.

  Usage example:
  ```python
  # A block with: normalization+linear+activation+dropout+linear.
  model = GenericBlockConfig(config="NLADL", dims=16, dropout_rate=0.1).make()
  x = jnp.ones((2, 4, 16))
  rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
  variables = model.init(rngs, x, training=True)
  y, _ = model.apply(
      variables, x, training=True, rngs=rngs, mutable=["batch_stats"]
  )
  ```
  """

  config: GenericBlockConfig

  @nn.compact
  def __call__(
      self, x: jt.Float[jt.Array, "... D"], training: bool = False
  ) -> jt.Float[jt.Array, "... D"]:
    parsed = parse_config(self.config.config)
    if not parsed:
      return x
    residual_input = x

    for idx, (layer_type, param) in enumerate(parsed):
      if layer_type == "L":
        out_dims = self.config.dims * param
        x = nn.Dense(out_dims, name=f"dense_{idx}")(x)
      elif layer_type == "N":
        x = norm(x, self.config.norm, training, name=f"norm_{idx}")
      elif layer_type == "A":
        if self.config.activation is not None:
          x = common.get_activation(self.config.activation)(x)
      elif layer_type == "P":
        if self.config.activation is not None:
          act_fn = common.get_activation(self.config.activation)
          alpha = self.param(
              f"act_alpha_{idx}",
              nn.initializers.ones,
              (x.shape[-1],),
              jnp.float32,
          ).astype(x.dtype)
          x = (1.0 - alpha) * x + alpha * act_fn(x)
      elif layer_type == "D":
        if (
            self.config.dropout_rate is not None
            and self.config.dropout_rate > 0
        ):
          x = nn.Dropout(
              self.config.dropout_rate,
              deterministic=not training,
              name=f"dropout_{idx}",
          )(x)
      elif layer_type == "R":
        x = x + residual_input
      else:
        raise ValueError(f"Unknown layer type: {layer_type}")
    return x


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass
class SequentialConfig(common.ArchitectureProvider):
  """Configuration for a sequence of layers applied in order.

  Attributes:
    layers: Ordered list of layer configurations to apply sequentially.
  """

  layers: list[common.GenericLayer] = layer_registry.field_list()

  def make(self, name: str | None = None) -> "Sequential":
    return Sequential(config=self, name=name)

  def architecture(self) -> str:
    if not self.layers:
      return "Identity"
    return "\n".join(layer.architecture() for layer in self.layers)


class Sequential(nn.Module):
  """Applies a sequence of layers in order.

  Attributes:
    config: Configuration holding the ordered sequence of child layers.
  """

  config: SequentialConfig

  @nn.compact
  def __call__(
      self, x: jt.Float[jt.Array, "... D_in"], training: bool = False
  ) -> jt.Float[jt.Array, "... D_out"]:
    for idx, layer_config in enumerate(self.config.layers):
      x = layer_config.make(name=f"layer_{idx}")(x, training=training)
    return x


def residual_ingest_feature(
    dims: int,
    dropout_rate: float | None = 0.1,
    num_blocks: int = 1,
    expansion_ratio: int = 2,
    norm: str = "layer_norm",  # pylint: disable=redefined-outer-name
    activation: str = "silu",
    parametric_activation: bool = False,
) -> GenericBlockConfig | SequentialConfig:
  """Builds an ingestion block followed by pre-norm residual MLP blocks.

  Projects arbitrary-width inputs to dims via Dense + Activation + Norm (+
  optional Dropout), then refines them with num_blocks pre-norm residual MLP
  blocks. Suitable for pre_mlp and Jumping-Knowledge post_mlp readouts.

  Args:
    dims: Output and hidden base dimension.
    dropout_rate: Dropout rate, or None / 0.0 to disable dropout.
    num_blocks: Number of residual MLP blocks after initial projection.
    expansion_ratio: Hidden width multiplier inside each residual MLP block.
    norm: Normalization type (layer_norm, rms_norm, or batch_norm).
    activation: Activation function name.
    parametric_activation: Whether to use ParametricActivation instead of plain
      Activation in the ingestion and residual blocks.

  Returns:
    A GenericBlockConfig (when num_blocks == 0) or SequentialConfig.
  """
  if num_blocks < 0:
    raise ValueError(f"num_blocks must be non-negative, got {num_blocks}.")
  _validate_dropout_rate(dropout_rate)
  has_dropout = dropout_rate is not None and dropout_rate > 0.0
  eff_dropout = dropout_rate if has_dropout else None
  act_token = "P" if parametric_activation else "A"
  dropout_suffix = "D" if has_dropout else ""
  ingest = GenericBlockConfig(
      f"L{act_token}N{dropout_suffix}",
      dims=dims,
      norm=norm,
      activation=activation,
      dropout_rate=eff_dropout,
  )
  if num_blocks == 0:
    return ingest
  layers: list[common.GenericLayer] = [ingest]
  for _ in range(num_blocks):
    layers.append(
        modern_residual_mlp(
            dims=dims,
            dropout_rate=eff_dropout,
            expansion_ratio=expansion_ratio,
            norm=norm,
            activation=activation,
            parametric_activation=parametric_activation,
        )
    )
  return SequentialConfig(layers=layers)


def residual_projection(
    dims: int,
    dropout_rate: float | None = 0.1,
    num_blocks: int = 1,
    expansion_ratio: int = 2,
    norm: str = "layer_norm",  # pylint: disable=redefined-outer-name
    activation: str = "silu",
    parametric_activation: bool = False,
) -> GenericBlockConfig | SequentialConfig:
  """Builds pre-norm residual MLP blocks followed by a Norm + Dense projection.

  Expects inputs of width dims and ends with an unconstrained linear
  projection, making it suitable for two-tower link prediction post_mlp
  heads before dot-product scoring.

  Args:
    dims: Input, hidden base, and output dimension.
    dropout_rate: Dropout rate, or None / 0.0 to disable dropout.
    num_blocks: Number of residual MLP blocks before final projection.
    expansion_ratio: Hidden width multiplier inside each residual MLP block.
    norm: Normalization type (layer_norm, rms_norm, or batch_norm).
    activation: Activation function name.
    parametric_activation: Whether to use ParametricActivation instead of plain
      Activation inside each residual MLP block.

  Returns:
    A GenericBlockConfig (when num_blocks == 0) or SequentialConfig.
  """
  if num_blocks < 0:
    raise ValueError(f"num_blocks must be non-negative, got {num_blocks}.")
  _validate_dropout_rate(dropout_rate)
  proj = GenericBlockConfig("NL", dims=dims, norm=norm)
  if num_blocks == 0:
    return proj
  layers: list[common.GenericLayer] = [
      modern_residual_mlp(
          dims=dims,
          dropout_rate=dropout_rate,
          expansion_ratio=expansion_ratio,
          norm=norm,
          activation=activation,
          parametric_activation=parametric_activation,
      )
      for _ in range(num_blocks)
  ]
  layers.append(proj)
  return SequentialConfig(layers=layers)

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

"""Common utilities and definitions for JAX in GraphFlow."""

import abc
from collections.abc import Callable
import dataclasses
import enum
from typing import Any, Protocol

from dgf.src.util import log
from flax.core import pretty_repr
import flax.linen as nn
import jax
import jax.nn as jax_nn
import jax.numpy as jnp

# Full precision due to mean/var stats.
DEFAULT_POINTWISE_NORM_PRECISION: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]

# Softmax
DEFAULT_SOFTMAX_PRECISION: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]

# Final loss reduction should be accumulated in full precision
DEFAULT_LOSS_PRECISION: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]


@dataclasses.dataclass
class LogItem:
  """A single log item.

  Attributes:
    step: The current training step.
    metrics: A dictionary of metrics for the current step.
  """

  step: int
  metrics: dict[str, float]


class StopReason(enum.Enum):
  """Why the training loop stopped."""

  MAX_NUM_TRAIN_STEPS = "max_num_train_steps"
  MAX_TRAINING_TIME = "max_training_time"
  EARLY_STOPPING = "early_stopping"
  DATASET_EXHAUSTED = "dataset_exhausted"


class GenericLayer(Protocol):
  """Protocol for objects that define a `make` function and returns nn.Module."""

  def make(self, name: str | None = None) -> nn.Module:
    ...

  def architecture(self) -> str:
    ...


def jnp_name_from_dtype(dtype: jnp.dtype) -> str:
  """Gets a string name for a jnp.dtype object."""
  return dtype.__name__  # pyrefly: ignore[missing-attribute]


def get_activation(name: str) -> Callable[..., Any]:
  """Gets an activation function by string name."""
  try:
    return getattr(jax_nn, name)
  except AttributeError:
    log.info("Did not find activation %s in jax.nn, trying flax.", name)
    try:
      return getattr(nn, name)
    except AttributeError as exc:
      raise AttributeError(
          f"Activation {name} not found in jax.nn or flax.nn"
      ) from exc


def jnp_dtype_from_string(name: str) -> jnp.dtype:
  """Gets a JAX numpy dtype from a string name."""
  try:
    return getattr(jnp, name)
  except AttributeError as exc:
    log.error("Did not find dtype %s", name)
    raise AttributeError(f"dtype {name} is not found in jax.numpy") from exc


def log_info_shape(name: str, value: Any):
  """Logs the shape of a JAX array or a pytree of JAX arrays.

  Args:
    name: The name of the value being logged.
    value: The value to log the shape of.
  """
  model_params_shapes = jax.tree_util.tree_map(lambda x: x.shape, value)
  log.info(f"{name}:\n{pretty_repr(model_params_shapes)}")


def log_info_value(name: str, value: Any):
  """Logs the values of a pytree of JAX arrays during execution.

  Args:
    name: The name of the value being logged.
    value: The value to log.
  """
  jax.debug.print(name + ":\n{value}", value=value)


@jax.jit
def jit_gather_features(
    features: dict[str, jax.Array], node_idxs: jax.Array
) -> dict[str, jax.Array]:
  """Gathers features for specified node indices.

  Args:
    features: A dictionary of feature arrays.
    node_idxs: An array of node indices to gather.

  Returns:
    A dictionary of gathered feature arrays.
  """
  return {k: v[node_idxs] for k, v in features.items()}


@jax.jit
def jit_gather_node_set_features(
    features: dict[str, dict[str, jax.Array]], node_idxs: dict[str, jax.Array]
) -> dict[str, dict[str, jax.Array]]:
  """Gathers the features of several node sets in a single device computation.

  Args:
    features: The feature arrays of each node set.
    node_idxs: The node indices to gather in each node set.

  Returns:
    The gathered feature arrays of each node set of node_idxs.
  """
  return {
      node_set_name: jit_gather_features(
          features[node_set_name], node_set_node_idxs
      )
      for node_set_name, node_set_node_idxs in node_idxs.items()
  }


class ArchitectureProvider(abc.ABC):
  """Abstract class that provides neural net architecture information."""

  @abc.abstractmethod
  def architecture(self) -> str:
    """Returns a string describing the architecture from top to bottom.

    Example:
      ```
      Dense(256)
      Norm(batch norm)
      Actiation(gelu)
      ```
    """
    raise NotImplementedError

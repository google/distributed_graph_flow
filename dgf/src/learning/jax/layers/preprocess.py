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

"""Jax layers for preprocessing graph features before core message passing.

This module provides layers for embedding and transforming graph features,
preparing them for input into graph neural networks.

The main layers are:
  - EmbedFeatureSet: Embeds static and timeseries sequence features for a node
    or edge set into a single dense embedding vector. Static features are
    embedded and concatenated, and timeseries groups are encoded via
    TimeseriesCNNEncoder and concatenated into the final representation.
  - EmbedFeatureGroups: Embeds static features and timeseries sequence groups,
    producing named embedding and mask feature arrays alongside their schemas.
  - EmbedGraph: Applies EmbedFeatureSet to all node sets and to edge sets with
    features within a graph, producing a graph with embedded node and edge
    features.


All the layers follow the 3 steps:
  - A config dataclass e.g. config = EmbedFeatureSetConfig(...)
  - A layer class created with layer = config.make()
  - The application of a layer e.g. layer(x)
  - The output schema of the layer e.g. config.output_schema
"""

import collections
from collections.abc import Sequence
import dataclasses
import math
from typing import Protocol
import dataclasses_json
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import message_passing_ops
from dgf.src.learning.jax.layers import timeseries_cnn
from dgf.src.learning.jax.layers.registry import registry as layer_registry
from dgf.src.util import log
import flax.linen as nn
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class _TimeseriesGroups:
  """Timeseries feature names and mask feature names grouped by sequence group."""

  feature_groups: dict[str, list[str]]
  mask_features: dict[str, str]


def _is_non_mask_timeseries(
    feature_schema: schema_lib.FeatureSchema,
) -> bool:
  """Returns True if the feature is a timeseries sequence (excluding masks)."""
  return (
      feature_schema.is_timeseries
      and feature_schema.semantic != schema_lib.FeatureSemantic.MASK
  )


def _group_timeseries_features(
    schema: schema_lib.FeatureSetSchema,
) -> _TimeseriesGroups:
  """Groups timeseries feature names and mask names by sequence group."""
  feature_groups: dict[str, list[str]] = collections.defaultdict(list)
  mask_features: dict[str, str] = {}
  for feature_name in sorted(schema.keys()):
    feature_schema = schema[feature_name]
    if not feature_schema.is_timeseries:
      continue
    group_name = (
        feature_schema.group
        if feature_schema.group is not None
        else feature_name
    )
    if feature_schema.semantic == schema_lib.FeatureSemantic.MASK:
      mask_features[group_name] = feature_name
    elif _is_non_mask_timeseries(feature_schema):
      feature_groups[group_name].append(feature_name)
  return _TimeseriesGroups(
      feature_groups=dict(feature_groups),
      mask_features=mask_features,
  )


def _concat_last_axis(arrays: Sequence[jax.Array]) -> jax.Array:
  """Concatenates non-empty arrays along their last axis."""
  return arrays[0] if len(arrays) == 1 else jnp.concatenate(arrays, axis=-1)


def _static_embedding_dim(feature_schema: schema_lib.FeatureSchema) -> int:
  """Gets the static width of a non-timeseries EMBEDDING feature."""
  shape = feature_schema.shape
  if shape is not None and len(shape) > 0 and shape[0] is not None:
    return shape[0]
  return 1


def _uniform_range_init(minval: float, maxval: float):
  """Returns a Flax initializer drawing uniformly from [minval, maxval)."""

  def _init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(
        key, shape, dtype=dtype, minval=minval, maxval=maxval
    )

  return _init


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class PBLDConfig:
  """Configuration for batched Periodic-Bias-Linear-DenseNet (PBLD) embeddings.

  Each scalar numerical feature x is mapped to cos(2 * pi * x * w1 + b1) with
  num_frequencies learned frequencies and phases, linearly projected to
  effective_dim - 1 channels (with optional activation), and concatenated with
  the raw scalar x. Frequencies w1 use normal(stddev=frequency_scale); phases b1
  use uniform(-pi, pi); projection weights and biases use
  uniform(-1 / sqrt(num_frequencies), 1 / sqrt(num_frequencies)).

  Attributes:
    num_frequencies: Number of periodic frequencies per scalar feature.
    embedding_dim: Target output width per scalar feature including raw x.
      Must be at least 2 (1 raw scalar plus at least 1 periodic channel).
    frequency_scale: Standard deviation for initializing frequencies.
    activation: Optional activation applied after the linear projection.
    max_total_dim: Optional cap on total PBLD output width across all scalar
      numerical features in a feature set. When the cap forces the per-feature
      width down to 1, the periodic projection is bypassed.
  """

  num_frequencies: int = 16
  embedding_dim: int = 8
  frequency_scale: float = 0.5
  activation: str | None = "silu"
  max_total_dim: int | None = 512

  def __post_init__(self):
    if self.num_frequencies <= 0:
      raise ValueError(
          f"num_frequencies must be positive, got {self.num_frequencies}."
      )
    if self.embedding_dim < 2:
      raise ValueError(
          "embedding_dim must be at least 2 (1 raw scalar plus at least 1"
          " periodic channel); pass pbld=None to disable PBLD, got"
          f" {self.embedding_dim}."
      )
    if not math.isfinite(self.frequency_scale) or self.frequency_scale <= 0.0:
      raise ValueError(
          "frequency_scale must be finite and positive, got"
          f" {self.frequency_scale}."
      )
    if self.max_total_dim is not None and self.max_total_dim <= 0:
      raise ValueError(
          f"max_total_dim must be positive or None, got {self.max_total_dim}."
      )
    if self.activation is not None:
      common.get_activation(self.activation)

  def effective_dim(self, num_scalars: int) -> int:
    """Computes per-feature PBLD output width under max_total_dim."""
    if num_scalars <= 0:
      return 1
    if self.max_total_dim is None:
      return self.embedding_dim
    return max(1, min(self.embedding_dim, self.max_total_dim // num_scalars))

  def architecture(self) -> str:
    """Gets a concise summary string for this PBLD configuration."""
    desc = (
        f"pbld=(freq={self.num_frequencies}, dim={self.embedding_dim},"
        f" scale={self.frequency_scale:g}"
    )
    if self.activation is not None:
      desc += f", act={self.activation}"
    if self.max_total_dim is not None:
      desc += f", max={self.max_total_dim}"
    return desc + ")"


class _BatchedPBLDEmbedding(nn.Module):
  """Vectorized batched periodic embedding for scalar numerical features."""

  config: PBLDConfig
  projected_dim: int

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    num_features = x.shape[1]
    num_freq = self.config.num_frequencies
    bound = 1.0 / math.sqrt(num_freq)
    w1 = self.param(
        "w1",
        nn.initializers.normal(stddev=self.config.frequency_scale),
        (num_features, num_freq),
        jnp.float32,
    )
    b1 = self.param(
        "b1",
        _uniform_range_init(-math.pi, math.pi),
        (num_features, num_freq),
        jnp.float32,
    )
    w2 = self.param(
        "w2",
        _uniform_range_init(-bound, bound),
        (num_features, num_freq, self.projected_dim),
        jnp.float32,
    )
    b2 = self.param(
        "b2",
        _uniform_range_init(-bound, bound),
        (num_features, self.projected_dim),
        jnp.float32,
    )
    periodic = jnp.cos(
        (2.0 * jnp.pi) * x[:, :, None] * w1[None, :, :] + b1[None, :, :]
    )
    projected = jnp.einsum("bnf,nfd->bnd", periodic, w2) + b2[None, :, :]
    if self.config.activation is not None:
      projected = common.get_activation(self.config.activation)(projected)
    return jnp.concatenate(
        [projected.reshape(x.shape[0], num_features * self.projected_dim), x],
        axis=-1,
    )


@dataclasses.dataclass
class EmbedFeatureGroupsConfig:
  """Configuration for the EmbedFeatureGroups layer.

  Attributes:
    categorical_feature_embedding_dim: The dimension of the embedding for
      categorical features.
    normalize_embeddings: Whether to apply LayerNorm to concatenated static
      EMBEDDING features when their total dimension is greater than 1. When pbld
      is set, LayerNorm is applied only to multi-dimensional vector embeddings
      (dim > 1), leaving PBLD scalar outputs unnormalized.
    pbld: Optional PBLD configuration for scalar (dim == 1) static EMBEDDING
      features.
  """

  categorical_feature_embedding_dim: int = 64
  normalize_embeddings: bool = False
  pbld: PBLDConfig | None = None

  def make(
      self, schema: schema_lib.FeatureSetSchema, name: str | None = None
  ) -> "EmbedFeatureGroups":
    return EmbedFeatureGroups(config=self, schema=schema, name=name)

  def output_schema(
      self, schema: schema_lib.FeatureSetSchema
  ) -> schema_lib.FeatureSetSchema:
    """Computes output schemas for static features and timeseries groups."""
    output_schemas = {}

    # 1. Static features
    num_scalar_embeddings = 0
    num_vector_dims = 0
    num_cat_dims = 0
    for feature_name, feature_schema in schema.items():
      if (
          feature_schema.is_timeseries
          or feature_schema.semantic == schema_lib.FeatureSemantic.MASK
      ):
        continue
      if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
        dim = _static_embedding_dim(feature_schema)
        if dim == 1:
          num_scalar_embeddings += 1
        else:
          num_vector_dims += dim
      elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
        num_cat_dims += self.categorical_feature_embedding_dim
      else:
        log.warning(
            f"Feature {feature_name!r} with semantic {feature_schema.semantic}"
            " is unexpected/unsupported for embedding and will be ignored in"
            " output schema calculation."
        )

    if self.pbld is not None and num_scalar_embeddings > 0:
      num_scalar_dims = num_scalar_embeddings * self.pbld.effective_dim(
          num_scalar_embeddings
      )
    else:
      num_scalar_dims = num_scalar_embeddings
    num_static_dims = num_scalar_dims + num_vector_dims + num_cat_dims

    if num_static_dims > 0:
      output_schemas["embedding"] = schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
          shape=(num_static_dims,),
      )

    # 2. Timeseries features grouped by group
    ts_groups = _group_timeseries_features(schema).feature_groups

    for grp_name in sorted(ts_groups.keys()):
      seq_len = None
      total_dim = 0

      # Features in the sequence group may have different channel dimensions
      # (e.g. [T, 2] and [T, 1] or univariate [T]). They are merged by
      # concatenating along the last axis, yielding total dimension [T, sum(D)].
      for feature_name in ts_groups[grp_name]:
        feature_schema = schema[feature_name]
        shape = feature_schema.shape
        # Timeseries features must have a non-empty shape with a defined
        # sequence length at shape[0].
        if shape is None or not shape or shape[0] is None:
          raise ValueError(
              f"Timeseries feature '{feature_name}' in sequence group"
              f" '{grp_name}' must have a defined sequence length (shape[0]"
              f" cannot be None), but got shape={shape}."
          )
        if len(shape) > 2:
          raise ValueError(
              f"Timeseries feature '{feature_name}' in sequence group"
              f" '{grp_name}' has unsupported shape={shape} with {len(shape)}"
              " dimensions. Only 1D (sequence length only, e.g. [T]) or 2D"
              " (sequence length and feature dimension, e.g. [T, D]) shapes are"
              " supported."
          )

        # Validate matching sequence length across all features in the group.
        if seq_len is None:
          seq_len = shape[0]
        elif shape[0] != seq_len:
          raise ValueError(
              f"All timeseries features in sequence group '{grp_name}' must"
              " have matching sequence lengths, but got conflicting lengths:"
              f" feature '{feature_name}' has length {shape[0]}, expected"
              f" {seq_len}."
          )

        if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
          if len(shape) == 2:
            if shape[1] is None or shape[1] <= 0:
              raise ValueError(
                  f"Timeseries feature '{feature_name}' in sequence group"
                  f" '{grp_name}' has invalid feature dimension shape[1]="
                  f"{shape[1]}. Must be a positive integer."
              )
            total_dim += shape[1]
          else:
            total_dim += 1
        elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
          if len(shape) > 1:
            raise ValueError(
                f"Categorical timeseries feature '{feature_name}' in sequence"
                f" group '{grp_name}' must be 1D with shape (sequence_length,),"
                f" but got shape={shape}."
            )
          total_dim += self.categorical_feature_embedding_dim
        else:
          log.warning(
              f"Timeseries feature {feature_name!r} in sequence group"
              f" {grp_name!r} with semantic {feature_schema.semantic} is"
              " unexpected/unsupported for embedding and will be ignored in"
              " output schema calculation."
          )

      if total_dim > 0:
        output_schemas[f"embedding_{grp_name}"] = schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, total_dim),
            is_timeseries=True,
            group=grp_name,
        )
        output_schemas[f"mask_{grp_name}"] = schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.BOOL,
            semantic=schema_lib.FeatureSemantic.MASK,
            shape=(seq_len,),
            is_timeseries=True,
            group=grp_name,
        )

    return output_schemas


class EmbedFeatureGroups(nn.Module):
  """Computes embeddings for static features and timeseries sequence groups.

  For static features:
    Embeds categorical features and direct numeric embeddings into a single
    2D dense embedding `embedding` of shape `(batch_size, static_embed_dim)`.

  For each timeseries group `g`:
    1. Embeds categorical and numeric features, concatenating along axis=-1
       into `embedding_{g}` of shape `(batch_size, seq_len, total_embed_dim)`.
       All features in the group must share the same sequence length `T`.
       Features may have different channel dimensions (e.g., shape `(T, 2)` and
       `(T, 1)` or univariate `(T,)`), which are concatenated along axis=-1
       to produce `(batch_size, T, total_embed_dim)`.
    2. Extracts or generates a boolean mask `mask_{g}` of shape
       `(batch_size, seq_len)`.
    3. Applies masking to zero-out invalid timesteps in `embedding_{g}`.

  Attributes:
    config: The configuration for this layer.
    schema: A `schema_lib.FeatureSetSchema` object defining the expected
      features and their semantic types.

  Usage example:

  ```python
  # Define a schema with static features, timeseries features, and masks
  feature_schema = {
      "static_cat": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_64,
          semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          num_categorical_values=10,
      ),
      "static_embed": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
          shape=(16,),
      ),
      "events_cat": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_32,
          semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          num_categorical_values=50,
          shape=(8,),
          is_timeseries=True,
          group="events",
      ),
      "events_embed": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
          shape=(8, 4),
          is_timeseries=True,
          group="events",
      ),
      "events_mask": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.BOOL,
          semantic=schema_lib.FeatureSemantic.MASK,
          shape=(8,),
          is_timeseries=True,
          group="events",
      ),
  }

  # Instantiate the module via config
  config = EmbedFeatureGroupsConfig(categorical_feature_embedding_dim=32)
  embedder = config.make(schema=feature_schema)

  # Example input data for batch_size=2, seq_len=8
  input_data = {
      "static_cat": jnp.array([1, 4], dtype=jnp.int64),
      "static_embed": jnp.ones((2, 16), dtype=jnp.float32),
      "events_cat": jnp.ones((2, 8), dtype=jnp.int32),
      "events_embed": jnp.ones((2, 8, 4), dtype=jnp.float32),
      "events_mask": jnp.ones((2, 8), dtype=jnp.bool_),
  }

  # Initialize and apply the module
  variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
  outputs = embedder.apply(variables, input_data, training=False)

  # outputs contains:
  # - "embedding": shape (2, 32 + 16) = (2, 48)
  # - "embedding_events": shape (2, 8, 32 + 4) = (2, 8, 36)
  # - "mask_events": shape (2, 8)
  ```
  """

  config: EmbedFeatureGroupsConfig
  schema: schema_lib.FeatureSetSchema

  @nn.compact
  def __call__(
      self,
      features: jax_in_memory_graph.Features,
      training: bool,
  ) -> jax_in_memory_graph.Features:
    outputs: jax_in_memory_graph.Features = {}

    # 1. Process static features
    group_static = (
        self.config.pbld is not None or self.config.normalize_embeddings
    )
    static_embedding_list = []
    scalar_embedding_list = []
    dense_embedding_list = []
    categorical_embedding_list = []
    for feature_name in sorted(self.schema.keys()):
      feature_schema = self.schema[feature_name]
      if (
          feature_schema.is_timeseries
          or feature_schema.semantic == schema_lib.FeatureSemantic.MASK
      ):
        continue
      raw_value = features[feature_name]
      if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
        if raw_value.dtype != jnp.float32:
          raise TypeError(
              f"Feature {feature_name!r} with EMBEDDING semantic must have"
              f" dtype jnp.float32, but got {raw_value.dtype}."
          )
        if raw_value.ndim == 1:
          raw_value = jnp.expand_dims(raw_value, axis=1)
        if raw_value.ndim != 2:
          raise ValueError(
              f"Feature {feature_name!r} with EMBEDDING semantic must have"
              f" ndim 1 or 2, but got {raw_value.ndim}."
          )
        if self.config.pbld is not None and (
            _static_embedding_dim(feature_schema) == 1
        ):
          if raw_value.shape[1] != 1:
            raise ValueError(
                f"Scalar EMBEDDING feature {feature_name!r} expected width 1,"
                f" got shape {raw_value.shape}."
            )
          scalar_embedding_list.append(raw_value)
        elif group_static:
          dense_embedding_list.append(raw_value)
        else:
          static_embedding_list.append(raw_value)
      elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
        if feature_schema.num_categorical_values is None:
          raise ValueError(
              f"Feature {feature_name!r} with CATEGORICAL semantic must have"
              " num_categorical_values specified in its schema."
          )
        if raw_value.dtype not in [jnp.int64, jnp.int32]:
          raise TypeError(
              f"Feature {feature_name!r} with CATEGORICAL semantic must have"
              f" dtype jnp.int64 or jnp.int32, but got {raw_value.dtype}."
          )
        if raw_value.ndim != 1:
          raise ValueError(
              f"Feature {feature_name!r} with CATEGORICAL semantic must have"
              f" ndim == 1, but got {raw_value.ndim}."
          )
        embedding = nn.Embed(
            num_embeddings=feature_schema.num_categorical_values,
            features=self.config.categorical_feature_embedding_dim,
            name=f"embed_{feature_name}",
        )
        embedded_categorical = embedding(raw_value)
        if group_static:
          categorical_embedding_list.append(embedded_categorical)
        else:
          static_embedding_list.append(embedded_categorical)
      else:
        log.warning(
            f"Feature {feature_name!r} with semantic"
            f" {feature_schema.semantic} is unexpected/unsupported for"
            " embedding and will be ignored."
        )

    if group_static:
      # Partition static features so PBLD and LayerNorm apply per kind.
      parts = []
      if scalar_embedding_list:
        scalar_values = _concat_last_axis(scalar_embedding_list)
        assert self.config.pbld is not None
        eff_dim = self.config.pbld.effective_dim(len(scalar_embedding_list))
        if eff_dim > 1:
          # Skip periodic projection when max_total_dim caps width to 1.
          scalar_values = _BatchedPBLDEmbedding(
              config=self.config.pbld,
              projected_dim=eff_dim - 1,
              name="pbld",
          )(scalar_values)
        parts.append(scalar_values)
      if dense_embedding_list:
        dense_embeddings = _concat_last_axis(dense_embedding_list)
        if self.config.normalize_embeddings and dense_embeddings.shape[1] > 1:
          dense_embeddings = nn.LayerNorm(name="embedding_layer_norm")(
              dense_embeddings
          )
        parts.append(dense_embeddings)
      parts.extend(categorical_embedding_list)
      if parts:
        outputs["embedding"] = _concat_last_axis(parts)
    elif static_embedding_list:
      outputs["embedding"] = _concat_last_axis(static_embedding_list)

    # 2. Process timeseries features per sequence group
    grouped = _group_timeseries_features(self.schema)
    ts_groups = grouped.feature_groups
    mask_features = grouped.mask_features

    for grp_name in sorted(ts_groups.keys()):
      feature_names = ts_groups[grp_name]
      group_embedding_list = []

      for feature_name in feature_names:
        feature_schema = self.schema[feature_name]
        raw_value = features[feature_name]

        if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
          if raw_value.dtype != jnp.float32:
            raise TypeError(
                f"Feature {feature_name!r} with EMBEDDING semantic must have"
                f" dtype jnp.float32, but got {raw_value.dtype}."
            )
          if raw_value.ndim == 2:
            raw_value = jnp.expand_dims(raw_value, axis=-1)
          if raw_value.ndim != 3:
            raise ValueError(
                f"Feature {feature_name!r} with EMBEDDING semantic and"
                " is_timeseries=True must have ndim 2 or 3, but got"
                f" {raw_value.ndim}."
            )
          group_embedding_list.append(raw_value)

        elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
          if feature_schema.num_categorical_values is None:
            raise ValueError(
                f"Feature {feature_name!r} with CATEGORICAL semantic and"
                " is_timeseries=True must have num_categorical_values specified"
                " in its schema."
            )
          if raw_value.dtype not in [jnp.int64, jnp.int32]:
            raise TypeError(
                f"Feature {feature_name!r} with CATEGORICAL semantic must have"
                f" dtype jnp.int64 or jnp.int32, but got {raw_value.dtype}."
            )
          if raw_value.ndim != 2:
            raise ValueError(
                f"Feature {feature_name!r} with CATEGORICAL semantic and"
                " is_timeseries=True must have ndim == 2, but got"
                f" {raw_value.ndim}."
            )
          embedding = nn.Embed(
              num_embeddings=feature_schema.num_categorical_values,
              features=self.config.categorical_feature_embedding_dim,
              name=f"embed_{feature_name}",
          )
          group_embedding_list.append(embedding(raw_value))
        else:
          log.warning(
              f"Timeseries feature {feature_name!r} in sequence group"
              f" {grp_name!r} with semantic {feature_schema.semantic} is"
              " unexpected/unsupported for embedding and will be ignored."
          )

      if group_embedding_list:
        ts_embedding = _concat_last_axis(group_embedding_list)
        # Find or generate mask for this group
        mask_name = mask_features.get(grp_name)

        if mask_name is not None and mask_name in features:
          mask = features[mask_name]
          if mask.dtype != jnp.bool_:
            mask = mask.astype(jnp.bool_)
        else:
          mask = jnp.ones(ts_embedding.shape[:2], dtype=jnp.bool_)

        # Zero-out masked timesteps in the embedding
        ts_embedding = jnp.where(
            jnp.expand_dims(mask, axis=-1), ts_embedding, 0.0
        )

        outputs[f"embedding_{grp_name}"] = ts_embedding
        outputs[f"mask_{grp_name}"] = mask

    return outputs


class TimeseriesEncoderConfig(Protocol):
  """Protocol for a configuration that builds a timeseries sequence encoder.

  A timeseries encoder maps a 3D sequence tensor `(batch_size, seq_len,
  channels)` and an optional sequence mask `(batch_size, seq_len)` to a 2D
  static embedding `(batch_size, out_dim)`.

  `TimeseriesCNNEncoderConfig` is the reference implementation.
  """

  out_dim: int

  def make(
      self,
      feature_schema: schema_lib.FeatureSchema,
      mask_schema: schema_lib.FeatureSchema | None = None,
      name: str | None = None,
  ) -> nn.Module:
    ...

  def output_schema(self) -> schema_lib.FeatureSchema:
    ...

  def architecture(self) -> str:
    ...


def _default_timeseries_encoder() -> TimeseriesEncoderConfig:
  """Returns the encoder used when none is configured explicitly."""
  return timeseries_cnn.TimeseriesCNNEncoderConfig(out_dim=64)


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class EmbedFeatureSetConfig:
  """Configuration for the EmbedFeatureSet layer.

  Attributes:
    categorical_feature_embedding_dim: The dimension of the embedding for
      categorical features.
    timeseries_encoder: Configuration of the encoder applied to each timeseries
      sequence group. Its `out_dim` is the dimension of the embedding produced
      for each group. Each group gets its own instance of this encoder, i.e.
      groups share the configuration but not the weights. Defaults to a
      `timeseries_cnn.TimeseriesCNNEncoderConfig(out_dim=64)`.
    normalize_embeddings: Whether to apply LayerNorm to concatenated static
      EMBEDDING features when their total dimension is greater than 1. When pbld
      is set, LayerNorm is applied only to multi-dimensional vector embeddings
      (dim > 1), leaving PBLD scalar outputs unnormalized.
    pbld: Optional PBLD configuration for scalar (dim == 1) static EMBEDDING
      features.
  """

  categorical_feature_embedding_dim: int = 64
  timeseries_encoder: TimeseriesEncoderConfig = layer_registry.field(
      default_factory=_default_timeseries_encoder
  )
  normalize_embeddings: bool = False
  pbld: PBLDConfig | None = None

  def to_feature_groups_config(self) -> EmbedFeatureGroupsConfig:
    """Builds the matching EmbedFeatureGroupsConfig."""
    return EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=self.categorical_feature_embedding_dim,
        normalize_embeddings=self.normalize_embeddings,
        pbld=self.pbld,
    )

  def make(
      self, schema: schema_lib.FeatureSetSchema, name: str | None = None
  ) -> "EmbedFeatureSet":
    return EmbedFeatureSet(config=self, schema=schema, name=name)

  def output_schema(
      self, schema: schema_lib.FeatureSetSchema
  ) -> schema_lib.FeatureSchema | None:
    groups_config = self.to_feature_groups_config()
    groups_schema = groups_config.output_schema(schema)

    total_dim = 0
    for feat_name, feat_schema in groups_schema.items():
      if feat_schema.semantic != schema_lib.FeatureSemantic.EMBEDDING:
        # Skip masks
        assert feat_schema.semantic == schema_lib.FeatureSemantic.MASK
        continue
      if feat_schema.is_timeseries:
        total_dim += self.timeseries_encoder.out_dim
      else:
        static_shape = feat_schema.shape
        if (
            static_shape is None
            or len(static_shape) == 0
            or static_shape[0] is None
        ):
          raise ValueError(
              f"Static embedding {feat_name!r} in groups_schema has invalid"
              f" shape: {static_shape}."
          )
        total_dim += static_shape[0]

    if total_dim == 0:
      return None

    return schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.FLOAT_32,
        semantic=schema_lib.FeatureSemantic.EMBEDDING,
        shape=(total_dim,),
    )


class EmbedFeatureSet(nn.Module):
  """Computes a fixed sized dense embedding for static and timeseries feature values.

  This module delegates to `EmbedFeatureGroups` to embed static features into
  a single concatenated dense embedding of shape `(batch_size, static_dim)`,
  and to embed each timeseries sequence group `g` into `(batch_size, seq_len,
  ts_dim)` with mask `(batch_size, seq_len)`. Each sequence group is then
  encoded into a `(batch_size, out_dim)` embedding via the configured
  `config.timeseries_encoder`. Finally, all static and timeseries group
  embeddings are concatenated along the last axis to produce a single dense
  embedding of shape `(batch_size, total_dim)`.

  Attributes:
    config: The configuration for this layer.
    schema: A `schema_lib.FeatureSetSchema` object defining the expected
      features and their semantic types.

  Usage example:

  ```python

  # Define a schema with static and timeseries features
  feature_schema = {
      "embedding_feature": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
          shape=(16,),
      ),
      "categorical_feature": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_64,
          semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          num_categorical_values=10,
      ),
      "events_embed": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
          shape=(8, 4),
          is_timeseries=True,
          group="events",
      ),
  }

  # Instantiate the module
  embedder = EmbedFeatureSetConfig().make(schema=feature_schema)

  # Example input
  input = {
      "embedding_feature": jnp.ones((1, 16), dtype=jnp.float32),
      "categorical_feature": jnp.array([3], dtype=jnp.int64),
      "events_embed": jnp.ones((1, 8, 4), dtype=jnp.float32),
  }

  # Initialize and apply the module
  variables = embedder.init(jax.random.PRNGKey(0), input, training=False)
  output = embedder.apply(variables, input, training=False)
  ```
  """

  config: EmbedFeatureSetConfig
  schema: schema_lib.FeatureSetSchema

  @nn.compact
  def __call__(
      self,
      features: jax_in_memory_graph.Features,
      training: bool,
  ) -> jnp.ndarray | None:
    groups_config = self.config.to_feature_groups_config()
    groups_embedder = groups_config.make(schema=self.schema)
    groups_outputs = groups_embedder(features, training=training)
    groups_schemas = groups_config.output_schema(self.schema)

    ts_encoder_config = self.config.timeseries_encoder
    embeddings_to_concat = []
    for feat_name, feat_schema in groups_schemas.items():
      if feat_schema.semantic != schema_lib.FeatureSemantic.EMBEDDING:
        # Skip masks
        assert feat_schema.semantic == schema_lib.FeatureSemantic.MASK
        continue
      if feat_schema.is_timeseries:
        group_name = feat_schema.group
        mask_key = f"mask_{group_name}"
        encoder = ts_encoder_config.make(
            feature_schema=feat_schema,
            mask_schema=groups_schemas.get(mask_key),
            name=f"timeseries_encoder_{group_name}",
        )
        embedding = encoder(
            groups_outputs[feat_name],
            mask=groups_outputs.get(mask_key),
            training=training,
        )
      else:
        embedding = groups_outputs[feat_name]
      embeddings_to_concat.append(embedding)

    # No features to embed
    if not embeddings_to_concat:
      return None

    return _concat_last_axis(embeddings_to_concat)


def _num_degree_features(
    schema: schema_lib.GraphSchema, nodeset_name: str
) -> int:
  """Returns the number of incident degree features for a nodeset."""
  count = 0
  for edgeset_schema in schema.edge_sets.values():
    if edgeset_schema.source == nodeset_name:
      count += 1
    if edgeset_schema.target == nodeset_name:
      count += 1
  return count


def _node_log_degrees(
    graph: jax_in_memory_graph.JaxInMemoryGraph,
    schema: schema_lib.GraphSchema,
    nodeset_name: str,
    num_nodes: int,
) -> jax.Array | None:
  """Computes per-incident-edgeset log1p out-degree and in-degree features."""
  degree_dtype = jnp.dtype(jnp.float32)
  log_degrees = []
  for edgeset_name, edgeset_schema in sorted(schema.edge_sets.items()):
    if edgeset_schema.source == nodeset_name:
      out_degrees = message_passing_ops.node_degrees(
          graph.edge_sets[edgeset_name].adjacency[0], num_nodes, degree_dtype
      )
      log_degrees.append(jnp.log1p(out_degrees))
    if edgeset_schema.target == nodeset_name:
      in_degrees = message_passing_ops.node_degrees(
          graph.edge_sets[edgeset_name].adjacency[1], num_nodes, degree_dtype
      )
      log_degrees.append(jnp.log1p(in_degrees))
  if not log_degrees:
    return None
  return _concat_last_axis(log_degrees)


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass
class EmbedGraphConfig(common.ArchitectureProvider):
  """Configuration for "EmbedGraph".

  Attributes:
    feature_embedder: The configuration for the feature embedder layer.
    include_node_degrees: Whether to append per-incident-edgeset log1p
      out-degree and in-degree features to each node set embedding.
  """

  feature_embedder: EmbedFeatureSetConfig = dataclasses.field(
      default_factory=EmbedFeatureSetConfig
  )
  include_node_degrees: bool = False

  def make(
      self, schema: schema_lib.GraphSchema, name: str | None = None
  ) -> "EmbedGraph":
    return EmbedGraph(config=self, schema=schema, name=name)

  def architecture(self) -> str:
    embedder = self.feature_embedder
    parts = [f"cat-embedding={embedder.categorical_feature_embedding_dim}"]
    if embedder.pbld is not None:
      parts.append(embedder.pbld.architecture())
    if embedder.normalize_embeddings:
      parts.append("normalize-embeddings=True")
    if self.include_node_degrees:
      parts.append("node-degrees=True")
    return f"EmbedGraph({', '.join(parts)})"

  def output_schema(
      self, schema: schema_lib.GraphSchema
  ) -> schema_lib.GraphSchema:
    node_sets = {}
    for nodeset_name, nodeset_schema in schema.node_sets.items():
      feature_schema = self.feature_embedder.output_schema(
          nodeset_schema.features
      )
      feature_dim = (
          feature_schema.static_size() if feature_schema is not None else 0
      )
      degree_dim = (
          _num_degree_features(schema, nodeset_name)
          if self.include_node_degrees
          else 0
      )
      node_sets[nodeset_name] = schema_lib.NodeSchema(
          features={
              "embedding": schema_lib.FeatureSchema(
                  format=schema_lib.FeatureFormat.FLOAT_32,
                  semantic=schema_lib.FeatureSemantic.EMBEDDING,
                  shape=(max(feature_dim + degree_dim, 1),),
              )
          }
      )
    edge_sets = {}
    for edgeset_name, edgeset_schema in schema.edge_sets.items():
      feature_schema = self.feature_embedder.output_schema(
          edgeset_schema.features
      )
      if feature_schema is None:
        # Edge sets without features to embed are not modified.
        edge_sets[edgeset_name] = edgeset_schema
      else:
        edge_sets[edgeset_name] = schema_lib.EdgeSchema(
            source=edgeset_schema.source,
            target=edgeset_schema.target,
            features={"embedding": feature_schema},
        )
    return schema_lib.GraphSchema(node_sets=node_sets, edge_sets=edge_sets)


class EmbedGraph(nn.Module):
  """Computes a fixed sized dense embedding for all the features in a graph.

  The features of each node set are replaced by a single "embedding" feature.
  The same applies to the edge sets with features. The edge sets without
  features to embed are not modified.

  Attributes:
    config: The configuration for this layer.
    schema: A GraphSchema object defining the expected graph structure and
      features.
  """

  config: EmbedGraphConfig
  schema: schema_lib.GraphSchema

  @nn.compact
  def __call__(
      self,
      graph: jax_in_memory_graph.JaxInMemoryGraph,
      training: bool,
  ) -> jax_in_memory_graph.JaxInMemoryGraph:

    new_nodesets = {}
    for nodeset_name, nodeset_schema in self.schema.node_sets.items():
      feature_embedder = self.config.feature_embedder.make(
          nodeset_schema.features
      )
      embedding = feature_embedder(
          graph.node_sets[nodeset_name].features, training=training
      )
      num_nodes = graph.node_sets[nodeset_name].num_nodes
      if num_nodes is None:
        raise ValueError(
            f"Nodeset {nodeset_name!r} has num_nodes=None; set num_nodes before"
            " calling EmbedGraph."
        )
      if self.config.include_node_degrees:
        log_degrees = _node_log_degrees(
            graph, self.schema, nodeset_name, num_nodes
        )
        if log_degrees is not None:
          if embedding is None:
            embedding = log_degrees
          else:
            embedding = jnp.concatenate([embedding, log_degrees], axis=-1)
      if embedding is None:
        # Empty feature set and no incident degree features.
        embedding = jnp.ones((num_nodes, 1), dtype=jnp.float32)
      new_nodesets[nodeset_name] = jax_in_memory_graph.JaxInMemoryNodeSet(
          num_nodes=num_nodes,
          features={"embedding": embedding},
      )

    new_edgesets = dict(graph.edge_sets)
    for edgeset_name, edgeset_schema in self.schema.edge_sets.items():
      if (
          self.config.feature_embedder.output_schema(edgeset_schema.features)
          is None
      ):
        # Edge sets without features to embed keep their original state and
        # create no submodule.
        continue
      feature_embedder = self.config.feature_embedder.make(
          edgeset_schema.features, name=f"edge_set_{edgeset_name}"
      )
      edge_set = graph.edge_sets[edgeset_name]
      embedding = feature_embedder(edge_set.features, training=training)
      assert embedding is not None
      new_edgesets[edgeset_name] = jax_in_memory_graph.JaxInMemoryEdgeSet(
          adjacency=edge_set.adjacency, features={"embedding": embedding}
      )
    return jax_in_memory_graph.JaxInMemoryGraph(
        node_sets=new_nodesets, edge_sets=new_edgesets
    )

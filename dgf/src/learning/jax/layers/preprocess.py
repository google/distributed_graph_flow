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
  - EmbedGraph: Applies EmbedFeatureSet to all node sets within a graph,
    producing a graph with embedded node features.
  - EmbedAndHomogenizeGraph: Embeds features for all node sets and then
    homogenizes the graph structure. This means all node sets are merged into a
    single node set, and all edge sets are merged into a single edge set. This
    is useful for models that expect a homogeneous graph input.


All the layers follow the 3 steps:
  - A config dataclass e.g. config = EmbedFeatureSetConfig(...)
  - A layer class created with layer = config.make()
  - The application of a layer e.g. layer(x)
  - The output schema of the layer e.g. config.output_schema
"""

import collections
import dataclasses
from typing import Protocol
import dataclasses_json
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import message_passing_ops
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers import timeseries_cnn
from dgf.src.learning.jax.layers.registry import registry as layer_registry
from dgf.src.transform import homogenize as homogenize_lib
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


@dataclasses.dataclass
class EmbedFeatureGroupsConfig:
  """Configuration for the EmbedFeatureGroups layer.

  Attributes:
    categorical_feature_embedding_dim: The dimension of the embedding for
      categorical features.
    normalize_embeddings: Whether to apply LayerNorm to concatenated static
      EMBEDDING features when their total dimension is greater than 1. When
      True, static EMBEDDING features are grouped before categorical embeddings
      in the concatenated output.
  """

  categorical_feature_embedding_dim: int = 64
  normalize_embeddings: bool = False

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
    num_static_dims = 0
    for feature_name, feature_schema in schema.items():
      if (
          feature_schema.is_timeseries
          or feature_schema.semantic == schema_lib.FeatureSemantic.MASK
      ):
        continue
      if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
        shape = feature_schema.shape
        if shape is not None and len(shape) > 0 and shape[0] is not None:
          num_static_dims += shape[0]
        else:
          num_static_dims += 1
      elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
        num_static_dims += self.categorical_feature_embedding_dim
      else:
        log.warning(
            f"Feature {feature_name!r} with semantic {feature_schema.semantic}"
            " is unexpected/unsupported for embedding and will be ignored in"
            " output schema calculation."
        )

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
    static_embedding_list = []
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
        if self.config.normalize_embeddings:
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
        if self.config.normalize_embeddings:
          categorical_embedding_list.append(embedded_categorical)
        else:
          static_embedding_list.append(embedded_categorical)
      else:
        log.warning(
            f"Feature {feature_name!r} with semantic"
            f" {feature_schema.semantic} is unexpected/unsupported for"
            " embedding and will be ignored."
        )

    if self.config.normalize_embeddings:
      if dense_embedding_list:
        dense_embeddings = (
            dense_embedding_list[0]
            if len(dense_embedding_list) == 1
            else jnp.concatenate(dense_embedding_list, axis=1)
        )
        if dense_embeddings.shape[1] > 1:
          dense_embeddings = nn.LayerNorm(name="embedding_layer_norm")(
              dense_embeddings
          )
        if categorical_embedding_list:
          outputs["embedding"] = jnp.concatenate(
              [dense_embeddings, *categorical_embedding_list], axis=1
          )
        else:
          outputs["embedding"] = dense_embeddings
      elif categorical_embedding_list:
        outputs["embedding"] = jnp.concatenate(
            categorical_embedding_list, axis=1
        )
    elif static_embedding_list:
      outputs["embedding"] = jnp.concatenate(static_embedding_list, axis=1)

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
        ts_embedding = jnp.concatenate(group_embedding_list, axis=-1)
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
      EMBEDDING features when their total dimension is greater than 1.
  """

  categorical_feature_embedding_dim: int = 64
  timeseries_encoder: TimeseriesEncoderConfig = layer_registry.field(
      default_factory=_default_timeseries_encoder
  )
  normalize_embeddings: bool = False

  def make(
      self, schema: schema_lib.FeatureSetSchema, name: str | None = None
  ) -> "EmbedFeatureSet":
    return EmbedFeatureSet(config=self, schema=schema, name=name)

  def output_schema(
      self, schema: schema_lib.FeatureSetSchema
  ) -> schema_lib.FeatureSchema | None:
    groups_config = EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=self.categorical_feature_embedding_dim,
        normalize_embeddings=self.normalize_embeddings,
    )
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
    groups_config = EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=self.config.categorical_feature_embedding_dim,
        normalize_embeddings=self.config.normalize_embeddings,
    )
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

    if len(embeddings_to_concat) == 1:
      return embeddings_to_concat[0]

    return jnp.concatenate(embeddings_to_concat, axis=-1)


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
  if len(log_degrees) == 1:
    return log_degrees[0]
  return jnp.concatenate(log_degrees, axis=-1)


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
    parts = [
        f"cat-embedding={self.feature_embedder.categorical_feature_embedding_dim}"
    ]
    if self.feature_embedder.normalize_embeddings:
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
    return schema_lib.GraphSchema(
        node_sets=node_sets,
        edge_sets=schema.edge_sets,
    )


class EmbedGraph(nn.Module):
  """Compute a fixed sized dense embedding for all the features in a graph.

  Unlike "EmbedAndHomogenizeGraph", "EmbedGraph" does not homogenize the nodes.

  Attributes:
    config: The configuration for this layer.
    schema: A `schema_lib.GraphSchema` object defining the expected graph
      structure and features.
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
    return jax_in_memory_graph.JaxInMemoryGraph(
        node_sets=new_nodesets,
        edge_sets=graph.edge_sets,
    )


@dataclasses.dataclass
class EmbedAndHomogenizeGraphConfig:
  """Config for EmbedAndHomogenizeGraph.

  See "EmbedAndHomogenizeGraph" class for details.

  Attributes:
    target_nodeset: The name of the nodeset that contains the seed nodes.
    node_embedding_dim: The dimension of the node embeddings in the output
      homogeneous graph.
    node_type_dim: The dimension of the node type embeddings.
    categorical_feature_embedding_dim: The dimension of the embedding for
      categorical features.
    ignore_target_nodeset_features: A set of feature names to ignore in the
      target nodeset.
    node_embedding: Module applied to each nodeset to convert the feature value
      + type encoding into a consistent shaped embedding across all the
      nodesets.
  """

  target_nodeset: str
  node_embedding_dim: int = 64
  node_type_dim: int = 16
  categorical_feature_embedding_dim: int = 64
  ignore_target_nodeset_features: list[str] = dataclasses.field(
      default_factory=list
  )
  node_embedding: common.BuildableModule | None = layer_registry.field(
      default=None
  )

  def __post_init__(self):
    if self.node_embedding is None:
      self.node_embedding = standard.ingest_feature(
          dims=self.node_embedding_dim
      )

  def make(
      self, schema: schema_lib.GraphSchema, name: str | None = None
  ) -> "EmbedAndHomogenizeGraph":
    return EmbedAndHomogenizeGraph(config=self, schema=schema, name=name)


class EmbedAndHomogenizeGraph(nn.Module):
  """Convert a heterogeneous graph into a homogeneous one.

  This module takes a heterogeneous graph and transforms it into a single
  homogeneous graph structure suitable for models that operate on homogeneous
  graphs.

  Operations:
    - For each nodeset, all its static and timeseries sequence features are
      first processed into a dense embedding using `EmbedFeatureSet`.
    - The combined embedding is then projected to a fixed size
      `node_embedding_dim` using a dense layer.
    - A learned, nodeset-specific type encoding is added to the
      embedding.
    - All nodesets are merged into a single homogeneous nodeset.
    - All edgesets are merged into a single homogeneous edgeset.
    - The input `seed_node_idxs`, which are indices within the `target_nodeset`,
      are mapped to their corresponding indices in the output homogeneous
      nodeset.

  Usage example:

  ```python
    class MyModel(nn.Module):

    body: gnn_lib.MPNN
    head: classification_lib.ClassificationHead
    config: CoreModelConfig

    @nn.compact
    def __call__(self, batch: Batch, training: bool):
      graph, seed_node_idxs = batch
      homogenize_layer = jax_layer.EmbedAndHomogenizeGraph(
        schema=self.schema,
        target_nodeset=self.config.target_nodeset,
        node_embedding_dim=self.config.node_embedding_dim,
      )
      homo_graph, homoe_nodeset_offsets = homogenize_layer(
          graph, seed_node_idxs, training=training
      )
      homo_schema = homogenize_layer.output_schema
      assert homo_schema is not None

      # Example of application: Convert the graph to a SD graph.
      sd_graph = sparse_deferred_lib.jax_graph_to_sparse_deferred_struct(
        homo_graph, homo_schema)
  ```
  """

  config: EmbedAndHomogenizeGraphConfig
  schema: schema_lib.GraphSchema

  output_schema: int = dataclasses.field(init=False)

  def __post_init__(self):

    projected_nodeset_schemas = {}
    for nodeset_name, nodeset_schema in self.schema.node_sets.items():
      projected_nodeset_schemas[nodeset_name] = schema_lib.NodeSchema(
          features={
              "initial_state": schema_lib.FeatureSchema(
                  format=schema_lib.FeatureFormat.FLOAT_32,
                  semantic=schema_lib.FeatureSemantic.EMBEDDING,
                  shape=(self.config.node_embedding_dim,),
              )
          }
      )
    projected_edgeset_schemas = {}
    for edgeset_name, edgeset_schema in self.schema.edge_sets.items():
      # TODO(gbm) Add support for edgeset features.
      projected_edgeset_schemas[edgeset_name] = schema_lib.EdgeSchema(
          source=edgeset_schema.source,
          target=edgeset_schema.target,
          features={},
      )
    projected_schema = schema_lib.GraphSchema(
        node_sets=projected_nodeset_schemas,
        edge_sets=projected_edgeset_schemas,
    )

    self._homogenizer = homogenize_lib.Homogenizer(projected_schema)
    self.output_schema = self._homogenizer.output_schema()  # pyrefly: ignore[bad-assignment]
    super().__post_init__()

  @nn.compact
  def __call__(
      self,
      graph: jax_in_memory_graph.JaxInMemoryGraph,
      seed_node_idxs: jnp.ndarray,
      training: bool,
  ):

    nodeset_type_embs = nn.Embed(
        num_embeddings=len(self.schema.node_sets),
        features=self.config.node_type_dim,
        name="node_type_embedding",
    )

    process_nodesets = {}
    for nodeset_idx, nodeset_name in enumerate(
        sorted(self.schema.node_sets.keys())
    ):
      nodeset_schema = self.schema.node_sets[nodeset_name]
      nodeset_value = graph.node_sets[nodeset_name]

      # Remove ignored features
      featureset_schema = nodeset_schema.features
      if nodeset_name == self.config.target_nodeset:
        # Filter ignored features.
        featureset_schema = {
            feature_name: feature_schema
            for feature_name, feature_schema in featureset_schema.items()
            if feature_name not in self.config.ignore_target_nodeset_features
        }

      # Project all the feature values into a dense embedding.
      feature_embedder = EmbedFeatureSetConfig(
          categorical_feature_embedding_dim=self.config.categorical_feature_embedding_dim
      ).make(
          schema=featureset_schema,
          name=f"nodeset_feature_embedder_{nodeset_name}",
      )
      feature_embedding = feature_embedder(
          nodeset_value.features, training=training
      )

      # Get the nodeset type encoding embedding.
      nodeset_types = jnp.tile(nodeset_idx, (nodeset_value.num_nodes,))
      nodeset_type_encoding = nodeset_type_embs(nodeset_types)

      if feature_embedding is None:
        # The node has no features, so its initial state is simply the nodeset
        # type embedding.
        node_embedding = nodeset_type_encoding
      else:
        # Concatenate the type and feature embedding.
        node_embedding = jnp.concatenate(
            [feature_embedding, nodeset_type_encoding],
            axis=-1,
        )

      assert self.config.node_embedding is not None
      node_embedding = self.config.node_embedding.make()(node_embedding)

      if node_embedding.shape[-1] != self.config.node_embedding_dim:
        raise ValueError(
            "The output dimension of the node embedding module must be equal"
            f" to node_embedding_dim, but got {node_embedding.shape[-1]} and"
            f" {self.config.node_embedding_dim} respectively."
        )

      process_nodesets[nodeset_name] = jax_in_memory_graph.JaxInMemoryNodeSet(
          features={"initial_state": node_embedding},
          num_nodes=nodeset_value.num_nodes,
      )

    # TODO(gbm): Add support for edgeset features.
    processed_graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets=process_nodesets,
        edge_sets=graph.edge_sets,
    )

    homo_graph, homo_nodeset_offsets = self._homogenizer(processed_graph)
    homo_seed_node_idxs = (
        seed_node_idxs + homo_nodeset_offsets[self.config.target_nodeset]
    )
    return homo_graph, homo_seed_node_idxs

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

"""Tests for common layers."""

from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import jax as jax_io_lib
from dgf.src.learning.jax.layers import preprocess as lib
from dgf.src.learning.jax.layers import timeseries_cnn
from dgf.src.transform import merge as merge_lib
from dgf.src.util import test_util
from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class LayersTest(parameterized.TestCase):

  def test_embed_feature_set(self):
    batch_size = 4
    embedding_dim = 16
    categorical_embed_dim = 64

    input_schema = {
        "embedding_feature": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(embedding_dim,),
        ),
        "categorical_feature": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
        ),
    }

    input = {
        "embedding_feature": jnp.ones(
            (batch_size, embedding_dim), dtype=jnp.float32
        ),
        "categorical_feature": jax.random.randint(
            jax.random.PRNGKey(42),
            (batch_size,),
            minval=0,
            maxval=10,
            dtype=jnp.int32,
        ),
    }
    config = lib.EmbedFeatureSetConfig(
        categorical_feature_embedding_dim=categorical_embed_dim
    )
    embedder = config.make(schema=input_schema)

    variables = embedder.init(jax.random.PRNGKey(0), input, training=False)
    output = embedder.apply(variables, input, training=False)
    expected_output_dim = embedding_dim + categorical_embed_dim
    self.assertEqual(output.shape, (batch_size, expected_output_dim))

    test_util.assert_are_equal(
        self,
        config.output_schema(input_schema),
        schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(expected_output_dim,),
        ),
    )

  def test_embed_graph(self):
    num_nodes_a = 2
    num_nodes_b = 3
    embedding_dim_a = 2
    categorical_feature_embedding_dim = 4

    # Define a sample GraphSchema
    input_graph_schema = schema_lib.GraphSchema(
        node_sets={
            "nodes_a": schema_lib.NodeSchema(
                features={
                    "embed_a": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.EMBEDDING,
                        shape=(embedding_dim_a,),
                    ),
                    "cat_a": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_32,
                        semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                        num_categorical_values=5,
                    ),
                }
            ),
            "nodes_b": schema_lib.NodeSchema(
                features={}  # nodes_b has no features
            ),
        },
        edge_sets={},
    )

    # Create dummy input
    input_graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "nodes_a": jax_in_memory_graph.JaxInMemoryNodeSet(
                features={
                    "embed_a": (
                        jnp.arange(
                            num_nodes_a * embedding_dim_a, dtype=jnp.float32
                        ).reshape(num_nodes_a, embedding_dim_a)
                    ),
                    "cat_a": jnp.arange(num_nodes_a, dtype=jnp.int32) % 5,
                },
                num_nodes=num_nodes_a,
            ),
            "nodes_b": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=num_nodes_b, features={}
            ),
        },
        edge_sets={},
    )
    config = lib.EmbedGraphConfig(
        feature_embedder=lib.EmbedFeatureSetConfig(
            categorical_feature_embedding_dim=categorical_feature_embedding_dim
        )
    )
    embedder = config.make(
        schema=input_graph_schema,
    )
    variables = embedder.init(
        jax.random.PRNGKey(0), input_graph, training=False
    )
    output_graph = embedder.apply(variables, input_graph, training=False)
    in_memory_graph_validate_lib.validate_graph(
        jax_io_lib.jax_graph_to_graph(output_graph),
        config.output_schema(input_graph_schema),
        raise_on_warning=False,
    )
    self.assertEqual(output_graph.node_sets["nodes_a"].num_nodes, num_nodes_a)
    self.assertEqual(output_graph.node_sets["nodes_b"].num_nodes, num_nodes_b)

    # Check output graph
    test_util.assert_are_equal(
        self,
        config.output_schema(input_graph_schema),
        schema_lib.GraphSchema(
            node_sets={
                "nodes_a": schema_lib.NodeSchema(
                    features={
                        "embedding": schema_lib.FeatureSchema(
                            format=schema_lib.FeatureFormat.FLOAT_32,
                            semantic=schema_lib.FeatureSemantic.EMBEDDING,
                            shape=(
                                embedding_dim_a
                                + categorical_feature_embedding_dim,
                            ),
                        )
                    }
                ),
                "nodes_b": schema_lib.NodeSchema(
                    features={
                        "embedding": schema_lib.FeatureSchema(
                            format=schema_lib.FeatureFormat.FLOAT_32,
                            semantic=schema_lib.FeatureSemantic.EMBEDDING,
                            shape=(1,),
                        )
                    }
                ),
            },
            edge_sets={},
        ),
    )

  def test_embed_feature_set_static_and_timeseries(self):
    batch_size = 2
    seq_len = 4
    static_feature_dim = 4
    ts_feature_dim = 2
    categorical_embed_dim = 8
    timeseries_embedding_dim = 8

    input_schema = {
        "cat_static": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=5,
            is_timeseries=False,
        ),
        "embed_static": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(static_feature_dim,),
            is_timeseries=False,
        ),
        "cat_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
            shape=(seq_len,),
            is_timeseries=True,
            group="events",
        ),
        "embed_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, ts_feature_dim),
            is_timeseries=True,
            group="events",
        ),
    }

    input_data = {
        "cat_static": jax.random.randint(
            jax.random.PRNGKey(1), (batch_size,), 0, 5, dtype=jnp.int32
        ),
        "embed_static": jnp.ones(
            (batch_size, static_feature_dim), dtype=jnp.float32
        ),
        "cat_ts": jax.random.randint(
            jax.random.PRNGKey(2), (batch_size, seq_len), 0, 10, dtype=jnp.int32
        ),
        "embed_ts": jnp.ones(
            (batch_size, seq_len, ts_feature_dim), dtype=jnp.float32
        ),
    }

    config = lib.EmbedFeatureSetConfig(
        categorical_feature_embedding_dim=categorical_embed_dim,
        timeseries_encoder=timeseries_cnn.TimeseriesCNNEncoderConfig(
            out_dim=timeseries_embedding_dim
        ),
    )
    embedder = config.make(schema=input_schema)

    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    output = embedder.apply(variables, input_data, training=False)

    expected_dim = (
        categorical_embed_dim + static_feature_dim + timeseries_embedding_dim
    )
    self.assertIsNotNone(output)
    self.assertEqual(output.shape, (batch_size, expected_dim))

    params = variables["params"]
    self.assertIn("EmbedFeatureGroups_0", params)
    self.assertIn("timeseries_encoder_events", params)

    out_schema = config.output_schema(input_schema)
    test_util.assert_are_equal(
        self,
        out_schema,
        schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(expected_dim,),
        ),
    )

  def test_embed_feature_set_timeseries_only_multiple_groups(self):
    batch_size = 2
    seq_len_a = 4
    seq_len_b = 5
    dim_a = 2
    dim_b = 3
    timeseries_embedding_dim = 8

    input_schema = {
        "feat_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len_a, dim_a),
            is_timeseries=True,
            group="group_a",
        ),
        "feat_b": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len_b, dim_b),
            is_timeseries=True,
            group="group_b",
        ),
    }

    input_data = {
        "feat_a": jnp.ones((batch_size, seq_len_a, dim_a), dtype=jnp.float32),
        "feat_b": (
            jnp.ones((batch_size, seq_len_b, dim_b), dtype=jnp.float32) * 2.0
        ),
    }

    config = lib.EmbedFeatureSetConfig(
        timeseries_encoder=timeseries_cnn.TimeseriesCNNEncoderConfig(
            out_dim=timeseries_embedding_dim
        )
    )
    embedder = config.make(schema=input_schema)

    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    output = embedder.apply(variables, input_data, training=False)

    expected_dim = timeseries_embedding_dim * 2
    self.assertIsNotNone(output)
    self.assertEqual(output.shape, (batch_size, expected_dim))

    params = variables["params"]
    self.assertIn("timeseries_encoder_group_a", params)
    self.assertIn("timeseries_encoder_group_b", params)

    out_schema = config.output_schema(input_schema)
    test_util.assert_are_equal(
        self,
        out_schema,
        schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(expected_dim,),
        ),
    )

  def test_embed_feature_set_timeseries_with_mask(self):
    batch_size = 2
    seq_len = 4
    dim_a = 3
    timeseries_embedding_dim = 8

    input_schema = {
        "feat_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, dim_a),
            is_timeseries=True,
            group="group_a",
        ),
        "feat_a_mask": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.BOOL,
            semantic=schema_lib.FeatureSemantic.MASK,
            shape=(seq_len,),
            is_timeseries=True,
            group="group_a",
        ),
    }

    mask = jnp.array(
        [[True, True, False, False], [True, False, False, False]],
        dtype=jnp.bool_,
    )
    x_clean = jax.random.normal(
        jax.random.PRNGKey(7), (batch_size, seq_len, dim_a)
    )
    corruption = jnp.where(~mask[:, :, None], 999.0, 0.0)
    x_corrupted = x_clean + corruption

    input_clean = {"feat_a": x_clean, "feat_a_mask": mask}
    input_corrupted = {"feat_a": x_corrupted, "feat_a_mask": mask}

    config = lib.EmbedFeatureSetConfig(
        timeseries_encoder=timeseries_cnn.TimeseriesCNNEncoderConfig(
            out_dim=timeseries_embedding_dim
        )
    )
    embedder = config.make(schema=input_schema)

    variables = embedder.init(
        jax.random.PRNGKey(0), input_clean, training=False
    )
    out_clean = embedder.apply(variables, input_clean, training=False)
    out_corrupted = embedder.apply(variables, input_corrupted, training=False)

    self.assertEqual(out_clean.shape, (batch_size, timeseries_embedding_dim))
    self.assertTrue(jnp.allclose(out_clean, out_corrupted, atol=1e-5))

  def test_embed_feature_set_empty_schema(self):
    config = lib.EmbedFeatureSetConfig()
    embedder = config.make(schema={})
    variables = embedder.init(jax.random.PRNGKey(0), {}, training=False)
    output = embedder.apply(variables, {}, training=False)
    self.assertIsNone(output)
    self.assertIsNone(config.output_schema({}))

  @parameterized.named_parameters(
      ("none_shape", None),
      ("empty_shape", ()),
      ("none_dimension", (None,)),
  )
  def test_embed_feature_set_invalid_static_embedding_shape(self, shape):
    config = lib.EmbedFeatureSetConfig()
    bad_groups_schema = {
        "embedding": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=shape,
        )
    }
    with mock.patch.object(
        lib.EmbedFeatureGroupsConfig,
        "output_schema",
        return_value=bad_groups_schema,
    ):
      with self.assertRaisesRegex(
          ValueError,
          r"Static embedding 'embedding' in groups_schema has invalid shape:",
      ):
        config.output_schema({})

  def test_embed_feature_groups_static_and_timeseries(self):
    batch_size = 4
    seq_len = 10
    embedding_dim = 16
    categorical_embed_dim = 32

    input_schema = {
        "cat_static": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=5,
            is_timeseries=False,
        ),
        "cat_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
            shape=(seq_len,),
            is_timeseries=True,
            group="group_a",
        ),
        "embed_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, embedding_dim),
            is_timeseries=True,
            group="group_a",
        ),
        "embed_ts_2d": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, 1),
            is_timeseries=True,
            group="group_a",
        ),
        "embed_ts_univariate": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len,),
            is_timeseries=True,
            group="group_a",
        ),
    }

    input_data = {
        "cat_static": jax.random.randint(
            jax.random.PRNGKey(1), (batch_size,), 0, 5, dtype=jnp.int32
        ),
        "cat_ts": jax.random.randint(
            jax.random.PRNGKey(2), (batch_size, seq_len), 0, 10, dtype=jnp.int32
        ),
        "embed_ts": jnp.ones(
            (batch_size, seq_len, embedding_dim), dtype=jnp.float32
        ),
        "embed_ts_2d": jnp.ones((batch_size, seq_len, 1), dtype=jnp.float32),
        "embed_ts_univariate": jnp.ones(
            (batch_size, seq_len), dtype=jnp.float32
        ),
    }

    config = lib.EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=categorical_embed_dim
    )
    embedder = config.make(schema=input_schema)

    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    outputs = embedder.apply(variables, input_data, training=False)

    self.assertIn("embedding", outputs)
    self.assertIn("embedding_group_a", outputs)
    self.assertIn("mask_group_a", outputs)

    expected_ts_dim = categorical_embed_dim + embedding_dim + 1 + 1
    self.assertEqual(
        outputs["embedding"].shape, (batch_size, categorical_embed_dim)
    )
    self.assertEqual(
        outputs["embedding_group_a"].shape,
        (batch_size, seq_len, expected_ts_dim),
    )
    self.assertEqual(outputs["mask_group_a"].shape, (batch_size, seq_len))
    self.assertTrue(jnp.all(outputs["mask_group_a"]))

    out_schema = config.output_schema(input_schema)
    test_util.assert_are_equal(
        self,
        out_schema,
        {
            "embedding": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.FLOAT_32,
                semantic=schema_lib.FeatureSemantic.EMBEDDING,
                shape=(categorical_embed_dim,),
            ),
            "embedding_group_a": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.FLOAT_32,
                semantic=schema_lib.FeatureSemantic.EMBEDDING,
                shape=(seq_len, expected_ts_dim),
                is_timeseries=True,
                group="group_a",
            ),
            "mask_group_a": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.BOOL,
                semantic=schema_lib.FeatureSemantic.MASK,
                shape=(seq_len,),
                is_timeseries=True,
                group="group_a",
            ),
        },
    )

  def test_embed_feature_groups_with_mask(self):
    batch_size = 2
    seq_len = 4
    dim_a = 3

    input_schema = {
        "feat_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, dim_a),
            is_timeseries=True,
            group="group_a",
        ),
        "feat_a_mask": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.BOOL,
            semantic=schema_lib.FeatureSemantic.MASK,
            shape=(seq_len,),
            is_timeseries=True,
            group="group_a",
        ),
    }

    # Mask is True for t=0,1 and False for t=2,3 on batch 0
    mask_data = jnp.array(
        [[True, True, False, False], [True, False, True, False]],
        dtype=jnp.bool_,
    )
    feat_data = jnp.ones((batch_size, seq_len, dim_a), dtype=jnp.float32)

    input_data = {
        "feat_a": feat_data,
        "feat_a_mask": mask_data,
    }

    config = lib.EmbedFeatureGroupsConfig()
    embedder = config.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    outputs = embedder.apply(variables, input_data, training=False)

    self.assertNotIn("embedding", outputs)
    self.assertIn("embedding_group_a", outputs)
    self.assertIn("mask_group_a", outputs)

    ts_out = outputs["embedding_group_a"]
    ts_mask = outputs["mask_group_a"]

    self.assertEqual(ts_out.shape, (batch_size, seq_len, dim_a))
    self.assertEqual(ts_mask.shape, (batch_size, seq_len))

    # Verify invalid steps (False in mask) are zeroed out in ts_out
    self.assertTrue(jnp.all(ts_out[0, 2:, :] == 0.0))
    self.assertTrue(jnp.all(ts_out[0, :2, :] == 1.0))
    self.assertTrue(jnp.all(ts_mask[0, :2]))
    self.assertFalse(jnp.any(ts_mask[0, 2:]))

  def test_embed_feature_groups_multiple_groups(self):
    batch_size = 2
    seq_len_a = 4
    seq_len_b = 6
    dim_a = 3
    dim_b = 5

    input_schema = {
        "feat_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len_a, dim_a),
            is_timeseries=True,
            group="group_a",
        ),
        "feat_b": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len_b, dim_b),
            is_timeseries=True,
            group="group_b",
        ),
    }

    input_data = {
        "feat_a": jnp.ones((batch_size, seq_len_a, dim_a), dtype=jnp.float32),
        "feat_b": (
            jnp.ones((batch_size, seq_len_b, dim_b), dtype=jnp.float32) * 2.0
        ),
    }

    config = lib.EmbedFeatureGroupsConfig()
    embedder = config.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    outputs = embedder.apply(variables, input_data, training=False)

    self.assertIn("embedding_group_a", outputs)
    self.assertIn("mask_group_a", outputs)
    self.assertIn("embedding_group_b", outputs)
    self.assertIn("mask_group_b", outputs)

    self.assertEqual(
        outputs["embedding_group_a"].shape, (batch_size, seq_len_a, dim_a)
    )
    self.assertEqual(outputs["mask_group_a"].shape, (batch_size, seq_len_a))
    self.assertEqual(
        first=outputs["embedding_group_b"].shape,
        second=(batch_size, seq_len_b, dim_b),
    )
    self.assertEqual(outputs["mask_group_b"].shape, (batch_size, seq_len_b))

  def test_embed_feature_groups_mismatched_sequence_length(self):
    input_schema = {
        "cat_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
            shape=(10,),
            is_timeseries=True,
            group="events",
        ),
        "embed_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(12, 8),
            is_timeseries=True,
            group="events",
        ),
    }

    config = lib.EmbedFeatureGroupsConfig()
    with self.assertRaisesRegex(ValueError, "conflicting lengths"):
      config.output_schema(input_schema)

  def test_embed_feature_groups_none_sequence_length(self):
    input_schema_none_shape = {
        "ts_feat": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=None,
            is_timeseries=True,
            group="events",
        ),
    }
    input_schema_none_seq_len = {
        "ts_feat": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(None, 8),
            is_timeseries=True,
            group="events",
        ),
    }

    config = lib.EmbedFeatureGroupsConfig()
    with self.assertRaisesRegex(
        ValueError, "must have a defined sequence length"
    ):
      config.output_schema(input_schema_none_shape)

    with self.assertRaisesRegex(
        ValueError, "must have a defined sequence length"
    ):
      config.output_schema(input_schema_none_seq_len)

  def test_embed_feature_groups_unsupported_shape_dimensions(self):
    input_schema = {
        "ts_3d": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(10, 2, 3),
            is_timeseries=True,
            group="events",
        ),
    }
    config = lib.EmbedFeatureGroupsConfig()
    with self.assertRaisesRegex(ValueError, "unsupported shape"):
      config.output_schema(input_schema)

  def test_embed_feature_groups_invalid_categorical_shape(self):
    input_schema = {
        "cat_ts_2d": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
            shape=(10, 2),
            is_timeseries=True,
            group="events",
        ),
    }
    config = lib.EmbedFeatureGroupsConfig()
    with self.assertRaisesRegex(ValueError, "must be 1D"):
      config.output_schema(input_schema)

  def test_embed_feature_groups_invalid_embedding_feature_dim(self):
    input_schema_none_dim = {
        "ts_embed": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(10, None),
            is_timeseries=True,
            group="events",
        ),
    }
    input_schema_zero_dim = {
        "ts_embed": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(10, 0),
            is_timeseries=True,
            group="events",
        ),
    }
    config = lib.EmbedFeatureGroupsConfig()
    with self.assertRaisesRegex(ValueError, "invalid feature dimension"):
      config.output_schema(input_schema_none_dim)
    with self.assertRaisesRegex(ValueError, "invalid feature dimension"):
      config.output_schema(input_schema_zero_dim)

  def test_embed_feature_groups_invalid_categorical_ndim(self):
    input_schema = {
        "cat_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=10,
            shape=(10,),
            is_timeseries=True,
            group="events",
        ),
    }
    input_data = {
        "cat_ts": jnp.array([1, 2, 3], dtype=jnp.int32),  # 1D instead of 2D
    }
    embedder = lib.EmbedFeatureGroupsConfig().make(schema=input_schema)
    with self.assertRaisesRegex(ValueError, "must have ndim == 2"):
      embedder.init(jax.random.PRNGKey(0), input_data, training=False)

  def test_embed_feature_groups_fallback_group_name(self):
    batch_size = 2
    seq_len = 5
    embedding_dim = 8

    # timeseries features without explicit group specified (group=None)
    input_schema = {
        "ts_feature_one": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, embedding_dim),
            is_timeseries=True,
            group=None,
        ),
        "ts_feature_two": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, embedding_dim),
            is_timeseries=True,
            group=None,
        ),
    }
    input_data = {
        "ts_feature_one": jnp.ones(
            (batch_size, seq_len, embedding_dim), dtype=jnp.float32
        ),
        "ts_feature_two": jnp.ones(
            (batch_size, seq_len, embedding_dim), dtype=jnp.float32
        ) * 3.0,
    }

    config = lib.EmbedFeatureGroupsConfig()
    embedder = config.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    outputs = embedder.apply(variables, input_data, training=False)

    self.assertIn("embedding_ts_feature_one", outputs)
    self.assertIn("mask_ts_feature_one", outputs)
    self.assertIn("embedding_ts_feature_two", outputs)
    self.assertIn("mask_ts_feature_two", outputs)

    out_schema = config.output_schema(input_schema)
    test_util.assert_are_equal(
        self,
        out_schema,
        {
            "embedding_ts_feature_one": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.FLOAT_32,
                semantic=schema_lib.FeatureSemantic.EMBEDDING,
                shape=(seq_len, embedding_dim),
                is_timeseries=True,
                group="ts_feature_one",
            ),
            "mask_ts_feature_one": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.BOOL,
                semantic=schema_lib.FeatureSemantic.MASK,
                shape=(seq_len,),
                is_timeseries=True,
                group="ts_feature_one",
            ),
            "embedding_ts_feature_two": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.FLOAT_32,
                semantic=schema_lib.FeatureSemantic.EMBEDDING,
                shape=(seq_len, embedding_dim),
                is_timeseries=True,
                group="ts_feature_two",
            ),
            "mask_ts_feature_two": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.BOOL,
                semantic=schema_lib.FeatureSemantic.MASK,
                shape=(seq_len,),
                is_timeseries=True,
                group="ts_feature_two",
            ),
        },
    )

  def test_is_non_mask_timeseries(self):
    ts_embed = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.FLOAT_32,
        semantic=schema_lib.FeatureSemantic.EMBEDDING,
        is_timeseries=True,
        group="g1",
    )
    ts_mask = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BOOL,
        semantic=schema_lib.FeatureSemantic.MASK,
        is_timeseries=True,
        group="g1",
    )
    static_embed = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.FLOAT_32,
        semantic=schema_lib.FeatureSemantic.EMBEDDING,
        is_timeseries=False,
    )
    self.assertTrue(lib._is_non_mask_timeseries(ts_embed))
    self.assertFalse(lib._is_non_mask_timeseries(ts_mask))
    self.assertFalse(lib._is_non_mask_timeseries(static_embed))

  def test_unexpected_feature_warning(self):
    input_schema = {
        "unexpected_static": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.NUMERICAL,
        ),
        "unexpected_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.NUMERICAL,
            shape=(4,),
            is_timeseries=True,
            group="ts_g",
        ),
    }
    input_data = {
        "unexpected_static": jnp.array([1.0, 2.0]),
        "unexpected_ts": jnp.ones((2, 4)),
    }
    config = lib.EmbedFeatureGroupsConfig()
    with mock.patch.object(lib.log, "warning") as mock_warn:
      out_schema = config.output_schema(input_schema)
      self.assertEmpty(out_schema)
      self.assertEqual(mock_warn.call_count, 2)

    embedder = config.make(schema=input_schema)
    with mock.patch.object(lib.log, "warning") as mock_warn:
      variables = embedder.init(
          jax.random.PRNGKey(0), input_data, training=False
      )
      self.assertEqual(mock_warn.call_count, 2)
      outputs = embedder.apply(variables, input_data, training=False)
      self.assertEmpty(outputs)
      self.assertEqual(mock_warn.call_count, 4)

  def test_static_mask_skipped_without_warning(self):
    input_schema = {
        "static_embed": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(4,),
        ),
        "static_mask": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.BOOL,
            semantic=schema_lib.FeatureSemantic.MASK,
        ),
    }
    input_data = {
        "static_embed": jnp.ones((2, 4), dtype=jnp.float32),
        "static_mask": jnp.array([True, False], dtype=jnp.bool_),
    }
    config = lib.EmbedFeatureGroupsConfig()
    with mock.patch.object(lib.log, "warning") as mock_warn:
      out_schema = config.output_schema(input_schema)
      embedder = config.make(schema=input_schema)
      variables = embedder.init(
          jax.random.PRNGKey(0), input_data, training=False
      )
      outputs = embedder.apply(variables, input_data, training=False)
      mock_warn.assert_not_called()
    self.assertEqual(list(out_schema.keys()), ["embedding"])
    self.assertEqual(out_schema["embedding"].shape, (4,))
    self.assertEqual(list(outputs.keys()), ["embedding"])
    self.assertEqual(outputs["embedding"].shape, (2, 4))

  def test_static_mask_sharing_timeseries_group_is_ignored(self):
    seq_len = 4
    input_schema = {
        "feat_ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(seq_len, 3),
            is_timeseries=True,
            group="group_a",
        ),
        "static_mask": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.BOOL,
            semantic=schema_lib.FeatureSemantic.MASK,
            is_timeseries=False,
            group="group_a",
        ),
    }
    input_data = {
        "feat_ts": jnp.ones((2, seq_len, 3), dtype=jnp.float32),
        "static_mask": jnp.array([True, False], dtype=jnp.bool_),
    }
    config = lib.EmbedFeatureGroupsConfig()
    embedder = config.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    outputs = embedder.apply(variables, input_data, training=False)
    self.assertEqual(outputs["embedding_group_a"].shape, (2, seq_len, 3))
    self.assertEqual(outputs["mask_group_a"].shape, (2, seq_len))
    self.assertTrue(bool(jnp.all(outputs["mask_group_a"])))


class TimeseriesEncoderConfigTest(parameterized.TestCase):
  """Tests for the pluggable `timeseries_encoder` of `EmbedFeatureSetConfig`."""

  def test_defaults_to_cnn_encoder(self):
    config = lib.EmbedFeatureSetConfig()

    self.assertIsInstance(
        config.timeseries_encoder, timeseries_cnn.TimeseriesCNNEncoderConfig
    )
    self.assertEqual(config.timeseries_encoder.out_dim, 64)

  def test_explicit_encoder_is_kept(self):
    encoder = timeseries_cnn.TimeseriesCNNEncoderConfig(
        out_dim=32, num_layers=4, conv_channels=128
    )
    config = lib.EmbedFeatureSetConfig(timeseries_encoder=encoder)

    self.assertEqual(config.timeseries_encoder, encoder)

  def test_json_round_trip_preserves_encoder(self):
    """`load()` reconstructs the core model config from JSON."""
    config = lib.EmbedGraphConfig(
        feature_embedder=lib.EmbedFeatureSetConfig(
            categorical_feature_embedding_dim=8,
            timeseries_encoder=timeseries_cnn.TimeseriesCNNEncoderConfig(
                out_dim=32, num_layers=3, conv_channels=16, kernel_size=5
            ),
        )
    )

    reconstructed = lib.EmbedGraphConfig.from_json(config.to_json())

    test_util.assert_are_equal(self, reconstructed, config)

  def test_default_encoders_are_independent(self):
    """Mutating one config's default encoder must not affect another's."""
    config = lib.EmbedFeatureSetConfig()
    other_config = lib.EmbedFeatureSetConfig()

    self.assertIsNot(config.timeseries_encoder, other_config.timeseries_encoder)


def _four_case_degree_schema() -> schema_lib.GraphSchema:
  """Returns a heterogeneous schema covering all 4 feature/degree cases."""
  return schema_lib.GraphSchema(
      node_sets={
          "paper": schema_lib.NodeSchema(
              features={
                  "embed": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.EMBEDDING,
                      shape=(3,),
                  )
              }
          ),
          "author": schema_lib.NodeSchema(features={}),
          "isolated_featured": schema_lib.NodeSchema(
              features={
                  "embed": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.EMBEDDING,
                      shape=(2,),
                  )
              }
          ),
          "isolated_featureless": schema_lib.NodeSchema(features={}),
      },
      edge_sets={
          "cites": schema_lib.EdgeSchema(source="paper", target="paper"),
          "writes": schema_lib.EdgeSchema(source="author", target="paper"),
      },
  )


class NodeDegreesAndNormalizeEmbeddingsTest(parameterized.TestCase):

  def test_embed_graph_include_node_degrees_all_four_nodeset_cases(self):
    schema = _four_case_degree_schema()
    paper_embed = jnp.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=jnp.float32
    )
    isolated_embed = jnp.array([[-1.0, 0.5], [2.5, -3.0]], dtype=jnp.float32)
    # cites: (0->0) self-loop, (0->1) multi-edge x2, (2->1).
    # paper out_deg = [3, 0, 1], in_deg = [1, 3, 0].
    cites_adj = jnp.array([[0, 0, 0, 2], [0, 1, 1, 1]], dtype=jnp.int32)
    # writes: (0->1), (0->2), (1->1).
    # author (3 nodes) out_deg = [2, 1, 0]; paper in_deg = [0, 2, 1].
    writes_adj = jnp.array([[0, 0, 1], [1, 2, 1]], dtype=jnp.int32)

    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "paper": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=3, features={"embed": paper_embed}
            ),
            "author": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=3, features={}
            ),
            "isolated_featured": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2, features={"embed": isolated_embed}
            ),
            "isolated_featureless": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2, features={}
            ),
        },
        edge_sets={
            "cites": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=cites_adj
            ),
            "writes": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=writes_adj
            ),
        },
    )

    config = lib.EmbedGraphConfig(include_node_degrees=True)
    out_schema = config.output_schema(schema)
    self.assertEqual(
        out_schema.node_sets["paper"].features["embedding"].shape, (6,)
    )
    self.assertEqual(
        out_schema.node_sets["author"].features["embedding"].shape, (1,)
    )
    self.assertEqual(
        out_schema.node_sets["isolated_featured"].features["embedding"].shape,
        (2,),
    )
    self.assertEqual(
        out_schema.node_sets["isolated_featureless"]
        .features["embedding"]
        .shape,
        (1,),
    )

    model = config.make(schema=schema)
    variables = model.init(jax.random.PRNGKey(0), graph, training=False)
    output_graph = model.apply(variables, graph, training=False)
    in_memory_graph_validate_lib.validate_graph(
        jax_io_lib.jax_graph_to_graph(output_graph),
        out_schema,
        raise_on_warning=False,
    )

    expected_paper = np.concatenate(
        [
            np.asarray(paper_embed),
            np.log1p([[3.0], [0.0], [1.0]]),
            np.log1p([[1.0], [3.0], [0.0]]),
            np.log1p([[0.0], [2.0], [1.0]]),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(
        output_graph.node_sets["paper"].features["embedding"],
        expected_paper,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        output_graph.node_sets["author"].features["embedding"],
        np.log1p([[2.0], [1.0], [0.0]]),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        output_graph.node_sets["isolated_featured"].features["embedding"],
        np.asarray(isolated_embed),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        output_graph.node_sets["isolated_featureless"].features["embedding"],
        np.ones((2, 1), dtype=np.float32),
    )

  def test_embed_graph_include_node_degrees_empty_adjacencies(self):
    schema = _four_case_degree_schema()
    empty_adj = jnp.zeros((2, 0), dtype=jnp.int32)
    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "paper": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2,
                features={"embed": jnp.ones((2, 3), dtype=jnp.float32)},
            ),
            "author": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2, features={}
            ),
            "isolated_featured": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2,
                features={"embed": jnp.ones((2, 2), dtype=jnp.float32)},
            ),
            "isolated_featureless": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2, features={}
            ),
        },
        edge_sets={
            "cites": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=empty_adj
            ),
            "writes": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=empty_adj
            ),
        },
    )
    config = lib.EmbedGraphConfig(include_node_degrees=True)
    model = config.make(schema=schema)
    variables = model.init(jax.random.PRNGKey(0), graph, training=False)
    output_graph = model.apply(variables, graph, training=False)

    paper_out = output_graph.node_sets["paper"].features["embedding"]
    author_out = output_graph.node_sets["author"].features["embedding"]
    self.assertEqual(paper_out.dtype, jnp.float32)
    self.assertEqual(author_out.dtype, jnp.float32)
    np.testing.assert_array_equal(paper_out[:, 3:], np.zeros((2, 3)))
    np.testing.assert_array_equal(author_out, np.zeros((2, 1)))

  def test_embed_graph_include_node_degrees_ignores_sentinel_padding_and_grad_finite(
      self,
  ):
    schema = schema_lib.GraphSchema(
        node_sets={
            "paper": schema_lib.NodeSchema(
                features={
                    "embed": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.EMBEDDING,
                        shape=(3,),
                    )
                }
            ),
            "author": schema_lib.NodeSchema(features={}),
        },
        edge_sets={
            "cites": schema_lib.EdgeSchema(source="paper", target="paper"),
            "writes": schema_lib.EdgeSchema(source="author", target="paper"),
        },
    )
    unpadded_np = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "paper": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=3,
                features={
                    "embed": np.array(
                        [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0], [2.0, 1.0, 4.0]],
                        dtype=np.float32,
                    )
                },
            ),
            "author": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={}
            ),
        },
        edge_sets={
            "cites": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 2]], dtype=np.int32)
            ),
            "writes": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 1], [0, 2, 1]], dtype=np.int32)
            ),
        },
    )
    padding = padding_lib.Padding(
        node_sets={
            "paper": padding_lib.NodeSetPadding(num_nodes=7),
            "author": padding_lib.NodeSetPadding(num_nodes=5),
        },
        edge_sets={
            "cites": padding_lib.EdgeSetPadding(num_edges=9),
            "writes": padding_lib.EdgeSetPadding(num_edges=10),
        },
    )
    padded_np, _ = merge_lib.GraphMerger(schema, padding)([unpadded_np])

    unpadded_jax = jax_io_lib.graph_to_jax_graph(unpadded_np)
    padded_jax = jax_io_lib.graph_to_jax_graph(padded_np)

    class _EmbedAndProject(nn.Module):
      graph_schema: schema_lib.GraphSchema

      @nn.compact
      def __call__(
          self, graph: jax_in_memory_graph.JaxInMemoryGraph
      ) -> dict[str, jax.Array]:
        embedded = lib.EmbedGraphConfig(include_node_degrees=True).make(
            schema=self.graph_schema
        )(graph, training=False)
        outputs = {}
        for nodeset_name in self.graph_schema.node_sets:
          x = embedded.node_sets[nodeset_name].features["embedding"]
          x = nn.Dense(8, name=f"dense_{nodeset_name}")(x)
          x = nn.LayerNorm(name=f"ln_{nodeset_name}")(x)
          outputs[nodeset_name] = x
        return outputs

    net = _EmbedAndProject(graph_schema=schema)
    variables = net.init(jax.random.PRNGKey(0), unpadded_jax)
    unpadded_out = net.apply(variables, unpadded_jax)
    padded_out = net.apply(variables, padded_jax)

    np.testing.assert_allclose(
        padded_out["paper"][:3], unpadded_out["paper"], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        padded_out["author"][:2], unpadded_out["author"], rtol=1e-6, atol=1e-6
    )
    self.assertTrue(np.all(np.isfinite(padded_out["paper"][3:])))
    self.assertTrue(np.all(np.isfinite(padded_out["author"][2:])))

    def loss_fn(params):
      out = net.apply({"params": params}, padded_jax)
      return jnp.sum(out["paper"][:3] ** 2) + jnp.sum(out["author"][:2] ** 2)

    grads = jax.grad(loss_fn)(variables["params"])
    for leaf in jax.tree_util.tree_leaves(grads):
      self.assertTrue(np.all(np.isfinite(leaf)))

  def test_embed_feature_groups_normalize_embeddings(self):
    input_schema = {
        "emb_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(8,),
        ),
        "emb_b": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(4,),
        ),
        "cat_c": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=6,
        ),
    }
    k1, k2 = jax.random.split(jax.random.PRNGKey(11))
    input_data = {
        "emb_a": 100.0 * jax.random.normal(k1, (5, 8), dtype=jnp.float32),
        "emb_b": 0.01 * jax.random.normal(k2, (5, 4), dtype=jnp.float32),
        "cat_c": jnp.array([0, 1, 2, 3, 4], dtype=jnp.int32),
    }

    norm_embedder = lib.EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=6, normalize_embeddings=True
    ).make(schema=input_schema)
    variables = norm_embedder.init(
        jax.random.PRNGKey(0), input_data, training=False
    )
    self.assertIn("embedding_layer_norm", variables["params"])
    outputs = norm_embedder.apply(variables, input_data, training=False)
    embedding = outputs["embedding"]
    self.assertEqual(embedding.shape, (5, 18))

    dense_slice = embedding[:, :12]
    np.testing.assert_allclose(
        jnp.mean(dense_slice, axis=-1), jnp.zeros((5,)), atol=1e-5
    )
    np.testing.assert_allclose(
        jnp.var(dense_slice, axis=-1), jnp.ones((5,)), rtol=1e-4, atol=1e-4
    )
    expected_cat = variables["params"]["embed_cat_c"]["embedding"][
        input_data["cat_c"]
    ]
    np.testing.assert_allclose(
        embedding[:, 12:], expected_cat, rtol=1e-6, atol=1e-6
    )

    fs_config = lib.EmbedFeatureSetConfig(
        categorical_feature_embedding_dim=6, normalize_embeddings=True
    )
    fs_embedder = fs_config.make(schema=input_schema)
    fs_vars = fs_embedder.init(
        jax.random.PRNGKey(0), input_data, training=False
    )
    fs_out = fs_embedder.apply(fs_vars, input_data, training=False)
    self.assertEqual(fs_out.shape, (5, 18))
    np.testing.assert_allclose(
        jnp.mean(fs_out[:, :12], axis=-1), jnp.zeros((5,)), atol=1e-5
    )

  def test_embed_feature_groups_normalize_embeddings_edge_cases(self):
    # 1. Empty, categorical-only, and timeseries-only: no LayerNorm created.
    for schema_case, data_case in (
        ({}, {}),
        (
            {
                "cat": schema_lib.FeatureSchema(
                    format=schema_lib.FeatureFormat.INTEGER_32,
                    semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                    num_categorical_values=5,
                )
            },
            {"cat": jnp.array([1, 2, 3], dtype=jnp.int32)},
        ),
        (
            {
                "ts": schema_lib.FeatureSchema(
                    format=schema_lib.FeatureFormat.FLOAT_32,
                    semantic=schema_lib.FeatureSemantic.EMBEDDING,
                    shape=(4, 2),
                    is_timeseries=True,
                )
            },
            {"ts": jnp.ones((3, 4, 2), dtype=jnp.float32)},
        ),
    ):
      embedder = lib.EmbedFeatureGroupsConfig(normalize_embeddings=True).make(
          schema=schema_case
      )
      variables = embedder.init(
          jax.random.PRNGKey(0), data_case, training=False
      )
      self.assertNotIn("embedding_layer_norm", variables.get("params", {}))

    # 2. Single 1D scalar EMBEDDING feature: preserved without collapsing to 0.
    scalar_schema = {
        "scalar": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        )
    }
    scalar_values = jnp.array([1.0, -1.0, 2.0], dtype=jnp.float32)
    scalar_embedder = lib.EmbedFeatureGroupsConfig(
        normalize_embeddings=True
    ).make(schema=scalar_schema)
    scalar_vars = scalar_embedder.init(
        jax.random.PRNGKey(0), {"scalar": scalar_values}, training=False
    )
    self.assertNotIn("embedding_layer_norm", scalar_vars.get("params", {}))
    scalar_out = scalar_embedder.apply(
        scalar_vars, {"scalar": scalar_values}, training=False
    )["embedding"]
    np.testing.assert_allclose(
        scalar_out, jnp.expand_dims(scalar_values, axis=1), rtol=1e-6, atol=1e-6
    )

    # 3. Combined include_node_degrees=True + normalize_embeddings=True does not
    # collapse 1-edgeset featureless nodesets.
    graph_schema = schema_lib.GraphSchema(
        node_sets={
            "author": schema_lib.NodeSchema(features={}),
            "paper": schema_lib.NodeSchema(
                features={
                    "embed": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.EMBEDDING,
                        shape=(4,),
                    )
                }
            ),
        },
        edge_sets={
            "writes": schema_lib.EdgeSchema(source="author", target="paper")
        },
    )
    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "author": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=3, features={}
            ),
            "paper": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=2,
                features={
                    "embed": jnp.array(
                        [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]],
                        dtype=jnp.float32,
                    )
                },
            ),
        },
        edge_sets={
            "writes": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0, 1], [0, 1, 1]], dtype=jnp.int32)
            )
        },
    )
    both_config = lib.EmbedGraphConfig(
        include_node_degrees=True,
        feature_embedder=lib.EmbedFeatureSetConfig(normalize_embeddings=True),
    )
    both_model = both_config.make(schema=graph_schema)
    both_vars = both_model.init(jax.random.PRNGKey(0), graph, training=False)
    both_out = both_model.apply(both_vars, graph, training=False)
    np.testing.assert_allclose(
        both_out.node_sets["author"].features["embedding"],
        np.log1p([[2.0], [1.0], [0.0]]),
        rtol=1e-6,
        atol=1e-6,
    )

  def test_embed_graph_architecture_and_json_round_trip(self):
    default_cfg = lib.EmbedGraphConfig()
    self.assertEqual(default_cfg.architecture(), "EmbedGraph(cat-embedding=64)")
    self.assertEqual(
        lib.EmbedGraphConfig.from_json(default_cfg.to_json()), default_cfg
    )

    enabled_cfg = lib.EmbedGraphConfig(
        include_node_degrees=True,
        feature_embedder=lib.EmbedFeatureSetConfig(
            categorical_feature_embedding_dim=32,
            normalize_embeddings=True,
        ),
    )
    self.assertEqual(
        enabled_cfg.architecture(),
        "EmbedGraph(cat-embedding=32, normalize-embeddings=True,"
        " node-degrees=True)",
    )
    self.assertEqual(
        lib.EmbedGraphConfig.from_json(enabled_cfg.to_json()), enabled_cfg
    )

    legacy_dict = default_cfg.to_dict()
    legacy_dict.pop("include_node_degrees")
    legacy_dict["feature_embedder"].pop("normalize_embeddings")
    legacy_dict["feature_embedder"]["categorical_feature_embedding_dim"] = 16
    legacy_cfg = lib.EmbedGraphConfig.from_dict(legacy_dict)
    self.assertFalse(legacy_cfg.include_node_degrees)
    self.assertFalse(legacy_cfg.feature_embedder.normalize_embeddings)
    self.assertEqual(legacy_cfg.architecture(), "EmbedGraph(cat-embedding=16)")

  def test_node_log_degrees_independent_of_edgeset_insertion_order(self):
    graph = jax_in_memory_graph.JaxInMemoryGraph(
        node_sets={
            "n": jax_in_memory_graph.JaxInMemoryNodeSet(
                num_nodes=3, features={}
            )
        },
        edge_sets={
            "e_b": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[0, 0, 1], [1, 2, 2]], dtype=jnp.int32),
                features={},
            ),
            "e_a": jax_in_memory_graph.JaxInMemoryEdgeSet(
                adjacency=jnp.array([[2], [0]], dtype=jnp.int32),
                features={},
            ),
        },
    )
    schema_ab = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e_a": schema_lib.EdgeSchema(source="n", target="n", features={}),
            "e_b": schema_lib.EdgeSchema(source="n", target="n", features={}),
        },
    )
    schema_ba = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e_b": schema_lib.EdgeSchema(source="n", target="n", features={}),
            "e_a": schema_lib.EdgeSchema(source="n", target="n", features={}),
        },
    )
    deg_ab = lib._node_log_degrees(graph, schema_ab, "n", num_nodes=3)
    deg_ba = lib._node_log_degrees(graph, schema_ba, "n", num_nodes=3)
    assert deg_ab is not None and deg_ba is not None
    np.testing.assert_allclose(deg_ab, deg_ba, atol=1e-6)

  def test_pbld_scalar_vs_vector_math_grads_and_activation(self):
    input_schema = {
        "s1": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
        "s2": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(1,),
        ),
        "vec": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(3,),
        ),
    }
    input_data = {
        "s1": jnp.array([0.1, -0.4, 0.5], dtype=jnp.float32),
        "s2": jnp.array([[0.2], [0.3], [-0.5]], dtype=jnp.float32),
        "vec": jnp.arange(9, dtype=jnp.float32).reshape(3, 3),
    }
    cfg = lib.EmbedFeatureGroupsConfig(
        pbld=lib.PBLDConfig(
            num_frequencies=8,
            embedding_dim=4,
            frequency_scale=0.2,
            activation=None,
        )
    )
    out_schema = cfg.output_schema(input_schema)
    self.assertEqual(out_schema["embedding"].shape, (2 * 4 + 3,))

    embedder = cfg.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    pbld_params = variables["params"]["pbld"]
    self.assertEqual(pbld_params["w1"].shape, (2, 8))
    self.assertEqual(pbld_params["b1"].shape, (2, 8))
    self.assertEqual(pbld_params["w2"].shape, (2, 8, 3))
    self.assertEqual(pbld_params["b2"].shape, (2, 3))
    for leaf in jax.tree_util.tree_leaves(pbld_params):
      self.assertEqual(leaf.dtype, jnp.float32)

    out = embedder.apply(variables, input_data, training=False)["embedding"]
    self.assertEqual(out.shape, (3, 11))

    x_scalars = jnp.concatenate(
        [jnp.expand_dims(input_data["s1"], axis=1), input_data["s2"]], axis=1
    )
    periodic = jnp.cos(
        2.0 * jnp.pi * x_scalars[:, :, None] * pbld_params["w1"][None, :, :]
        + pbld_params["b1"][None, :, :]
    )
    projected = (
        jnp.einsum("bnf,nfd->bnd", periodic, pbld_params["w2"])
        + pbld_params["b2"][None, :, :]
    )
    expected_pbld = jnp.concatenate(
        [projected.reshape(3, 6), x_scalars], axis=-1
    )
    np.testing.assert_allclose(out[:, :8], expected_pbld, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        out[:, 8:], input_data["vec"], rtol=1e-6, atol=1e-6
    )

    # Hand-derived analytical check: w1=0, b1=0 -> cos(0)=1, w2=1, b2=0 -> 8.0.
    fixed_vars = {
        "params": {
            "pbld": {
                "w1": jnp.zeros((2, 8), dtype=jnp.float32),
                "b1": jnp.zeros((2, 8), dtype=jnp.float32),
                "w2": jnp.ones((2, 8, 3), dtype=jnp.float32),
                "b2": jnp.zeros((2, 3), dtype=jnp.float32),
            }
        }
    }
    fixed_out = embedder.apply(fixed_vars, input_data, training=False)[
        "embedding"
    ]
    np.testing.assert_allclose(fixed_out[:, :6], np.full((3, 6), 8.0), atol=1e-6)
    np.testing.assert_allclose(fixed_out[:, 6:8], x_scalars, atol=1e-6)

    # Per-feature independence: perturbing s1 must not affect s2 channels.
    perturbed_data = {**input_data, "s1": input_data["s1"] + 1.0}
    out_perturbed = embedder.apply(variables, perturbed_data, training=False)[
        "embedding"
    ]
    self.assertGreater(
        float(jnp.max(jnp.abs(out_perturbed[:, :3] - out[:, :3]))), 1e-4
    )
    np.testing.assert_allclose(out_perturbed[:, 3:6], out[:, 3:6], atol=1e-6)
    np.testing.assert_allclose(out_perturbed[:, 7:8], out[:, 7:8], atol=1e-6)

    grads = jax.grad(
        lambda p: jnp.sum(
            embedder.apply({"params": p}, input_data, training=False)[
                "embedding"
            ]
            ** 2
        )
    )(variables["params"])
    for leaf in jax.tree_util.tree_leaves(grads):
      self.assertTrue(np.all(np.isfinite(leaf)))
      self.assertGreater(float(jnp.max(jnp.abs(leaf))), 0.0)

    cfg_relu = lib.EmbedFeatureGroupsConfig(
        pbld=lib.PBLDConfig(
            num_frequencies=8, embedding_dim=4, activation="relu"
        )
    )
    embedder_relu = cfg_relu.make(schema=input_schema)
    vars_relu = embedder_relu.init(
        jax.random.PRNGKey(1), input_data, training=False
    )
    out_relu = embedder_relu.apply(vars_relu, input_data, training=False)[
        "embedding"
    ]
    self.assertTrue(np.all(out_relu[:, :6] >= 0.0))

  def test_pbld_budget_capping_empty_and_zero_batch(self):
    self.assertEqual(
        lib.PBLDConfig(embedding_dim=4, max_total_dim=1024).effective_dim(10), 4
    )
    self.assertEqual(
        lib.PBLDConfig(embedding_dim=4, max_total_dim=1024).effective_dim(266),
        3,
    )
    self.assertEqual(
        lib.PBLDConfig(embedding_dim=4, max_total_dim=1024).effective_dim(600),
        1,
    )
    self.assertEqual(
        lib.PBLDConfig(embedding_dim=4, max_total_dim=None).effective_dim(600),
        4,
    )
    self.assertEqual(
        lib.PBLDConfig(embedding_dim=4, max_total_dim=1024).effective_dim(0), 1
    )

    wide_schema = {
        f"f{i:02d}": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        )
        for i in range(10)
    }
    wide_data = {
        f"f{i:02d}": jnp.full((2,), float(i), dtype=jnp.float32)
        for i in range(10)
    }
    capped_cfg = lib.EmbedFeatureGroupsConfig(
        pbld=lib.PBLDConfig(embedding_dim=4, max_total_dim=12)
    )
    self.assertEqual(
        capped_cfg.output_schema(wide_schema)["embedding"].shape, (10,)
    )
    capped_embedder = capped_cfg.make(schema=wide_schema)
    capped_vars = capped_embedder.init(
        jax.random.PRNGKey(0), wide_data, training=False
    )
    self.assertNotIn("pbld", capped_vars.get("params", {}))

    vec_only_schema = {
        "v": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(4,),
        )
    }
    vec_only_data = {"v": jnp.ones((3, 4), dtype=jnp.float32)}
    pbld_cfg = lib.EmbedFeatureGroupsConfig(pbld=lib.PBLDConfig())
    vec_vars = pbld_cfg.make(schema=vec_only_schema).init(
        jax.random.PRNGKey(0), vec_only_data, training=False
    )
    self.assertNotIn("pbld", vec_vars.get("params", {}))

    zero_schema = {
        "s0": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
        "s1": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
    }
    zero_data = {
        "s0": jnp.zeros((0,), dtype=jnp.float32),
        "s1": jnp.zeros((0,), dtype=jnp.float32),
    }
    zero_embedder = pbld_cfg.make(schema=zero_schema)
    zero_vars = zero_embedder.init(
        jax.random.PRNGKey(0), zero_data, training=False
    )
    zero_out = zero_embedder.apply(zero_vars, zero_data, training=False)[
        "embedding"
    ]
    self.assertEqual(zero_out.shape, (0, 16))

    # End-to-end EmbedFeatureSet with PBLD + timeseries changes output vs None.
    fs_schema = {
        "s0": zero_schema["s0"],
        "ts": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(4,),
            is_timeseries=True,
            group="seq",
        ),
    }
    fs_data = {
        "s0": jnp.array([0.2, -0.5], dtype=jnp.float32),
        "ts": jnp.ones((2, 4), dtype=jnp.float32),
    }
    fs_cfg = lib.EmbedFeatureSetConfig(pbld=lib.PBLDConfig(embedding_dim=4))
    fs_out_schema = fs_cfg.output_schema(fs_schema)
    assert fs_out_schema is not None
    fs_model = fs_cfg.make(schema=fs_schema)
    fs_vars = fs_model.init(jax.random.PRNGKey(0), fs_data, training=False)
    fs_out = fs_model.apply(fs_vars, fs_data, training=False)
    assert fs_out is not None
    self.assertEqual(fs_out.shape, (2, fs_out_schema.shape[0]))
    plain_cfg = lib.EmbedFeatureSetConfig(pbld=None)
    plain_out_schema = plain_cfg.output_schema(fs_schema)
    assert plain_out_schema is not None
    self.assertEqual(fs_out_schema.shape[0] - plain_out_schema.shape[0], 3)

  def test_pbld_with_normalize_embeddings_isolates_vector_layer_norm(self):
    input_schema = {
        "scalar_a": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
        "vec_b": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(6,),
        ),
        "cat_c": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.INTEGER_32,
            semantic=schema_lib.FeatureSemantic.CATEGORICAL,
            num_categorical_values=4,
        ),
    }
    input_data = {
        "scalar_a": jnp.array([0.2, -0.3, 0.4], dtype=jnp.float32),
        "vec_b": 50.0 * jax.random.normal(
            jax.random.PRNGKey(3), (3, 6), dtype=jnp.float32
        ),
        "cat_c": jnp.array([0, 1, 2], dtype=jnp.int32),
    }
    cfg = lib.EmbedFeatureGroupsConfig(
        categorical_feature_embedding_dim=4,
        normalize_embeddings=True,
        pbld=lib.PBLDConfig(embedding_dim=4),
    )
    embedder = cfg.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), input_data, training=False)
    self.assertIn("pbld", variables["params"])
    self.assertIn("embedding_layer_norm", variables["params"])
    self.assertEqual(
        variables["params"]["embedding_layer_norm"]["scale"].shape, (6,)
    )
    out = embedder.apply(variables, input_data, training=False)["embedding"]
    self.assertEqual(out.shape, (3, 4 + 6 + 4))
    vec_slice = out[:, 4:10]
    np.testing.assert_allclose(
        jnp.mean(vec_slice, axis=-1), jnp.zeros((3,)), atol=1e-5
    )
    np.testing.assert_allclose(
        jnp.var(vec_slice, axis=-1), jnp.ones((3,)), rtol=1e-4, atol=1e-4
    )

    scalar_only_vars = cfg.make(
        schema={"scalar_a": input_schema["scalar_a"]}
    ).init(
        jax.random.PRNGKey(0),
        {"scalar_a": input_data["scalar_a"]},
        training=False,
    )
    self.assertNotIn("embedding_layer_norm", scalar_only_vars["params"])

  def test_pbld_sentinel_padding_invariance(self):
    input_schema = {
        "s0": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
        "s1": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        ),
    }
    real_data = {
        "s0": jnp.array([0.25, -0.5, 10.0], dtype=jnp.float32),
        "s1": jnp.array([-0.1, 0.4, -20.0], dtype=jnp.float32),
    }
    padded_data = {
        "s0": jnp.concatenate([real_data["s0"], jnp.zeros((2,), jnp.float32)]),
        "s1": jnp.concatenate([real_data["s1"], jnp.zeros((2,), jnp.float32)]),
    }
    cfg = lib.EmbedFeatureGroupsConfig(pbld=lib.PBLDConfig(embedding_dim=4))
    embedder = cfg.make(schema=input_schema)
    variables = embedder.init(jax.random.PRNGKey(0), real_data, training=False)
    out_real = embedder.apply(variables, real_data, training=False)["embedding"]
    out_padded = embedder.apply(variables, padded_data, training=False)[
        "embedding"
    ]
    np.testing.assert_allclose(out_padded[:3], out_real, rtol=1e-6, atol=1e-6)
    self.assertTrue(np.all(np.isfinite(out_padded)))

    grad_real = jax.grad(
        lambda p: jnp.sum(
            embedder.apply({"params": p}, real_data, training=False)[
                "embedding"
            ]
            ** 2
        )
    )(variables["params"])
    grad_padded = jax.grad(
        lambda p: jnp.sum(
            embedder.apply({"params": p}, padded_data, training=False)[
                "embedding"
            ][:3]
            ** 2
        )
    )(variables["params"])
    for g_r, g_p in zip(
        jax.tree_util.tree_leaves(grad_real),
        jax.tree_util.tree_leaves(grad_padded),
    ):
      np.testing.assert_allclose(g_p, g_r, rtol=1e-5, atol=1e-5)

  def test_pbld_embed_graph_architecture_json_roundtrip_and_validation(self):
    cfg = lib.EmbedGraphConfig(
        feature_embedder=lib.EmbedFeatureSetConfig(
            categorical_feature_embedding_dim=32,
            pbld=lib.PBLDConfig(
                num_frequencies=16,
                embedding_dim=4,
                frequency_scale=0.1,
                activation="relu",
                max_total_dim=512,
            ),
        )
    )
    self.assertEqual(
        cfg.architecture(),
        "EmbedGraph(cat-embedding=32,"
        " pbld=(freq=16, dim=4, scale=0.1, act=relu, max=512))",
    )
    self.assertEqual(lib.EmbedGraphConfig.from_json(cfg.to_json()), cfg)

    legacy_dict = {
        "feature_embedder": {
            "categorical_feature_embedding_dim": 16,
            "timeseries_encoder": cfg.to_dict()["feature_embedder"][
                "timeseries_encoder"
            ],
        }
    }
    legacy_cfg = lib.EmbedGraphConfig.from_dict(legacy_dict)
    self.assertIsNone(legacy_cfg.feature_embedder.pbld)
    self.assertEqual(legacy_cfg.architecture(), "EmbedGraph(cat-embedding=16)")

    with self.assertRaisesRegex(ValueError, "num_frequencies"):
      lib.PBLDConfig(num_frequencies=0)
    for bad_dim in (0, 1):
      with self.assertRaisesRegex(ValueError, "embedding_dim"):
        lib.PBLDConfig(embedding_dim=bad_dim)
    for bad_scale in (-0.1, 0.0, float("nan"), float("inf")):
      with self.assertRaisesRegex(ValueError, "frequency_scale"):
        lib.PBLDConfig(frequency_scale=bad_scale)
    with self.assertRaisesRegex(ValueError, "max_total_dim"):
      lib.PBLDConfig(max_total_dim=0)
    with self.assertRaisesRegex(AttributeError, "unknown_activation"):
      lib.PBLDConfig(activation="unknown_activation")

    scalar_schema = {
        "s": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.EMBEDDING,
            shape=(),
        )
    }
    bad_scalar_embedder = lib.EmbedFeatureGroupsConfig(
        pbld=lib.PBLDConfig()
    ).make(schema=scalar_schema)
    with self.assertRaisesRegex(ValueError, "expected width 1"):
      bad_scalar_embedder.init(
          jax.random.PRNGKey(0),
          {"s": jnp.ones((3, 2), dtype=jnp.float32)},
          training=False,
      )


if __name__ == "__main__":
  absltest.main()

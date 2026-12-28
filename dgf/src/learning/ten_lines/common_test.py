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

"""Test for the basic buildable config class."""

import json
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.ten_lines import common
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import log
from dgf.src.util import schema_util
from dgf.src.util import test_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp


def _set_checkpoint_device(path: str, device: str) -> None:
  """Rewrites the device on which the weights in "path" were saved."""

  sharding_path = os.path.join(path, common.FILENAME_PARAMS, "_sharding")
  with open(sharding_path, "r") as f:
    shardings = json.load(f)
  for key, sharding in shardings.items():
    sharding = json.loads(sharding)
    sharding["device_str"] = device
    shardings[key] = json.dumps(sharding)
  with open(sharding_path, "w") as f:
    json.dump(shardings, f)


class TenLines(parameterized.TestCase):

  def test_num_model_weights(self):
    params = {
        "layer1": {
            "w": np.ones((10, 5), dtype=np.float32),
            "b": np.zeros((5,), dtype=np.float32),
        },
        "layer2": {
            "w": np.ones((5, 2), dtype=np.int32),
            "b": np.zeros((2,), dtype=np.int32),
        },
    }
    weights = common.num_model_weights(params)
    self.assertEqual(weights, {"float32": 55, "int32": 12})

  def test_num_model_weights_none(self):
    self.assertEqual(common.num_model_weights(None), {})

  @parameterized.named_parameters(
      (
          "hmp",
          "heterogeneous_message_passing",
          common.Architecture.HETEROGENEOUS_MESSAGE_PASSING,
      ),
      (
          "hmp_alias_hmpnn",
          "hmpnn",
          common.Architecture.HETEROGENEOUS_MESSAGE_PASSING,
      ),
      (
          "hmp_upper",
          "HETEROGENEOUS_MESSAGE_PASSING",
          common.Architecture.HETEROGENEOUS_MESSAGE_PASSING,
      ),
      (
          "hmp_enum",
          common.Architecture.HETEROGENEOUS_MESSAGE_PASSING,
          common.Architecture.HETEROGENEOUS_MESSAGE_PASSING,
      ),
      (
          "hgat",
          "heterogeneous_graph_attention_network",
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
      ),
      (
          "hgat_alias_hgat",
          "hgat",
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
      ),
      (
          "hgat_alias_han",
          "han",
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
      ),
      (
          "hgat_enum",
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
      ),
      ("sage", "graph_sage", common.Architecture.GRAPH_SAGE),
      ("sage_alias", "GraphSAGE", common.Architecture.GRAPH_SAGE),
      (
          "gcn",
          "graph_convolutional_network",
          common.Architecture.GRAPH_CONVOLUTIONAL_NETWORK,
      ),
      ("gcn_alias", "gcn", common.Architecture.GRAPH_CONVOLUTIONAL_NETWORK),
      ("gat", "GAT", common.Architecture.GRAPH_ATTENTION_NETWORK),
      (
          "gat_long",
          "graph_attention_network",
          common.Architecture.GRAPH_ATTENTION_NETWORK,
      ),
      ("gatv2", "gatv2", common.Architecture.GRAPH_ATTENTION_NETWORK_V2),
      ("mtalbis", "mtalbis", common.Architecture.MT_ALBIS),
      ("mtalbis_alias", "Albis", common.Architecture.MT_ALBIS),
  )
  def test_parse_architecture_success(self, input_val, expected):
    self.assertEqual(common.parse_architecture(input_val), expected)

  @parameterized.parameters(
      (common.Architecture.HETEROGENEOUS_MESSAGE_PASSING, "Aggregation(mean)"),
      (
          common.Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
          "DotProductAttention(heads=4, dims=8)",
      ),
      (common.Architecture.GRAPH_SAGE, "Aggregation(mean)"),
      (
          common.Architecture.GRAPH_CONVOLUTIONAL_NETWORK,
          "Aggregation(symmetric)",
      ),
      (common.Architecture.GRAPH_ATTENTION_NETWORK, "GatAttention(heads=8"),
      (
          common.Architecture.GRAPH_ATTENTION_NETWORK_V2,
          "Gatv2Attention(heads=8",
      ),
      (common.Architecture.MT_ALBIS, "RelationAggregation(concat)"),
  )
  def test_build_gnn_config(
      self, architecture: common.Architecture, expected_in_architecture: str
  ):
    hparams = common.HParam(
        node_embedding_dim=8,
        message_aggregation=hetero_gnn.MessageAggregation.MEAN,
        architecture=architecture,
    )
    config = common.build_gnn_config(hparams)
    self.assertIn(expected_in_architecture, config.architecture())

  @parameterized.named_parameters(
      ("enum", common.NodeEmbeddingMode.MAE, common.NodeEmbeddingMode.MAE),
      ("upper", "DAE", common.NodeEmbeddingMode.DAE),
      ("lower", "mae", common.NodeEmbeddingMode.MAE),
  )
  def test_parse_node_embedding_mode_success(self, input_val, expected):
    self.assertEqual(common.parse_node_embedding_mode(input_val), expected)

  def test_parse_node_embedding_mode_invalid_fails(self):
    with self.assertRaisesRegex(
        ValueError, "Unknown node embedding mode: invalid"
    ):
      common.parse_node_embedding_mode("invalid")

    with self.assertRaisesRegex(TypeError, "Expected NodeEmbeddingMode or str"):
      common.parse_node_embedding_mode(1)  # pyrefly: ignore[bad-argument-type]

  def test_build_gnn_config_mtalbis_message_aggregation_override(self):
    hparams = common.HParam(
        node_embedding_dim=8,
        architecture=common.Architecture.MT_ALBIS,
    )
    default_config = common.build_gnn_config(hparams)
    self.assertIn("Aggregation(mean|sum)", default_config.architecture())
    mean_std_count_config = common.build_gnn_config(
        common.HParam(
            node_embedding_dim=8,
            architecture=common.Architecture.MT_ALBIS,
            message_aggregation=hetero_gnn.MessageAggregation.MEAN_STD_COUNT,
        )
    )
    self.assertIn(
        "Aggregation(mean|std|count)", mean_std_count_config.architecture()
    )

  def test_resolve_message_aggregation(self):
    self.assertEqual(
        common.resolve_message_aggregation(common.Architecture.MT_ALBIS, None),
        hetero_gnn.MessageAggregation.MEAN_SUM,
    )
    self.assertEqual(
        common.resolve_message_aggregation(
            common.Architecture.HETEROGENEOUS_MESSAGE_PASSING, None
        ),
        hetero_gnn.MessageAggregation.SUM,
    )
    self.assertEqual(
        common.resolve_message_aggregation(
            common.Architecture.MT_ALBIS, "mean|std|count"
        ),
        hetero_gnn.MessageAggregation.MEAN_STD_COUNT,
    )

  def test_permute_cached_valid_seeds(self):
    self.assertIsNone(
        common.permute_cached_valid_seeds(
            None, None, random_seed=0, max_num_seeds=None
        )
    )
    self.assertIsNone(
        common.permute_cached_valid_seeds(
            None, 0, random_seed=0, max_num_seeds=None
        )
    )
    full = common.permute_cached_valid_seeds(
        None, 10, random_seed=42, max_num_seeds=None
    )
    assert full is not None
    self.assertEqual(sorted(full.tolist()), list(range(10)))
    bounded = common.permute_cached_valid_seeds(
        None, 100, random_seed=42, max_num_seeds=10
    )
    assert bounded is not None
    self.assertLen(bounded, 10)
    self.assertLen(set(bounded.tolist()), 10)
    explicit = common.permute_cached_valid_seeds(
        np.array([10, 20, 30]), 100, random_seed=42, max_num_seeds=2
    )
    assert explicit is not None
    self.assertEqual(sorted(explicit.tolist()), [10, 20, 30])

  def test_should_normalize_vector_embeddings(self):
    scalar_schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={"x": schema_util.float32_numerical()}
            )
        },
        edge_sets={},
    )
    self.assertFalse(common.should_normalize_vector_embeddings(scalar_schema))

    vector_schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={"emb": schema_util.float32_embedding(shape=(16,))}
            )
        },
        edge_sets={},
    )
    self.assertTrue(common.should_normalize_vector_embeddings(vector_schema))

    text_schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={"title": schema_util.bytes_text()}
            )
        },
        edge_sets={},
    )
    self.assertTrue(common.should_normalize_vector_embeddings(text_schema))

    small_embedding_schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={"emb": schema_util.float32_embedding(shape=(4,))}
            )
        },
        edge_sets={},
    )
    self.assertFalse(
        common.should_normalize_vector_embeddings(small_embedding_schema)
    )

    mixed_nodeset_scalar_veto_schema = schema_lib.GraphSchema(
        node_sets={
            "paper": schema_lib.NodeSchema(
                features={"emb": schema_util.float32_embedding(shape=(16,))}
            ),
            "author": schema_lib.NodeSchema(
                features={
                    "x1": schema_util.float32_numerical(),
                    "x2": schema_util.float32_numerical(),
                }
            ),
        },
        edge_sets={},
    )
    self.assertFalse(
        common.should_normalize_vector_embeddings(
            mixed_nodeset_scalar_veto_schema
        )
    )

    ignored_semantics_schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={
                    "cat": schema_util.int32_categorical(
                        num_categorical_values=5
                    ),
                    "ts": schema_util.creation_time(),
                    "series": schema_util.float32_embedding(
                        shape=(4, 16), is_timeseries=True
                    ),
                }
            )
        },
        edge_sets={},
    )
    self.assertFalse(
        common.should_normalize_vector_embeddings(ignored_semantics_schema)
    )

    bool_and_multi_num_veto = schema_lib.GraphSchema(
        node_sets={
            "paper": schema_lib.NodeSchema(
                features={"emb": schema_util.float32_embedding(shape=(16,))}
            ),
            "author": schema_lib.NodeSchema(
                features={
                    "flag_a": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BOOL,
                        semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                    ),
                    "flag_b": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BOOL,
                        semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                    ),
                }
            ),
        },
        edge_sets={},
    )
    self.assertFalse(
        common.should_normalize_vector_embeddings(bool_and_multi_num_veto)
    )

    multi_col_numerical_veto = schema_lib.GraphSchema(
        node_sets={
            "paper": schema_lib.NodeSchema(
                features={"emb": schema_util.float32_embedding(shape=(16,))}
            ),
            "author": schema_lib.NodeSchema(
                features={"stats": schema_util.float32_numerical(shape=(3,))}
            ),
        },
        edge_sets={},
    )
    self.assertFalse(
        common.should_normalize_vector_embeddings(multi_col_numerical_veto)
    )

  def test_parse_architecture_invalid_fails(self):
    with self.assertRaisesRegex(ValueError, "Unknown architecture: invalid"):
      common.parse_architecture("invalid")

    with self.assertRaisesRegex(TypeError, "Expected Architecture or str"):
      common.parse_architecture(123)  # pyrefly: ignore[bad-argument-type]

  @parameterized.parameters(0, 42, 2**63 - 1)
  def test_check_random_seed_valid(self, random_seed):
    common.check_random_seed(random_seed)

  @parameterized.parameters(-1, 2**63, True, 1.5)
  def test_check_random_seed_invalid(self, random_seed):
    with self.assertRaisesRegex(ValueError, "random_seed"):
      common.check_random_seed(random_seed)  # pyrefly: ignore[bad-argument-type]

  @parameterized.named_parameters(
      ("cnn", "cnn", common.TimeseriesEncoder.CNN),
      ("cnn_upper", "CNN", common.TimeseriesEncoder.CNN),
      (
          "cnn_enum",
          common.TimeseriesEncoder.CNN,
          common.TimeseriesEncoder.CNN,
      ),
      (
          "transformer",
          "transformer",
          common.TimeseriesEncoder.TRANSFORMER,
      ),
      (
          "transformer_upper",
          "TRANSFORMER",
          common.TimeseriesEncoder.TRANSFORMER,
      ),
      (
          "transformer_enum",
          common.TimeseriesEncoder.TRANSFORMER,
          common.TimeseriesEncoder.TRANSFORMER,
      ),
  )
  def test_parse_timeseries_encoder_success(self, input_val, expected):
    self.assertEqual(common.parse_timeseries_encoder(input_val), expected)

  def test_parse_timeseries_encoder_invalid_fails(self):
    with self.assertRaisesRegex(
        ValueError, "Unknown timeseries encoder: invalid"
    ):
      common.parse_timeseries_encoder("invalid")

    with self.assertRaisesRegex(TypeError, "Expected TimeseriesEncoder or str"):
      common.parse_timeseries_encoder(123)  # pyrefly: ignore[bad-argument-type]

  def test_build_timeseries_encoder_config_uses_max_timeseries_len(self):
    hparams = common.HParam(
        timeseries_encoder=common.TimeseriesEncoder.TRANSFORMER,
        timeseries_embedding_dim=64,
    )
    config = common.build_timeseries_encoder_config(
        hparams, max_timeseries_len=96
    )
    self.assertEqual(
        config.max_timeseries_len, 96  # pyrefly: ignore[missing-attribute]
    )
    self.assertAlmostEqual(
        config.rope_max_wavelength,  # pyrefly: ignore[missing-attribute]
        96.0 ** (16.0 / 14.0),
        places=5,
    )

  @parameterized.named_parameters(
      ("not_divisible_by_num_heads", 30),
      ("odd_head_dim", 36),
  )
  def test_build_timeseries_encoder_config_invalid_transformer_dim(
      self, timeseries_embedding_dim
  ):
    hparams = common.HParam(
        timeseries_encoder=common.TimeseriesEncoder.TRANSFORMER,
        timeseries_embedding_dim=timeseries_embedding_dim,
    )
    with self.assertRaisesRegex(
        ValueError, "timeseries_embedding_dim must be a multiple of"
    ):
      common.build_timeseries_encoder_config(hparams, max_timeseries_len=32)

  def test_check_number_of_seeds_success(self):
    common.check_number_of_seeds(
        batch_size=10, num_training=20, num_validation=15, key="node"
    )
    common.check_number_of_seeds(
        batch_size=10, num_training=20, num_validation=None, key="node"
    )
    common.check_number_of_seeds(
        batch_size=10, num_training=None, num_validation=15, key="node"
    )

  def test_check_number_of_seeds_insufficient_training_fails(self):
    with self.assertRaisesRegex(
        ValueError,
        r"The number of training seed nodes \(5\) is smaller than the batch"
        r" size \(10\)\. Increase the number of training seed nodes or decrease"
        r" the batch size\.",
    ):
      common.check_number_of_seeds(
          batch_size=10, num_training=5, num_validation=15, key="node"
      )

  def test_check_number_of_seeds_insufficient_validation_fails(self):
    with self.assertRaisesRegex(
        ValueError,
        r"The number of validation seed nodes \(5\) is smaller than the batch"
        r" size \(10\)\. Increase the number of validation seed edges or"
        r" decrease"
        r" the batch size\.",
    ):
      common.check_number_of_seeds(
          batch_size=10, num_training=15, num_validation=5, key="edge"
      )

  def test_log_jax_backend(self):
    with log.capture_logs(log_info=True, log_warning=True) as captured:
      common.log_jax_backend(verbose=2)
    self.assertTrue(
        any(
            "Using" in msg.text and "JAX backend" in msg.text
            for msg in captured
        )
    )
    if jax.default_backend().lower() == "cpu":
      self.assertTrue(
          any(
              msg.severity == log.Severity.WARNING
              and "Using CPU JAX backend" in msg.text
              for msg in captured
          )
      )

  @parameterized.named_parameters(
      ("tf_graph", "TF_GRAPH", common.TFFunctionInputFormat.TF_GRAPH),
      ("lower", "tf_graph_dict", common.TFFunctionInputFormat.TF_GRAPH_DICT),
      (
          "serialized",
          "SERIALIZED_TFGNN_GRAPHS",
          common.TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS,
      ),
      (
          "enum",
          common.TFFunctionInputFormat.TF_GRAPH_DICT,
          common.TFFunctionInputFormat.TF_GRAPH_DICT,
      ),
  )
  def test_parse_tf_function_input_format_success(self, input_val, expected):
    self.assertEqual(common.parse_tf_function_input_format(input_val), expected)

  def test_parse_tf_function_input_format_invalid_fails(self):
    with self.assertRaisesRegex(ValueError, "Unknown input format: invalid"):
      common.parse_tf_function_input_format("invalid")

    with self.assertRaisesRegex(
        TypeError, "Expected TFFunctionInputFormat or str"
    ):
      common.parse_tf_function_input_format(123)  # pyrefly: ignore[bad-argument-type]

  def test_resolve_tf_function_input_format_default(self):
    self.assertEqual(
        common.resolve_tf_function_input_format(None, None),
        common.DEFAULT_TF_FUNCTION_INPUT_FORMAT,
    )

  def test_resolve_tf_function_input_format(self):
    self.assertEqual(
        common.resolve_tf_function_input_format("TF_GRAPH_DICT", None),
        common.TFFunctionInputFormat.TF_GRAPH_DICT,
    )

  @parameterized.named_parameters(
      ("true", True, common.TFFunctionInputFormat.TF_GRAPH_DICT),
      ("false", False, common.TFFunctionInputFormat.TF_GRAPH),
  )
  def test_resolve_tf_function_input_format_deprecated(
      self, consume_tf_graph_dict, expected
  ):
    with log.capture_logs(log_info=True, log_warning=True) as captured:
      self.assertEqual(
          common.resolve_tf_function_input_format(None, consume_tf_graph_dict),
          expected,
      )
    self.assertTrue(any("deprecated" in msg.text for msg in captured))

  def test_resolve_tf_function_input_format_conflict_fails(self):
    with self.assertRaisesRegex(ValueError, "cannot be set at the same time"):
      common.resolve_tf_function_input_format("TF_GRAPH", True)

  def test_save_and_load_params(self):
    path = self.create_tempdir().full_path
    params = {
        "layer1": {"w": jnp.ones((3, 2)), "b": jnp.zeros((2,))},
        "layer2": {"w": jnp.full((2, 1), 0.5)},
    }
    common.save_params(params, path)
    test_util.assert_are_equal(self, common.load_params(path), params)

  @parameterized.parameters(
      *("", ".", "./", "..", "/", "//", "foo/..", "a/../.."),
      *("gs://", "gs://bucket", "gs://bucket/a/.."),
      *("/gs", "/gs/", "/gs/bucket", "/gs/bucket/a/.."),
      *("/s3/bucket", "/az/container", "/hf/org"),
  )
  def test_save_model_rejects_unsafe_path(self, path):
    # The mocks make sure that a regression cannot delete real files.
    with (
        mock.patch.object(common.fs, "exists", return_value=True) as exists,
        mock.patch.object(
            common.fs, "rmtree", side_effect=AssertionError("rmtree called")
        ) as rmtree,
        self.assertRaisesRegex(ValueError, "Cannot save a model to"),
    ):
      common.save_model(mock.create_autospec(common.Model, instance=True), path)
    exists.assert_not_called()
    rmtree.assert_not_called()

  def test_save_model_allows_valid_uri_and_abs_path_without_cwd(self):
    common._check_save_path("gs://bucket/model")
    common._check_save_path("/gs/bucket/model")
    common._check_save_path("/s3/bucket/model")
    with mock.patch.object(
        common.pathlib.Path,
        "cwd",
        side_effect=FileNotFoundError,
        autospec=True,
    ):
      common._check_save_path("/tmp/model")

  def test_save_model_replaces_existing_model(self):
    path = self.create_tempdir()
    old_file = path.create_file("old_file")
    model = mock.create_autospec(common.Model, instance=True)
    model.metadata = model.data.return_value = common.Metadata(name="new")
    common.save_model(model, path.full_path)
    self.assertFalse(os.path.exists(old_file.full_path))
    self.assertTrue(os.path.exists(os.path.join(path, common.FILENAME_DONE)))

  def test_load_params_saved_on_another_accelerator(self):
    # A model trained on a GPU should be loadable on a CPU-only machine.
    path = self.create_tempdir().full_path
    params = {"layer1": {"w": jnp.ones((3, 2))}}
    common.save_params(params, path)
    _set_checkpoint_device(path, "cuda:0")

    # The default orbax restore looks for the device used at save time.
    with self.assertRaisesRegex(ValueError, "Topology mismatch detected"):
      ocp.StandardCheckpointer().restore(
          os.path.join(path, common.FILENAME_PARAMS)
      )

    test_util.assert_are_equal(self, common.load_params(path), params)

  def test_check_skipped_training_samples_below_threshold_passes(self):
    common.check_skipped_training_samples(
        num_skipped_samples=0, num_generated_samples=0
    )
    common.check_skipped_training_samples(
        num_skipped_samples=0, num_generated_samples=100
    )
    common.check_skipped_training_samples(
        num_skipped_samples=10, num_generated_samples=90
    )

  def test_check_skipped_training_samples_fails_above_ten_percent(self):
    with self.assertRaisesRegex(
        common.merge_lib.InsufficientPaddingError,
        r"Skipped 15 out of 100 training samples \(15\.0%\) due to insufficient"
        r" padding",
    ):
      common.check_skipped_training_samples(
          num_skipped_samples=15, num_generated_samples=85
      )

  def test_extract_graph_metrics(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    metrics = common.extract_graph_metrics(graph, schema)
    self.assertIn("num_nodesets", metrics)
    self.assertIn("num_edgesets", metrics)
    self.assertIn("num_features", metrics)
    self.assertIn("num_nodes", metrics)
    self.assertIn("num_edges", metrics)
    self.assertEqual(metrics["num_nodesets"], len(schema.node_sets))
    self.assertEqual(metrics["num_edgesets"], len(schema.edge_sets))
    self.assertGreater(metrics["num_nodes"], 0)
    self.assertGreater(metrics["num_edges"], 0)
    self.assertGreater(metrics["num_features"], 0)

  def test_schema_to_serving_signature_dict(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "id": schema_util.int64_primary_id(),
                    "f_none": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=None,
                    ),
                    "f_23": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(23,),
                    ),
                    "f_utf8": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BYTES,
                        is_utf8_string=True,
                    ),
                    "f_none_23": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(None, 23),
                    ),
                    "f_none_1": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(None, 1),
                    ),
                }
            ),
            "unvisited_node": schema_lib.NodeSchema(
                features={
                    "f_unvisited": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                    ),
                }
            ),
        },
        edge_sets={
            "unvisited_edge": schema_lib.EdgeSchema(
                source="n1",
                target="unvisited_node",
            ),
        },
    )
    signature = common.schema_to_serving_signature_dict(
        schema_=schema,
        target_nodeset="n1",
        model_name="test_model",
        model_uuid="test_uuid",
    )

    props = signature["properties"]
    self.assertNotIn("nodes_n1_id", props)
    self.assertNotIn("nodes_unvisited__node_reserved_size", props)
    self.assertNotIn("nodes_unvisited__node_f__unvisited", props)
    self.assertNotIn("edges_unvisited__edge_reserved_adjacency", props)
    self.assertEqual(signature["required"], list(props.keys()))

    self.assertEqual(
        props["seed_node_idxs"],
        {
            "type": "array",
            "items": {"type": "integer", "format": "int32"},
            "input_node": "n1",
            "field_kind": "seed_node_idxs",
        },
    )
    self.assertEqual(
        props["nodes_n1_reserved_size"],
        {
            "type": "integer",
            "format": "int32",
            "input_node": "n1",
            "node_label": "n1",
            "field_kind": "size",
        },
    )

    f_none = props["nodes_n1_f__none"]
    self.assertEqual(
        f_none,
        {
            "type": "array",
            "items": {"type": "number", "format": "float"},
            "input_node": "n1",
            "node_label": "n1",
            "property": "f_none",
            "field_kind": "feature",
        },
    )

    f_23 = props["nodes_n1_f__23"]
    self.assertEqual(
        f_23,
        {
            "type": "array",
            "items": {
                "type": "array",
                "min_items": 23,
                "max_items": 23,
                "items": {"type": "number", "format": "float"},
            },
            "input_node": "n1",
            "node_label": "n1",
            "property": "f_23",
            "field_kind": "feature",
        },
    )

    f_utf8 = props["nodes_n1_f__utf8"]
    self.assertEqual(
        f_utf8,
        {
            "type": "array",
            "items": {"type": "string"},
            "input_node": "n1",
            "node_label": "n1",
            "property": "f_utf8",
            "field_kind": "feature",
        },
    )

    f_none_23 = props["nodes_n1_f__none__23"]
    self.assertEqual(
        f_none_23,
        {
            "type": "array",
            "items": {
                "type": "array",
                "items": {
                    "type": "array",
                    "min_items": 23,
                    "max_items": 23,
                    "items": {"type": "number", "format": "float"},
                },
            },
            "input_node": "n1",
            "node_label": "n1",
            "property": "f_none_23",
            "field_kind": "feature",
        },
    )

    f_none_1 = props["nodes_n1_f__none__1"]
    self.assertEqual(
        f_none_1,
        {
            "type": "array",
            "items": {
                "type": "array",
                "items": {
                    "type": "array",
                    "min_items": 1,
                    "max_items": 1,
                    "items": {"type": "number", "format": "float"},
                },
            },
            "input_node": "n1",
            "node_label": "n1",
            "property": "f_none_1",
            "field_kind": "feature",
        },
    )

  def test_schema_to_serving_signature_dict_unsupported_plan_raises(self):
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema()},
        edge_sets={"e1": schema_lib.EdgeSchema(source="n1", target="n1")},
    )
    plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            with_replacement=True,
            temporal_sampling=True,
            temporal_strategy=sampling_config_lib.TemporalStrategy.LAST,
        ),
        schema,
    )
    with self.assertRaisesRegex(
        NotImplementedError,
        "with_replacement=True, temporal_sampling=True, temporal_strategy=LAST",
    ):
      common.schema_to_serving_signature_dict(
          schema_=schema,
          target_nodeset="n1",
          model_name="test_model",
          model_uuid="test_uuid",
          source_sampling_plan=plan,
      )

  def test_schema_to_serving_signature_dict_link_prediction(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(),
            "unvisited_node": schema_lib.NodeSchema(),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "f_none": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=None,
                    ),
                },
            ),
            "unvisited_edge": schema_lib.EdgeSchema(
                source="unvisited_node",
                target="unvisited_node",
            ),
        },
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=2
        ),
        schema,
    )
    signature = common.schema_to_serving_signature_dict(
        schema_=schema,
        target_nodeset=None,
        target_edgeset="e1",
        model_name="test_model",
        model_uuid="test_uuid",
        source_sampling_plan=sampling_plan,
        target_sampling_plan=sampling_plan,
    )
    self.assertEqual(
        [g["input_node"] for g in signature["x-google-gnn-input-graphs"]],
        ["source", "target"],
    )
    props = signature["properties"]
    self.assertEqual(signature["required"], list(props.keys()))
    self.assertNotIn("source_nodes_unvisited__node_reserved_size", props)
    self.assertNotIn("source_edges_unvisited__edge_reserved_adjacency", props)
    self.assertNotIn("target_nodes_unvisited__node_reserved_size", props)
    self.assertNotIn("target_edges_unvisited__edge_reserved_adjacency", props)
    self.assertEqual(
        props["source_seed_node_idxs"],
        {
            "type": "array",
            "items": {"type": "integer", "format": "int32"},
            "input_node": "source",
            "field_kind": "seed_node_idxs",
        },
    )
    self.assertEqual(
        props["source_nodes_n1_reserved_size"],
        {
            "type": "integer",
            "format": "int32",
            "input_node": "source",
            "node_label": "n1",
            "field_kind": "size",
        },
    )
    self.assertNotIn("source_edges_e1_reserved_size", props)
    self.assertEqual(
        props["source_edges_e1_reserved_adjacency"],
        {
            "type": "array",
            "min_items": 2,
            "max_items": 2,
            "items": {
                "type": "array",
                "items": {"type": "integer", "format": "int64"},
            },
            "input_node": "source",
            "edge_label": "e1",
            "field_kind": "adjacency",
        },
    )
    f_none = props["source_edges_e1_f__none"]
    self.assertEqual(
        f_none,
        {
            "type": "array",
            "items": {"type": "number", "format": "float"},
            "input_node": "source",
            "edge_label": "e1",
            "property": "f_none",
            "field_kind": "feature",
        },
    )

    invalid_plan = sampling_config_lib.SamplingPlan(
        root=sampling_config_lib.PlanNode(
            nodeset="n1",
            children=[
                sampling_config_lib.PlanEdge(
                    edgeset="missing_edge",
                    reversed=False,
                    node=sampling_config_lib.PlanNode(nodeset="n1"),
                    hop_width=2,
                )
            ],
        )
    )
    with self.assertRaisesRegex(
        ValueError, "Edge set 'missing_edge' in sampling plan is not defined"
    ):
      common.schema_to_serving_signature_dict(
          schema_=schema,
          target_nodeset=None,
          target_edgeset="e1",
          model_name="test_model",
          model_uuid="test_uuid",
          source_sampling_plan=invalid_plan,
          target_sampling_plan=sampling_plan,
      )


def _training_logs(
    valid_losses: list[float], stop_reason: common.StopReason | None
) -> common.TrainingLogs:
  return common.TrainingLogs(
      train=[],
      valid=[
          common.LogItem(step=(i + 1) * 100, metrics={"loss": loss})
          for i, loss in enumerate(valid_losses)
      ],
      num_train_step=len(valid_losses) * 100,
      stop_reason=stop_reason,
  )


class TfFunctionPaddingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # In the test schema, e1 connects n1 to n1 and e2 connects n1 to n2. A
    # graph sample of the plan has 1 n1 node, 4 n2 nodes and 4 e2 edges.
    self._schema = gen_test_graph.generate_schema()
    self._plan = sampling_config_lib.SamplingPlan(
        root=sampling_config_lib.PlanNode(
            nodeset="n1",
            children=[
                sampling_config_lib.PlanEdge(
                    edgeset="e2",
                    reversed=False,
                    hop_width=4,
                    node=sampling_config_lib.PlanNode(nodeset="n2"),
                )
            ],
        )
    )
    self._train_padding = self._padding(n1=10, n2=10, e1=10, e2=10)

  def _padding(self, n1: int, n2: int, e1: int, e2: int) -> padding_lib.Padding:
    return padding_lib.Padding(
        node_sets={
            "n1": padding_lib.NodeSetPadding(
                num_nodes=n1,
                features={"ts": padding_lib.FeaturePadding(max_timeseries_len=8)},
            ),
            "n2": padding_lib.NodeSetPadding(num_nodes=n2),
        },
        edge_sets={
            "e1": padding_lib.EdgeSetPadding(num_edges=e1),
            "e2": padding_lib.EdgeSetPadding(num_edges=e2),
        },
    )

  @parameterized.named_parameters(
      # One graph sample, and one padding node per node set.
      dict(
          testcase_name="single_sample",
          batch_size=1,
          expected=dict(n1=2, n2=5, e1=1, e2=4),
      ),
      # Two graph samples, and one padding node per node set.
      dict(
          testcase_name="batch_size",
          batch_size=2,
          expected=dict(n1=3, n2=9, e1=1, e2=8),
      ),
      # n2 and e2 are limited by the padding of the training.
      dict(
          testcase_name="large_batch_size",
          batch_size=5,
          expected=dict(n1=6, n2=10, e1=1, e2=10),
      ),
      dict(
          testcase_name="training_padding",
          batch_size=None,
          expected=dict(n1=10, n2=10, e1=10, e2=10),
      ),
  )
  def test_padding(
      self,
      batch_size: int | None,
      expected: dict[str, int],
  ):
    padding = common.tf_function_padding(
        self._train_padding,
        self._schema,
        self._plan,
        common.TFFunctionInputFormat.TF_GRAPH,
        batch_size,
    )
    test_util.assert_are_equal(self, padding, self._padding(**expected))
    # The padding of the training is not modified.
    test_util.assert_are_equal(
        self, self._train_padding, self._padding(n1=10, n2=10, e1=10, e2=10)
    )

  def test_without_sampling_plan(self):
    padding = common.tf_function_padding(
        self._train_padding,
        self._schema,
        None,
        common.TFFunctionInputFormat.TF_GRAPH,
        None,
    )
    test_util.assert_are_equal(self, padding, self._train_padding)

    # The padding of batch_size graph samples is unknown.
    with self.assertLogs(level="WARNING") as logs:
      padding = common.tf_function_padding(
          self._train_padding,
          self._schema,
          None,
          common.TFFunctionInputFormat.TF_GRAPH,
          1,
      )
    test_util.assert_are_equal(self, padding, self._train_padding)
    self.assertTrue(
        any("does not have a sampling plan" in line for line in logs.output)
    )

  def test_invalid_batch_size(self):
    with self.assertRaisesRegex(ValueError, "batch_size must be >= 1"):
      common.tf_function_padding(
          self._train_padding,
          self._schema,
          self._plan,
          common.TFFunctionInputFormat.TF_GRAPH,
          0,
      )

  def test_serialized_tfgnn_graphs(self):
    # The serialized graph samples are run one at a time.
    input_format = common.TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS
    test_util.assert_are_equal(
        self,
        common.tf_function_padding(
            self._train_padding, self._schema, self._plan, input_format, 1
        ),
        self._padding(n1=2, n2=5, e1=1, e2=4),
    )
    test_util.assert_are_equal(
        self,
        common.tf_function_padding(
            self._train_padding, self._schema, self._plan, input_format, None
        ),
        self._train_padding,
    )
    for sampling_plan in (self._plan, None):
      with self.assertRaisesRegex(ValueError, "batch_size must be None or 1"):
        common.tf_function_padding(
            self._train_padding, self._schema, sampling_plan, input_format, 2
        )


class ConvergenceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "still_improving",
          [3.0, 2.0, 1.0],
          common.StopReason.MAX_NUM_TRAIN_STEPS,
          True,
      ),
      (
          "still_improving_time_limit",
          [3.0, 2.0, 1.0],
          common.StopReason.MAX_TRAINING_TIME,
          True,
      ),
      (
          "plateau",
          [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          common.StopReason.MAX_NUM_TRAIN_STEPS,
          False,
      ),
      (
          "overfitting",
          [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
          common.StopReason.MAX_NUM_TRAIN_STEPS,
          False,
      ),
      (
          "early_stopping",
          [3.0, 2.0, 1.0],
          common.StopReason.EARLY_STOPPING,
          False,
      ),
      (
          "dataset_exhausted",
          [3.0, 2.0, 1.0],
          common.StopReason.DATASET_EXHAUSTED,
          False,
      ),
      ("no_validation", [], common.StopReason.MAX_NUM_TRAIN_STEPS, False),
      ("unknown_stop_reason", [3.0, 2.0, 1.0], None, False),
  )
  def test_is_not_converged(self, valid_losses, stop_reason, expected):
    self.assertEqual(
        common.is_not_converged(
            _training_logs(valid_losses, stop_reason), early_stopping=None
        ),
        expected,
    )

  def test_is_not_converged_uses_early_stopping_config(self):
    logs = _training_logs(
        [3.0, 1.0, 0.95, 0.9], common.StopReason.MAX_NUM_TRAIN_STEPS
    )
    # Improvements of 0.05 are not significant: The best loss is reached at the
    # second validation, two validations ago.
    self.assertFalse(
        common.is_not_converged(
            logs,
            early_stopping_monitor.EarlyStoppingMonitorConfig(
                patience=2, min_improvement=0.2
            ),
        )
    )
    self.assertTrue(
        common.is_not_converged(
            logs,
            early_stopping_monitor.EarlyStoppingMonitorConfig(
                patience=3, min_improvement=0.2
            ),
        )
    )

  def test_warn_if_not_converged_max_num_steps(self):
    with log.capture_logs() as logs:
      common.warn_if_not_converged(
          _training_logs([3.0, 2.0], common.StopReason.MAX_NUM_TRAIN_STEPS),
          common.HParam(num_train_steps=200),
      )
    self.assertLen(logs, 1)
    self.assertEqual(logs[0].severity, log.Severity.WARNING)
    self.assertIn("not converged", logs[0].text)
    self.assertIn("`num_train_steps`=200", logs[0].text)
    self.assertIn("increasing `num_train_steps`", logs[0].text)

  def test_warn_if_not_converged_max_training_time(self):
    with log.capture_logs() as logs:
      common.warn_if_not_converged(
          _training_logs([3.0, 2.0], common.StopReason.MAX_TRAINING_TIME),
          common.HParam(max_training_time_seconds=60),
      )
    self.assertLen(logs, 1)
    self.assertIn("`max_training_time_seconds`=60", logs[0].text)
    self.assertIn("increasing `max_training_time_seconds`", logs[0].text)

  def test_warn_if_not_converged_converged(self):
    with log.capture_logs() as logs:
      common.warn_if_not_converged(
          _training_logs([3.0, 2.0], common.StopReason.EARLY_STOPPING),
          common.HParam(),
      )
    self.assertEmpty(logs)

  def test_warn_if_no_validation(self):
    with log.capture_logs() as logs:
      common.warn_if_no_validation(
          num_train_steps=500, valid_every_n_steps=1000
      )
    self.assertLen(logs, 1)
    self.assertEqual(logs[0].severity, log.Severity.WARNING)
    self.assertIn("num_train_steps=500", logs[0].text)
    self.assertIn("valid_every_n_steps=1000", logs[0].text)

  @parameterized.parameters(1000, 2000, None)
  def test_warn_if_no_validation_no_warning(self, num_train_steps):
    with log.capture_logs() as logs:
      common.warn_if_no_validation(
          num_train_steps=num_train_steps, valid_every_n_steps=1000
      )
    self.assertEmpty(logs)

  def test_metadata_json_with_stop_reason(self):
    metadata = common.Metadata(
        name="test",
        trainig_logs=_training_logs(
            [1.0], common.StopReason.MAX_NUM_TRAIN_STEPS
        ),
    )
    restored = common.Metadata.from_json(metadata.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        restored.trainig_logs.stop_reason,
        common.StopReason.MAX_NUM_TRAIN_STEPS,
    )

  def test_metadata_json_without_stop_reason(self):
    # Models saved before the introduction of `stop_reason`.
    restored = common.Metadata.from_json(  # pyrefly: ignore[missing-attribute]
        json.dumps({
            "name": "test",
            "trainig_logs": {"train": [], "valid": [], "num_train_step": 10},
        })
    )
    self.assertIsNone(restored.trainig_logs.stop_reason)


class SelectBatchSizeTest(parameterized.TestCase):

  @parameterized.parameters(
      (None, 20_000, 128),
      (1_000, None, 128),
      (1_175, 20_000, 64),
      (128_000, 20_000, 64),
      (163_263, 20_000, 128),
      (1_000, 100, 128),
  )
  def test_select_batch_size(
      self, num_train_examples, num_train_steps, expected
  ):
    self.assertEqual(
        common.select_batch_size(
            num_train_examples, num_train_steps, batch_size_range=(64, 128)
        ),
        expected,
    )

  def test_resolve_batch_size_and_learning_rate(self):
    batch_size, learning_rate = common.resolve_batch_size_and_learning_rate(
        None, None, 1_000, 20_000, (64, 128), 1e-3
    )
    self.assertEqual(batch_size, 64)
    self.assertAlmostEqual(learning_rate, 0.064)
    self.assertEqual(
        common.resolve_batch_size_and_learning_rate(
            32, 0.1, 1_000, 20_000, (64, 128), 1e-3
        ),
        (32, 0.1),
    )

  def test_estimate_num_train_seed_nodes(self):
    graph, _ = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=100, num_n2_nodes=50
    )
    self.assertEqual(
        common.estimate_num_train_seed_nodes(
            graph=graph,
            valid_graph=None,
            target_nodeset="N1",
            train_seed_nodes=[0, 1, 2, 3],
            validation_ratio=0.1,
        ),
        4,
    )
    self.assertEqual(
        common.estimate_num_train_seed_nodes(
            graph=graph,
            valid_graph=None,
            target_nodeset="N1",
            train_seed_nodes=None,
            validation_ratio=0.1,
        ),
        90,
    )
    self.assertEqual(
        common.estimate_num_train_seed_nodes(
            graph=graph,
            valid_graph=graph,
            target_nodeset="N1",
            train_seed_nodes=None,
            validation_ratio=0.1,
        ),
        100,
    )
    self.assertIsNone(
        common.estimate_num_train_seed_nodes(
            graph="/some/path.tfrecord",
            valid_graph=None,
            target_nodeset="N1",
            train_seed_nodes=None,
            validation_ratio=0.1,
        )
    )


class RecommendSmallerBatchSizeOnOomTest(absltest.TestCase):

  def test_out_of_memory_recommends_smaller_batch_size(self):
    with self.assertRaisesRegex(MemoryError, "batch_size=64"):
      with common.recommend_smaller_batch_size_on_oom(128):
        raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: Out of memory")

  def test_other_errors_are_unchanged(self):
    with self.assertRaisesRegex(jax.errors.JaxRuntimeError, "INTERNAL"):
      with common.recommend_smaller_batch_size_on_oom(128):
        raise jax.errors.JaxRuntimeError("INTERNAL: Something else")


if __name__ == "__main__":
  absltest.main()

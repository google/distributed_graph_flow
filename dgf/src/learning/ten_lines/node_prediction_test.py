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

import copy
import dataclasses
import json
import os
import tempfile
import unittest
from unittest import mock
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.generate import graphs as synthetic_lib
from dgf.src.io import tf as tf_io
from dgf.src.io import tf_graph_sample as tf_graph_sample_lib
from dgf.src.learning.jax.layers import regression as regression_lib
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.ten_lines import common as common_lib
from dgf.src.learning.ten_lines import node_prediction_model
from dgf.src.learning.ten_lines import node_prediction_train as node_prediction_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import conform as conform_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize_text_test_util
from dgf.src.util import filesystem as fs
from dgf.src.util import gen_test_graph
from dgf.src.util import log
from dgf.src.util import schema_util
from dgf.src.util import test_util
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tensorflow as tf

# Arguments to speed up the train method. Model quality will be poor,
# but training and model inference will run completely.
RAPID_TRAINING_KWARGS = {
    "num_train_steps": 20,
    "valid_every_n_steps": 10,
    "batch_size": 5,
    "sampling_width": 5,
    "num_sampling_hops": 1,
    "max_training_time_seconds": 5,
    "node_embedding_dim": 8,
    "num_layers": 2,
}

# Important message for humans and agents
# =======================================
# If runing the unit test repeaterely during development, set TEST_LOCAL_CACHE
# to a local path "/tmp/gf/node_model_cache" and run the test locally (e.g.
# blaze test -c opt --test_strategy=local) for faster iteration: The expensive
# part of the test isthe model training which will be cached between test calls.
# Before submitting, set back TEST_LOCAL_CACHE to None.
TEST_LOCAL_CACHE = None

# Padding margin large enough that no training sample is skipped due to padding
# overflow on the toy graphs. Used by tests that mock the number of skipped
# samples: Since sampling is not seeded, real skipped samples would otherwise be
# added (non-deterministically) to the mocked count.
_NO_SKIP_PADDING_MARGIN = 2.0


class _ScaleProbabilities(tf.Module):
  """Stateful postprocess_logits hook returning scaled probabilities."""

  def __init__(self):
    super().__init__()
    self._scale = tf.Variable(2.0)

  def __call__(self, logits: tf.Tensor) -> tf.Tensor:
    return self._scale * tf.nn.softmax(logits)


def _sampling_plan(
    model: node_prediction_lib.NodePredictionModel,
) -> sampling_config_lib.SamplingPlan:
  """Returns the sampling plan of a model. Fails if it is not available."""
  sampling_plan = model.data().sampling_plan
  assert sampling_plan is not None
  return sampling_plan


def _gen_graph_real_looking(
    has_timestamp_feature: bool = False,
) -> tuple[in_memory_graph_lib.InMemoryGraph, schema_lib.GraphSchema]:
  """Generate a toy dataset with real looking features, but without patterns."""
  edge_features = {}
  if has_timestamp_feature:
    edge_features["timestamp"] = schema_util.creation_time()

  schema = schema_lib.GraphSchema(
      node_sets={
          "client": schema_lib.NodeSchema(
              features={
                  "#id": schema_util.bytes_primary_id(),
                  "city": schema_util.bytes_categorical(
                      num_categorical_values=10
                  ),
                  "age": schema_util.int64_numerical(),
                  "created_at": schema_util.creation_time(),
                  "categorical_label": schema_util.bytes_categorical(
                      num_categorical_values=2
                  ),
              }
          ),
          "transaction": schema_lib.NodeSchema(
              features={
                  "#id": schema_util.bytes_primary_id(),
                  "date": schema_util.creation_time(),
                  "amount": schema_util.int64_numerical(),
                  "country": schema_util.bytes_categorical(),
              }
          ),
      },
      edge_sets={
          "transation_to_client": schema_lib.EdgeSchema(
              source="transaction",
              target="client",
              features=edge_features,
          ),
      },
  )
  return (
      synthetic_lib.generate_synthetic_graph(
          schema,
          synthetic_lib.SyntheticGraphConfig(num_nodes=1000, num_edges=2000),
      ),
      schema,
  )


def gen_predictible_model_graph():
  schema = schema_lib.GraphSchema(
      node_sets={
          "A": schema_lib.NodeSchema(
              features={
                  "#id": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_32,
                      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                  ),
                  "f": schema_util.float32_embedding(),
                  "label": schema_util.float32_numerical(),
              }
          ),
      },
      edge_sets={},
  )

  graph = in_memory_graph_lib.InMemoryGraph(
      node_sets={
          "A": in_memory_graph_lib.InMemoryNodeSet(
              features={
                  "#id": np.array([0, 1, 2], dtype=np.int32),
                  "f": np.array([1, -1, 2], dtype=np.float32),
                  "label": np.array([1, -1, 2], dtype=np.float32),
              },
              num_nodes=3,
          ),
      },
      edge_sets={},
  )
  return graph, schema


def _model_inputs(tf_sample) -> dict[str, tf.Tensor]:
  """Gets the TF graph dict of a graph sample without the non model inputs."""
  return {
      key: value
      for key, value in tf_io.tf_graph_to_tf_graph_dict(tf_sample).items()
      if not key.endswith("#id") and key != "nodes_client_categorical__label"
  }


def _single_sample_padding(
    model: node_prediction_lib.NodePredictionModel,
    graph: in_memory_graph_lib.InMemoryGraph,
    seed_node_idxs: list[int],
    num_draws: int = 5,
) -> padding_lib.Padding:
  """Returns a padding that fits a single sample, but not a merged pair.

  The padding is the largest sample size observed over `num_draws` independent
  samplings of each seed node (plus one for the sentinel node / edge). Merging
  two samples therefore overflows it, which forces "predict_batch" to split its
  batches.

  Args:
    model: The model whose sampling plan and schema are used for sampling.
    graph: The graph to sample from.
    seed_node_idxs: The seed nodes the padding must accommodate.
    num_draws: How many times each seed node is sampled. Sampling is random, so
      several draws make the observed maximum more stable.

  Returns:
    A padding fitting the largest observed single sample.
  """
  data = model.data()
  schema = node_prediction_model.schema_to_input_feature_schema(
      data.schema, data.task
  )
  sampler = in_memory_sampler_lib.create_sampler(
      graph=graph,
      plan=_sampling_plan(model),
      schema=schema,
      batch_size=len(seed_node_idxs),
  )
  samples = []
  for _ in range(num_draws):
    samples.extend(sampler.sample(np.asarray(seed_node_idxs)))

  node_sets = {}
  for name in schema.node_sets:
    max_num_nodes = max(s.node_sets[name].num_nodes for s in samples)
    node_sets[name] = padding_lib.NodeSetPadding(num_nodes=max_num_nodes + 1)

  edge_sets = {}
  for name in schema.edge_sets:
    max_num_edges = max(s.edge_sets[name].num_edges() for s in samples)
    edge_sets[name] = padding_lib.EdgeSetPadding(num_edges=max_num_edges + 1)

  return padding_lib.Padding(node_sets=node_sets, edge_sets=edge_sets)


class NodePredictionRealLookingGraphAttentionNetwork(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    # Generate data
    cls.graph, cls.schema = _gen_graph_real_looking()

    cls.model = node_prediction_lib.train_node_model(
        graph=cls.graph,
        schema=cls.schema,
        target_nodeset="client",
        target_column="categorical_label",
        architecture="heterogeneous_graph_attention_network",
        **RAPID_TRAINING_KWARGS,
    )

  def test_extract_serving_schemata(self):
    signature, pred_schema = self.model._extract_serving_schemata()
    self.assertEqual(
        pred_schema, {"type": "array", "items": {"type": "number"}}
    )

    # Verify the entire signature dictionary matches expectations
    expected_dict = {
        "x-google-gnn-input-graphs": [{
            "input_node": "client",
            "sampling_plan": [{
                "edge": "transation_to_client",
                "width": 5,
                "reverse": True,
            }],
        }],
        "title": f"NodePrediction_client_{self.model.metadata.uuid}",
        "type": "object",
        "required": [
            "seed_node_idxs",
            "nodes_client_reserved_size",
            "nodes_client_city",
            "nodes_client_age",
            "nodes_client_created__at",
            "nodes_transaction_reserved_size",
            "nodes_transaction_date",
            "nodes_transaction_amount",
            "nodes_transaction_country",
            "edges_transation__to__client_reserved_adjacency",
        ],
        "properties": {
            "seed_node_idxs": {
                "type": "array",
                "items": {"type": "integer", "format": "int32"},
                "input_node": "client",
                "field_kind": "seed_node_idxs",
            },
            "nodes_client_city": {
                "type": "array",
                "items": {"type": "string", "format": "byte"},
                "input_node": "client",
                "node_label": "client",
                "property": "city",
                "field_kind": "feature",
            },
            "nodes_client_age": {
                "type": "array",
                "items": {"type": "integer", "format": "int64"},
                "input_node": "client",
                "node_label": "client",
                "property": "age",
                "field_kind": "feature",
            },
            "nodes_client_created__at": {
                "type": "array",
                "items": {"type": "integer", "format": "int64"},
                "input_node": "client",
                "node_label": "client",
                "property": "created_at",
                "field_kind": "feature",
            },
            "nodes_client_reserved_size": {
                "type": "integer",
                "format": "int32",
                "input_node": "client",
                "node_label": "client",
                "field_kind": "size",
            },
            "nodes_transaction_date": {
                "type": "array",
                "items": {"type": "integer", "format": "int64"},
                "input_node": "client",
                "node_label": "transaction",
                "property": "date",
                "field_kind": "feature",
            },
            "nodes_transaction_amount": {
                "type": "array",
                "items": {"type": "integer", "format": "int64"},
                "input_node": "client",
                "node_label": "transaction",
                "property": "amount",
                "field_kind": "feature",
            },
            "nodes_transaction_country": {
                "type": "array",
                "items": {"type": "string", "format": "byte"},
                "input_node": "client",
                "node_label": "transaction",
                "property": "country",
                "field_kind": "feature",
            },
            "nodes_transaction_reserved_size": {
                "type": "integer",
                "format": "int32",
                "input_node": "client",
                "node_label": "transaction",
                "field_kind": "size",
            },
            "edges_transation__to__client_reserved_adjacency": {
                "type": "array",
                "min_items": 2,
                "max_items": 2,
                "items": {
                    "type": "array",
                    "items": {"type": "integer", "format": "int64"},
                },
                "input_node": "client",
                "edge_label": "transation_to_client",
                "field_kind": "adjacency",
            },
        },
    }
    self.assertDictEqual(signature, expected_dict)

    # Manually hack the schema to test multi-dimensional shape
    original_shape = (
        self.model.data().schema.node_sets["client"].features["age"].shape
    )
    self.model.data().schema.node_sets["client"].features["age"].shape = (
        1,
        128,
        64,
    )
    try:
      signature_with_shape, _ = self.model._extract_serving_schemata()
      self.assertEqual(
          signature_with_shape["properties"]["nodes_client_age"],
          {
              "type": "array",
              "items": {
                  "type": "array",
                  "min_items": 1,
                  "max_items": 1,
                  "items": {
                      "type": "array",
                      "min_items": 128,
                      "max_items": 128,
                      "items": {
                          "type": "array",
                          "min_items": 64,
                          "max_items": 64,
                          "items": {"type": "integer", "format": "int64"},
                      },
                  },
              },
              "input_node": "client",
              "node_label": "client",
              "property": "age",
              "field_kind": "feature",
          },
      )
    finally:
      self.model.data().schema.node_sets["client"].features[
          "age"
      ].shape = original_shape

  def test_predict(self):
    predictions = self.model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    self.assertEqual(predictions.shape, (3, self.model.num_label_classes()))
    self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))

  def test_evaluate(self):
    evaluation = self.model.evaluate(self.graph)
    self.assertEqual(
        evaluation.num_examples,
        self.graph.node_sets["client"].num_nodes,
    )

  def test_architecture(self):
    test_util.assert_golden_string(
        self,
        self.model.data().core_model_config.architecture(),
        "node_prediction_hetero_gat_architecture.txt",
    )


class NodePredictionRealLooking(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    # Generate data
    cls.graph, cls.schema = _gen_graph_real_looking()

    def train_model() -> node_prediction_lib.NodePredictionModel:
      # Train a basic model
      return node_prediction_lib.train_node_model(
          graph=cls.graph,
          schema=cls.schema,
          target_nodeset="client",
          target_column="categorical_label",
          **RAPID_TRAINING_KWARGS,
      )

    if TEST_LOCAL_CACHE is None:
      cls.model = train_model()
    else:
      if fs.exists(TEST_LOCAL_CACHE):
        model = common_lib.load_model(TEST_LOCAL_CACHE)
        assert isinstance(model, node_prediction_lib.NodePredictionModel)
        cls.model = model
      else:
        cls.model = train_model()
        cls.model.save(TEST_LOCAL_CACHE)

  def test_describe(self):
    text_descriptoin = repr(self.model.describe())
    html_description = self.model.describe()._repr_html_()  # pylint: disable=attribute-error

    logging.info("Text description:\n%s", text_descriptoin)
    # TODO(gbm): Golden test describe output.
    for expected in [
        "Objective",
        "Training",
        "Schema",
        "Feature statistics",
        "Graph sampling",
    ]:
      self.assertIn(expected, html_description)

    self.assertIsNotNone(self.model.metadata.captured_logs)
    self.assertIsInstance(self.model.metadata.captured_logs, list)

  def test_predict(self):
    predictions = self.model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    self.assertEqual(predictions.shape, (3, self.model.num_label_classes()))
    self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))

  def test_predict_batch_splits_oversized_batches(self):
    seed_node_idxs = [0, 1, 2, 3]
    data = self.model.data()
    original_padding = data.padding
    data.padding = _single_sample_padding(
        self.model, self.graph, seed_node_idxs
    )
    try:
      batches = list(
          self.model.predict_batch(
              graph=self.graph,
              seed_node_idxs=seed_node_idxs,
              input_features_only=True,
              verbose=0,
          )
      )
    finally:
      data.padding = original_padding

    # The padding only fits a single sample, so the batches are recursively
    # split down to individual samples instead of raising.
    self.assertLen(batches, len(seed_node_idxs))
    for batch in batches:
      self.assertIsInstance(batch, node_prediction_model.BatchPrediction)
      assert batch.batch_seed_node_idxs is not None
      self.assertLen(batch.batch_seed_node_idxs, 1)
      self.assertLen(batch.predictions, 1)
    self.assertEqual(
        [
            int(batch.batch_seed_node_idxs[0])
            for batch in batches
            if batch.batch_seed_node_idxs is not None
        ],
        seed_node_idxs,
    )

  @parameterized.named_parameters(
      dict(testcase_name="host", to_host=True, expected_type=np.ndarray),
      dict(testcase_name="device", to_host=False, expected_type=jax.Array),
  )
  def test_predict_batch_array_type(self, to_host: bool, expected_type: type):
    batches = list(
        self.model.predict_batch(
            graph=self.graph,
            seed_node_idxs=[0, 1, 2],
            input_features_only=True,
            verbose=0,
            to_host=to_host,
        )
    )
    self.assertNotEmpty(batches)
    for batch in batches:
      self.assertIsInstance(batch.predictions, expected_type)

  def test_predict_without_labels(self):
    graph_without_labels = copy.deepcopy(self.graph)
    del graph_without_labels.node_sets["client"].features["categorical_label"]
    predictions = self.model.predict(
        graph=graph_without_labels, seed_node_idxs=[0, 1, 2]
    )
    self.assertEqual(predictions.shape, (3, self.model.num_label_classes()))
    self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))

  def test_save_and_load(self):

    # Save and restore the model
    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)

    # Check the model class
    assert isinstance(restored_model, node_prediction_lib.NodePredictionModel)

    # Check the model UUID
    self.assertIsNotNone(self.model.metadata.uuid)
    # The UUID is restored.
    self.assertEqual(self.model.metadata.uuid, restored_model.metadata.uuid)
    # The UUID is different than one for a new model.
    self.assertNotEqual(
        self.model.metadata.uuid, common_lib.Metadata(name="test").uuid
    )

    # Check the model data
    test_util.assert_are_equal(self, self.model.data(), restored_model.data())  # pylint: disable=protected-access

    # Check the model live resources
    test_util.assert_are_equal(
        self, self.model._get_live().normalized_schema, restored_model._get_live().normalized_schema  # pylint: disable=protected-access
    )

    # Check the predictions (relaxed check to handle non-deterministic sampling)
    predictions = self.model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    restored_predictions = restored_model.predict(
        graph=self.graph, seed_node_idxs=[0, 1, 2]
    )
    self.assertEqual(predictions.shape, restored_predictions.shape)
    self.assertTrue(np.allclose(np.sum(restored_predictions, axis=1), 1.0))

    # Check that predictions on a pre-sampled graph are exactly equal
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=self.model.data().schema,
        batch_size=5,
    )
    sample = sampler.sample(0)
    predictions_on_sample = self.model.predict(graph=sample, seed_node_idxs=[0])
    restored_predictions_on_sample = restored_model.predict(
        graph=sample, seed_node_idxs=[0]
    )
    np.testing.assert_allclose(
        predictions_on_sample,
        restored_predictions_on_sample,
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.parameters(
      {"input_format": "TF_GRAPH", "batch_size": None},
      {"input_format": "TF_GRAPH_DICT", "batch_size": None},
      {"input_format": "TF_GRAPH", "batch_size": 1},
      {"input_format": "TF_GRAPH_DICT", "batch_size": 1},
  )
  def test_to_tensorflow_function(
      self, input_format: str, batch_size: int | None
  ):
    consume_tf_graph_dict = input_format == "TF_GRAPH_DICT"

    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=self.model.data().schema,
        batch_size=5,
    )
    # Note: We use different samples to test that the traced/frozen model
    # can run on samples with different sizes.
    sample_1 = sampler.sample(0)
    sample_2 = sampler.sample(1)

    tf_sample_1 = tf_io.graph_to_tf_graph(
        sample_1, schema=self.model.data().schema
    )
    tf_sample_2 = tf_io.graph_to_tf_graph(
        sample_2, schema=self.model.data().schema
    )

    if consume_tf_graph_dict:
      kwargs_call_1 = {
          **_model_inputs(tf_sample_1),
          "seed_node_idxs": tf.constant([0]),
      }
      kwargs_call_2 = {
          **_model_inputs(tf_sample_2),
          "seed_node_idxs": tf.constant([0]),
      }
    else:
      kwargs_call_1 = {"graph": tf_sample_1, "seed_node_idxs": tf.constant([0])}
      kwargs_call_2 = {"graph": tf_sample_2, "seed_node_idxs": tf.constant([0])}

    tf_predict_fn = self.model.to_tensorflow_function(
        input_format=input_format, batch_size=batch_size
    )

    prediction_sample_1 = tf_predict_fn(**kwargs_call_1)

    # Expected prediction
    expected_prediction_sample_1 = self.model.predict(sample_1, [0])
    expected_prediction_sample_2 = self.model.predict(sample_2, [0])

    np.testing.assert_allclose(
        prediction_sample_1.numpy(), expected_prediction_sample_1, atol=1e-5
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      tf.saved_model.save(tf_predict_fn, tmpdir)
      loaded = tf.saved_model.load(tmpdir)
      loaded_prediction_sample_1 = loaded(**kwargs_call_1)
      loaded_prediction_sample_2 = loaded(**kwargs_call_2)

    self.assertIn("serving_default", loaded.signatures)

    for signature_key in loaded.signatures:
      logging.info("\nSignature Key: '%s'", signature_key)
      signature = loaded.signatures[signature_key]
      logging.info("  Inputs:")
      for input_tensor in signature.inputs:
        logging.info(
            "    - %s, Shape: %s, DType: %s",
            input_tensor.name,
            input_tensor.shape,
            input_tensor.dtype,
        )
      logging.info("  Outputs:")
      for output_key, output_tensor in signature.structured_outputs.items():
        logging.info(
            "    - '%s', Name: %s, Shape: %s, DType: %s",
            output_key,
            output_tensor.name,
            output_tensor.shape,
            output_tensor.dtype,
        )

    if consume_tf_graph_dict:
      signature = loaded.signatures["serving_default"]
      input_names = [t.name for t in signature.inputs]

      expected_keys_and_shapes = [
          ("nodes_client_reserved_size", ()),
          ("nodes_client_city", [None]),
          ("nodes_client_age", [None]),
          ("nodes_transaction_reserved_size", ()),
          ("nodes_transaction_date", [None]),
          ("nodes_transaction_amount", [None]),
          (
              "edges_transation__to__client_reserved_adjacency",
              [2, None],
          ),
      ]

      for key, expected_shape in expected_keys_and_shapes:
        self.assertTrue(
            any(key in name for name in input_names),
            f"Key {key} not found in signature inputs: {input_names}",
        )

        tensor = next((t for t in signature.inputs if key in t.name), None)
        self.assertIsNotNone(tensor, f"Tensor for key {key} not found")
        if expected_shape == ():
          self.assertEqual(tensor.shape, ())  # pyrefly: ignore[missing-attribute]
        else:
          self.assertEqual(tensor.shape.as_list(), expected_shape)  # pyrefly: ignore[missing-attribute]

      self.assertTrue(
          any("seed_node_idxs" in name for name in input_names),
          f"seed_node_idxs not found in signature inputs: {input_names}",
      )
      for key in ("categorical__label", "__id"):
        self.assertFalse(any(key in name for name in input_names))

    np.testing.assert_allclose(
        loaded_prediction_sample_1.numpy(),
        expected_prediction_sample_1,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        loaded_prediction_sample_2.numpy(),
        expected_prediction_sample_2,
        atol=1e-5,
    )

  def test_to_tensorflow_function_batch_size(self):
    schema = self.model.data().schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    )
    samples = sampler.sample([0, 1, 2])
    merger = merge_lib.GraphMerger(schema)
    merged_samples, offsets = merger(samples)
    kwargs_call = {
        "graph": tf_io.graph_to_tf_graph(merged_samples, schema=schema),
        "seed_node_idxs": tf.constant(offsets["client"][:-1], dtype=tf.int32),
    }

    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="TF_GRAPH", batch_size=3
    )
    predictions = tf_predict_fn(**kwargs_call)
    np.testing.assert_allclose(
        predictions.numpy(),
        np.concatenate([self.model.predict(sample, [0]) for sample in samples]),
        atol=1e-5,
    )

    # Three graph samples do not fit in the padding of one.
    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="TF_GRAPH", batch_size=1
    )
    with self.assertRaises(tf.errors.InvalidArgumentError):
      tf_predict_fn(**kwargs_call)

  def test_to_tensorflow_function_postprocess_logits(self):
    schema = self.model.data().schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    )
    sample = sampler.sample(0)

    # The softmax of the logits are the predictions of the model.
    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="TF_GRAPH",
        advanced=common_lib.AdvancedToTensorflowFunction(
            postprocess_logits=lambda logits: 2.0 * tf.nn.softmax(logits)
        ),
    )
    predictions = tf_predict_fn(
        graph=tf_io.graph_to_tf_graph(sample, schema=schema),
        seed_node_idxs=tf.constant([0]),
    )
    np.testing.assert_allclose(
        predictions.numpy(), 2.0 * self.model.predict(sample, [0]), atol=1e-5
    )

  def test_to_tensorflow_function_preprocess_parsed_example(self):
    schema = self.model.data().schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    )
    sample = sampler.sample(0)
    age_key = tf_io.tfgnn_node_key("client", "age")

    def set_age_to_zero(parsed_example):
      parsed_example = dict(parsed_example)
      parsed_example[age_key] = tf.zeros_like(
          tf.sparse.to_dense(parsed_example[age_key])
      )
      return parsed_example

    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS",
        advanced=common_lib.AdvancedToTensorflowFunction(
            preprocess_parsed_example=set_age_to_zero
        ),
    )
    predictions = tf_predict_fn(
        tf.constant([
            tf_graph_sample_lib.graph_to_tfgnn_graph(
                sample, schema=schema
            ).SerializeToString()
        ])
    )

    sample_without_age = copy.deepcopy(sample)
    client_features = sample_without_age.node_sets["client"].features
    client_features["age"] = np.zeros_like(client_features["age"])
    expected_predictions = self.model.predict(sample_without_age, [0])
    np.testing.assert_allclose(
        predictions.numpy(), expected_predictions, atol=1e-5
    )
    self.assertFalse(
        np.allclose(expected_predictions, self.model.predict(sample, [0]))
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.to_tensorflow_saved_model(
          tmpdir,
          advanced=common_lib.AdvancedToTensorflowFunction(
              preprocess_parsed_example=set_age_to_zero,
              # The variable of the hook is saved with the model.
              postprocess_logits=_ScaleProbabilities(),
          ),
      )
      loaded = tf.saved_model.load(tmpdir)
      signature = loaded.signatures["serving_default"]
      saved_predictions = signature(
          examples=tf.constant([
              tf_graph_sample_lib.graph_to_tfgnn_graph(
                  sample, schema=schema
              ).SerializeToString()
          ])
      )["predictions"]
    self.assertEqual(
        signature.structured_outputs["predictions"].shape.as_list(),
        [None, self.model.num_label_classes()],
    )
    np.testing.assert_allclose(
        saved_predictions.numpy(), 2.0 * expected_predictions, atol=1e-5
    )

    with self.assertRaisesRegex(
        ValueError, "requires the SERIALIZED_TFGNN_GRAPHS input format"
    ):
      self.model.to_tensorflow_function(
          input_format="TF_GRAPH",
          advanced=common_lib.AdvancedToTensorflowFunction(
              preprocess_parsed_example=set_age_to_zero
          ),
      )

  @parameterized.parameters(1, None)
  def test_to_tensorflow_function_serialized_tfgnn_graphs(
      self, batch_size: int | None
  ):
    schema = self.model.data().schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    )
    # Note: We use different samples to test that the traced/frozen model can
    # run on graph samples of different sizes.
    samples = [sampler.sample(0), sampler.sample(1)]
    serialized_samples = tf.constant([
        tf_graph_sample_lib.graph_to_tfgnn_graph(
            sample, schema=schema
        ).SerializeToString()
        for sample in samples
    ])
    # Note: By convention, the seed node is the first node of the target
    # nodeset of a graph sample.
    expected_predictions = np.concatenate(
        [self.model.predict(sample, [0]) for sample in samples], axis=0
    )

    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS", batch_size=batch_size
    )

    predictions = tf_predict_fn(serialized_samples)
    self.assertEqual(
        predictions.shape.as_list(), list(expected_predictions.shape)
    )
    np.testing.assert_allclose(
        predictions.numpy(), expected_predictions, atol=1e-5
    )

    # The serialized graph samples are run one at a time.
    with self.assertRaisesRegex(ValueError, "batch_size must be None or 1"):
      self.model.to_tensorflow_function(
          input_format="SERIALIZED_TFGNN_GRAPHS", batch_size=2
      )

    # The exported function is a valid TF SavedModel.
    with tempfile.TemporaryDirectory() as tmpdir:
      tf.saved_model.save(tf_predict_fn, tmpdir)
      loaded = tf.saved_model.load(tmpdir)
      loaded_predictions = loaded(serialized_samples)

    self.assertIn("serving_default", loaded.signatures)
    input_names = [t.name for t in loaded.signatures["serving_default"].inputs]
    self.assertTrue(
        any("examples" in name for name in input_names),
        f"examples not found in signature inputs: {input_names}",
    )
    np.testing.assert_allclose(
        loaded_predictions.numpy(), expected_predictions, atol=1e-5
    )

  def test_to_tensorflow_function_deprecated_consume_tf_graph_dict(self):
    """The deprecated `consume_tf_graph_dict` argument is still supported."""
    sample = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=self.model.data().schema,
        batch_size=5,
    ).sample(0)
    tf_sample = tf_io.graph_to_tf_graph(sample, schema=self.model.data().schema)
    expected_prediction = self.model.predict(sample, [0])

    tf_predict_fn = self.model.to_tensorflow_function(
        consume_tf_graph_dict=True
    )

    prediction = tf_predict_fn(
        **_model_inputs(tf_sample),
        seed_node_idxs=tf.constant([0]),
    )
    np.testing.assert_allclose(
        prediction.numpy(), expected_prediction, atol=1e-5
    )

    with self.assertRaisesRegex(ValueError, "cannot be set at the same time"):
      self.model.to_tensorflow_function(
          input_format="TF_GRAPH", consume_tf_graph_dict=True
      )

  def test_to_tensorflow_saved_model(self):
    schema = self.model.data().schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    )
    samples = [sampler.sample(0), sampler.sample(1)]
    serialized_samples = tf.constant([
        tf_graph_sample_lib.graph_to_tfgnn_graph(
            sample, schema=schema
        ).SerializeToString()
        for sample in samples
    ])
    expected_predictions = np.concatenate(
        [self.model.predict(sample, [0]) for sample in samples], axis=0
    )

    path = self.create_tempdir().full_path
    self.model.to_tensorflow_saved_model(path)
    loaded = tf.saved_model.load(path)

    self.assertEqual(list(loaded.signatures.keys()), ["serving_default"])
    signature = loaded.signatures["serving_default"]
    self.assertEqual(
        signature.structured_input_signature,
        ((), {"examples": tf.TensorSpec([None], tf.string, name="examples")}),
    )
    self.assertEqual(list(signature.structured_outputs), ["predictions"])
    self.assertEqual(
        signature.structured_outputs["predictions"].shape.as_list(),
        [None, self.model.num_label_classes()],
    )
    predictions = signature(examples=serialized_samples)["predictions"]
    np.testing.assert_allclose(
        predictions.numpy(), expected_predictions, atol=1e-5
    )

  def test_to_tensorflow_saved_model_tf_graph_dict(self):
    schema = self.model.data().schema
    sample = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    ).sample(0)
    tf_sample = tf_io.graph_to_tf_graph(sample, schema=schema)
    expected_prediction = self.model.predict(sample, [0])

    path = self.create_tempdir().full_path
    self.model.to_tensorflow_saved_model(
        path, input_format="TF_GRAPH_DICT", output_name="probabilities"
    )
    loaded = tf.saved_model.load(path)

    self.assertEqual(list(loaded.signatures.keys()), ["serving_default"])
    signature = loaded.signatures["serving_default"]
    self.assertEqual(list(signature.structured_outputs), ["probabilities"])
    prediction = signature(
        **_model_inputs(tf_sample),
        seed_node_idxs=tf.constant([0]),
    )["probabilities"]
    np.testing.assert_allclose(
        prediction.numpy(), expected_prediction, atol=1e-5
    )

  def test_to_tensorflow_saved_model_tf_graph(self):
    schema = self.model.data().schema
    sample = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=_sampling_plan(self.model),
        schema=schema,
        batch_size=5,
    ).sample(0)
    tf_sample = tf_io.graph_to_tf_graph(sample, schema=schema)
    expected_prediction = self.model.predict(sample, [0])

    path = self.create_tempdir().full_path
    self.model.to_tensorflow_saved_model(path, input_format="TF_GRAPH")
    loaded = tf.saved_model.load(path)

    self.assertEqual(list(loaded.signatures.keys()), ["serving_default"])
    # The inputs of the signature are flattened. Instead, the restored module
    # is called directly.
    prediction = loaded(graph=tf_sample, seed_node_idxs=tf.constant([0]))
    np.testing.assert_allclose(
        prediction.numpy(), expected_prediction, atol=1e-5
    )

  def test_evaluate(self):

    evaluation = self.model.evaluate(self.graph)
    logging.info("evaluation:\n%s", evaluation)
    self.assertEqual(
        evaluation.num_examples,
        self.graph.node_sets["client"].num_nodes,
    )
    # Note: The dataset does not contain patterns.
    self.assertGreaterEqual(evaluation.accuracy, 0.0)  # pyrefly: ignore[no-matching-overload]

  def test_label_classes(self):
    classes = self.model.label_classes()
    self.assertLen(classes, 2)
    for c in classes:
      self.assertIsInstance(c, str)
    logging.info("label_classes: %s", classes)

  def test_manual_seed_nodes(self):
    with mock.patch.object(
        jax.random, "PRNGKey", wraps=jax.random.PRNGKey
    ) as prng_key:
      model = node_prediction_lib.train_node_model(
          graph=self.graph,
          schema=self.schema,
          target_nodeset="client",
          target_column="categorical_label",
          train_seed_nodes=list(range(200)),
          valid_seed_nodes=list(range(200, 210)),
          random_seed=7,
          **RAPID_TRAINING_KWARGS,
      )
    # The seed initializes the random generator of the training.
    prng_key.assert_any_call(7)
    self.assertEqual(model.data().hparams.random_seed, 7)
    self.assertEqual(model.data().training_stats.num_train_seed_nodes, 200)
    self.assertEqual(model.data().training_stats.num_valid_seed_nodes, 10)

  @parameterized.parameters(-1, 2**63)
  def test_invalid_random_seed_fails_before_dataset_preparation(
      self, random_seed
  ):
    with mock.patch.object(
        node_prediction_lib.node_prediction_dataset, "prepare_datasets"
    ) as prepare_datasets:
      with self.assertRaisesRegex(ValueError, "random_seed"):
        node_prediction_lib.train_node_model(
            graph=self.graph,
            schema=self.schema,
            target_nodeset="client",
            target_column="categorical_label",
            random_seed=random_seed,
            **RAPID_TRAINING_KWARGS,
        )
    prepare_datasets.assert_not_called()

  def test_checkpoint_every_n_minutes(self):
    work_dir = self.create_tempdir().full_path
    with mock.patch.object(
        node_prediction_lib.flax_train,
        "train",
        wraps=node_prediction_lib.flax_train.train,
    ) as mock_train:
      node_prediction_lib.train_node_model(
          graph=self.graph,
          schema=self.schema,
          target_nodeset="client",
          target_column="categorical_label",
          work_dir=work_dir,
          checkpoint_every_n_minutes=3.5,
          **RAPID_TRAINING_KWARGS,
      )
    self.assertEqual(
        mock_train.call_args.kwargs["checkpoint_every_n_minutes"], 3.5
    )
    # The final checkpoint is always written.
    self.assertNotEmpty(
        os.listdir(os.path.join(work_dir, "checkpoint", "checkpoints"))
    )

  def test_valid_graph(self):
    model = node_prediction_lib.train_node_model(
        graph=self.graph,
        valid_graph=self.graph,
        schema=self.schema,
        target_nodeset="client",
        target_column="categorical_label",
        **RAPID_TRAINING_KWARGS,
    )
    self.assertEqual(
        model.data().training_stats.num_train_seed_nodes,
        self.graph.node_sets["client"].num_nodes,
    )
    self.assertEqual(
        model.data().training_stats.num_valid_seed_nodes,
        self.graph.node_sets["client"].num_nodes,
    )

  def test_valid_graph_and_seed_nodes(self):
    model = node_prediction_lib.train_node_model(
        graph=self.graph,
        valid_graph=self.graph,
        schema=self.schema,
        target_nodeset="client",
        target_column="categorical_label",
        train_seed_nodes=list(range(200)),
        valid_seed_nodes=list(range(200, 210)),
        **RAPID_TRAINING_KWARGS,
    )
    self.assertEqual(model.data().training_stats.num_train_seed_nodes, 200)
    self.assertEqual(model.data().training_stats.num_valid_seed_nodes, 10)

  def test_graph_samples(self):
    tmpdir = self.create_tempdir().full_path
    path = os.path.join(tmpdir, "samples@5.tfrecord")

    subgraph = synthetic_lib.generate_synthetic_graph(
        self.schema,
        synthetic_lib.SyntheticGraphConfig(num_nodes=5, num_edges=5),
    )

    def in_mem_graphs():
      for _ in range(101):
        yield subgraph

    tf_graph_sample_lib.write_tfgnn_graphs(
        in_mem_graphs(),
        path,
        schema=self.schema,
        container_type="TF_RECORD",
    )

    model = node_prediction_lib.train_node_model(
        graph=path,
        valid_graph=path,
        schema=self.schema,
        target_nodeset="client",
        target_column="categorical_label",
        **RAPID_TRAINING_KWARGS,
    )
    self.assertIsNone(model.data().training_stats.num_train_seed_nodes)
    self.assertIsNone(model.data().training_stats.num_valid_seed_nodes)
    # The sampling plan used to generate the samples is unknown.
    self.assertIsNone(model.data().sampling_plan)

  def test_predict_batch_insufficient_padding(self):
    """Tests that predict_batch handles InsufficientPaddingError by splitting."""
    seed_node_idxs = [0, 1, 2]
    data = self.model.data()
    original_padding = data.padding
    data.padding = _single_sample_padding(
        self.model, self.graph, seed_node_idxs
    )
    try:
      with unittest.mock.patch.object(
          merge_lib,
          "merge_range_sub_batches",
          wraps=merge_lib.merge_range_sub_batches,
      ) as mock_merge_sub_batches:
        predictions = self.model.predict(
            graph=self.graph, seed_node_idxs=seed_node_idxs
        )
    finally:
      data.padding = original_padding

    self.assertEqual(predictions.shape, (3, self.model.num_label_classes()))
    self.assertGreater(mock_merge_sub_batches.call_count, 1)

  def test_architecture(self):
    test_util.assert_golden_string(
        self,
        self.model.data().core_model_config.architecture(),
        "node_prediction_architecture.txt",
    )


class NodePredictionGraphSamplesWithoutSamplingPlanTest(parameterized.TestCase):
  """Trains on already sampled graph samples without a `sampling_plan`.

  In this case, the sampling plan used to generate the samples is unknown: the
  model does not contain any sampling plan, and it can only generate
  predictions from graph samples.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = _gen_graph_real_looking()

    cls.sample = synthetic_lib.generate_synthetic_graph(
        cls.schema,
        synthetic_lib.SyntheticGraphConfig(num_nodes=5, num_edges=5),
    )

    cls.samples_path = os.path.join(tempfile.mkdtemp(), "samples@5.tfrecord")

    def in_mem_graphs():
      for _ in range(101):
        yield cls.sample

    tf_graph_sample_lib.write_tfgnn_graphs(
        in_mem_graphs(),
        cls.samples_path,
        schema=cls.schema,
        container_type="TF_RECORD",
    )

    cls.model = node_prediction_lib.train_node_model(
        graph=cls.samples_path,
        valid_graph=cls.samples_path,
        schema=cls.schema,
        target_nodeset="client",
        target_column="categorical_label",
        **RAPID_TRAINING_KWARGS,
    )

  def test_no_sampling_plan(self):
    self.assertIsNone(self.model.data().sampling_plan)

  def test_warning_in_logs(self):
    captured_logs = self.model.metadata.captured_logs
    self.assertIsNotNone(captured_logs)
    warnings = [
        message.text
        for message in captured_logs
        if message.severity == log.Severity.WARNING
        and "`sampling_plan`" in message.text
    ]
    self.assertNotEmpty(warnings)

  def test_describe(self):
    html_description = self.model.describe()._repr_html_()  # pylint: disable=attribute-error
    self.assertIn("The sampling plan is not available", html_description)

  def test_predict_raises(self):
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      self.model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])

  def test_evaluate_raises(self):
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      self.model.evaluate(self.graph)

  def test_predict_on_graph_sample_batch(self):
    predictions = self.model.predict_on_graph_sample_batch([self.sample])
    self.assertEqual(predictions.shape, (1, self.model.num_label_classes()))
    self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))

  def test_evaluate_generator(self):
    evaluation = self.model.evaluate_generator(iter([self.sample] * 4))
    self.assertEqual(evaluation.num_examples, 4)

  def test_to_tensorflow_function(self):
    expected_predictions = self.model.predict_on_graph_sample_batch(
        [self.sample]
    )
    serialized_samples = tf.constant([
        tf_graph_sample_lib.graph_to_tfgnn_graph(
            self.sample, schema=self.model.data().schema
        ).SerializeToString()
    ])

    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS"
    )
    predictions = tf_predict_fn(serialized_samples)
    np.testing.assert_allclose(
        predictions.numpy(), expected_predictions, atol=1e-5
    )

  def test_to_tensorflow_function_tf_graph_dict(self):
    tf_sample = tf_io.graph_to_tf_graph(
        self.sample, schema=self.model.data().schema
    )
    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="TF_GRAPH_DICT"
    )
    predictions = tf_predict_fn(
        **_model_inputs(tf_sample), seed_node_idxs=tf.constant([0])
    )
    np.testing.assert_allclose(
        predictions.numpy(),
        self.model.predict_on_graph_sample_batch([self.sample]),
        atol=1e-5,
    )

  def test_save_and_load(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)

    assert isinstance(restored_model, node_prediction_lib.NodePredictionModel)
    self.assertIsNone(restored_model.data().sampling_plan)
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      restored_model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])

  def test_with_explicit_sampling_plan(self):
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="client", num_hops=1, hop_width=2
        ),
        self.schema,
    )
    model = node_prediction_lib.train_node_model(
        graph=self.samples_path,
        valid_graph=self.samples_path,
        schema=self.schema,
        target_nodeset="client",
        target_column="categorical_label",
        sampling_plan=sampling_plan,
        **RAPID_TRAINING_KWARGS,
    )
    test_util.assert_are_equal(self, model.data().sampling_plan, sampling_plan)
    predictions = model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    self.assertEqual(predictions.shape, (3, model.num_label_classes()))

  def test_with_explicit_simple_sampling_config(self):
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="client", num_hops=1, hop_width=2
    )
    model = node_prediction_lib.train_node_model(
        graph=self.samples_path,
        valid_graph=self.samples_path,
        schema=self.schema,
        target_nodeset="client",
        target_column="categorical_label",
        sampling_plan=sampling_config,
        **RAPID_TRAINING_KWARGS,
    )
    test_util.assert_are_equal(
        self,
        model.data().sampling_plan,
        sampling_config_lib.simple_sampling_config_to_sampling_plan(
            sampling_config, self.schema
        ),
    )
    predictions = model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    self.assertEqual(predictions.shape, (3, model.num_label_classes()))


class NodePredictionRealLookingStandaloneTest(parameterized.TestCase):

  @unittest.skip("The test requires graphviz")
  def test_diagnostic_dir(self):
    graph, schema = _gen_graph_real_looking()
    diagnostic_dir = self.create_tempdir().full_path
    _ = node_prediction_lib.train_node_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_nodeset="client",
        target_column="categorical_label",
        diagnostic_dir=diagnostic_dir,
        **RAPID_TRAINING_KWARGS,
    )
    for filename in ["graph_0.png", "graph_1.png"]:
      self.assertTrue(fs.exists(os.path.join(diagnostic_dir, filename)))

  def test_partial_cover(self):
    graph, schema = _gen_graph_real_looking()
    my_args = {**RAPID_TRAINING_KWARGS}
    del my_args["num_sampling_hops"]
    _ = node_prediction_lib.train_node_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        num_sampling_hops=0,  # The transactions table is not visited.
        target_nodeset="client",
        target_column="categorical_label",
        **my_args,  # pyrefly: ignore[bad-keyword-argument, potential-bad-keyword-argument]
    )

  def test_graph_snapshots_are_not_supported(self):
    graph, schema = _gen_graph_real_looking()
    snapshots = graph_snapshots.GraphSnapshots(
        timestamps=np.array([100, 200], dtype=np.int64),
        snapshot_ids=["first", "second"],
        schema=schema,
        graphs=[graph, graph],
    )
    for train_graph, valid_graph in ((snapshots, None), (graph, snapshots)):
      with self.assertRaisesRegex(
          ValueError, "graph snapshots is not supported yet"
      ):
        node_prediction_lib.train_node_model(
            graph=train_graph,
            valid_graph=valid_graph,
            schema=schema,
            target_nodeset="client",
            target_column="categorical_label",
            **RAPID_TRAINING_KWARGS,
        )


# This test trains a model on a toy patter. While this is a toy pattern, this
# test take some time to run.
class NodePredictionClassificationToy(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    # Generate data
    cls.graph_train, cls.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=4000,
        num_n2_nodes=1000,
        accuracy=0.8,
        random_seed=0,
    )
    cls.graph_test, _ = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=1000,
        num_n2_nodes=500,
        accuracy=0.8,
        random_seed=1,
    )

    # Train a model
    cls.model = node_prediction_lib.train_node_model(
        graph=cls.graph_train,
        schema=cls.schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=100,
        valid_every_n_steps=25,
        num_sampling_hops=1,
    )

  def test_evaluate(self):

    evaluation = self.model.evaluate(self.graph_test)
    logging.info("evaluation:\n%s", evaluation)
    self.assertEqual(
        evaluation.num_examples,
        self.graph_test.node_sets["N1"].num_nodes,
    )
    self.assertAlmostEqual(evaluation.accuracy, 0.8, delta=0.15)  # pyrefly: ignore[no-matching-overload]
    self.assertIsNotNone(evaluation.auc)
    self.assertGreater(evaluation.auc, 0.5)  # pyrefly: ignore[no-matching-overload]
    self.assertLen(evaluation.per_classes, 2)
    for pc in evaluation.per_classes:
      self.assertIsNotNone(pc.auc())
      self.assertIsNotNone(pc.pr_auc())
      self.assertLen(pc.tp, 10001)

  def test_label_classes_fails_for_integer_labels(self):
    with self.assertRaises(ValueError) as ctx:
      self.model.label_classes()
    self.assertIn("does not have a string dictionary", str(ctx.exception))

  def test_automatic_batch_size_and_learning_rate(self):
    hparams = self.model.data().hparams
    self.assertEqual(hparams.batch_size, 128)
    self.assertAlmostEqual(hparams.learning_rate, 4e-3)


class NodePredictionInferenceTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.graph, cls.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=300, num_n2_nodes=100, random_seed=0
    )
    # The sampling width is larger than the degree of the nodes, so the
    # sampling (and the predictions) are deterministic.
    max_degree = max(
        np.max(np.bincount(edgeset.adjacency[i]))
        for edgeset in cls.graph.edge_sets.values()
        for i in range(2)
    )
    cls.model = node_prediction_lib.train_node_model(
        graph=cls.graph,
        schema=cls.schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=20,
        valid_every_n_steps=10,
        batch_size=8,
        num_sampling_hops=1,
        sampling_width=int(max_degree) + 1,
        node_embedding_dim=8,
        verbose=0,
    )

  def _predict(self, cache_normalized_features: bool, num_seeds: int):
    with mock.patch.object(
        node_prediction_model.NodePredictionModel,
        "_should_cache_normalized_features",
        return_value=cache_normalized_features,
    ):
      return self.model.predict(
          self.graph, seed_node_idxs=np.arange(num_seeds), verbose=0
      )

  def test_cached_normalized_features_give_the_same_predictions(self):
    # 101 seeds is not a multiple of the batch size.
    with_cache = self._predict(cache_normalized_features=True, num_seeds=101)
    without_cache = self._predict(cache_normalized_features=False, num_seeds=101)
    self.assertEqual(with_cache.shape, (101, 2))
    np.testing.assert_allclose(with_cache, without_cache, atol=1e-5)

  def test_should_cache_normalized_features(self):
    num_n1_nodes = self.graph.node_sets["N1"].num_nodes
    assert num_n1_nodes is not None
    # pylint: disable=protected-access
    self.assertFalse(
        self.model._should_cache_normalized_features(self.graph, 1)
    )
    self.assertTrue(
        self.model._should_cache_normalized_features(self.graph, num_n1_nodes)
    )
    # pylint: enable=protected-access

  def test_evaluate_with_and_without_cache(self):
    with mock.patch.object(
        node_prediction_model.NodePredictionModel,
        "_should_cache_normalized_features",
        return_value=True,
    ):
      with_cache = self.model.evaluate(self.graph, verbose=0)
    with mock.patch.object(
        node_prediction_model.NodePredictionModel,
        "_should_cache_normalized_features",
        return_value=False,
    ):
      without_cache = self.model.evaluate(self.graph, verbose=0)
    self.assertEqual(with_cache.num_examples, without_cache.num_examples)
    self.assertAlmostEqual(with_cache.accuracy, without_cache.accuracy)  # pyrefly: ignore[no-matching-overload]

  def test_evaluate_subselects_seed_nodes(self):
    # len(seed_node_idxs) < num_eval_steps < num_nodes (50 < 100 < 300).
    full_eval = self.model.evaluate(
        self.graph, num_eval_steps=None, seed_node_idxs=np.arange(50), verbose=0
    )
    bounded_eval = self.model.evaluate(
        self.graph,
        num_eval_steps=100,
        seed_node_idxs=list(range(50)),
        verbose=0,
    )
    self.assertEqual(bounded_eval.num_examples, 50)
    test_util.assert_are_equal(self, bounded_eval, full_eval)

    # num_eval_steps < len(seed_node_idxs) (20 < 50).
    subsampled_a = self.model.evaluate(
        self.graph,
        num_eval_steps=20,
        seed_node_idxs=np.arange(50),
        random_seed=42,
        verbose=0,
    )
    subsampled_b = self.model.evaluate(
        self.graph,
        num_eval_steps=20,
        seed_node_idxs=np.arange(50),
        random_seed=42,
        verbose=0,
    )
    self.assertEqual(subsampled_a.num_examples, 20)
    test_util.assert_are_equal(self, subsampled_a, subsampled_b)


class NodePredictionArchitecturesToy(parameterized.TestCase):

  @parameterized.parameters("graphsage", "gcn", "mtalbis")
  def test_train_and_evaluate(self, architecture: str):
    graph_kwargs = {"num_n1_nodes": 1000, "num_n2_nodes": 500, "accuracy": 0.8}
    graph_train, schema = gen_test_graph.gen_toy_classification_dataset(
        **graph_kwargs, random_seed=0
    )
    graph_test, _ = gen_test_graph.gen_toy_classification_dataset(
        **graph_kwargs, random_seed=1
    )
    model = node_prediction_lib.train_node_model(
        graph=graph_train,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        architecture=architecture,
        num_train_steps=100,
        valid_every_n_steps=25,
        num_sampling_hops=1,
    )
    self.assertEqual(
        model.data().hparams.architecture,
        common_lib.parse_architecture(architecture),
    )
    logging.info(
        "architecture:\n%s", model.data().core_model_config.architecture()
    )
    evaluation = model.evaluate(graph_test)
    self.assertGreater(evaluation.accuracy, 0.6)  # pyrefly: ignore[no-matching-overload]


class NodePredictionBatchNormTest(absltest.TestCase):

  def test_batch_norm_statistics_are_updated_during_training(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset()
    node_embedding_dim = RAPID_TRAINING_KWARGS["node_embedding_dim"]

    def preprocess_core_model_config(c):
      return dataclasses.replace(
          c,
          pre_mlp=standard.ingest_feature(
              node_embedding_dim, norm="batch_norm"
          ),
      )

    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        experimental=node_prediction_lib.ExperimentalTrainNodeModel(
            preprocess_core_model_config=preprocess_core_model_config
        ),
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )

    # The BatchNorm running means are initialized to zero. They are only updated
    # if the training forward pass runs in training mode, and if the training
    # step keeps the resulting batch statistics.
    running_means = [
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(
            model.data().model_params["batch_stats"]  # pyrefly: ignore[unsupported-operation]
        )
        if jax.tree_util.keystr(path).endswith("['mean']")
    ]
    self.assertLen(running_means, len(schema.node_sets))
    for running_mean in running_means:
      self.assertTrue(np.any(running_mean != 0.0))


class NodePredictionSilentInferenceTest(parameterized.TestCase):

  @parameterized.parameters(0, False)
  def test_predict_and_evaluate_are_silent(self, verbose):
    graph, schema = gen_test_graph.gen_toy_classification_dataset()
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    with test_util.assert_no_output(self):
      model.predict(graph, [0, 1, 2], verbose=verbose)
      model.evaluate(graph, num_eval_steps=4, verbose=verbose)


class NodePredictionNegativeLabelTest(absltest.TestCase):
  """Integer classification labels must be non-negative.

  A negative label (e.g. -1) generally encodes a missing label.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.graph, cls.schema = gen_test_graph.gen_toy_classification_dataset()
    # The first 10 nodes have a missing label.
    cls.graph.node_sets["N1"].features["label"][:10] = -1

  def test_in_memory_negative_label_raises(self):
    with self.assertRaisesRegex(
        ValueError, "should be non-negative. However, its minimum value is -1"
    ):
      node_prediction_lib.train_node_model(
          graph=self.graph,
          schema=self.schema,
          target_nodeset="N1",
          target_column="label",
          **RAPID_TRAINING_KWARGS,
      )

  def test_pre_sampled_negative_label_raises(self):
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=sampling_config_lib.simple_sampling_config_to_sampling_plan(
            sampling_config_lib.SimpleSamplingConfig(
                seed_nodeset="N1", num_hops=1, hop_width=3, reverse=True
            ),
            self.schema,
        ),
        schema=self.schema,
        batch_size=10,
    )
    path = os.path.join(self.create_tempdir().full_path, "samples@2.tfrecord")
    tf_graph_sample_lib.write_tfgnn_graphs(
        (sample for sample in sampler.sample(np.arange(10))),
        path,
        schema=self.schema,
        container_type="TF_RECORD",
    )

    with self.assertRaisesRegex(
        ValueError, "should be non-negative. However, its minimum value is -1"
    ):
      node_prediction_lib.train_node_model(
          graph=path,
          valid_graph=path,
          schema=self.schema,
          target_nodeset="N1",
          target_column="label",
          **RAPID_TRAINING_KWARGS,
      )

  def test_negative_label_on_non_seed_neighbors_succeeds(self):
    num_n1 = self.graph.node_sets["N1"].num_nodes
    assert num_n1 is not None
    # Connect labeled seed nodes (10..num_n1-1) directly to unlabeled neighbor
    # nodes (0..9) in N1 so 1-hop sampling includes unlabeled N1 neighbors.
    graph = copy.deepcopy(self.graph)
    schema = copy.deepcopy(self.schema)
    src = np.arange(10, dtype=np.int64)
    dst = np.arange(10, 20, dtype=np.int64)
    graph.edge_sets["n1_to_n1"] = in_memory_graph_lib.InMemoryEdgeSet(
        adjacency=np.stack([src, dst], axis=0)
    )
    schema.edge_sets["n1_to_n1"] = schema_lib.EdgeSchema(
        source="N1", target="N1"
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        train_seed_nodes=list(range(10, 40)),
        valid_seed_nodes=list(range(40, 50)),
        padding_margin=_NO_SKIP_PADDING_MARGIN,
        **RAPID_TRAINING_KWARGS,
    )
    label_stats = model.data().feature_stats.node_sets["N1"].features["label"]
    self.assertGreaterEqual(label_stats.minimum, 0)


class NodePredictionRegressionToy(parameterized.TestCase):

  def test_label_standardization(self):
    # The labels are shifted and scaled far from [0, 1].
    shift, scale = 5000.0, 1000.0
    graph_kwargs = {"num_n1_nodes": 1000, "num_n2_nodes": 500}

    def gen_graph(random_seed: int):
      graph, schema = gen_test_graph.gen_toy_regression_dataset(
          **graph_kwargs, random_seed=random_seed
      )
      n1 = graph.node_sets["N1"]
      scaled_n1 = dataclasses.replace(
          n1,
          features={
              **n1.features,
              "label": n1.features["label"] * scale + shift,
          },
      )
      return (
          dataclasses.replace(
              graph, node_sets={**graph.node_sets, "N1": scaled_n1}
          ),
          schema,
      )

    graph_train, schema = gen_graph(random_seed=0)
    graph_test, _ = gen_graph(random_seed=1)
    train_seed_nodes = np.arange(800)
    model = node_prediction_lib.train_node_model(
        graph=graph_train,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        train_seed_nodes=train_seed_nodes,
        valid_seed_nodes=np.arange(800, 1000),
        num_train_steps=100,
        valid_every_n_steps=25,
        num_sampling_hops=1,
        verbose=0,
    )

    # The labels are standardized with (an estimate of) their statistics.
    head = model.data().core_model_config.head
    assert isinstance(head, regression_lib.RegressionHeadConfig)
    train_labels = graph_train.node_sets["N1"].features["label"][
        train_seed_nodes
    ]
    self.assertAlmostEqual(
        head.label_mean, np.mean(train_labels), delta=0.1 * scale
    )
    self.assertAlmostEqual(
        head.label_std, np.std(train_labels), delta=0.2 * np.std(train_labels)
    )

    # The predictions are in the scale of the labels.
    predictions = model.predict(graph_test, seed_node_idxs=np.arange(1000))
    test_labels = graph_test.node_sets["N1"].features["label"]
    self.assertAlmostEqual(
        np.mean(predictions), np.mean(test_labels), delta=0.5 * scale
    )
    evaluation = model.evaluate(graph_test)
    # Same bound as `test_evaluate`, in the scale of the labels.
    self.assertLess(evaluation.rmse, 1.5 * scale)  # pyrefly: ignore[no-matching-overload]
    self.assertGreater(evaluation.r2, 0.0)  # pyrefly: ignore[no-matching-overload]

    # The statistics are saved with the model.
    with tempfile.TemporaryDirectory() as tmpdir:
      model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)
      self.assertEqual(
          restored_model.data().core_model_config.head, head  # pyrefly: ignore[missing-attribute]
      )
      # Note: The neighbor sampling is random.
      restored_rmse = restored_model.evaluate(graph_test).rmse  # pyrefly: ignore[missing-attribute]
      assert restored_rmse is not None and evaluation.rmse is not None
      self.assertAlmostEqual(restored_rmse, evaluation.rmse, delta=0.1 * scale)

  @parameterized.parameters(
      ("float32", 1, {"type": "number"}, [None]),
      ("int64", 1, {"type": "number"}, [None]),
      (
          "float32",
          3,
          {"type": "array", "items": {"type": "number"}},
          [None, 3],
      ),
  )
  def test_evaluate(
      self,
      label_dtype,
      label_dim,
      expected_pred_schema,
      expected_tf_output_shape,
  ):

    # Generate data
    graph_kwargs = {
        "num_n1_nodes": 1000,
        "num_n2_nodes": 500,
        "label_dim": label_dim,
    }
    graph_train, schema = gen_test_graph.gen_toy_regression_dataset(
        **graph_kwargs, random_seed=0, label_dtype=label_dtype
    )
    graph_test, _ = gen_test_graph.gen_toy_regression_dataset(
        **graph_kwargs, random_seed=1, label_dtype=label_dtype
    )

    # Train a model
    model = node_prediction_lib.train_node_model(
        graph=graph_train,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=100,
        valid_every_n_steps=25,
        num_sampling_hops=1,
    )

    evaluation = model.evaluate(graph_test)
    logging.info("evaluation:\n%s", evaluation)
    self.assertEqual(
        evaluation.num_examples,
        graph_test.node_sets["N1"].num_nodes,
    )
    # TODO(gbm): Stabilize quality.
    self.assertIsNotNone(evaluation.rmse)
    self.assertLess(evaluation.rmse, 1.5)  # pyrefly: ignore[no-matching-overload]

    with self.assertRaises(ValueError) as ctx:
      model.label_classes()
    self.assertIn(
        "only supported for NODE_CLASSIFICATION tasks", str(ctx.exception)
    )

    _, pred_schema = model._extract_serving_schemata()  # pylint: disable=protected-access
    self.assertEqual(pred_schema, expected_pred_schema)
    tf_predict_fn = model.to_tensorflow_function(input_format="TF_GRAPH_DICT")
    self.assertEqual(
        tf_predict_fn.__call__.structured_outputs.shape.as_list(),
        expected_tf_output_shape,
    )
    tf_serialized_fn = model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS"
    )
    serialized_outputs = (
        tf_serialized_fn.__call__.get_concrete_function().structured_outputs
    )
    self.assertEqual(
        serialized_outputs.shape.as_list(), expected_tf_output_shape
    )
    # Unlike the predictions, the logits of a single output are not squeezed.
    tf_logits_fn = model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS",
        advanced=common_lib.AdvancedToTensorflowFunction(
            postprocess_logits=lambda logits: logits
        ),
    )
    logits_outputs = (
        tf_logits_fn.__call__.get_concrete_function().structured_outputs
    )
    self.assertEqual(logits_outputs.shape.as_list(), [None, label_dim])

    # Save and restore the model
    with tempfile.TemporaryDirectory() as tmpdir:
      model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)

    # Check the model class
    assert isinstance(restored_model, node_prediction_lib.NodePredictionModel)

    # Check the model data
    test_util.assert_are_equal(self, model.data(), restored_model.data())  # pylint: disable=protected-access

    # Check the predictions
    predictions = model.predict(graph=graph_test, seed_node_idxs=[0, 1, 2])
    restored_predictions = restored_model.predict(
        graph=graph_test, seed_node_idxs=[0, 1, 2]
    )
    test_util.assert_are_equal(
        self, predictions, restored_predictions, abs_tol=0.00001
    )


class NodePredictionRealLookingTemporal(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    # Generate data
    cls.graph, cls.schema = _gen_graph_real_looking(has_timestamp_feature=True)

    # Note: Set "model_path" to a path to cache the model. This allows the
    # test to setup faster / you to iterate faster.
    model_path = None
    # model_path = "/tmp/my_temporal_model"

    def train_model() -> node_prediction_lib.NodePredictionModel:
      # Train a basic model
      return node_prediction_lib.train_node_model(
          graph=cls.graph,
          schema=cls.schema,
          target_nodeset="client",
          target_column="categorical_label",
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )

    if model_path is None:
      cls.model = train_model()
    else:
      if fs.exists(model_path):
        model = common_lib.load_model(model_path)
        assert isinstance(model, node_prediction_lib.NodePredictionModel)
        cls.model = model
      else:
        cls.model = train_model()
        cls.model.save(model_path)

  def test_evaluate(self):
    evaluation = self.model.evaluate(self.graph)
    logging.info("evaluation:\n%s", evaluation)

  def test_predict(self):
    predictions = self.model.predict(graph=self.graph, seed_node_idxs=[0, 1, 2])
    self.assertEqual(predictions.shape, (3, self.model.num_label_classes()))
    self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))


class NodePredictionPredictibleModelTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = gen_predictible_model_graph()

    def preprocess_core_model_config(c):
      return dataclasses.replace(
          c,
          pre_mlp=standard.identity(),
          # Without label standardization, so that the model is the identity.
          head=regression_lib.RegressionHeadConfig(
              num_outputs=c.head.num_outputs
          ),
      )

    cls.model = node_prediction_lib.train_node_model(
        graph=cls.graph,
        schema=cls.schema,
        target_nodeset="A",
        target_column="label",
        num_train_steps=4,
        valid_every_n_steps=2,
        batch_size=1,
        sampling_width=1,
        num_sampling_hops=0,
        node_embedding_dim=1,
        learning_rate=0.1,
        verbose=3,
        num_layers=0,
        pbld=False,
        experimental=node_prediction_lib.ExperimentalTrainNodeModel(
            preprocess_core_model_config=preprocess_core_model_config
        ),
    )

    # Set parameter names "biases" to zero and parameters named "kernel" to 1.
    def set_params(path, leaf):
      path_str = "".join(str(p) for p in path)
      if "kernel" in path_str:
        return jnp.ones_like(leaf)
      elif "bias" in path_str or "biases" in path_str:
        return jnp.zeros_like(leaf)
      elif "scale" in path_str:
        return jnp.ones_like(leaf)
      else:
        raise ValueError(f"Unknown parameter in path: {path_str}")

    cls.model.data().model_params = jax.tree_util.tree_map_with_path(
        set_params, cls.model.data().model_params
    )

  def test_predict(self):
    predictions = self.model.predict(self.graph, seed_node_idxs=[0, 1, 2])
    expected_predictions = np.array([1.0, -1.0, 2.0], dtype=np.float32)
    test_util.assert_are_equal(
        self,
        predictions,
        expected_predictions,
        abs_tol=0.001,
    )


class NodePredictionTemporalValidationTest(absltest.TestCase):

  def test_temporal_training_no_target_nodeset_timestamp_raises(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False
    )
    schema.node_sets["n1"].features["timestamp"].is_creation_time = False

    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n1' must have a creation time feature",
    ):
      node_prediction_lib.train_node_model(
          graph=graph,
          schema=schema,
          target_nodeset="n1",
          target_column="timestamp",
          time_aware=True,
      )

  def test_temporal_training_no_edgeset_timestamp_plan_is_temporal(self):
    graph, schema = _gen_graph_real_looking(has_timestamp_feature=True)
    for es_schema in schema.edge_sets.values():
      for feat in es_schema.features.values():
        feat.is_creation_time = False

    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="client",
        target_column="categorical_label",
        time_aware=True,
        num_train_steps=2,
        valid_every_n_steps=1,
        batch_size=1,
        sampling_width=1,
        num_sampling_hops=1,
        node_embedding_dim=1,
        num_layers=1,
        verbose=0,
    )
    self.assertTrue(model.data().temporal_sampling)
    self.assertTrue(_sampling_plan(model).temporal_sampling)

  def test_temporal_training_with_edge_timeseries_features(self):
    # Regression test: Edge timeseries features used to raise a KeyError
    # during temporal sampling.
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False, include_edge_timeseries=True
    )
    schema.node_sets["n1"].features["label"] = schema_util.float32_numerical()
    graph.node_sets["n1"].features["label"] = np.array(
        [1.0, 2.0, 3.0, 4.0], dtype=np.float32
    )

    model = node_prediction_lib.train_node_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_nodeset="n1",
        target_column="label",
        time_aware=True,
        num_train_steps=2,
        valid_every_n_steps=1,
        batch_size=2,
        sampling_width=2,
        num_sampling_hops=1,
        node_embedding_dim=4,
        num_layers=1,
        verbose=0,
    )
    self.assertTrue(model.data().temporal_sampling)
    predictions = model.predict(graph, seed_node_idxs=np.array([0, 1, 2, 3]))
    self.assertEqual(predictions.shape, (4,))


class NodePredictionTimeseriesTest(absltest.TestCase):

  def test_train_and_predict_with_timeseries(self):
    graph, schema = (
        gen_test_graph.generate_query_sensor_timeseries_in_memory_graph(
            query_creation_times=(120, 180),
            query_labels=(1.0, 2.0),
            include_sensor_reading=False,
        )
    )

    # The training is not seeded. With a larger learning rate, it sometimes
    # collapses to predicting the mean label (1.5) for both queries (~5% of the
    # runs with learning_rate=0.01 and 100 steps, 0/40 with these values).
    # Without dropout: with the default dropout, the predictions are sometimes
    # out of tolerance on this 2-example dataset.
    model = node_prediction_lib.train_node_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_nodeset="query",
        target_column="label",
        time_aware=True,
        num_train_steps=300,
        batch_size=2,
        sampling_width=2,
        num_sampling_hops=1,
        node_embedding_dim=16,
        num_layers=1,
        dropout=0.0,
        learning_rate=0.005,
        verbose=0,
    )

    predictions = model.predict(graph, seed_node_idxs=np.array([0, 1]))
    self.assertEqual(predictions.shape, (2,))
    self.assertTrue(np.all(np.isfinite(predictions)))
    # Both queries see the same event at t=100 with no other features.
    # The only differentiator is the timedelta to creation_time (-20 vs -80).
    self.assertGreater(predictions[1], predictions[0])
    self.assertAlmostEqual(predictions[0], 1.0, delta=0.3)
    self.assertAlmostEqual(predictions[1], 2.0, delta=0.3)

    # Verify predict_on_graph_sample_batch produces matching predictions
    sampler = in_memory_sampler_lib.create_sampler(
        graph=graph,
        plan=_sampling_plan(model),
        schema=schema,
        batch_size=2,
    )
    samples = sampler.sample(
        np.array([0, 1]), seed_timestamps=np.array([120, 180], dtype=np.int64)
    )
    sample_batch_predictions = model.predict_on_graph_sample_batch(samples)
    self.assertEqual(sample_batch_predictions.shape, (2,))
    np.testing.assert_allclose(sample_batch_predictions, predictions, atol=1e-5)

    eval_result = model.evaluate(graph)
    self.assertEqual(eval_result.num_examples, 2)
    self.assertIsNotNone(eval_result.rmse)
    self.assertLess(eval_result.rmse, 0.5)

  def test_padding_margin_and_skipped_samples_warning(self):
    graph, schema = gen_test_graph.gen_toy_regression_dataset(
        num_n1_nodes=40, num_n2_nodes=20, label_dim=1, random_seed=0
    )
    # With a small margin, the padding (estimated on one randomly sampled
    # epoch) can be exceeded by later (differently sampled) batches. Since the
    # batch shuffling and neighbor sampling are not seeded, the ratio of skipped
    # samples is non-deterministic and can exceed the 10% threshold. This model
    # is only used to compare padding sizes, so the check is disabled.
    with mock.patch.object(common_lib, "check_skipped_training_samples"):
      model_small_margin = node_prediction_lib.train_node_model(
          graph=graph,
          schema=schema,
          target_nodeset="N1",
          target_column="label",
          num_train_steps=5,
          batch_size=4,
          num_sampling_hops=2,
          padding_margin=0.1,
          evaluate_final_model=False,
          verbose=0,
      )
    model_large_margin = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=5,
        batch_size=4,
        num_sampling_hops=2,
        padding_margin=_NO_SKIP_PADDING_MARGIN,
        evaluate_final_model=False,
        verbose=0,
    )
    self.assertEqual(
        model_large_margin.data().hparams.padding_margin,
        _NO_SKIP_PADDING_MARGIN,
    )
    large_nodes = model_large_margin.data().padding.node_sets["N1"].num_nodes
    small_nodes = model_small_margin.data().padding.node_sets["N1"].num_nodes
    assert large_nodes is not None and small_nodes is not None
    self.assertGreater(large_nodes, small_nodes)
    self.assertEqual(
        model_large_margin.data().training_stats.num_skipped_train_samples, 0
    )

    orig_prepare = node_prediction_lib.node_prediction_dataset.prepare_datasets

    # Case 1: A single skipped sample out of 40 (<= 10%) -> warning in model
    # logs.
    def mock_prepare_warn(*args, **kwargs):
      train_ds, valid_ds = orig_prepare(*args, **kwargs)
      train_ds.get_live().sample_generator.num_skipped_samples = 1
      return train_ds, valid_ds

    with mock.patch.object(
        node_prediction_lib.node_prediction_dataset,
        "prepare_datasets",
        side_effect=mock_prepare_warn,
    ):
      model_warn = node_prediction_lib.train_node_model(
          graph=graph,
          schema=schema,
          target_nodeset="N1",
          target_column="label",
          num_train_steps=10,
          batch_size=4,
          num_sampling_hops=1,
          evaluate_final_model=False,
          verbose=0,
          padding_margin=_NO_SKIP_PADDING_MARGIN,
      )
    self.assertEqual(
        model_warn.data().training_stats.num_skipped_train_samples, 1
    )
    self.assertTrue(
        any(
            msg.severity == log.Severity.WARNING
            and "Skipped 1 out of" in msg.text
            for msg in (model_warn.metadata.captured_logs or [])
        )
    )

    # Case 2: 20 skipped samples (> 10%). The training is shorter than
    # `SKIPPED_SAMPLES_CHECK_STEP`, so the check runs at the end of training.
    def mock_prepare_fail(*args, **kwargs):
      train_ds, valid_ds = orig_prepare(*args, **kwargs)
      train_ds.get_live().sample_generator.num_skipped_samples = 20
      return train_ds, valid_ds

    with mock.patch.object(
        node_prediction_lib.node_prediction_dataset,
        "prepare_datasets",
        side_effect=mock_prepare_fail,
    ):
      with self.assertRaisesRegex(
          merge_lib.InsufficientPaddingError, "Skipped 20 out of"
      ):
        node_prediction_lib.train_node_model(
            graph=graph,
            schema=schema,
            target_nodeset="N1",
            target_column="label",
            num_train_steps=5,
            batch_size=4,
            num_sampling_hops=1,
            evaluate_final_model=False,
            verbose=0,
            padding_margin=_NO_SKIP_PADDING_MARGIN,
        )

  def test_skipped_samples_check_raises_at_check_step(self):
    graph, schema = gen_test_graph.gen_toy_regression_dataset(
        num_n1_nodes=40, num_n2_nodes=20, label_dim=1, random_seed=0
    )
    orig_prepare = node_prediction_lib.node_prediction_dataset.prepare_datasets

    def mock_prepare(*args, **kwargs):
      train_ds, valid_ds = orig_prepare(*args, **kwargs)
      train_ds.get_live().sample_generator.num_skipped_samples = 20
      return train_ds, valid_ds

    with mock.patch.object(
        node_prediction_lib.node_prediction_dataset,
        "prepare_datasets",
        side_effect=mock_prepare,
    ), mock.patch.object(common_lib, "SKIPPED_SAMPLES_CHECK_STEP", 3):
      # The check runs at step 3 (before the end of training), when 3 * 4 = 12
      # samples were generated and 20 were skipped.
      with self.assertRaisesRegex(
          merge_lib.InsufficientPaddingError, r"Skipped 20 out of 32 training"
      ):
        node_prediction_lib.train_node_model(
            graph=graph,
            schema=schema,
            target_nodeset="N1",
            target_column="label",
            num_train_steps=10,
            batch_size=4,
            num_sampling_hops=1,
            evaluate_final_model=False,
            verbose=0,
            padding_margin=_NO_SKIP_PADDING_MARGIN,
        )

  def test_evaluate_final_model_with_cache_normalized_features(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=40, num_n2_nodes=20, random_seed=0
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=2,
        batch_size=4,
        num_sampling_hops=1,
        cache_normalized_features=True,
        evaluate_final_model=True,
        verbose=0,
        padding_margin=_NO_SKIP_PADDING_MARGIN,
    )
    self.assertIsNotNone(model.data().final_evaluation)

  def test_text_features_train_save_describe_and_saved_model_export(self):
    hub_dir = self.create_tempdir("dummy_text_hub").full_path
    normalize_text_test_util.save_dummy_tf_hub_embedder(hub_dir, dim=8)

    schema = schema_lib.GraphSchema(
        node_sets={
            "paper": schema_lib.NodeSchema(
                features={
                    "#id": schema_util.int64_primary_id(),
                    "title": schema_util.bytes_text(),
                    "abstract": schema_util.bytes_text(),
                    "label": schema_util.int32_categorical(
                        num_categorical_values=2
                    ),
                }
            )
        },
        edge_sets={
            "cites": schema_lib.EdgeSchema(
                source="paper", target="paper", features={}
            )
        },
    )
    graph = synthetic_lib.generate_synthetic_graph(
        schema,
        synthetic_lib.SyntheticGraphConfig(num_nodes=40, num_edges=80),
    )

    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="paper",
        target_column="label",
        text_embedder=hub_dir,
        num_train_steps=5,
        valid_every_n_steps=5,
        batch_size=4,
        sampling_width=3,
        num_sampling_hops=1,
        node_embedding_dim=8,
        num_layers=1,
        evaluate_final_model=False,
        verbose=0,
        padding_margin=_NO_SKIP_PADDING_MARGIN,
        fast_compile=True,
    )

    html_desc = model.describe()._repr_html_()  # pylint: disable=attribute-error
    self.assertIn("Text Embedding", html_desc)
    self.assertIn(
        "1 shared model instance(s) across 2 text feature(s)", html_desc
    )
    self.assertIn("title", html_desc)
    self.assertIn("abstract", html_desc)

    save_dir = self.create_tempdir("saved_dgf_model").full_path
    model.save(save_dir)
    restored_model = common_lib.load_model(save_dir)
    assert isinstance(restored_model, node_prediction_lib.NodePredictionModel)

    sampler = in_memory_sampler_lib.create_sampler(
        graph=graph,
        plan=_sampling_plan(model),
        schema=schema,
        batch_size=4,
    )
    sample = sampler.sample(0)
    expected_pred = model.predict(sample, [0], verbose=0)
    restored_pred = restored_model.predict(sample, [0], verbose=0)
    np.testing.assert_allclose(expected_pred, restored_pred, atol=1e-5)

    tf_sample = tf_io.graph_to_tf_graph(sample, schema=schema)
    # Same padding as model.predict: The predictions match to float precision.
    tf_fn = restored_model.to_tensorflow_function(
        input_format="TF_GRAPH", batch_size=None
    )
    export_dir = self.create_tempdir("exported_tf_saved_model").full_path
    tf.saved_model.save(tf_fn, export_dir)
    reloaded = tf.saved_model.load(export_dir)

    text_vars = [
        v
        for v in reloaded.signatures["serving_default"].variables
        if normalize_text_test_util.DUMMY_EMBEDDER_VARIABLE_NAME in v.name
    ]
    self.assertLen(text_vars, 1)
    tf_pred = reloaded(
        graph=tf_sample, seed_node_idxs=tf.constant([0], dtype=tf.int32)
    ).numpy()
    np.testing.assert_allclose(tf_pred, expected_pred, atol=1e-5)

  def test_entry_points_validate_input_graph(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "A": schema_lib.NodeSchema(
                features={
                    "#id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_32,
                        semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                    ),
                    "f": schema_util.float32_numerical(),
                    "cat": schema_util.bytes_categorical(),
                    "label": schema_util.float32_numerical(),
                }
            ),
        },
        edge_sets={},
    )

    def make_graph(f, cat):
      return in_memory_graph_lib.InMemoryGraph(
          node_sets={
              "A": in_memory_graph_lib.InMemoryNodeSet(
                  features={
                      "#id": np.array([0, 1, 2, 3], dtype=np.int32),
                      "f": f,
                      "cat": cat,
                      "label": np.array([1.0, -1.0, 2.0, 0.5], dtype=np.float32),
                  },
                  num_nodes=4,
              ),
          },
          edge_sets={},
      )

    train_kwargs = dict(
        schema=schema,
        target_nodeset="A",
        target_column="label",
        num_train_steps=2,
        batch_size=2,
        num_sampling_hops=1,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    clean_cat = np.array([b"x", b"", b"", b"y"])

    # Not conformed (object column with None / pd.NA): rejected by validation
    # at the entry point, before any data processing.
    graph_object = make_graph(
        np.array([1.0, None, pd.NA, 2.0], dtype=object),
        np.array([b"x", None, pd.NA, "y"], dtype=object),
    )
    # validate_graph reports each error via dgf's log and raises a summary
    # ("N errors found").
    with self.assertRaisesRegex(ValueError, "errors found"):
      node_prediction_lib.train_node_model(graph=graph_object, **train_kwargs)

    # The user can conform the graph explicitly; missing floats then become NaN
    # and are rejected by the numerical missing-value policy (ERROR) when the
    # normalizer is built from the statistics.
    graph_conformed = conform_lib.conform_graph(
        graph_object, schema, replace_none_bytes=b""
    )
    with self.assertRaisesRegex(
        ValueError,
        r"Feature 'f' in node set 'A' has [1-9]\d* NaN.*"
        r"numerical_missing_value_policy='error'",
    ):
      node_prediction_lib.train_node_model(
          graph=graph_conformed, **train_kwargs
      )

    # Clean graph: trains and predicts. Prediction does not validate or scan
    # values (too expensive at inference).
    graph_clean = make_graph(
        np.array([1.0, -1.0, 2.0, 0.5], dtype=np.float32), clean_cat
    )
    model = node_prediction_lib.train_node_model(
        graph=graph_clean, **train_kwargs
    )
    preds = model.predict(graph_clean, [0, 1], verbose=0)
    self.assertEqual(preds.shape, (2,))

    # `check_graph=False` skips the validation.
    with mock.patch.object(
        node_prediction_lib.in_memory_graph_validate_lib, "validate_graph"
    ) as mock_validate:
      node_prediction_lib.train_node_model(
          graph=graph_clean, check_graph=False, **train_kwargs
      )
      mock_validate.assert_not_called()


class NodePredictionDefaultsAndFeaturesTest(absltest.TestCase):

  def test_auto_schedule_and_dropout_helpers(self):
    self.assertEqual(
        node_prediction_lib._select_node_num_train_steps(None, 128), 20_000
    )
    self.assertEqual(
        node_prediction_lib._select_node_num_train_steps(1_000, 64), 2_000
    )
    self.assertEqual(
        node_prediction_lib._select_node_num_train_steps(10_000, 64), 9_360
    )
    self.assertEqual(
        node_prediction_lib._select_node_num_train_steps(100_000, 64), 20_000
    )

    self.assertEqual(
        node_prediction_lib._select_node_valid_every_n_steps(1_000, 64, 2_000),
        50,
    )
    self.assertEqual(
        node_prediction_lib._select_node_valid_every_n_steps(10_000, 64, 9_360),
        300,
    )
    self.assertEqual(
        node_prediction_lib._select_node_valid_every_n_steps(
            40_000, 64, 20_000
        ),
        1_250,
    )
    self.assertEqual(
        node_prediction_lib._select_node_valid_every_n_steps(
            100_000, 64, 20_000
        ),
        2_000,
    )
    self.assertEqual(
        node_prediction_lib._select_node_valid_every_n_steps(10_000, 64, 20),
        5,
    )

    self.assertAlmostEqual(
        node_prediction_lib._select_node_dropout(5_000, has_edges=False), 0.1
    )
    self.assertAlmostEqual(
        node_prediction_lib._select_node_dropout(5_000, has_edges=True), 0.25
    )
    self.assertAlmostEqual(
        node_prediction_lib._select_node_dropout(50_000, has_edges=True), 0.2
    )
    self.assertAlmostEqual(
        node_prediction_lib._select_node_dropout(200_000, has_edges=True), 0.1
    )

  def test_zero_edge_tabular_auto_defaults(self):
    rng = np.random.default_rng(0)
    num_nodes = 40
    schema = schema_lib.GraphSchema(
        node_sets={
            "row": schema_lib.NodeSchema(
                features={
                    "#id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_32,
                        semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                    ),
                    "x": schema_util.float32_numerical(),
                    "label": schema_util.int64_categorical(
                        num_categorical_values=2
                    ),
                }
            )
        },
        edge_sets={},
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "row": in_memory_graph_lib.InMemoryNodeSet(
                features={
                    "#id": np.arange(num_nodes, dtype=np.int32),
                    "x": rng.normal(size=num_nodes).astype(np.float32),
                    "label": (rng.random(num_nodes) > 0.5).astype(np.int64),
                },
                num_nodes=num_nodes,
            )
        },
        edge_sets={},
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="row",
        target_column="label",
        num_train_steps=2,
        batch_size=4,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    hparams = model.data().hparams
    config = model.data().core_model_config
    self.assertEqual(hparams.num_sampling_hops, 0)
    self.assertEqual(hparams.num_layers, 0)
    self.assertAlmostEqual(hparams.dropout, 0.1)
    self.assertFalse(config.jumping_knowledge)
    self.assertFalse(config.embbed_graph.include_node_degrees)
    self.assertEqual(config.post_mlp.architecture(), "Identity")
    preds = model.predict(graph, [0, 1, 2], verbose=0)
    self.assertEqual(preds.shape, (3, 2))

  def test_jumping_knowledge_mean_std_count_and_single_step(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=1,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=2,
        node_embedding_dim=8,
        dropout=0.15,
        message_aggregation="mean|std|count",
        jumping_knowledge=True,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    config = model.data().core_model_config
    self.assertTrue(config.jumping_knowledge)
    self.assertTrue(config.embbed_graph.include_node_degrees)
    self.assertAlmostEqual(model.data().hparams.dropout, 0.15)
    self.assertEqual(model.data().hparams.warmup_steps, 0)
    self.assertIn("Aggregation(mean|std|count)", config.architecture())
    self.assertIn("JumpingKnowledge(concat)", config.architecture())
    preds = model.predict(graph, [0, 1], verbose=0)
    self.assertEqual(preds.shape, (2, 2))

    model_no_jk = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=1,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=2,
        node_embedding_dim=8,
        jumping_knowledge=False,
        include_node_degrees=False,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    self.assertFalse(model_no_jk.data().core_model_config.jumping_knowledge)
    self.assertFalse(
        model_no_jk.data().core_model_config.embbed_graph.include_node_degrees
    )

  def test_trimmed_quantile_regression_standardization_resists_outliers(self):
    num_nodes = 120
    labels = np.linspace(0.0, 10.0, num_nodes, dtype=np.float32)
    labels[0] = 10_000.0
    schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={
                    "#id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_32,
                        semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                    ),
                    "x": schema_util.float32_numerical(),
                    "y": schema_util.float32_numerical(),
                }
            )
        },
        edge_sets={},
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                features={
                    "#id": np.arange(num_nodes, dtype=np.int32),
                    "x": np.linspace(0.0, 1.0, num_nodes, dtype=np.float32),
                    "y": labels,
                },
                num_nodes=num_nodes,
            )
        },
        edge_sets={},
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="n",
        target_column="y",
        num_train_steps=1,
        batch_size=8,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    head = model.data().core_model_config.head
    self.assertIsInstance(head, regression_lib.RegressionHeadConfig)
    assert isinstance(head, regression_lib.RegressionHeadConfig)
    self.assertLess(head.label_mean, 20.0)
    self.assertLess(head.label_std, 10.0)

  def test_regression_standardization_trims_only_with_many_quantiles(self):
    label_spec = schema_util.float32_numerical()
    schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema(features={"y": label_spec})},
        edge_sets={},
    )
    task = node_prediction_model.NodePredictionTask(
        target_nodeset="n",
        target_column="y",
        normalized_target_column=None,
        task_type=node_prediction_model.TaskType.NODE_REGRESSION,
    )

    def regression_head(
        quantiles: list[float],
    ) -> regression_lib.RegressionHeadConfig:
      head = node_prediction_lib.create_core_model_config(
          node_prediction_model.HParam(),
          task,
          label_spec,
          max_timeseries_len=1,
          label_stats=statistics_lib.FeatureStatistics(quantiles=quantiles),
          schema=schema,
          jumping_knowledge=False,
          include_node_degrees=False,
      ).head
      assert isinstance(head, regression_lib.RegressionHeadConfig)
      return head

    # 5 quantiles: no trimming.
    head = regression_head([0.0, 1.0, 2.0, 3.0, 4.0])
    self.assertAlmostEqual(head.label_mean, 2.0)
    self.assertAlmostEqual(head.label_std, np.sqrt(2.0))

    # 20 quantiles: no trimming.
    head = regression_head([float(i) for i in range(20)])
    self.assertAlmostEqual(head.label_mean, 9.5)
    self.assertAlmostEqual(head.label_std, np.sqrt(33.25))

    # 21 quantiles: the two smallest and two largest quantiles are trimmed.
    head = regression_head(
        [-1000.0, -500.0] + [float(i) for i in range(2, 19)] + [500.0, 1000.0]
    )
    self.assertAlmostEqual(head.label_mean, 10.0)
    self.assertAlmostEqual(head.label_std, np.sqrt(24.0))

  def test_cached_valid_dataset_shuffles_seed_nodes_deterministically(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=80, num_n2_nodes=20, random_seed=0
    )

    def prepare():
      return node_prediction_lib.node_prediction_dataset.prepare_datasets(
          graph=graph,
          valid_graph=None,
          schema=schema,
          target_nodeset="N1",
          random_seed=7,
          batch_size=4,
          num_sampling_hops=1,
          sampling_width=3,
          verbose=0,
          graph_format="auto",
          validation_ratio=0.1,
          train_seed_nodes=list(range(40)),
          valid_seed_nodes=list(range(40, 80)),
          temporal_sampling=False,
          nodeset_timestamp_features={},
          edgeset_timestamp_features={},
          num_valid_steps=10,
          cache_valid_dataset=True,
          cache_normalized_features=False,
          cache_normalized_features_device="host",
          sampling_plan=None,
          padding_margin=0.1,
          text_embedder="nnlm-en-dim128",
          keep_raw_features=set(),
      )

    train_ds_1, valid_ds_1 = prepare()
    del train_ds_1
    train_ds_2, valid_ds_2 = prepare()
    del train_ds_2
    assert valid_ds_1 is not None and valid_ds_2 is not None
    assert valid_ds_1.seed_node_idxs is not None
    assert valid_ds_2.seed_node_idxs is not None
    np.testing.assert_array_equal(
        valid_ds_1.seed_node_idxs, valid_ds_2.seed_node_idxs
    )
    self.assertFalse(
        np.array_equal(valid_ds_1.seed_node_idxs, np.arange(40, 80))
    )
    self.assertCountEqual(
        valid_ds_1.seed_node_idxs.tolist(), list(range(40, 80))
    )

    # Separate valid_graph with valid_seed_nodes=None also permutes seeds.
    _, valid_ds_full = (
        node_prediction_lib.node_prediction_dataset.prepare_datasets(
            graph=graph,
            valid_graph=graph,
            schema=schema,
            target_nodeset="N1",
            random_seed=7,
            batch_size=4,
            num_sampling_hops=1,
            sampling_width=3,
            verbose=0,
            graph_format="auto",
            validation_ratio=0.1,
            train_seed_nodes=None,
            valid_seed_nodes=None,
            temporal_sampling=False,
            nodeset_timestamp_features={},
            edgeset_timestamp_features={},
            num_valid_steps=10,
            cache_valid_dataset=True,
            cache_normalized_features=False,
            cache_normalized_features_device="host",
            sampling_plan=None,
            padding_margin=0.1,
            text_embedder="nnlm-en-dim128",
            keep_raw_features=set(),
        )
    )
    assert valid_ds_full is not None
    assert valid_ds_full.seed_node_idxs is not None
    self.assertFalse(
        np.array_equal(valid_ds_full.seed_node_idxs, np.arange(80))
    )
    self.assertCountEqual(
        valid_ds_full.seed_node_idxs.tolist(), list(range(80))
    )

  def test_negative_label_rejected_in_valid_split_but_ignored_on_test_nodes(
      self,
  ):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )
    # Negative label on held-out test nodes [50..59] must not block training.
    graph_test_neg = copy.deepcopy(graph)
    graph_test_neg.node_sets["N1"].features["label"][55] = -1
    model = node_prediction_lib.train_node_model(
        graph=graph_test_neg,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        train_seed_nodes=list(range(40)),
        valid_seed_nodes=list(range(40, 50)),
        num_train_steps=1,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    self.assertEqual(
        model.predict(graph_test_neg, [55], verbose=0).shape, (1, 2)
    )

    # Negative label in validation seed nodes [40..49] must be rejected.
    graph_valid_neg = copy.deepcopy(graph)
    graph_valid_neg.node_sets["N1"].features["label"][45] = -1
    with self.assertRaisesRegex(ValueError, "non-negative"):
      node_prediction_lib.train_node_model(
          graph=graph_valid_neg,
          schema=schema,
          target_nodeset="N1",
          target_column="label",
          train_seed_nodes=list(range(40)),
          valid_seed_nodes=list(range(40, 50)),
          num_train_steps=1,
          batch_size=4,
          num_sampling_hops=1,
          sampling_width=3,
          num_layers=1,
          node_embedding_dim=8,
          evaluate_final_model=False,
          verbose=0,
          fast_compile=True,
      )

  def test_legacy_model_data_json_without_jumping_knowledge(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=1,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    raw = json.loads(
        dataclasses.replace(model.data(), model_params=None).to_json()  # pyrefly: ignore[missing-attribute]
    )
    raw["core_model_config"].pop("jumping_knowledge", None)
    raw["core_model_config"]["embbed_graph"].pop("include_node_degrees", None)
    raw["core_model_config"]["embbed_graph"]["feature_embedder"].pop(
        "normalize_embeddings", None
    )
    restored = node_prediction_model.ModelData.from_json(json.dumps(raw))  # pyrefly: ignore[missing-attribute]
    self.assertFalse(restored.core_model_config.jumping_knowledge)
    self.assertFalse(
        restored.core_model_config.embbed_graph.include_node_degrees
    )
    self.assertFalse(
        restored.core_model_config.embbed_graph.feature_embedder.normalize_embeddings
    )

  def test_pbld_default_disabled_save_load_and_legacy_json(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )

    def train(**kwargs):
      return node_prediction_lib.train_node_model(
          graph=graph,
          schema=schema,
          target_nodeset="N1",
          target_column="label",
          num_train_steps=2,
          batch_size=4,
          # No neighbor sampling, so that the predictions are deterministic.
          num_sampling_hops=0,
          num_layers=0,
          node_embedding_dim=8,
          evaluate_final_model=False,
          verbose=0,
          fast_compile=True,
          **kwargs,
      )

    model = train()
    self.assertTrue(model.data().hparams.pbld)
    architecture = model.data().core_model_config.architecture()
    self.assertIn(
        "pbld=(freq=16, dim=8, scale=0.5, act=silu, max=512)", architecture
    )
    predictions = model.predict(graph, [0, 1, 2, 3], verbose=0)

    no_pbld_model = train(pbld=False)
    self.assertFalse(no_pbld_model.data().hparams.pbld)
    self.assertIsNone(
        no_pbld_model.data().core_model_config.embbed_graph.feature_embedder.pbld
    )
    self.assertIn(
        "pbld", str(jax.tree_util.tree_structure(model.data().model_params))
    )
    self.assertNotIn(
        "pbld",
        str(jax.tree_util.tree_structure(no_pbld_model.data().model_params)),
    )

    save_dir = self.create_tempdir().full_path
    model.save(save_dir)
    loaded_model = common_lib.load_model(save_dir)
    assert isinstance(loaded_model, node_prediction_model.NodePredictionModel)
    np.testing.assert_allclose(
        loaded_model.predict(graph, [0, 1, 2, 3], verbose=0),
        predictions,
        rtol=1e-5,
        atol=1e-5,
    )

    # A model saved before PBLD existed has no pbld field.
    raw = json.loads(
        dataclasses.replace(model.data(), model_params=None).to_json()  # pyrefly: ignore[missing-attribute]
    )
    del raw["hparams"]["pbld"]
    del raw["core_model_config"]["embbed_graph"]["feature_embedder"]["pbld"]
    restored = node_prediction_model.ModelData.from_json(json.dumps(raw))  # pyrefly: ignore[missing-attribute]
    self.assertFalse(restored.hparams.pbld)
    self.assertIsNone(
        restored.core_model_config.embbed_graph.feature_embedder.pbld
    )

  def test_experimental_preprocess_train_graph(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )
    called_count = 0

    def preprocess_train_graph(sample):
      nonlocal called_count
      called_count += 1
      # Mutate graph structure (drop all edges) on individual samples before
      # merging and padding.
      empty_edges = {
          name: in_memory_graph_lib.InMemoryEdgeSet(
              adjacency=es.adjacency[:, :0],
              features={k: v[:0] for k, v in es.features.items()},
          )
          for name, es in sample.edge_sets.items()
      }
      return in_memory_graph_lib.InMemoryGraph(
          node_sets=sample.node_sets,
          edge_sets=empty_edges,
          timestamp=sample.timestamp,
      )

    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=2,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=1,
        node_embedding_dim=8,
        cache_normalized_features=True,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
        experimental=node_prediction_lib.ExperimentalTrainNodeModel(
            preprocess_train_graph=preprocess_train_graph,
        ),
    )
    self.assertIsNotNone(model)
    self.assertGreater(called_count, 0)

  def test_deprecated_experimental_preprocess_core_model_config(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=20, random_seed=0
    )
    called = False

    def hook(config):
      nonlocal called
      called = True
      return config

    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=1,
        batch_size=4,
        num_sampling_hops=1,
        sampling_width=3,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
        experimental_preprocess_core_model_config=hook,
    )
    self.assertIsNotNone(model)
    self.assertTrue(called)

    with self.assertRaisesRegex(
        ValueError, "experimental_preprocess_core_model_config"
    ):
      node_prediction_lib.train_node_model(
          graph=graph,
          schema=schema,
          target_nodeset="N1",
          target_column="label",
          num_train_steps=1,
          batch_size=4,
          evaluate_final_model=False,
          verbose=0,
          fast_compile=True,
          experimental_preprocess_core_model_config=hook,
          experimental=node_prediction_lib.ExperimentalTrainNodeModel(
              preprocess_core_model_config=hook,
          ),
      )

  def test_edge_features_train_predict_evaluate_and_export(self):
    rng = np.random.default_rng(0)
    num_nodes = 120
    labels = (np.arange(num_nodes) % 2).astype(np.int64)
    # Node features are noise; only the edge features determine the label.
    edge_signal = np.where(labels == 1, 1.0, -1.0).astype(np.float32)
    edge_kind = labels.astype(np.int64)
    schema = schema_lib.GraphSchema(
        node_sets={
            "N": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "label": schema_util.int64_categorical(
                        num_categorical_values=2
                    ),
                }
            ),
        },
        edge_sets={
            "E": schema_lib.EdgeSchema(
                source="N",
                target="N",
                features={
                    "signal": schema_util.float32_numerical(shape=()),
                    "kind": schema_util.int64_categorical(
                        num_categorical_values=2
                    ),
                },
            ),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "N": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_nodes,
                features={
                    "f": rng.normal(size=num_nodes).astype(np.float32),
                    "label": labels,
                },
            ),
        },
        edge_sets={
            "E": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.stack([
                    np.arange(num_nodes, dtype=np.int64),
                    (np.arange(num_nodes, dtype=np.int64) + 1) % num_nodes,
                ]),
                features={"signal": edge_signal, "kind": edge_kind},
            ),
        },
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N",
        target_column="label",
        num_train_steps=80,
        valid_every_n_steps=40,
        batch_size=16,
        num_sampling_hops=1,
        sampling_width=4,
        num_layers=1,
        node_embedding_dim=16,
        dropout=0.0,
        evaluate_final_model=True,
        verbose=0,
        padding_margin=_NO_SKIP_PADDING_MARGIN,
        fast_compile=True,
    )
    evaluation = model.evaluate(graph, verbose=0)
    assert evaluation.accuracy is not None
    self.assertGreater(evaluation.accuracy, 0.9)

    # Evaluate on pre-sampled TF-GNN samples written and read back.
    sampler = in_memory_sampler_lib.create_sampler(
        graph=graph,
        plan=_sampling_plan(model),
        schema=schema,
        batch_size=8,
        debug_sampling=True,
    )
    samples = sampler.sample(list(range(16)))
    sample_path = os.path.join(
        self.create_tempdir("tfgnn_samples").full_path, "samples.tfrecord"
    )
    tf_graph_sample_lib.write_tfgnn_graphs(
        (s for s in samples), sample_path, schema=schema
    )
    loaded_samples = tf_graph_sample_lib.read_tfgnn_graphs(sample_path, schema)
    sample_eval = model.evaluate_generator(iter(loaded_samples), verbose=0)
    assert sample_eval.accuracy is not None
    self.assertGreater(sample_eval.accuracy, 0.85)

    # Cached (num_seeds > batch_size) and uncached predict paths match.
    preds_cached = model.predict(graph, list(range(20)), verbose=0)
    preds_uncached = model.predict(graph, [0, 1, 2], verbose=0)
    np.testing.assert_allclose(preds_cached[:3], preds_uncached, atol=1e-5)

    # Describe HTML includes edge features without crashing.
    self.assertIn("signal", model.describe().html())

    # Export in all three SavedModel input formats and match JAX predictions.
    sample = samples[0]
    expected_pred = model.predict(sample, [0], verbose=0)
    serving_schema = node_prediction_model.schema_to_input_feature_schema(
        schema, model.data().task
    )
    serving_sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "N": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=sample.node_sets["N"].num_nodes,
                features={"f": sample.node_sets["N"].features["f"]},
            )
        },
        edge_sets=sample.edge_sets,
    )

    tf_graph_dir = self.create_tempdir("export_tf_graph").full_path
    model.to_tensorflow_saved_model(
        tf_graph_dir, input_format=common_lib.TFFunctionInputFormat.TF_GRAPH
    )
    loaded_tf_graph = tf.saved_model.load(tf_graph_dir)
    tf_pred = loaded_tf_graph(
        graph=tf_io.graph_to_tf_graph(sample, schema=schema),
        seed_node_idxs=tf.constant([0], dtype=tf.int32),
    ).numpy()
    np.testing.assert_allclose(tf_pred, expected_pred, atol=1e-5)

    tf_dict_dir = self.create_tempdir("export_tf_dict").full_path
    model.to_tensorflow_saved_model(
        tf_dict_dir, input_format=common_lib.TFFunctionInputFormat.TF_GRAPH_DICT
    )
    loaded_tf_dict = tf.saved_model.load(tf_dict_dir)
    tf_dict = tf_io.tf_graph_to_tf_graph_dict(
        tf_io.graph_to_tf_graph(serving_sample, schema=serving_schema)
    )
    sig_dict = loaded_tf_dict.signatures["serving_default"]
    dict_kwargs = {k.lower(): v for k, v in tf_dict.items()}
    dict_kwargs["seed_node_idxs"] = tf.constant([0], dtype=tf.int32)
    dict_pred = sig_dict(**dict_kwargs)["predictions"].numpy()
    np.testing.assert_allclose(dict_pred, expected_pred, atol=1e-5)

    tfgnn_dir = self.create_tempdir("export_tfgnn").full_path
    model.to_tensorflow_saved_model(
        tfgnn_dir,
        input_format=common_lib.TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS,
    )
    loaded_tfgnn = tf.saved_model.load(tfgnn_dir)
    example_bytes = tf_graph_sample_lib.graph_to_tfgnn_graph(
        serving_sample, serving_schema
    ).SerializeToString()
    tfgnn_pred = loaded_tfgnn.signatures["serving_default"](
        examples=tf.constant([example_bytes])
    )["predictions"].numpy()
    np.testing.assert_allclose(tfgnn_pred, expected_pred, atol=1e-5)

  def test_saved_model_without_edge_features_predicts_same_with_edge_features(
      self,
  ):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=40, num_n2_nodes=20, random_seed=1
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        target_column="label",
        num_train_steps=5,
        batch_size=8,
        num_sampling_hops=1,
        sampling_width=100,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    save_dir = self.create_tempdir("legacy_model").full_path
    model.save(save_dir)
    restored = common_lib.load_model(save_dir)
    assert isinstance(restored, node_prediction_lib.NodePredictionModel)
    param_keys = [
        "/".join(str(k) for k in path)
        for path, _ in jax.tree_util.tree_leaves_with_path(
            model.data().model_params
        )
    ]
    for key in param_keys:
      self.assertNotIn("pre_mlp_edge_", key)
    expected = model.predict(graph, [0, 1, 2], verbose=0)

    # Add an edge feature to the graph (as if it had edge features ignored
    # before this change); the restored model still predicts the exact same
    # values.
    edgeset = graph.edge_sets["N1_to_N2"]
    graph_with_edge_features = in_memory_graph_lib.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            **graph.edge_sets,
            "N1_to_N2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=edgeset.adjacency,
                features={"w": np.ones(edgeset.num_edges(), dtype=np.float32)},
            ),
        },
    )
    actual = restored.predict(graph_with_edge_features, [0, 1, 2], verbose=0)
    np.testing.assert_allclose(actual, expected, atol=1e-5)

  def test_temporal_edge_creation_time_train_predict_and_save_load(self):
    rng = np.random.default_rng(19)
    num_nodes = 40
    labels = rng.integers(0, 2, size=num_nodes, dtype=np.int32)
    node_timestamps = np.linspace(200, 400, num_nodes, dtype=np.int64)
    edge_timestamps = np.linspace(100, 190, num_nodes, dtype=np.int64)
    schema = schema_lib.GraphSchema(
        node_sets={
            "N": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "ts": schema_util.creation_time(),
                    "label": schema_util.int32_categorical(
                        num_categorical_values=2
                    ),
                }
            ),
        },
        edge_sets={
            "E": schema_lib.EdgeSchema(
                source="N",
                target="N",
                features={
                    "w": schema_util.float32_numerical(shape=()),
                    "ts": schema_util.creation_time(),
                },
            ),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "N": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_nodes,
                features={
                    "f": rng.normal(size=num_nodes).astype(np.float32),
                    "ts": node_timestamps,
                    "label": labels,
                },
            ),
        },
        edge_sets={
            "E": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.stack([
                    np.arange(num_nodes, dtype=np.int64),
                    (np.arange(num_nodes, dtype=np.int64) + 1) % num_nodes,
                ]),
                features={
                    "w": rng.normal(size=num_nodes).astype(np.float32),
                    "ts": edge_timestamps,
                },
            ),
        },
    )
    model = node_prediction_lib.train_node_model(
        graph=graph,
        schema=schema,
        target_nodeset="N",
        target_column="label",
        time_aware=True,
        num_train_steps=4,
        batch_size=8,
        num_sampling_hops=1,
        sampling_width=4,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        verbose=0,
        fast_compile=True,
    )
    normalized_edge_features = (
        model._get_live().normalized_schema.edge_sets["E"].features
    )
    self.assertIn("ts_seed_delta_SINUSOID", normalized_edge_features)
    self.assertIn("w_SOFT_QUANTILE", normalized_edge_features)

    expected = model.predict(graph, [0, 1, 2], verbose=0)
    self.assertEqual(expected.shape, (3, 2))
    self.assertTrue(np.all(np.isfinite(expected)))

    save_dir = self.create_tempdir("temporal_edge_model").full_path
    model.save(save_dir)
    restored = common_lib.load_model(save_dir)
    assert isinstance(restored, node_prediction_lib.NodePredictionModel)
    np.testing.assert_allclose(
        restored.predict(graph, [0, 1, 2], verbose=0), expected, atol=1e-5
    )

    with self.assertRaisesRegex(ValueError, "seed_timestamps"):
      model.to_tensorflow_function()

if __name__ == "__main__":
  absltest.main()

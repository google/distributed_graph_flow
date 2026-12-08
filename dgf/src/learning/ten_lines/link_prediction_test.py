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

"""Tests for edge prediction."""

import copy
import dataclasses
import os
import tempfile
from typing import Literal
import unittest.mock
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import tf as tf_io
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.ten_lines import common as common_lib
from dgf.src.learning.ten_lines import evaluation
from dgf.src.learning.ten_lines import inference
from dgf.src.learning.ten_lines import link_prediction_dataset
from dgf.src.learning.ten_lines import link_prediction_model
from dgf.src.learning.ten_lines import link_prediction_train
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.transform import normalize_text_test_util
from dgf.src.util import filesystem as fs
from dgf.src.util import test_util
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import tensorflow as tf

# Arguments to speed up the train method. Model quality will be poor,
# but training and model inference will run completely.
RAPID_TRAINING_KWARGS = {
    "num_train_steps": 20,
    "valid_every_n_steps": 10,
    "batch_size": 2,
    "sampling_width": 3,
    "num_sampling_hops": 1,
    "max_training_time_seconds": 10,
    "node_embedding_dim": 8,
    "learning_rate": 0.1,
    "num_layers": 2,
}

# Important message for humans and agents
# =======================================
# If runing the unit test repeaterely during development, set TEST_LOCAL_CACHE
# to a local path "/tmp/gf/link_model_cache" and run the test locally (e.g.
# blaze test -c opt --test_strategy=local) for faster iteration: The expensive
# part of the test is the model training which will be cached between test
# calls. Before submitting, set back TEST_LOCAL_CACHE to None.
TEST_LOCAL_CACHE = None


def gen_toy_graph(
    num_nodes_a: int = 500,
    num_nodes_b: int = 500,
    num_categorical_values: int = 200,
    random_seed: int = 42,
    has_timestamp_feature: bool = False,
) -> tuple[in_memory_graph_lib.InMemoryGraph, schema_lib.GraphSchema]:
  """Generates a toy dataset for link prediction testing.

  The graph contains two node sets, "A" and "B", and one edge set, "A_to_B".
  Nodes have a numerical feature "f1" and a categorical feature "f2".

  The dataset follows the following edge pattern:
    Nodes A and B can only be connected if:
    1. Their numerical feature "f1" have the same sign.
    2. Their categorical feature "f2" have the exact same value.

  Args:
    num_nodes_a: Number of nodes in node set "A".
    num_nodes_b: Number of nodes in node set "B".
    num_categorical_values: Number of categories for feature "f2".
    random_seed: Seed for reproducibility of features and edge selection.
    has_timestamp_feature: If True, adds timestamp features to nodes and edges.

  Returns:
    A tuple containing the generated InMemoryGraph and its GraphSchema.
  """

  rng = np.random.default_rng(random_seed)

  node_a_features_schema = {
      "#id": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.BYTES,
          semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
      ),
      "f1": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
      ),
      "f2": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_32,
          semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          num_categorical_values=num_categorical_values,
      ),
  }
  node_b_features_schema = {
      "#id": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.BYTES,
          semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
      ),
      "f1": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.FLOAT_32,
          semantic=schema_lib.FeatureSemantic.EMBEDDING,
      ),
      "f2": schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_32,
          semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          num_categorical_values=num_categorical_values,
      ),
  }
  edge_features_schema = {}
  if has_timestamp_feature:
    node_a_features_schema["timestamp"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.INTEGER_64,
        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
        is_creation_time=True,
    )
    node_b_features_schema["timestamp"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.INTEGER_64,
        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
        is_creation_time=True,
    )
    edge_features_schema["timestamp"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.INTEGER_64,
        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
        is_creation_time=True,
    )

  schema = schema_lib.GraphSchema(
      node_sets={
          "A": schema_lib.NodeSchema(features=node_a_features_schema),
          "B": schema_lib.NodeSchema(features=node_b_features_schema),
      },
      edge_sets={
          "A_to_B": schema_lib.EdgeSchema(
              source="A",
              target="B",
              features=edge_features_schema,
          ),
      },
  )

  # Features: randomly sampled in [-1, 1]
  f1_a = rng.uniform(-1.0, 1.0, size=num_nodes_a).astype(np.float32)
  f1_b = rng.uniform(-1.0, 1.0, size=num_nodes_b).astype(np.float32)

  # Categorical feature f2: randomly sampled
  f2_a = rng.integers(0, num_categorical_values, size=num_nodes_a).astype(
      np.int32
  )
  f2_b = rng.integers(0, num_categorical_values, size=num_nodes_b).astype(
      np.int32
  )

  # Edges: connect if same sign of 'f1' AND same value of 'f2'
  src_idxs = []
  tgt_idxs = []
  for i in range(num_nodes_a):
    for j in range(num_nodes_b):
      if (f1_a[i] * f1_b[j] > 0) and (f2_a[i] == f2_b[j]):
        src_idxs.append(i)
        tgt_idxs.append(j)

  src_idxs = np.array(src_idxs, dtype=np.int64)
  tgt_idxs = np.array(tgt_idxs, dtype=np.int64)

  # Select a subset of edges
  all_edge_idxs = np.arange(len(src_idxs))
  rng.shuffle(all_edge_idxs)
  num_edges_to_select = min(1000, len(src_idxs))
  selected_edge_idxs = all_edge_idxs[:num_edges_to_select]
  src_idxs = src_idxs[selected_edge_idxs]
  tgt_idxs = tgt_idxs[selected_edge_idxs]

  # Compute and print edge statistics for node A
  degrees = np.bincount(src_idxs, minlength=num_nodes_a)
  logging.info(
      "Node A edge stats: min=%d, max=%d, median=%.1f, mean=%.1f",
      np.min(degrees),
      np.max(degrees),
      np.median(degrees),
      np.mean(degrees),
  )

  node_a_features = {
      "f1": f1_a,
      "f2": f2_a,
      "#id": np.array([f"A_{i}".encode() for i in range(num_nodes_a)]),
  }
  node_b_features = {
      "f1": f1_b,
      "f2": f2_b,
      "#id": np.array([f"B_{i}".encode() for i in range(num_nodes_b)]),
  }
  edge_features = {}
  if has_timestamp_feature:
    node_a_features["timestamp"] = rng.integers(
        0, 1000, size=num_nodes_a, dtype=np.int64
    )
    node_b_features["timestamp"] = rng.integers(
        0, 1000, size=num_nodes_b, dtype=np.int64
    )
    edge_features["timestamp"] = rng.integers(
        0, 1000, size=len(src_idxs), dtype=np.int64
    )

  graph = in_memory_graph_lib.InMemoryGraph(
      node_sets={
          "A": in_memory_graph_lib.InMemoryNodeSet(
              features=node_a_features,
              num_nodes=num_nodes_a,
          ),
          "B": in_memory_graph_lib.InMemoryNodeSet(
              features=node_b_features,
              num_nodes=num_nodes_b,
          ),
      },
      edge_sets={
          "A_to_B": in_memory_graph_lib.InMemoryEdgeSet(
              adjacency=np.stack([src_idxs, tgt_idxs], axis=0),
              features=edge_features,
          ),
      },
  )
  return graph, schema


def _model_inputs(tf_sample) -> dict[str, tf.Tensor]:
  """Gets the TF graph dict of a graph sample without the non model inputs."""
  return {
      key: value
      for key, value in tf_io.tf_graph_to_tf_graph_dict(tf_sample).items()
      if not key.endswith("#id")
  }


def gen_predictible_model_graph():
  schema = schema_lib.GraphSchema(
      node_sets={
          "A": schema_lib.NodeSchema(
              features={
                  "#id": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_32,
                      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                  ),
                  "f": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.EMBEDDING,
                  ),
              }
          ),
          "B": schema_lib.NodeSchema(
              features={
                  "#id": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_32,
                      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                  ),
                  "f": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32,
                      semantic=schema_lib.FeatureSemantic.EMBEDDING,
                  ),
              }
          ),
      },
      edge_sets={
          "A_to_B": schema_lib.EdgeSchema(
              source="A",
              target="B",
              features={},
          ),
      },
  )

  graph = in_memory_graph_lib.InMemoryGraph(
      node_sets={
          "A": in_memory_graph_lib.InMemoryNodeSet(
              features={
                  "#id": np.array(
                      [
                          0,
                          1,
                          2,
                      ],
                      dtype=np.int32,
                  ),
                  "f": np.array([1, -1, 2], dtype=np.float32),
              },
              num_nodes=3,
          ),
          "B": in_memory_graph_lib.InMemoryNodeSet(
              features={
                  "#id": np.array([0, 1, 2], dtype=np.int32),
                  "f": np.array([1, -1, 2], dtype=np.float32),
              },
              num_nodes=3,
          ),
      },
      edge_sets={
          "A_to_B": in_memory_graph_lib.InMemoryEdgeSet(
              adjacency=np.array([[0, 1, 2, 0], [0, 1, 2, 1]])
          ),
      },
  )
  return graph, schema


class LinkPredictionToyTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = gen_toy_graph()

    def train_model() -> link_prediction_train.LinkPredictionModel:
      # Train model (more steps to learn the pattern)
      return link_prediction_train.train_link_model(
          graph=cls.graph,
          schema=cls.schema,
          target_edgeset="A_to_B",
          # diagnostic_dir="/tmp/gf", # Uncomment to see diagnostics
          **RAPID_TRAINING_KWARGS,
      )

    if TEST_LOCAL_CACHE is None:
      cls.model = train_model()
    else:
      if fs.exists(TEST_LOCAL_CACHE):
        model = common_lib.load_model(TEST_LOCAL_CACHE)
        assert isinstance(model, link_prediction_train.LinkPredictionModel)
        cls.model = model
      else:
        cls.model = train_model()
        cls.model.save(TEST_LOCAL_CACHE)

  def test_interleave_positives_and_negatives(self):
    pos_src = np.array([1, 2])
    pos_trg = np.array([10, 20])
    neg_trg = np.array([[11, 12], [21, 22]])
    full_src, full_trg = (
        link_prediction_model._interleave_positives_and_negatives(
            pos_src, pos_trg, neg_trg
        )
    )

    expected_full_src = np.array([1, 1, 1, 2, 2, 2])
    expected_full_trg = np.array([10, 11, 12, 20, 21, 22])

    test_util.assert_are_equal(self, full_src, expected_full_src)
    test_util.assert_are_equal(self, full_trg, expected_full_trg)

  def test_separate_positives_and_negatives(self):
    probs = np.array([10, 11, 12, 20, 21, 22])
    examples_per_seed_edge = 3

    pos_probs, neg_probs = (
        link_prediction_model._separate_positives_and_negatives(
            probs, examples_per_seed_edge
        )
    )

    expected_pos_probs = np.array([10, 20])
    expected_neg_probs = np.array([11, 12, 21, 22])

    test_util.assert_are_equal(self, pos_probs, expected_pos_probs)
    test_util.assert_are_equal(self, neg_probs, expected_neg_probs)

  def test_sum_ranking_metrics(self):
    probs = np.array([0.9, 0.1, 0.2, 0.3, 0.5, 0.4], dtype=np.float32)
    examples_per_seed_edge = 3

    metric_sums = link_prediction_model._sum_ranking_metrics(
        jnp.asarray(probs), examples_per_seed_edge=examples_per_seed_edge
    )

    pos_probs, neg_probs = (
        link_prediction_model._separate_positives_and_negatives(
            probs, examples_per_seed_edge
        )
    )
    expected_metrics = evaluation.compute_ranking_metrics(pos_probs, neg_probs)
    self.assertSetEqual(set(metric_sums), set(expected_metrics))
    for key, expected_value in expected_metrics.items():
      self.assertIsInstance(metric_sums[key], jax.Array)
      self.assertAlmostEqual(
          float(metric_sums[key]), float(expected_value) * 2, places=5
      )

  def test_sum_ranking_metrics_ties(self):
    # The second group has ties between the positive and the negatives.
    probs = np.array(
        [0.9, 0.1, 0.9, 0.3, 0.5, 0.5, 0.5, 0.5], dtype=np.float32
    )
    examples_per_seed_edge = 4

    metric_sums = link_prediction_model._sum_ranking_metrics(
        jnp.asarray(probs), examples_per_seed_edge=examples_per_seed_edge
    )

    pos_probs, neg_probs = (
        link_prediction_model._separate_positives_and_negatives(
            probs, examples_per_seed_edge
        )
    )
    expected_metrics = evaluation.compute_ranking_metrics(pos_probs, neg_probs)
    for key, expected_value in expected_metrics.items():
      self.assertAlmostEqual(
          float(metric_sums[key]), float(expected_value) * 2, places=5
      )

  def test_sum_ranking_metrics_nans(self):
    probs = np.array([0.9, 0.1, 0.2, np.nan, 0.5, 0.4], dtype=np.float32)

    metric_sums = link_prediction_model._sum_ranking_metrics(
        jnp.asarray(probs), examples_per_seed_edge=3
    )

    for value in metric_sums.values():
      self.assertTrue(np.isnan(float(value)))

  @parameterized.named_parameters(
      dict(testcase_name="host", to_host=True, expected_type=np.ndarray),
      dict(testcase_name="device", to_host=False, expected_type=jax.Array),
  )
  def test_predict_batch_array_type(self, to_host: bool, expected_type: type):
    batches = list(
        self.model.predict_batch(
            self.graph,
            source_node_idxs=[0, 1],
            target_node_idxs=[3, 4],
            all_combinations=False,
            verbose=0,
            to_host=to_host,
        )
    )
    self.assertNotEmpty(batches)
    for batch in batches:
      self.assertIsInstance(batch.predictions, expected_type)

  def test_evaluate_with_groups_across_batches(self):
    # The batch sizes are not multiples of the group size (1 + 5 negatives),
    # so the groups are split across batches. The predictions are rounded to
    # create ties.
    num_negative_nodes = 5
    examples_per_seed_edge = 1 + num_negative_nodes
    batch_sizes = [4, 7, 1, 13]
    rng = np.random.default_rng(1)
    all_probs = []

    def fake_predict_batch(graph, source_node_idxs, target_node_idxs, **kwargs):
      del graph, kwargs
      probs = np.round(rng.uniform(size=len(source_node_idxs)), 1).astype(
          np.float32
      )
      all_probs.append(probs)
      begin = 0
      batch_idx = 0
      while begin < len(probs):
        end = min(begin + batch_sizes[batch_idx % len(batch_sizes)], len(probs))
        yield link_prediction_model.BatchPrediction(
            batch_source_node_idxs=np.asarray(source_node_idxs[begin:end]),
            batch_target_node_idxs=np.asarray(target_node_idxs[begin:end]),
            predictions=jnp.asarray(probs[begin:end]),
        )
        begin = end
        batch_idx += 1

    with unittest.mock.patch.object(
        self.model, "predict_batch", side_effect=fake_predict_batch
    ):
      result = self.model.evaluate(
          self.graph,
          num_eval_steps=50,
          num_negative_nodes=num_negative_nodes,
          random_seed=1,
          verbose=0,
      )

    self.assertLen(all_probs, 1)
    pos_probs, neg_probs = (
        link_prediction_model._separate_positives_and_negatives(
            all_probs[0], examples_per_seed_edge
        )
    )
    self.assertLen(pos_probs, 50)
    expected_metrics = evaluation.compute_ranking_metrics(pos_probs, neg_probs)
    expected = evaluation.Evaluation(
        num_examples=50,
        mrr=float(expected_metrics["mrr"]),
        auc=float(expected_metrics["auc"]),
        hit_at={
            1: float(expected_metrics["hit_at_1"]),
            5: float(expected_metrics["hit_at_5"]),
        },
    )
    test_util.assert_are_equal(self, result, expected, abs_tol=1e-5)

  def test_model(self):
    self.assertEqual(self.model.data().task.target_edgeset, "A_to_B")

    self.assertAlmostEqual(  # pyrefly: ignore[no-matching-overload]
        self.model.data().training_stats.num_train_seed_edges, 500, delta=100
    )
    self.assertAlmostEqual(  # pyrefly: ignore[no-matching-overload]
        self.model.data().training_stats.num_valid_seed_edges, 50, delta=10
    )

  def test_describe(self):
    text_description = repr(self.model.describe())
    html_description = self.model.describe()._repr_html_()  # pylint: disable=attribute-error
    logging.info("Text description:\n%s", text_description)

    for expected in [
        "Objective",
        "Training",
        "Schema",
        "Feature statistics",
        "Padding",
    ]:
      self.assertIn(expected, html_description)

    self.assertIsNotNone(self.model.metadata.captured_logs)
    self.assertIsInstance(self.model.metadata.captured_logs, list)

  def test_save_and_load(self):
    # Save and restore the model
    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.save(tmpdir)
      restored_model = link_prediction_train.common.load_model(tmpdir)

    # Check the model class
    assert isinstance(restored_model, link_prediction_train.LinkPredictionModel)

    # Check the model data
    test_util.assert_are_equal(self, self.model.data(), restored_model.data())

    predict_kwards = {
        "graph": self.graph,
        "source_node_idxs": [0, 1],
        "target_node_idxs": [0, 1],
        "all_combinations": False,
    }

    # Check the predictions
    predictions = self.model.predict(**predict_kwards)
    restored_predictions = restored_model.predict(**predict_kwards)
    test_util.assert_are_equal(
        self, predictions, restored_predictions, abs_tol=0.00001
    )

  def test_predict_pairs(self):
    probs = self.model.predict(
        self.graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[0, 1],
        all_combinations=False,
    )
    self.assertEqual(probs.shape, (2,))
    self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))

  def test_predict_combinations(self):
    probs_comb = self.model.predict(
        self.graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[0, 1],
        all_combinations=True,
    )
    self.assertEqual(probs_comb.shape, (2, 2))
    self.assertTrue(np.all(probs_comb >= 0.0) and np.all(probs_comb <= 1.0))

  def test_predict_one_to_many(self):
    probs_one_to_many = self.model.predict(
        self.graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[0, 1, 2, 3],
        all_combinations=False,
    )
    self.assertEqual(probs_one_to_many.shape, (4,))

  def test_predict_bad_pairs(self):
    with self.assertRaisesRegex(ValueError, "must be divisible by"):
      _ = self.model.predict(
          self.graph,
          source_node_idxs=[0, 1],
          target_node_idxs=[0, 1, 2],
          all_combinations=False,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="not_divisible",
          source_node_idxs=[0, 1],
          target_node_idxs=[0, 1, 2],
          expected_error="must be divisible by",
      ),
      dict(
          testcase_name="empty_sources",
          source_node_idxs=[],
          target_node_idxs=[0],
          expected_error="must both be empty",
      ),
      dict(
          testcase_name="empty_targets",
          source_node_idxs=[0, 1],
          target_node_idxs=[],
          expected_error="must both be empty",
      ),
  )
  def test_predict_batch_bad_pairs(
      self,
      source_node_idxs: list[int],
      target_node_idxs: list[int],
      expected_error: str,
  ):
    with self.assertRaisesRegex(ValueError, expected_error):
      next(
          self.model.predict_batch(
              self.graph,
              source_node_idxs=source_node_idxs,
              target_node_idxs=target_node_idxs,
              all_combinations=False,
              verbose=0,
          )
      )

  def test_predict_mask_edge(self):
    # Find an existing edge
    edge_set = self.graph.edge_sets["A_to_B"]
    src = edge_set.adjacency[0][0]
    trg = edge_set.adjacency[1][0]

    # Prediction with default predict (masks edge)
    prob_masked = self.model.predict(
        self.graph,
        source_node_idxs=[src],
        target_node_idxs=[trg],
        all_combinations=False,
    )

    # Remove the first edge
    new_adjacency = edge_set.adjacency[:, 1:]
    new_edge_set = dataclasses.replace(edge_set, adjacency=new_adjacency)
    new_graph = dataclasses.replace(
        self.graph, edge_sets={"A_to_B": new_edge_set}
    )

    # Prediction on new graph (edge doesn't exist)
    prob_not_exists = self.model.predict(
        new_graph,
        source_node_idxs=[src],
        target_node_idxs=[trg],
        all_combinations=False,
    )

    # They should be equal because predict masks the edge if it exists.
    self.assertAlmostEqual(prob_masked[0], prob_not_exists[0], delta=1e-5)

  def test_predict_multi_batches(self):
    """Make sure predict can split large queries into batches."""

    # Should be split into ~4 batches.
    probs = self.model.predict(
        self.graph,
        source_node_idxs=[0, 1, 3, 4] * self.model.data().hparams.batch_size,
        target_node_idxs=[0, 1, 3, 4] * self.model.data().hparams.batch_size,
        all_combinations=False,
    )
    self.assertEqual(probs.shape, (4 * self.model.data().hparams.batch_size,))
    self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))

  def test_predict_predict_batch(self):

    # Should be split into ~4 batches.
    num_batches = 0
    for _ in self.model.predict_batch(
        self.graph,
        source_node_idxs=[0, 1, 3, 4] * self.model.data().hparams.batch_size,
        target_node_idxs=[0, 1, 3, 4] * self.model.data().hparams.batch_size,
        all_combinations=False,
    ):
      num_batches += 1

    self.assertEqual(num_batches, 4)

  def test_predict_batch_insufficient_padding(self):
    """Tests that predict_batch splits batches on insufficient padding."""
    data = self.model.data()
    schema = data.schema
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=data.source_sampling_plan,
        schema=schema,
        batch_size=2,
    )
    samples = []
    for _ in range(16):
      samples.extend(sampler.sample(np.array([0, 1], dtype=np.int64)))

    tight_node_sets = {}
    for nodeset_name in schema.node_sets:
      max_num_nodes = max(
          (sample.node_sets[nodeset_name].num_nodes or 0) for sample in samples
      )
      tight_node_sets[nodeset_name] = padding_data_lib.NodeSetPadding(
          num_nodes=max_num_nodes + 1
      )
    tight_edge_sets = {}
    for edgeset_name in schema.edge_sets:
      max_num_edges = max(
          sample.edge_sets[edgeset_name].num_edges() for sample in samples
      )
      tight_edge_sets[edgeset_name] = padding_data_lib.EdgeSetPadding(
          num_edges=max_num_edges + 1
      )

    tight_padding = padding_data_lib.Padding(
        node_sets=tight_node_sets, edge_sets=tight_edge_sets
    )
    # Confirm that the tight padding genuinely overflows a 2-seed batch.
    tight_sampler = sampler.with_padding(tight_padding)
    with self.assertRaises(ValueError):
      list(
          tight_sampler.sample_merged_sub_batches(
              np.array([0, 1], dtype=np.int64),
              skip_overflow_padding_error=False,
              split_overflow_padding_error=False,
          )
      )

    tight_model = link_prediction_model.LinkPredictionModel(
        dataclasses.replace(data, positive_source_padding=tight_padding)
    )
    probs = tight_model.predict(
        self.graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[0, 1],
        all_combinations=False,
        verbose=0,
    )
    self.assertEqual(probs.shape, (2,))
    self.assertTrue(np.all(np.isfinite(probs)))

  def test_predict_embedding(self):
    emb_src = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="source"
    )
    emb_trg = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="target"
    )

    self.assertEqual(
        emb_src.shape, (2, self.model.data().hparams.node_embedding_dim)
    )
    self.assertEqual(
        emb_trg.shape, (2, self.model.data().hparams.node_embedding_dim)
    )

  def test_architecture(self):
    test_util.assert_golden_string(
        self,
        self.model.data().core_model_config.architecture(),
        "link_prediction_architecture.txt",
    )

  @parameterized.parameters(
      {"encoder": "source", "input_format": "TF_GRAPH"},
      {"encoder": "source", "input_format": "TF_GRAPH_DICT"},
      {"encoder": "target", "input_format": "TF_GRAPH"},
      {"encoder": "target", "input_format": "TF_GRAPH_DICT"},
      {"encoder": "both", "input_format": "TF_GRAPH"},
      {"encoder": "both", "input_format": "TF_GRAPH_DICT"},
  )
  def test_to_tensorflow_function(
      self,
      encoder: Literal["source", "target", "both"],
      input_format: str,
  ):
    consume_tf_graph_dict = input_format == "TF_GRAPH_DICT"
    model = self.model
    graph = self.graph
    schema = model.data().schema

    # Ensure 0 and 1 are not connected to avoid masking issues in test
    edge_set = graph.edge_sets["A_to_B"]
    is_connected = np.any(
        (edge_set.adjacency[0] == 0) & (edge_set.adjacency[1] == 1)
    )
    self.assertFalse(
        is_connected, "Nodes 0 and 1 are connected, choose other nodes for test"
    )

    source_sampler = in_memory_sampler_lib.create_sampler(
        plan=model.data().source_sampling_plan,
        graph=graph,
        schema=schema,
        batch_size=5,
    )
    target_sampler = in_memory_sampler_lib.create_sampler(
        plan=model.data().target_sampling_plan,
        graph=graph,
        schema=schema,
        batch_size=5,
    )

    source_sample = source_sampler.sample(0)
    target_sample = target_sampler.sample(1)

    tf_source_sample = tf_io.graph_to_tf_graph(source_sample, schema=schema)
    tf_target_sample = tf_io.graph_to_tf_graph(target_sample, schema=schema)

    tf_predict_fn = model.to_tensorflow_function(
        encoder=encoder, input_format=input_format
    )

    if encoder == "source":
      if consume_tf_graph_dict:
        kwargs = {
            **_model_inputs(tf_source_sample),
            "seed_node_idxs": tf.constant([0]),
        }
      else:
        kwargs = {"graph": tf_source_sample, "seed_node_idxs": tf.constant([0])}

      prediction = tf_predict_fn(**kwargs)
      expected_prediction = model.predict_embedding(
          source_sample, [0], encoder="source"
      )
      np.testing.assert_allclose(
          prediction.numpy(), expected_prediction, atol=1e-5
      )

    elif encoder == "target":
      if consume_tf_graph_dict:
        kwargs = {
            **_model_inputs(tf_target_sample),
            "seed_node_idxs": tf.constant([0]),
        }
      else:
        kwargs = {"graph": tf_target_sample, "seed_node_idxs": tf.constant([0])}

      prediction = tf_predict_fn(**kwargs)
      expected_prediction = model.predict_embedding(
          target_sample, [0], encoder="target"
      )
      np.testing.assert_allclose(
          prediction.numpy(), expected_prediction, atol=1e-5
      )

    elif encoder == "both":
      if consume_tf_graph_dict:
        kwargs = {}
        for k, v in _model_inputs(tf_source_sample).items():
          kwargs[f"source_{k}"] = v
        for k, v in _model_inputs(tf_target_sample).items():
          kwargs[f"target_{k}"] = v
        kwargs["source_seed_node_idxs"] = tf.constant([0])
        kwargs["target_seed_node_idxs"] = tf.constant([0])
      else:
        kwargs = {
            "source_graph": tf_source_sample,
            "target_graph": tf_target_sample,
            "source_seed_node_idxs": tf.constant([0]),
            "target_seed_node_idxs": tf.constant([0]),
        }

      prediction = tf_predict_fn(**kwargs)
      expected_prediction = model.predict(
          graph, [0], [1], all_combinations=False, verbose=0
      )
      np.testing.assert_allclose(
          prediction.numpy(), expected_prediction, atol=1e-5
      )

    # Test save and load
    with tempfile.TemporaryDirectory() as tmpdir:
      tf.saved_model.save(tf_predict_fn, tmpdir)
      loaded = tf.saved_model.load(tmpdir)
      loaded_prediction = loaded(**kwargs)
      np.testing.assert_allclose(
          loaded_prediction.numpy(), prediction.numpy(), atol=1e-5
      )

      self.assertIn("serving_default", loaded.signatures)
      signature = loaded.signatures["serving_default"]
      input_names = [t.name for t in signature.inputs]

      if consume_tf_graph_dict:
        if encoder in ("source", "target"):
          expected_keys_and_shapes = [
              ("nodes_A_reserved_size", ()),
              ("nodes_A_f1", [None]),
              ("nodes_A_f2", [None]),
              ("nodes_B_reserved_size", ()),
              ("nodes_B_f1", [None]),
              ("nodes_B_f2", [None]),
              ("edges_A__to__B_reserved_adjacency", [2, None]),
          ]
          seed_node_idxs_key = "seed_node_idxs"
        elif encoder == "both":
          single_graph_expected = [
              ("nodes_A_reserved_size", ()),
              ("nodes_A_f1", [None]),
              ("nodes_A_f2", [None]),
              ("nodes_B_reserved_size", ()),
              ("nodes_B_f1", [None]),
              ("nodes_B_f2", [None]),
              ("edges_A__to__B_reserved_adjacency", [2, None]),
          ]
          expected_keys_and_shapes = []
          for key, shape in single_graph_expected:
            expected_keys_and_shapes.append((f"source_{key}", shape))
            expected_keys_and_shapes.append((f"target_{key}", shape))

          # Check source and target seed node idxs
          self.assertTrue(
              any("source_seed_node_idxs" in name for name in input_names),
              "source_seed_node_idxs not found in signature inputs:"
              f" {input_names}",
          )
          self.assertTrue(
              any("target_seed_node_idxs" in name for name in input_names),
              "target_seed_node_idxs not found in signature inputs:"
              f" {input_names}",
          )

          # We also need to check their shapes.
          source_seed_tensor = next(
              t for t in signature.inputs if "source_seed_node_idxs" in t.name
          )
          target_seed_tensor = next(
              t for t in signature.inputs if "target_seed_node_idxs" in t.name
          )
          self.assertEqual(source_seed_tensor.shape.as_list(), [None])
          self.assertEqual(target_seed_tensor.shape.as_list(), [None])

          seed_node_idxs_key = None

        if seed_node_idxs_key:
          self.assertTrue(
              any(seed_node_idxs_key in name for name in input_names),
              f"{seed_node_idxs_key} not found in signature inputs:"
              f" {input_names}",
          )
          seed_tensor = next(
              t for t in signature.inputs if seed_node_idxs_key in t.name
          )
          self.assertEqual(seed_tensor.shape.as_list(), [None])

        for key, expected_shape in expected_keys_and_shapes:
          key_lower = key.lower()
          self.assertTrue(
              any(key_lower in name for name in input_names),
              f"Key {key_lower} not found in signature inputs: {input_names}",
          )

          tensor = next(
              (t for t in signature.inputs if key_lower in t.name), None
          )
          self.assertIsNotNone(tensor, f"Tensor for key {key_lower} not found")
          if expected_shape == ():
            self.assertEqual(tensor.shape, ())
          else:
            self.assertEqual(tensor.shape.as_list(), expected_shape)

  def test_to_tensorflow_function_serialized_tfgnn_graphs_fails(self):
    """A TF GNN Graph Sample only contains one of the two required graphs."""
    with self.assertRaisesRegex(
        ValueError, "not supported by link prediction models"
    ):
      self.model.to_tensorflow_function(
          encoder="both", input_format="SERIALIZED_TFGNN_GRAPHS"
      )

  @parameterized.parameters("source", "both")
  def test_to_tensorflow_saved_model(
      self, encoder: Literal["source", "target", "both"]
  ):
    schema = self.model.data().schema
    source_sample = in_memory_sampler_lib.create_sampler(
        plan=self.model.data().source_sampling_plan,
        graph=self.graph,
        schema=schema,
        batch_size=5,
    ).sample(0)
    target_sample = in_memory_sampler_lib.create_sampler(
        plan=self.model.data().target_sampling_plan,
        graph=self.graph,
        schema=schema,
        batch_size=5,
    ).sample(1)
    source_graph_dict = _model_inputs(
        tf_io.graph_to_tf_graph(source_sample, schema=schema)
    )
    target_graph_dict = _model_inputs(
        tf_io.graph_to_tf_graph(target_sample, schema=schema)
    )
    if encoder == "source":
      kwargs = {**source_graph_dict, "seed_node_idxs": tf.constant([0])}
      expected = self.model.predict_embedding(
          source_sample, [0], encoder="source"
      )
    else:
      kwargs = {f"source_{k}": v for k, v in source_graph_dict.items()}
      kwargs.update({f"target_{k}": v for k, v in target_graph_dict.items()})
      kwargs["source_seed_node_idxs"] = tf.constant([0])
      kwargs["target_seed_node_idxs"] = tf.constant([0])
      expected = self.model.predict(
          self.graph, [0], [1], all_combinations=False, verbose=0
      )

    path = self.create_tempdir().full_path
    self.model.to_tensorflow_saved_model(path, encoder=encoder)
    loaded = tf.saved_model.load(path)

    self.assertEqual(list(loaded.signatures.keys()), ["serving_default"])
    signature = loaded.signatures["serving_default"]
    self.assertEqual(list(signature.structured_outputs), ["predictions"])
    # Note: TensorFlow lowercases the names of the signature inputs.
    predictions = signature(**{k.lower(): v for k, v in kwargs.items()})[
        "predictions"
    ]
    np.testing.assert_allclose(predictions.numpy(), expected, atol=1e-5)

  def test_to_tensorflow_saved_model_serialized_tfgnn_graphs_fails(self):
    with self.assertRaisesRegex(
        ValueError, "not supported by link prediction models"
    ):
      self.model.to_tensorflow_saved_model(
          self.create_tempdir().full_path,
          input_format="SERIALIZED_TFGNN_GRAPHS",
      )


class LinkPredictionToyStandaloneTest(absltest.TestCase):

  @unittest.skip("The test requires graphviz")
  def test_diagnostic_dir(self):
    graph, schema = gen_toy_graph()
    diagnostic_dir = self.create_tempdir().full_path
    _ = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        diagnostic_dir=diagnostic_dir,
        **RAPID_TRAINING_KWARGS,
    )
    for filename in [
        "negative_target_graph_0.png",
        "positive_source_graph_0.png",
        "positive_target_graph_0.png",
    ]:
      self.assertTrue(fs.exists(os.path.join(diagnostic_dir, filename)))

  def test_simple_sampling_config_as_sampling_plans(self):
    graph, schema = gen_toy_graph()
    source_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="A", num_hops=1, hop_width=2, reverse=True
    )
    target_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="B", num_hops=1, hop_width=3, reverse=True
    )
    with unittest.mock.patch.object(
        jax.random, "PRNGKey", wraps=jax.random.PRNGKey
    ) as prng_key:
      model = link_prediction_train.train_link_model(
          graph=graph,
          schema=schema,
          target_edgeset="A_to_B",
          source_sampling_plan=source_config,
          target_sampling_plan=target_config,
          random_seed=7,
          **RAPID_TRAINING_KWARGS,
      )
    # The seed initializes the random generator of the training.
    prng_key.assert_any_call(7)
    test_util.assert_are_equal(
        self,
        model.data().source_sampling_plan,
        sampling_config_lib.simple_sampling_config_to_sampling_plan(
            source_config, schema
        ),
    )
    test_util.assert_are_equal(
        self,
        model.data().target_sampling_plan,
        sampling_config_lib.simple_sampling_config_to_sampling_plan(
            target_config, schema
        ),
    )
    self.assertEqual(model.data().hparams.random_seed, 7)
    predictions = model.predict(
        graph, source_node_idxs=[0, 1], target_node_idxs=[0, 1]
    )
    self.assertEqual(predictions.shape, (2,))

  def test_invalid_random_seed_fails_before_dataset_preparation(self):
    graph, schema = gen_toy_graph()
    for random_seed in (-1, 2**63):
      with unittest.mock.patch.object(
          link_prediction_train, "prepare_datasets"
      ) as prepare_datasets:
        with self.assertRaisesRegex(ValueError, "random_seed"):
          link_prediction_train.train_link_model(
              graph=graph,
              schema=schema,
              target_edgeset="A_to_B",
              random_seed=random_seed,
              **RAPID_TRAINING_KWARGS,
          )
      prepare_datasets.assert_not_called()


class LinkPredictionGraphAttentionNetworkToyTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = gen_toy_graph()

    cls.model = link_prediction_train.train_link_model(
        graph=cls.graph,
        schema=cls.schema,
        target_edgeset="A_to_B",
        architecture="heterogeneous_graph_attention_network",
        # diagnostic_dir="/tmp/gf", # Uncomment to see diagnostics
        **RAPID_TRAINING_KWARGS,
    )

  def test_predict_embedding(self):
    emb_src = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="source"
    )
    emb_trg = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="target"
    )

    self.assertEqual(
        emb_src.shape, (2, self.model.data().hparams.node_embedding_dim)
    )
    self.assertEqual(
        emb_trg.shape, (2, self.model.data().hparams.node_embedding_dim)
    )

  def test_architecture(self):
    test_util.assert_golden_string(
        self,
        self.model.data().core_model_config.architecture(),
        "link_prediction_hetero_gat_architecture.txt",
    )


# This class creates and tests a simple and fully predictable model: The model
# output is equal to the input "embedding" feature.
class LinkPredictionPredictibleModelTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = gen_predictible_model_graph()

    def preprocess_core_model_config(c):
      return dataclasses.replace(
          c,
          encoder_config=dataclasses.replace(
              c.encoder_config,
              pre_mlp=standard.identity(),
          ),
      )

    cls.model = link_prediction_train.train_link_model(
        graph=cls.graph,
        schema=cls.schema,
        target_edgeset="A_to_B",
        num_train_steps=4,
        valid_every_n_steps=2,
        batch_size=2,
        sampling_width=1,
        num_sampling_hops=0,
        node_embedding_dim=1,
        learning_rate=0.1,
        verbose=3,
        num_negative_nodes=2,
        num_layers=0,
        experimental_preprocess_core_model_config=preprocess_core_model_config,
    )

    # Set all the parameter values to zero. Only the residual are remaining.
    cls.model.data().model_params = jax.tree_util.tree_map(
        jnp.zeros_like, cls.model.data().model_params
    )

  def test_model(self):
    self.assertEqual(self.model.data().training_stats.num_train_seed_edges, 2)
    self.assertEqual(self.model.data().training_stats.num_valid_seed_edges, 2)

  def test_extract_serving_schemata(self):
    signature, pred_schema = self.model._extract_serving_schemata()
    self.assertEqual(pred_schema, {"type": "number"})
    expected_dict = {
        "x-google-gnn-input-graphs": [
            {
                "input_node": "source",
                "sampling_plan": [],
            },
            {
                "input_node": "target",
                "sampling_plan": [],
            },
        ],
        "title": f"LinkPrediction_A_to_B_{self.model.metadata.uuid}",
        "type": "object",
        "required": [
            "source_seed_node_idxs",
            "source_nodes_A_reserved_size",
            "source_nodes_A_f",
            "target_seed_node_idxs",
            "target_nodes_B_reserved_size",
            "target_nodes_B_f",
        ],
        "properties": {
            "source_seed_node_idxs": {
                "type": "array",
                "items": {"type": "integer", "format": "int32"},
                "input_node": "source",
                "field_kind": "seed_node_idxs",
            },
            "source_nodes_A_reserved_size": {
                "type": "integer",
                "format": "int32",
                "input_node": "source",
                "node_label": "A",
                "field_kind": "size",
            },
            "source_nodes_A_f": {
                "type": "array",
                "items": {"type": "number", "format": "float"},
                "input_node": "source",
                "node_label": "A",
                "property": "f",
                "field_kind": "feature",
            },
            "target_seed_node_idxs": {
                "type": "array",
                "items": {"type": "integer", "format": "int32"},
                "input_node": "target",
                "field_kind": "seed_node_idxs",
            },
            "target_nodes_B_reserved_size": {
                "type": "integer",
                "format": "int32",
                "input_node": "target",
                "node_label": "B",
                "field_kind": "size",
            },
            "target_nodes_B_f": {
                "type": "array",
                "items": {"type": "number", "format": "float"},
                "input_node": "target",
                "node_label": "B",
                "property": "f",
                "field_kind": "feature",
            },
        },
    }
    self.maxDiff = None
    self.assertDictEqual(signature, expected_dict)
    tf_predict_fn = self.model.to_tensorflow_function(
        input_format="TF_GRAPH_DICT"
    )
    # The entities not visited by the sampling plans are not in the schema.
    self.assertContainsSubset(
        expected_dict["properties"],
        tf_predict_fn.__call__.structured_input_signature[1],
    )
    self.assertEqual(
        tf_predict_fn.__call__.structured_outputs.shape.as_list(), [None]
    )

  def test_predict(self):
    predictions = self.model.predict(
        self.graph, source_node_idxs=[0, 1], target_node_idxs=[0, 1, 1, 2]
    )
    test_util.assert_are_equal(
        self,
        jsp.logit(predictions),
        jnp.array([1.0, -1.0, 1.0, -2.0]),
        abs_tol=0.001,
    )

  def test_predict_combinations(self):
    predictions = self.model.predict(
        self.graph,
        source_node_idxs=[0, 1, 2],
        target_node_idxs=[0, 1, 2],
        all_combinations=True,
    )
    test_util.assert_are_equal(
        self,
        jsp.logit(predictions),
        jnp.array([
            [1.0, -1.0, 2.0],
            [-1.0, 1.0, -2.0],
            [2.0, -2.0, 4.0],
        ]),
        abs_tol=0.001,
    )

  def test_predict_embedding(self):
    emb_src = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="source"
    )
    emb_trg = self.model.predict_embedding(
        self.graph, node_idxs=[0, 1], encoder="target"
    )

    test_util.assert_are_equal(
        self, emb_src, np.array([[1.0], [-1.0]]), abs_tol=0.001
    )
    test_util.assert_are_equal(
        self, emb_trg, np.array([[1.0], [-1.0]]), abs_tol=0.001
    )

  def test_evaluate(self):
    evaluation = self.model.evaluate(self.graph, num_negative_nodes=5)
    logging.info("evaluation:\n%s", evaluation)
    self.assertEqual(evaluation.num_examples, 4)
    # Note: The random negative sampling make the evaluation non deterministic.


class LinkPredictionBatchNormTest(absltest.TestCase):

  def test_batch_norm_statistics_are_updated_during_training(self):
    graph, schema = gen_toy_graph()
    node_embedding_dim = RAPID_TRAINING_KWARGS["node_embedding_dim"]

    def preprocess_core_model_config(c):
      return dataclasses.replace(
          c,
          encoder_config=dataclasses.replace(
              c.encoder_config,
              pre_mlp=standard.ingest_feature(
                  node_embedding_dim, norm="batch_norm"
              ),
          ),
      )

    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        experimental_preprocess_core_model_config=preprocess_core_model_config,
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
    self.assertNotEmpty(running_means)
    self.assertTrue(any(np.any(mean != 0.0) for mean in running_means))


class LinkPredictionSilentInferenceTest(parameterized.TestCase):

  @parameterized.parameters(0, False)
  def test_predict_and_evaluate_are_silent(self, verbose):
    graph, schema = gen_toy_graph()
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    with test_util.assert_no_output(self):
      model.predict(graph, [0], [1], verbose=verbose)
      model.predict_embedding(
          graph, node_idxs=[0, 1], encoder="source", verbose=verbose
      )
      model.evaluate(graph, num_eval_steps=4, verbose=verbose)


class LinkPredictionRealLookingTemporal(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.graph, cls.schema = gen_toy_graph(has_timestamp_feature=True)

    def train_model() -> link_prediction_model.LinkPredictionModel:
      return link_prediction_train.train_link_model(
          graph=cls.graph,
          schema=cls.schema,
          target_edgeset="A_to_B",
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )

    cls.model = train_model()

  def test_uses_last_temporal_strategy(self):
    for plan in (
        self.model.data().source_sampling_plan,
        self.model.data().target_sampling_plan,
    ):
      self.assertNotEmpty(plan.root.children)
      for edge in plan.root.children:
        self.assertEqual(
            edge.temporal_strategy, sampling_config_lib.TemporalStrategy.LAST
        )

  def test_evaluate(self):
    evaluation = self.model.evaluate(self.graph)
    logging.info("evaluation:\n%s", evaluation)
    assert evaluation.num_examples is not None
    self.assertGreater(evaluation.num_examples, 0)

  def test_predict(self):
    src_nodes = self.graph.edge_sets["A_to_B"].adjacency[0][:2]
    trg_nodes = self.graph.edge_sets["A_to_B"].adjacency[1][:2]
    edge_timestamps = self.graph.edge_sets["A_to_B"].features["timestamp"][:2]
    predictions = self.model.predict(
        graph=self.graph,
        source_node_idxs=src_nodes,
        target_node_idxs=trg_nodes,
        edge_timestamps=edge_timestamps,
    )
    self.assertEqual(predictions.shape, (2,))
    self.assertTrue(np.all(predictions >= 0.0) and np.all(predictions <= 1.0))

  @parameterized.named_parameters(
      (
          "2d_matrix_combinations",
          np.array([[100, 200, 300], [400, 500, 600]]),
          True,
          (2, 3),
      ),
      ("1d_vector_pairwise", np.array([300, 400]), False, (2,)),
  )
  def test_predict_with_edge_timestamps(
      self, edge_timestamps, all_combinations, expected_shape
  ):
    predictions = self.model.predict(
        graph=self.graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[0, 1, 2] if all_combinations else [0, 1],
        edge_timestamps=edge_timestamps,
        all_combinations=all_combinations,
    )
    self.assertEqual(predictions.shape, expected_shape)
    self.assertTrue(np.all(predictions >= 0.0) and np.all(predictions <= 1.0))

  def test_predict_embedding(self):
    emb_dim = self.model.data().hparams.node_embedding_dim
    emb = self.model.predict_embedding(
        self.graph,
        node_idxs=[0, 1],
        encoder="source",
        node_timestamps=np.array([100, 200]),
    )
    self.assertEqual(emb.shape, (2, emb_dim))

  def test_save_and_load(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)

    assert isinstance(restored_model, link_prediction_model.LinkPredictionModel)
    self.assertTrue(restored_model.data().temporal_sampling)
    self.assertTrue(
        restored_model.data().source_sampling_plan.temporal_sampling
    )
    self.assertTrue(
        restored_model.data().target_sampling_plan.temporal_sampling
    )
    test_util.assert_are_equal(self, self.model.data(), restored_model.data())

    src_nodes = self.graph.edge_sets["A_to_B"].adjacency[0][:2]
    trg_nodes = self.graph.edge_sets["A_to_B"].adjacency[1][:2]
    edge_timestamps = self.graph.edge_sets["A_to_B"].features["timestamp"][:2]
    predictions = self.model.predict(
        graph=self.graph,
        source_node_idxs=src_nodes,
        target_node_idxs=trg_nodes,
        edge_timestamps=edge_timestamps,
    )
    restored_predictions = restored_model.predict(
        graph=self.graph,
        source_node_idxs=src_nodes,
        target_node_idxs=trg_nodes,
        edge_timestamps=edge_timestamps,
    )
    self.assertEqual(predictions.shape, restored_predictions.shape)
    self.assertTrue(
        np.all(restored_predictions >= 0.0)
        and np.all(restored_predictions <= 1.0)
    )

  def test_errors_and_validation(self):
    with self.assertRaisesRegex(
        ValueError,
        "`edge_timestamps` must be provided",
    ):
      self.model.predict(
          graph=self.graph,
          source_node_idxs=[0],
          target_node_idxs=[0],
      )

    with self.assertRaises(AssertionError):
      self.model.predict(
          graph=self.graph,
          source_node_idxs=[0, 1],
          target_node_idxs=[0, 1, 2],
          edge_timestamps=np.array([100, 200, 300, 400]),
          all_combinations=True,
      )

    with self.assertRaises(AssertionError):
      self.model.predict_embedding(
          self.graph,
          node_idxs=[0, 1],
          encoder="source",
          node_timestamps=np.array([100, 200, 300]),
      )

    graph, schema = gen_toy_graph(has_timestamp_feature=True)
    del schema.edge_sets["A_to_B"].features["timestamp"]
    with self.assertRaisesRegex(
        ValueError,
        "The target edgeset 'A_to_B' must have a creation time feature",
    ):
      link_prediction_train.train_link_model(
          graph=graph,
          schema=schema,
          target_edgeset="A_to_B",
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )


class SeedTimestampKwargsTest(absltest.TestCase):

  def _make_sample_and_schema(
      self,
  ) -> tuple[
      in_memory_graph_lib.InMemoryGraph,
      dict[str, np.ndarray],
      schema_lib.GraphSchema,
  ]:
    schema = schema_lib.GraphSchema(
        node_sets={
            "A": schema_lib.NodeSchema(features={}),
            "B": schema_lib.NodeSchema(features={}),
        },
        edge_sets={
            "A_to_B": schema_lib.EdgeSchema(
                source="A", target="B", features={}
            ),
        },
    )
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "A": in_memory_graph_lib.InMemoryNodeSet(num_nodes=3, features={}),
            "B": in_memory_graph_lib.InMemoryNodeSet(num_nodes=2, features={}),
        },
        edge_sets={
            "A_to_B": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 2], [0, 1]], dtype=np.int32),
                features={},
            ),
        },
    )
    merge_offsets = {
        "A": np.array([0, 2, 3], dtype=np.int32),
        "B": np.array([0, 1, 2], dtype=np.int32),
    }
    return sample, merge_offsets, schema

  def test_seed_timestamp_kwargs_not_accepted(self):
    sample, merge_offsets, schema = self._make_sample_and_schema()
    normalizer = unittest.mock.MagicMock()
    normalizer.accepted_kwargs = set()

    inference.normalize_merged_graph(
        sample,
        merge_offsets,
        schema=schema,
        normalizer=normalizer,
        target_nodeset="A",
        seed_timestamps=None,
    )
    normalizer.normalize_numpy.assert_called_once_with(sample)

  def test_seed_timestamp_kwargs_missing_timestamps_raises(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=10, num_nodes_b=10, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    live = model._get_live()
    with unittest.mock.patch.object(
        type(live.source_normalizer),
        "accepted_kwargs",
        new_callable=unittest.mock.PropertyMock,
        return_value=frozenset({"seed_timestamps"}),
    ):
      with self.assertRaisesRegex(
          ValueError,
          "The normalizer requires seed_timestamps, but none were provided",
      ):
        model.predict(graph, [0, 1], [0, 1], verbose=0)
      with self.assertRaisesRegex(
          ValueError,
          "The normalizer requires seed_timestamps, but none were provided",
      ):
        model.predict_embedding(graph, [0, 1], encoder="source", verbose=0)

  def test_seed_timestamp_kwargs_expands_timestamps(self):
    sample, merge_offsets, schema = self._make_sample_and_schema()
    normalizer = unittest.mock.MagicMock()
    normalizer.accepted_kwargs = {"seed_timestamps"}
    seed_timestamps = np.array([100, 200], dtype=np.int64)

    inference.normalize_merged_graph(
        sample,
        merge_offsets,
        schema=schema,
        normalizer=normalizer,
        target_nodeset="A",
        seed_timestamps=seed_timestamps,
    )
    _, kwargs = normalizer.normalize_numpy.call_args
    self.assertEqual(set(kwargs.keys()), {"seed_timestamps"})
    expanded = kwargs["seed_timestamps"]
    np.testing.assert_array_equal(expanded["A"], np.array([100, 100, 200]))
    np.testing.assert_array_equal(expanded["B"], np.array([100, 200]))
    np.testing.assert_array_equal(expanded["A_to_B"], np.array([100, 200]))


class LinkPredictionTimeseriesTest(parameterized.TestCase):

  def _create_timeseries_graph_and_schema(
      self,
  ) -> tuple[in_memory_graph_lib.InMemoryGraph, schema_lib.GraphSchema]:
    """Creates a sensor node with a timeseries, a query node, and item nodes."""

    schema = schema_lib.GraphSchema(
        node_sets={
            "query": schema_lib.NodeSchema(features={}),
            "sensor": schema_lib.NodeSchema(
                features={
                    "time": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_timeseries=True,
                        is_creation_time=True,
                        shape=(None,),
                        group="sensor_ts",
                    ),
                }
            ),
            "item": schema_lib.NodeSchema(
                features={
                    "item_id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_32,
                        semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                        num_categorical_values=2,
                    ),
                }
            ),
        },
        edge_sets={
            "query_to_sensor": schema_lib.EdgeSchema(
                source="query",
                target="sensor",
                features={},
            ),
            "sensor_to_query": schema_lib.EdgeSchema(
                source="sensor",
                target="query",
                features={},
            ),
            "query_to_item": schema_lib.EdgeSchema(
                source="query",
                target="item",
                features={
                    "timestamp": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_creation_time=True,
                    ),
                },
            ),
        },
    )

    time_data = np.empty(1, dtype=object)
    time_data[0] = np.array([100, 300], dtype=np.int64)

    sensor_nodes = in_memory_graph_lib.InMemoryNodeSet(
        num_nodes=1,
        features={"time": time_data},
    )
    query_nodes = in_memory_graph_lib.InMemoryNodeSet(
        num_nodes=1,
        features={},
    )
    item_nodes = in_memory_graph_lib.InMemoryNodeSet(
        num_nodes=2,
        features={"item_id": np.array([0, 1], dtype=np.int32)},
    )

    query_to_sensor = in_memory_graph_lib.InMemoryEdgeSet(
        adjacency=np.array([[0], [0]], dtype=np.int64),
        features={},
    )
    sensor_to_query = in_memory_graph_lib.InMemoryEdgeSet(
        adjacency=np.array([[0], [0]], dtype=np.int64),
        features={},
    )
    # Edge 0 (t=120): query 0 -> item 0 (sees sensor event at t=100, delta=20)
    # Edge 1 (t=180): query 0 -> item 1 (sees sensor event at t=100, delta=80)
    query_to_item = in_memory_graph_lib.InMemoryEdgeSet(
        adjacency=np.array([[0, 0], [0, 1]], dtype=np.int64),
        features={"timestamp": np.array([120, 180], dtype=np.int64)},
    )

    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "query": query_nodes,
            "sensor": sensor_nodes,
            "item": item_nodes,
        },
        edge_sets={
            "query_to_sensor": query_to_sensor,
            "sensor_to_query": sensor_to_query,
            "query_to_item": query_to_item,
        },
    )
    return graph, schema

  @parameterized.parameters("cnn", "transformer")
  def test_train_and_predict_with_timeseries(self, timeseries_encoder: str):
    graph, schema = self._create_timeseries_graph_and_schema()

    model = link_prediction_train.train_link_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_edgeset="query_to_item",
        time_aware=True,
        num_train_steps=100,
        batch_size=2,
        sampling_width=2,
        num_sampling_hops=1,
        node_embedding_dim=16,
        timeseries_encoder=timeseries_encoder,
        timeseries_embedding_dim=16,
        num_layers=1,
        num_negative_nodes=2,
        learning_rate=0.01,
        verbose=0,
    )

    live = model._get_live()
    self.assertIn(
        "sensor_ts_mask",
        live.source_normalizer.output_schema().node_sets["sensor"].features,
    )
    self.assertIn("seed_timestamps", live.source_normalizer.accepted_kwargs)
    self.assertIn("seed_timestamps", live.target_normalizer.accepted_kwargs)

    # Both predictions query the exact same node 0 at timestamps 120 and 180
    # (both < 300, so the sampled subgraph only contains t=100 in both cases).
    # Their embeddings and scores can only differ via seed_timestamps-relative
    # timeseries normalization (-20 vs -80).
    emb = model.predict_embedding(
        graph,
        node_idxs=np.array([0, 0]),
        encoder="source",
        node_timestamps=np.array([120, 180], dtype=np.int64),
    )
    self.assertEqual(emb.shape, (2, 16))
    self.assertTrue(np.all(np.isfinite(emb)))
    self.assertFalse(np.allclose(emb[0], emb[1], atol=1e-3))

    preds_item0 = model.predict(
        graph,
        source_node_idxs=np.array([0, 0]),
        target_node_idxs=np.array([0, 0]),
        edge_timestamps=np.array([120, 180], dtype=np.int64),
    )
    preds_item1 = model.predict(
        graph,
        source_node_idxs=np.array([0, 0]),
        target_node_idxs=np.array([1, 1]),
        edge_timestamps=np.array([120, 180], dtype=np.int64),
    )
    self.assertEqual(preds_item0.shape, (2,))
    self.assertEqual(preds_item1.shape, (2,))
    self.assertTrue(np.all(np.isfinite(preds_item0)))
    self.assertTrue(np.all(np.isfinite(preds_item1)))
    self.assertNotAlmostEqual(
        float(preds_item0[0]), float(preds_item0[1]), places=3
    )
    self.assertNotAlmostEqual(
        float(preds_item1[0]), float(preds_item1[1]), places=3
    )
    # At t=120 item 0 is preferred over item 1; at t=180 item 1 is preferred
    # over item 0.
    self.assertGreater(
        preds_item0[0] - preds_item1[0], preds_item0[1] - preds_item1[1]
    )

    eval_result = model.evaluate(graph)
    self.assertEqual(eval_result.num_examples, 2)


class LinkPredictionTextFeaturesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.embedder_dir = self.create_tempdir().full_path
    normalize_text_test_util.save_dummy_tf_hub_embedder(
        self.embedder_dir, dim=8
    )

  def test_train_describe_and_saved_model_with_text_features(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=20, num_nodes_b=20, num_categorical_values=3
    )
    schema.node_sets["A"].features["bio"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BYTES,
        semantic=schema_lib.FeatureSemantic.TEXT,
    )
    schema.node_sets["B"].features["desc"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.BYTES,
        semantic=schema_lib.FeatureSemantic.TEXT,
    )
    graph.node_sets["A"].features["bio"] = np.array(
        [f"source node text {i}".encode("utf-8") for i in range(20)],
        dtype=np.bytes_,
    )
    graph.node_sets["B"].features["desc"] = np.array(
        [f"target node text {i}".encode("utf-8") for i in range(20)],
        dtype=np.bytes_,
    )

    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        text_embedder=self.embedder_dir,
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    html = model.describe()._repr_html_()
    self.assertIn("Text Embedding", html)
    self.assertIn(self.embedder_dir, html)

    tf_fn = model.to_tensorflow_function(
        encoder="both", input_format="TF_GRAPH_DICT"
    )
    self.assertLen(tf_fn._normalizer_tf_resources, 1)  # pylint: disable=protected-access


class ComputeTrainAndValidEdgeIdxsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="numpy_array_len_gt_1",
          valid_seed_edges=np.array([0, 1]),
          expected_valid=np.array([0, 1]),
      ),
      dict(
          testcase_name="numpy_array_single_zero",
          valid_seed_edges=np.array([0]),
          expected_valid=np.array([0]),
      ),
      dict(
          testcase_name="python_list",
          valid_seed_edges=[0, 1],
          expected_valid=np.array([0, 1]),
      ),
      dict(
          testcase_name="none",
          valid_seed_edges=None,
          expected_valid=None,
      ),
  )
  def test_explicit_train_and_valid_seed_edges(
      self, valid_seed_edges, expected_valid
  ):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={"nodes": in_memory_graph_lib.InMemoryNodeSet(num_nodes=4)},
        edge_sets={
            "edges": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
            )
        },
    )
    task = link_prediction_model.LinkPredictionTask(target_edgeset="edges")
    train_idxs, valid_idxs = (
        link_prediction_train.compute_train_and_valid_edge_idxs(
            graph=graph,
            valid_graph=None,
            hparams=link_prediction_model.HParam(),
            task=task,
            validation_ratio=0.1,
            train_seed_edges=np.array([2, 3]),
            valid_seed_edges=valid_seed_edges,
            max_num_valid_examples=None,
        )
    )
    test_util.assert_are_equal(self, train_idxs, np.array([2, 3]))
    if expected_valid is None:
      self.assertIsNone(valid_idxs)
    else:
      test_util.assert_are_equal(self, valid_idxs, expected_valid)


class LinkPredictionBatchedInferenceTest(absltest.TestCase):

  def test_normalizer_configs_equal(self):
    norm_a = normalize_lib.GraphNormalizerConfig(
        nodesets={
            "A": normalize_lib.NodeSetNormalizerConfig(
                normalizers=[
                    normalize_lib.SoftQuantileNormalizer(
                        input_feature="f1",
                        output_feature_name="f1",
                        output_shape=(1,),
                        quantiles=np.array([0.0, 1.0, 2.0], dtype=np.float32),
                    )
                ]
            )
        },
        edgesets={},
    )
    norm_b = copy.deepcopy(norm_a)
    norm_c = normalize_lib.GraphNormalizerConfig(
        nodesets={
            "A": normalize_lib.NodeSetNormalizerConfig(
                normalizers=[
                    normalize_lib.SoftQuantileNormalizer(
                        input_feature="f1",
                        output_feature_name="f1",
                        output_shape=(1,),
                        quantiles=np.array([0.0, 1.0, 3.0], dtype=np.float32),
                    )
                ]
            )
        },
        edgesets={},
    )
    self.assertTrue(normalize_lib.normalizer_configs_equal(norm_a, norm_a))
    self.assertTrue(normalize_lib.normalizer_configs_equal(norm_a, norm_b))
    self.assertFalse(normalize_lib.normalizer_configs_equal(norm_a, norm_c))

  def test_pad_embeddings_and_call_embeddings_to_logits(self):
    src_emb = jnp.array([[1.0, 2.0], [0.5, -1.0]], dtype=jnp.float32)
    trg_emb = jnp.array([[3.0, -1.0], [2.0, 2.0]], dtype=jnp.float32)
    padded = link_prediction_model._pad_embeddings(src_emb, padded_size=4)
    self.assertEqual(padded.shape, (4, 2))
    np.testing.assert_allclose(np.asarray(padded[2:]), np.zeros((2, 2)))

    graph, schema = gen_toy_graph(
        num_nodes_a=10, num_nodes_b=10, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    live = model._get_live()
    logits = np.asarray(live.apply_embeddings_to_logits(src_emb, trg_emb))
    np.testing.assert_allclose(
        logits, np.array([1.0, -1.0], dtype=np.float32), atol=1e-6
    )

  def test_should_cache_normalized_features(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=20, num_nodes_b=20, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    batch_size = model.data().hparams.batch_size
    self.assertFalse(
        model._should_cache_normalized_features(
            graph, batch_size, padded_nodes_per_batch=100
        )
    )
    self.assertFalse(
        model._should_cache_normalized_features(
            graph, batch_size + 1, padded_nodes_per_batch=2
        )
    )
    self.assertTrue(
        model._should_cache_normalized_features(
            graph, batch_size * 4, padded_nodes_per_batch=20
        )
    )

    empty_node_graph = dataclasses.replace(
        graph,
        node_sets={
            **graph.node_sets,
            "A": in_memory_graph_lib.InMemoryNodeSet(num_nodes=0, features={}),
        },
    )
    self.assertFalse(
        model._should_cache_normalized_features(
            empty_node_graph, batch_size * 4, padded_nodes_per_batch=20
        )
    )

    ts_graph, ts_schema = gen_toy_graph(
        num_nodes_a=20,
        num_nodes_b=20,
        num_categorical_values=3,
        has_timestamp_feature=True,
    )
    ts_model = link_prediction_train.train_link_model(
        graph=ts_graph,
        schema=ts_schema,
        target_edgeset="A_to_B",
        time_aware=True,
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    self.assertFalse(
        ts_model._should_cache_normalized_features(
            ts_graph, batch_size * 10, padded_nodes_per_batch=50
        )
    )

  def test_cached_uncached_and_overflow_split_inference_match(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=16, num_nodes_b=16, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        num_train_steps=10,
        valid_every_n_steps=5,
        batch_size=4,
        sampling_width=1,
        num_sampling_hops=0,
        num_layers=0,
        node_embedding_dim=8,
        verbose=0,
    )
    sources = [0, 1, 2, 3, 4, 5]
    targets = [0, 1, 2, 3, 4, 5]

    with unittest.mock.patch.object(
        model, "_should_cache_normalized_features", return_value=True
    ):
      cached_probs = model.predict(graph, sources, targets, verbose=0)
      cached_src_emb = model.predict_embedding(
          graph, sources, encoder="source", verbose=0
      )
      cached_trg_emb = model.predict_embedding(
          graph, targets, encoder="target", verbose=0
      )
      cached_eval = model.evaluate(
          graph, num_eval_steps=8, random_seed=123, verbose=0
      )

    with unittest.mock.patch.object(
        model, "_should_cache_normalized_features", return_value=False
    ):
      uncached_probs = model.predict(graph, sources, targets, verbose=0)
      uncached_src_emb = model.predict_embedding(
          graph, sources, encoder="source", verbose=0
      )
      uncached_trg_emb = model.predict_embedding(
          graph, targets, encoder="target", verbose=0
      )
      uncached_eval = model.evaluate(
          graph, num_eval_steps=8, random_seed=123, verbose=0
      )

    np.testing.assert_allclose(cached_probs, uncached_probs, atol=1e-5)
    np.testing.assert_allclose(cached_src_emb, uncached_src_emb, atol=1e-5)
    np.testing.assert_allclose(cached_trg_emb, uncached_trg_emb, atol=1e-5)
    self.assertEqual(cached_eval.num_examples, uncached_eval.num_examples)

    # Tighten padding to 2 nodes so batch_size=4 splits into sub-chunks.
    tight_src_padding = padding_data_lib.Padding(
        node_sets={
            "A": padding_data_lib.NodeSetPadding(num_nodes=2),
            "B": padding_data_lib.NodeSetPadding(num_nodes=1),
        },
        edge_sets={"A_to_B": padding_data_lib.EdgeSetPadding(num_edges=1)},
    )
    split_model = link_prediction_model.LinkPredictionModel(
        dataclasses.replace(
            model.data(),
            positive_source_padding=tight_src_padding,
        )
    )
    split_live = split_model._get_live()
    with unittest.mock.patch.object(
        split_live,
        "apply_embeddings_to_logits",
        wraps=split_live.apply_embeddings_to_logits,
    ) as mock_embeddings_to_logits:
      split_probs = split_model.predict(graph, sources, targets, verbose=0)
    self.assertGreaterEqual(mock_embeddings_to_logits.call_count, 1)
    split_src_emb = split_model.predict_embedding(
        graph, sources, encoder="source", verbose=0
    )
    np.testing.assert_allclose(split_probs, cached_probs, atol=1e-5)
    np.testing.assert_allclose(split_src_emb, cached_src_emb, atol=1e-5)

  def test_temporal_edge_only_caching_parity_and_edge_normalizer_guard(self):
    num_nodes = 12
    src = np.arange(num_nodes, dtype=np.int64)
    dst = (src + 1) % num_nodes
    edge_ts = np.arange(100, 100 + num_nodes * 10, 10, dtype=np.int64)
    raw_edge_ids = np.array([f"e{i}" for i in range(num_nodes)], dtype="S4")
    schema = schema_lib.GraphSchema(
        node_sets={
            "A": schema_lib.NodeSchema(
                features={
                    "f": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.NUMERICAL,
                    ),
                }
            ),
            "B": schema_lib.NodeSchema(
                features={
                    "f": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.NUMERICAL,
                    ),
                }
            ),
        },
        edge_sets={
            "A_to_B": schema_lib.EdgeSchema(
                source="A",
                target="B",
                features={
                    "ts": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_creation_time=True,
                    ),
                    "raw_id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BYTES,
                        semantic=schema_lib.FeatureSemantic.TEXT,
                    ),
                },
            )
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "A": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_nodes,
                features={"f": np.arange(num_nodes, dtype=np.float32)},
            ),
            "B": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_nodes,
                features={"f": np.arange(num_nodes, dtype=np.float32) * 0.5},
            ),
        },
        edge_sets={
            "A_to_B": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.stack([src, dst], axis=0),
                features={"ts": edge_ts, "raw_id": raw_edge_ids},
            )
        },
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        time_aware=True,
        num_train_steps=4,
        valid_every_n_steps=2,
        batch_size=4,
        num_negative_nodes=2,
        num_sampling_hops=1,
        num_layers=1,
        sampling_width=4,
        node_embedding_dim=8,
        verbose=0,
    )
    self.assertTrue(
        model._should_cache_normalized_features(
            graph, num_examples=40, padded_nodes_per_batch=10
        )
    )

    sources = [0, 1, 2, 3, 4, 5]
    targets = [1, 2, 3, 4, 5, 6]
    query_ts = np.array([150, 150, 180, 180, 220, 220], dtype=np.int64)
    with unittest.mock.patch.object(
        model, "_should_cache_normalized_features", return_value=True
    ):
      cached_probs = model.predict(
          graph, sources, targets, edge_timestamps=query_ts, verbose=0
      )
      cached_src_emb = model.predict_embedding(
          graph, sources, encoder="source", node_timestamps=query_ts, verbose=0
      )
    with unittest.mock.patch.object(
        model, "_should_cache_normalized_features", return_value=False
    ):
      uncached_probs = model.predict(
          graph, sources, targets, edge_timestamps=query_ts, verbose=0
      )
      uncached_src_emb = model.predict_embedding(
          graph, sources, encoder="source", node_timestamps=query_ts, verbose=0
      )
    np.testing.assert_allclose(cached_probs, uncached_probs, atol=1e-5)
    np.testing.assert_allclose(cached_src_emb, uncached_src_emb, atol=1e-5)

    # Caching must be disabled if a temporal model has normalized edge features.
    edge_norm_config = copy.deepcopy(model.data().source_normalizer_config)
    edge_norm_config.edgesets["A_to_B"].normalizers.append(
        normalize_lib.IdentityNormalizer(
            input_feature="ts",
            input_schema=schema.edge_sets["A_to_B"].features["ts"],
        )
    )
    edge_feat_model = link_prediction_model.LinkPredictionModel(
        dataclasses.replace(
            model.data(),
            source_normalizer_config=edge_norm_config,
        )
    )
    self.assertFalse(
        edge_feat_model._should_cache_normalized_features(
            graph, num_examples=40, padded_nodes_per_batch=10
        )
    )

  def test_predict_and_predict_embedding_empty_inputs(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=20, num_nodes_b=20, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        verbose=0,
        **RAPID_TRAINING_KWARGS,
    )
    empty_pairs = model.predict(graph, [], [], verbose=0)
    self.assertEqual(empty_pairs.shape, (0,))

    with unittest.mock.patch.object(
        model,
        "_prepare_inference_samplers",
        side_effect=AssertionError("Should not build samplers on empty input"),
    ):
      empty_grid = model.predict(
          graph, [], [0, 1], all_combinations=True, verbose=0
      )
    self.assertEqual(empty_grid.shape, (0, 2))

    with self.assertRaisesRegex(ValueError, "must both be empty"):
      model.predict(graph, [], [0], all_combinations=False, verbose=0)
    with self.assertRaisesRegex(ValueError, "must both be empty"):
      model.predict(graph, [0, 1], [], all_combinations=False, verbose=0)

    empty_emb = model.predict_embedding(graph, [], encoder="source", verbose=0)
    self.assertEqual(
        empty_emb.shape, (0, model.data().hparams.node_embedding_dim)
    )

  def test_temporal_inference_without_target_edgeset_message_passing(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=25,
        num_nodes_b=25,
        num_categorical_values=3,
        has_timestamp_feature=True,
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        time_aware=True,
        message_passing_on_target_edgeset=False,
        num_train_steps=4,
        valid_every_n_steps=2,
        batch_size=2,
        num_negative_nodes=2,
        num_sampling_hops=1,
        num_layers=1,
        sampling_width=3,
        node_embedding_dim=8,
        verbose=0,
    )
    ts = np.array([10_000, 10_000], dtype=np.int64)
    probs = model.predict(
        graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[2, 3],
        edge_timestamps=ts,
        verbose=0,
    )
    self.assertEqual(probs.shape, (2,))
    self.assertTrue(np.all(np.isfinite(probs)))
    src_emb = model.predict_embedding(
        graph,
        node_idxs=[0, 1],
        encoder="source",
        node_timestamps=ts,
        verbose=0,
    )
    self.assertEqual(src_emb.shape, (2, 8))
    self.assertTrue(np.all(np.isfinite(src_emb)))

    empty_temporal_emb = model.predict_embedding(
        graph,
        node_idxs=[],
        encoder="source",
        node_timestamps=None,
        verbose=0,
    )
    self.assertEqual(empty_temporal_emb.shape, (0, 8))

  def test_mtalbis_default_message_aggregation(self):
    graph, schema = gen_toy_graph(
        num_nodes_a=20, num_nodes_b=20, num_categorical_values=3
    )
    model = link_prediction_train.train_link_model(
        graph=graph,
        schema=schema,
        target_edgeset="A_to_B",
        architecture="mtalbis",
        num_train_steps=2,
        valid_every_n_steps=2,
        batch_size=2,
        sampling_width=3,
        num_sampling_hops=1,
        num_layers=1,
        node_embedding_dim=8,
        verbose=0,
    )
    message_aggregation = model.data().hparams.message_aggregation
    self.assertIsNotNone(message_aggregation)
    assert message_aggregation is not None
    self.assertEqual(message_aggregation.value, "mean|sum")
    self.assertIn(
        "Aggregation(mean|sum)", model.data().core_model_config.architecture()
    )


if __name__ == "__main__":
  absltest.main()

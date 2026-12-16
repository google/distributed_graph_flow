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

"""Tests for the unsupervised node embedding ten-lines model and trainer."""

import copy
import dataclasses
import os
import tempfile
from typing import Any
import unittest.mock

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.generate import graphs as synthetic_lib
from dgf.src.io import graph_snapshots as graph_snapshots_io
from dgf.src.io import tf as tf_io
from dgf.src.io import tf_graph_sample as tf_graph_sample_lib
from dgf.src.learning.jax import common as jax_common
from dgf.src.learning.jax.layers import graph_masking
from dgf.src.learning.jax.layers import graphdae
from dgf.src.learning.jax.layers import graphmae
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.ten_lines import common as common_lib
from dgf.src.learning.ten_lines import dataset
from dgf.src.learning.ten_lines import node_embedding_core_model
from dgf.src.learning.ten_lines import node_embedding_model
from dgf.src.learning.ten_lines import node_embedding_train
from dgf.src.learning.ten_lines import node_prediction_dataset
from dgf.src.learning.ten_lines import node_prediction_model
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import log
from dgf.src.util import schema_util
from dgf.src.util import test_util
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tensorflow as tf


class NodeEmbeddingModelStandaloneTest(absltest.TestCase):
  """Tests of `NodeEmbeddingModel` logic that do not require training."""

  def setUp(self):
    super().setUp()
    self.graph, _ = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )
    self.data = unittest.mock.MagicMock()
    algorithm = self.data.core_model_config.algorithm
    algorithm.target_nodeset = "N1"
    algorithm.get_gnn_dims.return_value = 8
    self.model = node_embedding_model.NodeEmbeddingModel(self.data)

  def _batch(
      self, seed_node_idxs: list[int]
  ) -> node_embedding_model.BatchEmbedding:
    """Returns a batch whose embeddings are filled with the first seed index."""
    return node_embedding_model.BatchEmbedding(
        batch_seed_node_idxs=np.asarray(seed_node_idxs, dtype=np.int32),
        normalized_merged_graph=self.graph,
        merged_seed_node_idxs=np.arange(len(seed_node_idxs), dtype=np.int32),
        embeddings=np.full(
            (len(seed_node_idxs), 8), seed_node_idxs[0], dtype=np.float32
        ),
    )

  def test_registration(self):
    self.assertEqual(
        node_embedding_model.NodeEmbeddingModel.name(), "NodeEmbedding"
    )
    registered = common_lib.REGISTERED_MODELS["NodeEmbedding"]
    self.assertIs(
        registered.model_class, node_embedding_model.NodeEmbeddingModel
    )
    self.assertIs(registered.data_class, node_embedding_model.ModelData)

  def test_properties(self):
    self.assertIs(self.model.data(), self.data)
    self.assertEqual(self.model.target_nodeset, "N1")
    self.assertEqual(self.model.embedding_dim, 8)

  def test_predict_concatenates_batches(self):
    with unittest.mock.patch.object(
        self.model,
        "predict_batch",
        return_value=iter([self._batch([0, 1]), self._batch([2])]),
    ) as predict_batch:
      embeddings = self.model.predict(self.graph, [0, 1, 2], verbose=0)
    np.testing.assert_array_equal(
        predict_batch.call_args.args[1], np.array([0, 1, 2], dtype=np.int32)
    )
    self.assertEqual(embeddings.shape, (3, 8))
    np.testing.assert_array_equal(embeddings[:, 0], [0.0, 0.0, 2.0])

  def test_predict_defaults_to_all_target_nodes(self):
    num_nodes = self.graph.node_sets["N1"].num_nodes
    with unittest.mock.patch.object(
        self.model,
        "predict_batch",
        return_value=iter([self._batch(list(range(num_nodes)))]),
    ) as predict_batch:
      embeddings = self.model.predict(self.graph, verbose=0)
    np.testing.assert_array_equal(
        predict_batch.call_args.args[1], np.arange(num_nodes, dtype=np.int32)
    )
    self.assertEqual(embeddings.shape, (num_nodes, 8))

  def test_predict_empty_seed_node_idxs(self):
    with unittest.mock.patch.object(
        self.model, "predict_batch"
    ) as predict_batch:
      embeddings = self.model.predict(self.graph, [], verbose=0)
    predict_batch.assert_not_called()
    self.assertEqual(embeddings.shape, (0, 8))
    self.assertEqual(embeddings.dtype, np.float32)

  def test_predict_reconstruction_errors_rejections_and_empty_seeds(self):
    self.data.hparams.mode = node_embedding_model.NodeEmbeddingMAEHParam()
    self.data.temporal_sampling = False
    with self.assertRaisesRegex(ValueError, "only supported for DAE"):
      self.model.predict_reconstruction_errors(self.graph, verbose=0)

    self.data.hparams.mode = node_embedding_model.NodeEmbeddingDAEHParam()
    self.data.model_params = None
    with self.assertRaisesRegex(ValueError, "parameters are not loaded"):
      self.model.predict_reconstruction_errors(self.graph, verbose=0)

    self.data.model_params = {"params": {}}
    live = unittest.mock.MagicMock()
    with unittest.mock.patch.object(self.model, "_get_live", return_value=live):
      self.data.temporal_sampling = True
      live.normalizer.accepted_kwargs = frozenset()
      with self.assertRaisesRegex(ValueError, "temporal_sampling"):
        self.model.predict_reconstruction_errors(self.graph, verbose=0)

      self.data.temporal_sampling = False
      live.normalizer.accepted_kwargs = frozenset({"seed_timestamps"})
      with self.assertRaisesRegex(ValueError, "seed_timestamps"):
        self.model.predict_reconstruction_errors(self.graph, verbose=0)

      live.normalizer.accepted_kwargs = frozenset()
      with self.assertRaisesRegex(ValueError, "seed_node_idxs must be 1D"):
        self.model.predict_reconstruction_errors(
            self.graph, np.array([[0, 1]], dtype=np.int32), verbose=0
        )
      with self.assertRaisesRegex(ValueError, "seed_node_idxs must be in"):
        self.model.predict_reconstruction_errors(self.graph, [-1], verbose=0)
      with self.assertRaisesRegex(ValueError, "embeddings must have shape"):
        self.model.predict_reconstruction_errors(
            self.graph, [0, 1], embeddings=np.zeros((1, 8)), verbose=0
        )

      with unittest.mock.patch.object(
          self.model, "predict", autospec=True
      ) as mock_predict:
        empty_errors = self.model.predict_reconstruction_errors(
            self.graph, [], verbose=0
        )
      mock_predict.assert_not_called()
    self.assertEqual(empty_errors.shape, (0,))
    self.assertEqual(empty_errors.dtype, np.float32)

  def test_without_sampling_plan_raises(self):
    self.data.sampling_plan = None
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      next(self.model.predict_batch(self.graph, [0], verbose=0))
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      self.model.evaluate(self.graph, verbose=0)

  def test_extract_serving_schemata_requires_uuid(self):
    self.model.metadata.uuid = None
    with self.assertRaisesRegex(ValueError, "Model UUID is not set"):
      self.model._extract_serving_schemata()

  def test_should_cache_normalized_features_false_when_temporal_sampling(self):
    _, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )
    self.data.schema = schema
    self.data.padding = padding_lib.Padding(
        node_sets={"N1": padding_lib.NodeSetPadding(num_nodes=10)},
        edge_sets={},
    )
    self.data.hparams.batch_size = 4
    live = unittest.mock.MagicMock()
    live.normalizer.accepted_kwargs = set()
    with unittest.mock.patch.object(self.model, "_get_live", return_value=live):
      self.data.temporal_sampling = False
      self.assertTrue(
          self.model._should_cache_normalized_features(
              self.graph, num_seed_nodes=10_000
          )
      )
      self.data.temporal_sampling = True
      self.assertFalse(
          self.model._should_cache_normalized_features(
              self.graph, num_seed_nodes=10_000
          )
      )


def _core_model_config(
    pre_mlp: jax_common.GenericLayer, gnn_dims: int
) -> node_embedding_core_model.CoreModelConfig:
  """Returns a `CoreModelConfig` on N1 with the given `pre_mlp` and GNN dims."""
  return node_embedding_core_model.CoreModelConfig(
      embed_graph=preprocess.EmbedGraphConfig(),
      drop_feature_values=graph_masking.DropNodeFeatureValuesConfig(
          nodeset="N1", drop_rate=0.0
      ),
      pre_mlp=pre_mlp,
      algorithm=graphmae.GraphMAEConfig(
          encoder_conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(
              dims=gnn_dims, message_pooling="sum"
          ),
          num_encoder_layers=1,
          decoder_conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(
              dims=gnn_dims,
              embedding_feature="latent_embedding",
              message_pooling="sum",
          ),
          target_nodeset="N1",
      ),
  )


class _Dense(nn.Module):
  """A dense layer with the `GenericLayer` call signature."""

  dims: int

  @nn.compact
  def __call__(self, x: jax.Array, training: bool) -> jax.Array:
    del training  # Unused.
    return nn.Dense(self.dims)(x)


@dataclasses.dataclass(frozen=True)
class _DenseConfig:
  """A `GenericLayer` that is not a `standard.GenericBlockConfig`."""

  dims: int

  def make(self, name: str | None = None) -> nn.Module:
    return _Dense(dims=self.dims, name=name)

  def architecture(self) -> str:
    return f"Dense({self.dims})"


class CoreModelConfigTest(absltest.TestCase):
  """Tests of the validation of `node_embedding_core_model.CoreModelConfig`."""

  def setUp(self):
    super().setUp()
    _, self.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )
    del self.schema.node_sets["N1"].features["label"]

  def _assert_projected_to(
      self, config: node_embedding_core_model.CoreModelConfig, dims: int
  ):
    config.make(self.schema)
    projected_schema = config.projected_schema(self.schema)
    self.assertEqual(
        set(projected_schema.node_sets), set(self.schema.node_sets)
    )
    for nodeset_schema in projected_schema.node_sets.values():
      self.assertEqual(nodeset_schema.features["embedding"].shape, (dims,))
    self.assertEqual(projected_schema.edge_sets, self.schema.edge_sets)

  def test_valid_pre_mlp(self):
    self._assert_projected_to(
        _core_model_config(standard.ingest_feature(8), gnn_dims=8), dims=8
    )
    self._assert_projected_to(
        _core_model_config(
            standard.GenericBlockConfig("L2AL4", dims=2), gnn_dims=8
        ),
        dims=8,
    )

  def test_projected_schema_with_edge_features(self):
    schema = copy.deepcopy(self.schema)
    schema.edge_sets["N1_to_N2"].features["w"] = schema_util.float32_embedding(
        shape=(3,)
    )
    config = _core_model_config(standard.ingest_feature(8), gnn_dims=8)
    projected = config.projected_schema(schema)
    self.assertEqual(
        projected.edge_sets["N1_to_N2"].features["embedding"].shape, (8,)
    )
    for edgeset_name, edgeset_schema in projected.edge_sets.items():
      if edgeset_name != "N1_to_N2":
        self.assertEmpty(edgeset_schema.features)

    # Edge embeddings whose projected dim mismatches gnn_dims must raise.
    matched_nodes_schema = schema_lib.GraphSchema(
        node_sets={
            "N1": schema_lib.NodeSchema(
                features={"f": schema_util.float32_embedding(shape=(8,))}
            ),
            "N2": schema_lib.NodeSchema(
                features={"f": schema_util.float32_embedding(shape=(8,))}
            ),
        },
        edge_sets={
            "N1_to_N2": schema_lib.EdgeSchema(
                source="N1",
                target="N2",
                features={"w": schema_util.float32_embedding(shape=(3,))},
            )
        },
    )
    with self.assertRaisesRegex(
        ValueError, "pre_mlp must project the embedding of edgeset 'N1_to_N2'"
    ):
      _core_model_config(standard.identity(), gnn_dims=8).make(
          matched_nodes_schema
      )

  def test_pre_mlp_not_generic_block(self):
    self._assert_projected_to(
        _core_model_config(
            _DenseConfig(dims=8),  # pyrefly: ignore[bad-argument-type]
            gnn_dims=8,
        ),
        dims=8,
    )

  def test_pre_mlp_dims_mismatch_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Got output shape \(4,\) for input shape"
    ):
      _core_model_config(standard.ingest_feature(4), gnn_dims=8).make(
          self.schema
      )

  def test_pre_mlp_without_projection_raises(self):
    with self.assertRaisesRegex(
        ValueError, "pre_mlp must project the embedding of nodeset"
    ):
      _core_model_config(standard.identity(), gnn_dims=64).make(self.schema)


class CoreModelTest(absltest.TestCase):

  def test_feature_values_are_only_dropped_in_training(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "N1": schema_lib.NodeSchema(
                features={"f": schema_util.float32_embedding(shape=(4,))}
            )
        },
        edge_sets={"e": schema_lib.EdgeSchema(source="N1", target="N1")},
    )
    features = jax.random.normal(jax.random.PRNGKey(0), (5, 4))
    seed_node_idxs = jnp.array([0, 2])

    def embed(
        features: jax.Array, drop_rate: float, training: bool
    ) -> np.ndarray:
      """Computes the embeddings of the seed nodes."""
      graph = jax_in_memory_graph_lib.JaxInMemoryGraph(
          node_sets={
              "N1": jax_in_memory_graph_lib.JaxInMemoryNodeSet(
                  features={"f": features}, num_nodes=5
              )
          },
          edge_sets={
              "e": jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
                  adjacency=jnp.array([[0, 1, 2, 4], [1, 2, 3, 4]])
              )
          },
      )
      config = dataclasses.replace(
          _core_model_config(
              _DenseConfig(dims=8),  # pyrefly: ignore[bad-argument-type]
              gnn_dims=8,
          ),
          drop_feature_values=graph_masking.DropNodeFeatureValuesConfig(
              nodeset="N1", drop_rate=drop_rate
          ),
      )
      core_model = config.make(schema)
      batch = (graph, seed_node_idxs)
      rngs = {
          "params": jax.random.PRNGKey(0),
          "dropout": jax.random.PRNGKey(1),
          "masking": jax.random.PRNGKey(2),
      }
      params = core_model.init(rngs, batch, training=True)
      return np.asarray(
          core_model.apply(
              params,
              batch,
              training=training,
              method=core_model.embed,
              rngs=rngs,
          )
      )

    # In inference, no value is dropped.
    np.testing.assert_array_equal(
        embed(features, drop_rate=1.0, training=False),
        embed(features, drop_rate=0.0, training=False),
    )
    # In training, the dropped values are replaced by their mean over the seed
    # nodes.
    seed_mean = jnp.broadcast_to(
        features[seed_node_idxs].mean(axis=0), features.shape
    )
    np.testing.assert_allclose(
        embed(features, drop_rate=1.0, training=True),
        embed(seed_mean, drop_rate=0.0, training=True),
        rtol=1e-5,
    )
    self.assertFalse(
        np.allclose(
            embed(features, drop_rate=1.0, training=True),
            embed(features, drop_rate=0.0, training=True),
        )
    )


def _untrained_model(
    graph: in_memory_graph_lib.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    sampling_width: int | None,
) -> node_embedding_model.NodeEmbeddingModel:
  """Returns a NodeEmbeddingModel on N1 with randomly initialized weights.

  The model is assembled from the same components as
  train_node_embedding_model, but without any training step.

  Args:
    graph: The toy classification graph.
    schema: The schema of graph, without the "label" feature.
    sampling_width: Number of neighbors sampled per hop. If None, uses
      max_degree + 1 so 1-hop sampling is deterministic.

  Returns:
    An untrained NodeEmbeddingModel.
  """
  dims = 8
  if sampling_width is None:
    max_degree = max(
        int(np.max(np.bincount(edgeset.adjacency.ravel())))
        for edgeset in graph.edge_sets.values()
    )
    sampling_width = max_degree + 1
  hparams = node_embedding_model.HParam(
      batch_size=8,
      node_embedding_dim=dims,
      num_layers=1,
      num_sampling_hops=1,
      sampling_width=sampling_width,
  )
  train_dataset, _ = node_prediction_dataset.prepare_datasets(
      graph=graph,
      valid_graph=None,  # pyrefly: ignore[bad-argument-type]
      schema=schema,
      target_nodeset="N1",
      random_seed=hparams.random_seed,
      batch_size=hparams.batch_size,
      num_sampling_hops=hparams.num_sampling_hops,
      sampling_width=hparams.sampling_width,
      verbose=0,
      graph_format=dataset.GraphFormat.AUTO,
      validation_ratio=0.1,
      train_seed_nodes=None,
      valid_seed_nodes=None,
      temporal_sampling=False,
      nodeset_timestamp_features={},
      edgeset_timestamp_features={},
      num_valid_steps=None,
      cache_valid_dataset=False,
      cache_normalized_features=False,
      cache_normalized_features_device="device",
      sampling_plan=None,
      padding_margin=hparams.padding_margin,
      keep_raw_features=set(),
      target_column=None,
      text_embedder="nnlm-en-dim128",
  )
  live = train_dataset.get_live()

  core_model_config = _core_model_config(
      standard.ingest_feature(dims), gnn_dims=dims
  )
  core_model = core_model_config.make(train_dataset.generated_schema())
  sample, merge_offsets = next(iter(train_dataset.generate_jax()))
  model_params = core_model.init(
      {
          "params": jax.random.PRNGKey(0),
          "dropout": jax.random.PRNGKey(1),
          "masking": jax.random.PRNGKey(2),
      },
      (sample, merge_offsets["N1"][:-1]),
      training=True,
  )
  return node_embedding_model.NodeEmbeddingModel(
      node_embedding_model.ModelData(
          core_model_config=core_model_config,
          hparams=hparams,
          schema=schema,
          normalizer_config=live.normalizer.config,
          padding=live.padding,
          sampling_plan=live.sampling_plan,
          feature_stats=live.feature_stats,
          training_stats=node_prediction_model.TrainingStats(
              num_train_seed_nodes=train_dataset.num_nodes_in_seed_nodeset(),
              num_valid_seed_nodes=None,
              train_duration_seconds=0.0,
              num_skipped_train_samples=0,
          ),
          model_params=model_params,
      )
  )


def _model_inputs(tf_sample) -> dict[str, tf.Tensor]:
  """Gets the TF graph dict of a graph sample without the non model inputs."""
  return {
      key: value
      for key, value in tf_io.tf_graph_to_tf_graph_dict(tf_sample).items()
      if not key.endswith("#id")
  }


def _single_sample_padding(
    model: node_embedding_model.NodeEmbeddingModel,
    graph: in_memory_graph_lib.InMemoryGraph,
    seed_node_idxs: list[int],
    num_draws: int = 5,
) -> padding_lib.Padding:
  """Returns a padding that fits a single sample, but not a merged pair."""
  data = model.data()
  assert data.sampling_plan is not None
  sampler = in_memory_sampler_lib.create_sampler(
      graph=graph,
      plan=data.sampling_plan,
      schema=data.schema,
      batch_size=len(seed_node_idxs),
  )
  samples = []
  for _ in range(num_draws):
    samples.extend(sampler.sample(np.asarray(seed_node_idxs)))

  node_sets = {
      name: padding_lib.NodeSetPadding(
          num_nodes=max(s.node_sets[name].num_nodes for s in samples) + 1
      )
      for name in data.schema.node_sets
  }
  edge_sets = {
      name: padding_lib.EdgeSetPadding(
          num_edges=max(s.edge_sets[name].num_edges() for s in samples) + 1
      )
      for name in data.schema.edge_sets
  }
  return padding_lib.Padding(node_sets=node_sets, edge_sets=edge_sets)


def _filter_graph_to_schema(
    graph: in_memory_graph_lib.InMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> in_memory_graph_lib.InMemoryGraph:
  """Returns a shallow copy of `graph` keeping only features in `schema`."""
  node_sets = {
      name: in_memory_graph_lib.InMemoryNodeSet(
          num_nodes=graph.node_sets[name].num_nodes,
          features={
              feat_name: graph.node_sets[name].features[feat_name]
              for feat_name in node_schema.features
          },
      )
      for name, node_schema in schema.node_sets.items()
  }
  edge_sets = {
      name: in_memory_graph_lib.InMemoryEdgeSet(
          adjacency=graph.edge_sets[name].adjacency,
          features={
              feat_name: graph.edge_sets[name].features[feat_name]
              for feat_name in edge_schema.features
          },
      )
      for name, edge_schema in schema.edge_sets.items()
  }
  return in_memory_graph_lib.InMemoryGraph(
      node_sets=node_sets, edge_sets=edge_sets
  )


class NodeEmbeddingModelUntrainedTest(parameterized.TestCase):
  """End-to-end tests of `NodeEmbeddingModel` with random weights."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=300, num_n2_nodes=100, random_seed=0
    )
    del schema.node_sets["N1"].features["label"]
    cls.model = _untrained_model(cls.graph, schema, sampling_width=None)

  def test_predict(self):
    emb_subset = self.model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertEqual(emb_subset.shape, (3, 8))
    self.assertEqual(emb_subset.dtype, np.float32)
    self.assertTrue(np.all(np.isfinite(emb_subset)))

    num_n1 = self.graph.node_sets["N1"].num_nodes
    emb_all = self.model.predict(self.graph, verbose=0)
    self.assertEqual(emb_all.shape, (num_n1, 8))
    np.testing.assert_allclose(emb_subset, emb_all[:3], atol=1e-5)

  def test_predict_batch_splits_oversized_batches(self):
    out_degrees = np.bincount(self.graph.edge_sets["N1_to_N2"].adjacency[0])
    seed_node_idxs = [int(i) for i in np.argsort(out_degrees)[-4:]]
    data = self.model.data()
    original_padding = data.padding
    data.padding = _single_sample_padding(
        self.model, self.graph, seed_node_idxs
    )
    try:
      batches = list(
          self.model.predict_batch(
              self.graph, seed_node_idxs=seed_node_idxs, verbose=0
          )
      )
    finally:
      data.padding = original_padding

    self.assertLen(batches, len(seed_node_idxs))
    for batch in batches:
      self.assertIsInstance(batch, node_embedding_model.BatchEmbedding)
      assert batch.batch_seed_node_idxs is not None
      self.assertLen(batch.batch_seed_node_idxs, 1)
      self.assertEqual(batch.embeddings.shape, (1, 8))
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
  def test_predict_batch_array_type(
      self, to_host: bool, expected_type: type[Any]
  ):
    batches = list(
        self.model.predict_batch(
            self.graph, seed_node_idxs=[0, 1, 2], verbose=0, to_host=to_host
        )
    )
    self.assertNotEmpty(batches)
    for batch in batches:
      self.assertIsInstance(batch.embeddings, expected_type)

  def test_cached_normalized_features_match_uncached(self):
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

    # 101 seeds is not a multiple of the batch size (8), and `self.graph` still
    # contains the excluded "label" feature.
    with unittest.mock.patch.object(
        node_embedding_model.NodeEmbeddingModel,
        "_should_cache_normalized_features",
        return_value=True,
    ):
      emb_cached = self.model.predict(
          self.graph, seed_node_idxs=np.arange(101), verbose=0
      )
      eval_cached = self.model.evaluate(self.graph, verbose=0)
    with unittest.mock.patch.object(
        node_embedding_model.NodeEmbeddingModel,
        "_should_cache_normalized_features",
        return_value=False,
    ):
      emb_uncached = self.model.predict(
          self.graph, seed_node_idxs=np.arange(101), verbose=0
      )
      eval_uncached = self.model.evaluate(self.graph, verbose=0)

    self.assertEqual(emb_cached.shape, (101, 8))
    np.testing.assert_allclose(emb_cached, emb_uncached, atol=1e-5)
    self.assertEqual(eval_cached.num_examples, eval_uncached.num_examples)
    assert eval_cached.loss is not None and eval_uncached.loss is not None
    self.assertAlmostEqual(eval_cached.loss, eval_uncached.loss, places=5)

  def test_embed_nodes_in_random_order(self):
    node_embeddings = self.model._embed_nodes_in_random_order(
        self.graph, max_duration=None, random_seed=1, verbose=0
    )
    np.testing.assert_array_equal(node_embeddings.node_idxs, np.arange(300))
    # The sampling of the model is deterministic.
    np.testing.assert_allclose(
        node_embeddings.embeddings,
        self.model.predict(self.graph, np.arange(300), verbose=0),
        atol=1e-5,
    )

  def test_embed_nodes_in_random_order_with_max_duration(self):
    with self.assertLogs(level="WARNING"):
      node_embeddings = self.model._embed_nodes_in_random_order(
          self.graph, max_duration=0.0, random_seed=1, verbose=0
      )
    # Only the nodes of the first batch are embedded.
    node_idxs = node_embeddings.node_idxs
    self.assertLen(node_idxs, 8)
    np.testing.assert_array_equal(node_idxs, np.unique(node_idxs))
    self.assertFalse(np.array_equal(node_idxs, np.arange(8)))
    np.testing.assert_allclose(
        node_embeddings.embeddings,
        self.model.predict(self.graph, node_idxs, verbose=0),
        atol=1e-5,
    )

  def test_evaluate(self):
    eval_res = self.model.evaluate(
        self.graph, seed_node_idxs=[0, 1, 2, 3], verbose=0
    )
    self.assertEqual(eval_res.num_examples, 4)
    assert eval_res.loss is not None
    self.assertTrue(np.isfinite(eval_res.loss))
    for metric_key in (
        "recon_loss",
        "var_loss",
        "cov_loss",
        "total_loss",
        "recon_cosine",
        "recon_relative_error",
        "embedding_rank_ratio",
        "target_rank_ratio",
    ):
      self.assertTrue(np.isfinite(eval_res.user_metrics[metric_key]))
    self.assertBetween(eval_res.user_metrics["recon_cosine"], -1.0, 1.0)
    self.assertGreaterEqual(eval_res.user_metrics["recon_relative_error"], 0.0)
    for metric_key in ("embedding_rank_ratio", "target_rank_ratio"):
      self.assertBetween(eval_res.user_metrics[metric_key], 0.0, 1.0 + 1e-5)

  def test_evaluate_without_examples_raises(self):
    with self.assertRaisesRegex(ValueError, "No examples to evaluate"):
      self.model.evaluate_generator(iter([]), verbose=0)

  def test_predict_on_graph_sample_batch(self):
    sampling_plan = self.model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=sampling_plan,
        schema=self.model.data().schema,
        batch_size=5,
    )
    samples = [sampler.sample(0), sampler.sample(1)]
    embeddings = self.model.predict_on_graph_sample_batch(samples)
    # By convention, the seed node is the first node of the target nodeset of a
    # graph sample.
    expected = np.concatenate(
        [self.model.predict(sample, [0], verbose=0) for sample in samples]
    )
    self.assertEqual(embeddings.shape, (2, 8))
    np.testing.assert_allclose(embeddings, expected, atol=1e-5)

  @parameterized.parameters(
      ("TF_GRAPH", None),
      ("TF_GRAPH_DICT", None),
      ("TF_GRAPH", 1),
      ("TF_GRAPH_DICT", 1),
  )
  def test_to_tensorflow_function(
      self, input_format: str, batch_size: int | None
  ):
    consume_tf_graph_dict = input_format == "TF_GRAPH_DICT"
    schema = self.model.data().schema
    sampling_plan = self.model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=sampling_plan,
        schema=schema,
        batch_size=5,
    )
    sample_1 = _filter_graph_to_schema(sampler.sample(0), schema)
    sample_2 = _filter_graph_to_schema(sampler.sample(1), schema)
    tf_sample_1 = tf_io.graph_to_tf_graph(sample_1, schema=schema)
    tf_sample_2 = tf_io.graph_to_tf_graph(sample_2, schema=schema)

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

    tf_embed_fn = self.model.to_tensorflow_function(
        input_format=input_format, batch_size=batch_size
    )
    emb_sample_1 = tf_embed_fn(**kwargs_call_1)

    expected_1 = self.model.predict(sample_1, [0], verbose=0)
    expected_2 = self.model.predict(sample_2, [0], verbose=0)
    np.testing.assert_allclose(emb_sample_1.numpy(), expected_1, atol=1e-5)

    with tempfile.TemporaryDirectory() as tmpdir:
      tf.saved_model.save(tf_embed_fn, tmpdir)
      loaded = tf.saved_model.load(tmpdir)
      loaded_1 = loaded(**kwargs_call_1)
      loaded_2 = loaded(**kwargs_call_2)

    self.assertIn("serving_default", loaded.signatures)
    if consume_tf_graph_dict:
      input_names = [
          t.name for t in loaded.signatures["serving_default"].inputs
      ]
      self.assertTrue(any("seed_node_idxs" in name for name in input_names))
      # The excluded "label" feature is not part of the serving signature.
      self.assertFalse(any("label" in name for name in input_names))

    np.testing.assert_allclose(loaded_1.numpy(), expected_1, atol=1e-5)
    np.testing.assert_allclose(loaded_2.numpy(), expected_2, atol=1e-5)

  def test_to_tensorflow_function_batch_size(self):
    schema = self.model.data().schema
    model = _untrained_model(self.graph, schema, sampling_width=2)
    sampling_plan = model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph, plan=sampling_plan, schema=schema, batch_size=5
    )
    samples = [
        _filter_graph_to_schema(sample, schema)
        for sample in sampler.sample([0, 1, 2])
    ]
    merger = merge_lib.GraphMerger(schema)
    merged_samples, offsets = merger(samples)
    kwargs_call = {
        "graph": tf_io.graph_to_tf_graph(merged_samples, schema=schema),
        "seed_node_idxs": tf.constant(offsets["N1"][:-1], dtype=tf.int32),
    }

    tf_embed_fn = model.to_tensorflow_function(
        input_format="TF_GRAPH", batch_size=3
    )
    embeddings = tf_embed_fn(**kwargs_call)
    expected = np.concatenate(
        [model.predict(sample, [0], verbose=0) for sample in samples]
    )
    np.testing.assert_allclose(embeddings.numpy(), expected, atol=1e-5)

    # Three graph samples do not fit in the padding of one.
    tf_embed_fn = model.to_tensorflow_function(
        input_format="TF_GRAPH", batch_size=1
    )
    with self.assertRaises(tf.errors.InvalidArgumentError):
      tf_embed_fn(**kwargs_call)

  def test_to_tensorflow_function_serialized_tfgnn_graphs(self):
    schema = self.model.data().schema
    sampling_plan = self.model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=sampling_plan,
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
    expected = np.concatenate(
        [self.model.predict(sample, [0], verbose=0) for sample in samples],
        axis=0,
    )

    tf_embed_fn = self.model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS"
    )
    embeddings = tf_embed_fn(serialized_samples)
    self.assertEqual(embeddings.shape.as_list(), list(expected.shape))
    np.testing.assert_allclose(embeddings.numpy(), expected, atol=1e-5)

    # The serialized graph samples are run one at a time.
    with self.assertRaisesRegex(ValueError, "batch_size must be None or 1"):
      self.model.to_tensorflow_function(
          input_format="SERIALIZED_TFGNN_GRAPHS", batch_size=2
      )

    with tempfile.TemporaryDirectory() as tmpdir:
      tf.saved_model.save(tf_embed_fn, tmpdir)
      loaded = tf.saved_model.load(tmpdir)
      loaded_embeddings = loaded(serialized_samples)

    self.assertIn("serving_default", loaded.signatures)
    input_names = [t.name for t in loaded.signatures["serving_default"].inputs]
    self.assertTrue(any("examples" in name for name in input_names))
    np.testing.assert_allclose(loaded_embeddings.numpy(), expected, atol=1e-5)

  def test_to_tensorflow_saved_model(self):
    schema = self.model.data().schema
    sampling_plan = self.model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=self.graph,
        plan=sampling_plan,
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
    expected = np.concatenate(
        [self.model.predict(sample, [0], verbose=0) for sample in samples],
        axis=0,
    )

    path = self.create_tempdir().full_path
    self.model.to_tensorflow_saved_model(path, output_name="embeddings")
    loaded = tf.saved_model.load(path)

    self.assertEqual(list(loaded.signatures.keys()), ["serving_default"])
    signature = loaded.signatures["serving_default"]
    self.assertEqual(
        signature.structured_input_signature,
        ((), {"examples": tf.TensorSpec([None], tf.string, name="examples")}),
    )
    self.assertEqual(list(signature.structured_outputs), ["embeddings"])
    self.assertEqual(
        signature.structured_outputs["embeddings"].shape.as_list(), [None, 8]
    )
    embeddings = signature(examples=serialized_samples)["embeddings"]
    np.testing.assert_allclose(embeddings.numpy(), expected, atol=1e-5)

  def test_to_tensorflow_function_deprecated_consume_tf_graph_dict(self):
    schema = self.model.data().schema
    sampling_plan = self.model.data().sampling_plan
    assert sampling_plan is not None
    sample = _filter_graph_to_schema(
        in_memory_sampler_lib.create_sampler(
            graph=self.graph,
            plan=sampling_plan,
            schema=schema,
            batch_size=5,
        ).sample(0),
        schema,
    )
    tf_sample = tf_io.graph_to_tf_graph(sample, schema=schema)
    expected = self.model.predict(sample, [0], verbose=0)

    tf_embed_fn = self.model.to_tensorflow_function(consume_tf_graph_dict=True)
    embeddings = tf_embed_fn(
        **_model_inputs(tf_sample),
        seed_node_idxs=tf.constant([0]),
    )
    np.testing.assert_allclose(embeddings.numpy(), expected, atol=1e-5)

    with self.assertRaisesRegex(ValueError, "cannot be set at the same time"):
      self.model.to_tensorflow_function(
          input_format="TF_GRAPH", consume_tf_graph_dict=True
      )

  def test_extract_serving_schemata(self):
    with unittest.mock.patch.object(self.model.metadata, "uuid", "test-uuid"):
      signature, pred_schema = self.model._extract_serving_schemata()
    self.assertEqual(
        pred_schema, {"type": "array", "items": {"type": "number"}}
    )
    self.assertEqual(signature["title"], "NodeEmbedding_N1_test-uuid")
    (input_graph,) = signature["x-google-gnn-input-graphs"]
    self.assertEqual(input_graph["input_node"], "N1")
    self.assertNotEmpty(input_graph["sampling_plan"])
    self.assertIn("seed_node_idxs", signature["required"])
    self.assertIn("seed_node_idxs", signature["properties"])

  def test_describe(self):
    with unittest.mock.patch.object(
        node_embedding_model.report,
        "get_common_tabs",
        wraps=node_embedding_model.report.get_common_tabs,
    ) as mock_get_common_tabs:
      html_str = self.model.describe()._repr_html_()
    self.assertEqual(
        mock_get_common_tabs.call_args.kwargs["normalizer_configs"],
        {"Default": self.model.data().normalizer_config},
    )
    self.assertIn("<tr><td>Excluded features</td><td>None</td></tr>", html_str)
    for section in (
        "Objective",
        "Unsupervised Node Embedding",
        "<tr><td>Mode</td><td>MAE</td></tr>",
        "Schema",
        "Architecture",
        "Padding",
    ):
      self.assertIn(section, html_str)

  def test_save_and_load(self):
    expected = self.model.predict(self.graph, [0, 1, 2], verbose=0)
    with tempfile.TemporaryDirectory() as tmpdir:
      save_dir = os.path.join(tmpdir, "model")
      self.model.save(save_dir)
      loaded = common_lib.load_model(save_dir)
    assert isinstance(loaded, node_embedding_model.NodeEmbeddingModel)
    self.assertEqual(loaded.target_nodeset, "N1")
    self.assertIsNotNone(self.model.metadata.uuid)
    self.assertEqual(self.model.metadata.uuid, loaded.metadata.uuid)
    test_util.assert_are_equal(self, self.model.data(), loaded.data())
    test_util.assert_are_equal(
        self,
        self.model._get_live().normalized_schema,
        loaded._get_live().normalized_schema,
    )
    np.testing.assert_allclose(
        loaded.predict(self.graph, [0, 1, 2], verbose=0),
        expected,
        atol=1e-6,
    )


# Training arguments for fast unit tests.
RAPID_TRAINING_KWARGS: dict[str, Any] = {
    "num_train_steps": 4,
    "valid_every_n_steps": 4,
    "num_valid_steps": 2,
    "batch_size": 4,
    "sampling_width": 30,
    "num_sampling_hops": 1,
    "padding_margin": 2.0,
    "node_embedding_dim": 8,
    "num_layers": 1,
    "evaluate_final_model": False,
    "fast_compile": True,
    "verbose": 0,
}


def _strip_all_raw_features(
    graph: in_memory_graph_lib.InMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> tuple[in_memory_graph_lib.InMemoryGraph, schema_lib.GraphSchema]:
  """Returns a copy of `(graph, schema)` keeping only `PRIMARY_ID` features."""
  node_sets = {}
  node_schemas = {}
  for nodeset_name, nodeset_schema in schema.node_sets.items():
    nodeset = graph.node_sets[nodeset_name]
    feature_schemas = {
        k: copy.deepcopy(v)
        for k, v in nodeset_schema.features.items()
        if v.semantic == schema_lib.FeatureSemantic.PRIMARY_ID
    }
    node_schemas[nodeset_name] = schema_lib.NodeSchema(features=feature_schemas)
    node_sets[nodeset_name] = in_memory_graph_lib.InMemoryNodeSet(
        num_nodes=nodeset.num_nodes,
        features={k: nodeset.features[k] for k in feature_schemas},
    )
  return (
      in_memory_graph_lib.InMemoryGraph(
          node_sets=node_sets, edge_sets=dict(graph.edge_sets)
      ),
      schema_lib.GraphSchema(
          node_sets=node_schemas, edge_sets=copy.deepcopy(schema.edge_sets)
      ),
  )


class WarnOnSuspiciousFeaturesTest(parameterized.TestCase):
  """Tests of `_warn_on_suspicious_features`."""

  def setUp(self):
    super().setUp()
    _, self.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )

  @parameterized.parameters("labels", "ad_labels", "LABELS")
  def test_warns_on_label_like_nodeset_feature(self, feature_name):
    features = self.schema.node_sets["N1"].features
    features[feature_name] = features.pop("label")
    with log.capture_logs() as logs:
      node_embedding_train._warn_on_suspicious_features(self.schema)
    self.assertLen(logs, 1)
    self.assertEqual(logs[0].severity, log.Severity.WARNING)
    self.assertIn(f"N1.{feature_name}", logs[0].text)

  def test_does_not_warn_without_label_like_feature(self):
    del self.schema.node_sets["N1"].features["label"]
    with log.capture_logs() as logs:
      node_embedding_train._warn_on_suspicious_features(self.schema)
    self.assertEmpty(logs)

  def test_does_not_warn_on_non_input_feature(self):
    self.schema.node_sets["N1"].features[
        "label"
    ].semantic = schema_lib.FeatureSemantic.UNKNOWN
    with log.capture_logs() as logs:
      node_embedding_train._warn_on_suspicious_features(self.schema)
    self.assertEmpty(logs)

  def test_warns_on_edgeset_label_feature_only(self):
    del self.schema.node_sets["N1"].features["label"]
    self.schema.edge_sets["N1_to_N2"].features = {
        "weight": schema_util.float32_numerical(),
        "edge_label": schema_util.int64_categorical(),
    }
    with log.capture_logs() as logs:
      node_embedding_train._warn_on_suspicious_features(self.schema)
    self.assertLen(logs, 1)
    self.assertIn("N1_to_N2.edge_label", logs[0].text)
    self.assertNotIn("N1_to_N2.weight", logs[0].text)


class NodeEmbeddingTrainTest(parameterized.TestCase):
  """Tests of `train_node_embedding_model`."""

  def setUp(self):
    super().setUp()
    self.graph, self.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )

  @parameterized.parameters(-1, 2**63)
  def test_invalid_random_seed_fails_before_dataset_preparation(
      self, random_seed
  ):
    with unittest.mock.patch.object(
        node_embedding_train.node_prediction_dataset, "prepare_datasets"
    ) as prepare_datasets:
      with self.assertRaisesRegex(ValueError, "random_seed"):
        node_embedding_train.train_node_embedding_model(
            self.graph,
            self.schema,
            target_nodeset="N1",
            exclude_features={"N1": ["label"]},
            random_seed=random_seed,
            **RAPID_TRAINING_KWARGS,
        )
    prepare_datasets.assert_not_called()

  def test_train_predict_evaluate_and_save_load(self):
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "evaluate_final_model": True,
    }
    with unittest.mock.patch.object(
        jax.random, "PRNGKey", wraps=jax.random.PRNGKey
    ) as prng_key:
      model = node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features={"N1": ["label"]},
          random_seed=7,
          **training_kwargs,
      )
    # The seed initializes the random generator of the training.
    prng_key.assert_any_call(7)
    self.assertIsInstance(model, node_embedding_model.NodeEmbeddingModel)
    self.assertEqual(model.data().hparams.random_seed, 7)
    self.assertEqual(model.target_nodeset, "N1")
    self.assertEqual(model.embedding_dim, 8)
    self.assertEqual(
        model.data().hparams.architecture, common_lib.Architecture.MT_ALBIS
    )
    self.assertEqual(
        node_embedding_model.HParam().architecture,
        common_lib.Architecture.MT_ALBIS,
    )
    self.assertEqual(model.data().excluded_features, {"N1": ["label"]})
    self.assertNotIn("label", model.data().schema.node_sets["N1"].features)
    self.assertIsNotNone(model.data().final_evaluation)
    self.assertIsNotNone(model.metadata.trainig_logs)

    with log.capture_logs(log_info=True) as captured_infer_logs:
      embeddings = model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertTrue(
        any(
            "...Tracing inference model" in msg.text
            for msg in captured_infer_logs
        )
    )
    self.assertEqual(embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

    eval_res = model.evaluate(
        self.graph, seed_node_idxs=[0, 1, 2, 3], verbose=0
    )
    self.assertEqual(eval_res.num_examples, 4)
    for metric_key in ("total_loss", "recon_cosine", "embedding_rank_ratio"):
      self.assertTrue(np.isfinite(eval_res.user_metrics[metric_key]))

    self.assertIn("Training", model.describe()._repr_html_())
    self.assertIn(
        "<tr><td>Excluded features</td><td>N1: label</td></tr>",
        model.describe()._repr_html_(),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      save_dir = os.path.join(tmpdir, "model")
      model.save(save_dir)
      loaded = common_lib.load_model(save_dir)
    assert isinstance(loaded, node_embedding_model.NodeEmbeddingModel)
    self.assertEqual(loaded.data().excluded_features, {"N1": ["label"]})
    np.testing.assert_allclose(
        loaded.predict(self.graph, [0, 1, 2], verbose=0),
        embeddings,
        atol=1e-6,
    )
    with self.assertRaisesRegex(ValueError, "only supported for DAE"):
      model.predict_reconstruction_errors(self.graph, [0, 1, 2], verbose=0)

  @parameterized.named_parameters(
      ("name", "dae"),
      ("enum", common_lib.NodeEmbeddingMode.DAE),
      (
          "config",
          node_embedding_model.NodeEmbeddingDAEHParam(
              neighbor_hop_weights=[2.0]
          ),
      ),
  )
  def test_dae_mode(self, mode):
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "evaluate_final_model": True,
    }
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        mode=mode,
        **training_kwargs,
    )
    core_model_config = model.data().core_model_config
    algorithm = core_model_config.algorithm
    assert isinstance(algorithm, graphdae.GraphDAEConfig)
    mode_config = model.data().hparams.mode
    assert isinstance(
        mode_config, node_embedding_model.NodeEmbeddingDAEHParam
    )
    self.assertEqual(
        algorithm.neighbor_hop_weights, mode_config.neighbor_hop_weights
    )
    self.assertEqual(
        core_model_config.drop_feature_values.drop_rate,
        mode_config.feature_drop_rate,
    )
    self.assertEqual(model.target_nodeset, "N1")
    self.assertEqual(model.embedding_dim, 8)
    self.assertIsNotNone(model.data().final_evaluation)

    embeddings = model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

    eval_res = model.evaluate(
        self.graph, seed_node_idxs=[0, 1, 2, 3], verbose=0
    )
    for metric_key in ("total_loss", "recon_cosine", "embedding_rank_ratio"):
      self.assertTrue(np.isfinite(eval_res.user_metrics[metric_key]))
    self.assertIn(
        "<tr><td>Mode</td><td>DAE</td></tr>",
        model.describe()._repr_html_(),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      save_dir = os.path.join(tmpdir, "model")
      model.save(save_dir)
      loaded = common_lib.load_model(save_dir)
    assert isinstance(loaded, node_embedding_model.NodeEmbeddingModel)
    test_util.assert_are_equal(
        self, loaded.data().hparams.mode, model.data().hparams.mode
    )
    np.testing.assert_allclose(
        loaded.predict(self.graph, [0, 1, 2], verbose=0),
        embeddings,
        atol=1e-6,
    )

    all_errors = model.predict_reconstruction_errors(self.graph, verbose=0)
    self.assertEqual(all_errors.shape, (self.graph.node_sets["N1"].num_nodes,))
    self.assertEqual(all_errors.dtype, np.float32)
    self.assertTrue(np.all(np.isfinite(all_errors) & (all_errors >= 0.0)))
    subset_errors = model.predict_reconstruction_errors(
        self.graph, [0, 1, 2], verbose=0
    )
    np.testing.assert_allclose(subset_errors, all_errors[[0, 1, 2]], rtol=1e-4)
    with unittest.mock.patch.object(
        model, "predict", autospec=True
    ) as mock_predict:
      reused_errors = model.predict_reconstruction_errors(
          self.graph, [0, 1, 2], embeddings=embeddings, verbose=0
      )
    mock_predict.assert_not_called()
    np.testing.assert_allclose(reused_errors, subset_errors, atol=1e-5)
    np.testing.assert_allclose(
        loaded.predict_reconstruction_errors(
            self.graph, [0, 1, 2], embeddings=embeddings, verbose=0
        ),
        subset_errors,
        atol=1e-5,
    )

  def test_mae_mode_config(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        mode=node_embedding_model.NodeEmbeddingMAEHParam(mask_rate=0.25),
        **RAPID_TRAINING_KWARGS,
    )
    core_model_config = model.data().core_model_config
    algorithm = core_model_config.algorithm
    assert isinstance(algorithm, graphmae.GraphMAEConfig)
    self.assertEqual(algorithm.mask_rate, 0.25)
    self.assertEqual(core_model_config.drop_feature_values.drop_rate, 0.0)
    # The mode configuration is serialized with the hyper-parameters.
    hparams = model.data().hparams
    test_util.assert_are_equal(
        self,
        node_embedding_model.HParam.from_json(  # pyrefly: ignore[missing-attribute]
            hparams.to_json()  # pyrefly: ignore[missing-attribute]
        ).mode,
        hparams.mode,
    )

  def test_warns_on_more_neighbor_hops_than_sampling_hops(self):
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "num_sampling_hops": 2,
    }

    def has_warning(mode: node_embedding_model.NodeEmbeddingModeHParam) -> bool:
      model = node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          mode=mode,
          **training_kwargs,
      )
      return any(
          msg.severity == log.Severity.WARNING
          and "Increase num_sampling_hops" in msg.text
          for msg in model.metadata.captured_logs or []
      )

    # Default 2 neighbor hops match num_sampling_hops=2 on heterogeneous graphs;
    # 3 neighbor hops exceed num_sampling_hops=2 and log a warning.
    self.assertTrue(
        has_warning(
            node_embedding_model.NodeEmbeddingDAEHParam(
                neighbor_hop_weights=[1.0, 0.5, 0.2]
            )
        )
    )
    self.assertFalse(
        has_warning(
            node_embedding_model.NodeEmbeddingDAEHParam(
                neighbor_hop_weights=[1.0, 0.5]
            )
        )
    )

  def test_resolve_mode(self):
    self.assertEqual(
        node_embedding_model.resolve_mode("MAE"),
        node_embedding_model.NodeEmbeddingMAEHParam(),
    )
    self.assertEqual(
        node_embedding_model.resolve_mode(common_lib.NodeEmbeddingMode.DAE),
        node_embedding_model.NodeEmbeddingDAEHParam(),
    )
    mode = node_embedding_model.NodeEmbeddingMAEHParam(mask_rate=0.1)
    self.assertIs(node_embedding_model.resolve_mode(mode), mode)
    self.assertEqual(mode.MODE, common_lib.NodeEmbeddingMode.MAE)
    self.assertEqual(
        node_embedding_model.NodeEmbeddingDAEHParam.MODE,
        common_lib.NodeEmbeddingMode.DAE,
    )

  @parameterized.parameters("MAE", "DAE")
  def test_core_model_config_serialization(self, mode: str):
    config = node_embedding_train.create_core_model_config(
        node_embedding_model.HParam(
            mode=node_embedding_model.resolve_mode(mode),
            node_embedding_dim=8,
            num_layers=1,
        ),
        target_nodeset="N1",
        max_timeseries_len=1,
    )
    test_util.assert_are_equal(
        self,
        node_embedding_core_model.CoreModelConfig.from_json(  # pyrefly: ignore[missing-attribute]
            config.to_json()  # pyrefly: ignore[missing-attribute]
        ),
        config,
    )
    self.assertEqual(config.algorithm.target_nodeset, "N1")
    self.assertEqual(config.algorithm.get_gnn_dims(), 8)
    self.assertIn("DropNodeFeatureValues(nodeset='N1'", config.architecture())

  def test_core_model_config_of_mae_mode(self):
    mode = node_embedding_model.NodeEmbeddingMAEHParam(
        mask_rate=0.3,
        drop_edge_rate=0.4,
        replace_rate=0.1,
        num_decoder_layers=2,
        scaled_cosine_error_alpha=1.5,
        variance_regularization_weight=0.6,
        covariance_regularization_weight=0.02,
        stop_gradient_target=False,
        regularize_input_embeddings=False,
        use_encoder_to_decoder=False,
    )
    config = node_embedding_train.create_core_model_config(
        node_embedding_model.HParam(
            mode=mode, node_embedding_dim=8, num_layers=3, norm="rms_norm"
        ),
        target_nodeset="N1",
        max_timeseries_len=1,
    )
    self.assertEqual(
        config.drop_feature_values,
        graph_masking.DropNodeFeatureValuesConfig(nodeset="N1", drop_rate=0.0),
    )
    algorithm = config.algorithm
    assert isinstance(algorithm, graphmae.GraphMAEConfig)
    self.assertEqual(algorithm.num_encoder_layers, 3)
    self.assertEqual(algorithm.norm, "rms_norm")
    self.assertEqual(algorithm.target_nodeset, "N1")
    self.assertEqual(algorithm.encoder_conv.dims, 8)
    self.assertEqual(algorithm.decoder_conv.dims, 8)
    self.assertEqual(
        algorithm.decoder_conv.embedding_feature, "latent_embedding"
    )
    self.assertEqual(algorithm.mask_rate, 0.3)
    self.assertEqual(algorithm.drop_edge_rate, 0.4)
    self.assertEqual(algorithm.replace_rate, 0.1)
    self.assertEqual(algorithm.num_decoder_layers, 2)
    self.assertEqual(algorithm.scaled_cosine_error_alpha, 1.5)
    self.assertEqual(algorithm.variance_regularization_weight, 0.6)
    self.assertEqual(algorithm.covariance_regularization_weight, 0.02)
    self.assertFalse(algorithm.stop_gradient_target)
    self.assertFalse(algorithm.regularize_input_embeddings)
    self.assertFalse(algorithm.use_encoder_to_decoder)

  def test_core_model_config_of_dae_mode(self):
    mode = node_embedding_model.NodeEmbeddingDAEHParam(
        clean_rate=0.1,
        full_mask_rate=0.2,
        feature_drop_rate=0.3,
        drop_edge_rate=0.4,
        neighbor_hop_weights=[0.5, 0.6, 0.7],
        variance_regularization_weight=0.8,
        covariance_regularization_weight=0.9,
    )
    config = node_embedding_train.create_core_model_config(
        node_embedding_model.HParam(
            mode=mode, node_embedding_dim=8, num_layers=3, norm="rms_norm"
        ),
        target_nodeset="N1",
        max_timeseries_len=1,
    )
    self.assertEqual(
        config.drop_feature_values,
        graph_masking.DropNodeFeatureValuesConfig(nodeset="N1", drop_rate=0.3),
    )
    algorithm = config.algorithm
    assert isinstance(algorithm, graphdae.GraphDAEConfig)
    self.assertEqual(algorithm.num_encoder_layers, 3)
    self.assertEqual(algorithm.norm, "rms_norm")
    self.assertEqual(algorithm.target_nodeset, "N1")
    self.assertEqual(algorithm.encoder_conv.dims, 8)
    self.assertEqual(algorithm.clean_rate, 0.1)
    self.assertEqual(algorithm.full_mask_rate, 0.2)
    self.assertEqual(algorithm.drop_edge_rate, 0.4)
    self.assertEqual(algorithm.neighbor_hop_weights, [0.5, 0.6, 0.7])
    self.assertEqual(algorithm.variance_regularization_weight, 0.8)
    self.assertEqual(algorithm.covariance_regularization_weight, 0.9)

  def test_unknown_mode_hparam_raises(self):
    with self.assertRaisesRegex(
        ValueError, "Unknown node embedding mode configuration"
    ):
      node_embedding_train.create_core_model_config(
          node_embedding_model.HParam(mode="MAE"),  # pyrefly: ignore[bad-argument-type]
          target_nodeset="N1",
          max_timeseries_len=1,
      )

  def test_hparam_serialization(self):
    hparams = node_embedding_model.HParam(
        mode=node_embedding_model.NodeEmbeddingDAEHParam(
            neighbor_hop_weights=[1.0, 0.5, 0.25], clean_rate=0.3
        )
    )
    test_util.assert_are_equal(
        self,
        node_embedding_model.HParam.from_json(  # pyrefly: ignore[missing-attribute]
            hparams.to_json()  # pyrefly: ignore[missing-attribute]
        ),
        hparams,
    )

  def test_default_mode_is_mae(self):
    self.assertEqual(
        node_embedding_model.HParam().mode,
        node_embedding_model.NodeEmbeddingMAEHParam(),
    )

  def test_unknown_mode_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown node embedding mode"):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          mode="NOT_A_MODE",
          **RAPID_TRAINING_KWARGS,
      )

  def test_analyze(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )
    analysis = model.analyze(
        self.graph,
        self.schema,
        num_clusters=3,
        num_projected_nodes=20,
        verbose=0,
    )
    self.assertEqual(analysis.target_nodeset, "N1")
    self.assertEqual(analysis.centroids.shape, (3, 8))
    np.testing.assert_array_equal(analysis.node_idxs, np.arange(60))
    self.assertEqual(analysis.cluster_idxs.shape, (60,))
    self.assertEqual(list(analysis.clusters.index), [0, 1, 2, "all"])
    self.assertLen(analysis.projection, 20)
    self.assertTrue(analysis.features["f1"].used_by_model)
    # The excluded label is analyzed with the semantic of the schema.
    self.assertFalse(analysis.features["label"].used_by_model)
    self.assertEqual(
        analysis.features["label"].semantic,
        self.schema.node_sets["N1"].features["label"].semantic,
    )
    self.assertIn("Visualization", analysis.html())

    # Without schema, the semantic of the excluded label is inferred.
    other = model.analyze(
        self.graph, num_clusters=3, num_projected_nodes=20, verbose=0
    )
    self.assertIn("label", other.features)
    # The analysis is deterministic.
    np.testing.assert_array_equal(other.centroids, analysis.centroids)
    np.testing.assert_array_equal(other.cluster_idxs, analysis.cluster_idxs)
    pd.testing.assert_frame_equal(other.projection, analysis.projection)

  def test_analyze_max_duration(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph, self.schema, target_nodeset="N1", **RAPID_TRAINING_KWARGS
    )
    with self.assertLogs(level="WARNING") as logs:
      analysis = model.analyze(
          self.graph,
          num_clusters=2,
          num_projected_nodes=20,
          max_duration=0.0,
          verbose=0,
      )
    self.assertIn("because max_duration was reached", "\n".join(logs.output))
    # Only the nodes of the first batch are analyzed.
    num_nodes = len(analysis.node_idxs)
    self.assertBetween(num_nodes, 2, 4)
    self.assertLen(np.unique(analysis.node_idxs), num_nodes)
    self.assertEqual(analysis.cluster_idxs.shape, (num_nodes,))
    self.assertEqual(list(analysis.projection.index), list(analysis.node_idxs))

  def test_analyze_validates_inputs_before_embedding(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph, self.schema, target_nodeset="N1", **RAPID_TRAINING_KWARGS
    )
    with unittest.mock.patch.object(
        model, "_embed_nodes_in_random_order"
    ) as embed_mock:
      with self.assertRaises(ValueError):
        model.analyze(self.graph, num_clusters=0, verbose=0)
      with self.assertRaises(ValueError):
        model.analyze(self.graph, num_clusters=61, verbose=0)
      with self.assertRaises(ValueError):
        model.analyze(self.graph, num_projected_nodes=0, verbose=0)
      with self.assertRaises(ValueError):
        model.analyze(self.graph, max_duration=-1.0, verbose=0)
      with self.assertRaises(ValueError):
        model.analyze(self.graph, random_seed=-1, verbose=0)
      embed_mock.assert_not_called()

  def test_warns_on_label_feature(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph, self.schema, target_nodeset="N1", **RAPID_TRAINING_KWARGS
    )
    self.assertTrue(
        any(
            msg.severity == log.Severity.WARNING and "N1.label" in msg.text
            for msg in model.metadata.captured_logs or []
        )
    )
    # The warning is shown in the "Logs" tab.
    self.assertIn("N1.label", model.describe()._repr_html_())

  def test_does_not_warn_on_excluded_label_feature(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )
    self.assertFalse(
        any(
            "N1.label" in msg.text for msg in model.metadata.captured_logs or []
        )
    )

  def test_exclude_features_prevents_label_leakage(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )
    # The embeddings do not depend on the excluded feature.
    corrupted_graph = copy.deepcopy(self.graph)
    corrupted_graph.node_sets["N1"].features["label"] = np.full_like(
        corrupted_graph.node_sets["N1"].features["label"], 999
    )
    np.testing.assert_allclose(
        model.predict(self.graph, [0, 1, 2], verbose=0),
        model.predict(corrupted_graph, [0, 1, 2], verbose=0),
        atol=1e-6,
    )

  @parameterized.parameters(0, False)
  def test_predict_and_evaluate_are_silent(self, verbose):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )
    with test_util.assert_no_output(self):
      model.predict(self.graph, [0, 1, 2], verbose=verbose)
      model.evaluate(self.graph, seed_node_idxs=[0, 1, 2, 3], verbose=verbose)

  def test_single_nodeset_infers_target_nodeset(self):
    num_nodes = self.graph.node_sets["N1"].num_nodes
    schema = schema_lib.GraphSchema(
        node_sets={"only": copy.deepcopy(self.schema.node_sets["N1"])},
        edge_sets={
            "next": schema_lib.EdgeSchema(
                source="only", target="only", features={}
            )
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={"only": copy.deepcopy(self.graph.node_sets["N1"])},
        edge_sets={
            "next": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [np.arange(num_nodes), np.roll(np.arange(num_nodes), -1)],
                    dtype=np.int64,
                ),
                features={},
            )
        },
    )
    model = node_embedding_train.train_node_embedding_model(
        graph, schema, exclude_features=["label"], **RAPID_TRAINING_KWARGS
    )
    self.assertEqual(model.target_nodeset, "only")
    self.assertNotIn(
        "pre_mlp_edge_",
        str(jax.tree_util.tree_structure(model.data().model_params)),
    )

  @parameterized.parameters(
      "hmpnn", "hgat", "graphsage", "gcn", "gat", "gatv2", "mtalbis"
  )
  def test_architectures(self, architecture: str):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        architecture=architecture,
        **RAPID_TRAINING_KWARGS,
    )
    embeddings = model.predict(self.graph, [0, 1], verbose=0)
    self.assertEqual(embeddings.shape, (2, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

  def test_valid_graph_and_manual_seed_nodes(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        valid_graph=self.graph,
        target_nodeset="N1",
        exclude_features=["label"],
        train_seed_nodes=list(range(20)),
        valid_seed_nodes=list(range(20, 30)),
        **RAPID_TRAINING_KWARGS,
    )
    self.assertEqual(model.data().training_stats.num_train_seed_nodes, 20)
    self.assertEqual(model.data().training_stats.num_valid_seed_nodes, 10)

  def test_checkpoint_every_n_minutes(self):
    work_dir = self.create_tempdir().full_path
    with unittest.mock.patch.object(
        node_embedding_train.flax_train,
        "train",
        wraps=node_embedding_train.flax_train.train,
    ) as mock_train:
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          work_dir=work_dir,
          checkpoint_every_n_minutes=3.5,
          **RAPID_TRAINING_KWARGS,
      )
    self.assertEqual(
        mock_train.call_args.kwargs["checkpoint_every_n_minutes"], 3.5
    )
    self.assertNotEmpty(
        os.listdir(os.path.join(work_dir, "checkpoint", "checkpoints"))
    )

  def test_automatic_batch_size_and_learning_rate(self):
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        num_train_steps=10,
        valid_every_n_steps=10,
        num_valid_steps=1,
        num_sampling_hops=1,
        sampling_width=5,
        node_embedding_dim=8,
        num_layers=1,
        evaluate_final_model=False,
        fast_compile=True,
        verbose=3,
    )
    hparams = model.data().hparams
    self.assertEqual(hparams.batch_size, 128)
    self.assertAlmostEqual(hparams.learning_rate, 5e-4)

  def test_batch_norm_statistics_are_updated_during_training(self):
    node_embedding_dim = RAPID_TRAINING_KWARGS["node_embedding_dim"]

    def preprocess_core_model_config(c):
      return dataclasses.replace(
          c,
          pre_mlp=standard.ingest_feature(
              node_embedding_dim, norm="batch_norm"
          ),
      )

    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        norm="batch_norm",
        experimental_preprocess_core_model_config=preprocess_core_model_config,
        **RAPID_TRAINING_KWARGS,
    )
    model_params = model.data().model_params
    assert model_params is not None
    running_means = [
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(
            model_params["batch_stats"]
        )
        if jax.tree_util.keystr(path).endswith("['mean']")
    ]
    self.assertNotEmpty(running_means)
    for running_mean in running_means:
      self.assertTrue(np.any(running_mean != 0.0))

    embeddings = model.predict(self.graph, [0, 1], verbose=0)
    self.assertEqual(embeddings.shape, (2, node_embedding_dim))

  def test_evaluate_final_model_with_cache_normalized_features(self):
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "cache_normalized_features": True,
        "evaluate_final_model": True,
    }
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **training_kwargs,
    )
    self.assertIsNotNone(model.data().final_evaluation)

  @parameterized.parameters("cnn", "transformer")
  def test_timeseries_features(self, timeseries_encoder: str):
    graph = copy.deepcopy(self.graph)
    schema = copy.deepcopy(self.schema)
    num_n1 = graph.node_sets["N1"].num_nodes
    assert num_n1 is not None
    schema.node_sets["N1"].features["ts_val"] = schema_util.float32_numerical(
        shape=(None,), is_timeseries=True, group="ts"
    )
    ts_data = np.empty(num_n1, dtype=object)
    for i in range(num_n1):
      ts_data[i] = np.array([float(i), float(i + 1)], dtype=np.float32)
    graph.node_sets["N1"].features["ts_val"] = ts_data

    model = node_embedding_train.train_node_embedding_model(
        graph,
        schema,
        target_nodeset="N1",
        exclude_features=["label"],
        timeseries_encoder=timeseries_encoder,
        timeseries_embedding_dim=8,
        **RAPID_TRAINING_KWARGS,
    )
    embeddings = model.predict(graph, [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

  def test_skipped_samples_warning_and_error(self):
    orig_prepare = node_embedding_train.node_prediction_dataset.prepare_datasets

    def mock_prepare_warn(*args, **kwargs):
      train_ds, valid_ds = orig_prepare(*args, **kwargs)
      train_ds.get_live().sample_generator.num_skipped_samples = 1
      return train_ds, valid_ds

    with unittest.mock.patch.object(
        node_embedding_train.node_prediction_dataset,
        "prepare_datasets",
        side_effect=mock_prepare_warn,
    ):
      training_kwargs: dict[str, Any] = {
          **RAPID_TRAINING_KWARGS,
          "num_train_steps": 10,
      }
      model_warn = node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          **training_kwargs,
      )
    self.assertEqual(
        model_warn.data().training_stats.num_skipped_train_samples, 1
    )
    self.assertTrue(
        any(
            msg.severity == log.Severity.WARNING
            and "Skipped 1 out of" in msg.text
            for msg in model_warn.metadata.captured_logs or []
        )
    )

    def mock_prepare_fail(*args, **kwargs):
      train_ds, valid_ds = orig_prepare(*args, **kwargs)
      train_ds.get_live().sample_generator.num_skipped_samples = 20
      return train_ds, valid_ds

    with (
        unittest.mock.patch.object(
            node_embedding_train.node_prediction_dataset,
            "prepare_datasets",
            side_effect=mock_prepare_fail,
        ),
        unittest.mock.patch.object(common_lib, "SKIPPED_SAMPLES_CHECK_STEP", 3),
    ):
      training_kwargs = {**RAPID_TRAINING_KWARGS, "num_train_steps": 10}
      with self.assertRaisesRegex(
          merge_lib.InsufficientPaddingError, r"Skipped 20 out of 32 training"
      ):
        node_embedding_train.train_node_embedding_model(
            self.graph,
            self.schema,
            target_nodeset="N1",
            exclude_features=["label"],
            **training_kwargs,
        )

  def test_missing_target_nodeset_raises(self):
    with self.assertRaisesRegex(
        ValueError, "`target_nodeset` must be specified"
    ):
      node_embedding_train.train_node_embedding_model(
          self.graph, self.schema, **RAPID_TRAINING_KWARGS
      )

  def test_unknown_target_nodeset_raises(self):
    with self.assertRaisesRegex(ValueError, "not found in schema"):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="unknown",
          **RAPID_TRAINING_KWARGS,
      )

  def test_target_nodeset_without_features_raises(self):
    graph, schema = _strip_all_raw_features(self.graph, self.schema)
    with self.assertRaisesRegex(ValueError, "has no input features"):
      node_embedding_train.train_node_embedding_model(
          graph, schema, target_nodeset="N1", **RAPID_TRAINING_KWARGS
      )

    # UNKNOWN-semantic features are not model inputs either.
    schema_with_unknown = copy.deepcopy(schema)
    graph_with_unknown = copy.deepcopy(graph)
    schema_with_unknown.node_sets["N1"].features["unknown_feat"] = (
        schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            semantic=schema_lib.FeatureSemantic.UNKNOWN,
        )
    )
    graph_with_unknown.node_sets["N1"].features["unknown_feat"] = (
        self.graph.node_sets["N1"].features["f3"]
    )
    with self.assertRaisesRegex(ValueError, "has no input features"):
      node_embedding_train.train_node_embedding_model(
          graph_with_unknown,
          schema_with_unknown,
          target_nodeset="N1",
          **RAPID_TRAINING_KWARGS,
      )

    # Excluding all input features of the target nodeset also raises in MAE.
    with self.assertRaisesRegex(ValueError, "has no input features"):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features=["label", "f1", "f3"],
          **RAPID_TRAINING_KWARGS,
      )

  def test_dae_featureless_target_nodeset_with_featured_neighbors(self):
    # Excluding all features of N1 leaves N2 featured: DAE trains on neighbors.
    model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label", "f1", "f3"],
        mode="DAE",
        **RAPID_TRAINING_KWARGS,
    )
    embeddings = model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

    # With no reachable features at all, DAE raises before dataset preparation.
    graph, schema = _strip_all_raw_features(self.graph, self.schema)
    schema.node_sets["N2"].features.clear()
    graph.node_sets["N2"].features.clear()
    with self.assertRaisesRegex(ValueError, "Neither the target nodeset"):
      node_embedding_train.train_node_embedding_model(
          graph, schema, target_nodeset="N1", mode="DAE", **RAPID_TRAINING_KWARGS
      )

  def test_hash_prefixed_feature_with_input_semantic_is_used(self):
    graph, schema = _strip_all_raw_features(self.graph, self.schema)
    schema.node_sets["N1"].features["#f3"] = copy.deepcopy(
        self.schema.node_sets["N1"].features["f3"]
    )
    graph.node_sets["N1"].features["#f3"] = self.graph.node_sets["N1"].features[
        "f3"
    ]
    model = node_embedding_train.train_node_embedding_model(
        graph, schema, target_nodeset="N1", **RAPID_TRAINING_KWARGS
    )
    embeddings = model.predict(graph, [0, 1], verbose=0)
    self.assertEqual(embeddings.shape, (2, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

  def test_temporal_training_no_target_nodeset_timestamp_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'N1' must have a creation time feature",
    ):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )

    temporal_graph, temporal_schema = (
        gen_test_graph.generate_temporal_in_memory_graph(include_e2=False)
    )
    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n1' must have a creation time feature",
    ):
      node_embedding_train.train_node_embedding_model(
          temporal_graph,
          temporal_schema,
          target_nodeset="n1",
          exclude_features=["timestamp"],
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )

    temporal_schema.node_sets["n1"].features[
        "timestamp"
    ].is_creation_time = False
    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n1' must have a creation time feature",
    ):
      node_embedding_train.train_node_embedding_model(
          temporal_graph,
          temporal_schema,
          target_nodeset="n1",
          time_aware=True,
          **RAPID_TRAINING_KWARGS,
      )

  def test_temporal_training_sampling_plan_mismatch_raises(self):
    temporal_graph, temporal_schema = (
        gen_test_graph.generate_temporal_in_memory_graph(include_e2=False)
    )
    non_temporal_plan = (
        sampling_config_lib.simple_sampling_config_to_sampling_plan(
            sampling_config_lib.SimpleSamplingConfig(
                seed_nodeset="n1",
                num_hops=1,
                hop_width=2,
                temporal_sampling=False,
            ),
            temporal_schema,
        )
    )
    with self.assertRaisesRegex(
        ValueError,
        "`sampling_plan.temporal_sampling` must match `time_aware`",
    ):
      node_embedding_train.train_node_embedding_model(
          temporal_graph,
          temporal_schema,
          target_nodeset="n1",
          time_aware=True,
          sampling_plan=non_temporal_plan,
          **RAPID_TRAINING_KWARGS,
      )

    temporal_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            temporal_sampling=True,
        ),
        temporal_schema,
    )
    with self.assertRaisesRegex(
        ValueError,
        "`sampling_plan.temporal_sampling` must match `time_aware`",
    ):
      node_embedding_train.train_node_embedding_model(
          temporal_graph,
          temporal_schema,
          target_nodeset="n1",
          time_aware=False,
          sampling_plan=temporal_plan,
          **RAPID_TRAINING_KWARGS,
      )

    model = node_embedding_train.train_node_embedding_model(
        temporal_graph,
        temporal_schema,
        target_nodeset="n1",
        time_aware=True,
        sampling_plan=temporal_plan,
        **RAPID_TRAINING_KWARGS,
    )
    test_util.assert_are_equal(self, model.data().sampling_plan, temporal_plan)

  def test_invalid_exclude_features_raises(self):
    with self.assertRaisesRegex(ValueError, "not found in schema"):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features={"unknown": ["label"]},
          **RAPID_TRAINING_KWARGS,
      )
    with self.assertRaisesRegex(
        ValueError,
        "Feature 'unknown_feat' in exclude_features not found in 'N1'",
    ):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features=["unknown_feat"],
          **RAPID_TRAINING_KWARGS,
      )
    with self.assertRaisesRegex(
        ValueError,
        "Feature 'unknown_feat' in exclude_features not found in 'N1'",
    ):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features={"N1": ["unknown_feat"]},
          **RAPID_TRAINING_KWARGS,
      )
    with self.assertRaisesRegex(ValueError, "not a bare string"):
      node_embedding_train.train_node_embedding_model(
          self.graph,
          self.schema,
          target_nodeset="N1",
          exclude_features="label",
          **RAPID_TRAINING_KWARGS,
      )

  def test_pbld_default_and_disabled(self):
    pbld_model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )
    no_pbld_model = node_embedding_train.train_node_embedding_model(
        self.graph,
        self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        pbld=False,
        **RAPID_TRAINING_KWARGS,
    )
    self.assertTrue(pbld_model.data().hparams.pbld)
    self.assertIsNotNone(
        pbld_model.data().core_model_config.embed_graph.feature_embedder.pbld
    )
    self.assertFalse(no_pbld_model.data().hparams.pbld)
    self.assertIsNone(
        no_pbld_model.data().core_model_config.embed_graph.feature_embedder.pbld
    )
    self.assertIn(
        "pbld",
        str(jax.tree_util.tree_structure(pbld_model.data().model_params)),
    )
    self.assertNotIn(
        "pbld",
        str(jax.tree_util.tree_structure(no_pbld_model.data().model_params)),
    )


class NodeEmbeddingGraphSamplesWithoutSamplingPlanTest(parameterized.TestCase):
  """Trains on already sampled graph samples without a `sampling_plan`."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.graph, cls.schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=60, num_n2_nodes=40
    )
    cls.sample = synthetic_lib.generate_synthetic_graph(
        cls.schema,
        synthetic_lib.SyntheticGraphConfig(num_nodes=5, num_edges=5),
    )
    cls.samples_path = os.path.join(tempfile.mkdtemp(), "samples@2.tfrecord")
    tf_graph_sample_lib.write_tfgnn_graphs(
        (cls.sample for _ in range(30)),
        cls.samples_path,
        schema=cls.schema,
        container_type="TF_RECORD",
    )
    cls.model = node_embedding_train.train_node_embedding_model(
        graph=cls.samples_path,
        valid_graph=cls.samples_path,
        schema=cls.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        **RAPID_TRAINING_KWARGS,
    )

  def test_no_sampling_plan_and_unknown_seed_counts(self):
    self.assertIsNone(self.model.data().sampling_plan)
    self.assertIsNone(self.model.data().training_stats.num_train_seed_nodes)
    self.assertIsNone(self.model.data().training_stats.num_valid_seed_nodes)

  def test_warning_in_logs(self):
    captured_logs = self.model.metadata.captured_logs
    self.assertIsNotNone(captured_logs)
    warnings = [
        message.text
        for message in captured_logs or []
        if message.severity == log.Severity.WARNING
        and "`sampling_plan`" in message.text
    ]
    self.assertNotEmpty(warnings)

  def test_describe(self):
    html_description = self.model.describe()._repr_html_()
    self.assertIn("The sampling plan is not available", html_description)

  def test_predict_and_evaluate_raise(self):
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      self.model.predict(self.graph, [0, 1, 2], verbose=0)
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      self.model.evaluate(self.graph, verbose=0)

  def test_predict_on_graph_sample_batch_and_evaluate_generator(self):
    embeddings = self.model.predict_on_graph_sample_batch([self.sample])
    self.assertEqual(embeddings.shape, (1, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

    eval_res = self.model.evaluate_generator(iter([self.sample] * 4), verbose=0)
    self.assertEqual(eval_res.num_examples, 4)

  def test_to_tensorflow_function(self):
    expected = self.model.predict_on_graph_sample_batch([self.sample])
    serialized_samples = tf.constant([
        tf_graph_sample_lib.graph_to_tfgnn_graph(
            self.sample, schema=self.model.data().schema
        ).SerializeToString()
    ])
    tf_embed_fn = self.model.to_tensorflow_function(
        input_format="SERIALIZED_TFGNN_GRAPHS"
    )
    embeddings = tf_embed_fn(serialized_samples)
    np.testing.assert_allclose(embeddings.numpy(), expected, atol=1e-5)

  def test_save_and_load(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      self.model.save(tmpdir)
      restored_model = common_lib.load_model(tmpdir)

    assert isinstance(restored_model, node_embedding_model.NodeEmbeddingModel)
    self.assertIsNone(restored_model.data().sampling_plan)
    with self.assertRaisesRegex(ValueError, "does not have a sampling plan"):
      restored_model.predict(self.graph, [0, 1, 2], verbose=0)

  def test_with_explicit_sampling_plan(self):
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="N1", num_hops=1, hop_width=2, reverse=True
        ),
        self.schema,
    )
    model = node_embedding_train.train_node_embedding_model(
        graph=self.samples_path,
        valid_graph=self.samples_path,
        schema=self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        sampling_plan=sampling_plan,
        **RAPID_TRAINING_KWARGS,
    )
    test_util.assert_are_equal(self, model.data().sampling_plan, sampling_plan)
    embeddings = model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))

  def test_with_explicit_simple_sampling_config(self):
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="N1", num_hops=1, hop_width=2, reverse=True
    )
    model = node_embedding_train.train_node_embedding_model(
        graph=self.samples_path,
        valid_graph=self.samples_path,
        schema=self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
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
    embeddings = model.predict(self.graph, [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))


class NodeEmbeddingGraphSnapshotsTest(absltest.TestCase):
  """Trains on the snapshots of a graph."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    graphs = []
    for index in range(5):
      graph, cls.schema = gen_test_graph.gen_toy_classification_dataset(
          num_n1_nodes=60, num_n2_nodes=40, random_seed=index
      )
      graphs.append(graph)
    cls.snapshots = graph_snapshots.GraphSnapshots(
        timestamps=100 * np.arange(5, dtype=np.int64),
        snapshot_ids=[f"snapshot_{index}" for index in range(5)],
        schema=cls.schema,
        graphs=graphs,
    )

  def test_train_on_lazy_snapshots_and_predict(self):
    path = self.create_tempdir().full_path
    graph_snapshots_io.write_graph_snapshots(self.snapshots, path)
    snapshots = graph_snapshots_io.read_graph_snapshots(path, lazy=True)
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "evaluate_final_model": True,
    }

    with unittest.mock.patch.object(
        node_prediction_dataset,
        "_split_train_valid_snapshots",
        wraps=node_prediction_dataset._split_train_valid_snapshots,
    ) as split_train_valid_snapshots:
      model = node_embedding_train.train_node_embedding_model(
          graph=snapshots,
          schema=snapshots.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          validation_ratio=0.4,
          **training_kwargs,
      )

    split_train_valid_snapshots.assert_called_once()
    self.assertIs(split_train_valid_snapshots.call_args.args[0], snapshots)
    self.assertEqual(split_train_valid_snapshots.call_args.args[1], 0.4)
    # The snapshots are sampled with the sampling plan of the model.
    self.assertIsNotNone(model.data().sampling_plan)
    self.assertIsNone(model.data().training_stats.num_train_seed_nodes)
    self.assertIsNotNone(model.data().final_evaluation)
    self.assertFalse(
        any(
            "`sampling_plan`" in message.text
            for message in model.metadata.captured_logs or []
        )
    )

    embeddings = model.predict(self.snapshots.graphs[-1], verbose=0)
    self.assertEqual(embeddings.shape, (60, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

  def test_train_on_the_snapshots_of_several_datasets(self):
    path = self.create_tempdir().full_path
    # Two datasets, with a snapshot each at timestamp 200.
    graph_snapshots_io.write_graph_snapshots(
        self.snapshots[:3], os.path.join(path, "a")
    )
    graph_snapshots_io.write_graph_snapshots(
        self.snapshots[2:], os.path.join(path, "b")
    )
    snapshots = graph_snapshots_io.read_graph_snapshots(
        path, multi=["a", "b"], lazy=True
    )
    np.testing.assert_array_equal(
        snapshots.timestamps, [0, 100, 200, 200, 300, 400]
    )

    model = node_embedding_train.train_node_embedding_model(
        graph=snapshots,
        schema=snapshots.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        validation_ratio=0.4,
        **RAPID_TRAINING_KWARGS,
    )

    embeddings = model.predict(snapshots.graphs[-1], verbose=0)
    self.assertEqual(embeddings.shape, (60, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

  def test_dae_mode_with_validation_snapshots(self):
    model = node_embedding_train.train_node_embedding_model(
        graph=self.snapshots[:3],
        valid_graph=self.snapshots[3:],
        schema=self.schema,
        target_nodeset="N1",
        exclude_features=["label"],
        mode="DAE",
        **RAPID_TRAINING_KWARGS,
    )
    self.assertEqual(
        model.data().hparams.mode.MODE, common_lib.NodeEmbeddingMode.DAE
    )
    embeddings = model.predict(self.snapshots.graphs[0], [0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))

  def test_seed_nodes_raise(self):
    with self.assertRaisesRegex(ValueError, "'train_seed_nodes'"):
      node_embedding_train.train_node_embedding_model(
          graph=self.snapshots,
          schema=self.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          train_seed_nodes=[0, 1, 2, 3],
          **RAPID_TRAINING_KWARGS,
      )

  def test_single_snapshot_without_validation_snapshots_raises(self):
    with self.assertRaisesRegex(ValueError, "Cannot split 1 values"):
      node_embedding_train.train_node_embedding_model(
          graph=self.snapshots[:1],
          schema=self.schema,
          target_nodeset="N1",
          exclude_features=["label"],
          **RAPID_TRAINING_KWARGS,
      )


class NodeEmbeddingTemporalAndTimeseriesTest(parameterized.TestCase):
  """Tests temporal (`time_aware=True`) and causal timeseries support."""

  def test_temporal_training_split_and_edge_timeseries(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False, include_edge_timeseries=True
    )
    # Non-monotonic creation times verify chronological train/valid splitting:
    # oldest nodes {1 (t=10), 3 (t=20)} -> train; newest {2 (t=30), 0 (t=40)} -> valid.
    graph.node_sets["n1"].features["timestamp"] = np.array(
        [40, 10, 30, 20], dtype=np.int64
    )

    captured_splits: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    orig_split = node_prediction_dataset.compute_train_and_valid_node_idxs

    def spy_split(*args, **kwargs):
      train_idxs, valid_idxs = orig_split(*args, **kwargs)
      captured_splits.append((train_idxs, valid_idxs))
      return train_idxs, valid_idxs

    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "batch_size": 2,
        "validation_ratio": 0.5,
        "evaluate_final_model": True,
    }
    with unittest.mock.patch.object(
        node_prediction_dataset,
        "compute_train_and_valid_node_idxs",
        side_effect=spy_split,
    ):
      model = node_embedding_train.train_node_embedding_model(
          graph=graph,
          schema=schema,
          target_nodeset="n1",
          time_aware=True,
          **training_kwargs,
      )

    self.assertLen(captured_splits, 1)
    train_idxs, valid_idxs = captured_splits[0]
    assert train_idxs is not None
    assert valid_idxs is not None
    self.assertCountEqual(train_idxs.tolist(), [1, 3])
    self.assertCountEqual(valid_idxs.tolist(), [0, 2])

    self.assertTrue(model.data().temporal_sampling)
    self.assertEqual(
        model.data().nodeset_timestamp_features, {"n1": "timestamp"}
    )
    self.assertEqual(
        model.data().edgeset_timestamp_features, {"e1": "timestamp"}
    )
    sampling_plan = model.data().sampling_plan
    assert sampling_plan is not None
    self.assertTrue(sampling_plan.temporal_sampling)
    self.assertIsNotNone(model.data().final_evaluation)

    embeddings = model.predict(graph, seed_node_idxs=[0, 1, 2, 3], verbose=0)
    self.assertEqual(embeddings.shape, (4, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))

    eval_res = model.evaluate(graph, seed_node_idxs=[0, 1, 2, 3], verbose=0)
    self.assertEqual(eval_res.num_examples, 4)

    with tempfile.TemporaryDirectory() as tmpdir:
      model.save(tmpdir)
      loaded = common_lib.load_model(tmpdir)
    assert isinstance(loaded, node_embedding_model.NodeEmbeddingModel)
    test_util.assert_are_equal(self, model.data(), loaded.data())
    np.testing.assert_allclose(
        loaded.predict(graph, seed_node_idxs=[0, 1, 2, 3], verbose=0),
        embeddings,
        atol=1e-6,
    )

  @parameterized.parameters("cnn", "transformer")
  def test_causal_timeseries_slicing_and_timedelta_embeddings(
      self, timeseries_encoder: str
  ):
    graph, schema = (
        gen_test_graph.generate_query_sensor_timeseries_in_memory_graph()
    )
    training_kwargs: dict[str, Any] = {
        **RAPID_TRAINING_KWARGS,
        "batch_size": 3,
    }
    model = node_embedding_train.train_node_embedding_model(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_nodeset="query",
        time_aware=True,
        timeseries_encoder=timeseries_encoder,
        timeseries_embedding_dim=8,
        **training_kwargs,
    )

    embeddings = model.predict(graph, seed_node_idxs=[0, 1, 2], verbose=0)
    self.assertEqual(embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(embeddings)))
    # Queries 0 (t=120) and 1 (t=180) see the same sensor prefix (t=100),
    # differentiated by their creation_time and timedelta (-20 vs -80).
    self.assertFalse(np.allclose(embeddings[0], embeddings[1]))

    # Mutating a future sensor event (t=300 -> t=250, reading 10.0 -> -5.0)
    # must not affect queries at t=120 and t=180, while changing t=350.
    future_modified_graph = copy.deepcopy(graph)
    future_modified_graph.node_sets["sensor"].features["time"][0] = np.array(
        [100, 250], dtype=np.int64
    )
    future_modified_graph.node_sets["sensor"].features["reading"][0] = np.array(
        [1.0, -5.0], dtype=np.float32
    )
    modified_embeddings = model.predict(
        future_modified_graph, seed_node_idxs=[0, 1, 2], verbose=0
    )
    np.testing.assert_allclose(
        modified_embeddings[:2], embeddings[:2], atol=1e-6
    )
    self.assertFalse(np.allclose(modified_embeddings[2], embeddings[2]))

    sampling_plan = model.data().sampling_plan
    assert sampling_plan is not None
    sampler = in_memory_sampler_lib.create_sampler(
        graph=graph,
        plan=sampling_plan,
        schema=schema,
        batch_size=3,
    )
    samples = sampler.sample(
        np.array([0, 1, 2]),
        seed_timestamps=np.array([120, 180, 350], dtype=np.int64),
    )
    sample_batch_embeddings = model.predict_on_graph_sample_batch(samples)
    np.testing.assert_allclose(sample_batch_embeddings, embeddings, atol=1e-5)

    eval_gen_res = model.evaluate_generator(iter(samples), verbose=0)
    self.assertEqual(eval_gen_res.num_examples, 3)

    eval_res = model.evaluate(graph, verbose=0)
    self.assertEqual(eval_res.num_examples, 3)

    with self.assertRaisesRegex(ValueError, "seed_timestamps"):
      model.to_tensorflow_function()

  @parameterized.parameters("MAE", "DAE")
  def test_edge_features_train_predict_and_exclude(self, mode: str):
    graph, schema = gen_test_graph.gen_toy_classification_dataset(
        num_n1_nodes=40, num_n2_nodes=20, random_seed=3
    )
    edgeset = graph.edge_sets["N1_to_N2"]
    rng = np.random.default_rng(7)
    edge_weights = rng.normal(size=(edgeset.num_edges(),)).astype(np.float32)
    edge_secret = rng.normal(size=(edgeset.num_edges(),)).astype(np.float32)
    graph = dataclasses.replace(
        graph,
        edge_sets={
            **graph.edge_sets,
            "N1_to_N2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=edgeset.adjacency,
                features={"w": edge_weights, "secret": edge_secret},
            ),
        },
    )
    schema = dataclasses.replace(
        schema,
        edge_sets={
            **schema.edge_sets,
            "N1_to_N2": schema_lib.EdgeSchema(
                source="N1",
                target="N2",
                features={
                    "w": schema_util.float32_numerical(shape=()),
                    "secret": schema_util.float32_numerical(shape=()),
                },
            ),
        },
    )
    if mode == "MAE":
      with self.assertRaisesRegex(
          ValueError, "Feature 'missing_edge_feat' in exclude_features"
      ):
        node_embedding_train.train_node_embedding_model(
            graph=graph,
            schema=schema,
            target_nodeset="N1",
            exclude_features={"N1_to_N2": ["missing_edge_feat"]},
            **RAPID_TRAINING_KWARGS,
        )

    model = node_embedding_train.train_node_embedding_model(
        graph=graph,
        schema=schema,
        target_nodeset="N1",
        mode=mode,
        exclude_features={"N1": ["label"], "N1_to_N2": ["secret"]},
        cache_normalized_features=True,
        num_train_steps=2,
        valid_every_n_steps=2,
        num_valid_steps=1,
        batch_size=4,
        sampling_width=100,
        num_sampling_hops=1,
        num_layers=1,
        node_embedding_dim=8,
        evaluate_final_model=False,
        fast_compile=True,
        verbose=0,
    )
    self.assertIn(
        "pre_mlp_edge_N1_to_N2",
        str(jax.tree_util.tree_structure(model.data().model_params)),
    )
    self.assertFalse(
        any(
            "not yet used" in msg.text
            for msg in model.metadata.captured_logs or []
        )
    )
    base_embeddings = model.predict(graph, [0, 1, 2], verbose=0)
    self.assertEqual(base_embeddings.shape, (3, 8))
    self.assertTrue(np.all(np.isfinite(base_embeddings)))

    # Pre-normalized (num_seeds > batch_size) and uncached predict paths match.
    batched_embeddings = model.predict(graph, list(range(8)), verbose=0)
    np.testing.assert_allclose(batched_embeddings[:3], base_embeddings, atol=1e-5)

    eval_res = model.evaluate(graph, seed_node_idxs=list(range(8)), verbose=0)
    assert eval_res.loss is not None
    self.assertTrue(np.isfinite(eval_res.loss))

    # Changing the excluded edge feature leaves embeddings identical.
    changed_secret = copy.deepcopy(graph)
    changed_secret.edge_sets["N1_to_N2"].features["secret"] = (
        edge_secret + 100.0
    )
    np.testing.assert_allclose(
        model.predict(changed_secret, [0, 1, 2], verbose=0),
        base_embeddings,
        atol=1e-6,
    )

    # Changing the kept edge feature changes the embeddings.
    changed_weights = copy.deepcopy(graph)
    changed_weights.edge_sets["N1_to_N2"].features["w"] = edge_weights + 50.0
    self.assertFalse(
        np.allclose(
            model.predict(changed_weights, [0, 1, 2], verbose=0),
            base_embeddings,
        )
    )

    # Save and load preserves predictions with edge features.
    with tempfile.TemporaryDirectory() as tmpdir:
      save_dir = os.path.join(tmpdir, "model")
      model.save(save_dir)
      loaded_model = common_lib.load_model(save_dir)
    assert isinstance(loaded_model, node_embedding_model.NodeEmbeddingModel)
    np.testing.assert_allclose(
        loaded_model.predict(graph, [0, 1, 2], verbose=0),
        base_embeddings,
        atol=1e-6,
    )

    if mode == "DAE":
      reconstruction_errors = model.predict_reconstruction_errors(
          graph, [0, 1, 2], verbose=0
      )
      self.assertEqual(reconstruction_errors.shape, (3,))
      self.assertTrue(np.all(np.isfinite(reconstruction_errors)))
    else:
      model_schema = model.data().schema
      sampling_plan = model.data().sampling_plan
      assert sampling_plan is not None
      sampler = in_memory_sampler_lib.create_sampler(
          graph=graph,
          plan=sampling_plan,
          schema=model_schema,
          batch_size=2,
      )
      samples = [sampler.sample(0), sampler.sample(1)]
      serialized_samples = tf.constant([
          tf_graph_sample_lib.graph_to_tfgnn_graph(
              sample, schema=model_schema
          ).SerializeToString()
          for sample in samples
      ])
      expected = np.concatenate(
          [model.predict(sample, [0], verbose=0) for sample in samples], axis=0
      )
      saved_model_dir = self.create_tempdir().full_path
      model.to_tensorflow_saved_model(
          saved_model_dir, output_name="embeddings"
      )
      tf_loaded = tf.saved_model.load(saved_model_dir)
      tf_embeddings = tf_loaded.signatures["serving_default"](
          examples=serialized_samples
      )["embeddings"]
      np.testing.assert_allclose(tf_embeddings.numpy(), expected, atol=1e-5)

  def test_exclude_features_shared_nodeset_and_edgeset_name(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "shared": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "node_only": schema_util.float32_numerical(shape=()),
                }
            )
        },
        edge_sets={
            "shared": schema_lib.EdgeSchema(
                source="shared",
                target="shared",
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "edge_only": schema_util.float32_numerical(shape=()),
                },
            )
        },
    )
    # Sequence shorthand applies only to target node set, not the edge set.
    excluded = node_embedding_train._normalize_exclude_features(
        ["f"], schema, target_nodeset="shared"
    )
    filtered = node_embedding_train._apply_exclude_features(schema, excluded)
    self.assertNotIn("f", filtered.node_sets["shared"].features)
    self.assertIn("f", filtered.edge_sets["shared"].features)

    with self.assertRaisesRegex(ValueError, "not found in 'shared'"):
      node_embedding_train._normalize_exclude_features(
          ["edge_only"], schema, target_nodeset="shared"
      )

    # Mapping unambiguously removes an edge-only feature.
    excluded_edge = node_embedding_train._normalize_exclude_features(
        {"shared": ["edge_only"]}, schema, target_nodeset="shared"
    )
    filtered_edge = node_embedding_train._apply_exclude_features(
        schema, excluded_edge
    )
    self.assertNotIn("edge_only", filtered_edge.edge_sets["shared"].features)
    self.assertIn("f", filtered_edge.node_sets["shared"].features)

    # Mapping raises when the feature name exists in both node and edge sets.
    with self.assertRaisesRegex(ValueError, "Ambiguous exclude_features"):
      node_embedding_train._normalize_exclude_features(
          {"shared": ["f"]}, schema, target_nodeset="shared"
      )


if __name__ == "__main__":
  absltest.main()

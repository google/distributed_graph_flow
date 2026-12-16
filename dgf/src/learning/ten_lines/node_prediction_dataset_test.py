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

"""Test converting between heterogeneous graph edge types."""

import os
import unittest.mock
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import jax as jax_io_lib
from dgf.src.io import tf_graph_sample
from dgf.src.learning.ten_lines import node_prediction_dataset
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import schema_util
from dgf.src.util import test_util
from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import jax
import numpy as np


class GNNDatasetPreparatorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("CacheHost", True, "host"),
      ("CacheDevice", True, "device"),
      ("NoCache", False, "host"),
  )
  def test_in_memory_graph(self, cache_features, cache_device):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    print("schema:\n", schema)
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, schema
    )
    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
        cache_normalized_features=cache_features,
        cache_normalized_features_device=cache_device,
    )
    self.assertFalse(preparator.is_prepared())
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    num_batches = 0
    num_graphs = 0
    normalized_schema = preparator.get_live().normalizer.output_schema()

    if cache_device == "host":
      generator = preparator.generate()
    else:

      def sanitize(g):
        ng = jax_io_lib.jax_graph_to_graph(g)
        for node_set in ng.node_sets.values():
          for k, v in node_set.features.items():
            if v.dtype == np.int32:
              node_set.features[k] = v.astype(np.int64)
        return ng

      generator = (
          (sanitize(g), offsets) for g, offsets in preparator.generate_jax()
      )

    for graph_sample, merge_offset in generator:
      in_memory_graph_validate_lib.validate_graph(
          graph_sample, normalized_schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(merge_offset["n1"]) - 1
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_generate_jax_with_cached_features(self):
    graph, schema = gen_test_graph.gen_toy_classification_dataset()
    # All the neighbors are sampled, so that the samples are deterministic.
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="N1", num_hops=2, hop_width=10000, reverse=True
        ),
        schema,
    )

    def generate_batches(cache_features: bool, cache_device: str) -> tuple[
        list[tuple[in_memory_graph_lib.InMemoryGraph, dict[str, np.ndarray]]],
        schema_lib.GraphSchema,
    ]:
      preparator = node_prediction_dataset.GNNDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_plan=sampling_plan,
          batch_size=8,
          drop_remainder=True,
          shuffle=False,
          cache_normalized_features=cache_features,
          cache_normalized_features_device=cache_device,  # pyrefly: ignore[bad-argument-type]
      )
      preparator.prepare()
      self.assertEqual(preparator.cache_normalized_features, cache_features)
      batches = [
          (
              jax_io_lib.jax_graph_to_graph(jax_graph),
              {name: np.asarray(value) for name, value in offsets.items()},
          )
          for jax_graph, offsets in preparator.generate_jax()
      ]
      return batches, preparator.get_live().normalizer.output_schema()

    host_batches, normalized_schema = generate_batches(True, "host")
    device_batches, _ = generate_batches(True, "device")
    test_util.assert_are_equal(self, host_batches, device_batches)

    # The cached features give the same batches as normalizing each batch,
    # except for the features of the padding nodes.
    expected_batches, _ = generate_batches(False, "host")
    self.assertLen(expected_batches, 12)
    for (batch, offsets), (expected_batch, expected_offsets) in zip(
        host_batches, expected_batches, strict=True
    ):
      test_util.assert_are_equal(self, offsets, expected_offsets)
      test_util.assert_are_equal(
          self,
          merge_lib.remove_padding_sentinels(batch, normalized_schema, offsets),
          merge_lib.remove_padding_sentinels(
              expected_batch, normalized_schema, expected_offsets
          ),
      )

  def test_in_memory_temporal_graph(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
        temporal_sampling=True,
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, schema
    )
    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
        temporal_sampling=True,
        nodeset_timestamp_features={"n1": "timestamp"},
        edgeset_timestamp_features={"e1": "timestamp"},
        cache_normalized_features_device="host",
    )
    self.assertFalse(preparator.is_prepared())
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    num_batches = 0
    num_graphs = 0
    normalized_schema = preparator.get_live().normalizer.output_schema()
    for graph_sample, merge_offset in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          graph_sample, normalized_schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(merge_offset["n1"]) - 1
    self.assertEqual(num_batches, 2)
    self.assertEqual(num_graphs, 4)

  def test_tf_gnn_samples(self):
    tmpdir = self.create_tempdir().full_path
    path = os.path.join(tmpdir, "samples@5.tfrecord")
    schema = gen_test_graph.generate_schema(
        variable_length=False, semantic=True
    )
    subgraph = gen_test_graph.generate_in_memory_graph(variable_length=False)

    def in_mem_graphs():
      for _ in range(21):
        yield subgraph

    tf_graph_sample.write_tfgnn_graphs(
        in_mem_graphs(),
        path,
        schema=schema,
        container_type="TF_RECORD",
    )

    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, schema
    )
    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=path,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
    )
    self.assertFalse(preparator.is_prepared())
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    num_batches = 0
    num_graphs = 0
    normalized_schema = preparator.get_live().normalizer.output_schema()
    for graph_sample, merge_offset in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          graph_sample, normalized_schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(merge_offset["n1"]) - 1
    self.assertEqual(num_batches, 10)
    self.assertEqual(num_graphs, 20)

  def test_in_memory_temporal_graph_with_timestamp_normalization(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
        temporal_sampling=True,
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, schema
    )

    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
        temporal_sampling=True,
        nodeset_timestamp_features={"n1": "timestamp"},
        edgeset_timestamp_features={"e1": "timestamp"},
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            timestamp_normalize=True,
        ),
    )
    self.assertTrue(preparator.cache_normalized_features)
    preparator.prepare()
    self.assertFalse(preparator.cache_normalized_features)
    self.assertTrue(preparator.is_prepared())

    num_batches = 0
    num_graphs = 0
    normalized_schema = preparator.get_live().normalizer.output_schema()
    for graph_sample, merge_offset in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          graph_sample, normalized_schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(merge_offset["n1"]) - 1
      # Verify that timestamp feature has been normalized
      self.assertIn(
          "timestamp_seed_delta_SINUSOID", graph_sample.node_sets["n1"].features
      )
    self.assertEqual(num_batches, 2)
    self.assertEqual(num_graphs, 4)

    # Test generate_jax as well
    jax_batches = 0
    for jax_sample, _ in preparator.generate_jax():
      jax_batches += 1
      self.assertIn(
          "timestamp_seed_delta_SINUSOID",
          jax_sample.node_sets["n1"].features,
      )
    self.assertEqual(jax_batches, 2)

  def test_prepare_target_no_creation_time_other_nodesets_have_timestamps(self):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    # n1 (target) has no timestamp; add a timestamp feature to n2.
    schema.node_sets["n2"].features["ts"] = schema_util.int64_timestamp()
    num_nodes = graph.node_sets["n2"].num_nodes
    graph.node_sets["n2"].features["ts"] = np.zeros(num_nodes, dtype=np.int64)
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=1
        ),
        schema,
    )
    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            timestamp_normalize=True
        ),
    )
    with self.assertLogs(level="WARNING") as cm:
      preparator.prepare()

    self.assertFalse(preparator.auto_normalize_config.has_seed_timestamps)
    self.assertTrue(preparator.auto_normalize_config.timestamp_normalize)
    self.assertNotIn(
        "seed_timestamps",
        preparator.get_live().normalizer.accepted_kwargs,
    )
    self.assertTrue(
        any("cannot be autonormalized" in text for text in cm.output),
        f"Expected warning not found in: {cm.output}",
    )

  def test_get_target_nodeset_and_timestamp_feature(self):
    live = unittest.mock.MagicMock()
    live.normalizer.accepted_kwargs = set()
    self.assertEqual(
        node_prediction_dataset._get_target_nodeset_and_timestamp_feature(
            live, schema_lib.GraphSchema(node_sets={}, edge_sets={})
        ),
        (None, None),
    )

    live.normalizer.accepted_kwargs = {"seed_timestamps"}
    live.sampling_plan.root.nodeset = "n"
    schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={
                    "t": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        is_creation_time=True,
                    ),
                }
            )
        },
        edge_sets={},
    )
    self.assertEqual(
        node_prediction_dataset._get_target_nodeset_and_timestamp_feature(
            live, schema
        ),
        ("n", "t"),
    )

    schema_without_ts = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema(features={})},
        edge_sets={},
    )
    with self.assertRaises(ValueError):
      node_prediction_dataset._get_target_nodeset_and_timestamp_feature(
          live, schema_without_ts
      )

  def test_normalize_batch_sample(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={"t": schema_util.creation_time()}
            ),
        },
        edge_sets={},
    )
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"t": np.array([10, 20], dtype=np.int64)},
                num_nodes=2,
            ),
        },
        edge_sets={},
    )
    merge_offsets = {"n1": np.array([0, 1, 2], dtype=np.int32)}

    class MockNormalizer:

      def __init__(self, accepted_kwargs):
        self.accepted_kwargs = accepted_kwargs
        self.received_kwargs = None

      def normalize_numpy(self, sample, **kwargs):
        self.received_kwargs = kwargs
        return sample

    class MockSamplingPlan:

      class root:
        nodeset = "n1"

    # 1. Normalizer accepts seed_timestamps
    normalizer_with_ts = MockNormalizer(accepted_kwargs={"seed_timestamps"})
    mock_live_with_ts = node_prediction_dataset.LiveData(
        feature_stats=None,  # pyrefly: ignore[bad-argument-type]
        normalizer=normalizer_with_ts,  # pyrefly: ignore[bad-argument-type]
        padding=None,  # pyrefly: ignore[bad-argument-type]
        sampling_plan=MockSamplingPlan(),  # pyrefly: ignore[bad-argument-type]
        num_nodes_in_seed_nodeset=2,
        sample_generator=None,  # pyrefly: ignore[bad-argument-type]
    )
    out_sample = node_prediction_dataset._normalize_batch_sample(
        sample=sample,
        merge_offsets=merge_offsets,
        live=mock_live_with_ts,
        schema=schema,
    )
    self.assertIs(out_sample, sample)
    self.assertIsNotNone(normalizer_with_ts.received_kwargs)
    assert normalizer_with_ts.received_kwargs is not None
    self.assertIn("seed_timestamps", normalizer_with_ts.received_kwargs)
    np.testing.assert_array_equal(
        normalizer_with_ts.received_kwargs["seed_timestamps"]["n1"],
        np.array([10, 20]),
    )

    # 2. Normalizer does not accept seed_timestamps
    normalizer_without_ts = MockNormalizer(accepted_kwargs=set())
    mock_live_without_ts = node_prediction_dataset.LiveData(
        feature_stats=None,  # pyrefly: ignore[bad-argument-type]
        normalizer=normalizer_without_ts,  # pyrefly: ignore[bad-argument-type]
        padding=None,  # pyrefly: ignore[bad-argument-type]
        sampling_plan=MockSamplingPlan(),  # pyrefly: ignore[bad-argument-type]
        num_nodes_in_seed_nodeset=2,
        sample_generator=None,  # pyrefly: ignore[bad-argument-type]
    )
    out_sample2 = node_prediction_dataset._normalize_batch_sample(
        sample=sample,
        merge_offsets=merge_offsets,
        live=mock_live_without_ts,
        schema=schema,
    )
    self.assertIs(out_sample2, sample)
    self.assertIsNotNone(normalizer_without_ts.received_kwargs)
    self.assertEqual(normalizer_without_ts.received_kwargs, {})

    # 3. Normalizer accepts seed_timestamps but target nodeset has no creation 
    # time
    schema_without_ts = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={},
    )
    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n1' must have a creation time feature",
    ):
      node_prediction_dataset._normalize_batch_sample(
          sample=sample,
          merge_offsets=merge_offsets,
          live=mock_live_with_ts,
          schema=schema_without_ts,
      )

  def test_compute_train_and_valid_node_idxs(self):
    graph, _ = gen_test_graph.generate_temporal_in_memory_graph(False)
    # 1. Temporal split
    train_idx, valid_idx = (
        node_prediction_dataset.compute_train_and_valid_node_idxs(
            graph=graph,
            valid_graph=None,
            graph_format="IN_MEMORY_GRAPH",
            target_nodeset="n1",
            random_seed=42,
            validation_ratio=0.5,
            train_seed_nodes=None,
            valid_seed_nodes=None,
            max_num_valid_examples=None,
            temporal_split=True,
            ts_feature="timestamp",
        )
    )
    self.assertIsNotNone(train_idx)
    self.assertIsNotNone(valid_idx)
    np.testing.assert_array_equal(train_idx, np.array([0, 1]))
    np.testing.assert_array_equal(valid_idx, np.array([2, 3]))

    # 2. Random split (temporal_split=False)
    train_idx, valid_idx = (
        node_prediction_dataset.compute_train_and_valid_node_idxs(
            graph=graph,
            valid_graph=None,
            graph_format="IN_MEMORY_GRAPH",
            target_nodeset="n1",
            random_seed=42,
            validation_ratio=0.5,
            train_seed_nodes=None,
            valid_seed_nodes=None,
            max_num_valid_examples=None,
            temporal_split=False,
        )
    )
    self.assertIsNotNone(train_idx)
    self.assertIsNotNone(valid_idx)
    self.assertLen(train_idx, 2)
    self.assertLen(valid_idx, 2)

    # 3. Error when temporal_split=True but ts_feature is None
    with self.assertRaises(ValueError):
      node_prediction_dataset.compute_train_and_valid_node_idxs(
          graph=graph,
          valid_graph=None,
          graph_format="IN_MEMORY_GRAPH",
          target_nodeset="n1",
          random_seed=42,
          validation_ratio=0.5,
          train_seed_nodes=None,
          valid_seed_nodes=None,
          max_num_valid_examples=None,
          temporal_split=True,
          ts_feature=None,
      )

    # 4. Error when temporal_split=True but ts_feature is not found in graph
    with self.assertRaises(ValueError):
      node_prediction_dataset.compute_train_and_valid_node_idxs(
          graph=graph,
          valid_graph=None,
          graph_format="IN_MEMORY_GRAPH",
          target_nodeset="n1",
          random_seed=42,
          validation_ratio=0.5,
          train_seed_nodes=None,
          valid_seed_nodes=None,
          max_num_valid_examples=None,
          temporal_split=True,
          ts_feature="non_existent_feature",
      )

  def test_prepare_datasets_automatic_temporal_split(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    train_dataset, valid_dataset = node_prediction_dataset.prepare_datasets(
        graph=graph,
        valid_graph=None,  # pyrefly: ignore[bad-argument-type]
        schema=schema,
        target_nodeset="n1",
        random_seed=42,
        batch_size=2,
        num_sampling_hops=1,
        sampling_width=3,
        verbose=0,
        graph_format="IN_MEMORY_GRAPH",
        validation_ratio=0.5,
        train_seed_nodes=None,
        valid_seed_nodes=None,
        temporal_sampling=True,
        nodeset_timestamp_features={"n1": "timestamp"},
        edgeset_timestamp_features={"e1": "timestamp"},
        num_valid_steps=None,
        cache_valid_dataset=False,
        cache_normalized_features=False,
        cache_normalized_features_device="host",
        sampling_plan=None,
        padding_margin=0.1,
        text_embedder="nnlm-en-dim128",
    )
    self.assertIsNotNone(train_dataset.seed_node_idxs)
    self.assertIsNotNone(valid_dataset)
    assert valid_dataset is not None
    self.assertIsNotNone(valid_dataset.seed_node_idxs)
    np.testing.assert_array_equal(
        np.sort(train_dataset.seed_node_idxs), np.array([0, 1])
    )
    np.testing.assert_array_equal(
        np.sort(valid_dataset.seed_node_idxs), np.array([2, 3])
    )

  def test_padding_margin_scales_padding_size(self):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, hop_width=3, reverse=True
        ),
        schema,
    )
    prep_zero = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        padding_margin=0.0,
    )
    prep_zero.prepare()
    prep_large = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        padding_margin=20.0,
    )
    prep_large.prepare()
    large_nodes = prep_large.get_live().padding.node_sets["n1"].num_nodes
    zero_nodes = prep_zero.get_live().padding.node_sets["n1"].num_nodes
    assert large_nodes is not None and zero_nodes is not None
    self.assertGreater(large_nodes, zero_nodes)

  def test_preparation_with_preprocess_merged_graph(self):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, hop_width=3, reverse=True
        ),
        schema,
    )
    num_calls = 0

    def count_calls(merged, merge_offsets):
      del merge_offsets
      nonlocal num_calls
      num_calls += 1
      return merged

    def create_preparator(preprocess_merged_graph):
      return node_prediction_dataset.GNNDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_plan=sampling_plan,
          batch_size=2,
          drop_remainder=True,
          shuffle=False,
          cache_normalized_features=True,
          preprocess_merged_graph=preprocess_merged_graph,
      )

    preparator = create_preparator(count_calls)
    preparator.prepare()
    # Applied on each batch to compute the feature statistics, but not to
    # compute the padding: The batches are padded before preprocess_merged_graph.
    self.assertEqual(num_calls, graph.node_sets["n1"].num_nodes // 2)

    # The features cannot be normalized before preprocess_merged_graph.
    self.assertFalse(preparator.cache_normalized_features)
    reference_preparator = create_preparator(None)
    reference_preparator.prepare()
    self.assertTrue(reference_preparator.cache_normalized_features)
    other_preparator = create_preparator(count_calls)
    other_preparator.prepare_from_existing_one(reference_preparator)
    self.assertFalse(other_preparator.cache_normalized_features)

  def test_target_nodeset_statistics_use_seed_nodes_only(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "static_feat": schema_util.float32_numerical(shape=()),
                    "ts_feat": schema_util.float32_numerical(
                        shape=(None,), is_timeseries=True, group="g"
                    ),
                    "cat_feat": schema_util.bytes_categorical(shape=()),
                    "label": schema_util.float32_numerical(shape=()),
                }
            ),
            "n2": schema_lib.NodeSchema(
                features={
                    "aux_feat": schema_util.float32_numerical(shape=()),
                }
            ),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
            "e2": schema_lib.EdgeSchema(source="n2", target="n1", features={}),
        },
    )
    # Nodes 0, 1 are training seeds; nodes 2..66 (65 nodes) are non-seed target
    # nodes reached via 1-hop reverse edges from seeds 0 and 1. Having 67 total
    # sampled n1 nodes makes padding (ceil(67) + 64 = 131 -> rounded to 256)
    # distinguishable from seed-only (2 + 64 = 66 -> rounded to 128).
    num_non_seed = 65
    num_n1 = 2 + num_non_seed
    ts_values = np.empty(num_n1, dtype=np.object_)
    ts_values[0] = np.array([10.0, 20.0], dtype=np.float32)
    ts_values[1] = np.array([30.0], dtype=np.float32)
    for i in range(2, num_n1):
      ts_values[i] = np.array([9999.0, 8888.0, 7777.0], dtype=np.float32)

    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_n1,
                features={
                    "static_feat": np.array(
                        [1.0, 2.0] + [1000.0] * num_non_seed, dtype=np.float32
                    ),
                    "ts_feat": ts_values,
                    "cat_feat": np.array(
                        [b"train_a", b"train_b"] + [b"leaked_val"] * num_non_seed
                    ),
                    "label": np.array(
                        [0.1, 0.2] + [500.0] * num_non_seed, dtype=np.float32
                    ),
                },
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2,
                features={
                    "aux_feat": np.array([5.0, 50.0], dtype=np.float32),
                },
            ),
        },
        edge_sets={
            # Reverse sampling from seeds [0, 1] pulls in all 65 non-seed n1 nodes.
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [list(range(2, num_n1)), [0] * num_non_seed], dtype=np.int64
                ),
                features={},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [0, 1]], dtype=np.int64),
                features={},
            ),
        },
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=100, reverse=True
        ),
        schema,
    )
    preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_plan=sampling_plan,
        seed_node_idxs=np.array([0, 1], dtype=np.int64),
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        padding_margin=0.0,
        target_column="label",
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            keep_raw_features={("n1", "label")}
        ),
    )
    preparator.prepare()
    live = preparator.get_live()

    # Target nodeset statistics must only reflect seed nodes [0, 1].
    n1_stats = live.feature_stats.node_sets["n1"].features
    self.assertEqual(n1_stats["static_feat"].count, 2)
    self.assertAlmostEqual(n1_stats["static_feat"].minimum, 1.0)
    self.assertAlmostEqual(n1_stats["static_feat"].maximum, 2.0)
    self.assertLessEqual(max(n1_stats["static_feat"].quantiles), 2.0)

    self.assertEqual(n1_stats["ts_feat"].count, 2)
    self.assertAlmostEqual(n1_stats["ts_feat"].minimum, 10.0)
    self.assertAlmostEqual(n1_stats["ts_feat"].maximum, 30.0)
    self.assertLessEqual(max(n1_stats["ts_feat"].quantiles), 30.0)

    self.assertEqual(n1_stats["cat_feat"].count, 2)
    self.assertCountEqual(
        n1_stats["cat_feat"].dictionary.keys(), ["train_a", "train_b"]
    )
    self.assertEqual(n1_stats["label"].count, 2)
    self.assertAlmostEqual(n1_stats["label"].minimum, 0.1)
    self.assertAlmostEqual(n1_stats["label"].maximum, 0.2)

    # Auxiliary nodeset statistics are unchanged.
    n2_stats = live.feature_stats.node_sets["n2"].features
    self.assertEqual(n2_stats["aux_feat"].count, 2)
    self.assertAlmostEqual(n2_stats["aux_feat"].minimum, 5.0)
    self.assertAlmostEqual(n2_stats["aux_feat"].maximum, 50.0)

    # Padding statistics still account for all 67 sampled n1 nodes (67 + 64
    # margin = 131, rounded up to multiple of 128 -> 256, vs 128 if seed-only).
    self.assertEqual(live.padding.node_sets["n1"].num_nodes, 256)


class AttachFeaturesTest(parameterized.TestCase):

  @parameterized.named_parameters(("Host", False), ("Device", True))
  def test_attach_features_from_jax_graph_and_cast_to_jax(self, graph_in_jax):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={
                    "f1": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                    "f2": np.array([5, 6], dtype=np.int32),
                },
                num_nodes=2,
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                features={"f3": np.array([7.0, 8.0, 9.0], dtype=np.float32)},
                num_nodes=3,
            ),
        },
        edge_sets={},
    )
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"#idx": np.array([1, 0, 1])}, num_nodes=3
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                features={"#idx": np.array([2])}, num_nodes=1
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 2], [0, 0]]), features={}
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[1], [2]]), features={}
            ),
        },
    )
    offsets = {"n1": np.array([0, 2, 3]), "n2": np.array([0, 1, 1])}

    jax_sample, jax_offsets = (
        node_prediction_dataset.attach_features_from_jax_graph_and_cast_to_jax(
            jax_io_lib.graph_to_jax_graph(graph) if graph_in_jax else graph,
            sample,
            offsets,
        )
    )

    test_util.assert_are_equal(
        self,
        jax_io_lib.jax_graph_to_graph(jax_sample),
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": in_memory_graph_lib.InMemoryNodeSet(
                    features={
                        "f1": np.array(
                            [[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]],
                            dtype=np.float32,
                        ),
                        "f2": np.array([6, 5, 6], dtype=np.int32),
                    },
                    num_nodes=3,
                ),
                "n2": in_memory_graph_lib.InMemoryNodeSet(
                    features={"f3": np.array([9.0], dtype=np.float32)},
                    num_nodes=1,
                ),
            },
            edge_sets={
                "e1": in_memory_graph_lib.InMemoryEdgeSet(
                    adjacency=np.array([[0, 2], [0, 0]], dtype=np.int32),
                    features={},
                ),
                "e2": in_memory_graph_lib.InMemoryEdgeSet(
                    adjacency=np.array([[1], [2]], dtype=np.int32),
                    features={},
                ),
            },
        ),
    )
    self.assertEqual(list(jax_offsets), ["n1", "n2"])
    np.testing.assert_array_equal(jax_offsets["n1"], [0, 2, 3])
    np.testing.assert_array_equal(jax_offsets["n2"], [0, 1, 1])
    for array in jax.tree.leaves((jax_sample, jax_offsets)):
      self.assertIsInstance(array, jax.Array)

  @parameterized.named_parameters(("Host", False), ("Device", True))
  def test_attach_edge_features_from_jax_graph_and_cast_to_jax(
      self, graph_in_jax
  ):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"f1": np.array([1.0, 2.0], dtype=np.float32)},
                num_nodes=2,
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 0]], dtype=np.int64),
                features={
                    "w": np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
                },
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={},
            ),
        },
    )
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"#idx": np.array([1, 0], dtype=np.int64)}, num_nodes=2
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 0]], dtype=np.int64),
                features={"#idx": np.array([1, 0], dtype=np.int64)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={"#idx": np.array([0], dtype=np.int64)},
            ),
        },
    )
    offsets = {"n1": np.array([0, 2])}
    jax_sample, _ = (
        node_prediction_dataset.attach_features_from_jax_graph_and_cast_to_jax(
            jax_io_lib.graph_to_jax_graph(graph) if graph_in_jax else graph,
            sample,
            offsets,
        )
    )
    np.testing.assert_array_equal(
        np.asarray(jax_sample.edge_sets["e1"].features["w"]),
        np.array([[30.0, 40.0], [10.0, 20.0]], dtype=np.float32),
    )
    self.assertNotIn("#idx", jax_sample.edge_sets["e1"].features)
    self.assertEqual(jax_sample.edge_sets["e2"].features, {})

  def test_attach_features_from_numpy_graph_edges_and_strips_uncached_idx(self):
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
            "e2": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
        },
    )
    cached_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2,
                features={"f1": np.array([5.0, 6.0], dtype=np.float32)},
            )
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 0]], dtype=np.int64),
                features={"w": np.array([1.0, 2.0], dtype=np.float32)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={},
            ),
        },
    )
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={"#idx": np.array([1, 0], dtype=np.int64)}
            )
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 0]], dtype=np.int64),
                features={"#idx": np.array([1, 0], dtype=np.int64)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={"#idx": np.array([0], dtype=np.int64)},
            ),
        },
    )
    attached = node_prediction_dataset.attach_features_from_numpy_graph(
        cached_graph, sample, schema
    )
    np.testing.assert_array_equal(
        attached.edge_sets["e1"].features["w"],
        np.array([2.0, 1.0], dtype=np.float32),
    )
    self.assertNotIn("#idx", attached.edge_sets["e1"].features)
    self.assertNotIn("#idx", attached.edge_sets["e2"].features)


class RepeatToBatchSizeTest(absltest.TestCase):

  def test_repeats_small_seed_sets(self):
    np.testing.assert_array_equal(
        node_prediction_dataset.repeat_to_batch_size(np.array([1, 2]), 5),
        [1, 2, 1, 2, 1, 2],
    )

  def test_keeps_large_seed_sets(self):
    seeds = np.arange(10)
    self.assertIs(node_prediction_dataset.repeat_to_batch_size(seeds, 5), seeds)
    self.assertIsNone(node_prediction_dataset.repeat_to_batch_size(None, 5))


class SplitTrainValidSnapshotsTest(absltest.TestCase):

  def _snapshots(
      self, num_snapshots: int
  ) -> graph_snapshots.GraphSnapshots:
    return graph_snapshots.GraphSnapshots(
        timestamps=100 * np.arange(num_snapshots, dtype=np.int64),
        snapshot_ids=[str(index) for index in range(num_snapshots)],
        schema=gen_test_graph.generate_schema(),
        graphs=[gen_test_graph.generate_in_memory_graph()] * num_snapshots,
    )

  def test_most_recent_snapshots_are_used_for_validation(self):
    train_snapshots, valid_snapshots = (
        node_prediction_dataset._split_train_valid_snapshots(
            self._snapshots(10), validation_ratio=0.2
        )
    )
    np.testing.assert_array_equal(
        train_snapshots.timestamps, 100 * np.arange(8)
    )
    np.testing.assert_array_equal(valid_snapshots.timestamps, [800, 900])
    self.assertLen(train_snapshots.graphs, 8)
    self.assertLen(valid_snapshots.graphs, 2)

  def test_at_least_one_snapshot_is_used_for_validation(self):
    train_snapshots, valid_snapshots = (
        node_prediction_dataset._split_train_valid_snapshots(
            self._snapshots(3), validation_ratio=0.1
        )
    )
    self.assertLen(train_snapshots, 2)
    self.assertLen(valid_snapshots, 1)

  def test_single_snapshot_raises(self):
    with self.assertRaisesRegex(ValueError, "Cannot split 1 values"):
      node_prediction_dataset._split_train_valid_snapshots(
          self._snapshots(1), validation_ratio=0.1
      )

class PrepareDatasetsTemporalStrategyTest(absltest.TestCase):

  def test_uses_auto_temporal_strategy(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(),
                    "label": schema_util.int32_categorical(),
                    "ts": schema_util.creation_time(),
                }
            ),
            "n2": schema_lib.NodeSchema(
                features={"f": schema_util.float32_numerical()}
            ),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n2",
                features={"ts": schema_util.creation_time()},
            ),
            "e2": schema_lib.EdgeSchema(source="n2", target="n2", features={}),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=8,
                features={
                    "f": np.arange(8, dtype=np.float32),
                    "label": np.array([0, 1] * 4, dtype=np.int32),
                    "ts": np.arange(100, 180, 10, dtype=np.int64),
                },
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=4,
                features={"f": np.arange(4, dtype=np.float32)},
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int64
                ),
                features={"ts": np.array([100, 110, 120, 130], dtype=np.int64)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 2]], dtype=np.int64),
                features={},
            ),
        },
    )
    train_ds, _ = node_prediction_dataset.prepare_datasets(
        graph=graph,
        valid_graph=graph,
        schema=schema,
        target_nodeset="n1",
        target_column="label",
        random_seed=42,
        batch_size=2,
        num_sampling_hops=2,
        sampling_width=2,
        keep_raw_features={("n1", "label")},
        verbose=0,
        graph_format="auto",
        validation_ratio=0.25,
        train_seed_nodes=None,
        valid_seed_nodes=None,
        temporal_sampling=True,
        nodeset_timestamp_features={"n1": "ts"},
        edgeset_timestamp_features={"e1": "ts"},
        num_valid_steps=1,
        cache_valid_dataset=False,
        cache_normalized_features=False,
        cache_normalized_features_device="host",
        sampling_plan=None,
        padding_margin=0.0,
        text_embedder="auto",
    )
    plan = train_ds.sampling_plan
    assert isinstance(plan, sampling_config_lib.SamplingPlan)
    hop1_edges = {edge.edgeset: edge for edge in plan.root.children}
    self.assertEqual(
        hop1_edges["e1"].temporal_strategy,
        sampling_config_lib.TemporalStrategy.LAST,
    )
    hop2_by_edgeset = {
        edge.edgeset: edge for edge in hop1_edges["e1"].node.children
    }
    self.assertEqual(
        hop2_by_edgeset["e2"].temporal_strategy,
        sampling_config_lib.TemporalStrategy.UNIFORM,
    )

  def test_cached_normalized_edge_features(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "label": schema_util.int64_categorical(
                        num_categorical_values=2
                    ),
                }
            ),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={"w": schema_util.float32_numerical(shape=())},
            ),
            "e2": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=4,
                features={
                    "f": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                    "label": np.array([0, 1, 0, 1], dtype=np.int64),
                },
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64
                ),
                features={"w": np.array([10.0, 20.0, 30.0, 40.0], np.float32)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 2], [2, 0]], dtype=np.int64),
                features={},
            ),
        },
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=4
        ),
        schema,
    )
    for cache_device in ("host", "device"):
      preparator = node_prediction_dataset.GNNDatasetPreparator(
          graph=graph,
          schema=schema,
          batch_size=2,
          seed_node_idxs=np.array([0, 1, 2, 3], dtype=np.int64),
          sampling_plan=sampling_plan,
          drop_remainder=True,
          shuffle=False,
          cache_normalized_features=True,
          cache_normalized_features_device=cache_device,
          auto_normalize_config=normalize_lib.AutoNormalizeConfig(
              keep_raw_features={("n1", "label")}
          ),
      )
      preparator.prepare()
      self.assertTrue(preparator.cache_normalized_features)
      batches = list(preparator.generate_jax())
      self.assertLen(batches, 2)
      uncached = node_prediction_dataset.GNNDatasetPreparator(
          graph=graph,
          schema=schema,
          batch_size=2,
          seed_node_idxs=np.array([0, 1, 2, 3], dtype=np.int64),
          sampling_plan=sampling_plan,
          drop_remainder=True,
          shuffle=False,
          cache_normalized_features=False,
          auto_normalize_config=normalize_lib.AutoNormalizeConfig(
              keep_raw_features={("n1", "label")}
          ),
      )
      uncached.prepare_from_existing_one(preparator)
      uncached_batches = list(uncached.generate_jax())
      self.assertLen(uncached_batches, 2)
      for (jax_graph, offsets), (expected_graph, expected_offsets) in zip(
          batches, uncached_batches
      ):
        self.assertIn("w_SOFT_QUANTILE", jax_graph.edge_sets["e1"].features)
        self.assertEmpty(jax_graph.edge_sets["e2"].features)
        self.assertEqual(
            jax_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"].shape[0],
            jax_graph.edge_sets["e1"].num_edges(),
        )
        # Padding edges only connect sentinel nodes (index >= num_real_nodes)
        # and gather index 0 when cached vs normalizing raw 0.0 when uncached.
        num_real_nodes = int(np.asarray(offsets["n1"])[-1])
        self.assertEqual(num_real_nodes, int(np.asarray(expected_offsets["n1"])[-1]))
        real_mask = (
            np.asarray(jax_graph.edge_sets["e1"].adjacency[0]) < num_real_nodes
        )
        self.assertTrue(np.any(real_mask))
        np.testing.assert_allclose(
            np.asarray(jax_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"])[
                real_mask
            ],
            np.asarray(
                expected_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"]
            )[real_mask],
            atol=1e-6,
        )
      if cache_device == "host":
        np_batches = list(preparator.generate())
        self.assertLen(np_batches, 2)
        for np_graph, _ in np_batches:
          self.assertIn("w_SOFT_QUANTILE", np_graph.edge_sets["e1"].features)
          self.assertNotIn("#idx", np_graph.edge_sets["e1"].features)
          self.assertEmpty(np_graph.edge_sets["e2"].features)

      other = node_prediction_dataset.GNNDatasetPreparator(
          graph=graph,
          schema=schema,
          batch_size=2,
          seed_node_idxs=np.array([0, 1, 2, 3], dtype=np.int64),
          sampling_plan=sampling_plan,
          drop_remainder=True,
          shuffle=False,
          cache_normalized_features=True,
          cache_normalized_features_device=cache_device,
          auto_normalize_config=normalize_lib.AutoNormalizeConfig(
              keep_raw_features={("n1", "label")}
          ),
      )
      other.prepare_from_existing_one(preparator)
      self.assertTrue(other.cache_normalized_features)
      other_batches = list(other.generate_jax())
      self.assertLen(other_batches, 2)
      for jax_graph, _ in other_batches:
        self.assertIn("w_SOFT_QUANTILE", jax_graph.edge_sets["e1"].features)
        self.assertEmpty(jax_graph.edge_sets["e2"].features)

  def test_empty_edgeset_with_features_disables_cache(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f": schema_util.float32_numerical(shape=()),
                    "label": schema_util.int64_categorical(
                        num_categorical_values=2
                    ),
                }
            ),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={"w": schema_util.float32_numerical(shape=())},
            ),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=4,
                features={
                    "f": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                    "label": np.array([0, 1, 0, 1], dtype=np.int64),
                },
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64),
                features={"w": np.zeros((0,), dtype=np.float32)},
            ),
        },
    )
    sampling_plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=4
        ),
        schema,
    )
    non_empty_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 2]], dtype=np.int64),
                features={"w": np.array([1.0, 2.0], dtype=np.float32)},
            ),
        },
    )
    train_preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=non_empty_graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=np.array([0, 1, 2, 3], dtype=np.int64),
        sampling_plan=sampling_plan,
        drop_remainder=True,
        shuffle=False,
        cache_normalized_features=True,
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            keep_raw_features={("n1", "label")}
        ),
    )
    train_preparator.prepare()
    self.assertTrue(train_preparator.cache_normalized_features)

    # Reusing a normalizer with edge features on a graph with 0 edges disables
    # caching so padding sentinel index 0 does not index into an empty array.
    empty_preparator = node_prediction_dataset.GNNDatasetPreparator(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=np.array([0, 1, 2, 3], dtype=np.int64),
        sampling_plan=sampling_plan,
        drop_remainder=True,
        shuffle=False,
        cache_normalized_features=True,
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            keep_raw_features={("n1", "label")}
        ),
    )
    empty_preparator.prepare_from_existing_one(train_preparator)
    self.assertFalse(empty_preparator.cache_normalized_features)
    batches = list(empty_preparator.generate_jax())
    self.assertLen(batches, 2)
    for jax_graph, _ in batches:
      self.assertIn("w_SOFT_QUANTILE", jax_graph.edge_sets["e1"].features)


if __name__ == "__main__":
  absltest.main()

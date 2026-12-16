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

import collections
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.generate import edge_neighbor_generator as edge_neighbor_generator_lib
from dgf.src.io import jax as jax_io_lib
from dgf.src.learning.ten_lines import link_prediction_dataset
from dgf.src.plot import network as network_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import schema_util
from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import numpy as np

Counter = collections.Counter


class GNNLinkDatasetPreparatorTest(parameterized.TestCase):
  preparator: link_prediction_dataset.GNNLinkDatasetPreparator
  preparator_mask_edge: link_prediction_dataset.GNNLinkDatasetPreparator

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.graph, cls.schema = (
        gen_test_graph.generate_recommender_like_in_memory_graph()
    )

    common_kwargs = {
        "graph": cls.graph,
        "schema": cls.schema,
        "sampling_config": sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            reverse=True,
        ),
        "batch_size": 2,
        "drop_remainder": False,
        "shuffle": True,
        "target_edgeset": "e2",
        "num_negative_nodes": 3,
        "seed_edge_idxs": None,
        "auto_normalize_config": normalize_lib.AutoNormalizeConfig(
            keep_raw_features={("n1", "#id"), ("n2", "#id")}
        ),
        "edge_neighbor_generator": (
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig()
        ),
    }

    cls.preparator = link_prediction_dataset.GNNLinkDatasetPreparator(
        **common_kwargs,
    )
    cls.preparator.prepare()

    cls.preparator_mask_edge = link_prediction_dataset.GNNLinkDatasetPreparator(
        **common_kwargs,
        mask_seed_edge=True,
    )
    cls.preparator_mask_edge.prepare()

  def test_generate_node_ids(self):
    visited_pos_src = Counter()
    visited_pos_target = Counter()
    visited_edge = Counter()
    num_batches = 0
    for batch in self.preparator._in_memory_generate_node_ids(
        self.preparator._build_neighbor_generator(None)
    ):
      num_batches += 1
      self.assertEqual(batch.pos_src_node_idxs.shape, (2,))
      self.assertEqual(batch.pos_trg_node_idxs.shape, (2,))
      self.assertEqual(batch.neg_trg_node_idxs.shape, (2, 3))
      self.assertEqual(batch.edge_idxs.shape, (2,))
      visited_pos_src.update(batch.pos_src_node_idxs)
      visited_pos_target.update(batch.pos_trg_node_idxs)
      visited_edge.update(batch.edge_idxs)
    self.assertEqual(num_batches, 2)
    self.assertEqual(visited_pos_src, Counter({0: 2, 1: 2}))
    self.assertEqual(visited_pos_target, Counter({0: 1, 1: 2, 2: 1}))
    self.assertEqual(visited_edge, Counter({0: 1, 1: 1, 2: 1, 3: 1}))

  def test_statistics(self):
    logging.info("%s", self.preparator.get_live().source_feature_stats)
    logging.info("%s", self.preparator.get_live().target_feature_stats)

    source_stats = self.preparator.get_live().source_feature_stats
    target_stats = self.preparator.get_live().target_feature_stats

    def _assert_feature_stats(
        stats, node_set, feature_name, expected_min, expected_max
    ):
      feature_stats = stats.node_sets[node_set].features[feature_name]
      self.assertEqual(feature_stats.minimum, expected_min)
      self.assertEqual(feature_stats.maximum, expected_max)

    _assert_feature_stats(source_stats, "n1", "f1", 0, 1)
    _assert_feature_stats(source_stats, "n2", "f2", 0, 2)

    _assert_feature_stats(target_stats, "n1", "f1", 0, 1)
    _assert_feature_stats(target_stats, "n2", "f2", 0, 5)

  def test_padding(self):
    pos_src_padding = self.preparator.get_live().positive_source_padding
    pos_trg_padding = self.preparator.get_live().positive_target_padding
    neg_trg_padding = self.preparator.get_live().negative_target_padding

    logging.info("%s", pos_src_padding)
    logging.info("%s", pos_trg_padding)
    logging.info("%s", neg_trg_padding)

    # Padding: ceil(<max observed> * 1.1) + 64, rounded up to a multiple of 128.
    # Assertions for positive_source_padding
    self.assertEqual(pos_src_padding.node_sets["n1"].num_nodes, 128)
    self.assertEqual(pos_src_padding.node_sets["n2"].num_nodes, 128)
    self.assertEqual(pos_src_padding.edge_sets["e2"].num_edges, 128)

    # Assertions for positive_target_padding
    self.assertEqual(pos_trg_padding.node_sets["n2"].num_nodes, 128)
    self.assertEqual(pos_trg_padding.edge_sets["e2"].num_edges, 128)

    # Assertions for negative_target_padding
    # Note: Negative edge padding is very stocastic

  def test_sampling_plan(self):
    self.assertEqual(
        self.preparator.get_live().source_sampling_plan.root.nodeset, "n1"
    )
    self.assertEqual(
        self.preparator.get_live().target_sampling_plan.root.nodeset, "n2"
    )

  @parameterized.named_parameters(
      ("default", False),
      ("mask_edge", True),
  )
  def test_generate(self, use_mask_edge):
    preparator = self.preparator_mask_edge if use_mask_edge else self.preparator

    # Note: Disabling the padding in link_prediction_dataset.py (i.e.
    # padding=None) make the plots more readable.
    plot_to_tmp = False

    if plot_to_tmp:
      output_dir = "/tmp/gf"
      network_lib.plot_graph(self.graph, self.schema).render(
          f"{output_dir}/original", format="png", cleanup=True
      )

    live = preparator.get_live()
    num_batches = 0
    for sample in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_source_graph,
          live.source_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.negative_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )

      if plot_to_tmp:
        # Plot sampled graph. For debug.
        output_dir = "/tmp/gf"
        test_name = "mask_edge" if use_mask_edge else "default"
        network_lib.plot_graph(
            sample.positive_source_graph, live.source_normalizer.output_schema()
        ).render(
            f"{output_dir}/positive_source_graph_{test_name}_{num_batches}",
            format="png",
            cleanup=True,
        )
        network_lib.plot_graph(
            sample.positive_target_graph, live.target_normalizer.output_schema()
        ).render(
            f"{output_dir}/positive_target_graph_{test_name}_{num_batches}",
            format="png",
            cleanup=True,
        )
        network_lib.plot_graph(
            sample.negative_target_graph, live.target_normalizer.output_schema()
        ).render(
            f"{output_dir}/negative_target_graph_{test_name}_{num_batches}",
            format="png",
            cleanup=True,
        )

      num_batches += 1
    self.assertEqual(num_batches, 2)

  def test_generate_one_default(self):
    live = self.preparator.get_live()
    batch_seed = link_prediction_dataset.NodeIdsBatch(
        pos_src_node_idxs=np.array([0], dtype=np.int64),
        pos_trg_node_idxs=np.array([1], dtype=np.int64),
        neg_trg_node_idxs=np.array([[2, 3, 4]], dtype=np.int64),
        edge_idxs=np.array([1], dtype=np.int64),
    )
    sample = self.preparator._generate_one(live, batch_seed, padding=False)
    in_memory_graph_validate_lib.validate_graph(
        sample.positive_source_graph,
        live.source_normalizer.output_schema(),
        raise_on_warning=False,
    )
    in_memory_graph_validate_lib.validate_graph(
        sample.positive_target_graph,
        live.target_normalizer.output_schema(),
        raise_on_warning=False,
    )
    in_memory_graph_validate_lib.validate_graph(
        sample.negative_target_graph,
        live.target_normalizer.output_schema(),
        raise_on_warning=False,
    )
    self.assertIsNotNone(sample.positive_source_graph)
    self.assertIsNotNone(sample.positive_target_graph)
    self.assertIsNotNone(sample.negative_target_graph)

    # Assertions for positive_source_graph
    self.assertEqual(
        set(sample.positive_source_graph.node_sets["n1"].features["#id"]), {0}
    )
    self.assertEqual(
        set(sample.positive_source_graph.node_sets["n2"].features["#id"]),
        {0, 1},
    )
    self.assertEqual(
        sample.positive_source_graph.edge_sets["e2"].num_edges(), 2
    )

    # Assertions for positive_target_graph
    self.assertEqual(
        set(sample.positive_target_graph.node_sets["n2"].features["#id"]), {1}
    )
    self.assertEqual(
        set(sample.positive_target_graph.node_sets["n1"].features["#id"]),
        {0, 1},
    )
    self.assertEqual(
        sample.positive_target_graph.edge_sets["e2"].num_edges(), 2
    )

    # Assertions for negative_target_graph
    self.assertEqual(
        set(sample.negative_target_graph.node_sets["n2"].features["#id"]),
        {2, 3, 4},
    )
    self.assertEqual(
        set(sample.negative_target_graph.node_sets["n1"].features["#id"]), {1}
    )
    self.assertEqual(
        sample.negative_target_graph.edge_sets["e2"].num_edges(), 1
    )

  def test_generate_one_mask_edge(self):
    live = self.preparator_mask_edge.get_live()
    batch_seed = link_prediction_dataset.NodeIdsBatch(
        pos_src_node_idxs=np.array([0], dtype=np.int64),
        pos_trg_node_idxs=np.array([1], dtype=np.int64),
        neg_trg_node_idxs=np.array([[2, 3, 4]], dtype=np.int64),
        edge_idxs=np.array([1], dtype=np.int64),
    )
    sample = self.preparator_mask_edge._generate_one(
        live, batch_seed, padding=False
    )
    in_memory_graph_validate_lib.validate_graph(
        sample.positive_source_graph,
        live.source_normalizer.output_schema(),
        raise_on_warning=False,
    )
    in_memory_graph_validate_lib.validate_graph(
        sample.positive_target_graph,
        live.target_normalizer.output_schema(),
        raise_on_warning=False,
    )
    in_memory_graph_validate_lib.validate_graph(
        sample.negative_target_graph,
        live.target_normalizer.output_schema(),
        raise_on_warning=False,
    )
    self.assertIsNotNone(sample.positive_source_graph)
    self.assertIsNotNone(sample.positive_target_graph)
    self.assertIsNotNone(sample.negative_target_graph)

    # Assertions for positive_source_graph
    self.assertEqual(
        set(sample.positive_source_graph.node_sets["n1"].features["#id"]), {0}
    )
    self.assertEqual(
        set(sample.positive_source_graph.node_sets["n2"].features["#id"]), {0}
    )
    self.assertEqual(
        sample.positive_source_graph.edge_sets["e2"].num_edges(), 1
    )

    # Assertions for positive_target_graph
    self.assertEqual(
        set(sample.positive_target_graph.node_sets["n2"].features["#id"]), {1}
    )
    self.assertEqual(
        set(sample.positive_target_graph.node_sets["n1"].features["#id"]), {1}
    )
    self.assertEqual(
        sample.positive_target_graph.edge_sets["e2"].num_edges(), 1
    )

    # Assertions for negative_target_graph
    self.assertEqual(
        set(sample.negative_target_graph.node_sets["n2"].features["#id"]),
        {2, 3, 4},
    )
    self.assertEqual(
        set(sample.negative_target_graph.node_sets["n1"].features["#id"]), {1}
    )
    self.assertEqual(
        sample.negative_target_graph.edge_sets["e2"].num_edges(), 1
    )

  def test_prepare_from_existing_one(self):
    preparator2 = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=self.graph,
        schema=self.schema,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            reverse=True,
        ),
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e2",
        num_negative_nodes=3,
        seed_edge_idxs=None,
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    preparator2.prepare_from_existing_one(self.preparator)

    self.assertTrue(preparator2.is_prepared())

    # Verify shared data
    self.assertIs(
        preparator2.get_live().source_feature_stats,
        self.preparator.get_live().source_feature_stats,
    )
    self.assertIs(
        preparator2.get_live().target_feature_stats,
        self.preparator.get_live().target_feature_stats,
    )
    self.assertIs(
        preparator2.get_live().source_normalizer,
        self.preparator.get_live().source_normalizer,
    )
    self.assertIs(
        preparator2.get_live().target_normalizer,
        self.preparator.get_live().target_normalizer,
    )
    self.assertIs(
        preparator2.get_live().positive_source_padding,
        self.preparator.get_live().positive_source_padding,
    )
    self.assertIs(
        preparator2.get_live().positive_target_padding,
        self.preparator.get_live().positive_target_padding,
    )
    self.assertIs(
        preparator2.get_live().negative_target_padding,
        self.preparator.get_live().negative_target_padding,
    )

    # Verify generated samples
    num_batches = 0
    for sample in preparator2.generate():
      num_batches += 1
      self.assertIsInstance(
          sample, link_prediction_dataset.GNNLinkDatasetPreparatorSample
      )
    self.assertEqual(num_batches, 2)

  def test_prepare_from_existing_one_caching(self):
    preparator1 = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=self.graph,
        schema=self.schema,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            reverse=True,
        ),
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e2",
        num_negative_nodes=3,
        cache_normalized_features=True,
        cache_normalized_features_device="device",
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    preparator1.prepare()

    preparator2 = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=self.graph,
        schema=self.schema,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            reverse=True,
        ),
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e2",
        num_negative_nodes=3,
        cache_normalized_features=True,
        cache_normalized_features_device="device",
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    preparator2.prepare_from_existing_one(preparator1)

    self.assertTrue(preparator2.is_prepared())
    self.assertIsNotNone(preparator2.get_live().normalized_jax_source_graph)
    self.assertIsNotNone(preparator2.get_live().normalized_jax_target_graph)

  def test_prepare_from_existing_one_disables_caching_with_timeseries(self):
    # Use a dedicated graph so the class-level fixtures stay unmutated.
    graph, schema = gen_test_graph.generate_recommender_like_in_memory_graph()
    schema.node_sets["n1"].features["ts_val"] = schema_util.float32_numerical(
        shape=(3,), is_timeseries=True
    )
    graph.node_sets["n1"].features["ts_val"] = np.array(
        [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], dtype=np.float32
    )

    def _make_preparator():
      return link_prediction_dataset.GNNLinkDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              num_hops=1,
              hop_width=2,
              reverse=True,
          ),
          batch_size=2,
          drop_remainder=False,
          shuffle=True,
          target_edgeset="e2",
          num_negative_nodes=3,
          cache_normalized_features=True,
          cache_normalized_features_device="device",
          edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
      )

    preparator1 = _make_preparator()
    preparator1.prepare()
    # Timeseries features make the normalization sample-dependent, so `prepare`
    # turns the caching off.
    self.assertFalse(preparator1.cache_normalized_features)

    # `prepare_from_existing_one` must apply the same guard.
    preparator2 = _make_preparator()
    preparator2.prepare_from_existing_one(preparator1)

    self.assertFalse(preparator2.cache_normalized_features)
    self.assertIsNone(preparator2.get_live().normalized_jax_source_graph)
    self.assertIsNone(preparator2.get_live().normalized_jax_target_graph)

    num_batches = 0
    for sample in preparator2.generate():
      self.assertIsInstance(
          sample, link_prediction_dataset.GNNLinkDatasetPreparatorSample
      )
      num_batches += 1
    self.assertEqual(num_batches, 2)

  def test_num_samples_for_stats_is_a_number_of_samples(self):
    preparator = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=self.graph,
        schema=self.schema,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=0,
            hop_width=2,
            reverse=True,
        ),
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e2",
        num_negative_nodes=3,
        num_samples_for_stats=2000,
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    preparator.prepare()
    live = preparator.get_live()
    # Without hops, each sample contains only its seed node.
    self.assertEqual(
        live.source_feature_stats.node_sets["n1"].features["f1"].count, 2000
    )
    self.assertEqual(
        live.target_feature_stats.node_sets["n2"].features["f2"].count, 2000
    )

  @parameterized.named_parameters(
      ("CacheHost", True, "host"),
      ("CacheDevice", True, "device"),
      ("NoCache", False, "host"),
  )
  def test_caching(self, cache_features, cache_device):
    preparator = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=self.graph,
        schema=self.schema,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=2,
            reverse=True,
        ),
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e2",
        num_negative_nodes=3,
        cache_normalized_features=cache_features,
        cache_normalized_features_device=cache_device,
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    live = preparator.get_live()
    num_batches = 0

    if cache_device == "host":
      generator = preparator.generate()
    else:
      generator = (
          link_prediction_dataset.GNNLinkDatasetPreparatorSample(
              positive_source_graph=jax_io_lib.jax_graph_to_graph(
                  sample.positive_source_graph
              ),
              positive_target_graph=jax_io_lib.jax_graph_to_graph(
                  sample.positive_target_graph
              ),
              negative_target_graph=jax_io_lib.jax_graph_to_graph(
                  sample.negative_target_graph
              ),
              positive_source_offsets={
                  k: np.asarray(v)
                  for k, v in sample.positive_source_offsets.items()
              },
              positive_target_offsets={
                  k: np.asarray(v)
                  for k, v in sample.positive_target_offsets.items()
              },
              negative_target_offsets={
                  k: np.asarray(v)
                  for k, v in sample.negative_target_offsets.items()
              },
          )
          for sample in preparator.generate_jax()
      )

    for sample in generator:
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_source_graph,
          live.source_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.negative_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      num_batches += 1
    self.assertEqual(num_batches, 2)

  def test_in_memory_temporal_graph(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
        temporal_sampling=True,
    )
    preparator = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_config=sampling_config,
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e1",
        num_negative_nodes=2,
        seed_edge_idxs=None,
        temporal_sampling=True,
        edgeset_timestamp_features={"e1": "timestamp"},
        edge_neighbor_generator=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(),
    )
    self.assertFalse(preparator.is_prepared())
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    num_batches = 0
    live = preparator.get_live()
    for sample in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_source_graph,
          live.source_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.negative_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      num_batches += 1
    self.assertEqual(num_batches, 2)

  @parameterized.named_parameters(
      ("default", False),
      ("mask_target_edgeset", True),
  )
  def test_in_memory_temporal_timeseries_graph(self, mask_target_edgeset):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(True)
    schema.node_sets["n1"].features["ts_time"] = schema_util.creation_time(
        shape=(None,), is_timeseries=True, group="ts_group"
    )
    schema.node_sets["n1"].features["ts_val"] = schema_util.float32_numerical(
        shape=(None,), is_timeseries=True, group="ts_group"
    )
    ts_time = np.empty(4, dtype=object)
    ts_time[0] = np.array([5, 12], dtype=np.int64)
    ts_time[1] = np.array([10, 20, 30], dtype=np.int64)
    ts_time[2] = np.array([15], dtype=np.int64)
    ts_time[3] = np.array([20, 40], dtype=np.int64)
    ts_val = np.empty(4, dtype=object)
    ts_val[0] = np.array([1.0, 2.0], dtype=np.float32)
    ts_val[1] = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    ts_val[2] = np.array([6.0], dtype=np.float32)
    ts_val[3] = np.array([7.0, 8.0], dtype=np.float32)
    graph.node_sets["n1"].features["ts_time"] = ts_time
    graph.node_sets["n1"].features["ts_val"] = ts_val

    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=3,
        reverse=True,
        temporal_sampling=True,
        max_timeseries_len=4,
    )
    preparator = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_config=sampling_config,
        batch_size=2,
        drop_remainder=False,
        shuffle=True,
        target_edgeset="e1",
        num_negative_nodes=2,
        seed_edge_idxs=None,
        mask_target_edgeset=mask_target_edgeset,
        temporal_sampling=True,
        edgeset_timestamp_features={"e1": "timestamp"},
        auto_normalize_config=normalize_lib.AutoNormalizeConfig(
            timestamp_normalize=True,
            calendar_normalize=True,
            has_seed_timestamps=True,
        ),
        edge_neighbor_generator=(
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig()
        ),
    )
    self.assertFalse(preparator.is_prepared())
    preparator.prepare()
    self.assertTrue(preparator.is_prepared())

    live = preparator.get_live()
    self.assertIn("seed_timestamps", live.source_normalizer.accepted_kwargs)
    self.assertIn("seed_timestamps", live.target_normalizer.accepted_kwargs)
    self.assertIn(
        "ts_group_mask",
        live.source_normalizer.output_schema().node_sets["n1"].features,
    )
    self.assertIn(
        "ts_group_mask",
        live.target_normalizer.output_schema().node_sets["n1"].features,
    )

    num_batches = 0
    for sample in preparator.generate():
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_source_graph,
          live.source_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.positive_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          sample.negative_target_graph,
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      num_batches += 1
    self.assertEqual(num_batches, 2)

    num_jax_batches = 0
    for jax_sample in preparator.generate_jax():
      in_memory_graph_validate_lib.validate_graph(
          jax_io_lib.jax_graph_to_graph(jax_sample.positive_source_graph),
          live.source_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          jax_io_lib.jax_graph_to_graph(jax_sample.positive_target_graph),
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      in_memory_graph_validate_lib.validate_graph(
          jax_io_lib.jax_graph_to_graph(jax_sample.negative_target_graph),
          live.target_normalizer.output_schema(),
          raise_on_warning=False,
      )
      num_jax_batches += 1
    self.assertEqual(num_jax_batches, 2)

  def test_temporal_cache_normalized_features_raises(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=1,
        hop_width=2,
        reverse=True,
        temporal_sampling=True,
    )
    with self.assertRaisesRegex(
        ValueError,
        "`cache_normalized_features=True` is not currently supported",
    ):
      link_prediction_dataset.GNNLinkDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_config=sampling_config,
          batch_size=2,
          drop_remainder=False,
          shuffle=True,
          target_edgeset="e1",
          num_negative_nodes=2,
          seed_edge_idxs=None,
          temporal_sampling=True,
          cache_normalized_features=True,
          edgeset_timestamp_features={"e1": "timestamp"},
          edge_neighbor_generator=(
              edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig()
          ),
      )

  def test_cached_normalized_edge_features(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={"f": schema_util.float32_numerical(shape=())}
            ),
            "n2": schema_lib.NodeSchema(
                features={"f": schema_util.float32_numerical(shape=())}
            ),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n2",
                features={"w": schema_util.float32_numerical(shape=())},
            ),
            "e2": schema_lib.EdgeSchema(source="n1", target="n2", features={}),
        },
    )
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=4,
                features={"f": np.array([1.0, 2.0, 3.0, 4.0], np.float32)},
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=4,
                features={"f": np.array([5.0, 6.0, 7.0, 8.0], np.float32)},
            ),
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1, 2, 3], [0, 1, 2, 3]], np.int64),
                features={"w": np.array([0.1, 0.2, 0.3, 0.4], np.float32)},
            ),
            "e2": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1, 2, 3], [1, 2, 3, 0]], np.int64),
                features={},
            ),
        },
    )
    sampling_config = sampling_config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=4, reverse=True
    )
    base_prep = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_config=sampling_config,
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        target_edgeset="e1",
        num_negative_nodes=2,
        cache_normalized_features=False,
        edge_neighbor_generator=(
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(
                seed=7
            )
        ),
    )
    base_prep.prepare()
    uncached_prep = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=graph,
        schema=schema,
        sampling_config=sampling_config,
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        target_edgeset="e1",
        num_negative_nodes=2,
        cache_normalized_features=False,
        edge_neighbor_generator=(
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(
                seed=7
            )
        ),
    )
    uncached_prep.prepare_from_existing_one(base_prep)
    uncached_batches = list(uncached_prep.generate_jax())

    for cache_device in ("host", "device"):
      prep = link_prediction_dataset.GNNLinkDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_config=sampling_config,
          batch_size=2,
          drop_remainder=True,
          shuffle=False,
          target_edgeset="e1",
          num_negative_nodes=2,
          cache_normalized_features=True,
          cache_normalized_features_device=cache_device,
          edge_neighbor_generator=(
              edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(
                  seed=7
              )
          ),
      )
      prep.prepare_from_existing_one(uncached_prep)
      self.assertTrue(prep.cache_normalized_features)
      batches = list(prep.generate_jax())
      self.assertLen(batches, 2)
      for cached_batch, uncached_batch in zip(batches, uncached_batches):
        for cached_graph, uncached_graph, offsets in (
            (
                cached_batch.positive_source_graph,
                uncached_batch.positive_source_graph,
                cached_batch.positive_source_offsets,
            ),
            (
                cached_batch.positive_target_graph,
                uncached_batch.positive_target_graph,
                cached_batch.positive_target_offsets,
            ),
            (
                cached_batch.negative_target_graph,
                uncached_batch.negative_target_graph,
                cached_batch.negative_target_offsets,
            ),
        ):
          self.assertIn("w_SOFT_QUANTILE", cached_graph.edge_sets["e1"].features)
          self.assertEmpty(cached_graph.edge_sets["e2"].features)
          self.assertEqual(
              cached_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"].shape[0],
              cached_graph.edge_sets["e1"].num_edges(),
          )
          # Real edges (not linking sentinel nodes) must match uncached values.
          adjacency = np.asarray(cached_graph.edge_sets["e1"].adjacency)
          num_real_n1 = int(np.asarray(offsets["n1"])[-1])
          num_real_n2 = int(np.asarray(offsets["n2"])[-1])
          real_mask = (adjacency[0] < num_real_n1) & (
              adjacency[1] < num_real_n2
          )
          self.assertTrue(np.any(real_mask))
          np.testing.assert_allclose(
              np.asarray(
                  cached_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"]
              )[real_mask],
              np.asarray(
                  uncached_graph.edge_sets["e1"].features["w_SOFT_QUANTILE"]
              )[real_mask],
              atol=1e-6,
          )
      if cache_device == "host":
        for batch in prep.generate():
          for sampled_graph in (
              batch.positive_source_graph,
              batch.positive_target_graph,
              batch.negative_target_graph,
          ):
            self.assertIn(
                "w_SOFT_QUANTILE", sampled_graph.edge_sets["e1"].features
            )
            self.assertNotIn("#idx", sampled_graph.edge_sets["e1"].features)
            self.assertEmpty(sampled_graph.edge_sets["e2"].features)

      other = link_prediction_dataset.GNNLinkDatasetPreparator(
          graph=graph,
          schema=schema,
          sampling_config=sampling_config,
          batch_size=2,
          drop_remainder=True,
          shuffle=False,
          target_edgeset="e1",
          num_negative_nodes=2,
          cache_normalized_features=True,
          cache_normalized_features_device=cache_device,
          edge_neighbor_generator=(
              edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig(
                  seed=7
              )
          ),
      )
      other.prepare_from_existing_one(prep)
      self.assertTrue(other.cache_normalized_features)
      for batch in other.generate_jax():
        self.assertIn(
            "w_SOFT_QUANTILE",
            batch.positive_source_graph.edge_sets["e1"].features,
        )
        self.assertEmpty(batch.positive_source_graph.edge_sets["e2"].features)

    # Empty edge set with features disables caching on prepare_from_existing_one.
    empty_e1_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), np.int64),
                features={"w": np.zeros((0,), np.float32)},
            ),
            "e2": graph.edge_sets["e2"],
        },
    )
    empty_prep = link_prediction_dataset.GNNLinkDatasetPreparator(
        graph=empty_e1_graph,
        schema=schema,
        sampling_config=sampling_config,
        batch_size=2,
        drop_remainder=True,
        shuffle=False,
        target_edgeset="e1",
        num_negative_nodes=2,
        cache_normalized_features=True,
        edge_neighbor_generator=(
            edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig()
        ),
    )
    empty_prep.prepare_from_existing_one(uncached_prep)
    self.assertFalse(empty_prep.cache_normalized_features)

  def test_shares_features_checks_edge_features(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={"f": schema_util.float32_numerical(shape=())}
            )
        },
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={"w": schema_util.float32_numerical(shape=())},
            )
        },
    )
    node_feature = np.array([1.0, 2.0], np.float32)
    edge_feature = np.array([0.5, 1.5], np.float32)
    adjacency = np.array([[0, 1], [1, 0]], np.int64)
    first_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={"f": node_feature}
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=adjacency, features={"w": edge_feature}
            )
        },
    )
    shared_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={"f": node_feature}
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=adjacency, features={"w": edge_feature}
            )
        },
    )
    copied_edge_feature_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={"f": node_feature}
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=adjacency, features={"w": edge_feature.copy()}
            )
        },
    )
    shorter_edges_graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2, features={"f": node_feature}
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=adjacency[:, :1], features={"w": edge_feature[:1]}
            )
        },
    )
    self.assertTrue(
        link_prediction_dataset._shares_features(
            first_graph, shared_graph, schema
        )
    )
    self.assertFalse(
        link_prediction_dataset._shares_features(
            first_graph, copied_edge_feature_graph, schema
        )
    )
    self.assertFalse(
        link_prediction_dataset._shares_features(
            first_graph, shorter_edges_graph, schema
        )
    )


if __name__ == "__main__":
  absltest.main()

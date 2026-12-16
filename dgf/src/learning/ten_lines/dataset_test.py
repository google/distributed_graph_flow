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

import os
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.io import tf_graph_sample
from dgf.src.learning.ten_lines import dataset
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import schema_util
from dgf.src.util import test_util
from dgf.src.validate import in_memory_graph as in_memory_graph_validate_lib
import numpy as np


def _make_sample_generator(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
    batch_size: int,
    **kwargs,
) -> dataset.SampleGeneratorFromAnything:
  """Returns a generator sampling the "n1" seed nodes of `graph`."""
  return dataset.SampleGeneratorFromAnything(
      graph=graph,
      schema=schema,
      batch_size=batch_size,
      seed_node_idxs=None,
      sampling_config=sampling_config_lib.SimpleSamplingConfig(
          seed_nodeset="n1"
      ),
      format=dataset.GraphFormat.AUTO,
      drop_remainder=False,
      shuffle=False,
      **kwargs,
  )


def _single_sample_padding(
    graph: in_memory_graph.InMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> dataset.padding_lib.Padding:
  """Returns a padding that fits a single sample, but not a merged pair.

  The padding is the size of the largest individual sample (plus one for the
  sentinel node / edge), so merging two samples always overflows it.

  Args:
    graph: The graph to sample from.
    schema: The schema of `graph`.

  Returns:
    A padding fitting the largest individual sample.
  """
  single_samples = [
      sample
      for sample, _ in _make_sample_generator(
          graph, schema, batch_size=1
      ).batch_iterator()
  ]
  node_sets = {}
  for name in schema.node_sets:
    max_num_nodes = max(s.node_sets[name].num_nodes for s in single_samples)
    node_sets[name] = dataset.padding_lib.NodeSetPadding(
        num_nodes=max_num_nodes + 1
    )

  edge_sets = {}
  for name in schema.edge_sets:
    max_num_edges = max(s.edge_sets[name].num_edges() for s in single_samples)
    edge_sets[name] = dataset.padding_lib.EdgeSetPadding(
        num_edges=max_num_edges + 1
    )

  return dataset.padding_lib.Padding(
      node_sets=node_sets, edge_sets=edge_sets
  )


class EvaluationTest(parameterized.TestCase):

  def test_in_memory_graph(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(generator.num_seed_nodes, 2)
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_in_memory_graph_with_list_seed_node_idxs(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=np.array([0, 1]),
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(generator.num_seed_nodes, 2)
    self.assertIsInstance(generator.seed_node_idxs, np.ndarray)
    np.testing.assert_array_equal(generator.seed_node_idxs, np.array([0, 1]))
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_sampler_returns_node_idxs_only(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    generator.set_sampler_returns_node_idxs_only(
        True, edge_idx_sets=frozenset()
    )
    self.assertEqual(generator.num_seed_nodes, 2)
    num_batches = 0
    num_graphs = 0
    merge_schema = generator._get_merge_schema()
    for sample, offsets in generator.batch_iterator():
      self.assertEqual(list(sample.node_sets["n1"].features.keys()), ["#idx"])
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
      in_memory_graph_validate_lib.validate_graph(
          sample, merge_schema, raise_on_warning=False
      )
    self.assertEqual(num_batches, 1)
    self.assertEqual(num_graphs, 2)

  def test_tf_gnn_samples_tfrecord(self):
    tmpdir = self.create_tempdir().full_path
    path = os.path.join(tmpdir, "samples@5.tfrecord")
    schema = gen_test_graph.generate_schema(variable_length=True)
    subgraph = gen_test_graph.generate_in_memory_graph(variable_length=True)

    def in_mem_graphs():
      for _ in range(21):
        yield subgraph

    tf_graph_sample.write_tfgnn_graphs(
        in_mem_graphs(),
        path,
        schema=schema,
        container_type="TF_RECORD",
    )

    generator = dataset.SampleGeneratorFromAnything(
        graph=path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.PATH_TF_SAMPLE_TF_RECORD,
        drop_remainder=False,
        shuffle=True,
    )

    self.assertIsNone(generator.num_seed_nodes, 21)
    num_batches = 0
    num_graphs = 0
    for sample, offsets in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, schema, raise_on_warning=False
      )
      num_batches += 1
      num_graphs += len(offsets["n1"]) - 1
    self.assertEqual(num_batches, 11)
    self.assertEqual(num_graphs, 21)

  def test_path_tf_sample_with_preprocess_hooks(self):
    tmpdir = self.create_tempdir().full_path
    path = os.path.join(tmpdir, "samples@1.tfrecord")
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    tf_graph_sample.write_tfgnn_graphs(
        (graph for _ in range(5)),
        path,
        schema=schema,
        container_type="TF_RECORD",
    )

    serialized_count = 0

    def preprocess_serialized(batch):
      nonlocal serialized_count
      serialized_count += len(batch)
      return list(batch)

    # Fused read_merged_tfgnn_graphs path (preprocess_graph is None).
    gen_merged = dataset.SampleGeneratorFromAnything(
        graph=path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.PATH_TF_SAMPLE_TF_RECORD,
        drop_remainder=False,
        shuffle=False,
        preprocess_serialized_examples=preprocess_serialized,
    )
    batches = list(gen_merged.batch_iterator())
    self.assertLen(batches, 3)
    self.assertEqual(serialized_count, 5)

    # Fallback single-sample path when preprocess_graph is also set.
    serialized_count = 0
    graph_count = 0

    def preprocess_graph(sample):
      nonlocal graph_count
      graph_count += 1
      return sample

    gen_fallback = dataset.SampleGeneratorFromAnything(
        graph=path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.PATH_TF_SAMPLE_TF_RECORD,
        drop_remainder=False,
        shuffle=False,
        preprocess_graph=preprocess_graph,
        preprocess_serialized_examples=preprocess_serialized,
    )
    batches = list(gen_fallback.batch_iterator())
    self.assertLen(batches, 3)
    self.assertEqual(serialized_count, 5)
    self.assertEqual(graph_count, 5)

  def _static_shape_samples_generator(
      self,
      padded_num_samples: int,
      drop_remainder: bool,
      split_overflow_padding_error: bool,
  ) -> dataset.SampleGeneratorFromAnything:
    """Creates a generator of batches of 2 samples, out of 21 static samples.

    The i-th sample is identified by its feature "f3" (set to i).

    Args:
      padded_num_samples: Number of samples that fit in the padding.
      drop_remainder: Whether to drop the last (incomplete) batch.
      split_overflow_padding_error: Whether to split the batches that do not fit
        in the padding.

    Returns:
      The generator.
    """
    path = os.path.join(self.create_tempdir().full_path, "samples@5.tfrecord")
    schema = gen_test_graph.generate_schema(variable_length=False)

    def samples():
      for sample_idx in range(21):
        sample = gen_test_graph.generate_in_memory_graph(variable_length=False)
        sample.node_sets["n2"].features["f3"][:] = sample_idx
        yield sample

    sample = next(samples())
    tf_graph_sample.write_tfgnn_graphs(samples(), path, schema=schema)
    padding = dataset.padding_lib.Padding(
        node_sets={
            node_set_name: dataset.padding_lib.NodeSetPadding(
                num_nodes=padded_num_samples
                * sample.node_sets[node_set_name].num_nodes
                + 1
            )
            for node_set_name in schema.node_sets
        },
        edge_sets={
            edge_set_name: dataset.padding_lib.EdgeSetPadding(
                num_edges=padded_num_samples
                * sample.edge_sets[edge_set_name].num_edges()
            )
            for edge_set_name in schema.edge_sets
        },
    )
    return dataset.SampleGeneratorFromAnything(
        graph=path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        drop_remainder=drop_remainder,
        shuffle=False,
        padding=padding,
        skip_overflow_padding_error=True,
        split_overflow_padding_error=split_overflow_padding_error,
    )

  def test_tf_gnn_samples_tfrecord_static_shape(self):
    # The padding fits a single sample: Each batch of 2 samples is split.
    generator = self._static_shape_samples_generator(
        padded_num_samples=1,
        drop_remainder=False,
        split_overflow_padding_error=True,
    )
    merger = dataset.merge_lib.GraphMerger(generator.schema, generator.padding)
    expected_batches = {
        int(sample.node_sets["n2"].features["f3"][0]): merger([sample])
        for sample in generator.single_iterator()
    }
    self.assertCountEqual(expected_batches, range(21))
    batches = {
        int(batch.node_sets["n2"].features["f3"][0]): (batch, offsets)
        for batch, offsets in generator.batch_iterator()
    }
    self.assertCountEqual(batches, range(21))
    for sample_idx, batch in batches.items():
      test_util.assert_are_equal(self, batch, expected_batches[sample_idx])
    self.assertEqual(generator.num_skipped_samples, 0)

  @parameterized.parameters((False, 11), (True, 10))
  def test_tf_gnn_samples_tfrecord_static_shape_drop_remainder(
      self, drop_remainder, expected_num_batches
  ):
    generator = self._static_shape_samples_generator(
        padded_num_samples=2,
        drop_remainder=drop_remainder,
        split_overflow_padding_error=True,
    )
    sample_idxs = []
    for batch, offsets in generator.batch_iterator():
      num_samples = len(offsets["n2"]) - 1
      # A sample has two "n2" nodes.
      sample_idxs.extend(
          batch.node_sets["n2"].features["f3"][: 2 * num_samples : 2].tolist()
      )
    self.assertLen(sample_idxs, 20 if drop_remainder else 21)
    self.assertLen(set(sample_idxs), len(sample_idxs))
    self.assertLen(list(generator.batch_iterator()), expected_num_batches)

  def test_tf_gnn_samples_tfrecord_static_shape_skip(self):
    # Without split, the batches of 2 samples are skipped. Only the last
    # (incomplete) batch fits in the padding.
    generator = self._static_shape_samples_generator(
        padded_num_samples=1,
        drop_remainder=False,
        split_overflow_padding_error=False,
    )
    self.assertLen(list(generator.batch_iterator()), 1)
    self.assertEqual(generator.num_skipped_samples, 20)

  def test_tf_gnn_samples_tfrecord_static_shape_early_stop(self):
    generator = self._static_shape_samples_generator(
        padded_num_samples=2,
        drop_remainder=False,
        split_overflow_padding_error=True,
    )
    iterator = generator.batch_iterator()
    next(iterator)
    # The batches being merged in the background are dropped.
    del iterator

  def test_graph_sample_generator(self):
    schema = gen_test_graph.generate_schema()
    samples = [gen_test_graph.generate_in_memory_graph() for _ in range(5)]
    closed = False

    def _sample_iter():
      nonlocal closed
      try:
        yield from samples
      finally:
        closed = True

    self.assertEqual(
        dataset.resolve_graph_format(_sample_iter),
        dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
    )
    generator = dataset.SampleGeneratorFromAnything(
        graph=_sample_iter,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.AUTO,
        drop_remainder=False,
        shuffle=False,
    )
    self.assertEqual(
        generator.format, dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR
    )
    batches = list(generator.batch_iterator())
    self.assertLen(batches, 3)
    self.assertEqual(sum(len(offsets["n1"]) - 1 for _, offsets in batches), 5)
    self.assertLen(list(generator.single_iterator()), 5)

    # Verify early close of batch_iterator closes the underlying iterator.
    closed = False
    batch_it = generator.batch_iterator()
    next(batch_it)
    batch_it.close()  # pyrefly: ignore[missing-attribute]
    self.assertTrue(closed)

    with self.assertRaises(TypeError):
      dataset.SampleGeneratorFromAnything(
          graph="/not/a/callable",
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="n1"
          ),
          format=dataset.GraphFormat.GRAPH_SAMPLE_GENERATOR,
          drop_remainder=False,
          shuffle=False,
      )

  def test_not_supported(self):
    schema = gen_test_graph.generate_schema()
    with self.assertRaises(ValueError):
      dataset.SampleGeneratorFromAnything(
          graph=[1, 2, 3],  # pyrefly: ignore[bad-argument-type]
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="N1"
          ),
          format=dataset.GraphFormat.AUTO,
          drop_remainder=False,
          shuffle=False,
      )

  def _create_temporal_test_graph_and_schema(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "alerts": schema_lib.NodeSchema(
                features={
                    "creation_time": schema_util.creation_time(),
                    "label": schema_util.float32_numerical(),
                }
            ),
            "hardware": schema_lib.NodeSchema(
                features={
                    "time": schema_util.creation_time(
                        shape=(None,), is_timeseries=True
                    ),
                    "signal": schema_util.float32_numerical(
                        shape=(None,), is_timeseries=True
                    ),
                }
            ),
        },
        edge_sets={
            "alert_to_hw": schema_lib.EdgeSchema(
                source="alerts",
                target="hardware",
                features={},
            ),
            "hw_to_alert": schema_lib.EdgeSchema(
                source="hardware",
                target="alerts",
                features={},
            ),
        },
    )

    alerts_nodes = in_memory_graph.InMemoryNodeSet(
        num_nodes=4,
        features={
            "creation_time": np.array([100, 200, 300, 400], dtype=np.int64),
            "label": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        },
    )
    hardware_nodes = in_memory_graph.InMemoryNodeSet(
        num_nodes=2,
        features={
            "time": np.array(
                [
                    np.array([50, 80, 120], dtype=np.int64),
                    np.array([150, 250], dtype=np.int64),
                ],
                dtype=object,
            ),
            "signal": np.array(
                [
                    np.array([1.5, 2.5, 3.5], dtype=np.float32),
                    np.array([4.5, 5.5], dtype=np.float32),
                ],
                dtype=object,
            ),
        },
    )
    alert_to_hw = in_memory_graph.InMemoryEdgeSet(
        adjacency=np.array([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=np.int64),
        features={},
    )
    hw_to_alert = in_memory_graph.InMemoryEdgeSet(
        adjacency=np.array([[0, 0, 1, 1], [0, 1, 2, 3]], dtype=np.int64),
        features={},
    )
    graph = in_memory_graph.InMemoryGraph(
        node_sets={"alerts": alerts_nodes, "hardware": hardware_nodes},
        edge_sets={"alert_to_hw": alert_to_hw, "hw_to_alert": hw_to_alert},
    )
    return graph, schema

  def test_temporal_sampling(self):
    graph, schema = self._create_temporal_test_graph_and_schema()

    generator = dataset.SampleGeneratorFromAnything(
        graph=graph,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="alerts",
            num_hops=1,
            hop_width=2,
            temporal_sampling=True,
            max_timeseries_len=3,
        ),
        temporal=True,
        drop_remainder=False,
        shuffle=False,
    )

    self.assertNotIn(
        "time_mask", generator.output_schema().node_sets["hardware"].features
    )
    num_batches = 0
    for sample, _ in generator.batch_iterator():
      in_memory_graph_validate_lib.validate_graph(
          sample, generator.output_schema(), raise_on_warning=False
      )
      num_batches += 1

    self.assertEqual(num_batches, 2)

  def test_temporal_sampling_requires_seed_timestamps(self):
    graph = gen_test_graph.generate_in_memory_graph(True, False)
    schema = gen_test_graph.generate_schema(True, False, True, False)
    with self.assertRaisesRegex(
        ValueError, "no creation timestamp feature was found"
    ):
      dataset.SampleGeneratorFromAnything(
          graph=graph,
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              num_hops=1,
              hop_width=2,
          ),
          temporal=True,
          drop_remainder=False,
          shuffle=False,
      )

  def test_non_in_memory_format_temporal_raises(self):
    _, schema = self._create_temporal_test_graph_and_schema()
    with self.assertRaisesRegex(
        ValueError,
        "only supported for GraphFormat.IN_MEMORY_GRAPH",
    ):
      dataset.SampleGeneratorFromAnything(
          graph="dummy.bagz",
          schema=schema,
          batch_size=2,
          seed_node_idxs=None,
          sampling_config=sampling_config_lib.SimpleSamplingConfig(
              seed_nodeset="alerts",
              num_hops=1,
              hop_width=2,
              temporal_sampling=True,
          ),
          temporal=True,
          drop_remainder=False,
          shuffle=False,
      )

  def test_skip_overflow_padding_error_splits_batch(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    padding = _single_sample_padding(graph, schema)

    generator_split = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=padding,
        skip_overflow_padding_error=True,
        split_overflow_padding_error=True,
    )
    batches = list(generator_split.batch_iterator())
    self.assertLen(batches, 2)
    total_graphs = sum(len(offsets["n1"]) - 1 for _, offsets in batches)
    self.assertEqual(total_graphs, 2)

    generator_skip_only = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=padding,
        skip_overflow_padding_error=True,
        split_overflow_padding_error=False,
    )
    self.assertEmpty(list(generator_skip_only.batch_iterator()))

  def test_skip_overflow_padding_error_false_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    generator = _make_sample_generator(
        graph,
        schema,
        batch_size=2,
        padding=_single_sample_padding(graph, schema),
        skip_overflow_padding_error=False,
    )
    with self.assertRaises(dataset.merge_lib.InsufficientPaddingError):
      list(generator.batch_iterator())

  def test_preprocess_merged_graph_in_memory_and_tf_sample(self):
    graph = gen_test_graph.generate_in_memory_graph(variable_length=False)
    schema = gen_test_graph.generate_schema(variable_length=False)
    seen_offsets = []

    def scale_f2(
        merged: in_memory_graph.InMemoryGraph,
        offsets: dict[str, np.ndarray],
    ) -> in_memory_graph.InMemoryGraph:
      seen_offsets.append(offsets)
      node_sets = dict(merged.node_sets)
      n1 = node_sets["n1"]
      features = dict(n1.features)
      features["f2"] = features["f2"] * 10
      node_sets["n1"] = in_memory_graph.InMemoryNodeSet(
          num_nodes=n1.num_nodes, features=features
      )
      return in_memory_graph.InMemoryGraph(
          node_sets=node_sets, edge_sets=merged.edge_sets
      )

    base_gen = _make_sample_generator(graph, schema, batch_size=2)
    base_batches = list(base_gen.batch_iterator())

    hooked_gen = _make_sample_generator(
        graph, schema, batch_size=2, preprocess_merged_graph=scale_f2
    )
    hooked_batches = list(hooked_gen.batch_iterator())
    self.assertLen(hooked_batches, len(base_batches))
    self.assertLen(seen_offsets, len(base_batches))
    for (base_g, base_off), (hooked_g, hooked_off) in zip(
        base_batches, hooked_batches, strict=True
    ):
      np.testing.assert_array_equal(
          hooked_g.node_sets["n1"].features["f2"],
          base_g.node_sets["n1"].features["f2"] * 10,
      )
      test_util.assert_are_equal(self, hooked_off, base_off)

    # Also verify on PATH_TF_SAMPLE_TF_RECORD (fused C++ merged read path).
    self.assertTrue(tf_graph_sample.can_read_merged_tfgnn_graphs(schema))
    samples_path = os.path.join(self.create_tempdir().full_path, "s.tfrecord")
    tf_graph_sample.write_tfgnn_graphs_single_file(
        (sample for sample in base_gen.single_iterator()), samples_path, schema
    )
    seen_offsets.clear()
    tf_gen = dataset.SampleGeneratorFromAnything(
        graph=samples_path,
        schema=schema,
        batch_size=2,
        seed_node_idxs=None,
        sampling_config=sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n1"
        ),
        format=dataset.GraphFormat.PATH_TF_SAMPLE_TF_RECORD,
        drop_remainder=False,
        shuffle=False,
        preprocess_merged_graph=scale_f2,
    )
    tf_batches = list(tf_gen.batch_iterator())
    self.assertLen(tf_batches, len(base_batches))
    self.assertLen(seen_offsets, len(base_batches))
    for (base_g, _), (tf_g, _) in zip(base_batches, tf_batches, strict=True):
      np.testing.assert_array_equal(
          tf_g.node_sets["n1"].features["f2"],
          base_g.node_sets["n1"].features["f2"] * 10,
      )

  def test_compute_normalized_feature_cache_plan(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={"f1": schema_util.float32_numerical(shape=())}
            )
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
    stats = statistics_lib.GraphFeatureStatistics(
        node_sets={
            "n1": statistics_lib.FeatureSetStatistics(
                features={
                    "f1": statistics_lib.FeatureStatistics(
                        count=2,
                        minimum=0.0,
                        maximum=1.0,
                        quantiles=[0.0, 1.0],
                        mean=0.5,
                    )
                }
            )
        },
        edge_sets={
            "e1": statistics_lib.FeatureSetStatistics(
                features={
                    "w": statistics_lib.FeatureStatistics(
                        count=2,
                        minimum=0.0,
                        maximum=1.0,
                        quantiles=[0.0, 1.0],
                        mean=0.5,
                    )
                }
            )
        },
    )
    normalizer = normalize_lib.auto_normalize(schema, stats)
    graph = in_memory_graph.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph.InMemoryNodeSet(
                num_nodes=2,
                features={"f1": np.array([0.0, 1.0], dtype=np.float32)},
            )
        },
        edge_sets={
            "e1": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={"w": np.array([0.5], dtype=np.float32)},
            ),
            "e2": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64), features={}
            ),
        },
    )
    plan = dataset.compute_normalized_feature_cache_plan(
        graph, schema, normalizer, has_sample_preprocessing=False
    )
    self.assertTrue(plan.can_cache)
    self.assertEqual(plan.cached_edge_sets, frozenset(["e1"]))

    # Non-InMemoryGraph disables caching.
    non_mem_plan = dataset.compute_normalized_feature_cache_plan(
        "/tmp/samples.tfrecord",
        schema,
        normalizer,
        has_sample_preprocessing=False,
    )
    self.assertFalse(non_mem_plan.can_cache)
    self.assertEqual(non_mem_plan.cached_edge_sets, frozenset())

    # Empty featured edge set disables caching.
    empty_e1_graph = in_memory_graph.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e1": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64),
                features={"w": np.zeros((0,), dtype=np.float32)},
            ),
            "e2": graph.edge_sets["e2"],
        },
    )
    empty_plan = dataset.compute_normalized_feature_cache_plan(
        empty_e1_graph, schema, normalizer, has_sample_preprocessing=False
    )
    self.assertFalse(empty_plan.can_cache)

  def test_set_sampler_returns_node_idxs_only_with_edge_idx_sets(self):
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={"w": schema_util.float32_numerical(shape=())},
            ),
            "e2": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
        },
    )
    graph = in_memory_graph.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph.InMemoryNodeSet(num_nodes=2, features={})
        },
        edge_sets={
            "e1": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
                features={"w": np.array([1.0], dtype=np.float32)},
            ),
            "e2": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.array([[1], [0]], dtype=np.int64), features={}
            ),
        },
    )
    generator = _make_sample_generator(graph, schema, batch_size=2)
    generator.set_sampler_returns_node_idxs_only(
        True, edge_idx_sets=frozenset(["e1"])
    )
    sample, _ = next(generator.batch_iterator())
    self.assertIn("#idx", sample.node_sets["n1"].features)
    self.assertIn("#idx", sample.edge_sets["e1"].features)
    self.assertNotIn("w", sample.edge_sets["e1"].features)
    self.assertNotIn("#idx", sample.edge_sets["e2"].features)


if __name__ == "__main__":
  absltest.main()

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

"""Tests for shared batched inference and normalization helpers."""

from absl.testing import absltest
from dgf.src.data import in_memory_graph
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.ten_lines import inference
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import schema_util
import jax.numpy as jnp
import numpy as np


def _make_simple_graph_and_schema(
    *, with_timestamp: bool = False
) -> tuple[in_memory_graph.InMemoryGraph, schema_lib.GraphSchema]:
  features: dict[str, np.ndarray] = {
      "f": np.array(
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32
      ),
  }
  feature_schemas: dict[str, schema_lib.FeatureSchema] = {
      "f": schema_util.float32_numerical(shape=(2,)),
  }
  if with_timestamp:
    features["t"] = np.array([100, 200, 300, 400], dtype=np.int64)
    feature_schemas["t"] = schema_util.creation_time()

  graph = in_memory_graph.InMemoryGraph(
      node_sets={
          "n": in_memory_graph.InMemoryNodeSet(features=features, num_nodes=4)
      },
      edge_sets={
          "e": in_memory_graph.InMemoryEdgeSet(
              adjacency=np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64),
              features={},
          )
      },
  )
  schema = schema_lib.GraphSchema(
      node_sets={"n": schema_lib.NodeSchema(features=feature_schemas)},
      edge_sets={
          "e": schema_lib.EdgeSchema(
              source="n",
              target="n",
              features={},
          )
      },
  )
  return graph, schema


def _make_padding(
    node_counts: dict[str, int],
    edge_counts: dict[str, int],
) -> padding_data_lib.Padding:
  return padding_data_lib.Padding(
      node_sets={
          k: padding_data_lib.NodeSetPadding(num_nodes=v)
          for k, v in node_counts.items()
      },
      edge_sets={
          k: padding_data_lib.EdgeSetPadding(num_edges=v)
          for k, v in edge_counts.items()
      },
  )


def _make_sampling_plan(
    seed_nodeset: str,
    schema: schema_lib.GraphSchema,
    *,
    num_hops: int = 1,
    hop_width: int = 2,
) -> sampling_config_lib.SamplingPlan:
  return sampling_config_lib.simple_sampling_config_to_sampling_plan(
      sampling_config_lib.SimpleSamplingConfig(
          seed_nodeset=seed_nodeset,
          num_hops=num_hops,
          hop_width=hop_width,
      ),
      schema,
  )


def _sampled_node_features(random_seed: int) -> list[np.ndarray]:
  """Samples batches from a graph where each node has several neighbors.

  Args:
    random_seed: Seed of the neighborhood sampling.

  Returns:
    The feature f of the nodes of each batch, which tells which neighbors were
    sampled.
  """
  graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
  # Each node is connected to the 3 other nodes, and one of them is sampled.
  sources, targets = np.nonzero(~np.eye(4, dtype=bool))
  graph = in_memory_graph.InMemoryGraph(
      node_sets=graph.node_sets,
      edge_sets={
          "e": in_memory_graph.InMemoryEdgeSet(
              adjacency=np.stack([sources, targets]), features={}
          )
      },
  )
  batches = inference.generate_normalized_batches(
      graph,
      np.tile(np.arange(4, dtype=np.int32), 4),
      schema=schema,
      sampling_plan=_make_sampling_plan("n", schema, num_hops=2, hop_width=1),
      padding=_make_padding({"n": 64}, {"e": 64}),
      normalizer=_RecordingNormalizer(  # pyrefly: ignore[bad-argument-type]
          accepted_kwargs=set()
      ),
      target_nodeset="n",
      batch_size=4,
      random_seed=random_seed,
      verbose=0,
  )
  return [
      np.asarray(batch.normalized_merged_graph.node_sets["n"].features["f"])
      for batch in batches
  ]


class _RecordingNormalizer:
  """Minimal normalizer stub that records kwargs passed to normalize_numpy."""

  def __init__(
      self,
      accepted_kwargs: set[str],
      schema: schema_lib.GraphSchema | None = None,
  ):
    self.accepted_kwargs = accepted_kwargs
    self._schema = schema
    self.received_kwargs_list: list[dict[str, object]] = []

  def output_schema(self) -> schema_lib.GraphSchema:
    if self._schema is not None:
      return self._schema
    return schema_lib.GraphSchema(node_sets={}, edge_sets={})

  def normalize_numpy(
      self, sample: in_memory_graph.InMemoryGraph, **kwargs
  ) -> in_memory_graph.InMemoryGraph:
    self.received_kwargs_list.append(kwargs)
    return sample


class InferenceTest(absltest.TestCase):

  def test_normalize_merged_graph_with_and_without_seed_timestamps(self):
    _, schema = _make_simple_graph_and_schema(with_timestamp=True)
    merged_graph = in_memory_graph.InMemoryGraph(
        node_sets={
            "n": in_memory_graph.InMemoryNodeSet(
                features={
                    "f": np.zeros((2, 2), dtype=np.float32),
                    "t": np.array([10, 20], dtype=np.int64),
                },
                num_nodes=2,
            ),
        },
        edge_sets={
            "e": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64),
                features={},
            ),
        },
    )
    merge_offsets = {
        "n": np.array([0, 1, 2], dtype=np.int32),
        "e": np.array([0, 0, 0], dtype=np.int32),
    }

    normalizer_with_ts = _RecordingNormalizer(
        accepted_kwargs={"seed_timestamps"}
    )
    out = inference.normalize_merged_graph(
        merged_graph,
        merge_offsets,
        schema=schema,
        normalizer=normalizer_with_ts,  # pyrefly: ignore[bad-argument-type]
        target_nodeset="n",
    )
    self.assertIs(out, merged_graph)
    self.assertLen(normalizer_with_ts.received_kwargs_list, 1)
    received = normalizer_with_ts.received_kwargs_list[0]
    self.assertIn("seed_timestamps", received)
    np.testing.assert_array_equal(
        received["seed_timestamps"]["n"],  # pyrefly: ignore[bad-index]
        np.array([10, 20]),
    )

    normalizer_without_ts = _RecordingNormalizer(accepted_kwargs=set())
    out_no_ts = inference.normalize_merged_graph(
        merged_graph,
        merge_offsets,
        schema=schema,
        normalizer=normalizer_without_ts,  # pyrefly: ignore[bad-argument-type]
        target_nodeset="n",
    )
    self.assertIs(out_no_ts, merged_graph)
    self.assertEqual(normalizer_without_ts.received_kwargs_list, [{}])

  def test_normalize_merged_graph_raises_when_missing_creation_time(self):
    _, schema_no_ts = _make_simple_graph_and_schema(with_timestamp=False)
    merged_graph = in_memory_graph.InMemoryGraph(
        node_sets={
            "n": in_memory_graph.InMemoryNodeSet(
                features={"f": np.zeros((2, 2), dtype=np.float32)},
                num_nodes=2,
            ),
        },
        edge_sets={},
    )
    merge_offsets = {"n": np.array([0, 1, 2], dtype=np.int32)}
    normalizer_with_ts = _RecordingNormalizer(
        accepted_kwargs={"seed_timestamps"}
    )

    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n' must have a creation time feature",
    ):
      inference.normalize_merged_graph(
          merged_graph,
          merge_offsets,
          schema=schema_no_ts,
          normalizer=normalizer_with_ts,  # pyrefly: ignore[bad-argument-type]
          target_nodeset="n",
      )

  def test_generate_normalized_batches_splits_on_padding_overflow(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    sampling_plan = _make_sampling_plan("n", schema)
    normalizer = _RecordingNormalizer(accepted_kwargs=set())

    # Tight padding that fits 1 sample (up to 4 nodes including sentinel, 3
    # edges) but overflows on a merged batch of 2 samples (requiring 7 nodes),
    # forcing `sample_merged_sub_batches` to split.
    tight_padding = _make_padding({"n": 4}, {"e": 3})
    seed_idxs = np.array([0, 1, 2, 3], dtype=np.int32)
    batches = list(
        inference.generate_normalized_batches(
            graph,
            seed_idxs,
            schema=schema,
            sampling_plan=sampling_plan,
            padding=tight_padding,
            normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
            target_nodeset="n",
            batch_size=2,
            random_seed=None,
            verbose=0,
        )
    )
    # Every seed node is yielded in order without being skipped.
    self.assertLen(batches, 4)
    concatenated_seed_idxs = np.concatenate(
        [
            b.batch_seed_node_idxs
            for b in batches
            if b.batch_seed_node_idxs is not None
        ],
        axis=0,
    )
    np.testing.assert_array_equal(concatenated_seed_idxs, seed_idxs)
    for b in batches:
      self.assertEqual(b.merged_seed_node_idxs.shape, (1,))
      self.assertEqual(b.jax_batch[1].shape, (1,))
      self.assertEqual(b.jax_batch[0].node_sets["n"].num_nodes, 4)

  def test_generate_normalized_batches_random_seed(self):
    first = _sampled_node_features(random_seed=1)
    self.assertLen(first, 4)
    # The same seed samples the same neighbors.
    for batch, other_batch in zip(
        first, _sampled_node_features(random_seed=1), strict=True
    ):
      np.testing.assert_array_equal(batch, other_batch)
    # Another seed samples other neighbors.
    self.assertFalse(
        all(
            np.array_equal(batch, other_batch)
            for batch, other_batch in zip(
                first, _sampled_node_features(random_seed=2), strict=True
            )
        )
    )

  def test_generate_normalized_batches_temporal_sampling(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(False)
    sampling_plan = _make_sampling_plan("n1", schema)
    normalizer = _RecordingNormalizer(accepted_kwargs={"seed_timestamps"})
    padding = _make_padding(
        {name: 32 for name in schema.node_sets},
        {name: 32 for name in schema.edge_sets},
    )
    seed_idxs = np.array([0, 1, 2], dtype=np.int32)
    batches = list(
        inference.generate_normalized_batches(
            graph,
            seed_idxs,
            schema=schema,
            sampling_plan=sampling_plan,
            padding=padding,
            normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
            target_nodeset="n1",
            batch_size=2,
            random_seed=None,
            temporal_sampling=True,
            verbose=0,
        )
    )
    self.assertLen(batches, 2)
    np.testing.assert_array_equal(
        np.concatenate(
            [
                b.batch_seed_node_idxs
                for b in batches
                if b.batch_seed_node_idxs is not None
            ],
            axis=0,
        ),
        seed_idxs,
    )
    self.assertLen(normalizer.received_kwargs_list, 2)
    for kwargs in normalizer.received_kwargs_list:
      self.assertIn("seed_timestamps", kwargs)

  def test_generate_normalized_batches_temporal_raises_without_timestamp(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    sampling_plan = _make_sampling_plan("n", schema)
    normalizer = _RecordingNormalizer(accepted_kwargs=set())
    padding = _make_padding({"n": 16}, {"e": 16})

    with self.assertRaisesRegex(
        ValueError,
        "The target nodeset 'n' must have a creation time feature when"
        " temporal_sampling=True.",
    ):
      list(
          inference.generate_normalized_batches(
              graph,
              np.array([0, 1], dtype=np.int32),
              schema=schema,
              sampling_plan=sampling_plan,
              padding=padding,
              normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
              target_nodeset="n",
              batch_size=2,
              random_seed=None,
              temporal_sampling=True,
              verbose=0,
          )
      )

  def test_generate_normalized_batches_from_samples(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    sampling_plan = _make_sampling_plan("n", schema)
    sampler = in_memory_sampler_lib.create_sampler(
        graph=graph,
        plan=sampling_plan,
        schema=schema,
        batch_size=1,
    )
    samples = [sampler.sample(i) for i in range(4)]
    normalizer = _RecordingNormalizer(accepted_kwargs=set())

    # Tight padding forces sub-batch splitting when merging 2 samples at a time.
    tight_padding = _make_padding({"n": 4}, {"e": 3})
    batches = list(
        inference.generate_normalized_batches_from_samples(
            iter(samples),
            schema=schema,
            padding=tight_padding,
            normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
            target_nodeset="n",
            batch_size=2,
            verbose=0,
        )
    )
    self.assertLen(batches, 4)
    total_seeds = sum(b.merged_seed_node_idxs.shape[0] for b in batches)
    self.assertEqual(total_seeds, 4)

    # Comfortable padding merges 2 samples per batch without splitting.
    wide_padding = _make_padding({"n": 16}, {"e": 16})
    wide_batches = list(
        inference.generate_normalized_batches_from_samples(
            iter(samples),
            schema=schema,
            padding=wide_padding,
            normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
            target_nodeset="n",
            batch_size=2,
            verbose=0,
        )
    )
    self.assertLen(wide_batches, 2)
    for b in wide_batches:
      self.assertEqual(b.merged_seed_node_idxs.shape, (2,))
      self.assertIsNone(b.batch_seed_node_idxs)

  def test_merged_graph_to_normalized_batch(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    padding = _make_padding({"n": 8}, {"e": 8})
    merged_graph, merge_offsets = merge_lib.GraphMerger(
        schema=schema,
        padding=padding,
    )([graph])
    normalizer = _RecordingNormalizer(accepted_kwargs=set())
    batch = inference.merged_graph_to_normalized_batch(
        merged_graph,
        merge_offsets,
        schema=schema,
        normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
        target_nodeset="n",
        batch_seed_node_idxs=np.array([0], dtype=np.int32),
    )
    assert batch.batch_seed_node_idxs is not None
    np.testing.assert_array_equal(batch.batch_seed_node_idxs, np.array([0]))
    np.testing.assert_array_equal(batch.merged_seed_node_idxs, np.array([0]))
    self.assertEqual(batch.jax_batch[0].node_sets["n"].num_nodes, 8)

  def test_pad_seed_offsets(self):
    padded = inference.pad_seed_offsets(
        np.array([2, 5], dtype=np.int32), padded_size=4
    )
    self.assertEqual(padded.dtype, jnp.int32)
    np.testing.assert_array_equal(np.asarray(padded), np.array([2, 5, 0, 0]))
    exact = inference.pad_seed_offsets(
        np.array([1, 3], dtype=np.int32), padded_size=2
    )
    np.testing.assert_array_equal(np.asarray(exact), np.array([1, 3]))

  def test_should_cache_normalized_features_num_cached_graphs(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    normalizer = _RecordingNormalizer(accepted_kwargs=set(), schema=schema)
    # 4 graph nodes, batch_size=2, padded_nodes_per_batch=2, num_examples=4 ->
    # num_sampled_nodes = 4 * 2 / 2 = 4.
    self.assertTrue(
        inference.should_cache_normalized_features(
            graph,
            schema,
            normalizers=(normalizer,),  # pyrefly: ignore[bad-argument-type]
            padded_nodes_per_batch=2,
            batch_size=2,
            num_examples=4,
            temporal_sampling=False,
            num_cached_graphs=1,
            allow_temporal_edge_only=False,
        )
    )
    self.assertFalse(
        inference.should_cache_normalized_features(
            graph,
            schema,
            normalizers=(normalizer,),  # pyrefly: ignore[bad-argument-type]
            padded_nodes_per_batch=2,
            batch_size=2,
            num_examples=4,
            temporal_sampling=False,
            num_cached_graphs=2,
            allow_temporal_edge_only=False,
        )
    )

  def test_should_cache_normalized_features_empty_edgeset_with_features(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    empty_edge_graph = in_memory_graph.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e": in_memory_graph.InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64),
                features={"w": np.zeros((0,), dtype=np.float32)},
            )
        },
    )
    edge_feature_schema = schema_lib.GraphSchema(
        node_sets=schema.node_sets,
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={"w": schema_util.float32_numerical(shape=())},
            )
        },
    )
    normalizer_with_edge_features = _RecordingNormalizer(
        accepted_kwargs=set(), schema=edge_feature_schema
    )
    self.assertFalse(
        inference.should_cache_normalized_features(
            empty_edge_graph,
            edge_feature_schema,
            normalizers=(normalizer_with_edge_features,),  # pyrefly: ignore[bad-argument-type]
            padded_nodes_per_batch=2,
            batch_size=2,
            num_examples=4,
            temporal_sampling=False,
            num_cached_graphs=1,
            allow_temporal_edge_only=False,
        )
    )
    # Empty edge set with no normalized features does not block caching.
    normalizer_without_edge_features = _RecordingNormalizer(
        accepted_kwargs=set(), schema=schema
    )
    self.assertTrue(
        inference.should_cache_normalized_features(
            empty_edge_graph,
            schema,
            normalizers=(normalizer_without_edge_features,),  # pyrefly: ignore[bad-argument-type]
            padded_nodes_per_batch=2,
            batch_size=2,
            num_examples=4,
            temporal_sampling=False,
            num_cached_graphs=1,
            allow_temporal_edge_only=False,
        )
    )

  def test_collect_arrays_on_host_flushes_in_chunks(self):
    empty = inference.collect_arrays_on_host([], empty_shape=(0, 3))
    self.assertEqual(empty.shape, (0, 3))
    self.assertEqual(empty.dtype, np.float32)

    batches = [
        jnp.array([[1.0, 2.0]], dtype=jnp.float32),
        jnp.array([[3.0, 4.0]], dtype=jnp.float32),
        jnp.array([[5.0, 6.0]], dtype=jnp.float32),
    ]
    result = inference.collect_arrays_on_host(
        batches, empty_shape=(0, 2), flush_every_n_batches=2
    )
    self.assertIsInstance(result, np.ndarray)
    np.testing.assert_allclose(
        result,
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
    )

  def test_generate_normalized_batches_explicit_seed_timestamps_and_padding(
      self,
  ):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    sampling_plan = _make_sampling_plan("n", schema)
    normalizer = _RecordingNormalizer(accepted_kwargs={"seed_timestamps"})
    padding = _make_padding({"n": 16}, {"e": 16})
    seed_idxs = np.array([0, 1, 2], dtype=np.int32)
    seed_timestamps = np.array([10, 20, 30], dtype=np.int64)
    batches = list(
        inference.generate_normalized_batches(
            graph,
            seed_idxs,
            schema=schema,
            sampling_plan=sampling_plan,
            padding=padding,
            normalizer=normalizer,  # pyrefly: ignore[bad-argument-type]
            target_nodeset="n",
            batch_size=2,
            random_seed=None,
            verbose=0,
            seed_timestamps=seed_timestamps,
            padded_seed_count=2,
        )
    )
    self.assertLen(batches, 2)
    self.assertEqual(batches[0].jax_batch[1].shape, (2,))
    self.assertEqual(batches[1].jax_batch[1].shape, (2,))
    self.assertLen(batches[1].merged_seed_node_idxs, 1)
    self.assertLen(normalizer.received_kwargs_list, 2)

  def test_prepare_prenormalized_graph_temporal_preserves_edge_features(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    graph = in_memory_graph.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e": in_memory_graph.InMemoryEdgeSet(
                adjacency=graph.edge_sets["e"].adjacency,
                features={
                    "w": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                    "ts": np.array([10, 20, 30, 40], dtype=np.int64),
                },
            )
        },
    )
    sampling_schema = schema_lib.GraphSchema(
        node_sets=schema.node_sets,
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={
                    "w": schema_util.float32_numerical(shape=()),
                    "ts": schema_util.creation_time(),
                },
            )
        },
    )
    normalized_schema = schema_lib.GraphSchema(
        node_sets=schema.node_sets,
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={"w_norm": schema_util.float32_numerical(shape=())},
            )
        },
    )

    class _EdgeNormalizer:
      accepted_kwargs = set()

      def normalize_numpy(self, sample):
        return in_memory_graph.InMemoryGraph(
            node_sets=sample.node_sets,
            edge_sets={
                "e": in_memory_graph.InMemoryEdgeSet(
                    adjacency=sample.edge_sets["e"].adjacency,
                    features={
                        "w_norm": sample.edge_sets["e"].features["w"] * 2
                    },
                )
            },
        )

    norm_graph, sampler_schema = inference.prepare_prenormalized_graph(
        graph,
        _EdgeNormalizer(),  # pyrefly: ignore[bad-argument-type]
        normalized_schema,
        sampling_schema,
        temporal_sampling=True,
    )
    self.assertIn("w_norm", norm_graph.edge_sets["e"].features)
    self.assertIn("#raw_creation_time", norm_graph.edge_sets["e"].features)
    self.assertIn("w_norm", sampler_schema.edge_sets["e"].features)
    self.assertTrue(
        sampler_schema.edge_sets["e"]
        .features["#raw_creation_time"]
        .is_creation_time
    )

    plan = sampling_config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config_lib.SimpleSamplingConfig(
            seed_nodeset="n", num_hops=1, hop_width=4, temporal_sampling=True
        ),
        sampler_schema,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph=norm_graph,
        plan=plan,
        schema=sampler_schema,
        batch_size=2,
        padding=_make_padding({"n": 16}, {"e": 16}),
    )
    batches = inference.sample_normalized_sub_batches(
        sampler,
        np.array([0, 1], dtype=np.int32),
        schema=sampling_schema,
        normalizer=_EdgeNormalizer(),  # pyrefly: ignore[bad-argument-type]
        target_nodeset="n",
        temporal_sampling=True,
        is_normalized=True,
        seed_timestamps=np.array([25, 25], dtype=np.int64),
        masked_edge_idxs=None,
        timestamp_feature=None,
        padded_seed_count=2,
    )
    self.assertLen(batches, 1)
    sampled_edgeset = batches[0].normalized_merged_graph.edge_sets["e"]
    edge_features = sampled_edgeset.features
    self.assertIn("w_norm", edge_features)
    self.assertNotIn("#raw_creation_time", edge_features)
    self.assertNotIn("ts", edge_features)
    # Edges in the graph are 0->1 (w=1, ts=10), 1->2 (w=2, ts=20),
    # 2->3 (w=3, ts=30), 3->0 (w=4, ts=40). Padded edges are self-loops on the
    # sentinel node; with seed_timestamps=25, only edges with ts <= 25
    # (w_norm in {2.0, 4.0}) are sampled.
    adjacency = sampled_edgeset.adjacency
    real_edge_mask = adjacency[0] != adjacency[1]
    real_w_norm = edge_features["w_norm"][real_edge_mask]
    self.assertEqual(set(real_w_norm.tolist()), {2.0, 4.0})

  def test_prepare_prenormalized_graph_reuses_existing_raw_creation_time(self):
    graph, schema = _make_simple_graph_and_schema(with_timestamp=False)
    graph = in_memory_graph.InMemoryGraph(
        node_sets=graph.node_sets,
        edge_sets={
            "e": in_memory_graph.InMemoryEdgeSet(
                adjacency=graph.edge_sets["e"].adjacency,
                features={"ts": np.array([10, 20, 30, 40], dtype=np.int64)},
            )
        },
    )
    edge_schema = schema_lib.GraphSchema(
        node_sets=schema.node_sets,
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={"ts": schema_util.creation_time()},
            )
        },
    )
    normalizer = _RecordingNormalizer(
        accepted_kwargs=set(), schema=edge_schema
    )
    norm_graph, sampler_schema = inference.prepare_prenormalized_graph(
        graph,
        normalizer,  # pyrefly: ignore[bad-argument-type]
        edge_schema,
        edge_schema,
        temporal_sampling=True,
    )
    self.assertIn("ts", norm_graph.edge_sets["e"].features)
    self.assertNotIn("#raw_creation_time", norm_graph.edge_sets["e"].features)
    self.assertNotIn(
        "#raw_creation_time", sampler_schema.edge_sets["e"].features
    )


if __name__ == "__main__":
  absltest.main()

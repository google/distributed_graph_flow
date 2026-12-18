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

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import config as config_lib


class ConfigTest(parameterized.TestCase):

  def test_simple_sampling_config_to_sampling_config(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(features={}),
            "n2": schema_lib.NodeSchema(features={}),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n1", target="n2", features={}),
            "e2": schema_lib.EdgeSchema(source="n1", target="n1", features={}),
        },
    )
    simple_sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2
    )
    sampling_config = config_lib.simple_sampling_config_to_sampling_plan(
        simple_sampling_config, schema
    )
    PlanNode = config_lib.PlanNode
    PlanEdge = config_lib.PlanEdge
    expected_sampling_config = config_lib.SamplingPlan(
        root=PlanNode(
            nodeset="n1",
            children=[
                PlanEdge(
                    edgeset="e1",
                    reversed=False,
                    node=PlanNode(
                        nodeset="n2",
                        children=[
                            PlanEdge(
                                edgeset="e1",
                                reversed=True,
                                node=PlanNode(nodeset="n1", children=[]),
                                hop_width=5,
                            )
                        ],
                    ),
                    hop_width=5,
                ),
                PlanEdge(
                    edgeset="e2",
                    reversed=False,
                    node=PlanNode(
                        nodeset="n1",
                        children=[
                            PlanEdge(
                                edgeset="e1",
                                reversed=False,
                                node=PlanNode(nodeset="n2", children=[]),
                                hop_width=5,
                            ),
                            PlanEdge(
                                edgeset="e2",
                                reversed=False,
                                node=PlanNode(nodeset="n1", children=[]),
                                hop_width=5,
                            ),
                            PlanEdge(
                                edgeset="e2",
                                reversed=True,
                                node=PlanNode(nodeset="n1", children=[]),
                                hop_width=5,
                            ),
                        ],
                    ),
                    hop_width=5,
                ),
                PlanEdge(
                    edgeset="e2",
                    reversed=True,
                    node=PlanNode(
                        nodeset="n1",
                        children=[
                            PlanEdge(
                                edgeset="e1",
                                reversed=False,
                                node=PlanNode(nodeset="n2", children=[]),
                                hop_width=5,
                            ),
                            PlanEdge(
                                edgeset="e2",
                                reversed=False,
                                node=PlanNode(nodeset="n1", children=[]),
                                hop_width=5,
                            ),
                            PlanEdge(
                                edgeset="e2",
                                reversed=True,
                                node=PlanNode(nodeset="n1", children=[]),
                                hop_width=5,
                            ),
                        ],
                    ),
                    hop_width=5,
                ),
            ],
        )
    )
    self.assertEqual(sampling_config, expected_sampling_config)

  def test_simple_sampling_config_to_sampling_plan_with_max_timeseries_len(
      self,
  ):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(features={}),
        },
        edge_sets={},
    )
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=0, max_timeseries_len=10
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        simple_config, schema
    )
    self.assertEqual(plan.max_timeseries_len, 10)

  def test_default_max_timeseries_len(self):
    simple_config = config_lib.SimpleSamplingConfig(seed_nodeset="n1")
    self.assertEqual(simple_config.max_timeseries_len, 32)
    plan = config_lib.SamplingPlan(root=config_lib.PlanNode(nodeset="n1"))
    self.assertEqual(plan.max_timeseries_len, 32)

  @parameterized.parameters(True, False)
  def test_simple_sampling_config_to_sampling_plan_propagate_timestamp(
      self, propagate
  ):
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={},
    )
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=0,
        propagate_timestamp_to_edges=propagate,
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        simple_config, schema
    )
    self.assertEqual(plan.propagate_timestamp_to_edges, propagate)

  def test_edgesets_in_plan(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(features={}),
            "n2": schema_lib.NodeSchema(features={}),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n1", target="n2", features={}),
            # "e2" is not reachable from the seed nodeset "n1".
            "e2": schema_lib.EdgeSchema(source="n3", target="n3", features={}),
        },
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, reverse=True
        ),
        schema,
    )
    self.assertEqual(config_lib.edgesets_in_plan(plan), {"e1"})

  def test_edgesets_in_plan_without_edges(self):
    plan = config_lib.SamplingPlan(root=config_lib.PlanNode(nodeset="n1"))
    self.assertEmpty(config_lib.edgesets_in_plan(plan))

  def _two_hop_plan(self, **kwargs) -> config_lib.SamplingPlan:
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n1", target="n1", features={})
        },
    )
    return config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, reverse=False, **kwargs
        ),
        schema,
    )

  def test_temporal_strategy_propagated_and_serialized(self):
    plan = self._two_hop_plan(
        temporal_sampling=True,
        temporal_strategy=config_lib.TemporalStrategy.LAST,
    )
    edge = plan.root.children[0]
    self.assertEqual(edge.temporal_strategy, config_lib.TemporalStrategy.LAST)
    self.assertEqual(
        edge.node.children[0].temporal_strategy,
        config_lib.TemporalStrategy.LAST,
    )
    self.assertIn('"temporal_strategy": "LAST"', plan.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        config_lib.SamplingPlan.from_json(plan.to_json()),  # pyrefly: ignore[missing-attribute]
        plan,
    )

  def test_check_temporal_strategies(self):
    config_lib.check_temporal_strategies(self._two_hop_plan(), set())
    config_lib.check_temporal_strategies(
        self._two_hop_plan(
            temporal_sampling=True,
            temporal_strategy=config_lib.TemporalStrategy.LAST,
        ),
        {"e1"},
    )
    with self.assertRaisesRegex(ValueError, "requires temporal_sampling=True"):
      config_lib.check_temporal_strategies(
          self._two_hop_plan(
              temporal_strategy=config_lib.TemporalStrategy.LAST
          ),
          {"e1"},
      )
    with self.assertRaisesRegex(ValueError, "does not have a creation time"):
      config_lib.check_temporal_strategies(
          self._two_hop_plan(
              temporal_sampling=True,
              temporal_strategy=config_lib.TemporalStrategy.LAST,
          ),
          set(),
      )
    with self.assertRaisesRegex(ValueError, "only supported in SimpleSampling"):
      config_lib.PlanEdge(
          edgeset="e1",
          reversed=False,
          node=config_lib.PlanNode(nodeset="n1"),
          hop_width=2,
          temporal_strategy=config_lib.TemporalStrategy.AUTO,
      )
    mutated_edge = config_lib.PlanEdge(
        edgeset="e1",
        reversed=False,
        node=config_lib.PlanNode(nodeset="n1"),
        hop_width=2,
        temporal_strategy=config_lib.TemporalStrategy.UNIFORM,
    )
    mutated_edge.temporal_strategy = config_lib.TemporalStrategy.AUTO
    auto_plan = config_lib.SamplingPlan(
        root=config_lib.PlanNode(nodeset="n1", children=[mutated_edge]),
        temporal_sampling=True,
    )
    with self.assertRaisesRegex(ValueError, "only supported in SimpleSampling"):
      config_lib.check_temporal_strategies(auto_plan, {"e1"})
    with self.assertRaisesRegex(ValueError, "only supported in SimpleSampling"):
      config_lib.check_supported_options(
          auto_plan,
          None,
          "my sampler",
          support_non_with_replacement=True,
          support_multi_visit=True,
          support_temporal_sampling=True,
          support_last_temporal_strategy=True,
      )

  def test_check_supported_options(self):
    config_lib.check_supported_options(
        self._two_hop_plan(multi_visit=False),
        None,
        "my sampler",
        support_non_with_replacement=True,
        support_non_multi_visit=True,
    )
    with self.assertRaisesRegex(
        NotImplementedError,
        "The my sampler does not support the following options:"
        " with_replacement=True, temporal_sampling=True,"
        " temporal_strategy=LAST",
    ):
      config_lib.check_supported_options(
          self._two_hop_plan(
              with_replacement=True,
              temporal_sampling=True,
              temporal_strategy=config_lib.TemporalStrategy.LAST,
          ),
          None,
          "my sampler",
          support_non_with_replacement=True,
          support_multi_visit=True,
          support_non_multi_visit=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "multi_visit=True"):
      config_lib.check_supported_options(
          self._two_hop_plan(),
          None,
          "my sampler",
          support_non_with_replacement=True,
          support_non_multi_visit=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "multi_visit=False"):
      config_lib.check_supported_options(
          self._two_hop_plan(multi_visit=False),
          None,
          "my sampler",
          support_non_with_replacement=True,
          support_multi_visit=True,
      )
    with self.assertRaisesRegex(NotImplementedError, "with_replacement=False"):
      config_lib.check_supported_options(
          self._two_hop_plan(),
          None,
          "my sampler",
          support_multi_visit=True,
      )

  def test_check_supported_options_timeseries(self):
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "ts": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(None,),
                        is_timeseries=True,
                        group="g",
                    )
                }
            )
        },
        edge_sets={},
    )
    plan = self._two_hop_plan()
    config_lib.check_supported_options(
        plan,
        schema,
        "my sampler",
        support_non_with_replacement=True,
        support_multi_visit=True,
        support_timeseries=True,
    )
    with self.assertRaisesRegex(NotImplementedError, "timeseries features"):
      config_lib.check_supported_options(
          plan,
          schema,
          "my sampler",
          support_non_with_replacement=True,
          support_multi_visit=True,
      )

  def test_check_supported_options_edge_features(self):
    primary_id_only_schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "#id": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BYTES,
                        semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
                    )
                },
            )
        },
    )
    plan = self._two_hop_plan()
    # Edge primary IDs alone do not count as edge features.
    config_lib.check_supported_options(
        plan,
        primary_id_only_schema,
        "my sampler",
        support_non_with_replacement=True,
        support_multi_visit=True,
    )
    edge_feature_schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "weight": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.NUMERICAL,
                    )
                },
            )
        },
    )
    config_lib.check_supported_options(
        plan,
        edge_feature_schema,
        "my sampler",
        support_non_with_replacement=True,
        support_multi_visit=True,
        support_edge_features=True,
    )
    with self.assertRaisesRegex(
        NotImplementedError, r"edge features in edge sets \['e1'\]"
    ):
      config_lib.check_supported_options(
          plan,
          edge_feature_schema,
          "my sampler",
          support_non_with_replacement=True,
          support_multi_visit=True,
      )

  def _mixed_temporal_schema(self) -> schema_lib.GraphSchema:
    creation_time_feature = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.INTEGER_64,
        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
        is_creation_time=True,
    )
    return schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={"created_at": creation_time_feature}
            ),
            "n2": schema_lib.NodeSchema(features={}),
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n2",
                features={"timestamp": creation_time_feature},
            ),
            "e2": schema_lib.EdgeSchema(source="n1", target="n2", features={}),
            "e3": schema_lib.EdgeSchema(source="n2", target="n2", features={}),
        },
    )

  def test_default_temporal_strategy_is_uniform(self):
    schema = self._mixed_temporal_schema()
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2, temporal_sampling=True
    )
    self.assertEqual(
        simple_config.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        simple_config, schema
    )
    for hop1_edge in plan.root.children:
      self.assertEqual(
          hop1_edge.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
      )
      for hop2_edge in hop1_edge.node.children:
        self.assertEqual(
            hop2_edge.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
        )

  @parameterized.parameters(
      # (temporal_sampling, propagate_timestamp_to_edges, edgeset, expected)
      (False, True, "e1", config_lib.TemporalStrategy.UNIFORM),
      (False, True, "e2", config_lib.TemporalStrategy.UNIFORM),
      (True, True, "e1", config_lib.TemporalStrategy.LAST),
      (True, False, "e1", config_lib.TemporalStrategy.LAST),
      (True, True, "e2", config_lib.TemporalStrategy.LAST),
      (True, False, "e2", config_lib.TemporalStrategy.UNIFORM),
      (True, True, "e3", config_lib.TemporalStrategy.UNIFORM),
  )
  def test_auto_temporal_strategy(
      self,
      temporal_sampling: bool,
      propagate_timestamp_to_edges: bool,
      edgeset_name: str,
      expected: config_lib.TemporalStrategy,
  ):
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        temporal_sampling=temporal_sampling,
        propagate_timestamp_to_edges=propagate_timestamp_to_edges,
        temporal_strategy=config_lib.TemporalStrategy.AUTO,
    )
    self.assertEqual(
        config_lib._auto_temporal_strategy(
            simple_config, self._mixed_temporal_schema(), edgeset_name
        ),
        expected,
    )

  def test_auto_temporal_strategy_non_temporal_is_uniform(self):
    schema = self._mixed_temporal_schema()
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        temporal_sampling=False,
        temporal_strategy=config_lib.TemporalStrategy.AUTO,
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        simple_config, schema
    )
    for hop1_edge in plan.root.children:
      self.assertEqual(
          hop1_edge.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
      )
      for hop2_edge in hop1_edge.node.children:
        self.assertEqual(
            hop2_edge.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="with_propagation",
          propagate=True,
          expected_e2_strategy=config_lib.TemporalStrategy.LAST,
          timestamped_edgesets={"e1", "e2"},
      ),
      dict(
          testcase_name="without_propagation",
          propagate=False,
          expected_e2_strategy=config_lib.TemporalStrategy.UNIFORM,
          timestamped_edgesets={"e1"},
      ),
  )
  def test_auto_temporal_strategy_temporal_sampling_direct_and_propagated(
      self,
      propagate: bool,
      expected_e2_strategy: config_lib.TemporalStrategy,
      timestamped_edgesets: set[str],
  ):
    schema = self._mixed_temporal_schema()
    simple_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        reverse=False,
        temporal_sampling=True,
        propagate_timestamp_to_edges=propagate,
        temporal_strategy=config_lib.TemporalStrategy.AUTO,
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        simple_config, schema
    )
    config_lib.check_temporal_strategies(plan, timestamped_edgesets)

    hop1_by_edgeset = {edge.edgeset: edge for edge in plan.root.children}
    self.assertEqual(
        hop1_by_edgeset["e1"].temporal_strategy,
        config_lib.TemporalStrategy.LAST,
    )
    self.assertEqual(
        hop1_by_edgeset["e2"].temporal_strategy, expected_e2_strategy
    )
    hop2_edges = hop1_by_edgeset["e1"].node.children
    self.assertLen(hop2_edges, 1)
    self.assertEqual(hop2_edges[0].edgeset, "e3")
    self.assertEqual(
        hop2_edges[0].temporal_strategy, config_lib.TemporalStrategy.UNIFORM
    )

  def test_explicit_temporal_strategy_overrides_auto(self):
    schema = self._mixed_temporal_schema()
    uniform_plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=2,
            reverse=False,
            temporal_sampling=True,
            temporal_strategy=config_lib.TemporalStrategy.UNIFORM,
        ),
        schema,
    )
    for hop1_edge in uniform_plan.root.children:
      self.assertEqual(
          hop1_edge.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
      )

    invalid_last_plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            reverse=False,
            temporal_sampling=False,
            temporal_strategy=config_lib.TemporalStrategy.LAST,
        ),
        schema,
    )
    with self.assertRaisesRegex(ValueError, "requires temporal_sampling=True"):
      config_lib.check_temporal_strategies(invalid_last_plan, {"e1", "e2"})

  @parameterized.parameters(
      config_lib.TemporalStrategy.UNIFORM,
      config_lib.TemporalStrategy.LAST,
      config_lib.TemporalStrategy.AUTO,
  )
  def test_simple_sampling_config_temporal_strategy_json_round_trip(
      self, strategy: config_lib.TemporalStrategy
  ):
    cfg = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", temporal_strategy=strategy
    )
    restored = config_lib.SimpleSamplingConfig.from_json(cfg.to_json())  # pyrefly: ignore[missing-attribute]
    self.assertEqual(restored, cfg)

  def test_simple_sampling_config_legacy_json_defaults_to_uniform(self):
    legacy = config_lib.SimpleSamplingConfig.from_dict({"seed_nodeset": "n1"})  # pyrefly: ignore[missing-attribute]
    self.assertEqual(
        legacy.temporal_strategy, config_lib.TemporalStrategy.UNIFORM
    )


if __name__ == "__main__":
  absltest.main()

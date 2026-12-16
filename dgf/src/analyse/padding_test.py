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
from dgf.src.analyse import padding as padding_lib
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import test_util
import numpy as np

test_util.disable_diff_truncation()


class PaddingTest(absltest.TestCase):

  def test_basic(self):
    schema = gen_test_graph.generate_schema()
    graphs = [
        gen_test_graph.generate_in_memory_graph(),
        gen_test_graph.generate_in_memory_graph(),
        gen_test_graph.generate_in_memory_graph(),
    ]
    padding = padding_lib.padding_from_graph_generator(schema, iter(graphs))
    expected_padding = padding_data_lib.Padding(
        node_sets={
            "n1": padding_data_lib.NodeSetPadding(num_nodes=128),
            "n2": padding_data_lib.NodeSetPadding(num_nodes=128),
        },
        edge_sets={
            "e1": padding_data_lib.EdgeSetPadding(num_edges=128),
            "e2": padding_data_lib.EdgeSetPadding(num_edges=128),
        },
    )
    test_util.assert_are_equal(self, padding, expected_padding)

  def test_margins(self):
    schema = gen_test_graph.generate_schema()
    graphs = [gen_test_graph.generate_in_memory_graph()]
    padding = padding_lib.padding_from_graph_generator(
        schema,
        iter(graphs),
        relative_margin=0.5,
        absolute_margin=2,
        size_multiple=1,
    )
    # Each node set / edge set has 2 nodes / edges: ceil(2 * 1.5) + 2 = 5.
    expected_padding = padding_data_lib.Padding(
        node_sets={
            "n1": padding_data_lib.NodeSetPadding(num_nodes=5),
            "n2": padding_data_lib.NodeSetPadding(num_nodes=5),
        },
        edge_sets={
            "e1": padding_data_lib.EdgeSetPadding(num_edges=5),
            "e2": padding_data_lib.EdgeSetPadding(num_edges=5),
        },
    )
    test_util.assert_are_equal(self, padding, expected_padding)

  def test_size_multiple(self):
    schema = gen_test_graph.generate_schema()
    graphs = [gen_test_graph.generate_in_memory_graph()]
    padding = padding_lib.padding_from_graph_generator(
        schema,
        iter(graphs),
        relative_margin=0.5,
        absolute_margin=2,
        size_multiple=4,
    )
    # ceil(2 * 1.5) + 2 = 5, rounded up to a multiple of 4 -> 8.
    expected_padding = padding_data_lib.Padding(
        node_sets={
            "n1": padding_data_lib.NodeSetPadding(num_nodes=8),
            "n2": padding_data_lib.NodeSetPadding(num_nodes=8),
        },
        edge_sets={
            "e1": padding_data_lib.EdgeSetPadding(num_edges=8),
            "e2": padding_data_lib.EdgeSetPadding(num_edges=8),
        },
    )
    test_util.assert_are_equal(self, padding, expected_padding)

  def test_timeseries_padding(self):
    # 3 features: 1 static timeseries, 2 variable timeseries sharing a group.
    schema = schema_lib.GraphSchema(
        node_sets={
            "n": schema_lib.NodeSchema(
                features={
                    "static_ts": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(5,),
                        is_timeseries=True,
                    ),
                    "var_ts1": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(None,),
                        is_timeseries=True,
                        group="g1",
                    ),
                    "var_ts2": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        shape=(None,),
                        is_timeseries=True,
                        is_creation_time=True,
                        group="g1",
                    ),
                }
            )
        },
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={
                    "edge_ts": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        shape=(None,),
                        is_timeseries=True,
                    ),
                },
            )
        },
    )
    g1 = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2,
                features={
                    "static_ts": np.zeros((2, 5), dtype=np.float32),
                    "var_ts1": np.array(
                        [np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])],
                        dtype=object,
                    ),
                    "var_ts2": np.array(
                        [
                            np.array([10, 20], dtype=np.int64),
                            np.array([20, 30, 40], dtype=np.int64),
                        ],
                        dtype=object,
                    ),
                },
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int32),
                features={
                    "edge_ts": np.array([np.array([1.0, 2.0])], dtype=object),
                },
            )
        },
    )
    padding = padding_lib.padding_from_graph_generator(
        schema, iter([g1]), max_timeseries_len=4
    )
    expected_padding = padding_data_lib.Padding(
        node_sets={
            "n": padding_data_lib.NodeSetPadding(
                num_nodes=128,
                features={
                    "static_ts": padding_data_lib.FeaturePadding(
                        max_timeseries_len=4
                    ),
                    "var_ts1": padding_data_lib.FeaturePadding(
                        max_timeseries_len=4
                    ),
                    "var_ts2": padding_data_lib.FeaturePadding(
                        max_timeseries_len=4
                    ),
                },
            )
        },
        edge_sets={
            "e": padding_data_lib.EdgeSetPadding(
                num_edges=128,
                features={
                    "edge_ts": padding_data_lib.FeaturePadding(
                        max_timeseries_len=4
                    ),
                },
            )
        },
    )
    test_util.assert_are_equal(self, padding, expected_padding)

  def test_print_padding(self):
    padding = padding_data_lib.Padding(
        node_sets={
            "n1": padding_data_lib.NodeSetPadding(num_nodes=10),
            "n2": padding_data_lib.NodeSetPadding(num_nodes=20),
        },
        edge_sets={
            "e1": padding_data_lib.EdgeSetPadding(num_edges=100),
        },
    )
    output = padding_lib.print_padding(padding, return_output=True)
    expected_output = """Graph Padding:

Node Sets:
  n1: 10 nodes
  n2: 20 nodes

Edge Sets:
  e1: 100 edges"""
    self.assertEqual(output, expected_output)

  def test_padding_from_sampling_plan(self):
    # In the test schema, e1 connects n1 to n1 and e2 connects n1 to n2.
    plan = sampling_config_lib.SamplingPlan(
        root=sampling_config_lib.PlanNode(
            nodeset="n1",
            children=[
                sampling_config_lib.PlanEdge(
                    edgeset="e1",
                    reversed=False,
                    hop_width=2,
                    node=sampling_config_lib.PlanNode(
                        nodeset="n1",
                        children=[
                            sampling_config_lib.PlanEdge(
                                edgeset="e2",
                                reversed=False,
                                hop_width=3,
                                node=sampling_config_lib.PlanNode(nodeset="n2"),
                            ),
                            sampling_config_lib.PlanEdge(
                                edgeset="e1",
                                reversed=True,
                                hop_width=2,
                                node=sampling_config_lib.PlanNode(nodeset="n1"),
                            ),
                        ],
                    ),
                ),
                sampling_config_lib.PlanEdge(
                    edgeset="e2",
                    reversed=False,
                    hop_width=4,
                    node=sampling_config_lib.PlanNode(nodeset="n2"),
                ),
            ],
        )
    )
    schema = gen_test_graph.generate_schema()
    # A graph sample has at most:
    #   n1: 1 seed + 2 (first hop) + 2 * 2 (second hop) = 7 nodes.
    #   n2: 2 * 3 (second hop) + 4 (first hop) = 10 nodes.
    #   e1: 2 + 2 * 2 = 6 edges.
    #   e2: 2 * 3 + 4 = 10 edges.
    # Each node set has one extra padding node.
    test_util.assert_are_equal(
        self,
        padding_lib.padding_from_sampling_plan(schema, plan, batch_size=1),
        padding_data_lib.Padding(
            node_sets={
                "n1": padding_data_lib.NodeSetPadding(num_nodes=8),
                "n2": padding_data_lib.NodeSetPadding(num_nodes=11),
            },
            edge_sets={
                "e1": padding_data_lib.EdgeSetPadding(num_edges=6),
                "e2": padding_data_lib.EdgeSetPadding(num_edges=10),
            },
        ),
    )
    test_util.assert_are_equal(
        self,
        padding_lib.padding_from_sampling_plan(schema, plan, batch_size=3),
        padding_data_lib.Padding(
            node_sets={
                "n1": padding_data_lib.NodeSetPadding(num_nodes=22),
                "n2": padding_data_lib.NodeSetPadding(num_nodes=31),
            },
            edge_sets={
                "e1": padding_data_lib.EdgeSetPadding(num_edges=18),
                "e2": padding_data_lib.EdgeSetPadding(num_edges=30),
            },
        ),
    )

  def test_padding_from_sampling_plan_without_hop(self):
    plan = sampling_config_lib.SamplingPlan(
        root=sampling_config_lib.PlanNode(nodeset="n1")
    )
    test_util.assert_are_equal(
        self,
        padding_lib.padding_from_sampling_plan(
            gen_test_graph.generate_schema(), plan, batch_size=2
        ),
        padding_data_lib.Padding(
            node_sets={
                "n1": padding_data_lib.NodeSetPadding(num_nodes=3),
                "n2": padding_data_lib.NodeSetPadding(num_nodes=1),
            },
            edge_sets={
                "e1": padding_data_lib.EdgeSetPadding(num_edges=1),
                "e2": padding_data_lib.EdgeSetPadding(num_edges=1),
            },
        ),
    )

  def test_padding_from_sampling_plan_invalid_batch_size(self):
    plan = sampling_config_lib.SamplingPlan(
        root=sampling_config_lib.PlanNode(nodeset="n1")
    )
    with self.assertRaisesRegex(ValueError, "batch_size must be >= 1"):
      padding_lib.padding_from_sampling_plan(
          gen_test_graph.generate_schema(), plan, batch_size=0
      )

  def test_feature_padding_from_schema(self):
    features_schema = {
        "f": schema_lib.FeatureSchema(
            format=schema_lib.FeatureFormat.FLOAT_32,
            is_timeseries=True,
        ),
    }
    feature_padding = padding_lib._feature_padding_from_schema(
        features_schema, max_timeseries_len=5
    )
    expected_padding = {
        "f": padding_data_lib.FeaturePadding(max_timeseries_len=5),
    }
    self.assertEqual(feature_padding, expected_padding)


if __name__ == "__main__":
  absltest.main()


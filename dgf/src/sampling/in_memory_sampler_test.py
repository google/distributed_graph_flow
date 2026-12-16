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

import dataclasses
from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import _in_memory_sampler_ext
from dgf.src.sampling import config as config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.sampling import temporal as sampling_temporal_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import temporal as temporal_lib
from dgf.src.util import gen_test_graph
from dgf.src.util import schema_util
from dgf.src.util import test_util
import numpy as np

InMemoryNodeSet = in_memory_graph_lib.InMemoryNodeSet
InMemoryEdgeSet = in_memory_graph_lib.InMemoryEdgeSet
InMemoryGraph = in_memory_graph_lib.InMemoryGraph


class InMemorySamplerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f1": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64
                    )
                }
            ),
            "n2": schema_lib.NodeSchema(
                features={
                    "f2": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BYTES
                    )
                }
            ),
        },
        edge_sets={
            "e12": schema_lib.EdgeSchema(source="n1", target="n2"),
            "e11": schema_lib.EdgeSchema(source="n1", target="n1"),
            "e22": schema_lib.EdgeSchema(source="n2", target="n2"),
        },
    )

    cls.graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"f1": np.array([10, 11])}, num_nodes=2
            ),
            "n2": in_memory_graph_lib.InMemoryNodeSet(
                features={"f2": np.array([20.0, 21.0, 22.0])}, num_nodes=3
            ),
        },
        edge_sets={
            "e11": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[1], [0]])
            ),
            "e12": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 0], [0, 1, 2]])
            ),
            "e22": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0], [2]])
            ),
        },
    )

  def test_create_sampler(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph, plan, self.schema, batch_size=5
    )
    self.assertEqual(
        str(sampler),
        """\
Sampler(
  plan=SamplingPlan(root=
Node(nodeset_idx=0, children=[
  Edge(edgeset_idx=0, reversed=0, hop_width=5, node=
    Node(nodeset_idx=0, children=[
      Edge(edgeset_idx=0, reversed=0, hop_width=5, node=
        Node(nodeset_idx=0, children=[])),
      Edge(edgeset_idx=0, reversed=1, hop_width=5, node=
        Node(nodeset_idx=0, children=[])),
      Edge(edgeset_idx=1, reversed=0, hop_width=5, node=
        Node(nodeset_idx=1, children=[]))
    ])),
  Edge(edgeset_idx=0, reversed=1, hop_width=5, node=
    Node(nodeset_idx=0, children=[
      Edge(edgeset_idx=0, reversed=0, hop_width=5, node=
        Node(nodeset_idx=0, children=[])),
      Edge(edgeset_idx=0, reversed=1, hop_width=5, node=
        Node(nodeset_idx=0, children=[])),
      Edge(edgeset_idx=1, reversed=0, hop_width=5, node=
        Node(nodeset_idx=1, children=[]))
    ])),
  Edge(edgeset_idx=1, reversed=0, hop_width=5, node=
    Node(nodeset_idx=1, children=[
      Edge(edgeset_idx=1, reversed=1, hop_width=5, node=
        Node(nodeset_idx=0, children=[])),
      Edge(edgeset_idx=2, reversed=0, hop_width=5, node=
        Node(nodeset_idx=1, children=[])),
      Edge(edgeset_idx=2, reversed=1, hop_width=5, node=
        Node(nodeset_idx=1, children=[]))
    ]))
]),
  with_replacement=0
),
  nodeset_index={n1: 0, n2: 1},
  edgeset_index={e11: 0, e12: 1, e22: 2},
  nodesets=[{idx=0, num_nodes=2}, {idx=1, num_nodes=3}]
)""",
    )

  @parameterized.parameters(
      (
          np.array([[], []]),
          False,
          2,
          2,
          "AdjacencyIndex(source_blocks=(3)[0, 0, 0], target_node_idxs=(0)[])",
      ),
      (
          np.array([[0, 0, 0], [0, 1, 2]]),
          False,
          2,
          3,
          (
              "AdjacencyIndex(source_blocks=(3)[0, 3, 3],"
              " target_node_idxs=(3)[0, 1, 2])"
          ),
      ),
      (
          np.array([[0, 0, 0], [0, 1, 2]]),
          True,
          2,
          3,
          (
              "AdjacencyIndex(source_blocks=(4)[0, 1, 2, 3],"
              " target_node_idxs=(3)[0, 0, 0])"
          ),
      ),
      (
          np.array([[0, 0, 1, 1], [0, 1, 0, 1]]),
          False,
          2,
          2,
          (
              "AdjacencyIndex(source_blocks=(3)[0, 2, 4],"
              " target_node_idxs=(4)[0, 1, 0, 1])"
          ),
      ),
  )
  def test_adjacency(
      self,
      adjacency,
      reversed_edge,
      num_source_nodes,
      num_target_nodes,
      expected_str,
  ):

    adjacency_index = (
        in_memory_sampler_lib._in_memory_sampler_ext.BuildAdjacencyIndex(
            py_adjacency=adjacency,
            reversed=reversed_edge,
            num_source_nodes=num_source_nodes,
            num_target_nodes=num_target_nodes,
        )
    )
    self.assertEqual(
        str(adjacency_index),
        expected_str,
    )

  def test_sample_0_hop(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=0, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    sample = sampler.sample(0)
    self.assertEqual(sample.node_sets.keys(), {"n1", "n2"})
    self.assertEqual(sample.edge_sets.keys(), {"e11", "e12", "e22"})
    self.assertTrue(
        np.array_equal(sample.node_sets["n1"].features["#idx"], np.array([0]))
    )

  def test_sample_1_hop(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    sample = sampler.sample(0)
    self.assertEqual(sample.node_sets.keys(), {"n1", "n2"})
    self.assertEqual(sample.edge_sets.keys(), {"e11", "e12", "e22"})
    self.assertTrue(
        np.array_equal(
            sample.node_sets["n1"].features["#idx"], np.array([0, 1])
        )
    )
    test_util.assert_unique_subset_of_length(
        self, sample.node_sets["n2"].features["#idx"].tolist(), [0, 1, 2], 2
    )

    self.assertTrue(
        np.array_equal(sample.edge_sets["e11"].adjacency, np.array([[1], [0]]))
    )
    self.assertTrue(
        np.array_equal(
            sample.edge_sets["e12"].adjacency, np.array([[0, 0], [0, 1]])
        )
    )

  def test_sample_1_hop_deterministic(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        debug_sampling=True,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    sample = sampler.sample(0)
    array = np.array
    test_util.assert_are_equal(
        self,
        sample,
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    features={"#idx": array([0, 1])},
                    num_nodes=2,
                ),
                "n2": InMemoryNodeSet(
                    features={"#idx": array([0, 1])},
                    num_nodes=2,
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(adjacency=array([[1], [0]])),
                "e12": InMemoryEdgeSet(
                    adjacency=array([[0, 0], [0, 1]]),
                ),
                "e22": InMemoryEdgeSet(
                    adjacency=array([[], []], dtype=np.int64), features={}
                ),
            },
        ),
    )

  def test_sample_2_hop_deterministic(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        debug_sampling=True,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    sample = sampler.sample(0)
    array = np.array
    test_util.assert_are_equal(
        self,
        sample,
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    features={"#idx": array([0, 1])},
                    num_nodes=2,
                ),
                "n2": InMemoryNodeSet(
                    features={"#idx": array([0, 2, 1])},
                    num_nodes=3,
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(
                    adjacency=array([[1], [0]]),
                ),
                "e12": InMemoryEdgeSet(
                    adjacency=array([[0, 0], [0, 2]]),
                ),
                "e22": InMemoryEdgeSet(
                    adjacency=array([[0], [1]]),
                ),
            },
        ),
    )

  def test_sample_2_hop_deterministic_with_replacement(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=2, hop_width=2, with_replacement=True
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        debug_sampling=True,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    sample = sampler.sample(0)
    array = np.array
    test_util.assert_are_equal(
        self,
        sample,
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    features={"#idx": array([0, 1, 0, 0, 0])},
                    num_nodes=5,
                ),
                "n2": InMemoryNodeSet(
                    features={"#idx": array([0, 2, 1])},
                    num_nodes=3,
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(
                    adjacency=array([[1, 1], [0, 2]]),
                ),
                "e12": InMemoryEdgeSet(
                    adjacency=array([[0, 0, 3, 4], [0, 2, 0, 2]]),
                ),
                "e22": InMemoryEdgeSet(
                    adjacency=array([[0], [1]]),
                ),
            },
        ),
    )

  def test_sample_with_edge_masking(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        debug_sampling=True,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
        edgeset_to_mask="e12",
    )
    # Without masking, sampling from node 0 would give neighbors 0 and 1 in n2.
    # We mask edge 1 (which connects n1:0 to n2:1).
    # So it should give neighbors 0 and 2 in n2.
    sample = sampler.sample(0, masked_edge_idxs=1)

    self.assertEqual(sample.node_sets.keys(), {"n1", "n2"})
    self.assertEqual(sample.edge_sets.keys(), {"e11", "e12", "e22"})

    # Check n2 nodes. Should be 0 and 2 (original indices).
    n2_idxs = sample.node_sets["n2"].features["#idx"]
    np.testing.assert_array_equal(n2_idxs, np.array([0, 2]))

  def test_create_sampler_temporal_and_masking_error(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=1,
        hop_width=2,
        temporal_sampling=True,
    )
    with self.assertRaisesRegex(
        ValueError,
        "Temporal filtering and edge masking cannot be used at the same time.",
    ):
      in_memory_sampler_lib.create_sampler(
          graph,
          sampling_config,
          schema,
          edgeset_to_mask="e1",
          debug_sampling=True,
          batch_size=5,
      )

  def test_sample_with_edge_masking_reverse(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n2", num_hops=1, hop_width=2, reverse=True
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        debug_sampling=True,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
        edgeset_to_mask="e12",
    )
    # In e12, edge 0 is (n1:0, n2:0).
    # Sampling from n2:0 in reverse would give neighbor 0 in n1.
    # We mask edge 0.
    # So it should NOT give neighbor 0 in n1.
    sample = sampler.sample(0, masked_edge_idxs=0)

    self.assertEqual(sample.node_sets.keys(), {"n1", "n2"})

    # Check n1 nodes. Should be empty (no neighbors found after masking).
    n1_idxs = sample.node_sets["n1"].features["#idx"]
    np.testing.assert_array_equal(n1_idxs, np.array([], dtype=np.int64))

  def test_sample_multiple(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=False,
        return_node_idxs=True,
        debug_sampling=True,
        batch_size=5,
    )
    samples = sampler.sample([0, 1])
    self.assertLen(samples, 2)
    array = np.array
    test_util.assert_are_equal(
        self,
        samples[0],
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    features={"#idx": array([0, 1])},
                    num_nodes=2,
                ),
                "n2": InMemoryNodeSet(
                    features={"#idx": array([0, 1])},
                    num_nodes=2,
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(adjacency=array([[1], [0]])),
                "e12": InMemoryEdgeSet(
                    adjacency=array([[0, 0], [0, 1]]),
                ),
                "e22": InMemoryEdgeSet(
                    adjacency=array([[], []], dtype=np.int64), features={}
                ),
            },
        ),
    )
    test_util.assert_are_equal(
        self,
        samples[1],
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    features={"#idx": array([1, 0])},
                    num_nodes=2,
                ),
                "n2": InMemoryNodeSet(
                    features={"#idx": array([], dtype=np.int64)},
                    num_nodes=0,
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(adjacency=array([[0], [1]])),
                "e12": InMemoryEdgeSet(
                    adjacency=array([[], []], dtype=np.int64),
                ),
                "e22": InMemoryEdgeSet(
                    adjacency=array([[], []], dtype=np.int64), features={}
                ),
            },
        ),
    )

  @parameterized.parameters(
      (True, True),
      (True, False),
      (False, True),
      (False, False),
  )
  def test_sample_select_output(self, return_features, return_node_idxs):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=0, hop_width=2
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=return_features,
        return_node_idxs=return_node_idxs,
        batch_size=5,
    )
    sample = sampler.sample(0)
    n1_features = sample.node_sets["n1"].features

    if return_features:
      self.assertIn("f1", n1_features)
      self.assertTrue(np.array_equal(n1_features["f1"], np.array([10])))
    else:
      self.assertNotIn("f1", n1_features)

    if return_node_idxs:
      self.assertIn("#idx", n1_features)
      self.assertTrue(np.array_equal(n1_features["#idx"], np.array([0])))
    else:
      self.assertNotIn("#idx", n1_features)

  def test_is_deterministic(self):
    """Tests that the sampler is deterministic when "seed" if provided."""
    for seed in [1234]:
      for batch_size in [1, 2]:
        for seed_idxs in [[0, 1], [1]]:
          for num_hops in [0, 1, 2]:
            for hop_width in [1, 2]:

              ground_truth_samples = None

              # Check that all the 100 samples are equalty the same.
              for i in range(100):
                plan = config_lib.simple_sampling_config_to_sampling_plan(
                    config_lib.SimpleSamplingConfig(
                        seed_nodeset="n1",
                        num_hops=num_hops,
                        hop_width=hop_width,
                    ),
                    self.schema,
                )
                sampler = in_memory_sampler_lib.create_sampler(
                    self.graph,
                    plan,
                    self.schema,
                    return_node_idxs=True,
                    batch_size=batch_size,
                    seed=seed,
                )
                samples = sampler.sample(seed_idxs)
                if i == 0:
                  ground_truth_samples = samples
                else:
                  test_util.assert_are_equal(
                      self, ground_truth_samples, samples
                  )

  @parameterized.parameters(
      dict(
          depth=0,
          seed_nodeset="n1",
          seed_idxs=[0, 1],
          expected_subgraph=in_memory_graph_lib.InMemoryGraph(
              node_sets={
                  "n1": InMemoryNodeSet(
                      num_nodes=2,
                      features={"#idx": np.array([0, 1], dtype=np.int64)},
                  ),
                  "n2": InMemoryNodeSet(
                      num_nodes=0,
                      features={"#idx": np.array([], dtype=np.int64)},
                  ),
              },
              edge_sets={
                  "e11": InMemoryEdgeSet(
                      adjacency=np.array([[], []], dtype=np.int64),
                  ),
                  "e12": InMemoryEdgeSet(
                      adjacency=np.array([[], []], dtype=np.int64),
                  ),
                  "e22": InMemoryEdgeSet(
                      adjacency=np.array([[], []], dtype=np.int64),
                  ),
              },
          ),
      ),
      dict(
          depth=1,
          seed_nodeset="n1",
          seed_idxs=[0, 1],
          expected_subgraph=in_memory_graph_lib.InMemoryGraph(
              node_sets={
                  "n1": InMemoryNodeSet(
                      num_nodes=2,
                      features={"#idx": np.array([0, 1], dtype=np.int64)},
                  ),
                  "n2": InMemoryNodeSet(
                      num_nodes=3,
                      features={"#idx": np.array([0, 1, 2], dtype=np.int64)},
                  ),
              },
              edge_sets={
                  "e11": InMemoryEdgeSet(
                      adjacency=np.array([[1], [0]], dtype=np.int64),
                  ),
                  "e12": InMemoryEdgeSet(
                      adjacency=np.array(
                          [[0, 0, 0], [0, 1, 2]], dtype=np.int64
                      ),
                  ),
                  "e22": InMemoryEdgeSet(
                      adjacency=np.array([[], []], dtype=np.int64),
                  ),
              },
          ),
      ),
      dict(
          depth=2,
          seed_nodeset="n1",
          seed_idxs=[0, 1],
          expected_subgraph=in_memory_graph_lib.InMemoryGraph(
              node_sets={
                  "n1": InMemoryNodeSet(
                      num_nodes=2,
                      features={"#idx": np.array([0, 1], dtype=np.int64)},
                  ),
                  "n2": InMemoryNodeSet(
                      num_nodes=3,
                      features={"#idx": np.array([0, 2, 1], dtype=np.int64)},
                  ),
              },
              edge_sets={
                  "e11": InMemoryEdgeSet(
                      adjacency=np.array([[1], [0]], dtype=np.int64),
                  ),
                  "e12": InMemoryEdgeSet(
                      adjacency=np.array(
                          [[0, 0, 0], [0, 1, 2]], dtype=np.int64
                      ),
                  ),
                  "e22": InMemoryEdgeSet(
                      adjacency=np.array([[0], [1]], dtype=np.int64),
                  ),
              },
          ),
      ),
      dict(
          depth=2,
          seed_nodeset="n2",
          seed_idxs=[2, 0],
          expected_subgraph=in_memory_graph_lib.InMemoryGraph(
              node_sets={
                  "n1": InMemoryNodeSet(
                      num_nodes=2,
                      features={"#idx": np.array([0, 1], dtype=np.int64)},
                  ),
                  "n2": InMemoryNodeSet(
                      num_nodes=3,
                      features={"#idx": np.array([2, 0, 1], dtype=np.int64)},
                  ),
              },
              edge_sets={
                  "e11": InMemoryEdgeSet(
                      adjacency=np.array([[1], [0]], dtype=np.int64),
                      features={},
                  ),
                  "e12": InMemoryEdgeSet(
                      adjacency=np.array(
                          [[0, 0, 0], [0, 1, 2]], dtype=np.int64
                      ),
                      features={},
                  ),
                  "e22": InMemoryEdgeSet(
                      adjacency=np.array([[1], [0]], dtype=np.int64),
                      features={},
                  ),
              },
          ),
      ),
  )
  def test_subgraph(
      self,
      depth: int,
      seed_nodeset: str,
      seed_idxs: list[int],
      expected_subgraph: in_memory_graph_lib.InMemoryGraph,
  ):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset=seed_nodeset,
        num_hops=depth,
        hop_width=100,  # Large enough to cover all neighbors.
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        sampling_config,
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
    )
    subgraph = sampler.subgraph(seed_idxs)
    test_util.assert_are_equal(
        self,
        subgraph,
        expected_subgraph,
    )

  def _assert_no_orphan_nodes(self, graph: in_memory_graph_lib.InMemoryGraph):
    """Checks that each node of `graph` is connected to at least one edge."""
    for node_set_name, node_set in graph.node_sets.items():
      connected = np.zeros(node_set.num_nodes, dtype=bool)
      for edge_set_name, edge_set_schema in self.schema.edge_sets.items():
        adjacency = graph.edge_sets[edge_set_name].adjacency
        if edge_set_schema.source == node_set_name:
          connected[adjacency[0]] = True
        if edge_set_schema.target == node_set_name:
          connected[adjacency[1]] = True
      self.assertTrue(
          np.all(connected), f"Orphan nodes in {node_set_name}: {connected}"
      )

  def _original_edges(
      self, graph: in_memory_graph_lib.InMemoryGraph
  ) -> set[tuple[str, int, int]]:
    """Lists the edges of `graph` with the node indices of the input graph."""
    edges = set()
    for name, edge_set_schema in self.schema.edge_sets.items():
      src_idxs = graph.node_sets[edge_set_schema.source].features["#idx"]
      trg_idxs = graph.node_sets[edge_set_schema.target].features["#idx"]
      for src, trg in graph.edge_sets[name].adjacency.T:
        edges.add((name, int(src_idxs[src]), int(trg_idxs[trg])))
    return edges

  @parameterized.parameters(True, False)
  def test_repeated_seeds(self, multi_visit: bool):
    # Note: `debug_sampling` and a large `hop_width` make the samples
    # deterministic: All the neighbors are selected.
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=3,
            hop_width=100,
            multi_visit=multi_visit,
        ),
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
        debug_sampling=True,
    )
    seed_node_idxs = [0, 0, 1, 0]
    expected = {s: sampler.sample(s) for s in set(seed_node_idxs)}
    for s, graph in expected.items():
      self.assertEqual(graph.node_sets["n1"].features["#idx"][0], s)
      self._assert_no_orphan_nodes(graph)

    # Each sample is equal to the sample of its seed alone.
    samples = sampler.sample(np.array(seed_node_idxs, dtype=np.int64))
    test_util.assert_are_equal(
        self, samples, [expected[s] for s in seed_node_idxs]
    )
    test_util.assert_are_equal(
        self,
        sampler.multisubgraph(seed_node_idxs),
        [expected[s] for s in seed_node_idxs],
    )

    # The merged samples are equal to the merging of the samples.
    merged_schema = _sampler_output_schema(
        self.schema, return_features=False, return_node_idxs=True
    )
    test_util.assert_are_equal(
        self,
        sampler.sample_merged(np.array(seed_node_idxs, dtype=np.int64)),
        merge_lib.GraphMerger(merged_schema)(
            [expected[s] for s in seed_node_idxs]
        ),
    )

    # `subgraph` does not support repeated seeds.
    with self.assertRaisesRegex(ValueError, "repeated seed nodes"):
      sampler.subgraph(seed_node_idxs)

    # The subgraph of the unique seeds starts with the seeds, and contains the
    # union of the edges of the samples.
    unique_seed_node_idxs = [0, 1]
    subgraph = sampler.subgraph(unique_seed_node_idxs)
    np.testing.assert_array_equal(
        subgraph.node_sets["n1"].features["#idx"][:2], unique_seed_node_idxs
    )
    self.assertEqual(
        self._original_edges(subgraph),
        set().union(*[self._original_edges(g) for g in expected.values()]),
    )
    self._assert_no_orphan_nodes(subgraph)

    # Without the check, the repeated seeds are kept, and only their last copy
    # is connected.
    subgraph = sampler.subgraph(seed_node_idxs, check_unique_seeds=False)
    np.testing.assert_array_equal(
        subgraph.node_sets["n1"].features["#idx"][: len(seed_node_idxs)],
        seed_node_idxs,
    )
    self.assertEqual(
        self._original_edges(subgraph),
        set().union(*[self._original_edges(g) for g in expected.values()]),
    )

  def test_subgraph_seed_order(self):
    # Note: `debug_sampling` and a large `hop_width` make the subgraphs
    # deterministic: All the neighbors are selected.
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=3, hop_width=100
        ),
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
        debug_sampling=True,
    )
    subgraph_01 = sampler.subgraph([0, 1])
    subgraph_10 = sampler.subgraph([1, 0])

    # The seeds come first, in the given order.
    np.testing.assert_array_equal(
        subgraph_01.node_sets["n1"].features["#idx"][:2], [0, 1]
    )
    np.testing.assert_array_equal(
        subgraph_10.node_sets["n1"].features["#idx"][:2], [1, 0]
    )
    # Same nodes and edges (with the node indices of the input graph).
    for node_set_name in self.schema.node_sets:
      self.assertCountEqual(
          subgraph_01.node_sets[node_set_name].features["#idx"],
          subgraph_10.node_sets[node_set_name].features["#idx"],
      )
    self.assertEqual(
        self._original_edges(subgraph_01), self._original_edges(subgraph_10)
    )
    self.assertNotEmpty(self._original_edges(subgraph_01))

  def test_multi_subgraphs(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=1,
        hop_width=100,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        sampling_config,
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
    )
    subgraphs = sampler.multisubgraph([0, 1])
    self.assertLen(subgraphs, 2)

    expected_subgraph_0 = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(
                num_nodes=2,
                features={"#idx": np.array([0, 1], dtype=np.int64)},
            ),
            "n2": InMemoryNodeSet(
                num_nodes=3,
                features={"#idx": np.array([0, 1, 2], dtype=np.int64)},
            ),
        },
        edge_sets={
            "e11": InMemoryEdgeSet(
                adjacency=np.array([[1], [0]], dtype=np.int64),
            ),
            "e12": InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 0], [0, 1, 2]], dtype=np.int64),
            ),
            "e22": InMemoryEdgeSet(
                adjacency=np.array([[], []], dtype=np.int64),
            ),
        },
    )

    expected_subgraph_1 = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(
                num_nodes=2,
                features={"#idx": np.array([1, 0], dtype=np.int64)},
            ),
            "n2": InMemoryNodeSet(
                num_nodes=0,
                features={"#idx": np.array([], dtype=np.int64)},
            ),
        },
        edge_sets={
            "e11": InMemoryEdgeSet(
                adjacency=np.array([[0], [1]], dtype=np.int64),
            ),
            "e12": InMemoryEdgeSet(
                adjacency=np.array([[], []], dtype=np.int64),
            ),
            "e22": InMemoryEdgeSet(
                adjacency=np.array([[], []], dtype=np.int64),
            ),
        },
    )

    test_util.assert_are_equal(self, subgraphs[0], expected_subgraph_0)
    test_util.assert_are_equal(self, subgraphs[1], expected_subgraph_1)

  def test_ego_sampling_matches_subgraph(self):
    """Tests that k-hop ego graph extracted with the sample() method is the same as k-hop subgraph for the same seed node."""
    # [[0 0 0 1 1 1 2 2 3 4 4 4 4 5 6 6 6 7],
    # [1 4 6 0 2 3 1 4 1 0 2 5 6 4 0 4 7 6]]
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(
                features={"#idx": np.array([0, 1, 2, 3, 4, 5, 6, 7])},
                num_nodes=8,
            ),
        },
        edge_sets={
            "e11": InMemoryEdgeSet(
                adjacency=np.array([
                    [0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 5, 6, 6, 6, 7],
                    [1, 4, 6, 0, 2, 3, 1, 4, 1, 0, 2, 5, 6, 4, 0, 4, 7, 6],
                ])
            ),
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f1": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64
                    )
                }
            ),
        },
        edge_sets={
            "e11": schema_lib.EdgeSchema(source="n1", target="n1"),
        },
    )
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=2,
        hop_width=20,  # Does not matter for subgraph(), matters for sample().
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        sampling_config,
        schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=1,
    )
    sample = sampler.sample(0)
    subgraph = sampler.subgraph([0])
    test_util.assert_are_equal(self, sample, subgraph)

  def test_subgraph_line(self):
    """Tests subgraph extraction with a circular graph and a linear plan.

    The graph contains 2 nodesets (each containing one node) and two edges sets
    (each containing one edge):
        Edset e1: n1 -> n1
        Edset e2: n1 -> n2

    Plan:
      n1 -(e1)-> n1 -(e1)-> n1 -(e2)-> n2.

    The sampling starts on n1, and we want to make sure n2 is extracted.
    """

    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(num_nodes=1),
            "n2": InMemoryNodeSet(num_nodes=1),
        },
        edge_sets={
            "e11": InMemoryEdgeSet(adjacency=np.array([[0], [0]])),
            "e12": InMemoryEdgeSet(adjacency=np.array([[0], [0]])),
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(),
            "n2": schema_lib.NodeSchema(),
        },
        edge_sets={
            "e11": schema_lib.EdgeSchema(source="n1", target="n1"),
            "e12": schema_lib.EdgeSchema(source="n1", target="n2"),
        },
    )
    sampling_config = config_lib.SamplingPlan(
        root=config_lib.PlanNode(
            nodeset="n1",
            children=[
                config_lib.PlanEdge(
                    edgeset="e11",
                    reversed=False,
                    hop_width=5,
                    node=config_lib.PlanNode(
                        nodeset="n1",
                        children=[
                            config_lib.PlanEdge(
                                edgeset="e11",
                                reversed=False,
                                hop_width=5,
                                node=config_lib.PlanNode(
                                    nodeset="n1",
                                    children=[
                                        config_lib.PlanEdge(
                                            edgeset="e12",
                                            reversed=False,
                                            hop_width=5,
                                            node=config_lib.PlanNode(
                                                nodeset="n2"
                                            ),
                                        )
                                    ],
                                ),
                            )
                        ],
                    ),
                )
            ],
        )
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        sampling_config,
        schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=1,
    )
    subgraph = sampler.subgraph([0])
    test_util.assert_are_equal(
        self,
        subgraph,
        in_memory_graph_lib.InMemoryGraph(
            node_sets={
                "n1": InMemoryNodeSet(
                    num_nodes=1, features={"#idx": np.array([0])}
                ),
                "n2": InMemoryNodeSet(
                    num_nodes=1, features={"#idx": np.array([0])}
                ),
            },
            edge_sets={
                "e11": InMemoryEdgeSet(adjacency=np.array([[0], [0]])),
                "e12": InMemoryEdgeSet(adjacency=np.array([[0], [0]])),
            },
        ),
    )

  # The graph has 4 "n1" nodes with creation times 10, 20, 30 and 40. The "e1"
  # edges have a creation time: 0 -> 1 (15), 0 -> 2 (25), 1 -> 3 (35). The "e2"
  # edges don't: 2 -> 0 and 3 -> 1. Unless disabled, the sampler gives to the
  # "e2" edges the creation time of their connected nodes: 30 and 40.
  @parameterized.named_parameters(
      dict(
          testcase_name="only_the_seed_node_at_10",
          seed_timestamp=10,
          num_hops=2,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=False,
          expected_node_idxs=[0],
          expected_e1=[[], []],
          expected_e2=[[], []],
      ),
      dict(
          testcase_name="one_e1_edge_at_20",
          seed_timestamp=20,
          num_hops=2,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=False,
          expected_node_idxs=[0, 1],
          expected_e1=[[0], [1]],
          expected_e2=[[], []],
      ),
      dict(
          # The propagated "e2" edge 2 -> 0 (30) is filtered out.
          testcase_name="propagated_e2_edge_filtered_at_25",
          seed_timestamp=25,
          num_hops=2,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=False,
          expected_node_idxs=[0, 1, 2],
          expected_e1=[[0, 0], [1, 2]],
          expected_e2=[[], []],
      ),
      dict(
          testcase_name="all_the_nodes_at_40",
          seed_timestamp=40,
          num_hops=2,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=False,
          expected_node_idxs=[0, 1, 3, 2],
          expected_e1=[[0, 0, 1], [1, 3, 2]],
          expected_e2=[[3], [0]],
      ),
      dict(
          # Without propagation, the "e2" edges are never filtered.
          testcase_name="without_propagation_e2_edge_kept_at_25",
          seed_timestamp=25,
          num_hops=2,
          propagate_timestamp_to_edges=False,
          remove_node_creation_time=False,
          expected_node_idxs=[0, 1, 2],
          expected_e1=[[0, 0], [1, 2]],
          expected_e2=[[2], [0]],
      ),
      dict(
          # Without node creation time, there is nothing to propagate and the
          # "e2" edges are not filtered.
          testcase_name="without_node_creation_time_e2_edge_kept_at_25",
          seed_timestamp=25,
          num_hops=2,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=True,
          expected_node_idxs=[0, 1, 2],
          expected_e1=[[0, 0], [1, 2]],
          expected_e2=[[2], [0]],
      ),
      dict(
          # The creation time of the "e1" edge 0 -> 1 (15) is used instead of
          # the creation time of its connected nodes (i.e. max(10, 20) = 20),
          # which would have filtered out the edge.
          testcase_name="edge_creation_time_not_overridden_at_15",
          seed_timestamp=15,
          num_hops=1,
          propagate_timestamp_to_edges=True,
          remove_node_creation_time=False,
          expected_node_idxs=[0, 1],
          expected_e1=[[0], [1]],
          expected_e2=[[], []],
      ),
  )
  def test_temporal_sampling(
      self,
      seed_timestamp: int,
      num_hops: int,
      propagate_timestamp_to_edges: bool,
      remove_node_creation_time: bool,
      expected_node_idxs: list[int],
      expected_e1: list[list[int]],
      expected_e2: list[list[int]],
  ):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )
    if remove_node_creation_time:
      del graph.node_sets["n1"].features["timestamp"]
      del schema.node_sets["n1"].features["timestamp"]

    config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=num_hops,
        hop_width=2,
        reverse=False,
        temporal_sampling=True,
        propagate_timestamp_to_edges=propagate_timestamp_to_edges,
    )
    sampler = self._create_temporal_sampler(graph, schema, config)
    sample = sampler.sample([0], seed_timestamps=[seed_timestamp])[0]

    # Compute expected "e1" timestamps from the sampled edges.
    e1_ts_by_pair = {
        (int(src), int(trg)): int(ts)
        for src, trg, ts in zip(
            graph.edge_sets["e1"].adjacency[0],
            graph.edge_sets["e1"].adjacency[1],
            graph.edge_sets["e1"].features["timestamp"],
        )
    }
    expected_e1_ts = np.array(
        [
            e1_ts_by_pair[(expected_node_idxs[s], expected_node_idxs[t])]
            for s, t in zip(expected_e1[0], expected_e1[1])
        ],
        dtype=np.int64,
    )

    node_idxs = np.array(expected_node_idxs, dtype=np.int64)
    node_features = graph.node_sets["n1"].features
    expected_graph = InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(
                num_nodes=len(expected_node_idxs),
                features={
                    "#idx": node_idxs,
                    # The features of the sampled nodes.
                    **{
                        name: values[node_idxs]
                        for name, values in node_features.items()
                    },
                },
            )
        },
        edge_sets={
            "e1": InMemoryEdgeSet(
                adjacency=np.array(expected_e1, dtype=np.int64),
                features={"timestamp": expected_e1_ts},
            ),
            "e2": InMemoryEdgeSet(
                adjacency=np.array(expected_e2, dtype=np.int64), features={}
            ),
        },
    )
    test_util.assert_are_equal(self, expected_graph, sample)

    # The propagated creation times are internal to the sampler.
    for features in [
        graph.edge_sets["e2"].features,
        schema.edge_sets["e2"].features,
        sample.edge_sets["e2"].features,
    ]:
      self.assertNotIn(
          sampling_temporal_lib.PROPAGATED_CREATION_TIME_FEATURE, features
      )

    if not propagate_timestamp_to_edges or remove_node_creation_time:
      return

    # Propagating with "dgf.transform.propagate_timestamp_to_edges" instead of
    # with the sampler gives the same samples (ignoring the extra "ts" feature
    # added manually to "e2").
    manual_graph, manual_schema = temporal_lib.propagate_timestamp_to_edges(
        graph, schema, target_edgesets=["e2"], target_feature="ts"
    )
    manual_sampler = self._create_temporal_sampler(
        manual_graph,
        manual_schema,
        dataclasses.replace(config, propagate_timestamp_to_edges=False),
    )
    seeds = [0, 1, 2, 3]
    timestamps = [seed_timestamp] * len(seeds)
    manual_samples = manual_sampler.sample(seeds, seed_timestamps=timestamps)
    for manual_sample in manual_samples:
      manual_sample.edge_sets["e2"].features.pop("ts", None)
    test_util.assert_are_equal(
        self,
        sampler.sample(seeds, seed_timestamps=timestamps),
        manual_samples,
    )

  def _create_temporal_sampler(
      self,
      graph: in_memory_graph_lib.InMemoryGraph,
      schema: schema_lib.GraphSchema,
      config: config_lib.SimpleSamplingConfig,
  ) -> in_memory_sampler_lib.Sampler:
    return in_memory_sampler_lib.create_sampler(
        graph,
        config,
        schema,
        return_features=True,
        return_node_idxs=True,
        batch_size=5,
        debug_sampling=True,
    )

  @parameterized.named_parameters(
      # Node 0 has "e1" edges to node 1 (ts=15) and node 2 (ts=25).
      dict(testcase_name="both_valid", seed_timestamp=30, expected=[0, 2]),
      dict(testcase_name="one_valid", seed_timestamp=20, expected=[0, 1]),
      dict(testcase_name="none_valid", seed_timestamp=10, expected=[0]),
  )
  def test_temporal_sampling_last(
      self, seed_timestamp: int, expected: list[int]
  ):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=1,
            reverse=False,
            temporal_sampling=True,
            temporal_strategy=config_lib.TemporalStrategy.LAST,
        ),
        schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
    )
    for _ in range(5):
      sample = sampler.sample([0], seed_timestamps=[seed_timestamp])[0]
      np.testing.assert_array_equal(
          sample.node_sets["n1"].features["#idx"], expected
      )
      np.testing.assert_array_equal(
          sample.edge_sets["e1"].adjacency,
          [[0], [1]] if len(expected) == 2 else np.zeros((2, 0)),
      )

  def test_temporal_sampling_last_ignored_by_subgraph(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=1,
            reverse=False,
            temporal_sampling=True,
            temporal_strategy=config_lib.TemporalStrategy.LAST,
        ),
        schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
        debug_sampling=True,
    )
    # Like the seed timestamps, the temporal strategy is ignored: the first
    # neighbor (in debug mode) is returned instead of the most recent one.
    np.testing.assert_array_equal(
        sampler.subgraph([0]).node_sets["n1"].features["#idx"], [0, 1]
    )

  def test_temporal_sampling_last_requires_temporal_sampling(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False
    )
    with self.assertRaisesRegex(ValueError, "requires temporal_sampling=True"):
      in_memory_sampler_lib.create_sampler(
          graph,
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              temporal_strategy=config_lib.TemporalStrategy.LAST,
          ),
          schema,
          batch_size=5,
      )

  def test_temporal_sampling_last_edgeset_without_creation_time(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )
    with self.assertRaisesRegex(
        ValueError, "edgeset 'e2' which does not have a creation time"
    ):
      in_memory_sampler_lib.create_sampler(
          graph,
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              temporal_sampling=True,
              propagate_timestamp_to_edges=False,
              temporal_strategy=config_lib.TemporalStrategy.LAST,
          ),
          schema,
          batch_size=5,
      )

  def test_temporal_sampling_missing_seed_timestamp(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )

    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=2,
            hop_width=2,
            reverse=False,
            temporal_sampling=True,
        ),
        schema,
        batch_size=5,
    )

    with self.assertRaisesRegex(
        ValueError, "seed_timestamps must be provided with temporal sampling"
    ):
      _ = sampler.sample([0])

  def test_temporal_sampling_no_temporal_edgesets_succeeds(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=2,
            hop_width=2,
            reverse=False,
        ),
        schema,
        batch_size=5,
    )

    res = sampler.sample([0], seed_timestamps=[5])
    self.assertLen(res, 1)

  def test_sample_numpy_array_input(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=2,
            hop_width=2,
            reverse=False,
            temporal_sampling=True,
        ),
        schema,
        return_features=True,
        return_node_idxs=True,
        batch_size=5,
        debug_sampling=True,
    )
    samples = sampler.sample(
        np.array([0, 1]),
        seed_timestamps=np.array([15, 25]),
    )
    self.assertLen(samples, 2)

  def test_temporal_sampling_with_edge_timeseries_features(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=False, include_edge_timeseries=True
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=2,
            hop_width=2,
            reverse=False,
            temporal_sampling=True,
        ),
        schema,
        batch_size=5,
    )
    samples = sampler.sample(
        np.array([0, 1]),
        seed_timestamps=np.array([30, 40]),
    )
    self.assertLen(samples, 2)
    for sample in samples:
      self.assertIn("feat", sample.node_sets["n1"].features)
      self.assertEqual(
          set(sample.edge_sets["e1"].features), {"timestamp", "deletion_time"}
      )

    # The output schema contains all returned node and edge features.
    self.assertIn("deletion_time", schema.edge_sets["e1"].features)
    output_schema = sampler.output_schema()
    self.assertEqual(
        output_schema.node_sets["n1"].features,
        schema.node_sets["n1"].features,
    )
    self.assertEqual(
        output_schema.edge_sets["e1"].features,
        schema.edge_sets["e1"].features,
    )

  def test_strict_causal_edgesets_preserves_unshifted_timestamps(self):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(num_nodes=3, features={})
        },
        edge_sets={
            "e1": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0], [1, 2]], dtype=np.int64),
                features={"ts": np.array([10, 20], dtype=np.int64)},
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "ts": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64,
                        semantic=schema_lib.FeatureSemantic.TIMESTAMP,
                        is_creation_time=True,
                    )
                },
            )
        },
    )
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1",
        num_hops=1,
        hop_width=10,
        reverse=False,
        temporal_sampling=True,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        strict_causal_edgesets=("e1",),
    )
    sample = sampler.sample(
        np.array([0], dtype=np.int64),
        seed_timestamps=np.array([20], dtype=np.int64),
    )[0]
    # Only the edge strictly before 20 (ts=10) is kept, with unshifted ts=10.
    self.assertEqual(sample.edge_sets["e1"].num_edges(), 1)
    np.testing.assert_array_equal(sample.edge_sets["e1"].features["ts"], [10])

    merged, _ = sampler.sample_merged(
        np.array([0], dtype=np.int64),
        seed_timestamps=np.array([20], dtype=np.int64),
    )
    self.assertEqual(merged.edge_sets["e1"].num_edges(), 1)
    np.testing.assert_array_equal(merged.edge_sets["e1"].features["ts"], [10])

    with self.assertRaisesRegex(ValueError, "temporal_sampling=True"):
      in_memory_sampler_lib.create_sampler(
          graph,
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1", num_hops=1, temporal_sampling=False
          ),
          schema,
          batch_size=1,
          strict_causal_edgesets=("e1",),
      )
    with self.assertRaisesRegex(ValueError, "Unknown edge sets"):
      in_memory_sampler_lib.create_sampler(
          graph,
          plan,
          schema,
          batch_size=1,
          strict_causal_edgesets=("missing",),
      )

  def test_output_schema(self):
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(seed_nodeset="n1", num_hops=1),
        self.schema,
        batch_size=5,
        return_features=True,
        return_node_idxs=True,
    )
    output_schema = sampler.output_schema()
    self.assertEqual(
        output_schema.node_sets["n1"].features,
        self.schema.node_sets["n1"].features
        | {
            "#idx": schema_lib.FeatureSchema(
                format=schema_lib.FeatureFormat.INTEGER_64
            )
        },
    )
    for edge_set_schema in output_schema.edge_sets.values():
      self.assertEmpty(edge_set_schema.features)

    sampler.set_return_options(return_features=False, return_node_idxs=False)
    for node_set_schema in sampler.output_schema().node_sets.values():
      self.assertEmpty(node_set_schema.features)

  def test_edgeset_name_to_idx(self):
    sampling_config = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1
    )
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        sampling_config, self.schema
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph, plan, self.schema, batch_size=5
    )
    idx = sampler._cc_sampler.EdgesetNameToEdgesetIdx("e12")
    self.assertEqual(idx, 1)

    with self.assertRaisesRegex(ValueError, "Edgeset 'invalid' not found"):
      sampler._cc_sampler.EdgesetNameToEdgesetIdx("invalid")

  def test_random_walk_negative_sampling(self):
    graph, schema = gen_test_graph.generate_recommender_like_in_memory_graph()
    target_edgeset = "e2"

    # Plan must index both forward and backward to allow walking.
    plan = config_lib.SamplingPlan(
        root=config_lib.PlanNode(
            nodeset="n1",
            children=[
                config_lib.PlanEdge(
                    edgeset=target_edgeset,
                    reversed=False,
                    hop_width=1,
                    node=config_lib.PlanNode(
                        nodeset="n2",
                        children=[
                            config_lib.PlanEdge(
                                edgeset=target_edgeset,
                                reversed=True,
                                hop_width=1,
                                node=config_lib.PlanNode(
                                    nodeset="n1",
                                    children=[
                                        config_lib.PlanEdge(
                                            edgeset=target_edgeset,
                                            reversed=False,
                                            hop_width=1,
                                            node=config_lib.PlanNode(
                                                nodeset="n2"
                                            ),
                                        )
                                    ],
                                ),
                            )
                        ],
                    ),
                )
            ],
        )
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph, plan, schema, batch_size=1, seed=1234
    )

    edgeset_idx = sampler._cc_sampler.EdgesetNameToEdgesetIdx(target_edgeset)

    # Seed n1:0 has direct neighbors {0, 1}. Reachable via walk is {2}.
    # Request 3 negatives with high walk budget to avoid fallback.
    negatives = sampler._cc_sampler.RandomWalkNegativeSampling(
        seed_node_idxs=np.array([0], dtype=np.int64),
        target_edgeset_idx=edgeset_idx,
        num_walks=500,
        num_negatives_per_seed=3,
    )

    self.assertEqual(negatives.shape, (1, 3))
    sampled = negatives[0]
    self.assertEqual(sampled[0], 2)
    for n in sampled[1:]:
      self.assertIn(n, [0, 1, 2, 3, 4, 5])

  def test_random_walk_negative_sampling_fallback(self):
    graph, schema = gen_test_graph.generate_recommender_like_in_memory_graph()
    target_edgeset = "e2"

    plan = config_lib.SamplingPlan(
        root=config_lib.PlanNode(
            nodeset="n1",
            children=[
                config_lib.PlanEdge(
                    edgeset=target_edgeset,
                    reversed=False,
                    hop_width=1,
                    node=config_lib.PlanNode(
                        nodeset="n2",
                        children=[
                            config_lib.PlanEdge(
                                edgeset=target_edgeset,
                                reversed=True,
                                hop_width=1,
                                node=config_lib.PlanNode(nodeset="n1"),
                            )
                        ],
                    ),
                )
            ],
        )
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph, plan, schema, batch_size=1, seed=1234
    )
    edgeset_idx = sampler._cc_sampler.EdgesetNameToEdgesetIdx(target_edgeset)

    # Request 3 negatives with 0 walks to force immediate fallback.
    # Simplified fallback samples with replacement from all target nodes,
    # ignoring exclusions.
    negatives = sampler._cc_sampler.RandomWalkNegativeSampling(
        seed_node_idxs=np.array([0], dtype=np.int64),
        target_edgeset_idx=edgeset_idx,
        num_walks=0,  # Force fallback
        num_negatives_per_seed=3,
    )

    self.assertEqual(negatives.shape, (1, 3))
    sampled = negatives[0]
    for n in sampled:
      self.assertIn(n, [0, 1, 2, 3, 4, 5])

  def _create_line_sampler(
      self, num_nodes: int, edge_timestamps: list[int] | None = None
  ) -> in_memory_sampler_lib.Sampler:
    """Creates a sampler on the homogeneous line graph 0->1->...->n-1."""
    edge_features = {}
    edge_features_schema = {}
    if edge_timestamps is not None:
      edge_features["t"] = np.array(edge_timestamps, dtype=np.int64)
      edge_features_schema["t"] = schema_util.creation_time()
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=num_nodes, features={}
            )
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [range(num_nodes - 1), range(1, num_nodes)], dtype=np.int64
                ).reshape(2, -1),
                features=edge_features,
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema()},
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n", target="n", features=edge_features_schema
            )
        },
    )
    return in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n",
            num_hops=2,
            hop_width=10,
            temporal_sampling=edge_timestamps is not None,
            propagate_timestamp_to_edges=False,
        ),
        schema,
        batch_size=1,
        return_node_idxs=True,
        seed=1,
    )

  def test_temporal_sampler_subgraphs_ignore_timestamps(self):
    temporal = self._create_line_sampler(4, edge_timestamps=[3, 2, 1])
    non_temporal = self._create_line_sampler(4)

    def assert_same_graph(a, b):
      np.testing.assert_array_equal(
          a.node_sets["n"].features["#idx"], b.node_sets["n"].features["#idx"]
      )
      np.testing.assert_array_equal(
          a.edge_sets["e"].adjacency, b.edge_sets["e"].adjacency
      )

    assert_same_graph(temporal.subgraph([0]), non_temporal.subgraph([0]))
    for a, b in zip(
        temporal.multisubgraph([0, 1]), non_temporal.multisubgraph([0, 1])
    ):
      assert_same_graph(a, b)
    assert_same_graph(
        temporal.multisubgraph_merged([1])[0],
        non_temporal.multisubgraph_merged([1])[0],
    )
    # `sample` follows the seed timestamps.
    self.assertEqual(
        temporal.sample(0, seed_timestamps=10).edge_sets["e"].adjacency.shape,
        (2, 2),
    )
    self.assertEqual(
        temporal.sample(0, seed_timestamps=2).edge_sets["e"].adjacency.shape,
        (2, 0),
    )

  def test_random_walk_negative_sampling_invalid_arguments(self):
    sampler = self._create_line_sampler(3)
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      sampler._cc_sampler.RandomWalkNegativeSampling(
          seed_node_idxs=np.array([3], dtype=np.int64),
          target_edgeset_idx=0,
          num_walks=4,
          num_negatives_per_seed=2,
      )
    with self.assertRaisesRegex(ValueError, "non-negative"):
      sampler._cc_sampler.RandomWalkNegativeSampling(
          seed_node_idxs=np.array([0], dtype=np.int64),
          target_edgeset_idx=0,
          num_walks=4,
          num_negatives_per_seed=-1,
      )
    # A single node cannot be a negative of itself.
    with self.assertRaisesRegex(ValueError, "Not enough target nodes"):
      self._create_line_sampler(1)._cc_sampler.RandomWalkNegativeSampling(
          seed_node_idxs=np.array([0], dtype=np.int64),
          target_edgeset_idx=0,
          num_walks=4,
          num_negatives_per_seed=1,
      )

  def test_random_walk_negative_sampling_temporal_excludes_neighbors(self):
    # The neighbors of 0 are {1, 2}, with timestamps in the reverse order of
    # the node indices. The self-loop on 1 makes it the most visited node.
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n": in_memory_graph_lib.InMemoryNodeSet(num_nodes=4, features={})
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 1, 2], [1, 2, 1, 3]]),
                features={"t": np.array([2, 1, 0, 0], dtype=np.int64)},
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema()},
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={
                    "t": schema_util.creation_time(),
                },
            )
        },
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n",
            num_hops=2,
            hop_width=10,
            temporal_sampling=True,
            propagate_timestamp_to_edges=False,
        ),
        schema,
        batch_size=1,
        seed=1,
    )
    # The walks from 0 visit 1, 2 (neighbors) and 3 (the only negative).
    negatives = sampler._cc_sampler.RandomWalkNegativeSampling(
        seed_node_idxs=np.array([0], dtype=np.int64),
        target_edgeset_idx=0,
        num_walks=100,
        num_negatives_per_seed=1,
    )
    np.testing.assert_array_equal(negatives, [[3]])

  def test_plan_inconsistent_with_schema(self):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "a": in_memory_graph_lib.InMemoryNodeSet(num_nodes=3, features={}),
            "b": in_memory_graph_lib.InMemoryNodeSet(num_nodes=3, features={}),
        },
        edge_sets={
            "e": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [2, 0]])
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"a": schema_lib.NodeSchema(), "b": schema_lib.NodeSchema()},
        edge_sets={"e": schema_lib.EdgeSchema(source="a", target="b")},
    )
    # Traverses "e" forward from "b", while "e" goes from "a" to "b".
    plan = config_lib.SamplingPlan(
        root=config_lib.PlanNode(
            nodeset="b",
            children=[
                config_lib.PlanEdge(
                    edgeset="e",
                    reversed=False,
                    hop_width=5,
                    node=config_lib.PlanNode(nodeset="a"),
                )
            ],
        )
    )
    with self.assertRaisesRegex(ValueError, "between the wrong node sets"):
      in_memory_sampler_lib.create_sampler(graph, plan, schema, batch_size=1)

  def _create_causal_timeseries_test_graph(self):
    graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "alerts": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=2,
                features={
                    "#id": np.array([0, 1], dtype=np.int64),
                    "#creation_time": np.array([30, 60], dtype=np.int64),
                },
            ),
            "hardware": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=1,
                features={
                    "#id": np.array([0], dtype=np.int64),
                    "time": np.array(
                        [
                            np.array([10, 20, 30, 40, 50, 60, 70]),
                        ],
                        dtype=np.object_,
                    ),
                    "signal": np.array(
                        [
                            np.array(
                                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                                dtype=np.float32,
                            ),
                        ],
                        dtype=np.object_,
                    ),
                },
            ),
        },
        edge_sets={
            "hardware_to_alert": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array([[0, 0], [0, 1]], dtype=np.int64),
                features={},
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={
            "alerts": schema_lib.NodeSchema(
                features={
                    "#id": schema_util.int64_primary_id(),
                    "#creation_time": schema_util.creation_time(),
                }
            ),
            "hardware": schema_lib.NodeSchema(
                features={
                    "#id": schema_util.int64_primary_id(),
                    "time": schema_util.creation_time(
                        is_timeseries=True, group="time"
                    ),
                    "signal": schema_util.float32_numerical(
                        is_timeseries=True, group="time"
                    ),
                }
            ),
        },
        edge_sets={
            "hardware_to_alert": schema_lib.EdgeSchema(
                source="hardware", target="alerts"
            )
        },
    )
    # Propagate timestamps to edges so temporal sampling works.
    return temporal_lib.propagate_timestamp_to_edges(graph, schema)

  def test_sample_merged_with_timeseries_matches_graph_merger(self):
    graph, schema = self._create_causal_timeseries_test_graph()
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="alerts",
        num_hops=1,
        hop_width=10,
        reverse=True,
        temporal_sampling=True,
        max_timeseries_len=3,
    )

    def create_sampler():
      return in_memory_sampler_lib.create_sampler(
          graph,
          plan,
          schema,
          batch_size=2,
          return_features=True,
          slice_timeseries_by_seed=True,
          seed=1234,
      )

    seed_node_idxs = np.array([0, 1], dtype=np.int64)
    seed_timestamps = np.array([30, 60], dtype=np.int64)
    expected = merge_lib.GraphMerger(schema)(
        create_sampler().sample(seed_node_idxs, seed_timestamps=seed_timestamps)
    )
    actual = create_sampler().sample_merged(
        seed_node_idxs, seed_timestamps=seed_timestamps
    )
    _assert_merged_equal(self, actual, expected)

  def test_causal_timeseries_filtering_in_sample(self):
    graph, schema = self._create_causal_timeseries_test_graph()
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="alerts",
        num_hops=1,
        hop_width=10,
        reverse=True,
        temporal_sampling=True,
        max_timeseries_len=3,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        return_features=True,
        slice_timeseries_by_seed=True,
    )
    samples = sampler.sample(
        [0, 1], seed_timestamps=np.array([30, 60], dtype=np.int64)
    )
    # Verify exact seed creation timestamps remain intact on seed nodes.
    self.assertEqual(
        samples[0].node_sets["alerts"].features["#creation_time"][0], 30
    )
    self.assertEqual(
        samples[1].node_sets["alerts"].features["#creation_time"][0], 60
    )
    # Sample 0 (alert 0 at target_timestamp=30): <= 30 is [10, 20, 30].
    np.testing.assert_array_equal(
        samples[0].node_sets["hardware"].features["time"][0], [10, 20, 30]
    )
    np.testing.assert_array_equal(
        samples[0].node_sets["hardware"].features["signal"][0], [1.0, 2.0, 3.0]
    )
    # Sample 1 (alert 1 at target_timestamp=60): <= 60 is [10, ..., 60].
    # max_timeseries_len=3 -> [40, 50, 60].
    np.testing.assert_array_equal(
        samples[1].node_sets["hardware"].features["time"][0], [40, 50, 60]
    )
    np.testing.assert_array_equal(
        samples[1].node_sets["hardware"].features["signal"][0], [4.0, 5.0, 6.0]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="default_from_plan",
          temporal_sampling=True,
          slice_timeseries_by_seed=None,
          expected_slice=True,
          expected_time=[10, 20, 30],
          expected_signal=[1.0, 2.0, 3.0],
      ),
      dict(
          testcase_name="override_plan_to_false",
          temporal_sampling=True,
          slice_timeseries_by_seed=False,
          expected_slice=False,
          expected_time=[50, 60, 70],
          expected_signal=[5.0, 6.0, 7.0],
      ),
      dict(
          testcase_name="override_plan_to_true",
          temporal_sampling=False,
          slice_timeseries_by_seed=True,
          expected_slice=True,
          expected_time=None,
          expected_signal=None,
      ),
  )
  def test_slice_timeseries_by_seed(
      self,
      temporal_sampling,
      slice_timeseries_by_seed,
      expected_slice,
      expected_time,
      expected_signal,
  ):
    graph, schema = self._create_causal_timeseries_test_graph()
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="alerts",
        num_hops=1,
        hop_width=10,
        reverse=True,
        temporal_sampling=temporal_sampling,
        max_timeseries_len=3,
    )
    kwargs = {}
    if slice_timeseries_by_seed is not None:
      kwargs["slice_timeseries_by_seed"] = slice_timeseries_by_seed

    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        return_features=True,
        **kwargs,
    )

    self.assertEqual(sampler._slice_timeseries_by_seed, expected_slice)
    if expected_time is not None:
      samples = sampler.sample(
          [0], seed_timestamps=np.array([30], dtype=np.int64)
      )
      np.testing.assert_array_equal(
          samples[0].node_sets["hardware"].features["time"][0], expected_time
      )
      np.testing.assert_array_equal(
          samples[0].node_sets["hardware"].features["signal"][0],
          expected_signal,
      )

  def test_slice_timeseries_by_seed_validation_errors(self):
    empty_graph = in_memory_graph_lib.InMemoryGraph(node_sets={}, edge_sets={})

    # 2. Invalid max_timeseries_len (<= 0)
    ts_schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f1": schema_util.int64_timestamp(is_timeseries=True),
                }
            ),
        },
        edge_sets={},
    )
    with self.assertRaisesRegex(
        ValueError,
        "max_timeseries_len must be positive",
    ):
      in_memory_sampler_lib.Sampler(
          cc_sampler=None,
          full_graph=empty_graph,
          return_features=True,
          return_node_idxs=False,
          schema=ts_schema,
          slice_timeseries_by_seed=True,
          max_timeseries_len=0,
          has_temporal_edgesets=False,
          padding=None,
          return_edge_idxs=False,
          indexed_edge_sets=frozenset(),
      )

    # 3. Missing seed_timestamps when slice_timeseries_by_seed=True and schema
    # contains is_timeseries=True features
    sampler_missing_timestamps = in_memory_sampler_lib.Sampler(
        cc_sampler=None,
        full_graph=empty_graph,
        return_features=True,
        return_node_idxs=False,
        schema=ts_schema,
        slice_timeseries_by_seed=True,
        max_timeseries_len=3,
        has_temporal_edgesets=False,
        padding=None,
        return_edge_idxs=False,
        indexed_edge_sets=frozenset(),
    )
    with self.assertRaisesRegex(
        AssertionError,
        "`seed_timestamps` must be provided when"
        " `slice_timeseries_by_seed=True` and the schema contains"
        " `is_timeseries=True` features.",
    ):
      sampler_missing_timestamps.sample(seed_node_idxs=0, seed_timestamps=None)

  def test_subgraph_repeated_seeds(self):
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=3, hop_width=100
        ),
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
    )
    subgraph = sampler.subgraph([0, 1, 0], check_unique_seeds=False)
    node_idxs = {
        name: node_set.features["#idx"]
        for name, node_set in subgraph.node_sets.items()
    }
    # The seeds are the first nodes, including the repeated one.
    np.testing.assert_array_equal(node_idxs["n1"][:3], [0, 1, 0])
    self.assertLen(set(node_idxs["n1"][3:]), len(node_idxs["n1"]) - 3)
    # Each extracted edge is an edge of the original graph.
    for name, edge_set_schema in self.schema.edge_sets.items():
      original_edges = set(
          tuple(e) for e in self.graph.edge_sets[name].adjacency.T
      )
      for src, trg in subgraph.edge_sets[name].adjacency.T:
        self.assertIn(
            (
                node_idxs[edge_set_schema.source][src],
                node_idxs[edge_set_schema.target][trg],
            ),
            original_edges,
        )

  def test_subgraph_invalid_seed(self):
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(seed_nodeset="n1", num_hops=1),
        schema=self.schema,
        batch_size=2,
    )
    num_nodes = self.graph.node_sets["n1"].num_nodes
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      sampler.subgraph([num_nodes])
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      sampler.multisubgraph([0, num_nodes])

  def test_subgraph_deep_plan_edges_are_unique(self):
    # With a deep plan, the same nodes are expanded at several steps of the
    # plan, and the same edges are traversed several times.
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=4, hop_width=100
        ),
        schema=self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=2,
    )
    subgraph = sampler.subgraph([0])
    (multisubgraph,) = sampler.multisubgraph([0])
    test_util.assert_are_equal(self, subgraph, multisubgraph)
    for edge_set in subgraph.edge_sets.values():
      edges = [tuple(e) for e in edge_set.adjacency.T]
      self.assertEqual(edges, sorted(set(edges)))

  def test_timeseries_subgraph_and_multisubgraph_clipping(self):
    graph, schema = self._create_causal_timeseries_test_graph()
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="alerts",
        num_hops=1,
        hop_width=10,
        max_timeseries_len=3,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        return_features=True,
    )

    # Test subgraph
    sub = sampler.subgraph([0])
    # Original hardware: [10, 20, 30, 40, 50, 60, 70] -> last 3: [50, 60, 70]
    np.testing.assert_array_equal(
        sub.node_sets["hardware"].features["time"][0], [50, 60, 70]
    )
    np.testing.assert_array_equal(
        sub.node_sets["hardware"].features["signal"][0], [5.0, 6.0, 7.0]
    )

    # Test multisubgraph
    multisubs = sampler.multisubgraph([0, 1])
    self.assertLen(multisubs, 2)
    np.testing.assert_array_equal(
        multisubs[0].node_sets["hardware"].features["time"][0], [50, 60, 70]
    )
    np.testing.assert_array_equal(
        multisubs[1].node_sets["hardware"].features["time"][0], [50, 60, 70]
    )

  def test_timeseries_unseeded_sample_clipping(self):
    graph, schema = self._create_causal_timeseries_test_graph()
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="alerts",
        num_hops=1,
        hop_width=10,
        temporal_sampling=False,
        max_timeseries_len=4,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=1,
        return_features=True,
        debug_sampling=True,
    )
    sample = sampler.sample(0)
    # Original hardware: 7 items -> last 4: [40, 50, 60, 70]
    np.testing.assert_array_equal(
        sample.node_sets["hardware"].features["time"][0], [40, 50, 60, 70]
    )
    np.testing.assert_array_equal(
        sample.node_sets["hardware"].features["signal"][0],
        [4.0, 5.0, 6.0, 7.0],
    )

  def test_add_features_to_samples_fused_direct(self):
    graph, schema = self._create_causal_timeseries_test_graph()
    # Create sample graph containing only #idx
    sample = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "hardware": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=1,
                features={"#idx": np.array([0], dtype=np.int64)},
            ),
            "alerts": in_memory_graph_lib.InMemoryNodeSet(
                num_nodes=1,
                features={"#idx": np.array([0], dtype=np.int64)},
            ),
        },
        edge_sets={
            "hardware_to_alert": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.empty((2, 0), dtype=np.int64),
                features={"#idx": np.empty((0,), dtype=np.int64)},
            ),
        },
    )
    sampler = in_memory_sampler_lib.Sampler(
        cc_sampler=None,
        full_graph=graph,
        schema=schema,
        return_features=True,
        return_node_idxs=False,
        slice_timeseries_by_seed=True,
        max_timeseries_len=2,
        has_temporal_edgesets=False,
        padding=None,
        return_edge_idxs=False,
        indexed_edge_sets=frozenset(),
    )
    sampler._add_finalize_graphs(
        [sample], seed_timestamps=np.array([30], dtype=np.int64)
    )
    self.assertNotIn("#idx", sample.node_sets["hardware"].features)
    # Original times <= 30: [10, 20, 30], max_len 2 -> [20, 30]
    np.testing.assert_array_equal(
        sample.node_sets["hardware"].features["time"][0], [20, 30]
    )
    np.testing.assert_array_equal(
        sample.node_sets["hardware"].features["signal"][0], [2.0, 3.0]
    )

  def test_create_sampler_return_edge_idxs_frozenset_and_validation(self):
    graph = InMemoryGraph(
        node_sets={"n": InMemoryNodeSet(num_nodes=3, features={})},
        edge_sets={
            "e1": InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 2]], dtype=np.int64),
                features={},
            ),
            "e2": InMemoryEdgeSet(
                adjacency=np.array([[0], [2]], dtype=np.int64),
                features={},
            ),
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema()},
        edge_sets={
            "e1": schema_lib.EdgeSchema(source="n", target="n"),
            "e2": schema_lib.EdgeSchema(source="n", target="n"),
        },
    )
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="n", num_hops=1, hop_width=5
    )

    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        return_features=False,
        return_edge_idxs=frozenset(["e1"]),
        debug_sampling=True,
    )
    sample = sampler.sample(0)
    self.assertIn("#idx", sample.edge_sets["e1"].features)
    self.assertNotIn("#idx", sample.edge_sets["e2"].features)
    np.testing.assert_array_equal(
        sample.edge_sets["e1"].features["#idx"], np.array([0], dtype=np.int64)
    )

    with self.assertRaisesRegex(ValueError, "Unknown edge set"):
      in_memory_sampler_lib.create_sampler(
          graph,
          plan,
          schema,
          batch_size=2,
          return_edge_idxs=frozenset(["unknown"]),
      )

    with self.assertRaisesRegex(TypeError, "bool or frozenset"):
      in_memory_sampler_lib.create_sampler(
          graph,
          plan,
          schema,
          batch_size=2,
          return_edge_idxs=["e1"],  # type: ignore[arg-type]
      )


def _padding(
    num_nodes: dict[str, int], num_edges: dict[str, int]
) -> padding_lib.Padding:
  return padding_lib.Padding(
      node_sets={
          k: padding_lib.NodeSetPadding(num_nodes=v)
          for k, v in num_nodes.items()
      },
      edge_sets={
          k: padding_lib.EdgeSetPadding(num_edges=v)
          for k, v in num_edges.items()
      },
  )


def _sampler_output_schema(
    schema: schema_lib.GraphSchema,
    return_features: bool,
    return_node_idxs: bool,
) -> schema_lib.GraphSchema:
  """Schema of the graphs returned by `sample_merged`."""
  node_sets = {}
  for name, node_set in schema.node_sets.items():
    features = dict(node_set.features) if return_features else {}
    if return_node_idxs:
      features["#idx"] = schema_lib.FeatureSchema(
          format=schema_lib.FeatureFormat.INTEGER_64
      )
    node_sets[name] = dataclasses.replace(node_set, features=features)
  return dataclasses.replace(schema, node_sets=node_sets)


def _generate_large_graph(
    num_nodes: int, num_edges: int
) -> tuple[InMemoryGraph, schema_lib.GraphSchema]:
  """Random graph with features of various dtypes."""
  rng = np.random.default_rng(0)
  graph = InMemoryGraph(
      node_sets={
          "a": InMemoryNodeSet(
              num_nodes=num_nodes,
              features={
                  "f32": rng.random((num_nodes, 8), dtype=np.float32),
                  "i32": rng.integers(0, 100, num_nodes, dtype=np.int32),
                  "i64": rng.integers(0, 100, (num_nodes, 1), dtype=np.int64),
                  "f16": rng.random(num_nodes).astype(np.float16),
                  "bool": rng.random(num_nodes) > 0.5,
                  "bytes": np.array(
                      [f"b{i % 997}".encode() for i in range(num_nodes)]
                  ),
                  "str": np.array([f"s{i % 13}" for i in range(num_nodes)]),
                  "ragged": np.array(
                      [np.arange(i % 3) for i in range(num_nodes)],
                      dtype=np.object_,
                  ),
              },
          ),
      },
      edge_sets={
          "aa": InMemoryEdgeSet(
              adjacency=rng.integers(0, num_nodes, (2, num_edges)),
          ),
      },
  )
  schema = schema_lib.GraphSchema(
      node_sets={
          "a": schema_lib.NodeSchema(
              features={
                  "f32": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32, shape=(8,)
                  ),
                  "i32": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_32
                  ),
                  "i64": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_64, shape=(1,)
                  ),
                  "f16": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.FLOAT_32
                  ),
                  "bool": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_32
                  ),
                  "bytes": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.BYTES
                  ),
                  "str": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.BYTES
                  ),
                  "ragged": schema_lib.FeatureSchema(
                      format=schema_lib.FeatureFormat.INTEGER_64,
                      shape=(None,),
                  ),
              }
          )
      },
      edge_sets={"aa": schema_lib.EdgeSchema(source="a", target="a")},
  )
  return graph, schema


def _assert_same_dtypes_and_keys(test: absltest.TestCase, a, b):
  """Checks that the arrays have the same dtypes and dicts the same keys."""
  if isinstance(a, np.ndarray):
    test.assertEqual(a.dtype, b.dtype)
  elif dataclasses.is_dataclass(a):
    for field in dataclasses.fields(a):
      _assert_same_dtypes_and_keys(
          test, getattr(a, field.name), getattr(b, field.name)
      )
  elif isinstance(a, dict):
    test.assertEqual(list(a), list(b))
    for key in a:
      _assert_same_dtypes_and_keys(test, a[key], b[key])
  elif isinstance(a, (list, tuple)):
    test.assertEqual(len(a), len(b))
    for x, y in zip(a, b):
      _assert_same_dtypes_and_keys(test, x, y)


def _assert_merged_equal(test: absltest.TestCase, actual, expected):
  """Checks that two merged graphs (+ offsets) are equal."""
  test_util.assert_are_equal(test, actual, expected)
  _assert_same_dtypes_and_keys(test, actual, expected)


class SampleMergedTest(parameterized.TestCase):
  """Tests that `sample_merged` is equivalent to `sample` + `GraphMerger`."""

  def _create_sampler(
      self,
      graph: InMemoryGraph,
      schema: schema_lib.GraphSchema,
      seed_nodeset: str,
      num_hops: int = 2,
      hop_width: int = 2,
      with_replacement: bool = False,
      temporal_sampling: bool = False,
      **kwargs,
  ) -> in_memory_sampler_lib.Sampler:
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset=seed_nodeset,
            num_hops=num_hops,
            hop_width=hop_width,
            with_replacement=with_replacement,
            temporal_sampling=temporal_sampling,
        ),
        schema,
    )
    return in_memory_sampler_lib.create_sampler(
        graph, plan, schema, seed=1234, batch_size=4, **kwargs
    )

  def _assert_matches_graph_merger(
      self,
      create_sampler,
      seed_node_idxs: np.ndarray,
      schema: schema_lib.GraphSchema,
      padding: padding_lib.Padding | None,
      return_features: bool,
      return_node_idxs: bool,
      subgraph: bool = False,
      **sample_kwargs,
  ):
    """Compares `sample_merged` with `sample` + `GraphMerger`.

    Both are computed with identically seeded samplers.

    Args:
      create_sampler: Creates a sampler. Should be deterministic.
      seed_node_idxs: The seed nodes.
      schema: Schema of the sampler.
      padding: Optional padding.
      return_features: Sampler option.
      return_node_idxs: Sampler option.
      subgraph: If true, compares `multisubgraph_merged` with `multisubgraph` +
        `GraphMerger` instead.
      **sample_kwargs: Extra arguments to the sampling methods.
    """
    reference_sampler = create_sampler(
        return_features=return_features, return_node_idxs=return_node_idxs
    )
    if subgraph:
      graphs = reference_sampler.multisubgraph(seed_node_idxs)
    else:
      graphs = reference_sampler.sample(seed_node_idxs, **sample_kwargs)
    expected = merge_lib.GraphMerger(
        _sampler_output_schema(schema, return_features, return_node_idxs),
        padding=padding,
    )(graphs)

    sampler = create_sampler(
        return_features=return_features,
        return_node_idxs=return_node_idxs,
        padding=padding,
    )
    if subgraph:
      actual = sampler.multisubgraph_merged(seed_node_idxs)
    else:
      actual = sampler.sample_merged(seed_node_idxs, **sample_kwargs)
    _assert_merged_equal(self, actual, expected)

  @parameterized.product(
      use_padding=[False, True],
      output=[(True, False), (False, True), (True, True)],
      with_replacement=[False, True],
  )
  def test_matches_graph_merger(
      self,
      use_padding: bool,
      output: tuple[bool, bool],
      with_replacement: bool,
  ):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    padding = (
        _padding({"n1": 100, "n2": 100}, {"e1": 100, "e2": 100})
        if use_padding
        else None
    )
    return_features, return_node_idxs = output
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph,
            schema,
            seed_nodeset="n1",
            with_replacement=with_replacement,
            **kwargs,
        ),
        np.array([0, 1, 1, 0], dtype=np.int64),
        schema,
        padding,
        return_features=return_features,
        return_node_idxs=return_node_idxs,
    )

  @parameterized.product(
      use_padding=[False, True],
      output=[(True, False), (False, True), (True, True)],
  )
  def test_multisubgraph_merged_matches_graph_merger(
      self,
      use_padding: bool,
      output: tuple[bool, bool],
  ):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    padding = (
        _padding({"n1": 100, "n2": 100}, {"e1": 100, "e2": 100})
        if use_padding
        else None
    )
    return_features, return_node_idxs = output
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph, schema, seed_nodeset="n1", num_hops=3, **kwargs
        ),
        np.array([0, 1, 1, 0], dtype=np.int64),
        schema,
        padding,
        return_features=return_features,
        return_node_idxs=return_node_idxs,
        subgraph=True,
    )

  def test_subset_schema_and_partial_padding(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    # Only keep some of the features, and only pad "n1" / "e1".
    subset_schema = dataclasses.replace(
        schema,
        node_sets={
            "n1": dataclasses.replace(
                schema.node_sets["n1"],
                features={"f2": schema.node_sets["n1"].features["f2"]},
            ),
            "n2": dataclasses.replace(schema.node_sets["n2"], features={}),
        },
    )
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph, subset_schema, seed_nodeset="n1", **kwargs
        ),
        np.array([1, 0], dtype=np.int64),
        subset_schema,
        _padding({"n1": 50}, {"e1": 60}),
        return_features=True,
        return_node_idxs=False,
    )

  @parameterized.parameters(1, 4)
  def test_padding_edges_round_robin(self, num_padding_nodes: int):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    seed_node_idxs = np.array([0, 1], dtype=np.int64)
    # Number of nodes of the unpadded merged samples.
    _, offsets = self._create_sampler(
        graph, schema, seed_nodeset="n1"
    ).sample_merged(seed_node_idxs)
    padding = _padding(
        {
            name: int(offsets[name][-1]) + num_padding_nodes
            for name in schema.node_sets
        },
        {"e1": 20, "e2": 21},
    )
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph, schema, seed_nodeset="n1", **kwargs
        ),
        seed_node_idxs,
        schema,
        padding,
        return_features=True,
        return_node_idxs=False,
    )

    # Check the padding edges.
    merged, offsets = self._create_sampler(
        graph, schema, seed_nodeset="n1", padding=padding
    ).sample_merged(seed_node_idxs)
    for edge_set_name, edge_set_schema in schema.edge_sets.items():
      adjacency = merged.edge_sets[edge_set_name].adjacency
      num_real_edges = int(
          np.sum(
              (adjacency[0] < offsets[edge_set_schema.source][-1])
              & (adjacency[1] < offsets[edge_set_schema.target][-1])
          )
      )
      num_padding_edges = adjacency.shape[1] - num_real_edges
      for side, node_set_name in enumerate(
          [edge_set_schema.source, edge_set_schema.target]
      ):
        num_nodes = padding.node_sets[node_set_name].num_nodes
        assert num_nodes is not None
        np.testing.assert_array_equal(
            adjacency[side, num_real_edges:],
            num_nodes - 1 - np.arange(num_padding_edges) % num_padding_nodes,
        )

  @parameterized.product(num_threads=[0, 1, 4], return_node_idxs=[False, True])
  def test_large_graph_all_dtypes(
      self, num_threads: int, return_node_idxs: bool
  ):
    graph, schema = _generate_large_graph(num_nodes=3000, num_edges=20000)
    num_seeds = 32
    num_hops = 3
    hop_width = 5
    # Upper bound of the number of nodes per sample (the edges are sampled in
    # both directions).
    max_nodes = sum((2 * hop_width) ** i for i in range(num_hops + 1))
    padding = _padding(
        {"a": num_seeds * max_nodes + 1}, {"aa": num_seeds * max_nodes}
    )
    seed_node_idxs = np.random.default_rng(1).integers(
        0, 3000, num_seeds, dtype=np.int64
    )
    for use_padding in [False, True]:
      self._assert_matches_graph_merger(
          lambda **kwargs: self._create_sampler(
              graph,
              schema,
              seed_nodeset="a",
              num_hops=num_hops,
              hop_width=hop_width,
              num_threads=num_threads,
              **kwargs,
          ),
          seed_node_idxs,
          schema,
          padding if use_padding else None,
          return_features=True,
          return_node_idxs=return_node_idxs,
      )

  def test_temporal_sampling(self):
    graph, schema = gen_test_graph.generate_temporal_in_memory_graph(
        include_e2=True
    )
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph,
            schema,
            seed_nodeset="n1",
            temporal_sampling=True,
            **kwargs,
        ),
        np.array([0, 1, 2, 3], dtype=np.int64),
        schema,
        _padding({"n1": 100}, {"e1": 100, "e2": 100}),
        return_features=True,
        return_node_idxs=False,
        seed_timestamps=np.array([20, 30, 40, 50], dtype=np.int64),
    )

  def test_edge_masking(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    self._assert_matches_graph_merger(
        lambda **kwargs: self._create_sampler(
            graph, schema, seed_nodeset="n1", edgeset_to_mask="e2", **kwargs
        ),
        np.array([0, 1], dtype=np.int64),
        schema,
        None,
        return_features=True,
        return_node_idxs=False,
        masked_edge_idxs=np.array([1, -1], dtype=np.int64),
    )

  def test_insufficient_padding_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    sampler = self._create_sampler(
        graph,
        schema,
        seed_nodeset="n1",
        padding=_padding({"n1": 2, "n2": 100}, {"e1": 100, "e2": 100}),
    )
    with self.assertRaisesRegex(
        merge_lib.InsufficientPaddingError,
        "Padding for node set 'n1' is insufficient",
    ):
      sampler.sample_merged([0, 1])

  def test_padding_missing_sentinel_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    sampler = self._create_sampler(
        graph,
        schema,
        seed_nodeset="n1",
        padding=_padding({"n1": 100}, {"e2": 100}),
    )
    with self.assertRaisesRegex(ValueError, "requires sentinel nodes"):
      sampler.sample_merged([0, 1])

  def test_unknown_padding_set_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    sampler = self._create_sampler(graph, schema, seed_nodeset="n1")
    with self.assertRaisesRegex(ValueError, "unknown node sets"):
      sampler.with_padding(_padding({"unknown": 10}, {}))

  @parameterized.parameters(
      (False, True),
      (True, False),
      (True, True),
  )
  def test_overflow_matches_merge_sub_batches(
      self, skip_overflow_padding_error: bool, split_overflow_padding_error: bool
  ):
    graph, schema = _generate_large_graph(num_nodes=200, num_edges=2000)
    seed_node_idxs = np.arange(16, dtype=np.int64)
    # A padding sufficient for each sample (at most 1 + 6 + 36 nodes and 42
    # edges), but not for the entire batch.
    padding = _padding({"a": 60}, {"aa": 100})

    def create_sampler():
      return self._create_sampler(
          graph, schema, seed_nodeset="a", num_hops=2, hop_width=3
      )

    expected_num_skipped = []
    expected = list(
        merge_lib.GraphMerger(schema, padding=padding).merge_sub_batches(
            create_sampler().sample(seed_node_idxs),
            skip_overflow_padding_error=skip_overflow_padding_error,
            split_overflow_padding_error=split_overflow_padding_error,
            on_skip_samples=expected_num_skipped.append,
        )
    )
    actual_num_skipped = []
    actual = (
        create_sampler()
        .with_padding(padding)
        .sample_merged_sub_batches(
            seed_node_idxs,
            skip_overflow_padding_error=skip_overflow_padding_error,
            split_overflow_padding_error=split_overflow_padding_error,
            on_skip_samples=actual_num_skipped.append,
        )
    )
    if split_overflow_padding_error:
      self.assertGreater(len(actual), 1)
    else:
      self.assertEqual(actual_num_skipped, [len(seed_node_idxs)])
    self.assertEqual(actual_num_skipped, expected_num_skipped)
    _assert_merged_equal(self, actual, expected)

  def test_with_padding(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    padding = _padding({"n1": 100, "n2": 100}, {"e1": 100, "e2": 100})
    seed_node_idxs = np.array([0, 1], dtype=np.int64)
    sampler = self._create_sampler(graph, schema, seed_nodeset="n1")

    padded_sampler = sampler.with_padding(padding)
    self.assertIs(padded_sampler.padding, padding)
    _assert_merged_equal(
        self,
        padded_sampler.sample_merged(seed_node_idxs),
        self._create_sampler(
            graph, schema, seed_nodeset="n1", padding=padding
        ).sample_merged(seed_node_idxs),
    )

    # The original sampler is not padded.
    self.assertIsNone(sampler.padding)
    merged, offsets = sampler.sample_merged(seed_node_idxs)
    self.assertEqual(merged.node_sets["n1"].num_nodes, offsets["n1"][-1])

  def test_set_return_options_after_sample_merged(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    sampler = self._create_sampler(graph, schema, seed_nodeset="n1")
    merged, _ = sampler.sample_merged([0])
    self.assertEqual(set(merged.node_sets["n1"].features), {"f1", "f2"})

    sampler.set_return_options(return_features=False, return_node_idxs=True)
    merged, _ = sampler.sample_merged([0])
    self.assertEqual(set(merged.node_sets["n1"].features), {"#idx"})

  def test_feature_with_missing_values_raises(self):
    graph = gen_test_graph.generate_in_memory_graph()
    schema = gen_test_graph.generate_schema()
    # "n1" has 2 nodes, but "f2" only has one value.
    graph.node_sets["n1"].features["f2"] = np.array([[0.0, 1.0]], np.float32)
    sampler = self._create_sampler(graph, schema, seed_nodeset="n1")
    with self.assertRaisesRegex(ValueError, "out of the bounds"):
      sampler.sample_merged([0, 1])

  @parameterized.product(
      return_features=[False, True],
      return_edge_idxs=[False, True],
      use_padding=[False, True],
  )
  def test_edge_features_separate_and_merged(
      self,
      return_features: bool,
      return_edge_idxs: bool,
      use_padding: bool,
  ):
    graph = gen_test_graph.generate_in_memory_graph(
        edge_features=True, variable_length=False
    )
    schema = gen_test_graph.generate_schema(
        edge_features=True, variable_length=False
    )
    # Add an object-dtype (variable-length) edge feature to exercise the Python
    # fallback gathering path in sample_merged as well.
    graph.edge_sets["e1"].features["tags"] = np.array(
        [np.array([10, 20]), np.array([30])], dtype=object
    )
    schema.edge_sets["e1"].features["tags"] = schema_lib.FeatureSchema(
        format=schema_lib.FeatureFormat.INTEGER_64, shape=(None,)
    )
    padding = (
        _padding({"n1": 20, "n2": 20}, {"e1": 20, "e2": 20})
        if use_padding
        else None
    )
    sampler_separate = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, hop_width=10, reverse=True
        ),
        schema,
        batch_size=2,
        return_features=return_features,
        return_node_idxs=True,
        return_edge_idxs=return_edge_idxs,
        seed=7,
    )
    sampler_merged = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=2, hop_width=10, reverse=True
        ),
        schema,
        batch_size=2,
        return_features=return_features,
        return_node_idxs=True,
        return_edge_idxs=return_edge_idxs,
        padding=padding,
        seed=7,
    )
    out_schema = sampler_separate.output_schema()
    expected_e1_keys = (
        {"weight", "kind", "tags"} if return_features else set()
    ) | ({"#idx"} if return_edge_idxs else set())
    self.assertEqual(set(out_schema.edge_sets["e1"].features), expected_e1_keys)

    seeds = [0, 1]
    samples = sampler_separate.sample(seeds)
    for sample in samples:
      self.assertEqual(
          set(sample.edge_sets["e1"].features), expected_e1_keys
      )
      if return_features:
        # Check exact values against the input graph using sampled endpoints.
        node_n1 = sample.node_sets["n1"].features["#idx"]
        for i in range(sample.edge_sets["e1"].num_edges()):
          src = node_n1[sample.edge_sets["e1"].adjacency[0, i]]
          trg = node_n1[sample.edge_sets["e1"].adjacency[1, i]]
          # Input graph e1 edges: 0: (0->0, w=0.5, k=3), 1: (0->1, w=1.5, k=7).
          expected_idx = 0 if (src, trg) == (0, 0) else 1
          self.assertAlmostEqual(
              float(sample.edge_sets["e1"].features["weight"][i]),
              float(graph.edge_sets["e1"].features["weight"][expected_idx]),
          )
          self.assertEqual(
              int(sample.edge_sets["e1"].features["kind"][i]),
              int(graph.edge_sets["e1"].features["kind"][expected_idx]),
          )
          if return_edge_idxs:
            self.assertEqual(
                int(sample.edge_sets["e1"].features["#idx"][i]), expected_idx
            )

    merger = merge_lib.GraphMerger(out_schema, padding=padding)
    expected_merged = merger(samples)
    actual_merged = sampler_merged.sample_merged(seeds)
    _assert_merged_equal(self, actual_merged, expected_merged)

  def test_parallel_edges_keep_smallest_edge_index_feature(self):
    graph = InMemoryGraph(
        node_sets={"n": InMemoryNodeSet(num_nodes=2, features={})},
        edge_sets={
            "e": InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64),
                features={"w": np.array([10.0, 20.0, 30.0], dtype=np.float32)},
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e": schema_lib.EdgeSchema(
                source="n",
                target="n",
                features={"w": schema_util.float32_numerical(shape=())},
            )
        },
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n", num_hops=1, hop_width=10, reverse=False
        ),
        schema,
        batch_size=1,
        return_features=True,
        return_edge_idxs=True,
        debug_sampling=True,
    )
    sample = sampler.sample(0)
    self.assertEqual(sample.edge_sets["e"].num_edges(), 1)
    np.testing.assert_array_equal(sample.edge_sets["e"].features["#idx"], [0])
    np.testing.assert_array_equal(
        sample.edge_sets["e"].features["w"], np.array([10.0], dtype=np.float32)
    )

  def test_set_return_options_without_indexed_edges_raises(self):
    graph = gen_test_graph.generate_in_memory_graph(edge_features=True)
    schema = gen_test_graph.generate_schema(edge_features=True)
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(seed_nodeset="n1", num_hops=1),
        schema,
        batch_size=1,
        return_features=False,
        return_edge_idxs=False,
    )
    with self.assertRaisesRegex(ValueError, "were not indexed"):
      sampler.set_return_options(
          return_features=False, return_node_idxs=True, return_edge_idxs=True
      )
    with self.assertRaisesRegex(ValueError, "were not indexed"):
      sampler.set_return_options(
          return_features=True, return_node_idxs=False, return_edge_idxs=False
      )

  def test_subgraph_multisubgraph_and_padded_edge_features(self):
    graph = InMemoryGraph(
        node_sets={
            "n1": InMemoryNodeSet(
                num_nodes=3,
                features={"f": np.array([10, 20, 30], dtype=np.int64)},
            ),
        },
        edge_sets={
            "e1": InMemoryEdgeSet(
                adjacency=np.array([[0, 1], [1, 2]], dtype=np.int64),
                features={
                    "weight": np.array([1.5, 2.5], dtype=np.float32),
                    "tag": np.array([b"ab", b"cde"]),
                    "flag": np.array([True, False], dtype=np.bool_),
                },
            ),
            "e_empty": InMemoryEdgeSet(
                adjacency=np.zeros((2, 0), dtype=np.int64),
                features={"weight": np.zeros((0,), dtype=np.float32)},
            ),
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={"f": schema_util.int64_numerical(shape=())}
            )
        },
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "weight": schema_util.float32_numerical(shape=()),
                    "tag": schema_util.bytes_categorical(shape=()),
                    "flag": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.BOOL,
                        semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                        shape=(),
                    ),
                },
            ),
            "e_empty": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={"weight": schema_util.float32_numerical(shape=())},
            ),
        },
    )
    plan = config_lib.SimpleSamplingConfig(
        seed_nodeset="n1", num_hops=1, hop_width=10, reverse=False
    )
    padding = padding_lib.Padding(
        node_sets={"n1": padding_lib.NodeSetPadding(num_nodes=5)},
        edge_sets={
            "e1": padding_lib.EdgeSetPadding(num_edges=4),
            "e_empty": padding_lib.EdgeSetPadding(num_edges=2),
        },
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        plan,
        schema,
        batch_size=2,
        return_features=True,
        return_edge_idxs=True,
        debug_sampling=True,
        padding=padding,
    )
    # output_schema reflects edge features and #idx.
    out_schema = sampler.output_schema()
    self.assertEqual(
        set(out_schema.edge_sets["e1"].features),
        {"weight", "tag", "flag", "#idx"},
    )

    # subgraph and multisubgraph populate edge features.
    sub = sampler.subgraph([0, 1])
    np.testing.assert_array_equal(
        sub.edge_sets["e1"].features["weight"],
        np.array([1.5, 2.5], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        sub.edge_sets["e1"].features["tag"], np.array([b"ab", b"cde"])
    )
    self.assertEqual(sub.edge_sets["e_empty"].features["weight"].shape, (0,))

    multi = sampler.multisubgraph([0, 1])
    np.testing.assert_array_equal(
        multi[0].edge_sets["e1"].features["weight"],
        np.array([1.5], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        multi[1].edge_sets["e1"].features["weight"],
        np.array([2.5], dtype=np.float32),
    )

    # sample_merged with padding fills bytes/bool/float sentinels cleanly.
    merged, _ = sampler.sample_merged([0, 1])
    np.testing.assert_array_equal(
        merged.edge_sets["e1"].features["weight"],
        np.array([1.5, 2.5, 0.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        merged.edge_sets["e1"].features["tag"],
        np.array([b"ab", b"cde", b"", b""]),
    )
    np.testing.assert_array_equal(
        merged.edge_sets["e1"].features["flag"],
        np.array([True, False, False, False], dtype=np.bool_),
    )
    np.testing.assert_array_equal(
        merged.edge_sets["e_empty"].features["weight"],
        np.array([0.0, 0.0], dtype=np.float32),
    )

    # set_return_options with a frozenset keeps #idx only on selected edge sets.
    sampler.set_return_options(
        return_features=False,
        return_node_idxs=False,
        return_edge_idxs=frozenset(["e1"]),
    )
    self.assertEqual(set(sampler.output_schema().edge_sets["e1"].features), {"#idx"})
    self.assertEqual(sampler.output_schema().edge_sets["e_empty"].features, {})
    subset_merged, _ = sampler.sample_merged([0, 1])
    self.assertEqual(set(subset_merged.edge_sets["e1"].features), {"#idx"})
    self.assertEqual(subset_merged.edge_sets["e_empty"].features, {})

  def test_masked_edges_overflow_and_temporal_merged_edge_features(self):
    graph = InMemoryGraph(
        node_sets={"n1": InMemoryNodeSet(num_nodes=4, features={})},
        edge_sets={
            "e1": InMemoryEdgeSet(
                adjacency=np.array([[0, 0, 0], [1, 2, 3]], dtype=np.int64),
                features={
                    "weight": np.array([10.0, 20.0, 30.0], dtype=np.float32),
                    "ts": np.array([100, 200, 300], dtype=np.int64),
                },
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={
                    "weight": schema_util.float32_numerical(shape=()),
                    "ts": schema_util.creation_time(is_timeseries=False),
                },
            )
        },
    )
    # Masking edge 1 drops weight=20.0.
    masked_sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=10, reverse=False
        ),
        schema,
        batch_size=1,
        edgeset_to_mask="e1",
        debug_sampling=True,
    )
    masked_sample = masked_sampler.sample(0, masked_edge_idxs=1)
    np.testing.assert_array_equal(
        masked_sample.edge_sets["e1"].features["weight"],
        np.array([10.0, 30.0], dtype=np.float32),
    )

    # Temporal sample_merged with tight padding triggers overflow sub-batching.
    temporal_sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=1,
            hop_width=10,
            reverse=False,
            temporal_sampling=True,
        ),
        schema,
        batch_size=2,
        debug_sampling=True,
        padding=padding_lib.Padding(
            node_sets={"n1": padding_lib.NodeSetPadding(num_nodes=5)},
            edge_sets={"e1": padding_lib.EdgeSetPadding(num_edges=3)},
        ),
    )
    sub_batches = temporal_sampler.sample_merged_sub_batches(
        [0, 0],
        seed_timestamps=[250, 350],
        split_overflow_padding_error=True,
    )
    self.assertLen(sub_batches, 2)
    np.testing.assert_array_equal(
        sub_batches[0][0].edge_sets["e1"].features["weight"],
        np.array([10.0, 20.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        sub_batches[1][0].edge_sets["e1"].features["weight"],
        np.array([10.0, 20.0, 30.0], dtype=np.float32),
    )

  def test_oob_edge_feature_length_and_missing_edge_idx_raise(self):
    graph = InMemoryGraph(
        node_sets={"n1": InMemoryNodeSet(num_nodes=3, features={})},
        edge_sets={
            "e1": InMemoryEdgeSet(
                adjacency=np.array([[0, 0], [1, 2]], dtype=np.int64),
                # Too short: only 1 value for 2 edges.
                features={"weight": np.array([1.0], dtype=np.float32)},
            )
        },
    )
    schema = schema_lib.GraphSchema(
        node_sets={"n1": schema_lib.NodeSchema(features={})},
        edge_sets={
            "e1": schema_lib.EdgeSchema(
                source="n1",
                target="n1",
                features={"weight": schema_util.float32_numerical(shape=())},
            )
        },
    )
    sampler = in_memory_sampler_lib.create_sampler(
        graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1", num_hops=1, hop_width=10, reverse=False
        ),
        schema,
        batch_size=1,
        debug_sampling=True,
    )
    with self.assertRaisesRegex(ValueError, "out of the bounds"):
      sampler.sample_merged([0])

    # add_features_to_samples raises loudly when #idx is absent but needed.
    sample_without_idx = InMemoryGraph(
        node_sets={"n1": InMemoryNodeSet(num_nodes=1, features={"#idx": np.array([0])})},
        edge_sets={"e1": InMemoryEdgeSet(adjacency=np.array([[0], [0]]), features={})},
    )
    with self.assertRaisesRegex(ValueError, "missing '#idx'"):
      in_memory_sampler_lib.add_features_to_samples(
          graph,
          [sample_without_idx],
          return_features=True,
          return_node_idxs=False,
          return_edge_idxs=False,
          schema=schema,
      )


class CcGatherSourceTest(parameterized.TestCase):

  @parameterized.parameters(
      (np.array([1, 2], np.int32),),
      (np.array([[1.0, 2.0]], np.float16),),
      (np.array([True, False]),),
      (np.array([1, 2], np.uint64),),
  )
  def test_numerical(self, src: np.ndarray):
    self.assertIs(in_memory_sampler_lib._cc_gather_source(src), src)  # pylint: disable=protected-access

  @parameterized.parameters(
      (np.array([b"a", b"bcd"]), (2, 3)),
      (np.array([[b"a"], [b"bc"]]), (2, 2)),
      (np.array(["a", "bc"]), (2, 8)),
  )
  def test_bytes_and_strings(self, src: np.ndarray, expected_shape):
    result = in_memory_sampler_lib._cc_gather_source(src)  # pylint: disable=protected-access
    assert result is not None
    self.assertEqual(result.dtype, np.uint8)
    self.assertEqual(result.shape, expected_shape)
    self.assertTrue(np.shares_memory(result, src))
    np.testing.assert_array_equal(result.view(src.dtype).reshape(src.shape), src)

  @parameterized.named_parameters(
      ("object", np.array([np.array([1]), np.array([1, 2])], np.object_)),
      ("non_contiguous", np.arange(12).reshape(3, 4)[:, ::2]),
      ("scalar", np.array(1)),
      ("empty_rows", np.zeros((3, 0), np.float32)),
      ("complex", np.array([1j])),
      ("list", [1, 2]),
  )
  def test_unsupported(self, src):
    self.assertIsNone(in_memory_sampler_lib._cc_gather_source(src))  # pylint: disable=protected-access


class InMemorySamplerDiamon(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.schema = schema_lib.GraphSchema(
        node_sets={
            "n1": schema_lib.NodeSchema(
                features={
                    "f1": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.INTEGER_64
                    )
                }
            ),
        },
        edge_sets={
            "e11": schema_lib.EdgeSchema(source="n1", target="n1"),
        },
    )
    # Create a diamon followed by 3 nodes.
    cls.graph = in_memory_graph_lib.InMemoryGraph(
        node_sets={
            "n1": in_memory_graph_lib.InMemoryNodeSet(
                features={"f1": np.array([10, 11, 12, 13, 14, 15, 16])},
                num_nodes=7,
            ),
        },
        edge_sets={
            "e11": in_memory_graph_lib.InMemoryEdgeSet(
                adjacency=np.array(
                    [[0, 0, 1, 2, 3, 3, 3], [1, 2, 3, 3, 4, 5, 6]]
                )
            ),
        },
    )

  @parameterized.parameters(True, False)
  def test_multi_visit(self, multi_visit: bool):
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=5,
            hop_width=2,
            reverse=False,
            multi_visit=multi_visit,
        ),
        self.schema,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=True,
        return_node_idxs=False,
        batch_size=5,
        seed=0,
    )
    sample = sampler.sample(0)
    self.assertIsNotNone(sample)
    if multi_visit:
      self.assertEqual(sample.node_sets["n1"].num_nodes, 7)
    else:
      self.assertEqual(sample.node_sets["n1"].num_nodes, 6)

  def test_order_independent_with_large_hop_width(self):
    # With a large `hop_width`, all the neighbors are selected without using the
    # random generator (no `debug_sampling`). The results do not depend on the
    # order of the seeds, on the sampler seed, or on the previous calls.
    def create_sampler(seed: int):
      plan = config_lib.simple_sampling_config_to_sampling_plan(
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1", num_hops=4, hop_width=100, reverse=True
          ),
          self.schema,
      )
      return in_memory_sampler_lib.create_sampler(
          self.graph,
          plan,
          self.schema,
          return_features=False,
          return_node_idxs=True,
          batch_size=5,
          seed=seed,
      )

    def original_edges(graph: in_memory_graph_lib.InMemoryGraph):
      idxs = graph.node_sets["n1"].features["#idx"]
      return {
          (int(idxs[src]), int(idxs[trg]))
          for src, trg in graph.edge_sets["e11"].adjacency.T
      }

    sampler = create_sampler(seed=1)
    other_sampler = create_sampler(seed=2)

    # `multisubgraph`: Same graphs, in the order of the seeds.
    subgraphs_16 = sampler.multisubgraph([1, 6])
    subgraphs_61 = sampler.multisubgraph([6, 1])
    test_util.assert_are_equal(self, subgraphs_61, subgraphs_16[::-1])
    test_util.assert_are_equal(
        self, other_sampler.multisubgraph([1, 6]), subgraphs_16
    )

    # `subgraph`: Same nodes and edges. Only the node order changes.
    subgraph_16 = sampler.subgraph([1, 6])
    subgraph_61 = sampler.subgraph([6, 1])
    self.assertCountEqual(
        subgraph_16.node_sets["n1"].features["#idx"],
        subgraph_61.node_sets["n1"].features["#idx"],
    )
    self.assertEqual(original_edges(subgraph_16), original_edges(subgraph_61))
    self.assertNotEmpty(original_edges(subgraph_16))
    test_util.assert_are_equal(self, other_sampler.subgraph([1, 6]), subgraph_16)

  def test_all_methods_equal_with_large_hop_width(self):
    # Node 3 is reached twice at the same step (from nodes 1 and 2), so
    # `multi_visit=True` expands it twice. With all the neighbors selected
    # (`debug_sampling` and a large `hop_width`), the second expansion adds
    # nothing, and all the methods return the same graph.
    def create_sampler(multi_visit: bool):
      plan = config_lib.simple_sampling_config_to_sampling_plan(
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              num_hops=4,
              hop_width=100,
              reverse=True,
              multi_visit=multi_visit,
          ),
          self.schema,
      )
      return in_memory_sampler_lib.create_sampler(
          self.graph,
          plan,
          self.schema,
          return_features=False,
          return_node_idxs=True,
          batch_size=5,
          debug_sampling=True,
      )

    sampler_multi_visit = create_sampler(multi_visit=True)
    sampler = create_sampler(multi_visit=False)
    for seed_node_idx in range(7):
      expected = sampler_multi_visit.sample(seed_node_idx)
      test_util.assert_are_equal(self, sampler.sample(seed_node_idx), expected)
      test_util.assert_are_equal(
          self, sampler.multisubgraph([seed_node_idx])[0], expected
      )
      test_util.assert_are_equal(
          self, sampler.subgraph([seed_node_idx]), expected
      )

  @parameterized.parameters(True, False)
  def test_no_duplicate_edges(self, multi_visit: bool):
    # With `reverse=True`, each edge is reached from both of its nodes.
    plan = config_lib.simple_sampling_config_to_sampling_plan(
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n1",
            num_hops=3,
            hop_width=10,
            reverse=True,
            multi_visit=multi_visit,
        ),
        self.schema,
    )
    sampler = in_memory_sampler_lib.create_sampler(
        self.graph,
        plan,
        self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=5,
        seed=0,
    )
    for sample in sampler.sample(np.arange(7, dtype=np.int64)):
      edges = [tuple(e) for e in sample.edge_sets["e11"].adjacency.T]
      self.assertNotEmpty(edges)
      self.assertEqual(edges, sorted(set(edges)))

  @parameterized.parameters(1, 2, 4)
  def test_multisubgraph_equals_sample_without_multi_visit(self, num_hops):
    def create_sampler():
      plan = config_lib.simple_sampling_config_to_sampling_plan(
          config_lib.SimpleSamplingConfig(
              seed_nodeset="n1",
              num_hops=num_hops,
              hop_width=2,
              reverse=True,
              multi_visit=False,
          ),
          self.schema,
      )
      return in_memory_sampler_lib.create_sampler(
          self.graph,
          plan,
          self.schema,
          return_features=False,
          return_node_idxs=True,
          batch_size=5,
          seed=1234,
      )

    seed_node_idxs = [0, 1, 3, 3, 6]
    test_util.assert_are_equal(
        self,
        create_sampler().multisubgraph(seed_node_idxs),
        create_sampler().sample(np.array(seed_node_idxs, dtype=np.int64)),
    )


class RandomSeedsTest(parameterized.TestCase):
  """Tests the samples generated with user-provided random seeds."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.schema = schema_lib.GraphSchema(
        node_sets={"n": schema_lib.NodeSchema()},
        edge_sets={"e": schema_lib.EdgeSchema(source="n", target="n")},
    )
    # A random graph where the nodes have more neighbors than `hop_width`.
    cls.graph = InMemoryGraph(
        node_sets={"n": InMemoryNodeSet(num_nodes=50, features={})},
        edge_sets={
            "e": InMemoryEdgeSet(
                adjacency=np.random.default_rng(0).integers(0, 50, (2, 400))
            )
        },
    )

  def _create_sampler(self, seed: int) -> in_memory_sampler_lib.Sampler:
    return in_memory_sampler_lib.create_sampler(
        self.graph,
        config_lib.SimpleSamplingConfig(
            seed_nodeset="n", num_hops=3, hop_width=2, reverse=True
        ),
        self.schema,
        return_features=False,
        return_node_idxs=True,
        batch_size=4,
        seed=seed,
    )

  def _same_graphs(
      self,
      a: list[in_memory_graph_lib.InMemoryGraph],
      b: list[in_memory_graph_lib.InMemoryGraph],
  ) -> bool:
    """Tests if two lists of graphs have the same nodes and edges."""
    return len(a) == len(b) and all(
        np.array_equal(
            x.node_sets["n"].features["#idx"], y.node_sets["n"].features["#idx"]
        )
        and np.array_equal(
            x.edge_sets["e"].adjacency, y.edge_sets["e"].adjacency
        )
        for x, y in zip(a, b)
    )

  @parameterized.parameters(False, True)
  def test_order_invariant(self, use_multisubgraph: bool):
    def call(sampler, seed_node_idxs, random_seeds=None):
      method = sampler.multisubgraph if use_multisubgraph else sampler.sample
      return method(seed_node_idxs, random_seeds=random_seeds)

    # Different sampler seeds, permuted seed nodes.
    graphs = call(self._create_sampler(1), [3, 7, 11], [10, 20, 30])
    permuted = call(self._create_sampler(2), [11, 3, 7], [30, 10, 20])
    self.assertTrue(
        self._same_graphs(permuted, [graphs[2], graphs[0], graphs[1]])
    )
    # Without random seeds, the graphs depend on the position of the seeds.
    graphs = call(self._create_sampler(1), [3, 7, 11])
    permuted = call(self._create_sampler(1), [11, 3, 7])
    self.assertFalse(
        self._same_graphs(permuted, [graphs[2], graphs[0], graphs[1]])
    )

  def test_repeated_calls(self):
    sampler = self._create_sampler(1)
    first = sampler.sample([5], random_seeds=[1])
    self.assertTrue(
        self._same_graphs(sampler.sample([5], random_seeds=[1]), first)
    )
    self.assertFalse(
        self._same_graphs(sampler.sample([5], random_seeds=[2]), first)
    )
    # A repeated seed node with the same random seed gives the same graph.
    twice = sampler.sample([5, 5], random_seeds=[1, 1])
    self.assertTrue(self._same_graphs(twice, first + first))

  def test_does_not_consume_sampler_rng(self):
    reference = self._create_sampler(1)
    expected = reference.sample([1, 2]) + reference.sample([3, 4])
    sampler = self._create_sampler(1)
    actual = sampler.sample([1, 2])
    sampler.sample([5, 6], random_seeds=[7, 8])
    sampler.multisubgraph([5, 6], random_seeds=[7, 8])
    sampler.subgraph([5, 6], random_seed=7)
    actual += sampler.sample([3, 4])
    self.assertTrue(self._same_graphs(actual, expected))

  @parameterized.parameters(False, True)
  def test_merged(self, subgraph: bool):
    seed_node_idxs = [3, 7, 11]
    random_seeds = [10, 20, 30]
    reference = self._create_sampler(1)
    if subgraph:
      graphs = reference.multisubgraph(seed_node_idxs, random_seeds)
      actual = self._create_sampler(2).multisubgraph_merged(
          seed_node_idxs, random_seeds
      )
    else:
      graphs = reference.sample(seed_node_idxs, random_seeds=random_seeds)
      actual = self._create_sampler(2).sample_merged(
          seed_node_idxs, random_seeds=random_seeds
      )
    expected = merge_lib.GraphMerger(
        _sampler_output_schema(
            self.schema, return_features=False, return_node_idxs=True
        )
    )(graphs)
    _assert_merged_equal(self, actual, expected)

  def test_subgraph(self):
    graph = self._create_sampler(1).subgraph([3, 7], random_seed=10)
    test_util.assert_are_equal(
        self, self._create_sampler(2).subgraph([3, 7], random_seed=10), graph
    )

  def test_validation(self):
    sampler = self._create_sampler(1)
    with self.assertRaisesRegex(ValueError, "same length"):
      sampler.sample([1, 2], random_seeds=[1])
    with self.assertRaisesRegex(ValueError, "non-negative"):
      sampler.multisubgraph([1], random_seeds=[-1])
    with self.assertRaisesRegex(ValueError, "integer"):
      sampler.sample([1], random_seeds=np.array([1.5]))
    with self.assertRaisesRegex(ValueError, "non-negative"):
      sampler.subgraph([1], random_seed=-1)
    # The full uint64 range is accepted.
    self.assertLen(sampler.sample([1], random_seeds=[2**64 - 1]), 1)


if __name__ == "__main__":
  absltest.main()

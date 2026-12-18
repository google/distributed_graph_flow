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

from collections.abc import Iterator
import math
from dgf.src.data import in_memory_graph as in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import config as sampling_config_lib

# TODO(gbm): Implement Beam version.


def _padded_size(
    max_size: int,
    relative_margin: float,
    absolute_margin: int,
    size_multiple: int,
) -> int:
  """Computes the padded size with margins, rounded up to `size_multiple`."""
  if size_multiple <= 0:
    raise ValueError(f"size_multiple must be >= 1, got {size_multiple}")
  size = math.ceil(max_size * (1.0 + relative_margin)) + absolute_margin
  return max(
      size_multiple,
      ((size + size_multiple - 1) // size_multiple) * size_multiple,
  )


def _feature_padding_from_schema(
    features_schema: schema_lib.FeatureSetSchema,
    max_timeseries_len: int | None = None,
) -> dict[str, padding_lib.FeaturePadding]:
  """Creates feature padding for timeseries features from a feature schema."""
  features = {}
  if max_timeseries_len is not None:
    for feat_name, feat_schema in features_schema.items():
      if feat_schema.is_timeseries:
        features[feat_name] = padding_lib.FeaturePadding(
            max_timeseries_len=max_timeseries_len
        )
  return features


def padding_from_graph_generator(
    schema: schema_lib.GraphSchema,
    graphs: Iterator[in_memory_graph_lib.InMemoryGraph],
    relative_margin: float = 0.1,
    absolute_margin: int = 64,
    max_timeseries_len: int | None = None,
    size_multiple: int = 128,
) -> padding_lib.Padding:
  """Creates a padding configuration from a set of in-memory graphs.

  Usage example:

  ```python
  # Determine the padding
  graphs = iter(...) # Or, you can use the sampler
  schema = ...
  padding = padding_from_graph_generator(schema, graphs)

  # Later, the padding can be used to merge graphs
  merged_graph_samples, nodeset_offsets = dgf.transform.GraphMerger(
      schema,
      padding=padding,
  )([<some graph samples>])
  ```

  The padding size is:
    ceil(<maximum observed value> * (1 + relative_margin)) + absolute_margin
  rounded up to a multiple of `size_multiple`.

  The margins and rounding serve three purposes:
  - JAX requires fixed size arrays. Graphs larger than the padding (e.g.,
    samples not observed by this function) cannot be merged.
  - The padding edges are spread over the padding nodes (a.k.a. sentinel
    nodes). Merging requires at least one padding node, and many padding
    nodes make message passing faster on GPU (all the padding edges pointing
    to a single node serializes the scatter-adds).
  - Rounding the number of nodes and edges to a multiple of `size_multiple`
    (128 by default) avoids split-K padding copies in GPU matrix
    multiplications during the backward pass.

  Args:
    schema: The graph schema.
    graphs: An iterator over in-memory heterogeneous graphs.
    relative_margin: A relative margin.
    absolute_margin: An absolute margin. Guarantees at least this number of
      padding nodes.
    max_timeseries_len: Optional maximum sequence length for timeseries
      features.
    size_multiple: Positive integer to which the padded node and edge counts are
      rounded up (use 1 to disable rounding).

  Returns:
    Padding configuration compatible with the graphs.
  """

  # Determine the maximum number of edges / nodes.
  max_nodes = {node_set_name: 0 for node_set_name in schema.node_sets}
  max_edges = {edge_set_name: 0 for edge_set_name in schema.edge_sets}

  num_graphs = 0
  for graph in graphs:
    for node_set_name in schema.node_sets:
      node_set = graph.node_sets[node_set_name]
      max_nodes[node_set_name] = max(
          max_nodes[node_set_name], node_set.num_nodes
      )

    for edge_set_name in schema.edge_sets:
      edge_set = graph.edge_sets[edge_set_name]
      # The number of edges is the second dimension of the adjacency matrix.
      num_edges = edge_set.adjacency.shape[1]
      max_edges[edge_set_name] = max(max_edges[edge_set_name], num_edges)
    num_graphs += 1

  if num_graphs == 0:
    raise ValueError("The input 'graphs' iterator was empty.")

  padded_node_sets = {}
  for node_set_name, max_n in max_nodes.items():
    node_set_schema = schema.node_sets[node_set_name]
    padded_node_sets[node_set_name] = padding_lib.NodeSetPadding(
        num_nodes=_padded_size(
            max_n, relative_margin, absolute_margin, size_multiple
        ),
        features=_feature_padding_from_schema(
            node_set_schema.features, max_timeseries_len
        ),
    )

  # Create the padding with a margin.
  padded_edge_sets = {}
  for edge_set_name, max_e in max_edges.items():
    edge_set_schema = schema.edge_sets[edge_set_name]
    padded_edge_sets[edge_set_name] = padding_lib.EdgeSetPadding(
        num_edges=_padded_size(
            max_e, relative_margin, absolute_margin, size_multiple
        ),
        features=_feature_padding_from_schema(
            edge_set_schema.features, max_timeseries_len
        ),
    )

  return padding_lib.Padding(
      node_sets=padded_node_sets, edge_sets=padded_edge_sets
  )


def padding_from_sampling_plan(
    schema: schema_lib.GraphSchema,
    plan: sampling_config_lib.SamplingPlan,
    batch_size: int,
) -> padding_lib.Padding:
  """Creates a padding that fits any batch of graph samples of a sampling plan.

  Compared to padding computed by scanning actual data (as generally done when
  training a model), this method computes the theoretical maximum size and
  therefore produces a larger padding.

  Args:
    schema: The graph schema.
    plan: The sampling plan of the graph samples.
    batch_size: Number of graph samples in a batch.

  Returns:
    Padding configuration compatible with any batch of batch_size graph samples.
  """
  if batch_size < 1:
    raise ValueError(f"batch_size must be >= 1. Got {batch_size}.")
  max_nodes = {nodeset_name: 0 for nodeset_name in schema.node_sets}
  max_edges = {edgeset_name: 0 for edgeset_name in schema.edge_sets}

  def rec_scan(node: sampling_config_lib.PlanNode, num_nodes: int):
    max_nodes[node.nodeset] += num_nodes
    for child in node.children:
      max_edges[child.edgeset] += num_nodes * child.hop_width
      rec_scan(child.node, num_nodes * child.hop_width)

  rec_scan(plan.root, 1)

  return padding_lib.Padding(
      # Merging requires at least one padding node.
      node_sets={
          nodeset_name: padding_lib.NodeSetPadding(
              num_nodes=batch_size * max_nodes[nodeset_name] + 1
          )
          for nodeset_name in schema.node_sets
      },
      edge_sets={
          edgeset_name: padding_lib.EdgeSetPadding(
              num_edges=max(batch_size * max_edges[edgeset_name], 1)
          )
          for edgeset_name in schema.edge_sets
      },
  )


def print_padding(
    padding: padding_lib.Padding,
    return_output: bool = False,
    header: bool = True,
) -> str | None:
  """Generates a human-readable string representation of a graph padding.

  Args:
    padding: The graph padding to print.
    return_output: If true, returns the output text instead of printing it.
    header: If true, print the "Graph Padding" header.

  Returns:
    A string containing the human-readable representation of the padding.
  """
  lines = []

  if header:
    lines.append("Graph Padding:\n")

  # Node Sets
  lines.append("Node Sets:")
  if not padding.node_sets:
    lines.append("  (No node sets)")
  else:
    for node_name in sorted(padding.node_sets.keys()):
      node_padding = padding.node_sets[node_name]
      lines.append(f"  {node_name}: {node_padding.num_nodes} nodes")

  # Edge Sets
  lines.append("\nEdge Sets:")
  if not padding.edge_sets:
    lines.append("  (No edge sets)")
  else:
    for edge_name in sorted(padding.edge_sets.keys()):
      edge_padding = padding.edge_sets[edge_name]
      lines.append(f"  {edge_name}: {edge_padding.num_edges} edges")

  text_content = "\n".join(lines)

  if return_output:
    return text_content
  else:
    print(text_content)
    return None

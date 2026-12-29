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

"""Graphormer-style heterogeneous graph transformer layer for DGF."""

from collections.abc import Mapping
import dataclasses

import dataclasses_json
from dgf.src.data import jax_in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from flax import linen as nn
import jax
import jax.numpy as jnp
import jaxtyping as jt


def _sample_ids(
    graph: jax_in_memory_graph.JaxInMemoryGraph,
    nodeset_names: tuple[str, ...],
    merge_offsets: Mapping[str, jax.Array],
) -> tuple[jt.Int[jt.Array, " N"], int]:
  """Returns the graph sample of each node, and the number of graph samples.

  The nodes of the nodesets are concatenated in the order of nodeset_names. The
  padding nodes get the number of graph samples as graph sample.
  """
  num_offsets = {
      merge_offsets[nodeset_name].shape[0] for nodeset_name in nodeset_names
  }
  if len(num_offsets) != 1:
    raise ValueError(
        "All nodesets in merge_offsets must have the same length, got"
        f" {sorted(num_offsets)}."
    )
  num_samples = num_offsets.pop() - 1

  sample_ids = []
  for nodeset_name in nodeset_names:
    offsets = merge_offsets[nodeset_name]
    node_idxs = jnp.arange(
        graph.node_sets[nodeset_name].num_nodes, dtype=offsets.dtype
    )
    # searchsorted(offsets[1:], side="right") skips empty samples (repeated
    # offsets) and maps the trailing padding nodes (>= offsets[-1]) to the
    # number of graph samples.
    sample_ids.append(
        jnp.searchsorted(offsets[1:], node_idxs, side="right").astype(jnp.int32)
    )
  return jnp.concatenate(sample_ids), num_samples


def _compute_shortest_path_distances(
    edge_source: jt.Int[jt.Array, " E"],
    edge_target: jt.Int[jt.Array, " E"],
    num_nodes: int,
    max_distance: int,
) -> jt.Int[jt.Array, "N N"]:
  """Computes clipped shortest-path distances in {0, ..., max_distance + 1}.

  Returns the distance from each node to each node, following the directed
  edges from edge_source to edge_target.
  """
  reached = jnp.eye(num_nodes, dtype=jnp.bool_)
  distances = jnp.where(reached, 0, max_distance + 1).astype(jnp.int32)
  frontier = reached
  # Each hop relaxes all the edges for all the start nodes at once, in
  # O(E * N). For graphs with a number of edges proportional to their number of
  # nodes, the cost is O(max_distance * N^2).
  for step in range(1, max_distance + 1):
    # arrivals[i, j] > 0: An edge leads to node j from the frontier of node i.
    arrivals = (
        jnp.zeros((num_nodes, num_nodes), dtype=jnp.uint8)
        .at[:, edge_target]
        .max(frontier.astype(jnp.uint8)[:, edge_source])
    )
    next_reach = (arrivals > 0) & ~reached
    distances = jnp.where(next_reach, step, distances)
    reached = reached | next_reach
    frontier = next_reach
  return distances


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass
class HeterogeneousGraphTransformerConfig(common.ArchitectureProvider):
  """Configuration for HeterogeneousGraphTransformer.

  Graphormer-style heterogeneous all-to-all graph transformer layer with
  shortest-path spatial encoding and directed per-relation attention biases.
  Works on merged batches of graph samples, delimited by merge_offsets.

  Usage example:

  ```python
  config = HeterogeneousGraphTransformerConfig(dims=128, num_heads=4)
  layer = config.make(schema)
  updated_graph = layer(graph, training=True, merge_offsets=merge_offsets)
  ```

  Attributes:
    embedding_feature: Name of the node feature to read and update.
    dims: Width of the node embeddings and attention projections. Must be
      positive and divisible by num_heads.
    num_heads: Number of attention heads.
    dropout_rate: Dropout rate applied after the attention output projection
      and inside the default post block.
    max_spatial_distance: Maximum undirected shortest-path hop distance tracked
      by the Graphormer spatial attention bias. Pairwise distances are bucketed
      into 0 (self), 1..max_spatial_distance, and max_spatial_distance + 1
      (farther or unreachable). Set to None to disable spatial distance bias.
      Computing the distances costs O(max_spatial_distance * num_nodes *
      num_edges) for a graph of num_nodes nodes and num_edges edges.
    use_relation_bias: Whether to add a learned per-head attention bias for
      each directed 1-hop relation (edgeset, direction) in the graph schema.
    post: Optional module applied after attention per nodeset, typically a
      transformer-like residual MLP. If None, uses
      standard.modern_residual_mlp with the dims and dropout_rate of this
      config. Should process each node independently: It is applied on all the
      nodes of a merged batch at once, including the padding nodes, so a module
      mixing nodes (e.g. batch normalization) would leak information between
      graph samples.
  """

  embedding_feature: str = "embedding"
  dims: int = 128
  num_heads: int = 4
  dropout_rate: float = 0.1
  max_spatial_distance: int | None = 5
  use_relation_bias: bool = True
  post: common.GenericLayer | None = layer_registry.field(default=None)

  def __post_init__(self):
    if self.dims <= 0:
      raise ValueError(f"dims must be positive, got {self.dims}.")
    if self.num_heads <= 0:
      raise ValueError(f"num_heads must be positive, got {self.num_heads}.")
    if self.dims % self.num_heads != 0:
      raise ValueError(
          f"dims ({self.dims}) must be divisible by num_heads"
          f" ({self.num_heads})."
      )
    if not 0.0 <= self.dropout_rate < 1.0:
      raise ValueError(
          f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate}."
      )
    if self.max_spatial_distance is not None and self.max_spatial_distance < 1:
      raise ValueError(
          "max_spatial_distance must be None or >= 1, got"
          f" {self.max_spatial_distance}."
      )

  def resolved_post(self) -> common.GenericLayer:
    """Returns post, or its default for the current dims and dropout_rate."""
    # The default is not stored in post: dataclasses.replace would copy a
    # default built for the previous dims and dropout_rate.
    if self.post is not None:
      return self.post
    return standard.modern_residual_mlp(
        dims=self.dims, dropout_rate=self.dropout_rate
    )

  def make(
      self, schema: schema_lib.GraphSchema, name: str | None = None
  ) -> "HeterogeneousGraphTransformer":
    return HeterogeneousGraphTransformer(config=self, schema=schema, name=name)

  def architecture(self) -> str:
    parts = [
        "X = ...",
        "Norm(rms_norm)",
        (
            f"GraphTransformerAttention(heads={self.num_heads},"
            f" dims={self.dims},"
            f" max_spatial_distance={self.max_spatial_distance},"
            f" relation_bias={self.use_relation_bias})"
        ),
    ]
    if self.dropout_rate > 0.0:
      parts.append(f"Dropout({self.dropout_rate})")
    parts.append("Residual(X)")
    parts.append("# Post Attention")
    parts.append(self.resolved_post().architecture())
    return "\n".join(parts)


class HeterogeneousGraphTransformer(nn.Module):
  """A single Graphormer-style heterogeneous all-to-all transformer layer.

  Performs exact all-to-all multi-head self-attention across all nodes within
  each graph sample (across all nodesets in schema), biased by Graphormer
  shortest-path spatial distances and directed per-relation 1-hop biases.

  All nodesets in schema are expected to carry config.embedding_feature of
  width config.dims. Can be freely interleaved with
  HeterogeneousGraphConvolution layers.

  The attention is computed on all the nodes of the graph at once, with a mask
  between the graph samples: Its memory and computation grow with the square of
  the total number of nodes, also on a merged batch of graph samples.

  Usage example:

  ```python
  transformer = HeterogeneousGraphTransformerConfig(
      dims=64, num_heads=4
  ).make(embedded_schema)
  embedded_graph = transformer(
      embedded_graph, training=True, merge_offsets=merge_offsets
  )
  ```

  Attributes:
    config: Configuration for this transformer layer.
    schema: Graph schema defining the participating nodesets and edgesets.
  """

  config: HeterogeneousGraphTransformerConfig
  schema: schema_lib.GraphSchema

  def __post_init__(self):
    if not self.schema.node_sets:
      raise ValueError("schema.node_sets must not be empty.")
    for edgeset_name, edgeset_schema in self.schema.edge_sets.items():
      if edgeset_schema.source not in self.schema.node_sets:
        raise ValueError(
            f"Edgeset {edgeset_name!r} source {edgeset_schema.source!r} is not"
            " in schema.node_sets."
        )
      if edgeset_schema.target not in self.schema.node_sets:
        raise ValueError(
            f"Edgeset {edgeset_name!r} target {edgeset_schema.target!r} is not"
            " in schema.node_sets."
        )
    super().__post_init__()

  @nn.compact
  def __call__(
      self,
      graph: jax_in_memory_graph.JaxInMemoryGraph,
      training: bool,
      merge_offsets: Mapping[str, jax.Array],
  ) -> jax_in_memory_graph.JaxInMemoryGraph:
    """Applies one heterogeneous graph transformer layer.

    Args:
      graph: Input graph whose nodesets carry config.embedding_feature of shape
        [num_nodes, config.dims]. Each edge links two nodes of the same graph
        sample, or two padding nodes, as in the batches of GraphMerger.
      training: Whether the module is executed in training mode (for dropout).
      merge_offsets: Mapping from nodeset name to 1D offset array of shape
        [batch_size + 1] as returned by GraphMerger (with
        sentinel_offset=True). The nodes after the last offset are padding
        nodes. A single graph without padding has the offsets [0, num_nodes]
        for each nodeset.

    Returns:
      Updated graph with transformed config.embedding_feature per nodeset.
    """
    config = self.config
    nodeset_names = tuple(sorted(self.schema.node_sets))
    sample_ids, num_samples = _sample_ids(graph, nodeset_names, merge_offsets)
    is_padding = sample_ids == num_samples
    num_nodes = sample_ids.shape[0]

    # 1. Per-nodeset pre-norm and Q/K/V projections. The nodes of the nodesets
    # are concatenated in the order of nodeset_names.
    node_slices: dict[str, slice] = {}
    clean_inputs: dict[str, jax.Array] = {}
    qkv_by_nodeset: list[jax.Array] = []
    start = 0
    for nodeset_name in nodeset_names:
      nodeset_value = graph.node_sets[nodeset_name]
      if config.embedding_feature not in nodeset_value.features:
        raise ValueError(
            f"Nodeset {nodeset_name!r} is missing feature"
            f" {config.embedding_feature!r}."
        )
      feature_value = nodeset_value.features[config.embedding_feature]
      if feature_value.ndim != 2 or feature_value.shape[-1] != config.dims:
        raise ValueError(
            f"Nodeset {nodeset_name!r} feature {config.embedding_feature!r}"
            f" must have shape [num_nodes, {config.dims}], got"
            f" {feature_value.shape}."
        )
      node_slice = slice(start, start + feature_value.shape[0])
      start = node_slice.stop
      node_slices[nodeset_name] = node_slice
      node_embeddings = jnp.where(
          is_padding[node_slice, None], 0.0, feature_value
      )
      clean_inputs[nodeset_name] = node_embeddings
      normed = nn.RMSNorm(name=f"attention_norm_{nodeset_name}")(
          node_embeddings
      )
      qkv_by_nodeset.append(
          jnp.stack(
              [
                  nn.DenseGeneral(
                      (config.num_heads, config.dims // config.num_heads),
                      name=f"{projection}_proj_{nodeset_name}",
                  )(normed)
                  for projection in ("q", "k", "v")
              ],
              axis=1,
          )
      )
    qkv = jnp.concatenate(qkv_by_nodeset)

    # 2. All-to-all attention within each graph sample. A padding node attends
    # only to itself, so that its softmax stays finite.
    attention_mask = jnp.where(
        is_padding[:, None],
        jnp.eye(num_nodes, dtype=jnp.bool_),
        sample_ids[:, None] == sample_ids[None, :],
    )
    attention_bias = self._attention_bias(graph, node_slices, num_nodes)
    attended = jax.nn.dot_product_attention(
        qkv[None, :, 0],
        qkv[None, :, 1],
        qkv[None, :, 2],
        bias=None if attention_bias is None else attention_bias[None],
        mask=attention_mask[None, None],
    )[0]

    # 3. Per-nodeset output projection, residual, and post block.
    new_node_sets = dict(graph.node_sets)
    for nodeset_name in nodeset_names:
      node_slice = node_slices[nodeset_name]
      attn_out = nn.DenseGeneral(
          features=config.dims,
          axis=(-2, -1),
          name=f"out_proj_{nodeset_name}",
      )(attended[node_slice])
      if config.dropout_rate > 0.0:
        attn_out = nn.Dropout(
            config.dropout_rate,
            deterministic=not training,
            name=f"attention_dropout_{nodeset_name}",
        )(attn_out)
      node_values = clean_inputs[nodeset_name] + attn_out
      node_values = config.resolved_post().make(name=f"post_{nodeset_name}")(
          node_values, training=training
      )
      node_values = jnp.where(is_padding[node_slice, None], 0.0, node_values)
      nodeset_value = graph.node_sets[nodeset_name]
      updated_features = dict(nodeset_value.features)
      updated_features[config.embedding_feature] = node_values
      new_node_sets[nodeset_name] = dataclasses.replace(
          nodeset_value, features=updated_features
      )

    return dataclasses.replace(graph, node_sets=new_node_sets)

  def _attention_bias(
      self,
      graph: jax_in_memory_graph.JaxInMemoryGraph,
      node_slices: Mapping[str, slice],
      num_nodes: int,
  ) -> jt.Float[jt.Array, "H N N"] | None:
    """Computes Graphormer spatial distance and per-relation attention bias."""
    config = self.config
    num_heads = config.num_heads
    max_distance = config.max_spatial_distance
    use_relation_bias = config.use_relation_bias and bool(self.schema.edge_sets)
    if max_distance is None and not use_relation_bias:
      return None

    # The padding edges are not removed: They link two padding nodes, so they
    # do not change the bias between the nodes of a graph sample.
    bias = jnp.zeros((num_heads, num_nodes, num_nodes), dtype=jnp.float32)
    edge_sources: list[jax.Array] = []
    edge_targets: list[jax.Array] = []
    for edgeset_name in sorted(self.schema.edge_sets):
      edgeset_schema = self.schema.edge_sets[edgeset_name]
      adjacency = graph.edge_sets[edgeset_name].adjacency
      edge_source = adjacency[0] + node_slices[edgeset_schema.source].start
      edge_target = adjacency[1] + node_slices[edgeset_schema.target].start
      edge_sources.append(edge_source)
      edge_targets.append(edge_target)

      if use_relation_bias:
        # Forward relation flows source -> target: query is target, key is
        # source.
        fwd_mask = (
            jnp.zeros((num_nodes, num_nodes), dtype=jnp.bool_)
            .at[edge_target, edge_source]
            .set(True)
        )
        fwd_bias = self.param(
            f"rel_bias_{edgeset_name}_fwd",
            nn.initializers.zeros,
            (num_heads,),
            jnp.float32,
        )
        rev_bias = self.param(
            f"rel_bias_{edgeset_name}_rev",
            nn.initializers.zeros,
            (num_heads,),
            jnp.float32,
        )
        bias = (
            bias
            + fwd_mask * fwd_bias[:, None, None]
            + fwd_mask.T * rev_bias[:, None, None]
        )

    if max_distance is not None:
      spd_table = self.param(
          "spatial_distance_bias",
          nn.initializers.zeros,
          (num_heads, max_distance + 2),
          jnp.float32,
      )
      # The distances are undirected: Each edge is followed in both directions.
      no_edges = jnp.zeros((0,), dtype=jnp.int32)
      distances = _compute_shortest_path_distances(
          edge_source=jnp.concatenate([no_edges, *edge_sources, *edge_targets]),
          edge_target=jnp.concatenate([no_edges, *edge_targets, *edge_sources]),
          num_nodes=num_nodes,
          max_distance=max_distance,
      )
      bias = bias + spd_table[:, distances]

    return bias

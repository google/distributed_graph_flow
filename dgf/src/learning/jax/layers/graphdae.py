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

"""Graph denoising auto-encoder layer for self-supervised node embedding.

See GraphDAEConfig for the description of the architecture.

IMPORTANT: The graphs must be padded like GraphMerger does: padding nodes are
only connected to padding nodes.
"""

import collections
import dataclasses
import enum

import dataclasses_json
from dgf.src.analyse import schema as analyse_schema
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import graph_masking
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import message_passing_ops
from dgf.src.learning.jax.layers import ssl_common
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from dgf.src.util import log
from flax import linen as nn
from flax import struct
import jax
import jax.numpy as jnp

EMBEDDING_FEATURE = ssl_common.EMBEDDING_FEATURE
Batch = ssl_common.Batch

# Range of the corruption strength of the partially masked nodes.
_PARTIAL_MASK_RANGE = (0.15, 0.95)
# Weight of the reconstruction of the features of a non-corrupted node.
_CLEAN_NODE_WEIGHT = 0.25
_EPSILON = 1e-3


class _TargetType(enum.Enum):
  """How a feature is reconstructed.

  Attributes:
    NUMERICAL: The values of the feature are reconstructed.
    CATEGORICAL: The one-hot encoding of the feature is reconstructed.
  """

  NUMERICAL = "NUMERICAL"
  CATEGORICAL = "CATEGORICAL"


@dataclasses.dataclass(frozen=True)
class _TargetFeature:
  """A feature reconstructed by the model.

  Attributes:
    name: Name of the feature.
    type: How the feature is reconstructed.
    dims: Number of columns of the feature in the reconstruction target: the
      number of values of a numerical feature, or the number of one-hot
      dimensions of a categorical feature.
  """

  name: str
  type: _TargetType
  dims: int


@dataclasses.dataclass(frozen=True)
class _Relation:
  """Directed edges bringing information from source_nodeset to target_nodeset.

  Attributes:
    source_nodeset: Nodeset of the source nodes.
    target_nodeset: Nodeset of the target nodes.
    source_idxs: Source node of each edge, of shape [E].
    target_idxs: Target node of each edge, of shape [E].
  """

  source_nodeset: str
  target_nodeset: str
  source_idxs: jax.Array
  target_idxs: jax.Array


@dataclasses.dataclass(frozen=True)
class _HopTarget:
  """Unstandardized neighbor reconstruction target at one hop.

  Attributes:
    values: Concatenated neighbor means of the S seed nodes, of shape [S, D].
    block_ids: Standardization block of each of the D columns, see _block_ids.
  """

  values: jax.Array
  block_ids: list[int]


@dataclasses.dataclass(frozen=True)
class _Targets:
  """Standardized reconstruction targets of the S seed nodes.

  Attributes:
    features: Features of the seed nodes, of shape [S, feat_dim], or None if
      the target nodeset has no reconstructible feature.
    neighbor_means: For each reconstructed hop, the standardized neighbor mean
      target of shape [S, neighbor_dim], or None if no feature-bearing nodeset
      is reachable at that exact hop distance.
  """

  features: jax.Array | None
  neighbor_means: list[jax.Array | None]


def _target_features(
    nodeset_schema: schema_lib.NodeSchema, max_categorical_dims: int
) -> list[_TargetFeature]:
  """Lists the features of a nodeset that are reconstructed."""
  features = []
  for feature_name, feature_schema in sorted(nodeset_schema.features.items()):
    if (
        feature_schema.is_timeseries
        or feature_schema.semantic == schema_lib.FeatureSemantic.MASK
    ):
      # Timeseries and mask features are not reconstructed.
      continue
    if feature_schema.semantic == schema_lib.FeatureSemantic.EMBEDDING:
      dims = 1
      for dim in feature_schema.shape or ():
        if dim is None:
          raise ValueError(
              f"Feature {feature_name!r} must have a fixed shape. Got"
              f" {feature_schema.shape}."
          )
        dims *= dim
      features.append(_TargetFeature(feature_name, _TargetType.NUMERICAL, dims))
    elif feature_schema.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
      if feature_schema.num_categorical_values is None:
        raise ValueError(
            f"Categorical feature {feature_name!r} must have"
            " num_categorical_values specified in its schema."
        )
      features.append(
          _TargetFeature(
              feature_name,
              _TargetType.CATEGORICAL,
              min(
                  max(feature_schema.num_categorical_values, 1),
                  max_categorical_dims,
              ),
          )
      )
    else:
      raise ValueError(
          f"Feature {feature_name!r} of semantic {feature_schema.semantic} is"
          " not supported. Expected a normalized EMBEDDING or CATEGORICAL"
          " feature."
      )
  return features


def _has_reachable_neighbor_features(
    schema: schema_lib.GraphSchema,
    target_nodeset: str,
    num_hops: int,
    max_categorical_dims: int,
) -> bool:
  """Tests if any feature-bearing nodeset is reachable in 1..num_hops edges."""
  if num_hops == 0:
    return False
  distances = analyse_schema.nodeset_distances(schema, target_nodeset, num_hops)
  for nodeset_name, distance in distances.items():
    if not _target_features(
        schema.node_sets[nodeset_name], max_categorical_dims
    ):
      continue
    if distance >= 1:
      return True
    # target_nodeset (distance 0) is reachable in 1..num_hops edges if it has
    # a self-edge (1 hop) or any incident edge when num_hops >= 2.
    has_self_edge = any(
        edgeset.source == target_nodeset and edgeset.target == target_nodeset
        for edgeset in schema.edge_sets.values()
    )
    if has_self_edge or (num_hops >= 2 and len(distances) > 1):
      return True
  return False


def _block_ids(features: list[_TargetFeature]) -> list[int]:
  """Assigns a block to each target column.

  Each column of a numerical feature is its own block, and all the one-hot
  columns of a categorical feature form a single block.
  """
  block_ids = []
  num_blocks = 0
  for feature in features:
    if feature.type == _TargetType.NUMERICAL:
      block_ids.extend(range(num_blocks, num_blocks + feature.dims))
      num_blocks += feature.dims
    elif feature.type == _TargetType.CATEGORICAL:
      block_ids.extend([num_blocks] * feature.dims)
      num_blocks += 1
    else:
      raise ValueError(f"Unknown target type: {feature.type}")
  return block_ids


def _feature_matrix(
    nodeset: jax_in_memory_graph_lib.JaxInMemoryNodeSet,
    features: list[_TargetFeature],
) -> jax.Array:
  """Concatenates the reconstructed features of a nodeset as float columns."""
  columns = []
  for feature in features:
    value = nodeset.features[feature.name]
    if feature.type == _TargetType.NUMERICAL:
      columns.append(value.astype(jnp.float32).reshape(value.shape[0], -1))
    elif feature.type == _TargetType.CATEGORICAL:
      # Categorical features with more values than dims are hashed.
      columns.append(
          jax.nn.one_hot(value % feature.dims, feature.dims, dtype=jnp.float32)
      )
    else:
      raise ValueError(f"Unknown target type: {feature.type}")
  return jnp.concatenate(columns, axis=1)


def _standardize(
    x: jax.Array, weights: jax.Array, block_ids: list[int]
) -> jax.Array:
  """Centers the columns and scales each block of columns to unit variance.

  Args:
    x: Matrix of shape [N, D].
    weights: Weights of shape [N] of the rows used to compute the statistics.
    block_ids: Block of each of the D columns, see _block_ids.

  Returns:
    The standardized matrix of shape [N, D]. Zero if all the weights are zero.
  """
  total_weight = weights.sum()
  normalized_weights = weights[:, None] / jnp.maximum(total_weight, 1.0)
  centered = x - (x * normalized_weights).sum(axis=0, keepdims=True)
  column_variance = (centered**2 * normalized_weights).sum(axis=0)
  column_block_ids = jnp.asarray(block_ids, dtype=jnp.int32)
  block_variance = jax.ops.segment_sum(
      column_variance, column_block_ids, num_segments=max(block_ids) + 1
  )
  standardized = centered * jax.lax.rsqrt(
      block_variance[column_block_ids] + _EPSILON**2
  )
  return jnp.where(total_weight > 0.0, standardized, 0.0)


def _neighbor_mean(
    values: jax.Array,
    source_idxs: jax.Array,
    target_idxs: jax.Array,
    num_targets: int,
) -> jax.Array:
  """Averages the values of the neighbors of each target node, 0 if none."""
  degree = message_passing_ops.node_degrees(
      target_idxs, num_targets, values.dtype
  )
  total = jax.ops.segment_sum(
      values[source_idxs], target_idxs, num_segments=num_targets
  )
  return total / jnp.maximum(degree, 1.0)


def _all_relations(
    graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
    schema: schema_lib.GraphSchema,
) -> list[_Relation]:
  """Lists all directed edge relations in the graph, treating edges as undirected.

  Self-edgesets produce one undirected relation with edges in both directions.
  Heterogeneous edgesets produce two directed relations, one in each direction.

  Args:
    graph: The padded graph.
    schema: The schema of graph.

  Returns:
    The list of directed relations in deterministic edgeset order.
  """
  relations = []
  for edgeset_name, edgeset_schema in sorted(schema.edge_sets.items()):
    adjacency = graph.edge_sets[edgeset_name].adjacency
    if edgeset_schema.source == edgeset_schema.target:
      relations.append(
          _Relation(
              source_nodeset=edgeset_schema.source,
              target_nodeset=edgeset_schema.target,
              source_idxs=jnp.concatenate([adjacency[0], adjacency[1]]),
              target_idxs=jnp.concatenate([adjacency[1], adjacency[0]]),
          )
      )
    else:
      relations.append(
          _Relation(
              source_nodeset=edgeset_schema.source,
              target_nodeset=edgeset_schema.target,
              source_idxs=adjacency[0],
              target_idxs=adjacency[1],
          )
      )
      relations.append(
          _Relation(
              source_nodeset=edgeset_schema.target,
              target_nodeset=edgeset_schema.source,
              source_idxs=adjacency[1],
              target_idxs=adjacency[0],
          )
      )
  return relations


def _reachable_nodes(
    relations: list[_Relation],
    num_nodes: dict[str, int],
    is_seed: jax.Array,
    target_nodeset: str,
    num_hops: int,
) -> dict[str, jax.Array]:
  """Marks the real nodes reachable from seed nodes within num_hops edges.

  Because padding nodes are only connected to padding nodes, padding nodes are
  never marked as reachable.

  Args:
    relations: Directed relations of the graph.
    num_nodes: Number of nodes of each nodeset in the reachable schema.
    is_seed: 1 for seed nodes and 0 elsewhere, of shape [num_target_nodes].
    target_nodeset: Name of the target nodeset.
    num_hops: Maximum number of edges from the seed nodes.

  Returns:
    Mapping from nodeset name to a float32 mask of shape [num_nodes] with 1 for
    reachable nodes and 0 elsewhere.
  """
  reachable = {
      nodeset_name: (
          is_seed if nodeset_name == target_nodeset else jnp.zeros(count)
      )
      for nodeset_name, count in num_nodes.items()
  }
  for _ in range(num_hops):
    next_reachable = dict(reachable)
    for relation in relations:
      if (
          relation.source_nodeset not in reachable
          or relation.target_nodeset not in reachable
      ):
        # Nodesets outside the num_hops schema neighborhood cannot be reached.
        continue
      hits = jax.ops.segment_sum(
          reachable[relation.target_nodeset][relation.target_idxs],
          relation.source_idxs,
          num_segments=num_nodes[relation.source_nodeset],
      )
      next_reachable[relation.source_nodeset] = (
          next_reachable[relation.source_nodeset] + hits
      )
    reachable = {
        nodeset_name: (mask > 0.0).astype(jnp.float32)
        for nodeset_name, mask in next_reachable.items()
    }
  return reachable


def _neighbor_hop_means(
    features: dict[str, jax.Array],
    block_ids: dict[str, list[int]],
    relations: list[_Relation],
    num_nodes: dict[str, int],
    distances: dict[str, int],
    target_nodeset: str,
    seed_idxs: jax.Array,
    num_hops: int,
) -> list[_HopTarget | None]:
  """Computes the k-edge neighbor feature means of the seed nodes for k=1..num_hops.

  Each hop propagates features by one edge across the graph. At intermediate
  hops, messages carrying the same source nodeset into a nodeset are averaged
  across incoming relations. At the target nodeset readout for each hop, each
  (incoming relation, source nodeset) block is concatenated separately.

  Args:
    features: Standardized features of each reachable feature-bearing nodeset.
    block_ids: Standardization block IDs of each nodeset in features.
    relations: All directed edge relations of the graph.
    num_nodes: Number of nodes of each nodeset in distances.
    distances: Shortest edge distance from target_nodeset, up to num_hops.
    target_nodeset: Name of the target nodeset.
    seed_idxs: Indices of the seed nodes in target_nodeset.
    num_hops: Number of hops to compute.

  Returns:
    A list of length num_hops. Entry h-1 is the unstandardized _HopTarget at
    hop h, or None if no feature-bearing nodeset is reachable at h edges.
  """
  if num_hops == 0:
    return []
  state: dict[str, dict[str, jax.Array]] = {
      nodeset_name: {nodeset_name: value}
      for nodeset_name, value in features.items()
  }
  target_relations = [
      relation
      for relation in relations
      if relation.target_nodeset == target_nodeset
  ]
  hop_targets: list[_HopTarget | None] = []
  for hop_idx in range(num_hops):
    target_blocks = []
    target_block_ids = []
    for relation in target_relations:
      source_state = state.get(relation.source_nodeset, {})
      for source_nodeset in sorted(source_state):
        mean = _neighbor_mean(
            source_state[source_nodeset],
            relation.source_idxs,
            relation.target_idxs,
            num_nodes[target_nodeset],
        )
        target_blocks.append(mean[seed_idxs])
        first_block = max(target_block_ids, default=-1) + 1
        target_block_ids.extend(
            first_block + block_id for block_id in block_ids[source_nodeset]
        )
    if target_blocks:
      hop_targets.append(
          _HopTarget(
              values=jnp.concatenate(target_blocks, axis=1),
              block_ids=target_block_ids,
          )
      )
    else:
      # No feature-bearing nodeset is reachable at this exact hop distance.
      hop_targets.append(None)

    remaining_hops = num_hops - 1 - hop_idx
    if remaining_hops == 0:
      break
    grouped: dict[tuple[str, str], list[jax.Array]] = collections.defaultdict(
        list
    )
    for relation in relations:
      if distances.get(relation.target_nodeset, num_hops + 1) > remaining_hops:
        # Nodeset is too far from target_nodeset to contribute to later hops.
        continue
      source_state = state.get(relation.source_nodeset, {})
      for source_nodeset, values in source_state.items():
        grouped[(relation.target_nodeset, source_nodeset)].append(
            _neighbor_mean(
                values,
                relation.source_idxs,
                relation.target_idxs,
                num_nodes[relation.target_nodeset],
            )
        )
    next_state: dict[str, dict[str, jax.Array]] = collections.defaultdict(dict)
    for (dst_nodeset, source_nodeset), arrays in grouped.items():
      if len(arrays) == 1:
        next_state[dst_nodeset][source_nodeset] = arrays[0]
      else:
        next_state[dst_nodeset][source_nodeset] = jnp.mean(
            jnp.stack(arrays), axis=0
        )
    state = next_state
  return hop_targets


def _compute_targets(
    feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
    feature_schema: schema_lib.GraphSchema,
    seed_idxs: jax.Array,
    target_nodeset: str,
    num_hops: int,
    max_categorical_dims: int,
) -> _Targets:
  """Computes the standardized reconstruction targets of the seed nodes.

  Args:
    feature_graph: The graph with the input features.
    feature_schema: The schema of feature_graph.
    seed_idxs: Indices of the seed nodes in the target nodeset.
    target_nodeset: The target nodeset.
    num_hops: Number of hops of neighbors to reconstruct.
    max_categorical_dims: See GraphDAEConfig.max_categorical_target_dims.

  Returns:
    The standardized targets.
  """
  distances = analyse_schema.nodeset_distances(
      feature_schema, target_nodeset, num_hops
  )
  relations = _all_relations(feature_graph, feature_schema)
  num_nodes: dict[str, int] = {}
  for nodeset_name in sorted(distances):
    count = feature_graph.node_sets[nodeset_name].num_nodes
    assert count is not None
    num_nodes[nodeset_name] = count

  is_seed = jnp.zeros(num_nodes[target_nodeset]).at[seed_idxs].set(1.0)
  reachable = _reachable_nodes(
      relations, num_nodes, is_seed, target_nodeset, num_hops
  )

  features = {}
  block_ids = {}
  for nodeset_name in sorted(distances):
    nodeset_features = _target_features(
        feature_schema.node_sets[nodeset_name], max_categorical_dims
    )
    if not nodeset_features:
      # No feature of this nodeset is reconstructed.
      continue
    block_ids[nodeset_name] = _block_ids(nodeset_features)
    weights = (
        is_seed if nodeset_name == target_nodeset else reachable[nodeset_name]
    )
    features[nodeset_name] = _standardize(
        _feature_matrix(
            feature_graph.node_sets[nodeset_name], nodeset_features
        ),
        weights,
        block_ids[nodeset_name],
    )

  seed_weights = jnp.ones(seed_idxs.shape[0])
  raw_hop_targets = _neighbor_hop_means(
      features,
      block_ids,
      relations,
      num_nodes,
      distances,
      target_nodeset,
      seed_idxs,
      num_hops,
  )
  neighbor_means = [
      None
      if hop_target is None
      else _standardize(
          hop_target.values, seed_weights, hop_target.block_ids
      )
      for hop_target in raw_hop_targets
  ]
  return _Targets(
      features=(
          features[target_nodeset][seed_idxs]
          if target_nodeset in features
          else None
      ),
      neighbor_means=neighbor_means,
  )


def _corruption_strength(
    rng: jax.Array, num_nodes: int, clean_rate: float, full_mask_rate: float
) -> jax.Array:
  """Draws how much each node is mixed with the mask token.

  Args:
    rng: Random key.
    num_nodes: Number of nodes.
    clean_rate: Probability of a strength of 0, i.e., the node is not corrupted.
    full_mask_rate: Probability of a strength of 1, i.e., the node is replaced
      by the mask token.

  Returns:
    The strengths in [0, 1], of shape [num_nodes, 1].
  """
  mode_rng, strength_rng = jax.random.split(rng)
  mode = jax.random.uniform(mode_rng, shape=(num_nodes, 1))
  partial_strength = jax.random.uniform(
      strength_rng,
      shape=(num_nodes, 1),
      minval=_PARTIAL_MASK_RANGE[0],
      maxval=_PARTIAL_MASK_RANGE[1],
  )
  return jnp.where(
      mode < clean_rate,
      0.0,
      jnp.where(mode < clean_rate + full_mask_rate, 1.0, partial_strength),
  )


def _per_node_reconstruction_error(
    prediction: jax.Array,
    target: jax.Array,
    row_weights: jax.Array | None = None,
) -> jax.Array:
  """Computes per-node average of squared error and scaled cosine error."""
  squared_error = (prediction - target) ** 2
  if row_weights is not None:
    squared_error = row_weights * squared_error
  return 0.5 * jnp.mean(
      squared_error, axis=-1
  ) + 0.5 * ssl_common.per_node_sce_loss(prediction, target, alpha=2.0)


def _reconstruction_error(
    prediction: jax.Array, target: jax.Array, row_weights: jax.Array
) -> jax.Array:
  """Averages the row-weighted squared error and the scaled cosine error."""
  return jnp.mean(
      _per_node_reconstruction_error(prediction, target, row_weights)
  )


@struct.dataclass(frozen=True)
class GraphDAEOutput:
  """Outputs of the GraphDAE forward pass on the S seed nodes.

  Attributes:
    recon: Reconstructed features of the seed nodes (or of the first
      reconstructed neighbor hop if the target nodeset has no features), of
      shape [S, feat_dim].
    target: Standardized target features matching recon, of shape [S, feat_dim].
    reconstruction_loss: Weighted sum of the reconstruction errors of the
      features of the seed nodes (when present) and of their neighborhood.
    enc_rep: Encoder representations of the seed nodes of shape [S, hidden_dim].
  """

  recon: jax.Array
  target: jax.Array
  reconstruction_loss: jax.Array
  enc_rep: jax.Array


def compute_losses(
    output: GraphDAEOutput, config: "GraphDAEConfig"
) -> ssl_common.Losses:
  """Computes the reconstruction and anti-collapse regularization losses."""
  variance_loss, covariance_loss = ssl_common.vicreg_loss(output.enc_rep)
  return ssl_common.Losses(
      reconstruction=output.reconstruction_loss,
      variance=config.variance_regularization_weight * variance_loss,
      covariance=config.covariance_regularization_weight * covariance_loss,
  )


def compute_metrics(output: GraphDAEOutput) -> ssl_common.Metrics:
  """Computes interpretable reconstruction and rank metrics."""
  return ssl_common.compute_reconstruction_metrics(
      recon=output.recon,
      target=output.target,
      enc_rep=output.enc_rep,
  )


@layer_registry.register
@dataclasses_json.dataclass_json
@dataclasses.dataclass(frozen=True, kw_only=True)
class GraphDAEConfig(common.ArchitectureProvider):
  """Configuration of the GraphDAE layer.

  The layer learns an embedding of the target nodes from which linear models
  recover the input features of the node and of its k-hop neighborhood across
  the full graph (homogeneous, multi-relational, or heterogeneous).

  It takes two views of the same padded graph: the embedded graph, where each
  nodeset has an "embedding" feature of dimension encoder_conv.dims (see
  graphmae.GraphMAEConfig), and the feature graph with the input features.

  Data flow, for the seed nodes of a batch:

    1. Corruption of the embedded graph, in training and in evaluation. The
       embedding x_i of each target node i is mixed with a learned mask token:

         strength_i = 0                        with probability clean_rate
                    = 1                        with probability full_mask_rate
                    = uniform in [0.15, 0.95]  otherwise
         x'_i = (1 - strength_i) * x_i + strength_i * mask_token

       In training, edges of all edgesets are also dropped with probability
       drop_edge_rate.

    2. Encoder: num_encoder_layers layers of encoder_conv followed by norm.

         z = norm(GNN(x'))

       z_i is the embedding of node i. embed computes it without corruption.

    3. Targets, computed on the feature graph. features(n) are the numerical
       values and the one-hot encoding of the categorical features of node n,
       centered and scaled to unit variance (each numerical value on its own,
       each one-hot encoding as a whole). Statistics are computed on the seed
       nodes for the target nodeset, and on the real nodes reachable within
       len(neighbor_hop_weights) edges of the seed nodes for other nodesets.
       Timeseries and mask features are not reconstructed.

         hop_0(i) = features(i)

       For each hop k = 1 .. len(neighbor_hop_weights), features are propagated
       one edge per hop in both directions along every edgeset. At intermediate
       nodes, messages from the same source nodeset are averaged across
       incoming relations. At the target nodeset readout for hop k, the mean
       over each (incoming relation, source nodeset) reachable at k edges is
       concatenated and centered and scaled again on the seed nodes. The mean
       of a node without neighbors along a relation is 0. Hops with no
       reachable feature-bearing nodeset are skipped.

    4. Linear heads and loss, for each seed node i:

         error(a, b) = 0.5 * mean squared error + 0.5 * scaled cosine error
         loss = error(Dense_0(z_i), hop_0(i)), where the squared error of
                node i is weighted by 0.25 + strength_i^2
              + sum_k neighbor_hop_weights[k - 1]
                * error(Dense_k(z_i), hop_k(i))
              + VICReg variance and covariance regularization of z

  The targets are standardized on each batch, so a batch needs several seed
  nodes. The neighbors at hop k are k edges away from the seed nodes, so
  num_sampling_hops should be at least len(neighbor_hop_weights).

  Usage example:

    ```python
    config = GraphDAEConfig(
        encoder_conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(dims=64),
        num_encoder_layers=2,
        norm="layer_norm",
        target_nodeset="paper",
        clean_rate=0.15,
        full_mask_rate=0.35,
        drop_edge_rate=0.2,
        neighbor_hop_weights=[2.0, 2.0],
        variance_regularization_weight=0.5,
        covariance_regularization_weight=0.08,
    )
    layer = config.make(embedded_schema, feature_schema=feature_schema)
    output = layer(
        (embedded_graph, seed_idxs), feature_graph=feature_graph, training=True
    )
    losses = config.compute_losses(output)
    ```

  Attributes:
    encoder_conv: Encoder GNN configuration. Its embedding_feature must be
      "embedding".
    num_encoder_layers: Number of encoder GNN layers.
    norm: Normalization applied after the encoder (to each nodeset). One of
      "layer_norm", "rms_norm", "batch_norm", or None to disable.
    target_nodeset: The name of the nodeset whose node embeddings are learned.
    clean_rate: Fraction of the target nodes that are not corrupted.
    full_mask_rate: Fraction of the target nodes whose embedding is replaced by
      the mask token. The embedding of the remaining nodes is mixed with the
      mask token with a random strength.
    drop_edge_rate: Fraction of edges (of all edge sets) to drop during
      training.
    neighbor_hop_weights: Weight of the reconstruction of the features of the
      neighbors at each hop, relative to the reconstruction of the features of
      the node: the first value is for neighbors 1 edge away, the second one
      for neighbors 2 edges away, etc. The number of values is the number of
      reconstructed hops. Empty to only reconstruct the features of the node.
    variance_regularization_weight: Weight of the VICReg variance loss on the
      representations.
    covariance_regularization_weight: Weight of the VICReg covariance loss on
      the representations.
    max_categorical_target_dims: Maximum number of one-hot dimensions used to
      reconstruct a categorical feature. Categorical features with more values
      are hashed.
  """

  encoder_conv: hetero_gnn.HeterogeneousGraphConvolutionConfig = (
      layer_registry.field()
  )
  num_encoder_layers: int
  norm: str | None

  target_nodeset: str
  clean_rate: float
  full_mask_rate: float
  drop_edge_rate: float
  neighbor_hop_weights: list[float]
  variance_regularization_weight: float
  covariance_regularization_weight: float
  max_categorical_target_dims: int = 32

  def __post_init__(self):
    if self.num_encoder_layers < 1:
      raise ValueError(
          f"num_encoder_layers must be >= 1, got {self.num_encoder_layers}."
      )
    if not 0.0 <= self.drop_edge_rate <= 1.0:
      raise ValueError(
          f"drop_edge_rate must be in [0, 1], got {self.drop_edge_rate}."
      )
    if not (
        self.clean_rate >= 0.0
        and self.full_mask_rate >= 0.0
        and self.clean_rate + self.full_mask_rate <= 1.0
    ):
      raise ValueError(
          "clean_rate and full_mask_rate must be non-negative and sum to at"
          f" most 1. Got {self.clean_rate} and {self.full_mask_rate}."
      )
    if any(not weight >= 0.0 for weight in self.neighbor_hop_weights):
      raise ValueError(
          "The values of neighbor_hop_weights cannot be negative. Got"
          f" {self.neighbor_hop_weights}."
      )
    if not self.variance_regularization_weight >= 0.0:
      raise ValueError(
          "variance_regularization_weight must be >= 0, got"
          f" {self.variance_regularization_weight}."
      )
    if not self.covariance_regularization_weight >= 0.0:
      raise ValueError(
          "covariance_regularization_weight must be >= 0, got"
          f" {self.covariance_regularization_weight}."
      )
    if self.max_categorical_target_dims < 1:
      raise ValueError(
          "max_categorical_target_dims must be >= 1, got"
          f" {self.max_categorical_target_dims}."
      )

  def make(
      self,
      schema: schema_lib.GraphSchema,
      name: str | None = None,
      *,
      feature_schema: schema_lib.GraphSchema,
  ) -> "GraphDAE":
    """Checks the config against the schemas and builds the layer.

    Args:
      schema: The schema of the embedded graph.
      name: The name of the layer.
      feature_schema: The schema of the graph containing the input features.

    Returns:
      The GraphDAE layer.
    """
    self.encoder_config().check_schema(schema)
    has_self_features = bool(
        _target_features(
            feature_schema.node_sets[self.target_nodeset],
            self.max_categorical_target_dims,
        )
    )
    has_neighbor_features = bool(
        self.neighbor_hop_weights
    ) and _has_reachable_neighbor_features(
        feature_schema,
        self.target_nodeset,
        len(self.neighbor_hop_weights),
        self.max_categorical_target_dims,
    )
    if not has_self_features and not has_neighbor_features:
      raise ValueError(
          f"Neither the target nodeset {self.target_nodeset!r} nor any nodeset"
          f" reachable within {len(self.neighbor_hop_weights)} hops has a"
          " numerical or categorical non-timeseries feature to reconstruct."
      )
    if self.neighbor_hop_weights and not has_neighbor_features:
      log.warning(
          "neighbor_hop_weights is ignored: no nodeset reachable from the"
          " target nodeset %r within %d hops has features to reconstruct.",
          self.target_nodeset,
          len(self.neighbor_hop_weights),
      )
    return GraphDAE(
        config=self, schema=schema, feature_schema=feature_schema, name=name
    )

  def get_gnn_dims(self) -> int:
    """Gets the hidden dimension of the configured GNN encoder."""
    return self.encoder_conv.dims

  def encoder_config(self) -> ssl_common.GraphEncoderConfig:
    """Gets the configuration of the encoder."""
    return ssl_common.GraphEncoderConfig(
        conv=self.encoder_conv,
        num_layers=self.num_encoder_layers,
        norm=self.norm,
        target_nodeset=self.target_nodeset,
    )

  def drop_edges_config(self) -> graph_masking.DropEdgesConfig:
    """Gets the configuration of the edge dropping."""
    return graph_masking.DropEdgesConfig(drop_rate=self.drop_edge_rate)

  def compute_losses(self, output: GraphDAEOutput) -> ssl_common.Losses:
    """Computes the losses of an output of the layer. See compute_losses."""
    return compute_losses(output, self)

  def compute_metrics(self, output: GraphDAEOutput) -> ssl_common.Metrics:
    """Computes the metrics of an output of the layer. See compute_metrics."""
    return compute_metrics(output)

  def architecture(self) -> str:
    heads = ["features"] + [
        f"neighbors at hop {hop_idx + 1} (weight={weight})"
        for hop_idx, weight in enumerate(self.neighbor_hop_weights)
    ]
    return "\n".join([
        (
            f"SoftMaskNodeFeatures(nodeset={self.target_nodeset!r},"
            f" clean_rate={self.clean_rate},"
            f" full_mask_rate={self.full_mask_rate})"
        ),
        self.drop_edges_config().architecture(),
        self.encoder_config().architecture(),
        f"Linear reconstruction heads: {', '.join(heads)}",
    ])


class _ForwardMode(enum.Enum):
  TRAIN_EVAL = "TRAIN_EVAL"
  EMBED = "EMBED"
  RECONSTRUCTION_ERRORS = "RECONSTRUCTION_ERRORS"


class GraphDAE(nn.Module):
  """Graph denoising auto-encoder predicting node and neighborhood features.

  See GraphDAEConfig. The encoder is an ssl_common.GraphEncoder submodule named
  "encoder", shared by __call__ and embed.
  """

  config: GraphDAEConfig
  schema: schema_lib.GraphSchema
  feature_schema: schema_lib.GraphSchema

  def __call__(
      self,
      batch: Batch,
      *,
      feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      training: bool,
  ) -> GraphDAEOutput:
    """Runs the full forward pass for training and evaluation.

    The target nodes are corrupted even if training is False, so that the
    reconstruction loss can also be computed for evaluation. Therefore, a
    "masking" RNG is always required. Edges are only dropped in training.

    Args:
      batch: A tuple (embedded graph, indices of the seed nodes in the target
        nodeset). All the seed nodes must be real, non-padding nodes.
      feature_graph: The same graph with the input features.
      training: Whether the model is in training mode.

    Returns:
      The reconstruction loss and the encoder representations of the seed
      nodes.
    """
    graph, seed_idxs = batch
    output = self._forward(
        graph, feature_graph, seed_idxs, training=training,
        mode=_ForwardMode.TRAIN_EVAL,
    )
    assert isinstance(output, GraphDAEOutput)
    return output

  def embed(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      training: bool = False,
  ) -> jax.Array:
    """Computes the encoder representations of the target nodeset.

    Unlike __call__, no node is corrupted, so no "masking" RNG is needed.

    Args:
      graph: The embedded graph.
      training: Whether the model is in training mode, e.g., applies dropout.

    Returns:
      The encoder representations of all the target nodes, of shape
      [num_target_nodes, encoder_conv.dims].
    """
    enc_rep = self._forward(
        graph, None, None, training=training, mode=_ForwardMode.EMBED
    )
    assert isinstance(enc_rep, jax.Array)
    return enc_rep

  def predict_reconstruction_errors(
      self,
      embeddings: jax.Array,
      *,
      feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      seed_idxs: jax.Array,
  ) -> jax.Array:
    """Computes deterministic per-node reconstruction errors of shape [S]."""
    errors = self._forward(
        None,
        feature_graph,
        seed_idxs,
        training=False,
        mode=_ForwardMode.RECONSTRUCTION_ERRORS,
        embeddings=embeddings,
    )
    assert isinstance(errors, jax.Array)
    return errors

  def _apply_heads(
      self,
      embeddings: jax.Array,
      targets: _Targets,
      *,
      self_row_weights: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Applies linear reconstruction heads and sums per-node errors."""
    per_node_error = jnp.zeros((embeddings.shape[0],), dtype=jnp.float32)
    reconstruction = target = None
    if targets.features is not None:
      reconstruction = nn.Dense(
          targets.features.shape[-1], name="feature_head"
      )(embeddings)
      target = targets.features
      per_node_error += _per_node_reconstruction_error(
          reconstruction, target, row_weights=self_row_weights
      )
    for hop_index, neighbor_mean in enumerate(targets.neighbor_means):
      if neighbor_mean is None:
        continue
      prediction = nn.Dense(
          neighbor_mean.shape[-1], name=f"neighbor_head_{hop_index + 1}"
      )(embeddings)
      per_node_error += self.config.neighbor_hop_weights[
          hop_index
      ] * _per_node_reconstruction_error(prediction, neighbor_mean)
      if reconstruction is None:
        reconstruction, target = prediction, neighbor_mean
    assert reconstruction is not None and target is not None
    return per_node_error, reconstruction, target

  @nn.compact
  def _forward(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph | None,
      feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph | None,
      seed_idxs: jax.Array | None,
      *,
      training: bool,
      mode: _ForwardMode,
      embeddings: jax.Array | None = None,
  ) -> GraphDAEOutput | jax.Array:
    """Runs the forward pass. Holds all the submodules of the layer."""
    target_nodeset = self.config.target_nodeset
    if mode == _ForwardMode.RECONSTRUCTION_ERRORS:
      assert embeddings is not None and feature_graph is not None
      assert seed_idxs is not None
      num_nodes = feature_graph.node_sets[target_nodeset].num_nodes
      assert num_nodes is not None
      all_targets = _compute_targets(
          feature_graph,
          self.feature_schema,
          jnp.arange(num_nodes, dtype=jnp.int32),
          target_nodeset,
          num_hops=len(self.config.neighbor_hop_weights),
          max_categorical_dims=self.config.max_categorical_target_dims,
      )
      sliced_targets = _Targets(
          features=(
              None
              if all_targets.features is None
              else all_targets.features[seed_idxs]
          ),
          neighbor_means=[
              None if neighbor_mean is None else neighbor_mean[seed_idxs]
              for neighbor_mean in all_targets.neighbor_means
          ],
      )
      return self._apply_heads(embeddings, sliced_targets)[0]

    assert graph is not None
    encoder = self.config.encoder_config().make(self.schema, name="encoder")
    if mode == _ForwardMode.EMBED:
      enc_rep, _ = encoder(graph, training)
      return enc_rep
    assert feature_graph is not None and seed_idxs is not None

    # Corrupt the target nodes: mix their embedding with the mask token.
    nodeset = graph.node_sets[target_nodeset]
    embedding = nodeset.features[EMBEDDING_FEATURE]
    mask_token = self.param(
        "mask_token", nn.initializers.normal(0.02), (1, embedding.shape[-1])
    )
    strength = _corruption_strength(
        self.make_rng("masking"),
        embedding.shape[0],
        self.config.clean_rate,
        self.config.full_mask_rate,
    )
    corrupted = (1.0 - strength) * embedding + strength * mask_token
    corrupted_graph = dataclasses.replace(
        graph,
        node_sets={
            **graph.node_sets,
            target_nodeset: dataclasses.replace(
                nodeset,
                features={**nodeset.features, EMBEDDING_FEATURE: corrupted},
            ),
        },
    )
    corrupted_graph = self.config.drop_edges_config().make(
        self.schema, name="drop_edges"
    )(corrupted_graph, training=training)
    enc_rep = encoder(corrupted_graph, training)[0][seed_idxs]

    # Reconstruct the features of the seed nodes (when present) and their
    # neighbors. Strongly corrupted nodes have a larger weight on their own
    # features: those features can only come from their neighbors.
    targets = _compute_targets(
        feature_graph,
        self.feature_schema,
        seed_idxs,
        target_nodeset,
        num_hops=len(self.config.neighbor_hop_weights),
        max_categorical_dims=self.config.max_categorical_target_dims,
    )
    per_node_error, reconstruction, target = self._apply_heads(
        enc_rep,
        targets,
        self_row_weights=_CLEAN_NODE_WEIGHT + strength[seed_idxs] ** 2,
    )
    return GraphDAEOutput(
        recon=reconstruction,
        target=target,
        reconstruction_loss=jnp.mean(per_node_error),
        enc_rep=enc_rep,
    )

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

"""Shared self-supervised node-embedding primitives for JAX graph layers.

Provides the shared GNN encoder, reconstruction and anti-collapse losses
(SCE and VICReg), and scale-free monitoring metrics used by self-supervised
layers such as GraphMAE and GraphDAE.
"""

import dataclasses
import textwrap

import dataclasses_json
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from flax import linen as nn
from flax import struct
import jax
import jax.numpy as jnp

# Node feature read and written by self-supervised masking and encoder layers.
EMBEDDING_FEATURE = "embedding"

Batch = tuple[jax_in_memory_graph_lib.JaxInMemoryGraph, jax.Array]


def _safe_normalize(v: jax.Array, eps: float = 1e-6) -> jax.Array:
  """L2-normalizes v along the last axis; zero vectors stay zero."""
  return v * jax.lax.rsqrt(jnp.sum(v**2, axis=-1, keepdims=True) + eps**2)


def per_node_sce_loss(
    x: jax.Array,
    y: jax.Array,
    alpha: float = 2.0,
    eps: float = 1e-6,
) -> jax.Array:
  """Computes per-node Scaled Cosine Error (SCE) loss of shape [N]."""
  x = _safe_normalize(x, eps)
  y = _safe_normalize(y, eps)
  cosine_similarity = (x * y).sum(axis=-1)
  # Float32 rounding can make cosine_similarity slightly larger than 1. Clamp
  # so jnp.power with a non-integer exponent never gets a negative base (NaN).
  cosine_distance = jnp.maximum(1 - cosine_similarity, 0.0)
  if alpha == 2:
    return jnp.square(cosine_distance)
  elif alpha == 1:
    return cosine_distance
  else:
    return jnp.power(cosine_distance + 1e-8, alpha)


def sce_loss(
    x: jax.Array,
    y: jax.Array,
    alpha: float = 2.0,
    mask: jax.Array | None = None,
    eps: float = 1e-6,
) -> jax.Array:
  """Computes Scaled Cosine Error (SCE) reconstruction loss.

  Args:
    x: Predicted representations of shape [N, dim].
    y: Target representations of shape [N, dim].
    alpha: Scaling exponent for (1 - cos(x, y))^alpha.
    mask: Optional boolean mask of shape [N]. Loss is computed only where mask
      is True.
    eps: Small constant for numerical stability of L2 normalization.

  Returns:
    Scalar mean SCE loss over the masked nodes.
  """
  loss = per_node_sce_loss(x, y, alpha=alpha, eps=eps)
  if mask is not None:
    loss = jnp.where(mask, loss, 0.0)
    return loss.sum() / jnp.maximum(mask.sum(), 1.0)
  return loss.mean()


def vicreg_loss(
    z: jax.Array,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[jax.Array, jax.Array]:
  """Computes VICReg variance and covariance regularization losses.

  Args:
    z: Representation matrix of shape [N, D].
    gamma: Target standard deviation threshold (default 1.0).
    eps: Small constant for numerical stability of the standard deviation.

  Returns:
    A tuple (var_loss, cov_loss) of scalar JAX arrays.
  """
  num_nodes = max(z.shape[0], 1)
  z_centered = z - z.mean(axis=0, keepdims=True)

  z_var = (z_centered**2).sum(axis=0) / num_nodes
  z_std = jnp.sqrt(z_var + eps)
  var_loss = jnp.maximum(0.0, gamma - z_std).mean()

  cov = (z_centered.T @ z_centered) / num_nodes
  eye = jnp.eye(z.shape[1], dtype=z.dtype)
  cov_off_diag = cov * (1.0 - eye)
  cov_loss = (cov_off_diag**2).sum() / z.shape[1]

  return var_loss, cov_loss


def effective_rank_ratio(z: jax.Array) -> jax.Array:
  """Computes the effective rank of z divided by the maximum possible rank.

  The effective rank is the participation ratio of the eigenvalues of the
  covariance matrix of z, i.e., the square of their sum divided by the sum of
  their squares. It is 1 if all the variance lies along a single direction
  (e.g., collapsed embeddings), and equal to the number of dimensions if the
  variance is spread uniformly.

  The two sums are the trace of the covariance matrix and of its square: No
  eigen-decomposition or SVD is computed, as those are slow on GPUs and TPUs.

  Since N rows span at most N - 1 dimensions after centering, the effective
  rank is divided by min(D, N - 1), so that 1 is reachable for any batch size.

  Args:
    z: Representation matrix of shape [N, D].

  Returns:
    A scalar in (0, 1]. Close to 1 means that the representations use all the
    available dimensions, and close to 0 means that they collapsed to a
    low-dimensional subspace.
  """
  num_nodes, dims = z.shape
  z_centered = z - z.mean(axis=0, keepdims=True)
  # The covariance matrix (up to a scale that cancels in the participation
  # ratio) and the Gram matrix of the rows have the same non-zero eigenvalues.
  if num_nodes < dims:
    # Fewer rows than dimensions: The Gram matrix is the smallest one.
    gram = z_centered @ z_centered.T
  else:
    gram = z_centered.T @ z_centered
  sum_eigvals = jnp.trace(gram)
  # Without variance (e.g., constant z), the effective rank is 1. A NaN in z is
  # not a collapse, and gives NaN.
  collapsed = sum_eigvals <= 1e-12 * num_nodes
  # Sum of the squared eigenvalues divided by the square of their sum.
  inverse_rank = jnp.sum((gram / jnp.where(collapsed, 1.0, sum_eigvals)) ** 2)
  effective_rank = 1.0 / jnp.where(collapsed, 1.0, inverse_rank)
  max_rank = max(min(dims, num_nodes - 1), 1)
  return effective_rank / max_rank


@struct.dataclass(frozen=True)
class Losses:
  """Losses of a self-supervised forward pass.

  Attributes:
    reconstruction: Reconstruction loss on the seed nodes.
    variance: Weighted VICReg variance loss.
    covariance: Weighted VICReg covariance loss.
  """

  reconstruction: jax.Array
  variance: jax.Array
  covariance: jax.Array

  def total(self) -> jax.Array:
    """Computes the total loss optimized during training."""
    return self.reconstruction + self.variance + self.covariance


@struct.dataclass(frozen=True)
class Metrics:
  """Interpretable, scale-free metrics of a self-supervised forward pass.

  Unlike Losses, these metrics do not depend on loss weights and are not
  optimized. See compute_reconstruction_metrics.

  Attributes:
    reconstruction_cosine: Mean cosine similarity in [-1, 1] between the
      reconstructed and target embeddings. 1 is a perfect reconstruction.
    reconstruction_relative_error: Cosine error of the reconstruction relative
      to the best constant prediction: (1 - cos) / (1 - baseline_cos), where
      baseline_cos is the mean cosine similarity of the best constant
      prediction (the mean direction of the targets). 0 is a perfect
      reconstruction, 1 is no better than predicting the same embedding for
      all nodes, and values above 1 are worse than that. Ill-conditioned if
      the targets collapsed (see target_rank_ratio).
    embedding_rank_ratio: effective_rank_ratio of the node embeddings, i.e.,
      the encoder representations (enc_rep) of the seed nodes.
    target_rank_ratio: effective_rank_ratio of the reconstruction targets of
      the seed nodes.
  """

  reconstruction_cosine: jax.Array
  reconstruction_relative_error: jax.Array
  embedding_rank_ratio: jax.Array
  target_rank_ratio: jax.Array


def compute_reconstruction_metrics(
    recon: jax.Array,
    target: jax.Array,
    enc_rep: jax.Array,
    loss_mask: jax.Array | None = None,
    eps: float = 1e-6,
) -> Metrics:
  """Computes interpretable reconstruction and rank metrics.

  When loss_mask is provided, reconstruction metrics are computed on the masked
  nodes only and are 0 if no node is masked. Rank metrics are always computed
  on all rows of enc_rep and target.

  Args:
    recon: Reconstructed representations of shape [S, feat_dim].
    target: Target representations of shape [S, feat_dim].
    enc_rep: Encoder representations of shape [S, hidden_dim].
    loss_mask: Optional boolean mask of shape [S]. If None, all rows are
      included in the reconstruction metrics.
    eps: Small constant for numerical stability.

  Returns:
    The computed Metrics.
  """
  recon = jax.lax.stop_gradient(recon)
  target = jax.lax.stop_gradient(target)
  enc_rep = jax.lax.stop_gradient(enc_rep)

  norm_target = _safe_normalize(target, eps)
  norm_recon = _safe_normalize(recon, eps)
  cos_sim = (norm_recon * norm_target).sum(axis=-1)

  if loss_mask is None:
    num_nodes = max(recon.shape[0], 1)
    reconstruction_cosine = cos_sim.sum() / num_nodes
    mean_target = norm_target.sum(axis=0) / num_nodes
    mean_error = (1.0 - cos_sim).sum() / num_nodes
  else:
    mask = jax.lax.stop_gradient(loss_mask)
    num_masked = jnp.maximum(mask.sum(), 1.0)
    reconstruction_cosine = jnp.where(mask, cos_sim, 0.0).sum() / num_masked
    mean_target = (
        jnp.where(mask[:, None], norm_target, 0.0).sum(axis=0) / num_masked
    )
    mean_error = jnp.where(mask, 1.0 - cos_sim, 0.0).sum() / num_masked

  # The constant prediction maximizing the mean cosine similarity is the mean
  # direction of the targets, and its mean cosine similarity is the norm of the
  # mean of the normalized targets.
  baseline_cosine = jnp.linalg.norm(mean_target)
  # With no masked node, mean_error is 0 and the relative error is 0.
  reconstruction_relative_error = mean_error / jnp.maximum(
      1.0 - baseline_cosine, eps
  )

  return Metrics(
      reconstruction_cosine=reconstruction_cosine,
      reconstruction_relative_error=reconstruction_relative_error,
      embedding_rank_ratio=effective_rank_ratio(enc_rep),
      target_rank_ratio=effective_rank_ratio(target),
  )


@dataclasses_json.dataclass_json
@dataclasses.dataclass(frozen=True, kw_only=True)
class GraphEncoderConfig(common.ArchitectureProvider):
  """Configuration of the GraphEncoder layer.

  The encoder applies num_layers GNN layers to the embedded graph, then norm to
  each nodeset, and returns the representations of the target nodeset.

  Usage example:

    ```python
    config = GraphEncoderConfig(
        conv=hetero_gnn.HeterogeneousGraphConvolutionConfig(dims=64),
        num_layers=2,
        norm="layer_norm",
        target_nodeset="paper",
    )
    enc_rep, enc_graph = config.make(embedded_schema)(graph, training=True)
    ```

  Attributes:
    conv: Configuration of the GNN layers. Its embedding_feature must be
      "embedding".
    num_layers: Number of GNN layers.
    norm: Normalization applied to the output of each nodeset. One of
      "layer_norm", "rms_norm", "batch_norm", or None to disable.
    target_nodeset: The nodeset whose representations are returned.
  """

  conv: hetero_gnn.HeterogeneousGraphConvolutionConfig = layer_registry.field()
  num_layers: int
  norm: str | None
  target_nodeset: str

  def __post_init__(self):
    if self.num_layers < 1:
      raise ValueError(f"num_layers must be >= 1, got {self.num_layers}.")

  def make(
      self, schema: schema_lib.GraphSchema, name: str | None = None
  ) -> "GraphEncoder":
    """Checks the config against schema and builds the GraphEncoder layer."""
    self.check_schema(schema)
    return GraphEncoder(config=self, schema=schema, name=name)

  def check_schema(self, schema: schema_lib.GraphSchema) -> None:
    """Checks that schema is an embedded schema usable by the encoder."""
    if self.conv.embedding_feature != EMBEDDING_FEATURE:
      raise ValueError(
          "The embedding_feature of the encoder convolution must be"
          f" {EMBEDDING_FEATURE!r}. Got {self.conv.embedding_feature!r}."
      )
    if self.target_nodeset not in schema.node_sets:
      raise ValueError(
          f"Target nodeset {self.target_nodeset!r} not found in the schema."
          f" Available: {sorted(schema.node_sets)}."
      )
    # The encoder reads the embedding of every nodeset, and its residual
    # connections require the embedding dimension to be conv.dims.
    expected_shape = (self.conv.dims,)
    for nodeset_name, nodeset_schema in schema.node_sets.items():
      feature_schema = nodeset_schema.features.get(EMBEDDING_FEATURE)
      if feature_schema is None:
        raise ValueError(
            f"Nodeset {nodeset_name!r} must have an {EMBEDDING_FEATURE!r}"
            " feature in the embedded schema. Available:"
            f" {sorted(nodeset_schema.features)}."
        )
      shape = feature_schema.shape
      if shape is None or tuple(shape) != expected_shape:
        raise ValueError(
            f"The {EMBEDDING_FEATURE!r} feature of nodeset {nodeset_name!r}"
            f" must have shape {expected_shape} to match the dims of the"
            f" encoder convolution. Got {shape}."
        )

  def architecture(self) -> str:
    parts = [
        f"Encoder GNN Block x{self.num_layers}:",
        textwrap.indent(self.conv.architecture(), "    "),
    ]
    if self.norm:
      parts.append(f"Norm({self.norm})")
    return "\n".join(parts)


class GraphEncoder(nn.Module):
  """Shared GNN encoder: GNN layers followed by a norm on each nodeset."""

  config: GraphEncoderConfig
  schema: schema_lib.GraphSchema

  @nn.compact
  def __call__(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      training: bool,
  ) -> tuple[jax.Array, jax_in_memory_graph_lib.JaxInMemoryGraph]:
    """Encodes graph.

    Args:
      graph: Input graph with "embedding" features on each nodeset.
      training: Whether the model is in training mode.

    Returns:
      A tuple of (enc_rep, enc_graph) where enc_graph contains the normalized
      encoder representations of all the nodesets, and enc_rep the ones of the
      target nodeset.
    """
    enc_graph = graph
    for i in range(self.config.num_layers):
      layer = self.config.conv.make(self.schema, name=f"encoder_layer_{i:02d}")
      enc_graph = layer(enc_graph, training=training)

    # All the nodesets are normalized, since downstream decoders may use the
    # representations of the target nodes and of their neighbors.
    node_sets = {}
    for nodeset_name in self.schema.node_sets:
      nodeset = enc_graph.node_sets[nodeset_name]
      embedding = standard.norm(
          nodeset.features[EMBEDDING_FEATURE],
          self.config.norm,
          training,
          name=f"encoder_norm_{nodeset_name}",
      )
      node_sets[nodeset_name] = jax_in_memory_graph_lib.JaxInMemoryNodeSet(
          num_nodes=nodeset.num_nodes, features={EMBEDDING_FEATURE: embedding}
      )
    enc_graph = jax_in_memory_graph_lib.JaxInMemoryGraph(
        node_sets=node_sets, edge_sets=enc_graph.edge_sets
    )
    enc_rep = node_sets[self.config.target_nodeset].features[EMBEDDING_FEATURE]
    return enc_rep, enc_graph

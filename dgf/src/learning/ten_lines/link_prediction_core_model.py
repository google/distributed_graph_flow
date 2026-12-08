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

"""The core JAX/FLAX model for link prediction."""

import dataclasses
import textwrap
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import standard
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from dgf.src.util import log
import flax.linen as nn
import jax
from jax import tree_util as jax_tree_util
import jax.numpy as jnp


@jax_tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class Batch:
  """Batch of training data in JAX format.

  This is the JAX equivalent of `GNNLinkDatasetPreparatorSample`.

  It contains graph samples centered around positive and negative edges, used
  for
  link prediction training.
  `positive_source_graph`, `positive_target_graph`, and `negative_target_graph`
  are graphs sampled around source nodes, target nodes of positive edges, and
  target nodes of negative edges, respectively. Each graph is a mini-batch of
  merged graph samples.

  `positive_source_offset`, `positive_target_offset`, and
  `negative_target_offset` contain the indices of seed nodes in their respective
  graphs. If `b` is batch size and `n` is the number of negative samples per
  positive edge, then `positive_source_offset` and `positive_target_offset`
  each contain `b` indices (one for each positive edge in the batch).
  `negative_target_offset` contains `b * n` indices, where elements `[i*n :
  (i+1)*n]` are offsets for negative target nodes corresponding to the i-th
  positive edge.
  """

  positive_source_graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  positive_target_graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  negative_target_graph: jax_in_memory_graph_lib.JaxInMemoryGraph

  positive_source_offset: jax.Array
  positive_target_offset: jax.Array
  negative_target_offset: jax.Array

  positive_target_node_idxs: jax.Array | None = None
  negative_target_node_idxs: jax.Array | None = None


@jax_tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class InferenceBatch:
  """Batch of inference data in JAX format."""

  source_graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  target_graph: jax_in_memory_graph_lib.JaxInMemoryGraph

  source_offset: jax.Array
  target_offset: jax.Array


@dataclasses.dataclass(frozen=True, kw_only=True)
class EncoderConfig(common.ArchitectureProvider):
  """Configuration of a FLAX module to encode a graph into an embedding."""

  embbed_graph: preprocess.EmbedGraphConfig = layer_registry.field()
  pre_mlp: common.GenericLayer = layer_registry.field()
  graph_conv: hetero_gnn.HeterogeneousGraphConvolutionConfig = (
      layer_registry.field()
  )
  post_mlp: common.GenericLayer = layer_registry.field()
  num_layers: int
  dropout: float
  scale_embeddings: bool = False

  def make(
      self,
      schema: schema_lib.GraphSchema,
      target_nodeset: str,
      name: str | None = None,
  ) -> "Encoder":
    return Encoder(
        config=self, schema=schema, target_nodeset=target_nodeset, name=name
    )

  def architecture(self) -> str:
    parts = []
    parts.append(self.embbed_graph.architecture())
    parts.append(self.pre_mlp.architecture())
    parts.append(f"Graph Convolution Block x{self.num_layers}:")
    parts.append(textwrap.indent(self.graph_conv.architecture(), prefix="    "))
    parts.append(self.post_mlp.architecture())
    if self.scale_embeddings:
      parts.append("Scale(d^-0.25)")
    return "\n".join(parts)


class Encoder(nn.Module):
  """Encodes a sampled subgraph into seed node embeddings."""

  config: EncoderConfig
  target_nodeset: str
  schema: schema_lib.GraphSchema

  @nn.compact
  def __call__(self, batch, training: bool) -> jax.Array:
    graph, seed_idxs = batch

    # Embed the features.
    graph_embedder = self.config.embbed_graph.make(schema=self.schema)
    embedded_schema = self.config.embbed_graph.output_schema(self.schema)
    graph = graph_embedder(graph, training=training)

    # Apply pre_mlp per nodeset following embedded_schema order.
    new_node_sets = {}
    for nodeset_name in embedded_schema.node_sets:
      nodeset_value = graph.node_sets[nodeset_name]
      embedded_features = self.config.pre_mlp.make(
          name=f"pre_conv_{nodeset_name}"
      )(nodeset_value.features["embedding"], training=training)
      new_node_sets[nodeset_name] = dataclasses.replace(
          nodeset_value, features={"embedding": embedded_features}
      )
    graph = dataclasses.replace(graph, node_sets=new_node_sets)

    # Message passing between nodes
    conv_config = self.config.graph_conv
    plans = hetero_gnn.plans_for_target_nodeset(
        embedded_schema,
        target_nodeset=self.target_nodeset,
        num_layers=self.config.num_layers,
        plan=conv_config.plan,
    )
    for plan in plans:
      message_passer = dataclasses.replace(conv_config, plan=plan).make(
          embedded_schema
      )
      graph = message_passer(graph, training=training)

    # Extract seed embeddings and apply post_mlp readout.
    embedding = graph.node_sets[self.target_nodeset].features["embedding"][
        seed_idxs
    ]
    embedding = self.config.post_mlp.make(name="post_mlp")(
        embedding, training=training
    )
    if self.config.scale_embeddings:
      embedding = embedding * (embedding.shape[-1] ** -0.25)

    return embedding


def _is_identity_layer(layer: common.GenericLayer) -> bool:
  """Returns True if layer is a no-op identity block."""
  if isinstance(layer, standard.GenericBlockConfig):
    return not layer.config
  if isinstance(layer, standard.SequentialConfig):
    return not layer.layers
  return False


@dataclasses.dataclass(frozen=True, kw_only=True)
class CoreModelConfig(common.ArchitectureProvider):
  """Configuration of the core JAX/FLAX model module."""

  source_nodeset: str
  target_nodeset: str
  encoder_config: EncoderConfig
  share_encoder: bool = False

  def uses_shared_backbone(self) -> bool:
    """Returns True if config enables a shared backbone with separate heads."""
    return (
        self.share_encoder
        and self.source_nodeset == self.target_nodeset
        # Note: With an identity post_mlp, both the source and target towers
        # would be the same and the model could not predict directed edges.
        and not _is_identity_layer(self.encoder_config.post_mlp)
    )

  def make(
      self,
      source_schema: schema_lib.GraphSchema,
      target_schema: schema_lib.GraphSchema,
  ) -> "CoreModel":
    return CoreModel(
        config=self,
        source_schema=source_schema,
        target_schema=target_schema,
    )

  def architecture(self) -> str:
    encoder_arch = self.encoder_config.architecture()
    if self.uses_shared_backbone():
      return f"SharedBackbone\n{encoder_arch}"
    return encoder_arch


class CoreModel(nn.Module):
  """Core JAX/FLAX two-tower module for edge prediction."""

  config: CoreModelConfig
  source_schema: schema_lib.GraphSchema
  target_schema: schema_lib.GraphSchema

  def setup(self):
    self._use_shared_backbone = (
        self.config.uses_shared_backbone()
        and self.source_schema == self.target_schema
    )
    if self._use_shared_backbone:
      backbone_config = dataclasses.replace(
          self.config.encoder_config,
          post_mlp=standard.identity(),
          scale_embeddings=False,
      )
      self.shared_encoder = backbone_config.make(
          self.source_schema,
          target_nodeset=self.config.source_nodeset,
          name="shared_encoder",
      )
      self.src_post_mlp = self.config.encoder_config.post_mlp.make(
          name="source_post_mlp"
      )
      self.trg_post_mlp = self.config.encoder_config.post_mlp.make(
          name="target_post_mlp"
      )
    else:
      self.src_encoder = self.config.encoder_config.make(
          self.source_schema,
          target_nodeset=self.config.source_nodeset,
          name="source_encoder",
      )
      self.trg_encoder = self.config.encoder_config.make(
          self.target_schema,
          target_nodeset=self.config.target_nodeset,
          name="target_encoder",
      )

  def _encode_source(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      offset: jax.Array,
      *,
      training: bool,
  ) -> jax.Array:
    """Encodes source seed nodes into tower embeddings."""
    if self._use_shared_backbone:
      embedding = self.shared_encoder((graph, offset), training=training)
      embedding = self.src_post_mlp(embedding, training=training)
      if self.config.encoder_config.scale_embeddings:
        embedding = embedding * (embedding.shape[-1] ** -0.25)
      return embedding
    return self.src_encoder((graph, offset), training=training)

  def _encode_target(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      offset: jax.Array,
      *,
      training: bool,
  ) -> jax.Array:
    """Encodes target seed nodes into tower embeddings."""
    if self._use_shared_backbone:
      embedding = self.shared_encoder((graph, offset), training=training)
      embedding = self.trg_post_mlp(embedding, training=training)
      if self.config.encoder_config.scale_embeddings:
        embedding = embedding * (embedding.shape[-1] ** -0.25)
      return embedding
    return self.trg_encoder((graph, offset), training=training)

  def _embeddings_to_logits(
      self, src_embedding: jax.Array, trg_embedding: jax.Array
  ) -> jax.Array:
    return jnp.sum(src_embedding * trg_embedding, axis=-1)

  def __call__(
      self, batch: Batch, training: bool
  ) -> tuple[jax.Array, jax.Array]:
    """Computes positive and explicit-negative logits for a training batch."""

    log.info("...Tracing model")

    pos_src_embedding = self._encode_source(
        batch.positive_source_graph,
        batch.positive_source_offset,
        training=training,
    )
    pos_trg_embedding = self._encode_target(
        batch.positive_target_graph,
        batch.positive_target_offset,
        training=training,
    )
    neg_trg_embedding = self._encode_target(
        batch.negative_target_graph,
        batch.negative_target_offset,
        training=training,
    )

    # Match explicit negatives to positives.
    num_negatives_per_positive = (
        neg_trg_embedding.shape[0] // pos_trg_embedding.shape[0]
    )
    repeated_pos_src_embedding = jnp.repeat(
        pos_src_embedding, num_negatives_per_positive, axis=0
    )

    positive_logits = self._embeddings_to_logits(
        pos_src_embedding, pos_trg_embedding
    )
    negative_logits = self._embeddings_to_logits(
        repeated_pos_src_embedding, neg_trg_embedding
    )
    return positive_logits, negative_logits

  def call_inference(self, batch: InferenceBatch) -> jax.Array:
    """Computes logits for an inference batch."""

    log.info("...Tracing inference model")

    src_embedding = self._encode_source(
        batch.source_graph, batch.source_offset, training=False
    )
    trg_embedding = self._encode_target(
        batch.target_graph, batch.target_offset, training=False
    )
    return self._embeddings_to_logits(src_embedding, trg_embedding)

  def call_src_encoder(
      self, graph: jax_in_memory_graph_lib.JaxInMemoryGraph, offset: jax.Array
  ) -> jax.Array:
    """Computes embeddings for source nodes."""
    return self._encode_source(graph, offset, training=False)

  def call_trg_encoder(
      self, graph: jax_in_memory_graph_lib.JaxInMemoryGraph, offset: jax.Array
  ) -> jax.Array:
    """Computes embeddings for target nodes."""
    return self._encode_target(graph, offset, training=False)

  def call_embeddings_to_logits(
      self, src_embedding: jax.Array, trg_embedding: jax.Array
  ) -> jax.Array:
    """Computes edge logits from paired source and target embeddings."""
    return self._embeddings_to_logits(src_embedding, trg_embedding)

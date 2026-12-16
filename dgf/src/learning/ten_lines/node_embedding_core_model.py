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

"""The core JAX/Flax model for unsupervised node embedding."""

import dataclasses
import functools
from typing import Any, Protocol

import dataclasses_json
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import schema as schema_lib
from dgf.src.learning.jax import common
from dgf.src.learning.jax.layers import graph_masking
from dgf.src.learning.jax.layers import graphdae
from dgf.src.learning.jax.layers import graphmae as graphmae_lib
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers.registry import registry as layer_registry  # pylint: disable=g-importing-member
from dgf.src.util import log
import flax.linen as nn
import jax
import jax.numpy as jnp

# graphdae is imported to register GraphDAEConfig, which is needed to load a
# CoreModelConfig.

# A batch of data for the node embedding model: a normalized padded graph and
# the indices of the seed nodes in the target nodeset.
Batch = graphmae_lib.Batch


class AlgorithmLayer(Protocol):
  """A self-supervised layer learning node embeddings, e.g., GraphMAE."""

  def __call__(
      self,
      batch: Batch,
      /,
      *,
      feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      training: bool,
  ) -> Any:
    """Runs the forward pass used for training and evaluation.

    Args:
      batch: The embedded graph and the indices of the seed nodes.
      feature_graph: The same graph with the input features.
      training: Whether the model is in training mode.

    Returns:
      The output given to AlgorithmConfig.compute_losses.
    """
    ...

  def embed(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      /,
      training: bool = False,
  ) -> jax.Array:
    """Computes the embeddings of all the nodes of the target nodeset."""
    ...


class AlgorithmConfig(Protocol):
  """Configuration of an AlgorithmLayer, e.g., GraphMAEConfig."""

  @property
  def target_nodeset(self) -> str:
    ...

  def make(
      self,
      schema: schema_lib.GraphSchema,
      name: str | None = None,
      *,
      feature_schema: schema_lib.GraphSchema,
  ) -> AlgorithmLayer:
    """Builds the layer.

    Args:
      schema: The schema of the embedded graph.
      name: The name of the layer.
      feature_schema: The schema of the graph with the input features.

    Returns:
      The layer.
    """
    ...

  def get_gnn_dims(self) -> int:
    ...

  def architecture(self) -> str:
    ...

  def compute_losses(self, output: Any) -> graphmae_lib.Losses:
    ...

  def compute_metrics(self, output: Any) -> graphmae_lib.Metrics:
    ...


@dataclasses_json.dataclass_json
@dataclasses.dataclass(frozen=True, kw_only=True)
class CoreModelConfig(common.ArchitectureProvider):
  """Configuration of the core JAX/Flax node embedding model module."""

  embed_graph: preprocess.EmbedGraphConfig = layer_registry.field()
  drop_feature_values: graph_masking.DropNodeFeatureValuesConfig = (
      layer_registry.field()
  )
  pre_mlp: common.GenericLayer = layer_registry.field()
  algorithm: AlgorithmConfig = layer_registry.field()

  def make(self, schema: schema_lib.GraphSchema) -> "CoreModel":
    # Fails early if `pre_mlp` does not project to the GNN dimension.
    self.projected_schema(schema)
    return CoreModel(
        config=self,
        schema=schema,
    )

  def projected_schema(
      self, schema: schema_lib.GraphSchema
  ) -> schema_lib.GraphSchema:
    """Returns the schema of the graph after `embed_graph` and `pre_mlp`.

    This is the schema of the graph given to the encoder GNN. Since pre_mlp
    is a generic layer that does not expose its output dimension, the output
    shape of pre_mlp is inferred with jax.eval_shape (no computation is
    done).

    Args:
      schema: The schema of the input graph.

    Returns:
      The schema with a single "embedding" feature per nodeset (and per
      edgeset that has input features), of the dimension of the encoder GNN.
    """
    embedded_schema = self.embed_graph.output_schema(schema)
    pre_mlp = self.pre_mlp.make()
    gnn_dims = self.algorithm.get_gnn_dims()

    def _project_embedding(
        set_kind: str,
        set_name: str,
        feature_schema: schema_lib.FeatureSchema,
    ) -> schema_lib.FeatureSchema:
      if feature_schema.shape is None:
        raise ValueError(
            f"The embedding of {set_kind} {set_name!r} has an unknown shape."
        )
      projected, _ = jax.eval_shape(
          functools.partial(pre_mlp.init_with_output, training=False),
          jax.random.key(0),
          jax.ShapeDtypeStruct((1, *feature_schema.shape), jnp.float32),
      )
      projected_shape = tuple(projected.shape[1:])
      if projected_shape != (gnn_dims,):
        raise ValueError(
            f"pre_mlp must project the embedding of {set_kind} {set_name!r}"
            f" to the GNN dimension encoder_conv.dims ({gnn_dims})."
            f" Got output shape {projected_shape} for input shape"
            f" {tuple(feature_schema.shape)}."
        )
      return dataclasses.replace(feature_schema, shape=projected_shape)

    node_sets = {}
    for nodeset_name, nodeset_schema in embedded_schema.node_sets.items():
      feature_schema = nodeset_schema.features[graphmae_lib.EMBEDDING_FEATURE]
      node_sets[nodeset_name] = schema_lib.NodeSchema(
          features={
              graphmae_lib.EMBEDDING_FEATURE: _project_embedding(
                  "nodeset", nodeset_name, feature_schema
              )
          }
      )
    edge_sets = {}
    for edgeset_name, edgeset_schema in embedded_schema.edge_sets.items():
      if graphmae_lib.EMBEDDING_FEATURE in edgeset_schema.features:
        feature_schema = edgeset_schema.features[graphmae_lib.EMBEDDING_FEATURE]
        edge_sets[edgeset_name] = dataclasses.replace(
            edgeset_schema,
            features={
                graphmae_lib.EMBEDDING_FEATURE: _project_embedding(
                    "edgeset", edgeset_name, feature_schema
                )
            },
        )
      else:
        edge_sets[edgeset_name] = edgeset_schema
    return schema_lib.GraphSchema(node_sets=node_sets, edge_sets=edge_sets)

  def architecture(self) -> str:
    return "\n".join([
        self.embed_graph.architecture(),
        self.drop_feature_values.architecture(),
        self.pre_mlp.architecture(),
        self.algorithm.architecture(),
    ])

  def compute_loss(
      self, output: Any, batch: Batch
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Computes the total loss and diagnostic metrics for a batch."""
    del batch  # Unused.
    losses = self.algorithm.compute_losses(output)
    metrics = self.algorithm.compute_metrics(output)
    return losses.total(), {
        "recon_loss": losses.reconstruction,
        "var_loss": losses.variance,
        "cov_loss": losses.covariance,
        "recon_cosine": metrics.reconstruction_cosine,
        "recon_relative_error": metrics.reconstruction_relative_error,
        "embedding_rank_ratio": metrics.embedding_rank_ratio,
        "target_rank_ratio": metrics.target_rank_ratio,
    }


class CoreModel(nn.Module):
  """Core JAX/Flax node embedding module.

  Wraps EmbedGraph, projections of each node set and featured edge set to the
  GNN dimension, and the self-supervised layer.
  """

  config: CoreModelConfig
  schema: schema_lib.GraphSchema

  def setup(self) -> None:
    self.embed_graph = self.config.embed_graph.make(
        schema=self.schema, name="embed_graph"
    )
    self.drop_feature_values = self.config.drop_feature_values.make(
        name="drop_feature_values"
    )
    projected_schema = self.config.projected_schema(self.schema)
    self.pre_mlps = {
        nodeset_name: self.config.pre_mlp.make(name=f"pre_mlp_{nodeset_name}")
        for nodeset_name in projected_schema.node_sets
    }
    self.pre_mlps_edge = {
        edgeset_name: self.config.pre_mlp.make(
            name=f"pre_mlp_edge_{edgeset_name}"
        )
        for edgeset_name, edgeset_schema in projected_schema.edge_sets.items()
        if graphmae_lib.EMBEDDING_FEATURE in edgeset_schema.features
    }
    self.algorithm = self.config.algorithm.make(
        schema=projected_schema, name="algorithm", feature_schema=self.schema
    )

  def _embed_features(
      self,
      graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      seed_node_idxs: jax.Array,
      training: bool,
  ) -> jax_in_memory_graph_lib.JaxInMemoryGraph:
    """Embeds raw features and projects each set to the GNN dimension."""
    embedded = self.embed_graph(graph, training=training)
    embedded = self.drop_feature_values(
        embedded, seed_node_idxs, training=training
    )
    new_node_sets = {}
    for nodeset_name in self.schema.node_sets:
      nodeset_value = embedded.node_sets[nodeset_name]
      proj = self.pre_mlps[nodeset_name](
          nodeset_value.features[graphmae_lib.EMBEDDING_FEATURE],
          training=training,
      )
      new_node_sets[nodeset_name] = jax_in_memory_graph_lib.JaxInMemoryNodeSet(
          num_nodes=nodeset_value.num_nodes,
          features={graphmae_lib.EMBEDDING_FEATURE: proj},
      )
    new_edge_sets = dict(embedded.edge_sets)
    for edgeset_name, pre_mlp_edge in self.pre_mlps_edge.items():
      edgeset_value = embedded.edge_sets[edgeset_name]
      proj = pre_mlp_edge(
          edgeset_value.features[graphmae_lib.EMBEDDING_FEATURE],
          training=training,
      )
      new_edge_sets[edgeset_name] = jax_in_memory_graph_lib.JaxInMemoryEdgeSet(
          adjacency=edgeset_value.adjacency,
          features={graphmae_lib.EMBEDDING_FEATURE: proj},
      )
    return jax_in_memory_graph_lib.JaxInMemoryGraph(
        node_sets=new_node_sets,
        edge_sets=new_edge_sets,
    )

  def __call__(self, batch: Batch, training: bool) -> Any:
    log.info("...Tracing model")
    graph, seed_node_idxs = batch
    embedded_graph = self._embed_features(
        graph, seed_node_idxs, training=training
    )
    return self.algorithm(
        (embedded_graph, seed_node_idxs), feature_graph=graph, training=training
    )

  def embed(
      self, batch: Batch, training: bool = False
  ) -> jax.Array:
    """Returns encoder node embeddings of shape `[S, D]` for the seed nodes."""
    log.info("...Tracing inference model")
    graph, seed_node_idxs = batch
    embedded_graph = self._embed_features(
        graph, seed_node_idxs, training=training
    )
    all_embeddings = self.algorithm.embed(embedded_graph, training=training)
    return all_embeddings[seed_node_idxs]

  def predict_reconstruction_errors(
      self,
      embeddings: jax.Array,
      *,
      feature_graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
      seed_node_idxs: jax.Array,
  ) -> jax.Array:
    """Returns per-node GraphDAE reconstruction errors of shape [S]."""
    if not isinstance(self.algorithm, graphdae.GraphDAE):
      raise ValueError(
          "Per-node reconstruction errors are only supported for GraphDAE"
          f" models, got {type(self.algorithm).__name__}."
      )
    return self.algorithm.predict_reconstruction_errors(
        embeddings, feature_graph=feature_graph, seed_idxs=seed_node_idxs
    )

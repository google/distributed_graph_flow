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

"""The edge prediction model."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import dataclasses
import functools
import math
import os
from typing import Any, Literal

import dataclasses_json
from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import padding as padding_data_lib
from dgf.src.data import schema as schema_lib
from dgf.src.data import statistics as statistics_lib
from dgf.src.data import tf_in_memory_graph as tf_in_memory_graph_lib
from dgf.src.generate import edge_neighbor_generator as edge_neighbor_generator_lib
from dgf.src.io import jax as jax_lib
from dgf.src.io import tf as io_tf_lib
from dgf.src.learning.ten_lines import common
from dgf.src.learning.ten_lines import evaluation
from dgf.src.learning.ten_lines import link_prediction_core_model
from dgf.src.learning.ten_lines import link_prediction_dataset
from dgf.src.learning.ten_lines import report
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.transform import schema as schema_transform_lib
from dgf.src.util import log
from dgf.src.util import temporal as temporal_util
from dgf.src.util import util
from dgf.src.util import util_ext
from dgf.src.util.weak_dep.weak_dep_tensorflow import tf
import jax

if tf.is_available():
  from jax.experimental import jax2tf
import jax.numpy as jnp
import jaxtyping
import numpy as np
import tqdm

Batch = link_prediction_core_model.Batch
InferenceBatch = link_prediction_core_model.InferenceBatch
CoreModel = link_prediction_core_model.CoreModel
CoreModelConfig = link_prediction_core_model.CoreModelConfig


# TODO(gbm): Populate.
@dataclasses.dataclass
class HParam(common.HParam):
  """Hyperparameters for the LinkPredictionModel."""

  num_negative_nodes: int = 8
  message_passing_on_target_edgeset: bool = True
  negative_edges: Literal["random", "random-walk"] = "random"
  random_walk_num_walks_per_negative: int = 10
  strict_temporal_target_masking: bool = False


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class LinkPredictionTask:
  target_edgeset: str


@dataclasses_json.dataclass_json
@dataclasses.dataclass(kw_only=True)
class TrainingStats:
  num_train_seed_edges: int | None
  num_valid_seed_edges: int | None
  train_duration_seconds: float


@dataclasses_json.dataclass_json
@dataclasses.dataclass(kw_only=True)
class ModelData:
  """All the data of the model. Used for construction and serialization."""

  core_model_config: CoreModelConfig
  task: LinkPredictionTask
  hparams: HParam
  schema: schema_lib.GraphSchema
  source_normalizer_config: normalize_lib.GraphNormalizerConfig
  target_normalizer_config: normalize_lib.GraphNormalizerConfig
  positive_source_padding: padding_data_lib.Padding
  positive_target_padding: padding_data_lib.Padding
  negative_target_padding: padding_data_lib.Padding
  source_feature_stats: statistics_lib.GraphFeatureStatistics
  target_feature_stats: statistics_lib.GraphFeatureStatistics
  source_sampling_plan: sampling_config_lib.SamplingPlan
  target_sampling_plan: sampling_config_lib.SamplingPlan
  training_stats: TrainingStats
  temporal_sampling: bool = False

  nodeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  edgeset_timestamp_features: dict[str, str] = dataclasses.field(
      default_factory=dict
  )
  edge_neighbor_generator: (
      edge_neighbor_generator_lib.EdgeNeighborGeneratorConfig
  ) = edge_neighbor_generator_lib.registry.field(
      default_factory=edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig
  )

  # This field is serialized / deserialized manually.
  model_params: jaxtyping.PyTree | None = dataclasses.field(
      default_factory=lambda: None,
      metadata=dataclasses_json.config(exclude=dataclasses_json.Exclude.ALWAYS),
      repr=False,
  )

  def num_model_weights(self) -> dict[str, int]:
    """Returns a dictionary of the type and number of weights of the model.

    Example:
      {"float32": 435246, "int16": 345345}
    """
    return common.num_model_weights(self.model_params)


@dataclasses.dataclass
class ModelLiveResource:
  """Resources necessary for inference."""

  core_model: CoreModel
  apply_core_model: Callable[[InferenceBatch], jnp.ndarray]
  apply_encoder_source: Callable[[object, jax.Array], jax.Array]
  apply_encoder_target: Callable[[object, jax.Array], jax.Array]
  source_normalized_schema: schema_lib.GraphSchema
  target_normalized_schema: schema_lib.GraphSchema
  source_normalizer: normalize_lib.GraphNormalizer
  target_normalizer: normalize_lib.GraphNormalizer


@dataclasses.dataclass
class BatchPrediction:
  """Prediction yielded by "predict_batch" function.

  Attributes:
    batch_source_node_idxs: The indices of the source nodes.
    batch_target_node_idxs: The indices of the target nodes.
    predictions: The predicted probabilities. A host `np.ndarray` if
      `predict_batch` is called with `to_host=True` (default), and a device
      `jax.Array` otherwise.
  """

  batch_source_node_idxs: np.ndarray
  batch_target_node_idxs: np.ndarray
  predictions: np.ndarray | jax.Array


def _interleave_positives_and_negatives(
    pos_src: np.ndarray,
    pos_trg: np.ndarray,
    neg_trg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Interleaves positive and negative examples for link prediction evaluation.

  The output arrays are structured such that for each positive edge, its
  positive example comes first, followed by its corresponding negative examples.
  This repeats for all positive edges.

  Structure:
  [pos_0, neg_0_0, neg_0_1, ..., pos_1, neg_1_0, neg_1_1, ...]

  Toy Example:
  Inputs:
    pos_src = [1, 2]
    pos_trg = [10, 20]
    neg_trg = [[11, 12], [21, 22]]

  Output:
    full_src = [1,  1,  1,  2,  2,  2]
    full_trg = [10, 11, 12, 20, 21, 22]
               ^--- Edge 0 ---^--- Edge 1 ---^
               Pos  Neg  Neg  Pos  Neg  Neg

  Args:
    pos_src: 1D array of positive source node indices.
    pos_trg: 1D array of positive target node indices.
    neg_trg: 2D array of negative target node indices, shape (num_pos,
      num_negative_nodes).

  Returns:
    A tuple of (full_src, full_trg) arrays.
  """
  num_negative_nodes = neg_trg.shape[1]
  src_expanded = np.expand_dims(pos_src, 1)
  src_repeated = np.repeat(src_expanded, 1 + num_negative_nodes, axis=1)
  full_src = src_repeated.flatten()

  pos_trg_expanded = np.expand_dims(pos_trg, 1)
  full_trg = np.concatenate([pos_trg_expanded, neg_trg], axis=1).flatten()

  return full_src, full_trg


def _separate_positives_and_negatives(
    probs: np.ndarray | jax.Array, examples_per_seed_edge: int
) -> tuple[np.ndarray | jax.Array, np.ndarray | jax.Array]:
  """Separates positive and negative probabilities from a combined array.

  Toy Example:
  Inputs:
    probs = [10, 11, 12, 20, 21, 22]
    examples_per_seed_edge = 3

  Output:
    pos_probs = [10, 20]
    neg_probs = [11, 12, 21, 22]

  Args:
    probs: Combined probabilities array, shape (num_groups *
      examples_per_seed_edge,).
    examples_per_seed_edge: Number of examples per seed edge (1 pos + K neg).

  Returns:
    A tuple of (pos_probs, neg_probs) arrays.
  """
  num_groups = len(probs) // examples_per_seed_edge
  reshaped_probs = probs.reshape(num_groups, examples_per_seed_edge)
  pos_probs = reshaped_probs[:, 0]
  neg_probs = reshaped_probs[:, 1:].flatten()
  return pos_probs, neg_probs


@functools.partial(jax.jit, static_argnames=("examples_per_seed_edge",))
def _sum_ranking_metrics(
    probs: jax.Array, examples_per_seed_edge: int
) -> dict[str, jax.Array]:
  """Computes the sum (over the seed edges) of the ranking metrics.

  Args:
    probs: Combined probabilities array, shape (num_groups *
      examples_per_seed_edge,). See `_separate_positives_and_negatives`.
    examples_per_seed_edge: Number of examples per seed edge (1 pos + K neg).

  Returns:
    The sum (over the seed edges) of the per-seed-edge ranking metrics of
    `evaluation.compute_ranking_metrics`.
  """
  pos_probs, neg_probs = _separate_positives_and_negatives(
      probs, examples_per_seed_edge
  )
  return evaluation.compute_ranking_metrics(  # pyrefly: ignore[bad-return]
      pos_probs, neg_probs, reduction="sum"
  )


def _rename_spec(spec: Any, name: str) -> Any:
  """Returns a copy of a tensor spec with a new name.

  `tf.RaggedTensorSpec`, unlike `tf.TensorSpec`, does not have a name. In this
  case, the spec is returned as is.

  Args:
    spec: A `tf.TensorSpec` or `tf.RaggedTensorSpec`.
    name: The new name of the spec.
  """
  if isinstance(spec, tf.TensorSpec):
    if spec.name is None:
      return spec
    return tf.TensorSpec(shape=spec.shape, dtype=spec.dtype, name=name)
  if isinstance(spec, tf.RaggedTensorSpec):
    return spec
  raise ValueError(f"Unsupported spec type: {type(spec)}")


def _seed_timestamp_kwargs(
    normalizer: normalize_lib.GraphNormalizer,
    merged: in_memory_graph.InMemoryGraph,
    merge_offsets: dict[str, np.ndarray],
    schema: schema_lib.GraphSchema,
    seed_timestamps: np.ndarray | None,
) -> dict[str, dict[str, np.ndarray]]:
  """Builds the `seed_timestamps` kwarg for `normalize_numpy`, if accepted."""
  if "seed_timestamps" not in normalizer.accepted_kwargs:
    return {}
  if seed_timestamps is None:
    raise ValueError(
        "The normalizer requires `seed_timestamps`, but none were provided."
        " Pass `edge_timestamps` (predict) or `node_timestamps`"
        " (predict_embedding)."
    )
  return {
      "seed_timestamps": temporal_util.expand_batch_seed_timestamps(
          sample=merged,
          merge_offsets=merge_offsets,
          schema=schema,
          seed_timestamps=np.asarray(seed_timestamps).reshape(-1),
      )
  }


@jax.jit
def _embeddings_to_probs(
    src_embedding: jax.Array, trg_embedding: jax.Array
) -> jax.Array:
  """Computes edge probabilities from source and target embeddings."""
  return jax.nn.sigmoid(jnp.sum(src_embedding * trg_embedding, axis=-1))


def _pad_seed_offsets(offsets: np.ndarray, padded_size: int) -> jax.Array:
  """Returns seed node offsets zero-padded to padded_size."""
  padded = np.zeros(padded_size, dtype=np.int32)
  padded[: len(offsets)] = offsets
  return jnp.asarray(padded)


@dataclasses.dataclass(frozen=True)
class _PreparedChunk:
  """One sampled and normalized sub-batch ready for JAX inference."""

  graph: jax_in_memory_graph_lib.JaxInMemoryGraph
  offsets: jax.Array
  num_seeds: int


class LinkPredictionModel(common.Model):
  """The user-visible returned model object for edge prediction."""

  def __init__(self, data: ModelData) -> None:
    super().__init__(data)
    self._data = data
    self._live = None

  @classmethod
  def name(cls) -> str:
    return "LinkPrediction"

  def data(self) -> ModelData:
    return self._data

  def _internal_save(self, path: str) -> None:
    common.save_params(self._data.model_params, path)

  def _internal_load(self, path: str) -> None:
    self._data.model_params = common.load_params(path)

  def _extract_serving_schemata(
      self,
  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extracts (instance_schema, prediction_schema) dicts for Vertex AI serving."""
    if not self.metadata.uuid:
      raise ValueError("Model UUID is not set.")
    model_uuid = self.metadata.uuid
    instance_schema = common.schema_to_serving_signature_dict(
        schema_=self.data().schema,
        target_nodeset=None,
        target_edgeset=self.data().task.target_edgeset,
        model_name=self.name(),
        model_uuid=model_uuid,
        source_sampling_plan=self.data().source_sampling_plan,
        target_sampling_plan=self.data().target_sampling_plan,
    )
    prediction_schema = {"type": "number"}
    return instance_schema, prediction_schema

  def describe(self) -> util.RichDisplay:
    """Rich display for colab."""
    tabs = []

    tabs.append((
        "Objective",
        f"""
<table class="dgf-table">
  <tbody>
    <tr><td>Type</td><td>Link prediction model - Predict the probability of an edge.</td></tr>
    <tr><td>Target edgeset</td><td>{self._data.task.target_edgeset}</td></tr>
  </tbody>
</table>
""",
    ))

    training_stats_summary = ""
    if self.metadata.trainig_logs is not None:
      training_stats_summary = f"""
    <tr><td>Number of training seed edges</td><td>{self._data.training_stats.num_train_seed_edges}</td></tr>
    <tr><td>Number of validation seed edges</td><td>{self._data.training_stats.num_valid_seed_edges}</td></tr>
    <tr><td>Training duration</td><td>{util.format_duration(self._data.training_stats.train_duration_seconds)}</td></tr>
"""

    # Reconstruct normalizers to get normalized schemas.
    source_normalizer = self._data.source_normalizer_config.make()
    source_normalized_schema = source_normalizer.output_schema()
    target_normalizer = self._data.target_normalizer_config.make()
    target_normalized_schema = target_normalizer.output_schema()

    common_tabs = report.get_common_tabs(
        hparams=self.data().hparams,
        schemas={
            "Raw": self.data().schema,
            "Source Normalized": source_normalized_schema,
            "Target Normalized": target_normalized_schema,
        },
        sampling_plans={
            "Source": self._data.source_sampling_plan,
            "Target": self._data.target_sampling_plan,
        },
        feature_stats={
            "Source": self._data.source_feature_stats,
            "Target": self._data.target_feature_stats,
        },
        training_logs=self.metadata.trainig_logs,
        training_stats_summary=training_stats_summary,
        padding={
            "Positive Source": self._data.positive_source_padding,
            "Positive Target": self._data.positive_target_padding,
            "Negative Target": self._data.negative_target_padding,
        },
        architecture=self.data().core_model_config.architecture(),
        num_model_weights=common.num_model_weights(self.data().model_params),
        log_messages=self.metadata.captured_logs,
        normalizer_configs={
            "Source": self._data.source_normalizer_config,
            "Target": self._data.target_normalizer_config,
        },
    )

    tabs.extend(common_tabs)

    html = report.html_tabs(tabs)
    return util.RichDisplay(html)

  def _get_live(self) -> ModelLiveResource:
    """Initializes model resources if they are not already live."""
    if self._live is None:
      source_normalizer = self._data.source_normalizer_config.make()
      target_normalizer = self._data.target_normalizer_config.make()

      source_normalized_schema = source_normalizer.output_schema()
      target_normalized_schema = target_normalizer.output_schema()

      core_model = self._data.core_model_config.make(
          source_schema=source_normalized_schema,
          target_schema=target_normalized_schema,
      )

      @jax.jit
      def apply_core_model(batch: InferenceBatch):
        return core_model.apply(
            self._data.model_params, batch, method=core_model.call_inference  # pyrefly: ignore[bad-argument-type]
        )

      @jax.jit
      def apply_encoder_source(graph: object, offset: jax.Array):
        return core_model.apply(
            self._data.model_params,  # pyrefly: ignore[bad-argument-type]
            graph,
            offset,
            method=core_model.call_src_encoder,
        )

      @jax.jit
      def apply_encoder_target(graph: object, offset: jax.Array):
        return core_model.apply(
            self._data.model_params,  # pyrefly: ignore[bad-argument-type]
            graph,
            offset,
            method=core_model.call_trg_encoder,
        )

      self._live = ModelLiveResource(
          core_model=core_model,
          apply_core_model=apply_core_model,
          apply_encoder_source=apply_encoder_source,
          apply_encoder_target=apply_encoder_target,
          source_normalized_schema=source_normalized_schema,
          target_normalized_schema=target_normalized_schema,
          source_normalizer=source_normalizer,
          target_normalizer=target_normalizer,
      )

    return self._live

  def predict(
      self,
      graph: in_memory_graph.InMemoryGraph,
      source_node_idxs: common.SeedNodeIdxs,
      target_node_idxs: common.SeedNodeIdxs,
      *,
      edge_timestamps: np.ndarray | None = None,
      all_combinations: bool = False,
      verbose: int = 2,
  ) -> np.ndarray:
    """Predicts edge probabilities between source and target nodes.

    This function computes scores for edges pointing from source nodes to target
    nodes, and returns them as probabilities in [0, 1].

    Warning: This method creates an in-memory sampling on the graph. This
    operation is costly. When possible, merge different calls to model.predict.

    Usage example:

    ```python
    # Predict probability for edges 0->10 and 1->11
    probs = model.predict(
      graph,
      source_node_idxs=[0, 1],
      target_node_idxs=[10, 11]
    )

    # Predict probability for edges 0->10, 0->11, 0->12
    probs = model.predict(
      graph,
      source_node_idxs=[0],
      target_node_idxs=[10, 11, 12]
    )

    # Predict probability for all pairs of edges between sources [0,1] and
    # targets [10,11,12]: 0->10, 0->11, 0->12, 1->10, 1->11, 1->12
    probs = model.predict(
        graph,
        source_node_idxs=[0, 1],
        target_node_idxs=[10, 11, 12],
        all_combinations=True
    )
    # probs will be shape [2, 3]
    ```

    Args:
      graph: The graph containing nodes and features.
      source_node_idxs: A list of node indices for edge sources.
      target_node_idxs: A list of node indices for edge targets.
      edge_timestamps: Optional timestamps for the evaluated edges.
      all_combinations: If False (default), `len(target_node_idxs)` must be
        divisible by `len(source_node_idxs)`. If `m = len(target_node_idxs) //
        len(source_node_idxs)`, edge `source_node_idxs[i // m] ->
        target_node_idxs[i]` is predicted for each `i`. This covers pairwise
        prediction (`len(sources)==len(targets)`) and one-to-many prediction
        (`len(sources)==1`). If True, predictions are made for all combinations
        of source and target nodes (cartesian product).
      verbose: Verbosity level.

    Returns:
      If `all_combinations` is False, returns an array `p` of shape
      `[len(target_node_idxs)]` with edge probabilities.
      If `all_combinations` is True, returns an array `p` of shape
      `[len(source_node_idxs), len(target_node_idxs)]` with edge probabilities.
    """
    if not all_combinations:
      if len(source_node_idxs) == 0 or len(target_node_idxs) == 0:
        if len(source_node_idxs) != len(target_node_idxs):
          raise ValueError(
              "source_node_idxs and target_node_idxs must both be empty or"
              " both be non-empty when all_combinations=False, got lengths"
              f" {len(source_node_idxs)} and {len(target_node_idxs)}."
          )
      elif len(target_node_idxs) % len(source_node_idxs) != 0:
        raise ValueError(
            "len(target_node_idxs) must be divisible by"
            " len(source_node_idxs) when all_combinations=False"
        )

    prediction_list = []
    for batch in self.predict_batch(
        graph,
        source_node_idxs,
        target_node_idxs,
        all_combinations=all_combinations,
        edge_timestamps=edge_timestamps,
        verbose=verbose,
        to_host=False,
    ):
      prediction_list.append(batch.predictions)

    if prediction_list:
      predictions = np.asarray(jnp.concatenate(prediction_list, axis=0))
    else:
      predictions = np.zeros((0,), dtype=np.float32)

    if all_combinations:
      return predictions.reshape(len(source_node_idxs), len(target_node_idxs))
    else:
      return predictions

  def _sampling_schema(self) -> schema_lib.GraphSchema:
    """Gets the graph schema used by inference samplers."""
    return link_prediction_dataset.sampling_schema(
        self._data.schema,
        self._data.task.target_edgeset,
        mask_target_edgeset=not self._data.hparams.message_passing_on_target_edgeset,
    )

  def _sampler_graph(
      self, graph: in_memory_graph.InMemoryGraph
  ) -> in_memory_graph.InMemoryGraph:
    if (
        self._data.temporal_sampling
        and self._data.hparams.message_passing_on_target_edgeset
        and self._data.hparams.strict_temporal_target_masking
    ):
      edgeset_ts_features = (
          self._data.edgeset_timestamp_features
          or temporal_util.edgeset_timestamp_features(self._data.schema)
      )
      return link_prediction_dataset.strict_causal_target_edgeset_graph(
          graph,
          self._data.task.target_edgeset,
          edgeset_ts_features,
      )
    return graph

  def _build_samplers(
      self, graph: in_memory_graph.InMemoryGraph
  ) -> tuple[in_memory_sampler_lib.Sampler, in_memory_sampler_lib.Sampler]:
    sampler_kwargs = {
        "graph": self._sampler_graph(graph),
        "schema": self._sampling_schema(),
        "batch_size": self._data.hparams.batch_size,
        "edgeset_to_mask": (
            self._data.task.target_edgeset
            if self._data.hparams.message_passing_on_target_edgeset
            and not self._data.temporal_sampling
            else None
        ),
    }
    source_sampler = in_memory_sampler_lib.create_sampler(
        plan=self._data.source_sampling_plan, **sampler_kwargs
    )
    target_sampler = in_memory_sampler_lib.create_sampler(
        plan=self._data.target_sampling_plan, **sampler_kwargs
    )
    return source_sampler, target_sampler

  def _should_cache_normalized_features(
      self,
      graph: in_memory_graph.InMemoryGraph,
      num_examples: int,
      *,
      padded_nodes_per_batch: int,
  ) -> bool:
    """Tests if normalizing the entire graph once is valid and worthwhile."""
    live = self._get_live()
    batch_size = self._data.hparams.batch_size
    has_temporal_node_timestamps = self._data.temporal_sampling and bool(
        temporal_util.nodeset_timestamp_features(self._data.schema)
    )
    has_temporal_edge_features = self._data.temporal_sampling and (
        any(
            es.features
            for es in live.source_normalized_schema.edge_sets.values()
        )
        or any(
            es.features
            for es in live.target_normalized_schema.edge_sets.values()
        )
    )
    if (
        num_examples <= batch_size
        or "seed_timestamps" in live.source_normalizer.accepted_kwargs
        or "seed_timestamps" in live.target_normalizer.accepted_kwargs
        or has_temporal_node_timestamps
        or has_temporal_edge_features
        or temporal_util.schema_has_timeseries_features(self._data.schema)
        or any(
            not graph.node_sets[nodeset_name].num_nodes
            for nodeset_name in self._data.schema.node_sets
        )
    ):
      # Pre-normalizing is either invalid (seed-relative or temporal edge/node
      # features, or empty node sets) or slower than per-batch normalization.
      return False
    num_graph_nodes = sum(
        graph.node_sets[nodeset_name].num_nodes or 0
        for nodeset_name in self._data.schema.node_sets
    )
    num_sampled_nodes = num_examples * padded_nodes_per_batch / batch_size
    return num_sampled_nodes >= num_graph_nodes

  def _prepare_prenormalized_graph(
      self,
      graph: in_memory_graph.InMemoryGraph,
      normalizer: normalize_lib.GraphNormalizer,
      normalized_schema: schema_lib.GraphSchema,
      sampling_schema: schema_lib.GraphSchema,
  ) -> tuple[in_memory_graph.InMemoryGraph, schema_lib.GraphSchema]:
    """Normalizes the full graph once and attaches edge timestamps if needed."""
    norm_graph = normalizer.normalize_numpy(graph)
    sampler_schema = normalized_schema
    if self._data.temporal_sampling:
      # Attach only raw creation timestamps so temporal filtering works without
      # leaking other unnormalized edge features into sampled batches.
      sampler_graph = self._sampler_graph(graph)
      edgeset_ts_features = temporal_util.edgeset_timestamp_features(
          sampling_schema
      )
      temporal_edge_sets = {}
      temporal_edge_schemas = {}
      for edgeset_name, edgeset_schema in sampling_schema.edge_sets.items():
        ts_feature = edgeset_ts_features.get(edgeset_name)
        if ts_feature is not None:
          edge_features = {
              ts_feature: sampler_graph.edge_sets[edgeset_name].features[
                  ts_feature
              ]
          }
          schema_features = {ts_feature: edgeset_schema.features[ts_feature]}
        else:
          edge_features = {}
          schema_features = {}
        temporal_edge_sets[edgeset_name] = in_memory_graph.InMemoryEdgeSet(
            adjacency=sampler_graph.edge_sets[edgeset_name].adjacency,
            features=edge_features,
        )
        temporal_edge_schemas[edgeset_name] = dataclasses.replace(
            edgeset_schema, features=schema_features
        )
      norm_graph = dataclasses.replace(norm_graph, edge_sets=temporal_edge_sets)
      sampler_schema = dataclasses.replace(
          sampler_schema, edge_sets=temporal_edge_schemas
      )
    return norm_graph, sampler_schema

  def _sample_prepared_chunks(
      self,
      sampler: in_memory_sampler_lib.Sampler,
      normalizer: normalize_lib.GraphNormalizer,
      sampling_schema: schema_lib.GraphSchema,
      nodeset_name: str,
      max_seeds: int,
      seed_nodes: np.ndarray,
      seed_timestamps: np.ndarray | None,
      masked_edge_idxs: np.ndarray | None,
      is_normalized: bool,
  ) -> list[_PreparedChunk]:
    """Samples and converts one batch of seeds into JAX inference chunks."""
    chunks: list[_PreparedChunk] = []
    for (
        merged_graph,
        merge_offsets,
        sub_slice,
    ) in sampler.sample_merged_sub_batches(
        seed_nodes,
        seed_timestamps=seed_timestamps,
        masked_edge_idxs=masked_edge_idxs,
        skip_overflow_padding_error=False,
        split_overflow_padding_error=True,
    ):
      if is_normalized:
        if self._data.temporal_sampling:
          # Drop raw creation timestamps attached solely for temporal sampling.
          normalized_graph = dataclasses.replace(
              merged_graph,
              edge_sets={
                  name: dataclasses.replace(edge_set, features={})
                  for name, edge_set in merged_graph.edge_sets.items()
              },
          )
        else:
          normalized_graph = merged_graph
      else:
        sub_ts = (
            seed_timestamps[sub_slice] if seed_timestamps is not None else None
        )
        normalized_graph = normalizer.normalize_numpy(
            merged_graph,
            **_seed_timestamp_kwargs(
                normalizer,
                merged_graph,
                merge_offsets,
                sampling_schema,
                sub_ts,
            ),
        )
      raw_offsets = merge_offsets[nodeset_name][:-1]
      chunks.append(
          _PreparedChunk(
              graph=jax_lib.graph_to_jax_graph(normalized_graph),
              offsets=_pad_seed_offsets(raw_offsets, max_seeds),
              num_seeds=len(raw_offsets),
          )
      )
    return chunks

  def predict_batch(
      self,
      graph: in_memory_graph.InMemoryGraph,
      source_node_idxs: common.SeedNodeIdxs,
      target_node_idxs: common.SeedNodeIdxs,
      all_combinations: bool = False,
      edge_timestamps: np.ndarray | None = None,
      verbose: int = 2,
      source_sampler: in_memory_sampler_lib.Sampler | None = None,
      target_sampler: in_memory_sampler_lib.Sampler | None = None,
      *,
      to_host: bool = True,
  ) -> Iterator[BatchPrediction]:
    """Generates batches of predictions.

    Args:
      graph: The input graph.
      source_node_idxs: The indices of the source nodes.
      target_node_idxs: The indices of the target nodes.
      all_combinations: If true, predict all the source x target combinations.
      edge_timestamps: Optional timestamps of the edges to predict.
      verbose: The verbosity level.
      source_sampler: Optional sampler for the source nodes.
      target_sampler: Optional sampler for the target nodes.
      to_host: If true, the predictions are transferred to the host as
        np.ndarray. If false, the predictions stay on device as jax.Array,
        which avoids a device synchronization at each batch.

    Yields:
      The batches of predictions.
    """
    live = self._get_live()

    np_source_node_idxs = np.asarray(source_node_idxs)
    np_target_node_idxs = np.asarray(target_node_idxs)

    mask_edges = (
        self._data.hparams.message_passing_on_target_edgeset
        and not self._data.temporal_sampling
    )
    edge_lookup = None
    target_edgeset = self._data.task.target_edgeset
    if mask_edges:
      edge_set = graph.edge_sets[target_edgeset]
      edge_lookup = util_ext.CreateEdgeIndexer(edge_set.adjacency)

    if all_combinations:
      grid = np.meshgrid(
          np_source_node_idxs, np_target_node_idxs, indexing="ij"
      )
      flat_sources = grid[0].flatten()
      flat_targets = grid[1].flatten()
      num_examples = len(flat_sources)
      if edge_timestamps is not None:
        assert edge_timestamps.shape == (
            len(np_source_node_idxs),
            len(np_target_node_idxs),
        )
        flat_timestamps = edge_timestamps.flatten()
      else:
        flat_timestamps = None
    else:
      num_examples = len(np_target_node_idxs)
      m = (
          num_examples // len(np_source_node_idxs)
          if len(np_source_node_idxs)
          else 0
      )
      flat_sources = np.repeat(np_source_node_idxs, m)
      flat_targets = np_target_node_idxs
      if edge_timestamps is not None:
        assert edge_timestamps.shape == (num_examples,)
        flat_timestamps = edge_timestamps
      else:
        flat_timestamps = None

    if self._data.temporal_sampling and edge_timestamps is None:
      raise ValueError(
          "`edge_timestamps` must be provided in `predict()` /"
          " `predict_batch()` when `temporal_sampling=True`."
      )

    source_nodeset = self._data.schema.edge_sets[target_edgeset].source
    target_nodeset = self._data.schema.edge_sets[target_edgeset].target
    batch_size = self._data.hparams.batch_size
    source_padding = self._data.positive_source_padding
    target_padding = self._data.positive_target_padding

    padded_nodes_per_batch = sum(
        node_pad.num_nodes or 0
        for node_pad in source_padding.node_sets.values()
    ) + sum(
        node_pad.num_nodes or 0
        for node_pad in target_padding.node_sets.values()
    )

    assert (source_sampler is None) == (target_sampler is None)
    sampling_schema = self._sampling_schema()
    is_normalized = False
    if source_sampler is None:
      is_normalized = self._should_cache_normalized_features(
          graph,
          num_examples,
          padded_nodes_per_batch=padded_nodes_per_batch,
      )
      if is_normalized:
        # Normalize the full graph once so the sampler gathers ready features.
        src_norm_graph, src_sampler_schema = self._prepare_prenormalized_graph(
            graph,
            live.source_normalizer,
            live.source_normalized_schema,
            sampling_schema,
        )
        if link_prediction_dataset.normalizer_configs_equal(
            self._data.source_normalizer_config,
            self._data.target_normalizer_config,
        ):
          trg_norm_graph = src_norm_graph
          trg_sampler_schema = src_sampler_schema
        else:
          trg_norm_graph, trg_sampler_schema = (
              self._prepare_prenormalized_graph(
                  graph,
                  live.target_normalizer,
                  live.target_normalized_schema,
                  sampling_schema,
              )
          )
        edgeset_to_mask = target_edgeset if mask_edges else None
        padded_src_sampler = in_memory_sampler_lib.create_sampler(
            graph=src_norm_graph,
            plan=self._data.source_sampling_plan,
            schema=src_sampler_schema,
            batch_size=batch_size,
            edgeset_to_mask=edgeset_to_mask,
            padding=source_padding,
        )
        if (
            trg_norm_graph is src_norm_graph
            and self._data.source_sampling_plan
            == self._data.target_sampling_plan
            and trg_sampler_schema == src_sampler_schema
        ):
          # Share the C++ adjacency index when source and target views match.
          padded_trg_sampler = padded_src_sampler.with_padding(target_padding)
        else:
          padded_trg_sampler = in_memory_sampler_lib.create_sampler(
              graph=trg_norm_graph,
              plan=self._data.target_sampling_plan,
              schema=trg_sampler_schema,
              batch_size=batch_size,
              edgeset_to_mask=edgeset_to_mask,
              padding=target_padding,
          )
      else:
        source_sampler, target_sampler = self._build_samplers(graph)
        padded_src_sampler = source_sampler.with_padding(source_padding)
        padded_trg_sampler = target_sampler.with_padding(target_padding)
    else:
      assert target_sampler is not None
      padded_src_sampler = source_sampler.with_padding(source_padding)
      padded_trg_sampler = target_sampler.with_padding(target_padding)

    max_seeds = max(1, batch_size)

    generator = util.batch_indices_generator(
        np.arange(num_examples),
        batch_size=batch_size,
        drop_remainder=False,
        shuffle=False,
    )
    if verbose >= 2:
      generator = tqdm.tqdm(
          generator,
          desc="Inference",
          total=util.num_batches(
              num_examples,
              batch_size=batch_size,
              drop_remainder=False,
          ),
      )

    def _generate_prepared_batches():
      for batch_indices in generator:
        batch_src = flat_sources[batch_indices]
        batch_trg = flat_targets[batch_indices]
        batch_timestamps = (
            flat_timestamps[batch_indices]
            if flat_timestamps is not None
            else None
        )
        masked_edge_idxs = None
        if mask_edges:
          assert edge_lookup is not None
          queries = np.stack([batch_src, batch_trg], axis=0)
          masked_edge_idxs = edge_lookup.query_array(queries)

        src_chunks = self._sample_prepared_chunks(
            padded_src_sampler,
            live.source_normalizer,
            sampling_schema,
            source_nodeset,
            max_seeds,
            batch_src,
            batch_timestamps,
            masked_edge_idxs,
            is_normalized,
        )
        trg_chunks = self._sample_prepared_chunks(
            padded_trg_sampler,
            live.target_normalizer,
            sampling_schema,
            target_nodeset,
            max_seeds,
            batch_trg,
            batch_timestamps,
            masked_edge_idxs,
            is_normalized,
        )
        yield batch_src, batch_trg, src_chunks, trg_chunks

    for (
        batch_src,
        batch_trg,
        src_chunks,
        trg_chunks,
    ) in util.prefetch_iterator(_generate_prepared_batches(), prefetch_size=2):
      if len(src_chunks) == 1 and len(trg_chunks) == 1:
        # Both sides fit in one padded batch; score in a single core-model call.
        src_chunk = src_chunks[0]
        trg_chunk = trg_chunks[0]
        # The model prints info messages when it is traced.
        with log.silence_info(verbose == 0):
          logits = live.apply_core_model(
              InferenceBatch(
                  source_graph=src_chunk.graph,
                  target_graph=trg_chunk.graph,
                  source_offset=src_chunk.offsets,
                  target_offset=trg_chunk.offsets,
              )
          )[: src_chunk.num_seeds]
        predictions = jax.nn.sigmoid(logits)
      else:
        # At least one side split on padding overflow; encode chunks separately.
        with log.silence_info(verbose == 0):
          src_embs = [
              live.apply_encoder_source(chunk.graph, chunk.offsets)[
                  : chunk.num_seeds
              ]
              for chunk in src_chunks
          ]
          trg_embs = [
              live.apply_encoder_target(chunk.graph, chunk.offsets)[
                  : chunk.num_seeds
              ]
              for chunk in trg_chunks
          ]
        src_embedding = (
            src_embs[0]
            if len(src_embs) == 1
            else jnp.concatenate(src_embs, axis=0)
        )
        trg_embedding = (
            trg_embs[0]
            if len(trg_embs) == 1
            else jnp.concatenate(trg_embs, axis=0)
        )
        predictions = _embeddings_to_probs(src_embedding, trg_embedding)
      if to_host:
        predictions = np.asarray(predictions)

      yield BatchPrediction(
          batch_source_node_idxs=batch_src,
          batch_target_node_idxs=batch_trg,
          predictions=predictions,
      )

  def predict_embedding(
      self,
      graph: in_memory_graph.InMemoryGraph,
      node_idxs: common.SeedNodeIdxs,
      encoder: Literal["source", "target"],
      *,
      node_timestamps: np.ndarray | None = None,
      verbose: int = 2,
  ) -> np.ndarray:
    """Predicts node embeddings for source or target sides.

    Computes the latent representations (embeddings) of the specified
    node_idxs. The encoder argument determines whether the embeddings are
    generated using the "source" or "target" encoder of the model.

    Usage example:

    ```python

    model = dgf.learning.train_link_model(..., node_embedding_dim=128)

    # Predict the embeddings of source nodes 0 and 1
    emb_src = model.predict_embedding(graph, [0, 1], encoder="source")
    # Shape: [2, embedding_dim]

    # Predict the embeddings of target nodes 10 and 11
    emb_trg = model.predict_embedding(graph, [10, 11], encoder="target")
    # Shape: [2, embedding_dim]

    # If the model uses a dot product for link prediction, the raw scores
    # for the pairs (0 -> 10) and (1 -> 11) can be computed by:
    proba = jax.nn.sigmoid(jnp.sum(emb_src * emb_trg, axis=-1))
    # Shape: [2]

    # This proba contains the predicted probability for the edge
    # source 0 -> target 10 and source 1 -> target 11.
    ```

    Args:
      graph: The graph containing nodes and features.
      node_idxs: A list of node indices for which to predict the embedding.
      encoder: Whether to predict the embedding using the "source" or "target"
        encoder of the model. Must be one of {"source", "target"}.
      node_timestamps: Optional timestamps for the evaluated nodes.
      verbose: Verbosity level.

    Returns:
      An array e of shape [len(node_idxs), embedding_dim] with node
      embeddings.
    """
    live = self._get_live()
    np_node_idxs = np.asarray(node_idxs)
    batch_size = self._data.hparams.batch_size

    if encoder == "source":
      sampling_plan = self._data.source_sampling_plan
      padding = self._data.positive_source_padding
      normalizer = live.source_normalizer
      normalized_schema = live.source_normalized_schema
      apply_fn = live.apply_encoder_source
      nodeset = self._data.schema.edge_sets[
          self._data.task.target_edgeset
      ].source
    elif encoder == "target":
      sampling_plan = self._data.target_sampling_plan
      padding = self._data.positive_target_padding
      normalizer = live.target_normalizer
      normalized_schema = live.target_normalized_schema
      apply_fn = live.apply_encoder_target
      nodeset = self._data.schema.edge_sets[
          self._data.task.target_edgeset
      ].target
    else:
      raise ValueError(f"Invalid encoder: {encoder}")

    flat_node_timestamps = None
    if node_timestamps is not None:
      if node_timestamps.shape != (len(np_node_idxs),):
        raise ValueError(
            "node_timestamps must have shape"
            f" ({len(np_node_idxs)},), got {node_timestamps.shape}."
        )
      flat_node_timestamps = node_timestamps
    elif self._data.temporal_sampling:
      if nodeset not in self._data.nodeset_timestamp_features:
        raise ValueError(
            "Cannot perform temporal sampling during embedding prediction"
            f" because node set '{nodeset}' has no creation timestamp feature."
            " Please provide node_timestamps in predict_embedding()."
        )
      ts_feature = self._data.nodeset_timestamp_features[nodeset]
      flat_node_timestamps = graph.node_sets[nodeset].features[ts_feature][
          np_node_idxs
      ]

    if len(np_node_idxs) == 0:
      return np.zeros(
          (0, self._data.hparams.node_embedding_dim), dtype=np.float32
      )

    padded_nodes_per_batch = sum(
        node_pad.num_nodes or 0 for node_pad in padding.node_sets.values()
    )
    is_normalized = self._should_cache_normalized_features(
        graph,
        len(np_node_idxs),
        padded_nodes_per_batch=padded_nodes_per_batch,
    )
    sampling_schema = self._sampling_schema()
    if is_normalized:
      # Normalize the full graph once so the sampler gathers ready features.
      sampler_graph, sampler_schema = self._prepare_prenormalized_graph(
          graph, normalizer, normalized_schema, sampling_schema
      )
    else:
      sampler_graph, sampler_schema = (
          self._sampler_graph(graph),
          sampling_schema,
      )
    sampler = in_memory_sampler_lib.create_sampler(
        plan=sampling_plan,
        graph=sampler_graph,
        schema=sampler_schema,
        batch_size=batch_size,
        padding=padding,
    )

    max_seeds = max(1, batch_size)
    generator = util.batch_indices_generator(
        np.arange(len(np_node_idxs)),
        batch_size=batch_size,
        drop_remainder=False,
        shuffle=False,
    )
    if verbose >= 2:
      generator = tqdm.tqdm(
          generator,
          desc=f"Embedding ({encoder})",
          total=util.num_batches(
              len(np_node_idxs),
              batch_size=batch_size,
              drop_remainder=False,
          ),
      )

    embeddings_list = []
    for batch_indices in generator:
      nodes = np_node_idxs[batch_indices]
      seed_timestamps = (
          flat_node_timestamps[batch_indices]
          if flat_node_timestamps is not None
          else None
      )
      for chunk in self._sample_prepared_chunks(
          sampler,
          normalizer,
          sampling_schema,
          nodeset,
          max_seeds,
          nodes,
          seed_timestamps,
          None,
          is_normalized,
      ):
        embeddings_list.append(
            apply_fn(chunk.graph, chunk.offsets)[: chunk.num_seeds]
        )

    return np.asarray(jnp.concatenate(embeddings_list, axis=0))

  def to_tensorflow_function(
      self,
      encoder: Literal["source", "target", "both"] = "both",
      *,
      input_format: common.TFFunctionInputFormat | str | None = None,
      consume_tf_graph_dict: bool | None = None,
  ) -> tf.Module:
    """Exports the model as a TensorFlow function without the sampling step.

    This method creates a TensorFlow function that encapsulates the model's
    normalization and core prediction logic. It is designed to be used with
    pre-sampled subgraphs.

    Usage example:

    ```python
    # Export the full model (both source and target encoders)
    tf_predict_fn = model.to_tensorflow_function(encoder="both")

    # Pre-sampled and converted TF graphs
    tf_source_graph = dgf.io.graph_to_tf_graph(source_sample, schema)
    tf_target_graph = dgf.io.graph_to_tf_graph(target_sample, schema)

    # Predict probability for edge between source node 0 (in source_graph)
    # and target node 0 (in target_graph)
    probs = tf_predict_fn(
        source_graph=tf_source_graph,
        target_graph=tf_target_graph,
        source_seed_node_idxs=tf.constant([0]),
        target_seed_node_idxs=tf.constant([0]),
    )

    # Export only the source encoder
    tf_src_encoder = model.to_tensorflow_function(encoder="source")
    src_embeddings = tf_src_encoder(
        graph=tf_source_graph,
        seed_node_idxs=tf.constant([0]),
    )
    ```

    Args:
      encoder: Which part of the model to export. - "source": Export the source
        encoder. Returns source embeddings. - "target": Export the target
        encoder. Returns target embeddings. - "both": Export the full model.
        Returns edge probabilities.
      input_format: Format of the inputs consumed by the returned TensorFlow
        function. See `dgf.learning.TFFunctionInputFormat`. With
        `TF_GRAPH_DICT`, the returned TensorFlow function expects flat
        dictionaries representing the graphs instead of `TFInMemoryGraph`
        objects. For `encoder="both"`, the keys in the dictionary must be
        prefixed with `source_` and `target_` respectively.
        `SERIALIZED_TFGNN_GRAPHS` is not supported: a link prediction model
        consumes two graph samples per prediction while a TF GNN Graph Sample
        only contains one graph. Defaults to `TF_GRAPH`.
      consume_tf_graph_dict: Deprecated. Use `input_format` instead.
        `consume_tf_graph_dict=True` is equivalent to
        `input_format="TF_GRAPH_DICT"`, and `consume_tf_graph_dict=False` is
        equivalent to `input_format="TF_GRAPH"`.

    Returns:
      A `tf.Module` with a `__call__` method.
    """
    input_format = common.resolve_tf_function_input_format(
        input_format, consume_tf_graph_dict
    )
    if input_format == common.TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS:
      raise ValueError(
          "The input format"
          f" {common.TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS.value} is"
          " not supported by link prediction models: a prediction requires two"
          " graph samples (source and target) while a TF GNN Graph Sample only"
          " contains one graph. Use"
          f" {common.TFFunctionInputFormat.TF_GRAPH_DICT.value} or"
          f" {common.TFFunctionInputFormat.TF_GRAPH.value} instead."
      )
    consume_tf_graph_dict = (
        input_format == common.TFFunctionInputFormat.TF_GRAPH_DICT
    )

    live = self._get_live()
    schema = self.data().schema
    if consume_tf_graph_dict:
      # The serving format only consumes the model inputs.
      schema = schema_transform_lib.drop_primary_id_features_from_schema(schema)

    graph_spec = io_tf_lib.schema_to_spec(schema)
    graph_dict_spec = io_tf_lib.schema_to_dict_spec(schema)
    seed_node_idxs_spec = tf.TensorSpec(
        shape=[None], dtype=tf.int32, name="seed_node_idxs"
    )

    edgeset_schema = schema.edge_sets[self._data.task.target_edgeset]

    def make_single_encoder_wrapper(
        tf_apply_fn,
        normalizer: normalize_lib.GraphNormalizer,
        padding: padding_data_lib.Padding,
        target_nodeset: str,
    ) -> tf.Module:
      # Inputs are padded to static shapes to avoid jax2tf shape assertions.
      tf_apply = jax2tf.convert(
          tf_apply_fn,
          native_serialization_platforms=["cpu", "cuda"],
      )
      max_num_seed_nodes = padding.node_sets[target_nodeset].num_nodes
      assert max_num_seed_nodes is not None

      class TfPredictWrapperBase(tf.Module):

        def __init__(
            self,
            name: str,
            tf_apply,
            normalizer: normalize_lib.GraphNormalizer,
            schema: schema_lib.GraphSchema,
            padding: padding_data_lib.Padding,
        ):
          super().__init__(name=name)
          self._tf_apply = tf_apply
          self._normalizer = normalizer
          self._schema = schema
          self._padding = padding
          self._normalizer_tf_resources = normalizer.tensorflow_resources()

        def _predict(
            self,
            graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            seed_node_idxs: tf.Tensor,
        ) -> tf.Tensor:
          padded_graph = merge_lib.pad_graph_tensorflow(
              graph, self._schema, self._padding
          )
          normalized_graph = self._normalizer.normalize_tensorflow(padded_graph)
          jax_graph = jax_lib.graph_to_jax_graph(
              normalized_graph, cast_arrays=False
          )
          embeddings = self._tf_apply(
              jax_graph,
              common.pad_seed_idxs_tensorflow(
                  seed_node_idxs, max_num_seed_nodes
              ),
          )
          return embeddings[: tf.shape(seed_node_idxs)[0]]

      class TfPredictWrapperTFGraph(TfPredictWrapperBase):

        def __init__(self, tf_apply, normalizer, schema, padding):
          super().__init__(
              "TfPredictWrapperTFGraph", tf_apply, normalizer, schema, padding
          )

        @tf.function(
            autograph=False,
            input_signature=[graph_spec, seed_node_idxs_spec],
        )
        def __call__(
            self,
            graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            seed_node_idxs: tf.Tensor,
        ) -> tf.Tensor:
          return self._predict(graph, seed_node_idxs)

      class TfPredictWrapperTFGraphDict(TfPredictWrapperBase):

        def __init__(self, tf_apply, normalizer, schema, padding):
          super().__init__(
              "TfPredictWrapperTFGraphDict",
              tf_apply,
              normalizer,
              schema,
              padding,
          )

        @tf.function(autograph=False)
        def __call__(
            self,
            **kwargs,
        ) -> tf.Tensor:
          seed_node_idxs = kwargs.pop("seed_node_idxs")
          graph = io_tf_lib.tf_graph_dict_to_tf_graph(kwargs)
          return self._predict(graph, seed_node_idxs)

      wrapper_class = (
          TfPredictWrapperTFGraphDict
          if consume_tf_graph_dict
          else TfPredictWrapperTFGraph
      )
      wrapper = wrapper_class(tf_apply, normalizer, schema, padding)

      if consume_tf_graph_dict:
        spec_kwargs = dict(graph_dict_spec)
        spec_kwargs["seed_node_idxs"] = seed_node_idxs_spec
        wrapper.__call__ = wrapper.__call__.get_concrete_function(**spec_kwargs)

      return wrapper

    if encoder == "source":
      return make_single_encoder_wrapper(
          live.apply_encoder_source,
          live.source_normalizer,
          self._data.positive_source_padding,
          edgeset_schema.source,
      )
    elif encoder == "target":
      return make_single_encoder_wrapper(
          live.apply_encoder_target,
          live.target_normalizer,
          self._data.positive_target_padding,
          edgeset_schema.target,
      )
    elif encoder == "both":
      source_padding = self._data.positive_source_padding
      target_padding = self._data.positive_target_padding
      max_source_nodes = source_padding.node_sets[
          edgeset_schema.source
      ].num_nodes
      max_target_nodes = target_padding.node_sets[
          edgeset_schema.target
      ].num_nodes
      assert max_source_nodes is not None and max_target_nodes is not None
      max_num_seed_edges = max(
          self._data.hparams.batch_size, max_source_nodes, max_target_nodes
      )

      # Inputs are padded to static shapes to avoid jax2tf shape assertions.
      tf_apply = jax2tf.convert(
          live.apply_core_model,
          native_serialization_platforms=["cpu", "cuda"],
      )

      class TfPredictWrapperBase(tf.Module):

        def __init__(
            self,
            name: str,
            tf_apply,
            source_normalizer: normalize_lib.GraphNormalizer,
            target_normalizer: normalize_lib.GraphNormalizer,
            schema: schema_lib.GraphSchema,
            source_padding: padding_data_lib.Padding,
            target_padding: padding_data_lib.Padding,
        ):
          super().__init__(name=name)
          self._tf_apply = tf_apply
          self._source_normalizer = source_normalizer
          self._target_normalizer = target_normalizer
          self._schema = schema
          self._source_padding = source_padding
          self._target_padding = target_padding
          combined_resources = []
          seen_resource_ids = set()
          for res in (
              source_normalizer.tensorflow_resources()
              + target_normalizer.tensorflow_resources()
          ):
            if id(res) not in seen_resource_ids:
              seen_resource_ids.add(id(res))
              combined_resources.append(res)
          self._normalizer_tf_resources = combined_resources

        def _predict(
            self,
            source_graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            target_graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            source_seed_idxs: tf.Tensor,
            target_seed_idxs: tf.Tensor,
        ) -> tf.Tensor:
          padded_source = merge_lib.pad_graph_tensorflow(
              source_graph, self._schema, self._source_padding
          )
          normalized_source = self._source_normalizer.normalize_tensorflow(
              padded_source
          )
          jax_source = jax_lib.graph_to_jax_graph(
              normalized_source, cast_arrays=False
          )

          padded_target = merge_lib.pad_graph_tensorflow(
              target_graph, self._schema, self._target_padding
          )
          normalized_target = self._target_normalizer.normalize_tensorflow(
              padded_target
          )
          jax_target = jax_lib.graph_to_jax_graph(
              normalized_target, cast_arrays=False
          )

          batch = InferenceBatch(
              source_graph=jax_source,
              target_graph=jax_target,
              source_offset=common.pad_seed_idxs_tensorflow(
                  source_seed_idxs, max_num_seed_edges
              ),
              target_offset=common.pad_seed_idxs_tensorflow(
                  target_seed_idxs, max_num_seed_edges
              ),
          )
          logits = self._tf_apply(batch)[: tf.shape(source_seed_idxs)[0]]
          return tf.math.sigmoid(logits)

      source_seed_node_idxs_spec = tf.TensorSpec(
          shape=[None], dtype=tf.int32, name="source_seed_node_idxs"
      )
      target_seed_node_idxs_spec = tf.TensorSpec(
          shape=[None], dtype=tf.int32, name="target_seed_node_idxs"
      )

      class TfPredictWrapperTFGraph(TfPredictWrapperBase):

        def __init__(
            self,
            tf_apply,
            source_normalizer,
            target_normalizer,
            schema,
            source_padding,
            target_padding,
        ):
          super().__init__(
              "TfPredictWrapperTFGraph",
              tf_apply,
              source_normalizer,
              target_normalizer,
              schema,
              source_padding,
              target_padding,
          )

        @tf.function(
            autograph=False,
            input_signature=[
                graph_spec,
                graph_spec,
                source_seed_node_idxs_spec,
                target_seed_node_idxs_spec,
            ],
        )
        def __call__(
            self,
            source_graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            target_graph: tf_in_memory_graph_lib.TFInMemoryGraph,
            source_seed_node_idxs: tf.Tensor,
            target_seed_node_idxs: tf.Tensor,
        ) -> tf.Tensor:
          return self._predict(
              source_graph,
              target_graph,
              source_seed_node_idxs,
              target_seed_node_idxs,
          )

      class TfPredictWrapperTFGraphDict(TfPredictWrapperBase):

        def __init__(
            self,
            tf_apply,
            source_normalizer,
            target_normalizer,
            schema,
            source_padding,
            target_padding,
        ):
          super().__init__(
              "TfPredictWrapperTFGraphDict",
              tf_apply,
              source_normalizer,
              target_normalizer,
              schema,
              source_padding,
              target_padding,
          )

        @tf.function(autograph=False)
        def __call__(
            self,
            **kwargs,
        ) -> tf.Tensor:
          source_seed_node_idxs = kwargs.pop("source_seed_node_idxs")
          target_seed_node_idxs = kwargs.pop("target_seed_node_idxs")

          source_kwargs = {}
          target_kwargs = {}
          for k, v in kwargs.items():
            if k.startswith("source_"):
              source_kwargs[k[len("source_") :]] = v
            elif k.startswith("target_"):
              target_kwargs[k[len("target_") :]] = v
            else:
              raise ValueError(f"Unexpected key: {k}")

          source_graph = io_tf_lib.tf_graph_dict_to_tf_graph(source_kwargs)
          target_graph = io_tf_lib.tf_graph_dict_to_tf_graph(target_kwargs)
          return self._predict(
              source_graph,
              target_graph,
              source_seed_node_idxs,
              target_seed_node_idxs,
          )

      wrapper_class = (
          TfPredictWrapperTFGraphDict
          if consume_tf_graph_dict
          else TfPredictWrapperTFGraph
      )
      wrapper = wrapper_class(
          tf_apply,
          live.source_normalizer,
          live.target_normalizer,
          schema,
          source_padding,
          target_padding,
      )

      if consume_tf_graph_dict:
        spec_kwargs = {}
        for spec_name, spec in graph_dict_spec.items():
          spec_kwargs[f"source_{spec_name}"] = _rename_spec(
              spec, f"source_{spec_name}"
          )
          spec_kwargs[f"target_{spec_name}"] = _rename_spec(
              spec, f"target_{spec_name}"
          )
        spec_kwargs["source_seed_node_idxs"] = source_seed_node_idxs_spec
        spec_kwargs["target_seed_node_idxs"] = target_seed_node_idxs_spec
        wrapper.__call__ = wrapper.__call__.get_concrete_function(**spec_kwargs)

      return wrapper
    else:
      raise ValueError(f"Invalid encoder: {encoder}")

  def to_tensorflow_saved_model(
      self,
      path: str,
      *,
      encoder: Literal["source", "target", "both"] = "both",
      input_format: common.TFFunctionInputFormat | str = (
          common.TFFunctionInputFormat.TF_GRAPH_DICT
      ),
      output_name: str = common.DEFAULT_TF_SAVED_MODEL_OUTPUT_NAME,
  ) -> None:
    """Exports the model as a TensorFlow SavedModel without the sampling step.

    The SavedModel has a single signature, "serving_default", returning a
    dictionary with a single item named `output_name`. Depending on `encoder`,
    this item contains the source node embeddings ("source"), the target node
    embeddings ("target"), or the edge probabilities ("both").

    The inputs of the signature are the ones of the function returned by
    `to_tensorflow_function`, except that TensorFlow lowercases their names.
    With `encoder="both"`, the inputs of the source and target graphs are
    prefixed with `source_` and `target_` respectively. With the `TF_GRAPH`
    input format, the inputs of the signature are flattened and anonymous:
    Instead, call the loaded SavedModel directly with the same arguments as the
    function returned by `to_tensorflow_function`. The `SERIALIZED_TFGNN_GRAPHS`
    input format is not supported.

    Usage example:

    ```python
    model = dgf.learning.train_link_model(...)
    model.to_tensorflow_saved_model("/tmp/saved_model", encoder="source")

    loaded = tf.saved_model.load("/tmp/saved_model")
    tf_graph_dict = dgf.convert.tf_graph_to_tf_graph_dict(
        dgf.convert.graph_to_tf_graph(source_sample, schema)
    )
    embeddings = loaded.signatures["serving_default"](
        **{key.lower(): value for key, value in tf_graph_dict.items()},
        seed_node_idxs=tf.constant([0]),
    )["predictions"]
    ```

    Args:
      path: Directory where the SavedModel is written.
      encoder: Which part of the model to export: "source" (source encoder),
        "target" (target encoder), or "both" (full model). Defaults to "both".
      input_format: Format of the inputs of the signature. See
        `dgf.learning.TFFunctionInputFormat` and `to_tensorflow_function`.
        Defaults to `TF_GRAPH_DICT`.
      output_name: Name of the output of the signature.
    """
    tf_module = self.to_tensorflow_function(encoder, input_format=input_format)
    common.save_tf_module_as_saved_model(tf_module, path, output_name)

  def evaluate(
      self,
      graph: in_memory_graph.InMemoryGraph,
      num_eval_steps: int | None = 10_000,
      *,
      seed_edge_idxs: common.SeedNodeIdxs | None = None,
      verbose: int = 2,
      random_seed: int | None = None,
      num_negative_nodes: int | None = None,
  ) -> evaluation.Evaluation:
    """Evaluates the model on a given graph.

    Args:
      graph: The input graph data.
      num_eval_steps: Maximum number of evaluation batches to run.
      seed_edge_idxs: Indices of the seed edges within the target edgeset to
        evaluate. If None, all edges in the target edgeset are used.
      verbose: The verbosity level.
      random_seed: Random seed to select the seed edges.
      num_negative_nodes: Number of negative target nodes to sample for each
        edge. If None, use the value from the model's hyperparameters.

    Returns:
      An `evaluation.Evaluation` object containing the evaluation results.
    """

    target_edgeset = self._data.task.target_edgeset
    num_edges = graph.edge_sets[target_edgeset].num_edges()

    if seed_edge_idxs is None:
      seed_edge_idxs = np.arange(num_edges)

    if num_eval_steps is not None and num_eval_steps < len(seed_edge_idxs):
      rng = np.random.default_rng(random_seed)
      seed_edge_idxs = rng.choice(
          seed_edge_idxs, size=num_eval_steps, replace=False
      )

    num_examples = len(seed_edge_idxs)
    if verbose >= 1:
      util.log.info("Evaluating model on %d edges", num_examples)

    num_negative_nodes = (
        num_negative_nodes
        if num_negative_nodes is not None
        else self._data.hparams.num_negative_nodes
    )

    source_sampler, target_sampler = self._build_samplers(graph)

    # Create EdgeNeighborGenerator
    neighbor_config = self.data().edge_neighbor_generator
    if isinstance(
        neighbor_config,
        edge_neighbor_generator_lib.RandomEdgeNeighborGeneratorConfig,
    ):
      neighbor_config = dataclasses.replace(neighbor_config, seed=random_seed)
    neighbor_generator = edge_neighbor_generator_lib.EdgeNeighborGenerator(
        graph=graph,
        schema=self._data.schema,
        target_edgeset=target_edgeset,
        num_negative_neighbors=num_negative_nodes,
        sampler=source_sampler,
        config=neighbor_config,
    )

    # Generate neighbors for all seed edges
    # TODO(gbm): Generate neighbors by batch.
    neighbor_idxs = neighbor_generator.generate(seed_edge_idxs)  # pyrefly: ignore[bad-argument-type]

    full_src, full_trg = _interleave_positives_and_negatives(
        neighbor_idxs.pos_src_node_idxs,
        neighbor_idxs.pos_trg_node_idxs,
        neighbor_idxs.neg_trg_node_idxs,
    )

    # The metrics are summed on device for each batch, and only transferred to
    # the host at the end, to avoid a device synchronization at each batch. The
    # per-batch sums are then accumulated on the host in float64, to avoid the
    # precision loss of a float32 accumulation over many batches.
    # TODO(simonmeierhans): Bound the memory usage by periodically compacting
    # `batch_metric_sums` (e.g., every 10k batches, transfer the pending sums to
    # the host, accumulate them into float64 running totals, and clear the
    # list). This keeps virtually the same speed (one sync every 10k batches).
    batch_metric_sums: list[dict[str, jax.Array]] = []

    # Each group contains one positive prediction, followed by
    # num_negative_nodes corresponding predictions.
    examples_per_seed_edge = 1 + num_negative_nodes
    carry_over_probs = jnp.zeros((0,), dtype=jnp.float32)

    full_timestamps = None
    if self._data.temporal_sampling:
      ts_feature = self._data.edgeset_timestamp_features[target_edgeset]
      seed_timestamps = graph.edge_sets[target_edgeset].features[ts_feature][
          seed_edge_idxs
      ]
      full_timestamps = np.repeat(seed_timestamps, examples_per_seed_edge)

    for batch_pred in self.predict_batch(
        graph,
        full_src.tolist(),
        full_trg.tolist(),
        all_combinations=False,
        edge_timestamps=full_timestamps,
        verbose=verbose,
        source_sampler=source_sampler,
        target_sampler=target_sampler,
        to_host=False,
    ):
      combined_probs = jnp.concatenate(
          [carry_over_probs, batch_pred.predictions]
      )

      num_total_examples = len(combined_probs)
      num_complete_groups = num_total_examples // examples_per_seed_edge

      if num_complete_groups > 0:
        complete_part_len = num_complete_groups * examples_per_seed_edge
        complete_probs = combined_probs[:complete_part_len]
        carry_over_probs = combined_probs[complete_part_len:]

        batch_metric_sums.append(
            _sum_ranking_metrics(
                complete_probs, examples_per_seed_edge=examples_per_seed_edge
            )
        )
      else:
        carry_over_probs = combined_probs

    if len(carry_over_probs) != 0:
      raise ValueError(
          f"Incomplete group at the end of evaluation: {len(carry_over_probs)}"
          " examples left over. Total number of examples must be a multiple of"
          f" {examples_per_seed_edge}."
      )
    if not batch_metric_sums:
      raise ValueError("No examples to evaluate: the seed edges are empty.")

    # Single device-to-host transfer.
    host_batch_metric_sums = jax.device_get(batch_metric_sums)

    def total(key: str) -> float:
      return math.fsum(float(m[key]) for m in host_batch_metric_sums)

    total_mrr = total("mrr")
    total_hit_at_1 = total("hit_at_1")
    total_hit_at_5 = total("hit_at_5")
    total_auc = total("auc")

    return evaluation.Evaluation(
        num_examples=num_examples,
        mrr=total_mrr / num_examples,
        auc=total_auc / num_examples,
        hit_at={
            1: total_hit_at_1 / num_examples,
            5: total_hit_at_5 / num_examples,
        },
    )

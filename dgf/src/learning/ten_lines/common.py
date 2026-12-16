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

"""Ten-lines-of-code interface."""

import abc
from collections.abc import Callable, Iterator
import contextlib
import copy
import dataclasses
import enum
import os
from typing import Any, Literal, Optional, TypeAlias
import uuid
import dataclasses_json
from dgf.src.analyse import padding as analyse_padding_lib
from dgf.src.data import in_memory_graph
from dgf.src.data import jax_in_memory_graph as jax_in_memory_graph_lib
from dgf.src.data import padding as padding_lib
from dgf.src.data import schema as schema_lib
from dgf.src.io import feature_format as feature_format_lib
from dgf.src.io import tf as io_tf_lib
from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax import common as jax_common
from dgf.src.learning.jax.layers import hetero_gnn
from dgf.src.learning.jax.layers import preprocess
from dgf.src.learning.jax.layers import timeseries_cnn
from dgf.src.learning.jax.layers import timeseries_transformer
from dgf.src.learning.ten_lines import dataset
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.transform import merge as merge_lib
from dgf.src.transform import normalize as normalize_lib
from dgf.src.util import filesystem as fs
from dgf.src.util import log
from dgf.src.util import util
from dgf.src.util.weak_dep.weak_dep_tensorflow import tf
import jax
import numpy as np
import orbax.checkpoint as ocp

# The types of graphs supported.
Graph = dataset.Graph

# The type of seed node idxs supported in high-level APIs.
SeedNodeIdxs: TypeAlias = list[int] | np.ndarray

# The type of sampling plans supported in high-level APIs.
SamplingPlanOrConfig: TypeAlias = (
    sampling_config_lib.SamplingPlan | sampling_config_lib.SimpleSamplingConfig
)

# Filename in the model saved on disk.
FILENAME_DONE = "DONE"
FILENAME_METADATA = "metadata.json"
FILENAME_DATA = "data.json"
# Directory containing the model weights as an orbax checkpoint.
FILENAME_PARAMS = "params"

# Training step at which `check_skipped_training_samples` is first called. Large
# enough for the skipped ratio to be meaningful, small enough to fail early
# instead of after a long training. The check is run again at the end of
# training.
SKIPPED_SAMPLES_CHECK_STEP = 2000

# Number of validation evaluations used to decide whether the validation loss
# is still improving, when early stopping is disabled. See `is_not_converged`.
_DEFAULT_CONVERGENCE_PATIENCE = 5

# Target number of epochs covered by `num_train_steps` when the batch size is
# selected automatically. Not reached on large datasets, where the maximum batch
# size cannot cover it within `num_train_steps`. See `select_batch_size`.
_AUTO_BATCH_SIZE_MIN_EPOCHS = 10

# Name of the output of the signature of the models exported with
# `to_tensorflow_saved_model`. Same as the TF-GNN exported models.
DEFAULT_TF_SAVED_MODEL_OUTPUT_NAME = "predictions"

# Name of the signature of the models exported with `to_tensorflow_saved_model`.
TF_SAVED_MODEL_SIGNATURE_NAME = "serving_default"

# Minimum static embedding width treated as a dense vector for row-wise
# LayerNorm (smaller dense features are treated as scalars).
_MIN_VECTOR_EMBEDDING_DIM = 8


class Architecture(enum.Enum):
  HETEROGENEOUS_MESSAGE_PASSING = "HETEROGENEOUS_MESSAGE_PASSING"
  HETEROGENEOUS_GRAPH_ATTENTION_NETWORK = (
      "HETEROGENEOUS_GRAPH_ATTENTION_NETWORK"
  )
  GRAPH_SAGE = "GRAPH_SAGE"
  GRAPH_CONVOLUTIONAL_NETWORK = "GRAPH_CONVOLUTIONAL_NETWORK"
  GRAPH_ATTENTION_NETWORK = "GRAPH_ATTENTION_NETWORK"
  GRAPH_ATTENTION_NETWORK_V2 = "GRAPH_ATTENTION_NETWORK_V2"
  MT_ALBIS = "MT_ALBIS"


DEFAULT_ARCHITECTURE = Architecture.HETEROGENEOUS_MESSAGE_PASSING
# Default architecture of `train_node_model`.
DEFAULT_NODE_PREDICTION_ARCHITECTURE = Architecture.MT_ALBIS
# Default architecture of `train_node_embedding_model`.
DEFAULT_NODE_EMBEDDING_ARCHITECTURE = Architecture.MT_ALBIS


def resolve_sampling_plan(
    plan: SamplingPlanOrConfig | None, schema: schema_lib.GraphSchema
) -> sampling_config_lib.SamplingPlan | None:
  """Converts `plan` into a `SamplingPlan` if it is a `SimpleSamplingConfig`."""
  if isinstance(plan, sampling_config_lib.SimpleSamplingConfig):
    return sampling_config_lib.simple_sampling_config_to_sampling_plan(
        plan, schema
    )
  return plan


def parse_architecture(architecture: Architecture | str) -> Architecture:
  """Parses a string or Architecture enum into an Architecture enum."""
  if isinstance(architecture, Architecture):
    return architecture
  if not isinstance(architecture, str):
    raise TypeError(
        f"Expected Architecture or str, got {type(architecture)}:"
        f" {architecture}"
    )
  arch_lower = architecture.lower()
  if arch_lower in ("hmpnn", "heterogeneous_message_passing"):
    return Architecture.HETEROGENEOUS_MESSAGE_PASSING
  elif arch_lower in ("hgat", "han", "heterogeneous_graph_attention_network"):
    return Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK
  elif arch_lower in ("sage", "graphsage", "graph_sage"):
    return Architecture.GRAPH_SAGE
  elif arch_lower in ("gcn", "graph_convolutional_network"):
    return Architecture.GRAPH_CONVOLUTIONAL_NETWORK
  elif arch_lower in ("gat", "graph_attention_network"):
    return Architecture.GRAPH_ATTENTION_NETWORK
  elif arch_lower in ("gatv2", "graph_attention_network_v2"):
    return Architecture.GRAPH_ATTENTION_NETWORK_V2
  elif arch_lower in ("mtalbis", "mt_albis", "albis"):
    return Architecture.MT_ALBIS
  else:
    raise ValueError(f"Unknown architecture: {architecture}")


class TimeseriesEncoder(enum.Enum):
  CNN = "CNN"
  TRANSFORMER = "TRANSFORMER"


DEFAULT_TIMESERIES_ENCODER = TimeseriesEncoder.CNN


def parse_timeseries_encoder(
    timeseries_encoder: TimeseriesEncoder | str,
) -> TimeseriesEncoder:
  """Parses a string or TimeseriesEncoder enum into a TimeseriesEncoder enum."""
  if isinstance(timeseries_encoder, TimeseriesEncoder):
    return timeseries_encoder
  if not isinstance(timeseries_encoder, str):
    raise TypeError(
        f"Expected TimeseriesEncoder or str, got {type(timeseries_encoder)}:"
        f" {timeseries_encoder}"
    )
  try:
    return TimeseriesEncoder[timeseries_encoder.upper()]
  except KeyError as exc:
    raise ValueError(
        f"Unknown timeseries encoder: {timeseries_encoder}. The supported"
        f" values are: {[item.value for item in TimeseriesEncoder]}."
    ) from exc


class NodeEmbeddingMode(enum.Enum):
  """Self-supervised algorithm of train_node_embedding_model.

  Usage example:

    ```python
    model = dgf.learning.train_node_embedding_model(
        graph,
        schema,
        target_nodeset="paper",
        mode=dgf.learning.NodeEmbeddingMode.DAE,
    )
    ```

  Attributes:
    MAE: Masked graph auto-encoder (GraphMAE). The features of masked nodes are
      reconstructed from their neighbors with a GNN decoder.
    DAE: Graph denoising auto-encoder predicting, from the embedding of a node
      and with linear models, the features of the node and of its neighbors.
  """

  MAE = "MAE"
  DAE = "DAE"


def parse_node_embedding_mode(
    mode: NodeEmbeddingMode | str,
) -> NodeEmbeddingMode:
  """Parses a string or NodeEmbeddingMode enum into a NodeEmbeddingMode enum."""
  if isinstance(mode, NodeEmbeddingMode):
    return mode
  if not isinstance(mode, str):
    raise TypeError(
        f"Expected NodeEmbeddingMode or str, got {type(mode)}: {mode}"
    )
  try:
    return NodeEmbeddingMode[mode.upper()]
  except KeyError as exc:
    raise ValueError(
        f"Unknown node embedding mode: {mode}. The supported values are:"
        f" {[item.value for item in NodeEmbeddingMode]}."
    ) from exc


def enable_fast_compile() -> None:
  """Configures XLA for fast compilation during development and testing.

  Disables expensive XLA GPU GEMM autotuning benchmarks.
  """
  xla_flags = os.environ.get("XLA_FLAGS", "")
  if "--xla_gpu_autotune_level" not in xla_flags:
    os.environ["XLA_FLAGS"] = (
        xla_flags + " --xla_gpu_autotune_level=0"
    ).strip()


def check_random_seed(random_seed: int) -> None:
  """Checks that random_seed is an integer in [0, 2**63)."""
  if (
      isinstance(random_seed, bool)
      or not isinstance(random_seed, int)
      or not 0 <= random_seed < 2**63
  ):
    raise ValueError(
        f"random_seed must be an integer in [0, 2**63). Got {random_seed!r}."
    )


class TFFunctionInputFormat(enum.Enum):
  """Input format of a model exported with `to_tensorflow_function`.

  Possible values:
    TF_GRAPH: A `dgf.data.TFInMemoryGraph` and the indices of the seed nodes.
    TF_GRAPH_DICT: A `dgf.data.TFInMemoryGraphDict` (i.e. a flat dictionary of
      tensors) and the indices of the seed nodes.
    SERIALIZED_TFGNN_GRAPHS: A 1D string tensor of serialized TF GNN Graph
      Samples (i.e. `tf.train.Example` protos), with one graph sample per
      prediction. The seed node is the first node of the target nodeset.
  """

  TF_GRAPH = "TF_GRAPH"
  TF_GRAPH_DICT = "TF_GRAPH_DICT"
  SERIALIZED_TFGNN_GRAPHS = "SERIALIZED_TFGNN_GRAPHS"


@dataclasses.dataclass(frozen=True, kw_only=True)
class AdvancedToTensorflowFunction:
  """Advanced hooks for to_tensorflow_function.

  Attributes:
    preprocess_parsed_example: Optional TensorFlow callable applied to the
      parsed features of each graph sample, before they are converted into a
      graph. Only for the SERIALIZED_TFGNN_GRAPHS input format.
    postprocess_logits: Optional TensorFlow callable applied to the logits of
      the seed nodes. The callable runs once per call on the logits of all the
      seed nodes (i.e., not once per graph sample): A float32 tensor of shape
      [num seeds, num classes] for a classification model, and [num seeds,
      num outputs] for a regression model. The regression logits are
      standardized, i.e., not in the scale of the labels.
  """

  preprocess_parsed_example: (
      Callable[[dict[str, Any]], dict[str, Any]] | None
  ) = None
  postprocess_logits: Callable[["tf.Tensor"], "tf.Tensor"] | None = None


DEFAULT_TF_FUNCTION_INPUT_FORMAT = TFFunctionInputFormat.TF_GRAPH


def parse_tf_function_input_format(
    input_format: TFFunctionInputFormat | str,
) -> TFFunctionInputFormat:
  """Parses a string or TFFunctionInputFormat into a TFFunctionInputFormat."""
  if isinstance(input_format, TFFunctionInputFormat):
    return input_format
  if not isinstance(input_format, str):
    raise TypeError(
        f"Expected TFFunctionInputFormat or str, got {type(input_format)}:"
        f" {input_format}"
    )
  try:
    return TFFunctionInputFormat[input_format.upper()]
  except KeyError as exc:
    raise ValueError(
        f"Unknown input format: {input_format}. The supported values are:"
        f" {[item.value for item in TFFunctionInputFormat]}."
    ) from exc


def resolve_tf_function_input_format(
    input_format: TFFunctionInputFormat | str | None,
    consume_tf_graph_dict: bool | None,
) -> TFFunctionInputFormat:
  """Resolves the input format of `to_tensorflow_function`.

  Handles the deprecated `consume_tf_graph_dict` argument, which is superseded
  by `input_format`.

  Args:
    input_format: The `input_format` argument, or None if not set by the user.
    consume_tf_graph_dict: The deprecated `consume_tf_graph_dict` argument, or
      None if not set by the user.

  Returns:
    The input format to use.
  """
  if consume_tf_graph_dict is None:
    if input_format is None:
      return DEFAULT_TF_FUNCTION_INPUT_FORMAT
    return parse_tf_function_input_format(input_format)

  if input_format is not None:
    raise ValueError(
        "The arguments `input_format` and `consume_tf_graph_dict` cannot be"
        " set at the same time. `consume_tf_graph_dict` is deprecated: use"
        f" input_format="
        f'"{TFFunctionInputFormat.TF_GRAPH_DICT.value}" instead of'
        " consume_tf_graph_dict=True."
    )
  log.warning(
      "The argument `consume_tf_graph_dict` of `to_tensorflow_function` is"
      ' deprecated. Use input_format="%s" (instead of'
      ' consume_tf_graph_dict=True) or input_format="%s" (instead of'
      " consume_tf_graph_dict=False).",
      TFFunctionInputFormat.TF_GRAPH_DICT.value,
      TFFunctionInputFormat.TF_GRAPH.value,
  )
  if consume_tf_graph_dict:
    return TFFunctionInputFormat.TF_GRAPH_DICT
  return TFFunctionInputFormat.TF_GRAPH


def tf_function_padding(
    padding: padding_lib.Padding,
    schema: schema_lib.GraphSchema,
    sampling_plan: sampling_config_lib.SamplingPlan | None,
    input_format: TFFunctionInputFormat,
    batch_size: int | None,
) -> padding_lib.Padding:
  """Computes the padding of the graphs consumed by to_tensorflow_function.

  Args:
    padding: Padding of the training.
    schema: Graph schema.
    sampling_plan: Sampling plan of the graph samples, or None if unknown.
    input_format: Input format of the function.
    batch_size: Maximum number of samples the model can consume in a batch.
      Must be None or 1 with SERIALIZED_TFGNN_GRAPHS, which runs the samples
      one at a time. If None, or if the sampling plan is unknown, returns the
      padding from the training data.

  Returns:
    The padding of batch_size graph samples of the sampling plan, never larger
    than the padding of the training.
  """
  if batch_size is None:
    return padding
  if batch_size < 1:
    raise ValueError(f"batch_size must be >= 1. Got {batch_size}.")
  if (
      input_format == TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS
      and batch_size != 1
  ):
    raise ValueError(
        "batch_size must be None or 1 with the SERIALIZED_TFGNN_GRAPHS input"
        " format, which runs the graph samples one at a time. Got"
        f" {batch_size}."
    )
  if sampling_plan is None:
    # The model was trained on already sampled graph samples without a
    # sampling_plan argument: The maximum size of a graph sample is unknown.
    log.warning(
        "The model does not have a sampling plan: The exported TensorFlow"
        " function is padded like the training data instead of for"
        " batch_size=%d graph samples, which makes it slower. Train the model"
        " with the sampling_plan argument to make the exported function"
        " faster.",
        batch_size,
    )
    return padding
  plan_padding = analyse_padding_lib.padding_from_sampling_plan(
      schema, sampling_plan, batch_size
  )
  padding = copy.deepcopy(padding)
  for nodeset_name in schema.node_sets:
    nodeset_padding = padding.node_sets[nodeset_name]
    num_nodes = plan_padding.node_sets[nodeset_name].num_nodes
    assert num_nodes is not None and nodeset_padding.num_nodes is not None
    nodeset_padding.num_nodes = min(nodeset_padding.num_nodes, num_nodes)
  for edgeset_name in schema.edge_sets:
    edgeset_padding = padding.edge_sets[edgeset_name]
    num_edges = plan_padding.edge_sets[edgeset_name].num_edges
    assert num_edges is not None and edgeset_padding.num_edges is not None
    edgeset_padding.num_edges = min(edgeset_padding.num_edges, num_edges)
  return padding


def save_tf_module_as_saved_model(
    tf_module: "tf.Module", path: str, output_name: str
) -> None:
  """Saves a `to_tensorflow_function` module as a single-signature SavedModel."""
  call = tf_module.__call__
  if not isinstance(call, tf.types.experimental.ConcreteFunction):
    # Uses the `input_signature` of the tf.function.
    try:
      call = call.get_concrete_function()
    except (TypeError, ValueError) as e:
      raise ValueError(
          "Cannot trace the `__call__` method of this TensorFlow module. "
          "The method should be a concrete function or a tf.function"
          " with an input_signature."
      ) from e
  args_spec, kwargs_spec = call.structured_input_signature

  @tf.function(autograph=False)
  def serving_fn(*args, **kwargs):
    return {output_name: call(*args, **kwargs)}

  signature = serving_fn.get_concrete_function(*args_spec, **kwargs_spec)
  tf.saved_model.save(
      tf_module, path, signatures={TF_SAVED_MODEL_SIGNATURE_NAME: signature}
  )
  log.info("TensorFlow SavedModel exported to %s", path)


LogItem = jax_common.LogItem
StopReason = jax_common.StopReason


@dataclasses.dataclass
class TrainingLogs:
  """The logs generated during model training.

  Attributes:
    train: A list of log items for the training dataset.
    valid: A list of log items for the validation dataset.
    num_train_step: The number of training steps of the final model. Note that
      the training logs might contain more steps if early stopping was used and
      the model was reverted to a previous version.
    stop_reason: Why the training stopped.
  """

  train: list[LogItem]
  valid: list[LogItem]
  num_train_step: int
  stop_reason: StopReason | None = None


def is_not_converged(
    training_logs: TrainingLogs,
    early_stopping: early_stopping_monitor.EarlyStoppingMonitorConfig | None,
) -> bool:
  """Checks if the training stopped while the model was still improving.

  The model is considered not converged if the training stopped because of the
  maximum number of steps or the maximum training time, while the best
  validation loss was obtained in one of the last `patience` validations.

  Args:
    training_logs: The training logs.
    early_stopping: The early stopping configuration used during training.

  Returns:
    True if the model has likely not converged. False if the model has
    converged, or if convergence cannot be determined (e.g., no validation).
  """
  if training_logs.stop_reason not in (
      StopReason.MAX_NUM_TRAIN_STEPS,
      StopReason.MAX_TRAINING_TIME,
  ):
    return False
  valid_losses = [
      item.metrics["loss"]
      for item in training_logs.valid
      if "loss" in item.metrics
  ]
  if not valid_losses:
    return False
  if early_stopping is not None:
    patience = early_stopping.patience
    min_improvement = early_stopping.min_improvement
  else:
    patience = _DEFAULT_CONVERGENCE_PATIENCE
    min_improvement = 0.0
  # Index of the first validation reaching the best loss (up to
  # `min_improvement`).
  best_loss = min(valid_losses)
  best_idx = next(
      i
      for i, loss in enumerate(valid_losses)
      if loss - best_loss <= min_improvement
  )
  return len(valid_losses) - 1 - best_idx < patience


def warn_if_not_converged(
    training_logs: TrainingLogs,
    hparams: "HParam",
) -> None:
  """Prints a warning if the model has likely not converged.

  Args:
    training_logs: The training logs.
    hparams: The hyper-parameters used for training.
  """
  if not is_not_converged(training_logs, hparams.early_stopping):
    return
  if training_logs.stop_reason == StopReason.MAX_TRAINING_TIME:
    limit = (
        "maximum training time (`max_training_time_seconds`="
        f"{hparams.max_training_time_seconds})"
    )
    recommendation = "increasing `max_training_time_seconds`"
  else:
    limit = (
        "maximum number of training steps (`num_train_steps`="
        f"{hparams.num_train_steps})"
    )
    recommendation = "increasing `num_train_steps`"
  log.warning(
      "The model has likely not converged: Training stopped at the %s while"
      " the validation loss was still improving. The model quality can likely"
      " be improved by %s or `learning_rate`.",
      limit,
      recommendation,
  )


def warn_if_no_validation(
    num_train_steps: int | None, valid_every_n_steps: int
) -> None:
  """Prints a warning if training is shorter than the validation interval."""
  if num_train_steps is not None and num_train_steps < valid_every_n_steps:
    log.warning(
        "The number of training steps (num_train_steps=%d) is smaller than"
        " the number of steps between validations (valid_every_n_steps=%d):"
        " The model is only validated once, at the end of the training, and"
        " there is no validation curve. Consider decreasing"
        " valid_every_n_steps.",
        num_train_steps,
        valid_every_n_steps,
    )


class Model(abc.ABC):
  """A generic model from the 10-lines of code API.

  A model is a high-level, user-facing object that "makes predictions".
  Practically, the model can encapsulate core GNN models, sampler
  configurations, normalization settings, padding configurations, and any other
  data required to run the model on raw user data.

  Each `Model` subclass must provide a unique identifier via its `name()` class
  method. This identifier is used for registration, saving, and restoring
  models.

  A model can be saved on disk with the "model.save(path)" method. A saved and
  reloaded model is exactly equivalent to the original model (no lost
  information; this is not an export). The model data is composed of 3
  artifacts:
  - The "metadata.json" file that contains generic information about this Model
    class.
  - The "data.json" file that contains lightweight, JSON-serializable data
    returned by the "model.data()" method.
  - The content written or read by the abstract _internal_save and
    _internal_load methods. This can be any data, and it is generally suited for
    writing large data chunks, e.g., neural network model weights.
  """

  def __init__(self, data: Any) -> None:
    """Initializes the Model.

    Subclasses should implement their specific initialization logic using the
    provided `data`.

    Args:
      data: A dataclass instance containing JSON-serializable data required to
        construct the model. This is typically the output of the `data()`
        method.
    """
    self.metadata = Metadata(name=self.name())
    self.serving_function_signature: Optional[str] = None

  @abc.abstractmethod
  def describe(self) -> util.RichDisplay:
    """Text or colab augmented text describing the model."""

  def __repr__(self):
    return (
        f"<{self.__class__.__name__} model. Use `model.describe()` to show"
        " details.>"
    )

  def save(self, path: str) -> None:
    """Saves a model to disk. Can be later reloaded with "load_model".

    Usage example:
      ```
      model = dgf.learning.train_node_model(...)
      model.save("/tmp/my_model")
      loaded_model = dgf.learning.load_model("/tmp/my_model")
      ```

    Args:
      path: The directory path where the model should be saved.
    """
    # TODO(gbm): Add usage example with API path.
    save_model(self, path)

  @classmethod
  @abc.abstractmethod
  def name(cls) -> str:
    """The unique name of the model used for serialization and registration."""

  @abc.abstractmethod
  def data(self) -> Any:
    """Returns a JSON-serializable dataclass instance representing the model's data.

    This data is used as the `data` argument in the model's constructor
    when loading the model from disk.
    """

  @abc.abstractmethod
  def _internal_save(self, path: str) -> None:
    """Saves the model data that is not saved in the constructor argument.

    This method can be used to save large or non-convertible to json data.

    Args:
      path: The directory path where the model data should be saved.
    """

  @abc.abstractmethod
  def _internal_load(self, path: str) -> None:
    """Loads the model data that is not saved in the constructor argument.

    This method can be used to load large or non-JSON-serializable data.

    This method is called by `load_model` after the model object has been
    created. It is not expected to be called when initializing the model object
    after training.

    Args:
      path: The directory path from which the model data should be loaded.
    """

  def to_tensorflow_function(
      self,
      *args: Any,
      **kwargs: Any,
  ) -> Any:
    """Exports the model as a TensorFlow callable function."""
    raise NotImplementedError(
        f"Model of type {type(self).__name__} does not support TensorFlow"
        " export."
    )

  def to_tensorflow_saved_model(
      self,
      path: str,
      *,
      input_format: TFFunctionInputFormat | str = (
          TFFunctionInputFormat.SERIALIZED_TFGNN_GRAPHS
      ),
      output_name: str = DEFAULT_TF_SAVED_MODEL_OUTPUT_NAME,
      batch_size: int | None = 1,
  ) -> None:
    """Exports the model as a single-signature TensorFlow SavedModel."""
    tf_module = self.to_tensorflow_function(
        input_format=input_format, batch_size=batch_size
    )
    save_tf_module_as_saved_model(tf_module, path, output_name)

  def _extract_serving_schemata(
      self,
  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extracts (instance_schema, prediction_schema) dicts for Vertex AI serving."""
    raise NotImplementedError(
        f"Model of type {type(self).__name__} does not support Vertex AI"
        " serving schema extraction."
    )


@dataclasses_json.dataclass_json
@dataclasses.dataclass(kw_only=True)
class Metadata:
  """Generic metadata for all the models.

  All the attributes except for "name" should have a default value.

  Attributes:
    version: The format version of the saved model metadata.
    name: The registered name of the model. Used to identify the model class.
    trainig_logs: The logs generated during model training.
    uuid: A unique identifier for the model, generated at initialization.
    captured_logs: Info and warning message emited during model's training.
  """

  name: str
  version: int = 1  # NOTE: Keep the last version as a default.
  trainig_logs: TrainingLogs | None = None
  uuid: str | None = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
  captured_logs: list[log.Message] | None = None


# TODO(gbm): Structure / organize / populate
@dataclasses.dataclass
class HParam:
  """Internal hyper-parameter of the model.

  Note: The default of a new field must reproduce the models trained before the
  field existed, since a model saved without the field is loaded with this
  default. It can differ from the default of the training functions.

  Attributes:
    num_sampling_hops: The number of hops to sample neighbors for each node.
    sampling_width: The number of neighbors to sample at each hop.
    num_layers: The number of layers in the GNN model.
    batch_size: The batch size used for training.
    max_training_time_seconds: The maximum training time in seconds.
    num_train_steps: The maximum number of training steps.
    random_seed: The random seed used for reproducibility.
    node_embedding_dim: The dimension of the node embeddings.
    learning_rate: The learning rate used for training.
    opt_weight_decay: The strength of the weight decay regularization of the
      optimizer. See https://optax.readthedocs.io/en/latest/api/optimizers.html.
    warmup_steps: The number of linear learning rate warmup steps. If None, the
      number of warmup steps is set automatically. If 0, there is no warmup.
    gradient_clip_norm: The maximum global norm of the gradients. If None, the
      gradients are not clipped.
    dropout: The dropout rate used for training.
    message_aggregation: How the messages received by a node are aggregated. See
      hetero_gnn.MessageAggregation. Used by HETEROGENEOUS_MESSAGE_PASSING and
      MT_ALBIS architectures. If None, defaults to MEAN_SUM for MT_ALBIS and
      SUM otherwise.
    architecture: The architecture of the GNN model.
    timeseries_embedding_dim: The dimension of the embedding computed for each
      timeseries feature group.
    timeseries_encoder: The encoder used to turn each timeseries feature group
      into a `timeseries_embedding_dim` sized embedding.
    early_stopping: The configuration for early stopping. If None, early
      stopping is disabled.
    padding_margin: Relative margin added to observed maximum node and edge
      counts when estimating static graph padding. The margin is estimated from
      the training data and decreases with batch size.
    pbld: Whether to embed scalar numerical features with learned periodic
      embeddings (PBLD: Periodic-Bias-Linear-DenseNet).
  """

  num_sampling_hops: int = 1
  sampling_width: int = 10
  num_layers: int = 2
  batch_size: int = 32
  max_training_time_seconds: int | None = None
  num_train_steps: int | None = None
  random_seed: int = 42
  node_embedding_dim: int = 64
  learning_rate: float = 0.0005
  opt_weight_decay: float = 0.0001
  warmup_steps: int | None = None
  gradient_clip_norm: float | None = 1.0
  dropout: float = 0.1
  message_aggregation: hetero_gnn.MessageAggregation | None = None
  architecture: Architecture = DEFAULT_ARCHITECTURE
  timeseries_embedding_dim: int = 64
  timeseries_encoder: TimeseriesEncoder = DEFAULT_TIMESERIES_ENCODER
  early_stopping: early_stopping_monitor.EarlyStoppingMonitorConfig | None = (
      None
  )
  padding_margin: float = 0.1
  # Models saved before this field existed have no PBLD.
  pbld: bool = False


def save_model(model: Model, path: str) -> None:
  """Save the model to disk.

  This is an internal helper function called by `Model.save`. Users should
  generally use `model.save(path)` directly.

  Args:
    model: The Model instance to save.
    path: The directory path where the model should be saved.
  """

  if fs.exists(path):
    fs.rmtree(path)
  fs.makedirs(path)

  with fs.open_write(os.path.join(path, FILENAME_METADATA)) as f:
    f.write(model.metadata.to_json(indent=2))  # pyrefly: ignore[missing-attribute]

  data = model.data()
  if dataclasses.is_dataclass(data) and hasattr(data, "model_params"):
    data_copy = dataclasses.replace(data, model_params=None)
  else:
    data_copy = data

  with fs.open_write(os.path.join(path, FILENAME_DATA)) as f:
    f.write(data_copy.to_json(indent=2))
  model._internal_save(path)  # pylint: disable=protected-access
  with fs.open_write(os.path.join(path, FILENAME_DONE)) as f:
    f.write("")


def load_model(path: str) -> Model:
  """Loads a model previously saved with `model.save()`.

  Usage example:

  ```
    model = dgf.learning.train_node_model(...)
    model.save("/tmp/my_model")
    loaded_model = dgf.learning.load_model("/tmp/my_model")
  ```

  Args:
    path: The directory path where the model was saved.

  Returns:
    The loaded Model instance.
  """
  # Make sure the "DONE" has been written.
  if not fs.exists(os.path.join(path, FILENAME_DONE)):
    raise ValueError(
        f"Model save at {path} is not complete. Missing {FILENAME_DONE}."
    )

  with fs.open_read(os.path.join(path, FILENAME_METADATA)) as f:
    metadata = Metadata.from_json(f.read())  # pyrefly: ignore[missing-attribute]

  registered_model = REGISTERED_MODELS.get(metadata.name)
  if registered_model is None:
    raise ValueError(f"Model with name '{metadata.name}' is not registered.")

  with fs.open_read(os.path.join(path, FILENAME_DATA)) as f:
    data = registered_model.data_class.from_json(f.read())

  model = registered_model.model_class(data)
  model.metadata = metadata
  model._internal_load(path)  # pylint: disable=protected-access
  return model


def save_params(params: Any, path: str) -> None:
  """Saves the model weights in the directory of a saved model."""

  checkpointer = ocp.StandardCheckpointer()
  checkpointer.save(os.path.join(path, FILENAME_PARAMS), params)
  checkpointer.wait_until_finished()


def load_params(path: str) -> Any:
  """Loads the model weights saved with "save_params"."""

  # Note: "ocp.StandardCheckpointer" does not support restore arguments.
  checkpointer = ocp.Checkpointer(ocp.StandardCheckpointHandler())
  return checkpointer.restore(
      os.path.join(path, FILENAME_PARAMS),
      args=ocp.args.StandardRestore(
          fallback_sharding=jax.sharding.SingleDeviceSharding(
              jax.local_devices()[0]
          )
      ),
  )


def build_gnn_config(
    hparams: HParam,
) -> hetero_gnn.HeterogeneousGraphConvolutionConfig:
  """Creates the GNN layer configuration from the hyper-parameters."""

  if hparams.architecture == Architecture.HETEROGENEOUS_MESSAGE_PASSING:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
        message_aggregation=resolve_message_aggregation(
            hparams.architecture, hparams.message_aggregation
        ),
    )

  elif (
      hparams.architecture == Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK
  ):
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.dot_product_attention(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.architecture == Architecture.GRAPH_SAGE:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.graphsage(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.architecture == Architecture.GRAPH_CONVOLUTIONAL_NETWORK:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.gcn(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.architecture == Architecture.GRAPH_ATTENTION_NETWORK:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.gat(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.architecture == Architecture.GRAPH_ATTENTION_NETWORK_V2:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.gatv2(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.architecture == Architecture.MT_ALBIS:
    return hetero_gnn.HeterogeneousGraphConvolutionConfig.mtalbis(
        dims=hparams.node_embedding_dim,
        dropout_rate=hparams.dropout,
        message_aggregation=resolve_message_aggregation(
            hparams.architecture, hparams.message_aggregation
        ),
    )

  else:
    raise NotImplementedError(
        f"Unsupported GNN architecture: {hparams.architecture}"
    )


def resolve_message_aggregation(
    architecture: Architecture,
    message_aggregation: hetero_gnn.MessageAggregation | str | None,
) -> hetero_gnn.MessageAggregation:
  """Resolves message_aggregation using architecture-specific defaults."""
  if message_aggregation is not None:
    return hetero_gnn.MessageAggregation(message_aggregation)
  if architecture == Architecture.MT_ALBIS:
    return hetero_gnn.MessageAggregation.MEAN_SUM
  elif architecture in (
      Architecture.HETEROGENEOUS_MESSAGE_PASSING,
      Architecture.HETEROGENEOUS_GRAPH_ATTENTION_NETWORK,
      Architecture.GRAPH_SAGE,
      Architecture.GRAPH_CONVOLUTIONAL_NETWORK,
      Architecture.GRAPH_ATTENTION_NETWORK,
      Architecture.GRAPH_ATTENTION_NETWORK_V2,
  ):
    return hetero_gnn.MessageAggregation.SUM
  else:
    raise ValueError(f"Unsupported architecture: {architecture}")


def permute_cached_valid_seeds(
    seed_idxs: np.ndarray | None,
    num_total_items: int | None,
    *,
    random_seed: int,
    max_num_seeds: int | None,
) -> np.ndarray | None:
  """Returns unbiased permuted validation seed indices for cached validation."""
  rng = np.random.default_rng(random_seed)
  if seed_idxs is not None:
    return rng.permutation(seed_idxs)
  if not num_total_items:
    return None
  if max_num_seeds is not None and 0 < max_num_seeds < num_total_items:
    # Sample without replacement to avoid an O(V) / O(E) full permutation.
    return rng.choice(num_total_items, size=max_num_seeds, replace=False)
  return rng.permutation(num_total_items)


def should_normalize_vector_embeddings(schema: schema_lib.GraphSchema) -> bool:
  """Returns True when dense static features are multi-dimensional vectors.

  Enables row-wise LayerNorm for pre-trained text or high-dimensional embedding
  vectors whose norms vary widely, while disabling it when a nodeset only stacks
  unrelated scalar numerical features whose relative magnitudes carry signal.
  """
  has_vector_embedding = False
  for nodeset_schema in schema.node_sets.values():
    nodeset_vector_dim = 0
    nodeset_scalar_count = 0
    for feature_schema in nodeset_schema.features.values():
      if feature_schema.is_timeseries:
        continue
      semantic = feature_schema.semantic
      if semantic in (
          schema_lib.FeatureSemantic.MASK,
          schema_lib.FeatureSemantic.PRIMARY_ID,
          schema_lib.FeatureSemantic.UNKNOWN,
          schema_lib.FeatureSemantic.TIMESERIES,
      ):
        continue
      elif semantic == schema_lib.FeatureSemantic.CATEGORICAL:
        if (
            feature_schema.format == schema_lib.FeatureFormat.BOOL
            and feature_schema.is_static_shape()
        ):
          # BoolNormalizer emits dense float32 columns rather than lookup IDs.
          nodeset_scalar_count += feature_schema.static_size()
      elif semantic == schema_lib.FeatureSemantic.TEXT:
        nodeset_vector_dim += _MIN_VECTOR_EMBEDDING_DIM
      elif semantic == schema_lib.FeatureSemantic.EMBEDDING:
        if not feature_schema.is_static_shape():
          continue
        feature_size = feature_schema.static_size()
        if feature_size >= _MIN_VECTOR_EMBEDDING_DIM:
          nodeset_vector_dim += feature_size
        else:
          nodeset_scalar_count += feature_size
      elif semantic == schema_lib.FeatureSemantic.NUMERICAL:
        feature_size = (
            feature_schema.static_size()
            if feature_schema.is_static_shape()
            else 1
        )
        nodeset_scalar_count += feature_size
      elif semantic in (
          schema_lib.FeatureSemantic.TIMESTAMP,
          schema_lib.FeatureSemantic.TIMEDELTA,
      ):
        if feature_schema.is_static_shape():
          # Calendar / sinusoidal timestamp normalizers emit multiple dense
          # scalar columns.
          nodeset_scalar_count += 2
      else:
        raise ValueError(f"Unsupported feature semantic: {semantic}")
    if nodeset_vector_dim == 0 and nodeset_scalar_count > 1:
      # Multiple scalar features become a single EMBEDDING vector; applying
      # row-wise LayerNorm across them would erase shared magnitude.
      return False
    if nodeset_vector_dim > 0:
      has_vector_embedding = True
  return has_vector_embedding


def build_timeseries_encoder_config(
    hparams: HParam,
    max_timeseries_len: int,
) -> preprocess.TimeseriesEncoderConfig:
  """Creates the timeseries encoder configuration from the hyper-parameters."""

  if hparams.timeseries_encoder == TimeseriesEncoder.CNN:
    return timeseries_cnn.TimeseriesCNNEncoderConfig(
        out_dim=hparams.timeseries_embedding_dim,
        dropout_rate=hparams.dropout,
    )

  elif hparams.timeseries_encoder == TimeseriesEncoder.TRANSFORMER:
    # `dims` tracks `timeseries_embedding_dim` so that the blocks are not
    # bottlenecked relative to the embedding they produce, mirroring how
    # `build_gnn_config` ties the GNN `dims` to `node_embedding_dim`. This means
    # `timeseries_embedding_dim` must be divisible by the encoder's `num_heads`,
    # and the resulting head dimension must be even because RoPE rotates
    # features in pairs, i.e. `timeseries_embedding_dim` must be a multiple of
    # `2 * num_heads` (8 with the default `num_heads=4`).
    num_heads = (
        timeseries_transformer.TimeseriesTransformerEncoderConfig.num_heads
    )
    if hparams.timeseries_embedding_dim % (2 * num_heads) != 0:
      raise ValueError(
          "With timeseries_encoder=TRANSFORMER, timeseries_embedding_dim must"
          f" be a multiple of 2 * num_heads = {2 * num_heads}, got"
          f" {hparams.timeseries_embedding_dim}."
      )
    return timeseries_transformer.TimeseriesTransformerEncoderConfig(
        out_dim=hparams.timeseries_embedding_dim,
        dims=hparams.timeseries_embedding_dim,
        dropout_rate=hparams.dropout,
        max_timeseries_len=max_timeseries_len,
    )

  else:
    raise NotImplementedError(
        f"Unsupported timeseries encoder: {hparams.timeseries_encoder}"
    )


def register_model(
    model_class: type[Model], constructor_argument_class: type[Any]
) -> None:
  """Registers a model class.

  Args:
    model_class: The class of the model, inheriting from Model.
    constructor_argument_class: A dataclass type whose instances are returned by
      "_constructor_argument" and used to construct the model. This class should
      be JSON-serializable.
  """
  name = model_class.name()
  if name in REGISTERED_MODELS:
    raise ValueError(f"Model with name '{name}' is already registered.")
  REGISTERED_MODELS[name] = RegisteredModel(
      model_class, constructor_argument_class
  )


@dataclasses.dataclass
class RegisteredModel:
  model_class: type[Model]
  data_class: type[Any]


REGISTERED_MODELS: dict[str, RegisteredModel] = {}


def num_model_weights(model_params: Any | None) -> dict[str, int]:
  """Returns a dictionary of the type and number of weights of the model.

  Example:
    {"float32": 435246, "int16": 345345}
  """
  if model_params is None:
    return {}

  weights = {}
  for leaf in jax.tree_util.tree_leaves(model_params):
    if hasattr(leaf, "dtype") and hasattr(leaf, "size"):
      dtype_name = str(leaf.dtype)
      weights[dtype_name] = weights.get(dtype_name, 0) + leaf.size
  return weights


def check_number_of_seeds(
    batch_size: int,
    num_training: int | None,
    num_validation: int | None,
    key: Literal["node", "edge"],
):
  """Checks if the number of seed nodes is sufficient for the given batch size.

  Args:
    batch_size: The batch size used for training.
    num_training: The number of seed nodes in the training set, or None if not
      applicable.
    num_validation: The number of seed nodes in the validation set, or None if
      not applicable.
    key: The type of seed being checked, either "node" or "edge".

  Raises:
    ValueError: If the number of seed nodes is smaller than the batch size
      for either the training or validation set.
  """
  if num_training is not None and num_training < batch_size:
    raise ValueError(
        f"The number of training seed nodes ({num_training}) is smaller than"
        f" the batch size ({batch_size}). Increase the number of training seed"
        f" {key}s or decrease the batch size."
    )

  if num_validation is not None and num_validation < batch_size:
    raise ValueError(
        f"The number of validation seed nodes ({num_validation}) is smaller"
        f" than the batch size ({batch_size}). Increase the number of"
        f" validation seed {key}s or decrease the batch size."
    )


def select_batch_size(
    num_train_examples: int | None,
    num_train_steps: int | None,
    batch_size_range: tuple[int, int],
) -> int:
  """Returns the smallest batch size whose training steps cover enough epochs.

  Starting from the minimum of `batch_size_range`, the batch size is doubled
  (up to its maximum) until the training steps cover at least
  `_AUTO_BATCH_SIZE_MIN_EPOCHS` epochs. Small datasets train faster with small
  batches, while large datasets need large batches to see enough examples.

  Args:
    num_train_examples: Number of training examples, or None if unknown.
    num_train_steps: Number of training steps, or None if unbounded.
    batch_size_range: Minimum and maximum batch size.
  """
  min_batch_size, max_batch_size = batch_size_range
  if num_train_examples is None or num_train_steps is None:
    return max_batch_size
  batch_size = min_batch_size
  while (
      batch_size < max_batch_size
      and batch_size * num_train_steps
      < _AUTO_BATCH_SIZE_MIN_EPOCHS * num_train_examples
  ):
    batch_size *= 2
  return min(batch_size, max_batch_size)


def resolve_batch_size_and_learning_rate(
    batch_size: int | None,
    learning_rate: float | None,
    num_train_examples: int | None,
    num_train_steps: int | None,
    batch_size_range: tuple[int, int],
    learning_rate_per_example: float,
) -> tuple[int, float]:
  """Selects the batch size and learning rate when they are None."""
  if batch_size is None:
    batch_size = select_batch_size(
        num_train_examples, num_train_steps, batch_size_range
    )
    if batch_size < batch_size_range[1]:
      log.info(
          "Using batch_size=%d instead of %d because the training set is small"
          " (~%d examples): smaller batches train faster without loss of"
          " quality. Set `batch_size` to override.",
          batch_size,
          batch_size_range[1],
          num_train_examples,
      )
  if learning_rate is None:
    learning_rate = learning_rate_per_example * batch_size
  return batch_size, learning_rate


def estimate_num_train_seed_nodes(
    graph: Graph,
    valid_graph: Graph | None,
    target_nodeset: str,
    train_seed_nodes: SeedNodeIdxs | None,
    validation_ratio: float,
) -> int | None:
  """Estimates the number of training seed nodes, or None if unknown."""
  if train_seed_nodes is not None:
    return len(train_seed_nodes)
  if not isinstance(graph, in_memory_graph.InMemoryGraph):
    return None
  num_nodes = graph.node_sets[target_nodeset].num_nodes
  if valid_graph is not None:
    return num_nodes
  return int(num_nodes * (1 - validation_ratio))


@contextlib.contextmanager
def recommend_smaller_batch_size_on_oom(batch_size: int) -> Iterator[None]:
  """Re-raises out-of-memory errors with a hint to reduce the batch size."""
  try:
    yield
  except jax.errors.JaxRuntimeError as e:
    if "RESOURCE_EXHAUSTED" not in str(e):
      raise
    raise MemoryError(
        f"The model training ran out of memory with batch_size={batch_size}."
        " Try reducing the batch size, e.g."
        f" batch_size={max(1, batch_size // 2)}."
    ) from e


def check_skipped_training_samples(
    num_skipped_samples: int,
    num_generated_samples: int,
    max_skipped_ratio: float = 0.1,
) -> None:
  """Fails if too many training samples were skipped.

  Args:
    num_skipped_samples: Number of training samples skipped due to padding
      overflow.
    num_generated_samples: Number of training samples successfully generated.
    max_skipped_ratio: Maximum allowed ratio of skipped samples over total
      attempted samples before raising an error.

  Raises:
    merge_lib.InsufficientPaddingError: If the ratio of skipped training
      samples exceeds `max_skipped_ratio`.
  """
  total_samples = num_skipped_samples + num_generated_samples
  if total_samples == 0:
    return
  skipped_ratio = num_skipped_samples / total_samples
  if skipped_ratio > max_skipped_ratio:
    raise merge_lib.InsufficientPaddingError(
        f"Skipped {num_skipped_samples} out of {total_samples} training"
        f" samples ({skipped_ratio:.1%}) due to insufficient padding, which"
        f" exceeds the maximum allowed threshold of {max_skipped_ratio:.1%}."
        " Consider increasing `padding_margin`."
    )


def log_jax_backend(verbose: int = 2) -> None:
  """Logs the active JAX backend and issues a warning if running on CPU.

  Args:
    verbose: The verbosity level. If >= 2, logs an info message with the
      backend.
  """
  backend = jax.default_backend()
  if verbose >= 2:
    log.info("Using %s JAX backend", backend)

  if backend.lower() == "cpu":
    log.warning(
        "Using CPU JAX backend. Training will be slow. Consider using a GPU"
        " or TPU."
    )


def extract_graph_metrics(
    graph: Graph,
    schema: schema_lib.GraphSchema,
) -> dict[str, Any]:
  """Extracts common graph topology and schema metrics for telemetry."""

  metrics: dict[str, Any] = {
      "num_nodesets": len(schema.node_sets),
      "num_edgesets": len(schema.edge_sets),
  }
  num_features = 0
  for _, node_schema in schema.node_sets.items():
    num_features += len(node_schema.features)
  for _, edge_schema in schema.edge_sets.items():
    num_features += len(edge_schema.features)
  metrics["num_features"] = num_features

  if isinstance(graph, in_memory_graph.InMemoryGraph):
    num_nodes = 0
    for nodeset_name in schema.node_sets:
      if nodeset_name in graph.node_sets:
        num_nodes += graph.node_sets[nodeset_name].num_nodes
    metrics["num_nodes"] = num_nodes

    num_edges = 0
    for edgeset_name in schema.edge_sets:
      if edgeset_name in graph.edge_sets:
        edgeset = graph.edge_sets[edgeset_name]
        num_edges += edgeset.num_edges()
    metrics["num_edges"] = num_edges

  return metrics


def pad_seed_idxs_tensorflow(seed_idxs: "tf.Tensor", size: int) -> "tf.Tensor":
  """Pads seed indices to a static size (jax2tf exports static shapes)."""
  return tf.ensure_shape(
      tf.pad(seed_idxs, [[0, size - tf.shape(seed_idxs)[0]]]), [size]
  )


def schema_to_serving_signature_dict(
    schema_: schema_lib.GraphSchema,
    target_nodeset: Optional[str],
    model_name: str,
    model_uuid: str,
    target_edgeset: Optional[str] = None,
    source_sampling_plan: Optional[Any] = None,
    target_sampling_plan: Optional[Any] = None,
) -> dict[str, Any]:
  """Converts a GraphSchema to a Spanner TRAVERSE_GRAPH serving signature dict.

  Args:
    schema_: The graph schema.
    target_nodeset: The target nodeset name for node prediction.
    model_name: The registered name of the model class.
    model_uuid: The unique identifier of the model instance.
    target_edgeset: Optional target edgeset name for link prediction.
    source_sampling_plan: Optional SamplingPlan for multi-hop GNN traversal
      (used as primary plan for node prediction).
    target_sampling_plan: Optional SamplingPlan for target node traversal in
      edge prediction.

  Returns:
    A dictionary representing the Spanner TRAVERSE_GRAPH instance schema.
  """

  def _convert_plan_edge(plan_edge: Any) -> dict[str, Any]:
    step: dict[str, Any] = {
        "edge": plan_edge.edgeset,
        "width": plan_edge.hop_width,
    }
    if plan_edge.reversed:
      step["reverse"] = True
    if plan_edge.node and plan_edge.node.children:
      step["children"] = [
          _convert_plan_edge(child) for child in plan_edge.node.children
      ]
    return step

  if target_nodeset is None and target_edgeset is None:
    raise ValueError(
        "Either target_nodeset or target_edgeset must be provided."
    )
  if target_nodeset is not None and target_edgeset is not None:
    raise ValueError(
        "target_nodeset and target_edgeset are mutually exclusive."
    )
  for plan in (source_sampling_plan, target_sampling_plan):
    if plan is not None:
      sampling_config_lib.check_supported_options(
          plan,
          None,
          "Spanner TRAVERSE_GRAPH serving signature",
          support_non_with_replacement=True,
          support_multi_visit=True,
          support_non_multi_visit=True,
      )

  target_name = target_nodeset if target_nodeset else target_edgeset
  signature: dict[str, Any] = {
      "title": f"{model_name}_{target_name}_{model_uuid}",
      "type": "object",
      "required": [],
      "properties": {},
  }
  properties = signature["properties"]

  def _collect_visited_elements(
      seed_nodeset: str, sampling_plan: Any | None
  ) -> tuple[set[str], set[str]]:
    visited_nodesets = {seed_nodeset}
    visited_edgesets: set[str] = set()

    def _visit_plan_node(plan_node: Any):
      if plan_node is None:
        return
      if plan_node.nodeset:
        visited_nodesets.add(plan_node.nodeset)
      for plan_edge in plan_node.children:
        if plan_edge.edgeset not in schema_.edge_sets:
          raise ValueError(
              f"Edge set '{plan_edge.edgeset}' in sampling plan is not"
              " defined in schema.edge_sets."
          )
        visited_edgesets.add(plan_edge.edgeset)
        edge_schema = schema_.edge_sets[plan_edge.edgeset]
        visited_nodesets.add(edge_schema.source)
        visited_nodesets.add(edge_schema.target)
        _visit_plan_node(plan_edge.node)

    if sampling_plan is not None and sampling_plan.root is not None:
      _visit_plan_node(sampling_plan.root)
    return visited_nodesets, visited_edgesets

  def _add_graph_to_signature(
      prefix: str,
      input_node: str,
      seed_nodeset: str,
      sampling_plan: Any | None,
  ):
    visited_nodesets, visited_edgesets = _collect_visited_elements(
        seed_nodeset, sampling_plan
    )
    properties[f"{prefix}seed_node_idxs"] = {
        "type": "array",
        "items": {"type": "integer", "format": "int32"},
        "input_node": input_node,
        "field_kind": "seed_node_idxs",
    }

    def _add_features(
        entity_name: str,
        features: dict[str, schema_lib.FeatureSchema],
        is_edge: bool,
    ):
      for feat_name, feat_schema in features.items():
        # Primary keys are identifiers, not model inputs.
        if feat_schema.semantic == schema_lib.FeatureSemantic.PRIMARY_ID:
          continue
        if is_edge:
          feat_key = io_tf_lib.tf_graph_dict_edge_key(entity_name, feat_name)
          label_key = "edge_label"
        else:
          feat_key = io_tf_lib.tf_graph_dict_node_key(entity_name, feat_name)
          label_key = "node_label"
        properties[f"{prefix}{feat_key}"] = {
            **feature_format_lib.feature_schema_to_openapi_type(feat_schema),
            "input_node": input_node,
            label_key: entity_name,
            "property": feat_name,
            "field_kind": "feature",
        }

    for nodeset_name, nodeset_schema in schema_.node_sets.items():
      if nodeset_name not in visited_nodesets:
        continue
      size_key = io_tf_lib.tf_graph_dict_node_key(
          nodeset_name, io_tf_lib.TF_GRAPH_DICT_SIZE_KEY
      )
      properties[f"{prefix}{size_key}"] = {
          "type": "integer",
          "format": "int32",
          "input_node": input_node,
          "node_label": nodeset_name,
          "field_kind": "size",
      }
      _add_features(nodeset_name, nodeset_schema.features, is_edge=False)

    for edge_identifier, edgeset_schema in schema_.edge_sets.items():
      edgeset_name = (
          edge_identifier[1]
          if isinstance(edge_identifier, tuple)
          else edge_identifier
      )
      if edgeset_name not in visited_edgesets:
        continue
      adj_key = io_tf_lib.tf_graph_dict_edge_key(
          edgeset_name, io_tf_lib.TF_GRAPH_DICT_ADJACENCY_KEY
      )
      properties[f"{prefix}{adj_key}"] = {
          "type": "array",
          "min_items": 2,
          "max_items": 2,
          "items": {
              "type": "array",
              "items": {"type": "integer", "format": "int64"},
          },
          "input_node": input_node,
          "edge_label": edgeset_name,
          "field_kind": "adjacency",
      }
      _add_features(edgeset_name, edgeset_schema.features, is_edge=True)

  signature["x-google-gnn-input-graphs"] = []

  if target_edgeset is not None:
    # Link Prediction
    source_input_node = schema_.edge_sets[target_edgeset].source
    target_input_node = schema_.edge_sets[target_edgeset].target
    if not source_input_node or not target_input_node:
      raise ValueError("Source or target input node cannot be empty.")
    source_input_node = str(source_input_node)
    target_input_node = str(target_input_node)

    source_plan = []
    if (
        source_sampling_plan is not None
        and source_sampling_plan.root is not None
    ):
      source_plan = [
          _convert_plan_edge(edge)
          for edge in source_sampling_plan.root.children
      ]
    target_plan = []
    if (
        target_sampling_plan is not None
        and target_sampling_plan.root is not None
    ):
      target_plan = [
          _convert_plan_edge(edge)
          for edge in target_sampling_plan.root.children
      ]

    signature["x-google-gnn-input-graphs"].append({
        "input_node": "source",
        "sampling_plan": source_plan,
    })
    signature["x-google-gnn-input-graphs"].append({
        "input_node": "target",
        "sampling_plan": target_plan,
    })

    _add_graph_to_signature(
        "source_", "source", source_input_node, source_sampling_plan
    )
    _add_graph_to_signature(
        "target_", "target", target_input_node, target_sampling_plan
    )
  else:
    # Node Prediction
    input_node = target_nodeset

    if (
        source_sampling_plan is not None
        and source_sampling_plan.root is not None
    ):
      signature["x-google-gnn-input-graphs"].append({
          "input_node": input_node,
          "sampling_plan": [
              _convert_plan_edge(edge)
              for edge in source_sampling_plan.root.children
          ],
      })
    else:
      signature["x-google-gnn-input-graphs"].append({
          "input_node": input_node,
          "sampling_plan": [],
      })
    # Field names match the inputs of the exported TF function (no prefix).
    _add_graph_to_signature(
        "",
        str(input_node),
        str(target_nodeset),
        source_sampling_plan,
    )

  signature["required"] = list(properties.keys())
  return signature


def project_embedded_graph(
    graph: jax_in_memory_graph_lib.JaxInMemoryGraph,
    embedded_schema: schema_lib.GraphSchema,
    pre_mlp_config: jax_common.GenericLayer,
    *,
    node_prefix: str,
    edge_prefix: str,
    training: bool,
) -> jax_in_memory_graph_lib.JaxInMemoryGraph:
  """Projects embedded node and edge features into the shared hidden space."""
  node_sets = {}
  for nodeset_name in embedded_schema.node_sets:
    nodeset_value = graph.node_sets[nodeset_name]
    pre_mlp = pre_mlp_config.make(name=f"{node_prefix}{nodeset_name}")
    node_sets[nodeset_name] = dataclasses.replace(
        nodeset_value,
        features={
            **nodeset_value.features,
            "embedding": pre_mlp(
                nodeset_value.features["embedding"], training=training
            ),
        },
    )
  edge_sets = {}
  for edgeset_name, edgeset_schema in embedded_schema.edge_sets.items():
    edgeset_value = graph.edge_sets[edgeset_name]
    if "embedding" in edgeset_schema.features:
      pre_mlp_edge = pre_mlp_config.make(name=f"{edge_prefix}{edgeset_name}")
      edge_sets[edgeset_name] = dataclasses.replace(
          edgeset_value,
          features={
              **edgeset_value.features,
              "embedding": pre_mlp_edge(
                  edgeset_value.features["embedding"], training=training
              ),
          },
      )
    else:
      edge_sets[edgeset_name] = edgeset_value
  return dataclasses.replace(graph, node_sets=node_sets, edge_sets=edge_sets)


def check_tf_function_normalizers(
    *normalizers: normalize_lib.GraphNormalizer,
) -> None:
  """Checks that none of normalizers requires runtime seed_timestamps."""
  for normalizer in normalizers:
    if "seed_timestamps" in normalizer.accepted_kwargs:
      # Relative timestamp normalizers need per-query seed timestamps that the
      # static TF graph signature does not accept.
      raise ValueError(
          "to_tensorflow_function is not supported when the normalizer"
          " requires seed_timestamps."
      )

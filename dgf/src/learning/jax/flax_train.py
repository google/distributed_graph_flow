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

"""Generic training loop for FLAX based models (focus on GNNs).

This module provides a flexible training loop for JAX/Flax models,
handling common tasks such as:
  - Checkpointing: Saving and restoring model parameters and optimizer state,
    enabling pre-emption tolerance.
  - Logging: Writing scalar metrics to various backends (see
  `metric_writer.py`).
  - Metrics Accumulation: Efficiently accumulating metrics over steps.
  - Validation: Running evaluation on a validation dataset at regular intervals.
  - Progress Bar: Displaying training progress and metrics using `tqdm`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import math
import operator
import os
import time
from typing import Any, Protocol

from dgf.src.learning import early_stopping_monitor
from dgf.src.learning.jax import common
from dgf.src.learning.jax import metric_writer as metric_writer_lib
from dgf.src.util import log
from dgf.src.util import util
import flax.linen as nn
import jax
import jaxtyping as jt
import optax
import orbax.checkpoint as ocp
import tqdm

_NAN_METRIC_ERROR_MSG = (
    "{split} metric '{metric_name}' became NaN at step {step}. "
    "This is often caused by NaNs in the dataset's features or labels, "
    "or by an unstable model architecture / learning rate."
)

# Computes the loss to minimize and a dictionary of scalar metrics from the
# output of the model on a batch and from the batch itself.
ComputeLossFn = Callable[[Any, Any], tuple[jax.Array, dict[str, Any]]]


# TODO(gbm): Should the input of the train-step be a dataclass instead of
# individual fields e.g. params? This way, it is easier to add new fields
# (e.g., batch norm stats) without breaking existing code.
class TrainStep(Protocol):
  """Function signature for a TrainStep."""

  def __call__(
      self,
      params: optax.Params,
      opt_state: optax.OptState,
      batch: Any,
      rng_key: Any,
  ) -> tuple[optax.Params, optax.OptState, dict[str, Any]]:
    """The call function for a generic training step.

    Args:
      params: The model parameters.
      opt_state: The optimizer state.
      batch: The training batch.
      rng_key: The random key for the training step.

    Returns:
      A tuple containing the updated model params, the updated optimizer state
      and a dictionary of keyed (by string) scalar metrics.
    """
    ...


class ValidStep(Protocol):
  """Function signature for a ValidStep."""

  def __call__(
      self,
      params: optax.Params,
      opt_state: optax.OptState,
      batch: Any,
  ) -> dict[str, Any]:
    """The call function for a generic validation step.

    Args:
      params: The model parameters.
      opt_state: The optimizer state.
      batch: The training batch.

    Returns:
      A dictionary of keyed (by string) scalar metrics.
    """
    ...


class DummyDataFn(Protocol):
  """Function signature for user-defined dummy data preprocessor."""

  def __call__(self, batch: jt.PyTree[jt.ArrayLike]) -> jt.PyTree[jt.ArrayLike]:
    """Call signature for DummyDataFn interface.

    Args:
      batch: A batch of PyTree like data.

    Returns:
      A PyTree structure of jt.Arrays.
    """
    ...


def build_train_step(
    model: nn.Module,
    opt: optax.GradientTransformation,
    compute_loss: ComputeLossFn,
    *,
    rng_streams: Sequence[str] = ("dropout",),
) -> TrainStep:
  """Returns a jitted training step for dgf.jax.train.

  Runs the model in training mode with the random streams in rng_streams, and
  updates the trainable parameters (the "params" variable collection) with opt
  to minimize the loss computed by compute_loss. The batch statistics (the
  "batch_stats" variable collection, e.g., BatchNorm running averages) are not
  trained by the optimizer, but updated by the forward pass.

  Usage example:

  ```python
  train_step = dgf.jax.build_train_step(model, opt, compute_loss)
  result = dgf.jax.train(
      model=model, opt=opt, train_step=train_step, dataset_iterator=train_iter
  )
  ```

  Args:
    model: Model to train, called as model.apply(variables, batch,
      training=True).
    opt: Optimizer whose state covers only the "params" variable collection.
    compute_loss: Computes the loss to minimize and the metrics of a batch from
      the output of the model on the batch.
    rng_streams: Names of the Flax RNG streams passed to model.apply. When a
      single stream is given, rng_key is passed directly to that stream; when
      multiple streams are given, rng_key is split across them.

  Returns:
    The training step. Returned metrics contain "loss" and the metrics returned
    by compute_loss.
  """
  rng_streams = tuple(rng_streams)

  def loss_fn(core_params, batch_stats, batch, rng_key):
    if not rng_streams:
      rngs = {}
    elif len(rng_streams) == 1:
      rngs = {rng_streams[0]: rng_key}
    else:
      keys = jax.random.split(rng_key, len(rng_streams))
      rngs = dict(zip(rng_streams, keys))
    if batch_stats:
      output, mutated_variables = model.apply(
          {**core_params, "batch_stats": batch_stats},
          batch,
          training=True,
          rngs=rngs,
          mutable=["batch_stats"],
      )
      batch_stats = mutated_variables["batch_stats"]
    else:
      output = model.apply(core_params, batch, training=True, rngs=rngs)
    loss, metrics = compute_loss(output, batch)
    return loss, (metrics, batch_stats)

  def train_step(params, opt_state, batch, rng_key):
    core_params = {"params": params["params"]} if "params" in params else {}
    batch_stats = params.get("batch_stats", {})
    (loss, (metrics, batch_stats)), grads = jax.value_and_grad(
        loss_fn, has_aux=True
    )(core_params, batch_stats, batch, rng_key)
    updates, opt_state = opt.update(grads, opt_state, core_params)
    new_params = optax.apply_updates(core_params, updates)
    if "batch_stats" in params:
      new_params = {**new_params, "batch_stats": batch_stats}  # pyrefly: ignore[invalid-argument]
    return new_params, opt_state, {"loss": loss, **metrics}

  return jax.jit(train_step)


def build_valid_step(
    model: nn.Module,
    compute_loss: ComputeLossFn,
    *,
    rngs: Mapping[str, jax.Array] | None = None,
) -> ValidStep:
  """Returns a jitted validation step for dgf.jax.train.

  Runs the model in inference mode, without dropout and using BatchNorm running
  averages.

  Usage example:

  ```python
  valid_step = dgf.jax.build_valid_step(model, compute_loss)
  result = dgf.jax.train(
      model=model,
      opt=opt,
      train_step=train_step,
      valid_step=valid_step,
      dataset_iterator=train_iter,
      valid_dataset_iterator_fn=make_valid_iter,
  )
  ```

  Args:
    model: Model to evaluate, called as model.apply(variables, batch,
      training=False).
    compute_loss: Computes the loss and metrics of a batch from the output of
      the model on the batch.
    rngs: Optional fixed RNG streams passed to model.apply during evaluation
      (e.g., {"masking": jax.random.PRNGKey(0)} for deterministic evaluation
      masking in GraphMAE).

  Returns:
    The validation step. Returned metrics contain "loss" and the metrics
    returned by compute_loss.
  """

  def valid_step(params, opt_state, batch):
    del opt_state  # Unused.
    if rngs is None:
      output = model.apply(params, batch, training=False)
    else:
      output = model.apply(params, batch, training=False, rngs=dict(rngs))
    loss, metrics = compute_loss(output, batch)
    return {"loss": loss, **metrics}

  return jax.jit(valid_step)


@jax.jit
def _add_metrics(
    accumulated: dict[str, jax.Array], values: dict[str, jax.Array]
) -> dict[str, jax.Array]:
  """Adds two dictionaries of metrics in a single device computation."""
  return jax.tree.map(operator.add, accumulated, values)


@jax.jit
def _split_rng_key(rng_key: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Splits a key into the key of the next steps and the key of this step."""
  next_rng_key, step_key = jax.random.split(rng_key, 2)
  return next_rng_key, step_key


class MetricAccumulator:
  """Basic structure to accumulate jax metric values without host sync."""

  def __init__(self):
    self._reset()

  def _reset(self):
    self.acc = {}
    self.count = 0

  def add(self, values: dict[str, jax.Array]):
    """Add a dictionary of jax metric values to the accumulator."""
    if self.count == 0:
      self.acc = values
    else:
      self.acc = _add_metrics(self.acc, values)
    self.count += 1

  def get_and_reset(self) -> dict[str, float]:
    """Returns accumulated metrics as Python floats and resets."""
    if self.count == 0:
      return {}
    # Fetches all the values from the device at once.
    values = jax.device_get(self.acc)
    ret = {k: values[k].item() / self.count for k in self.acc}
    self._reset()
    return ret


def _append_to_display_dict(
    metrics: dict[str, float], prefix: str, output: dict[str, str]
):
  """Formats float metrics and appends them to a string dictionary."""
  for k, v in metrics.items():
    output[f"{prefix}{k}"] = f"{v:.4f}"


def _set_status(
    metric_writer: metric_writer_lib.MetricWriter, status: str
) -> None:
  """Updates the status text on writers that support it."""
  if hasattr(metric_writer, "set_status"):
    metric_writer.set_status(status)


LogItem = common.LogItem
StopReason = common.StopReason


@dataclasses.dataclass
class TrainResult:
  """Output of the "train" method.

  Attributes:
    model_params: The trained model parameters.
    opt_state: The final optimizer state.
    train_logs: A list of LogItem objects containing the training metrics.
    valid_logs: A list of LogItem objects containing the validation metrics.
    num_train_step: Number of training steps.
    stop_reason: Why the training stopped.
  """

  model_params: optax.Params
  opt_state: optax.OptState
  train_logs: list[LogItem]
  valid_logs: list[LogItem]
  num_train_step: int
  stop_reason: StopReason


@dataclasses.dataclass(frozen=True)
class CheckpointState:
  """State saved to or restored from a checkpoint.

  Attributes:
    model_params: Model parameters.
    opt_state: Optimizer state.
    rng_key: PRNG key for reproducibility.
    step: Training step index of the checkpoint.
    es_state: Optional early stopping monitor state.
  """

  model_params: optax.Params
  opt_state: optax.OptState
  rng_key: Any
  step: int = 0
  es_state: dict[str, Any] | None = None


def _save_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    state: CheckpointState,
) -> None:
  """Saves model parameters, optimizer state, PRNG key, and monitor state."""
  save_item = {
      "params": state.model_params,
      "opt_state": state.opt_state,
      "rng_key": state.rng_key,
  }
  if state.es_state is not None:
    save_item["es_state"] = state.es_state
  checkpoint_manager.save(state.step, args=ocp.args.PyTreeSave(save_item))


def _restore_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    target: CheckpointState,
) -> CheckpointState | None:
  """Restores model parameters, optimizer state, PRNG key, and monitor state."""
  log.info(f"Checking for existing checkpoints {checkpoint_manager.directory}")
  latest_step: int | None = checkpoint_manager.latest_step()
  if latest_step is None:
    log.info(
        "No existing checkpoint found in %s.", checkpoint_manager.directory
    )
    return None

  log.info(
      "Restoring state from step %d found in %s.",
      latest_step,
      checkpoint_manager.directory,
  )
  target_item = {
      "params": target.model_params,
      "opt_state": target.opt_state,
      "rng_key": target.rng_key,
  }
  if target.es_state is not None:
    # Orbax partial_restore keeps target leaves for keys absent on disk.
    # Use a sentinel best_step (-1) to detect checkpoints without es_state.
    target_item["es_state"] = {**target.es_state, "best_step": -1}

  restored_state = checkpoint_manager.restore(
      latest_step,
      args=ocp.args.PyTreeRestore(
          item=target_item,
          restore_args=ocp.checkpoint_utils.construct_restore_args(target_item),
          partial_restore=True,
      ),
  )
  if "params" not in restored_state:
    raise ValueError("Restored state does not contain 'params'.")
  if "opt_state" not in restored_state:
    raise ValueError("Restored state does not contain 'opt_state'.")

  if "rng_key" in restored_state and restored_state["rng_key"] is not None:
    rng_key = restored_state["rng_key"]
  else:
    rng_key = jax.random.fold_in(target.rng_key, latest_step)

  es_state = restored_state.get("es_state")
  if es_state is not None and es_state.get("best_step") == -1:
    # Checkpoint predates any recorded validation loss; keep monitor fresh.
    es_state = None

  return CheckpointState(
      model_params=restored_state["params"],
      opt_state=restored_state["opt_state"],
      rng_key=rng_key,
      step=latest_step,
      es_state=es_state,
  )


# TODO(bmayer): Support user-defined best_step fns?
def train(
    model: nn.Module,
    opt: optax.GradientTransformation,
    train_step: TrainStep,
    dataset_iterator: Iterator[Any],
    num_train_steps: int,
    rng_key: Any,
    *,
    model_params: optax.Params | None = None,
    opt_state: optax.OptState | None = None,
    dummy_data: jt.PyTree[jt.ArrayLike] | None = None,
    dummy_data_fn: DummyDataFn | None = None,
    working_path: str | None = None,
    metric_writer: metric_writer_lib.MetricWriter | None = None,
    checkpoint_manager: ocp.CheckpointManager | None = None,
    train_log_every_n_steps: int = 100,
    checkpoint_every_n_steps: int | None = None,
    checkpoint_every_n_minutes: float | None = 10.0,
    disable_progress_bar: bool = False,
    display_model_structure: bool = False,
    valid_every_n_steps: int = 1000,
    valid_step: ValidStep | None = None,
    valid_dataset_iterator_fn: Callable[[], Iterator[Any]] | None = None,
    print_logs: bool = False,
    print_initial_model_params: bool = False,
    max_training_time_seconds: int | None = None,
    export_metrics_to_xm: bool = False,
    monitoring_port: int | None = None,
    early_stopping: (
        early_stopping_monitor.EarlyStoppingMonitorConfig | None
    ) = None,
    early_stopping_keep_best_param: bool = True,
    aot_compile: bool = True,
    prefetch: bool | int = 2,
) -> TrainResult:
  """Trains a Flax module with a flexible and feature-rich training loop.

  This function orchestrates the training process, including:
    - Initialization of model parameters and optimizer state.
    - Iterating over the training dataset.
    - Executing custom training steps.
    - Periodic validation on a separate dataset.
    - Checkpointing model state for pre-emption tolerance.
    - Logging metrics to various backends and the console.
    - Displaying progress with a tqdm progress bar.

  Args:
    model: A `flax.linen.Module` instance to be trained.
    opt: An `optax.GradientTransformation` optimizer instance.
    train_step: A callable matching the `TrainStep` protocol, responsible for a
      single training step, including forward pass, loss calculation, backward
      pass, and optimizer update.
    dataset_iterator: An iterator yielding batches of training data.
    num_train_steps: The total number of training steps to perform.
    rng_key: A JAX PRNG key for random operations.
    model_params: Optional initial model parameters. If `None`, parameters are
      initialized using `model.init` with `dummy_data` or the first batch from
      `dataset_iterator`. This is typically a PyTree containing tensors.
    opt_state: Optional initial optimizer state. If `None`, it's initialized
      using `opt.init` with the `model_params`.
    dummy_data: Optional sample data matching the model's input structure, used
      for model initialization if `model_params` is not provided. Mutually
      exclusive with `dummy_data_fn`.
    dummy_data_fn: An optional callable that takes a batch from
      `dataset_iterator` and returns the model input. Used for model
      initialization if `model_params` and `dummy_data` are not provided. Useful
      when the iterator yields more than just the model input (e.g., labels).
    working_path: Optional directory path for saving checkpoints and metrics.
      Required if `checkpoint_manager` or `metric_writer` are not provided.
    metric_writer: An optional `MetricWriter` (e.g. a
      `clu.metric_writers.MetricWriter`) for logging metrics. If `None`, a
      default writer is created (see `create_default_metric_writer`).
    checkpoint_manager: An optional `orbax.checkpoint.CheckpointManager` for
      handling model checkpointing. If `None` and `working_path` is provided, a
      default manager will be created.
    train_log_every_n_steps: The frequency (in steps) at which training metrics
      are accumulated, logged, and displayed.
    checkpoint_every_n_steps: The frequency (in steps) at which model
      checkpoints are saved. If `None`, step-based periodic checkpointing is
      disabled.
    checkpoint_every_n_minutes: The frequency (in minutes) at which model
      checkpoints are saved. If `None`, time-based periodic checkpointing is
      disabled. Note that the final checkpoint at the end of training is always
      saved when `checkpoint_manager` or `working_path` is provided.
    disable_progress_bar: If `True`, the tqdm progress bar will be suppressed.
    display_model_structure: If `True`, the model structure will be printed
      using `model.tabulate` before training starts.
    valid_every_n_steps: The frequency (in steps) at which validation is
      performed.
    valid_step: A callable matching the `ValidStep` protocol, responsible for a
      single validation step. Required if `valid_dataset_iterator_fn` is
      provided.
    valid_dataset_iterator_fn: A callable that returns a new iterator over the
      validation dataset each time validation is run. Required if `valid_step`
      is provided.
    print_logs: If `True`, metrics will be printed to the console at each
      logging interval.
    print_initial_model_params: If `True`, the shapes of the initial model
      parameters and optimizer state will be logged.
    max_training_time_seconds: If specified, the maximum time in seconds to
      train for.
    export_metrics_to_xm: If True, metrics will be exported to XManager.
    monitoring_port: Optional localhost TCP port for a live HTTP monitoring
      server displaying training and validation metrics (0 picks an ephemeral
      free port; None disables the server).
    early_stopping: If specified, enables early stopping using the "loss" metric
      of the validation dataset.
    early_stopping_keep_best_param: If true, and if early stopping is enabled,
      returns the lowest loss. This option leads to better quality model but
      consumes more memory.
    aot_compile: If True and `train_step` is a jitted function, compiles the
      training step ahead of time before the training loop starts, separating
      compilation time from training throughput measurements.
    prefetch: Number of batches to prefetch asynchronously on a background
      thread. If True, defaults to 2. If False or 0, prefetching is disabled.

  Returns:
    A `TrainResult` dataclass containing:
      - `model_params`: The trained model parameters.
      - `opt_state`: The final optimizer state.
      - `train_logs`: A list of `LogItem` for training metrics.
      - `valid_logs`: A list of `LogItem` for validation metrics.
      - `stop_reason`: Why the training stopped.
  """

  if dummy_data is not None and dummy_data_fn is not None:
    raise ValueError(
        "Do not simultaneously provide dummy data and a dummy data callable"
        " function."
    )

  if dummy_data_fn is not None and not callable(dummy_data_fn):
    raise ValueError("`dummy_data_fn` must be a callable function.")

  if (valid_step is None) != (valid_dataset_iterator_fn is None):
    raise ValueError(
        "valid_step and valid_dataset_iterator_fn must either both be"
        " provided or both be None."
    )

  with contextlib.ExitStack() as stack:
    owns_metric_writer = metric_writer is None
    if metric_writer is None:
      metric_writer = metric_writer_lib.create_default_metric_writer(
          working_path=working_path,
          export_metrics_to_xm=export_metrics_to_xm,
          monitoring_port=monitoring_port,
      )
    if owns_metric_writer:
      stack.callback(metric_writer.close)
    stack.callback(metric_writer.flush)

    if prefetch:
      prefetch_size = 2 if isinstance(prefetch, bool) else int(prefetch)
      if prefetch_size > 0:
        dataset_iterator = util.prefetch_iterator(
            dataset_iterator, prefetch_size=prefetch_size
        )
    if hasattr(dataset_iterator, "close"):
      stack.callback(dataset_iterator.close)

    return _run_training_loop(
        model=model,
        opt=opt,
        train_step=train_step,
        dataset_iterator=dataset_iterator,
        num_train_steps=num_train_steps,
        rng_key=rng_key,
        model_params=model_params,
        opt_state=opt_state,
        dummy_data=dummy_data,
        dummy_data_fn=dummy_data_fn,
        working_path=working_path,
        metric_writer=metric_writer,
        checkpoint_manager=checkpoint_manager,
        train_log_every_n_steps=train_log_every_n_steps,
        checkpoint_every_n_steps=checkpoint_every_n_steps,
        checkpoint_every_n_minutes=checkpoint_every_n_minutes,
        disable_progress_bar=disable_progress_bar,
        display_model_structure=display_model_structure,
        valid_every_n_steps=valid_every_n_steps,
        valid_step=valid_step,
        valid_dataset_iterator_fn=valid_dataset_iterator_fn,
        print_logs=print_logs,
        print_initial_model_params=print_initial_model_params,
        max_training_time_seconds=max_training_time_seconds,
        early_stopping=early_stopping,
        early_stopping_keep_best_param=early_stopping_keep_best_param,
        aot_compile=aot_compile,
    )


def _run_training_loop(
    *,
    model: nn.Module,
    opt: optax.GradientTransformation,
    train_step: TrainStep,
    dataset_iterator: Iterator[Any],
    num_train_steps: int,
    rng_key: Any,
    model_params: optax.Params | None,
    opt_state: optax.OptState | None,
    dummy_data: jt.PyTree[jt.ArrayLike] | None,
    dummy_data_fn: DummyDataFn | None,
    working_path: str | None,
    metric_writer: metric_writer_lib.MetricWriter,
    checkpoint_manager: ocp.CheckpointManager | None,
    train_log_every_n_steps: int,
    checkpoint_every_n_steps: int | None,
    checkpoint_every_n_minutes: float | None,
    disable_progress_bar: bool,
    display_model_structure: bool,
    valid_every_n_steps: int,
    valid_step: ValidStep | None,
    valid_dataset_iterator_fn: Callable[[], Iterator[Any]] | None,
    print_logs: bool,
    print_initial_model_params: bool,
    max_training_time_seconds: int | None,
    early_stopping: early_stopping_monitor.EarlyStoppingMonitorConfig | None,
    early_stopping_keep_best_param: bool,
    aot_compile: bool,
) -> TrainResult:
  """Executes initialization, training, validation, and checkpointing."""
  first_batch = None
  pending_first_batch = None
  if model_params is None:
    _set_status(metric_writer, "Initializing model")
    if dummy_data is None:
      log.info("Generate first batch to initialize model")
      first_batch = next(dataset_iterator)
      pending_first_batch = first_batch
      if dummy_data_fn is not None:
        dummy_data = dummy_data_fn(first_batch)
      else:
        dummy_data = first_batch
    else:
      first_batch = dummy_data

    with util.print_timer("Create model variables", True):
      rng_key, model_key = jax.random.split(rng_key, 2)
      model_params = model.init(model_key, dummy_data, training=True)
      # WARNING: "model_params" is a dictionary containing the model params in
      # the "params" key. It is not the model param directly.

    if display_model_structure:
      model_structure = model.tabulate(
          model_key,
          dummy_data,
          training=True,
          console_kwargs={"width": 800, "force_terminal": False},
      )
      log.info(f"Model structure:\n{model_structure}")

    if print_initial_model_params:
      common.log_info_shape("Initial model parameters", model_params)

  if opt_state is None:
    model_params_without_batch_stats = {
        k: v for k, v in model_params.items() if k != "batch_stats"  # pyrefly: ignore[missing-attribute]
    }
    opt_state = opt.init(model_params_without_batch_stats)

    if print_initial_model_params:
      common.log_info_shape("Initial opt parameters", opt_state)

  if early_stopping is not None:
    es_monitor = early_stopping_monitor.EarlyStoppingMonitor(early_stopping)
  else:
    es_monitor = None

  state = CheckpointState(
      model_params=model_params,
      opt_state=opt_state,
      rng_key=rng_key,
      step=0,
      es_state=None,
  )

  # Check for existing checkpoints (pre-emption tolerance).
  if checkpoint_manager is None:
    if working_path is not None:
      # Checkpoints are written asynchronously: `save` only blocks for the
      # device-to-host copy, and the (possibly slow, e.g. on CNS) write happens
      # in a background thread.
      options = ocp.CheckpointManagerOptions(
          max_to_keep=3, create=True, enable_async_checkpointing=True
      )
      checkpoint_manager = ocp.CheckpointManager(
          os.path.join(working_path, "checkpoints"),
          options=options,
      )
    else:
      checkpoint_manager = None

  if checkpoint_manager is not None:
    _set_status(metric_writer, "Restoring checkpoint")
    restore_target = dataclasses.replace(
        state,
        es_state=(
            es_monitor.get_template_state(model_params)
            if es_monitor is not None
            else None
        ),
    )
    restored = _restore_checkpoint(
        checkpoint_manager=checkpoint_manager,
        target=restore_target,
    )
    if restored is not None:
      state = restored
      if es_monitor is not None and state.es_state is not None:
        es_monitor.set_state(state.es_state)

  # Accumulate training metrics until the next log.
  train_metric_accumulator = MetricAccumulator()

  # Dictionary of the last computed validation metrics.
  last_valid_metrics = {}

  # Dictionary of the last computed metrics (including train and validation)
  # that are displayed in the progress bar.
  list_display_dict = {}
  train_metrics = {}

  validation_duration_was_printed = False

  train_logs = []
  valid_logs = []

  def run_valid_logs(
      step: int, print_duration: bool, status: str = "Validation"
  ) -> dict[str, float]:
    """Computes and logs validation metrics for step."""
    if valid_step is None:
      return last_valid_metrics
    _set_status(metric_writer, status)
    valid_metric_accumulator = MetricAccumulator()
    with jax.profiler.TraceAnnotation("validation"):

      start_time = time.time()
      for batch in valid_dataset_iterator_fn():  # pyrefly: ignore[not-callable]
        with jax.profiler.TraceAnnotation("valid step"):
          step_valid_metrics = valid_step(
              params=state.model_params,
              opt_state=state.opt_state,
              batch=batch,
          )
          valid_metric_accumulator.add(step_valid_metrics)
      end_time = time.time()
      str_duration = util.format_duration(end_time - start_time)
      if print_duration:
        pbar.write(f"Validation loop took {str_duration} (only printed once)")

      if valid_metric_accumulator.count == 0:
        raise ValueError(
            "The validation dataset iterator didn't yield any batches. Make"
            " sure the validation dataset contains at least one batch of data."
        )
      valid_metrics = valid_metric_accumulator.get_and_reset()
      for metric_name, value in valid_metrics.items():
        if math.isnan(value):
          raise ValueError(
              _NAN_METRIC_ERROR_MSG.format(
                  split="Validation", metric_name=metric_name, step=step
              )
          )
      valid_logs.append(LogItem(metrics=valid_metrics, step=step))

      metric_writer.write_scalars(
          step, {f"valid-{k}": v for k, v in valid_metrics.items()}
      )

      if print_logs:
        display_dict = {"step": str(step)}
        _append_to_display_dict(train_metrics, "train-", display_dict)
        _append_to_display_dict(valid_metrics, "valid-", display_dict)
        log_str = " ".join([f"{k}:{v}" for k, v in display_dict.items()])
        pbar.write(log_str)
      return valid_metrics

  if valid_every_n_steps is not None:
    log.info("Will validate model every %s step(s)", valid_every_n_steps)
  if checkpoint_every_n_steps is not None:
    log.info("Will checkpoint model every %s step(s)", checkpoint_every_n_steps)
  if checkpoint_every_n_minutes is not None:
    log.info(
        "Will checkpoint model every %s minute(s)", checkpoint_every_n_minutes
    )

  if aot_compile and hasattr(train_step, "lower"):
    sample_batch = first_batch if first_batch is not None else dummy_data
    if sample_batch is not None:
      _set_status(metric_writer, "Compiling model")
      with util.print_timer("Compile train step", True):
        # .lower() only traces shapes/dtypes; keep state.rng_key unchanged so
        # aot_compile=True/False and resumed runs share the same RNG stream.
        _, aot_step_key = _split_rng_key(state.rng_key)
        train_step = train_step.lower(
            state.model_params,
            state.opt_state,
            sample_batch,
            aot_step_key,
        ).compile()

  log.info("Start training.")
  _set_status(metric_writer, "Training")
  start_time = time.time()
  pbar = tqdm.tqdm(
      range(state.step + 1, num_train_steps + 1),
      total=num_train_steps,
      initial=state.step,
      disable=disable_progress_bar,
      desc="Training",
  )
  last_checkpoint_time = time.monotonic()
  stop_reason = StopReason.MAX_NUM_TRAIN_STEPS
  for step in pbar:
    with jax.profiler.StepTraceAnnotation("train", step_num=step):
      if max_training_time_seconds is not None:
        elapsed_time = time.time() - start_time
        if elapsed_time > max_training_time_seconds:
          log.info(
              "Max training time of %s seconds exceeded. Stopping training.",
              max_training_time_seconds,
          )
          stop_reason = StopReason.MAX_TRAINING_TIME
          break

      rng_key, step_key = _split_rng_key(state.rng_key)
      with jax.profiler.TraceAnnotation("gen batch"):
        if pending_first_batch is not None:
          # Reuse the batch pulled for model.init instead of dropping it.
          batch = pending_first_batch
          pending_first_batch = None
        else:
          batch = next(dataset_iterator, None)
      if batch is None:
        log.info("Dataset iterator depleted (returned None). Stopping training")
        stop_reason = StopReason.DATASET_EXHAUSTED
        break

      with jax.profiler.TraceAnnotation("train step"):
        new_params, new_opt_state, metrics = train_step(
            state.model_params,
            state.opt_state,
            batch,
            step_key,
        )
        state = dataclasses.replace(
            state,
            model_params=new_params,
            opt_state=new_opt_state,
            rng_key=rng_key,
            step=step,
        )
        train_metric_accumulator.add(metrics)

      # Training metrics + logging
      if train_log_every_n_steps > 0 and step % train_log_every_n_steps == 0:
        train_metrics = train_metric_accumulator.get_and_reset()
        for metric_name, value in train_metrics.items():
          if math.isnan(value):
            raise ValueError(
                _NAN_METRIC_ERROR_MSG.format(
                    split="Training", metric_name=metric_name, step=step
                )
            )
        train_logs.append(LogItem(metrics=train_metrics, step=step))

        metric_writer.write_scalars(
            step, {f"train-{k}": v for k, v in train_metrics.items()}
        )

        display_dict = {"step": str(step)}
        _append_to_display_dict(train_metrics, "train-", display_dict)
        _append_to_display_dict(last_valid_metrics, "valid-", display_dict)

        pbar.set_postfix(display_dict)
        list_display_dict = display_dict

      # Validation metrics + logging
      if valid_every_n_steps is not None and step % valid_every_n_steps == 0:
        last_valid_metrics = run_valid_logs(
            step, print_duration=not validation_duration_was_printed
        )
        _set_status(metric_writer, "Training")
        validation_duration_was_printed = True
        if es_monitor is not None and "loss" in last_valid_metrics:
          es_monitor.add_loss(
              step, last_valid_metrics["loss"], state.model_params
          )
          state = dataclasses.replace(
              state,
              es_state=es_monitor.get_state(),
          )
          if es_monitor.should_stop():
            log.info("Early stopping triggered at step %s.", step)
            stop_reason = StopReason.EARLY_STOPPING
            break

      # Checkpointing
      if checkpoint_manager is not None:
        should_checkpoint_steps = (
            checkpoint_every_n_steps is not None
            and step % checkpoint_every_n_steps == 0
        )
        should_checkpoint_time = (
            checkpoint_every_n_minutes is not None
            and (time.monotonic() - last_checkpoint_time)
            >= checkpoint_every_n_minutes * 60.0
        )
        if should_checkpoint_steps or should_checkpoint_time:
          if checkpoint_manager.is_saving_in_progress():
            # Skip this checkpoint instead of blocking the training until the
            # previous (asynchronous) checkpoint is written.
            log.info(
                "Skip checkpoint at step %d: previous save in progress.", step
            )
          else:
            _save_checkpoint(
                checkpoint_manager=checkpoint_manager,
                state=state,
            )
          last_checkpoint_time = time.monotonic()
  # Final logging
  if (es_monitor is None or not es_monitor.should_stop()) and state.step > 0:
    if valid_every_n_steps is None or state.step % valid_every_n_steps != 0:
      last_valid_metrics = run_valid_logs(
          state.step,
          print_duration=not validation_duration_was_printed,
          status="Final evaluation",
      )
      validation_duration_was_printed = True
      if es_monitor is not None and "loss" in last_valid_metrics:
        es_monitor.add_loss(
            state.step, last_valid_metrics["loss"], state.model_params
        )
        state = dataclasses.replace(
            state,
            es_state=es_monitor.get_state(),
        )

  # Restore best parameters if enabled and early stopping was requested
  num_train_step = state.step
  if es_monitor is not None and early_stopping_keep_best_param:
    if es_monitor.best_params is not None:
      log.info(
          "Restoring best model parameters with validation loss %f from"
          " step %d",
          es_monitor.best_loss,
          es_monitor.best_step,
      )
      state = dataclasses.replace(
          state,
          model_params=es_monitor.best_params,
          es_state=es_monitor.get_state(),
      )
      assert es_monitor.best_step is not None
      num_train_step = es_monitor.best_step

  # Final checkpointing
  if checkpoint_manager is not None and state.step > 0:
    _set_status(metric_writer, "Saving final checkpoint")
    pbar.write("Saving final checkpoint...")
    # Wait for the in-flight periodic checkpoint (if any) before saving the
    # final one. The step might already be saved by the periodic checkpoint.
    checkpoint_manager.wait_until_finished()
    if state.step not in checkpoint_manager.all_steps():
      _save_checkpoint(
          checkpoint_manager=checkpoint_manager,
          state=state,
      )
      checkpoint_manager.wait_until_finished()
    pbar.write(
        f"Training complete. Final model saved at step {state.step}.",
    )

  log.info(f"Final metrics: {list_display_dict}")

  return TrainResult(
      model_params=state.model_params,
      opt_state=state.opt_state,
      train_logs=train_logs,
      valid_logs=valid_logs,
      num_train_step=num_train_step,
      stop_reason=stop_reason,
  )

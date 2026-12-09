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

"""Training utilities shared by the ten-lines-of-code models.

A model is trained with `flax_train.train` and the utilities of this module as
follows:

  ```python
  def compute_loss(output, batch):
    loss = ...  # Computed from the model output and the batch labels.
    return loss, {"accuracy": ...}

  opt = training.build_optimizer(hparams, num_train_steps)
  flax_train.train(
      model=model,
      opt=opt,
      train_step=training.build_train_step(model, opt, compute_loss),
      valid_step=training.build_valid_step(model, compute_loss),
      ...
  )
  ```
"""

from collections.abc import Callable, Iterator
from typing import TypeVar

from dgf.src.learning.jax import flax_train
from dgf.src.learning.ten_lines import common
from dgf.src.util import log
from dgf.src.util import util
import jax
import optax
import tqdm

_Batch = TypeVar("_Batch")

# Re-exported from flax_train for backwards compatibility with ten-lines
# callers.
ComputeLossFn = flax_train.ComputeLossFn
build_train_step = flax_train.build_train_step
build_valid_step = flax_train.build_valid_step


def clamp_warmup_steps(
    warmup_steps: int | None, num_train_steps: int | None
) -> int | None:
  """Clamps warmup_steps to [0, num_train_steps - 1]."""
  if warmup_steps is None:
    return None
  clamped = max(0, warmup_steps)
  if num_train_steps is None:
    return clamped
  return min(clamped, max(0, num_train_steps - 1))


def resolve_warmup_steps(
    warmup_steps: int | None,
    num_train_steps: int | None,
    valid_every_n_steps: int,
) -> int | None:
  """Selects and clamps warmup steps for ten-lines trainers."""
  if warmup_steps is None:
    if num_train_steps is None:
      return None
    warmup_steps = min(
        200, max(1, min(num_train_steps // 10, valid_every_n_steps))
    )
  return clamp_warmup_steps(warmup_steps, num_train_steps)


def learning_rate_schedule(
    learning_rate: float,
    num_train_steps: int | None,
    warmup_steps: int | None = None,
) -> optax.Schedule:
  """Returns a linear warmup followed by a cosine decay of the learning rate.

  The learning rate increases linearly from 0 to `learning_rate` during the
  first `warmup_steps` steps, and then decays to 0 at step `num_train_steps`
  following a cosine.

  Args:
    learning_rate: The maximum learning rate, reached at the end of the warmup.
    num_train_steps: The total number of training steps.
    warmup_steps: The number of warmup steps. If None, uses `min(200, 1 +
      num_train_steps // 5)`. If 0, there is no warmup.

  Returns:
    The learning rate schedule.
  """
  num_train_steps = num_train_steps or 100_000
  if warmup_steps is None:
    warmup_steps = min(200, 1 + num_train_steps // 5)
  warmup_steps = clamp_warmup_steps(warmup_steps, num_train_steps)
  assert warmup_steps is not None
  decay = optax.cosine_decay_schedule(
      init_value=learning_rate,
      decay_steps=max(1, num_train_steps - warmup_steps),
  )
  if warmup_steps == 0:
    return decay
  return optax.join_schedules(
      schedules=[
          optax.linear_schedule(
              init_value=0.0,
              end_value=learning_rate,
              transition_steps=warmup_steps,
          ),
          decay,
      ],
      boundaries=[warmup_steps],
  )


def build_optimizer(
    hparams: common.HParam, num_train_steps: int | None
) -> optax.GradientTransformation:
  """Returns the optimizer of the ten-lines models.

  The optimizer is AdamW with the learning rate schedule of
  `learning_rate_schedule`, optionally applied on gradients clipped to a global
  norm of `hparams.gradient_clip_norm`.

  Args:
    hparams: The hyper-parameters of the model. Defines the learning rate, the
      weight decay, the warmup and the gradient clipping.
    num_train_steps: The total number of training steps.

  Returns:
    The optimizer.
  """
  adamw = optax.adamw(
      learning_rate=learning_rate_schedule(
          hparams.learning_rate, num_train_steps, hparams.warmup_steps
      ),
      weight_decay=hparams.opt_weight_decay,
  )
  if hparams.gradient_clip_norm is None:
    return adamw
  return optax.chain(optax.clip_by_global_norm(hparams.gradient_clip_norm), adamw)


def _num_valid_batches(
    num_examples: int | None,
    batch_size: int,
    drop_remainder: bool,
    num_valid_steps: int | None,
) -> int | None:
  """Returns the expected number of validation batches, or None if unknown."""
  if num_examples is None:
    num_batches = None
  else:
    num_batches = util.num_batches(
        num_examples, batch_size=batch_size, drop_remainder=drop_remainder
    )
  if num_valid_steps is not None:
    if num_batches is None:
      num_batches = num_valid_steps
    else:
      num_batches = min(num_batches, num_valid_steps)
  return num_batches


def cache_valid_dataset(
    valid_dataset_iterator_fn: Callable[[], Iterator[_Batch]],
    *,
    num_examples: int | None,
    batch_size: int,
    drop_remainder: bool,
    num_valid_steps: int | None,
    verbose: int,
) -> Callable[[], Iterator[_Batch]]:
  """Caches the batches of a validation dataset in memory.

  The validation batches are generated and cached the first time the returned
  function is called. The following calls yield the cached batches. If the
  device runs out of memory while caching, the batches are generated on the fly
  for this call and all the following ones instead.

  Args:
    valid_dataset_iterator_fn: Returns a new iterator over the validation
      batches each time it is called.
    num_examples: The number of validation examples, or None if unknown. Only
      used to display the caching progress.
    batch_size: The number of examples in a batch. Only used to display the
      caching progress.
    drop_remainder: Whether the last incomplete batch is dropped. Only used to
      display the caching progress.
    num_valid_steps: The maximum number of validation batches, or None if
      unlimited. Only used to display the caching progress.
    verbose: The verbosity level.

  Returns:
    A function returning a new iterator over the (cached) validation batches
    each time it is called.
  """
  num_batches = _num_valid_batches(
      num_examples, batch_size, drop_remainder, num_valid_steps
  )
  cached_batches: list[_Batch] | None = None
  caching_failed = False

  def cached_valid_dataset_iterator_fn() -> Iterator[_Batch]:
    nonlocal cached_batches, caching_failed
    if caching_failed:
      yield from valid_dataset_iterator_fn()
      return
    if cached_batches is None:
      batches = []
      try:
        with util.print_timer("Caching validation dataset", verbose >= 1):
          batch_iterator = valid_dataset_iterator_fn()
          if verbose >= 2:
            batch_iterator = tqdm.tqdm(
                batch_iterator,
                total=num_batches,
                desc="Caching validation dataset",
            )
          for batch in batch_iterator:
            batches.append(batch)
      except (jax.errors.JaxRuntimeError, RuntimeError, ValueError) as e:
        batches.clear()
        if "RESOURCE_EXHAUSTED" not in str(e):
          raise
        log.warning(
            "Out of device memory while caching validation dataset (%s);"
            " falling back to uncached validation dataset.",
            e,
        )
        caching_failed = True
        yield from valid_dataset_iterator_fn()
        return
      if verbose >= 1:
        log.info("Number of cache validation batches: %d", len(batches))
      cached_batches = batches
    yield from cached_batches

  return cached_valid_dataset_iterator_fn

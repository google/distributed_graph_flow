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

"""Utility functions for the DGF project."""

import collections
from collections.abc import Iterator
import contextlib
import datetime
import math
import queue
import threading
import time
from typing import Any, TypeVar
from dgf.src.util import log
import numpy as np


def format_duration(seconds: float) -> str:
  """Formats a duration in seconds into a human-readable string.

  For example:
    1h 30m 0s
    34m 5s
    56.32s (print the second decimal if less than 1 minute)

  Args:
    seconds: The duration in seconds.

  Returns:
    A human-readable string representing the duration.
  """
  hours = int(seconds // 3600)
  seconds %= 3600
  minutes = int(seconds // 60)
  seconds %= 60

  if hours > 0:
    return f"{hours}h {minutes}m {int(seconds)}s"
  elif minutes > 0:
    return f"{minutes}m {int(seconds)}s"
  else:
    return f"{seconds:.2f}s"


@contextlib.contextmanager
def print_timer(message: str, enabled: bool):
  """A context manager to print a message and the execution time."""
  if not enabled:
    yield
    return

  log.info(message)
  start_time = time.time()
  try:
    yield
  finally:
    elapsed_time = time.time() - start_time
    log.info(f"{message} finished in {elapsed_time:.2f} seconds")


def num_batches(
    items: int | np.ndarray, *, batch_size: int, drop_remainder: bool
):
  """Returns the number of batches returned by "batch_indices_generator"."""
  if isinstance(items, int):
    num_items = items
  elif isinstance(items, np.ndarray):
    num_items = len(items)
  else:
    raise TypeError(
        f"Unsupported type for 'items': {type(items)}. Should be int or a numpy"
        " array."
    )

  if batch_size <= 0:
    raise ValueError("batch_size must be positive")

  if drop_remainder:
    return num_items // batch_size
  else:
    return math.ceil(num_items / batch_size)


def batch_indices_generator(
    items: int | np.ndarray,
    *,
    batch_size: int,
    drop_remainder: bool,
    shuffle: bool,
) -> Iterator[np.ndarray]:
  """Generates batches of indices.

  If `items` is an integer, generates batches of indices from `0` to `num_items
  - 1`. If `items` is a numpy array, generates batches from `items`.

  These batches are typically used to feed node indices to a graph sampler.

  Usage example:

  ```python
  # Typical batch generation for training
  for batch in batch_indices_generator(
        num_nodes=10,
        batch_size=3,
        drop_remainder=True,
        shuffle=True):
    print(batch)
  # Example output (order varies due to shuffle):
  # [2 8 0]
  # [9 1 5]
  # [4 6 7]

  # Typical batch generation for evaluation
  for batch in batch_indices_generator(
        num_nodes=10,
        batch_size=3,
        drop_remainder=False,
        shuffle=False):
    print(batch)
  # [0 1 2]
  # [3 4 5]
  # [6 7 8]
  # [9]
  ```

  Args:
    items: If an integer, the number of items to sample batches from. The
      returned indices will be in the range `[0, items)`. If a numpy array, the
      array to sample batches from.
    batch_size: The desired size of each batch. If `drop_remainder` is `False`,
      the last batch may contain fewer than `batch_size` elements.
    drop_remainder: If `True`, the last batch will be dropped if it contains
      fewer than `batch_size` elements. If `False`, all indices are returned,
      potentially with a smaller last batch.
    shuffle: If `True`, the indices are shuffled before batching. If `False`,
      indices are returned in ascending order (e.g., `[0, ..., j]`, `[j+1,
      ...]`).

  Yields:
    A numpy array containing a batch of indices.
  """

  if isinstance(items, int):
    indices = np.arange(items)
  elif isinstance(items, np.ndarray):
    indices = items
  else:
    raise TypeError(
        f"Unsupported type for 'items': {type(items)}. Should be int or a numpy"
        " array."
    )

  if shuffle:
    np.random.shuffle(indices)

  num_items = len(indices)
  for i in range(0, num_items, batch_size):
    if drop_remainder and i + batch_size > num_items:
      break
    yield indices[i : i + batch_size]


class RichDisplay:
  """An object printed either as text (terminal) or html (notebook)."""

  def __init__(
      self,
      html: str,
      text: str = "<This object does not have a text representation. Use a Colab or Jupyter notebook to see the rich HTML output.>",
  ):
    self._text = text
    self._html = html

  def _repr_html_(self) -> str:
    return self._html

  def _repr_(self) -> str:
    return self._text

  def html(self) -> str:
    return self._html


def _truncate_num_valid(
    num_valid: int, max_num_valid_examples: int | None
) -> int:
  """Caps the number of validation examples to max_num_valid_examples."""
  if max_num_valid_examples is None or num_valid <= max_num_valid_examples:
    return num_valid
  log.warning(
      "Validation set truncated from %d to %d examples"
      " (max_num_valid_examples). The extra examples are used for training"
      " instead. In the train functions, this limit is the size of the cached"
      " validation dataset: to use more validation examples, either increase"
      " num_valid_steps or set cache_valid_dataset=False.",
      num_valid,
      max_num_valid_examples,
  )
  return max_num_valid_examples


def split_train_valid(
    num_values: int,
    validation_ratio: float,
    random_seed: int,
    batch_size: int = 1,
    max_num_valid_examples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Splits indices randomly into training and validation sets.

  Usage example:

  ```python
  # Train on 80% of the nodes, and validate on the other 20%.
  num_nodes = graph.node_sets["paper"].num_nodes
  train_idxs, valid_idxs = dgf.util.split_train_valid(
      num_nodes, validation_ratio=0.2, random_seed=42
  )
  model = dgf.learning.train_node_model(
      graph,
      schema,
      target_nodeset="paper",
      target_column="label",
      train_seed_nodes=train_idxs,
      valid_seed_nodes=valid_idxs,
  )
  ```

  Args:
    num_values: The total number of values to split.
    validation_ratio: The ratio of values to use for validation, in [0, 1].
    random_seed: The random seed for reproducibility.
    batch_size: Batch size of the training. If validation_ratio is positive,
      num_values must be at least 2 * batch_size, and at least batch_size values
      are used for validation, unless max_num_valid_examples is smaller.
    max_num_valid_examples: Optional maximum number of validation values. The
      validation values over this limit are used for training instead.

  Returns:
    A tuple of (train_idxs, valid_idxs) containing the indices for each set.
  """

  if not 0 <= validation_ratio <= 1:
    raise ValueError(
        f"validation_ratio ({validation_ratio}) must be between 0 and 1."
    )
  if num_values < batch_size:
    raise ValueError(
        f"`num_values` ({num_values}) must be at least `batch_size`"
        f" ({batch_size})."
    )
  if validation_ratio > 0 and num_values < 2 * batch_size:
    raise ValueError(
        f"Cannot split {num_values} values with validation ratio"
        f" {validation_ratio} in two batches of size {batch_size}. At least"
        f" {2*batch_size} values are required."
    )

  rng = np.random.default_rng(random_seed)
  all_idxs = np.arange(num_values)
  rng.shuffle(all_idxs)

  num_valid = int(num_values * validation_ratio)
  if validation_ratio > 0 and num_values >= 2:
    num_valid = max(batch_size, num_valid)

  num_valid = _truncate_num_valid(num_valid, max_num_valid_examples)

  valid_idxs = all_idxs[:num_valid]
  train_idxs = all_idxs[num_valid:]
  return train_idxs, valid_idxs


def split_train_valid_temporal(
    creation_times: np.ndarray,
    validation_ratio: float,
    batch_size: int = 1,
    max_num_valid_examples: int | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
  """Splits indices chronologically into training and validation sets.

  The entities are sorted by creation_times in ascending order. The earlier
  entities are assigned to the training set, while the later entities are
  assigned to the validation set.

  Usage example:

  ```python
  # Train on the oldest 80% of the nodes, and validate on the latest 20%.
  creation_times = graph.node_sets["paper"].features["timestamp"]
  train_idxs, valid_idxs = dgf.util.split_train_valid_temporal(
      creation_times, validation_ratio=0.2
  )
  ```

  Args:
    creation_times: The creation timestamps, of shape [N] or [N, 1].
    validation_ratio: The ratio of values to use for validation, in [0, 1].
    batch_size: Batch size of the training. If validation_ratio is positive, N
      must be at least 2 * batch_size, and at least batch_size values are used
      for validation, unless max_num_valid_examples is smaller.
    max_num_valid_examples: Optional maximum number of validation values. The
      validation values over this limit are used for training instead.
    verbose: If True, logs the number of training/validation items and the split
      timestamp.

  Returns:
    A tuple of (train_idxs, valid_idxs) containing the indices for each set.
  """
  creation_times = np.asarray(creation_times)
  if creation_times.ndim == 2 and creation_times.shape[1] == 1:
    # Single-value features are sometimes stored with shape [N, 1].
    creation_times = creation_times.reshape(-1)
  if creation_times.ndim != 1:
    raise ValueError(
        "creation_times must be of shape [N] or [N, 1], got"
        f" {creation_times.shape}."
    )
  num_values = len(creation_times)

  if not 0 <= validation_ratio <= 1:
    raise ValueError(
        f"validation_ratio ({validation_ratio}) must be between 0 and 1."
    )
  if num_values < batch_size:
    raise ValueError(
        f"`num_values` ({num_values}) must be at least `batch_size`"
        f" ({batch_size})."
    )
  if validation_ratio > 0 and num_values < 2 * batch_size:
    raise ValueError(
        f"Cannot split {num_values} values with validation ratio"
        f" {validation_ratio} in two batches of size {batch_size}. At least"
        f" {2*batch_size} values are required."
    )

  # Sort indices chronologically by creation_times (stable sorting is used to
  # ensure that the output is deterministic)
  sorted_idxs = np.argsort(creation_times, kind="stable")

  num_valid = int(num_values * validation_ratio)
  if validation_ratio > 0 and num_values >= 2:
    num_valid = max(batch_size, num_valid)

  num_valid = _truncate_num_valid(num_valid, max_num_valid_examples)

  train_cutoff = num_values - num_valid
  train_idxs = sorted_idxs[:train_cutoff]
  valid_idxs = sorted_idxs[train_cutoff:]
  if verbose:
    split_ts = (
        creation_times[valid_idxs[0]]
        if len(valid_idxs) > 0
        else creation_times[train_idxs[-1]]
    )
    try:
      split_date = datetime.datetime.fromtimestamp(
          float(split_ts), tz=datetime.timezone.utc
      ).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (ValueError, OverflowError, OSError, TypeError):
      split_date = "not a Unix timestamp in seconds"
    log.info(
        "Temporal split: %d training items, %d validation items, split"
        " timestamp: %s (%s)",
        len(train_idxs),
        len(valid_idxs),
        split_ts,
        split_date,
    )
  return train_idxs, valid_idxs


def indent_string(s: str, num_spaces: int = 8) -> str:
  """Indents a multi-line string by num_spaces."""
  indent = " " * num_spaces
  return s.strip().replace("\n", f"\n{indent}")


T = TypeVar("T")


class BackgroundPrefetcher(Iterator[T]):
  """Prefetches items from an iterator in a background thread.

  Up to `prefetch_size` items are computed ahead of time, so that the consumer
  does not wait on the source iterator (e.g. while it loads data from disk).

  Usage example:

  ```python
    def load_batches():
      for path in paths:
        yield read_batch(path)  # Slow I/O.

    for batch in BackgroundPrefetcher(load_batches(), prefetch_size=4):
      train_step(batch)  # Runs while the next batches are being loaded.
  ```

  Exceptions raised by the source iterator are re-raised in the consumer thread
  by `__next__`. Call `close()` to stop the background thread early (e.g. when
  breaking out of the loop); it is also called automatically on exhaustion.
  """

  _SENTINEL = object()

  def __init__(self, iterator: Iterator[T], prefetch_size: int = 2):
    if prefetch_size <= 0:
      raise ValueError(f"`prefetch_size` must be positive, got {prefetch_size}")
    self._iterator = iterator
    self._prefetch_size = prefetch_size
    self._queue: queue.Queue[Any] = queue.Queue(maxsize=prefetch_size)
    self._stop_event = threading.Event()
    self._thread = threading.Thread(target=self._worker, daemon=True)
    self._thread.start()

  def _put(self, item: Any) -> bool:
    """Puts `item` in the queue, retrying while the queue is full.

    Returns:
      True if the item was enqueued, False if the prefetcher was stopped before
      the item could be enqueued.
    """
    while not self._stop_event.is_set():
      try:
        self._queue.put(item, timeout=0.1)
        return True
      except queue.Full:
        pass
    return False

  def _worker(self):
    try:
      for item in self._iterator:
        if not self._put(item):
          return
      self._put(self._SENTINEL)
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._put(e)

  def __iter__(self) -> Iterator[T]:
    return self

  def __next__(self) -> T:
    if self._stop_event.is_set():
      raise StopIteration
    item = self._queue.get()
    if item is self._SENTINEL:
      self.close()
      raise StopIteration
    if isinstance(item, Exception):
      self.close()
      raise item
    return item

  def close(self):
    """Stops the background prefetcher thread and drains queued items."""
    self._stop_event.set()
    while not self._queue.empty():
      try:
        self._queue.get_nowait()
      except queue.Empty:
        break

  def __del__(self):
    self.close()


def prefetch_iterator(
    iterator: Iterator[T], prefetch_size: int = 2
) -> Iterator[T]:
  """Wraps an iterator to prefetch elements asynchronously on a background thread.

  Args:
    iterator: The source iterator.
    prefetch_size: The number of elements to prefetch ahead in the buffer.

  Returns:
    An iterator that yields prefetched elements.
  """
  if prefetch_size <= 0:
    return iterator
  return BackgroundPrefetcher(iterator, prefetch_size=prefetch_size)


def lookahead_iterator(iterator: Iterator[T], lookahead: int = 1) -> Iterator[T]:
  """Yields each element only after the next `lookahead` elements are fetched.

  Unlike `prefetch_iterator`, no background thread is used: the next elements
  are fetched on the calling thread, right before the current element is
  yielded. This is useful when fetching an element starts some asynchronous
  work (e.g., dispatching a JAX computation to the device): the asynchronous
  work of the next elements then overlaps with the processing of the current
  element by the caller.

  Args:
    iterator: The source iterator.
    lookahead: The number of elements to fetch ahead of the yielded element.

  Yields:
    The elements of `iterator`, in order.
  """
  buffer = collections.deque()
  for item in iterator:
    buffer.append(item)
    if len(buffer) > lookahead:
      yield buffer.popleft()
  yield from buffer

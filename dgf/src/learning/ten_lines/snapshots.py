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

"""Sampling utilities for GraphSnapshots datasets."""

import collections
from collections.abc import Callable, Generator, Iterator, Sequence
import concurrent.futures
import contextlib
import dataclasses
import functools
import itertools
from dgf.src.data import graph_snapshots
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.sampling import config as sampling_config_lib
from dgf.src.sampling import in_memory_sampler as in_memory_sampler_lib
import numpy as np


@dataclasses.dataclass
class _SnapshotSampler:
  """Samples random seed nodes from one snapshot until its reuse budget runs out."""

  sampler: in_memory_sampler_lib.Sampler
  num_seed_nodes: int
  rng: np.random.Generator
  remaining_samples: int

  def sample(self, num_samples: int) -> list[in_memory_graph.InMemoryGraph]:
    """Samples neighborhoods of random seed nodes and updates remaining budget."""
    self.remaining_samples -= num_samples
    return self.sampler.sample(
        self.rng.choice(
            self.num_seed_nodes,
            num_samples,
            # A snapshot can have fewer seed nodes than samples.
            replace=self.num_seed_nodes < num_samples,
        )
    )


def _prefetch(
    load_fn: Callable[[int], _SnapshotSampler],
    indices: Sequence[int],
    max_in_flight: int,
    shuffle: bool,
) -> Generator[_SnapshotSampler, None, None]:
  """Loads snapshots in parallel with at most max_in_flight pending or ready."""
  executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_in_flight)
  idx_iter = iter(indices)
  try:
    if shuffle:
      pending = {
          executor.submit(load_fn, idx)
          for idx in itertools.islice(idx_iter, max_in_flight)
      }
      ready: collections.deque[concurrent.futures.Future[_SnapshotSampler]] = (
          collections.deque()
      )
      # Yield whichever read finishes first to avoid head-of-line blocking on
      # straggler snapshots while capping in-flight plus ready at max_in_flight.
      while pending or ready:
        if not ready:
          done, pending = concurrent.futures.wait(
              pending, return_when=concurrent.futures.FIRST_COMPLETED
          )
          ready.extend(done)
        future = ready.popleft()
        next_idx = next(idx_iter, None)
        if next_idx is not None:
          pending.add(executor.submit(load_fn, next_idx))
        yield future.result()
    else:
      ordered = collections.deque(
          executor.submit(load_fn, idx)
          for idx in itertools.islice(idx_iter, max_in_flight)
      )
      while ordered:
        yield ordered.popleft().result()
        next_idx = next(idx_iter, None)
        if next_idx is not None:
          ordered.append(executor.submit(load_fn, next_idx))
  finally:
    # Iteration can stop before the last snapshot.
    executor.shutdown(wait=False, cancel_futures=True)


def _allocate_counts(
    num_active: int, batch_size: int, rng: np.random.Generator | None
) -> list[int]:
  """Splits batch_size across active snapshots, randomly or evenly."""
  if rng is not None:
    return np.bincount(
        rng.integers(num_active, size=batch_size), minlength=num_active
    ).tolist()
  base, extra = divmod(batch_size, num_active)
  return [base + 1 if i < extra else base for i in range(num_active)]


def _iter_samples(
    snapshots: graph_snapshots.GraphSnapshots,
    schema: schema_lib.GraphSchema,
    sampling_config: (
        sampling_config_lib.SimpleSamplingConfig
        | sampling_config_lib.SamplingPlan
    ),
    target_nodeset: str,
    batch_size: int,
    shuffle: bool,
    pool_size: int,
    snapshot_reuse: int,
) -> Iterator[in_memory_graph.InMemoryGraph]:
  """Yields sampled subgraphs interleaved across active snapshots per batch."""
  if shuffle:
    indices = np.random.permutation(len(snapshots))
  else:
    # Deterministically permute snapshots so any prefix (e.g. validation capped
    # by num_valid_steps) samples across all snapshots instead of only the first.
    indices = np.random.default_rng(0).permutation(len(snapshots))

  def load_snapshot(snapshot_idx: int) -> _SnapshotSampler:
    graph = snapshots.graphs[snapshot_idx]
    return _SnapshotSampler(
        sampler=in_memory_sampler_lib.create_sampler(
            graph=graph,
            plan=sampling_config,
            schema=schema,
            batch_size=batch_size,
            # Avoid spawning per-snapshot worker threads for small draws.
            num_threads=0,
        ),
        num_seed_nodes=graph.node_sets[target_nodeset].num_nodes,
        # Without shuffling, each iteration samples the same seed nodes.
        rng=np.random.default_rng(None if shuffle else snapshot_idx),
        remaining_samples=snapshot_reuse,
    )

  batch_rng = np.random.default_rng() if shuffle else None
  with contextlib.closing(
      _prefetch(load_snapshot, indices.tolist(), pool_size, shuffle=shuffle)
  ) as prefetched:
    non_empty = (s for s in prefetched if s.num_seed_nodes > 0)
    active = list(itertools.islice(non_empty, pool_size))

    while active:
      counts = _allocate_counts(len(active), batch_size, batch_rng)
      samples = []
      for snapshot_sampler, count in zip(active, counts):
        if count:
          samples.extend(snapshot_sampler.sample(count))
      if batch_rng is not None:
        samples = [samples[i] for i in batch_rng.permutation(len(samples))]
      yield from samples

      next_active = []
      for snapshot_sampler in active:
        if snapshot_sampler.remaining_samples > 0:
          next_active.append(snapshot_sampler)
        else:
          replacement = next(non_empty, None)
          if replacement is not None:
            next_active.append(replacement)
      active = next_active


def sample_iterator_from_graph_snapshots(
    *,
    snapshots: graph_snapshots.GraphSnapshots,
    schema: schema_lib.GraphSchema,
    sampling_config: (
        sampling_config_lib.SimpleSamplingConfig
        | sampling_config_lib.SamplingPlan
    ),
    target_nodeset: str,
    batch_size: int,
    shuffle: bool,
    num_snapshots_per_batch: int = 16,
    snapshot_reuse: int | None = None,
) -> Callable[[], Iterator[in_memory_graph.InMemoryGraph]]:
  """Creates a single-sample iterator factory over a GraphSnapshots dataset.

  Usage example:

  ```python
  sample_iter_fn = sample_iterator_from_graph_snapshots(
      snapshots=snapshots,
      schema=snapshots.schema,
      sampling_config=dgf.sampling.SimpleSamplingConfig(seed_nodeset="Machine"),
      target_nodeset="Machine",
      batch_size=128,
      shuffle=True,
      num_snapshots_per_batch=16,
      snapshot_reuse=2048,
  )
  for sample in sample_iter_fn():
    ...
  ```

  Keeps up to num_snapshots_per_batch snapshots (capped at batch_size) active
  in memory while prefetching the same number in parallel. Each group of
  batch_size samples mixes seed nodes across the active snapshots; a snapshot
  is evicted after at least snapshot_reuse seed nodes are sampled from it.

  Example with 3 snapshots (S0, S1, S2), each having 2 seed nodes (a, b),
  batch_size=2, num_snapshots_per_batch=2, snapshot_reuse=4, and shuffle=True:

    Active pool starts with 2 shuffled snapshots [S2, S0] (S1 is prefetched).
    Batch 1: yields S2.b, S0.a  (remaining budget: S2=3, S0=3)
    Batch 2: yields S2.a, S2.b  (remaining budget: S2=1, S0=3)
    Batch 3: yields S2.a, S0.b  (S2 hits 0 -> evicted, replaced by S1;
                                 active pool is now [S1, S0], budget S1=4, S0=2)
    Batch 4: yields S1.b, S0.a  (remaining budget: S1=3, S0=1)
    Batch 5: yields S0.b, S1.a  (S0 hits 0 -> evicted, no replacement left;
                                 active pool is now [S1], budget S1=2)
    Batch 6: yields S1.a, S1.b  (S1 hits 0 -> iteration ends)

  Args:
    snapshots: GraphSnapshots to sample from.
    schema: Input graph schema.
    sampling_config: Sampling configuration or plan.
    target_nodeset: Seed nodeset name.
    batch_size: Seed nodes per batch.
    shuffle: Randomizes snapshot order, batch allocation, and seed nodes each
      iteration. When False, snapshots are visited in a fixed deterministic
      permutation so prefixes (e.g. capped validation) still cover all
      snapshots.
    num_snapshots_per_batch: Active snapshots mixed per batch (and prefetch pool
      size).
    snapshot_reuse: Seed nodes sampled per snapshot before eviction. Defaults to
      2048 when shuffle is True, or batch_size when shuffle is False.

  Returns:
    Zero-argument callable returning an iterator of sampled subgraphs.
  """
  if not snapshots:
    raise ValueError("There are no graph snapshots to sample from.")
  if num_snapshots_per_batch < 1:
    raise ValueError(
        "num_snapshots_per_batch must be positive, got"
        f" {num_snapshots_per_batch}."
    )
  if snapshot_reuse is None:
    snapshot_reuse = 2048 if shuffle else batch_size
  if snapshot_reuse < 1:
    raise ValueError(f"snapshot_reuse must be positive, got {snapshot_reuse}.")

  return functools.partial(
      _iter_samples,
      snapshots=snapshots,
      schema=schema,
      sampling_config=sampling_config,
      target_nodeset=target_nodeset,
      batch_size=batch_size,
      shuffle=shuffle,
      pool_size=min(num_snapshots_per_batch, batch_size),
      snapshot_reuse=snapshot_reuse,
  )

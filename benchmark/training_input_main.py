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

r"""Binary to benchmark the generation of the training batches of a node model.

Measures the work done on the host for each training step when training on TF
Graph samples: reading and merging the samples, normalizing the features, and
converting the batch to JAX.

Usage example:

blaze run -c opt //third_party/py/dgf/benchmark:training_input_main -- \
    --samples=/path/to/samples@*.tfrecord.gz \
    --schema=/path/to/schema.json \
    --target_nodeset=paper

With --profile, also prints the functions where the time is spent.
"""

import cProfile
import io
import pstats

from absl import app
from absl import flags
import dgf
from dgf.benchmark import training_input as lib
from dgf.benchmark import utils as benchmark_utils

_SAMPLES = flags.DEFINE_string(
    "samples", None, "Sharded path to the TF Graph samples.", required=True
)
_SCHEMA = flags.DEFINE_string(
    "schema", None, "Path to the schema of the samples.", required=True
)
_TARGET_NODESET = flags.DEFINE_string(
    "target_nodeset",
    None,
    "Node set of the seed nodes of the samples.",
    required=True,
)
_BATCH_SIZE = flags.DEFINE_integer(
    "batch_size", 256, "Number of samples in a batch."
)
_PROFILE = flags.DEFINE_bool(
    "profile",
    False,
    "Whether to print the profile of the generation of JAX batches.",
)


def main(argv):
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  dataset = lib.prepare_dataset(
      _SAMPLES.value,
      dgf.io.read_schema(_SCHEMA.value),
      _TARGET_NODESET.value,
      _BATCH_SIZE.value,
  )
  benchmarker = benchmark_utils.Benchmarker()
  for stage in lib.Stage:
    benchmarker.run(
        lib.GenerateTrainingBatches(dataset, stage),
        repetitions=1,
        warmup_repetitions=0,
    )
  benchmarker.print_results()

  if _PROFILE.value:
    benchmark = lib.GenerateTrainingBatches(dataset, lib.Stage.TO_JAX)
    benchmark.setup()
    profiler = cProfile.Profile()
    profiler.runcall(benchmark.run)
    benchmark.clean()
    output = io.StringIO()
    stats = pstats.Stats(profiler, stream=output).strip_dirs()
    stats.sort_stats("cumulative").print_stats(50)
    print(f"Profile of the generation of {benchmark.num_units()} JAX batches:")
    print(output.getvalue())


if __name__ == "__main__":
  app.run(main)

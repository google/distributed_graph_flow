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

import os

from absl.testing import absltest
from absl.testing import parameterized
import dgf
from dgf.benchmark import training_input
from dgf.benchmark import utils as benchmark_utils
from dgf.src.learning.ten_lines import node_prediction_dataset
from dgf.src.util import gen_test_graph
import jax
import numpy as np


class TrainingInputTest(parameterized.TestCase):

  def _prepare_dataset(self) -> node_prediction_dataset.GNNDatasetPreparator:
    """Prepares the training dataset of 40 samples, in batches of 4."""
    schema = gen_test_graph.generate_schema(variable_length=False)
    graph = gen_test_graph.generate_in_memory_graph(variable_length=False)
    samples_path = os.path.join(
        self.create_tempdir().full_path, "samples@2.tfrecord.gz"
    )
    dgf.io.write_tfgnn_graphs(
        (graph for _ in range(40)), samples_path, schema=schema
    )
    return training_input.prepare_dataset(
        samples_path,
        schema,
        target_nodeset="n1",
        batch_size=4,
        cache_normalized_features=False,
    )

  def test_base(self):
    dataset = self._prepare_dataset()

    benchmarker = benchmark_utils.Benchmarker()
    for stage in training_input.Stage:
      benchmark = training_input.GenerateTrainingBatches(
          dataset, stage, num_batches=3, num_warmup_batches=1
      )
      benchmarker.run(benchmark, repetitions=2, warmup_repetitions=0)
      self.assertEqual(benchmark.num_units(), 3)
    benchmarker.print_results()

    # A dataset of 10 batches.
    with self.assertRaisesRegex(ValueError, "only contains 9 of the 20"):
      benchmarker.run(
          training_input.GenerateTrainingBatches(
              dataset,
              training_input.Stage.MERGE,
              num_batches=20,
              num_warmup_batches=1,
          ),
          repetitions=1,
          warmup_repetitions=0,
      )

  def test_generate_batches(self):
    dataset = self._prepare_dataset()
    self.assertNotIn("f3", dataset.generated_schema().node_sets["n2"].features)

    graph, offsets = next(
        training_input.generate_batches(dataset, training_input.Stage.MERGE)
    )
    self.assertIsInstance(graph, dgf.data.InMemoryGraph)
    self.assertIn("f3", graph.node_sets["n2"].features)
    self.assertLen(offsets["n1"], 5)

    graph, offsets = next(
        training_input.generate_batches(dataset, training_input.Stage.NORMALIZE)
    )
    self.assertIsInstance(graph, dgf.data.InMemoryGraph)
    self.assertNotIn("f3", graph.node_sets["n2"].features)
    self.assertIsInstance(offsets["n1"], np.ndarray)

    graph, offsets = next(
        training_input.generate_batches(dataset, training_input.Stage.TO_JAX)
    )
    self.assertNotIn("f3", graph.node_sets["n2"].features)
    for array in jax.tree.leaves((graph, offsets)):
      self.assertIsInstance(array, jax.Array)

  @parameterized.parameters(False, True)
  def test_in_memory_graph(self, cache_normalized_features):
    graph, schema = gen_test_graph.gen_toy_classification_dataset()
    dataset = training_input.prepare_dataset(
        graph,
        schema,
        target_nodeset="N1",
        batch_size=4,
        cache_normalized_features=cache_normalized_features,
    )
    stages = training_input.available_stages(dataset)
    self.assertEqual(
        training_input.Stage.NORMALIZE in stages, not cache_normalized_features
    )

    benchmarker = benchmark_utils.Benchmarker()
    for stage in stages:
      benchmark = training_input.GenerateTrainingBatches(
          dataset, stage, num_batches=3, num_warmup_batches=1
      )
      benchmarker.run(benchmark, repetitions=1, warmup_repetitions=0)
      self.assertEqual(benchmark.num_units(), 3)

    graph, offsets = next(
        training_input.generate_batches(dataset, training_input.Stage.TO_JAX)
    )
    self.assertLen(offsets["N1"], 5)
    for array in jax.tree.leaves((graph, offsets)):
      self.assertIsInstance(array, jax.Array)


if __name__ == "__main__":
  absltest.main()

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

from absl.testing import absltest
from absl.testing import parameterized
import apache_beam as beam
import dgf
from dgf import beam as dgf_beam
import numpy as np


class TestAPITest(parameterized.TestCase):

  def test_empty(self):
    pass

  def test_jax_api_exports(self):
    self.assertTrue(callable(dgf.jax.train))
    self.assertTrue(callable(dgf.jax.build_train_step))
    self.assertTrue(callable(dgf.jax.build_valid_step))
    for symbol in (
        dgf.jax.layers.ClassificationHead,
        dgf.jax.layers.ClassificationHeadConfig,
        dgf.jax.layers.RegressionHead,
        dgf.jax.layers.RegressionHeadConfig,
        dgf.jax.layers.TimeseriesCNNEncoder,
        dgf.jax.layers.TimeseriesCNNEncoderConfig,
        dgf.jax.layers.TimeseriesTransformerEncoder,
        dgf.jax.layers.TimeseriesTransformerEncoderConfig,
        dgf.jax.layers.GraphMAE,
        dgf.jax.layers.GraphMAEConfig,
        dgf.jax.layers.GraphDAE,
        dgf.jax.layers.GraphDAEConfig,
        dgf.jax.layers.DropEdges,
        dgf.jax.layers.DropEdgesConfig,
        dgf.jax.layers.MaskNodeFeatures,
        dgf.jax.layers.MaskNodeFeaturesConfig,
        dgf.jax.layers.DropNodeFeatureValues,
        dgf.jax.layers.DropNodeFeatureValuesConfig,
    ):
      self.assertIsNotNone(symbol)

  def test_util_split(self):
    train_idxs, valid_idxs = dgf.util.split_train_valid(
        10, validation_ratio=0.2, random_seed=42
    )
    self.assertLen(train_idxs, 8)
    self.assertLen(valid_idxs, 2)
    train_idxs, valid_idxs = dgf.util.split_train_valid_temporal(
        np.array([5, 1, 4, 2, 3]), validation_ratio=0.4, verbose=False
    )
    self.assertCountEqual(train_idxs.tolist(), [1, 3, 4])
    self.assertCountEqual(valid_idxs.tolist(), [0, 2])

  # Note: We only check the linter.
  def disabled_test_read_in_process(self):
    _ = dgf.io.read_graphai_hgraph("/some/path")

  def disabled_test_read_distributed(self):
    with beam.Pipeline() as pbegin:
      _ = dgf_beam.io.read_graphai_hgraph(pbegin, "/some/path")


if __name__ == "__main__":
  absltest.main()

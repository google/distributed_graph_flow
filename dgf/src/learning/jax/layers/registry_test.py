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

"""Tests for common layers."""

from absl.testing import absltest
from dgf.src.learning.jax.layers.registry import registry as layer_registry
import dgf.src.learning.jax.layers.all as _  # pylint: disable=unused-import


class RegistryTest(absltest.TestCase):

  def test_registered(self):
    self.assertEqual(
        layer_registry.registered_keys(),
        [
            "layers.ClassificationHeadConfig",
            "layers.DotProductAttentionConfig",
            "layers.DropEdgesConfig",
            "layers.DropNodeFeatureValuesConfig",
            "layers.EmbedGraphConfig",
            "layers.GatAttentionConfig",
            "layers.Gatv2AttentionConfig",
            "layers.GenericBlockConfig",
            "layers.GraphDAEConfig",
            "layers.GraphMAEConfig",
            "layers.HeterogeneousGraphAttentionNetworkConfig",
            "layers.HeterogeneousGraphConvolutionConfig",
            "layers.HeterogeneousGraphTransformerConfig",
            "layers.MaskNodeFeaturesConfig",
            "layers.RegressionHeadConfig",
            "layers.SequentialConfig",
            "layers.TimeseriesCNNEncoderConfig",
            "layers.TimeseriesTransformerEncoderConfig",
        ],
    )


if __name__ == "__main__":
  absltest.main()

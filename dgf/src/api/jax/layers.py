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

"""Flax modules implementing low level GNN operations."""

# pylint: disable=unused-import,g-importing-member,g-import-not-at-top,g-bad-import-order,reimported,disable=attribute-error

from dgf.src.learning.jax.layers.preprocess import EmbedFeatureSetConfig
from dgf.src.learning.jax.layers.preprocess import EmbedFeatureSet

from dgf.src.learning.jax.layers.preprocess import EmbedFeatureGroupsConfig
from dgf.src.learning.jax.layers.preprocess import EmbedFeatureGroups

from dgf.src.learning.jax.layers.preprocess import EmbedGraphConfig
from dgf.src.learning.jax.layers.preprocess import EmbedGraph

from dgf.src.learning.jax.layers.classification import ClassificationHead
from dgf.src.learning.jax.layers.classification import ClassificationHeadConfig

from dgf.src.learning.jax.layers.regression import RegressionHead
from dgf.src.learning.jax.layers.regression import RegressionHeadConfig

from dgf.src.learning.jax.layers.hetero_gnn import HeterogeneousGraphConvolution
from dgf.src.learning.jax.layers.hetero_gnn import HeterogeneousGraphConvolutionConfig
from dgf.src.learning.jax.layers.hetero_gnn import MessageAggregation
from dgf.src.learning.jax.layers.hetero_gnn import RelationAggregation
from dgf.src.learning.jax.layers.hetero_gnn import Combine

from dgf.src.learning.jax.layers.hetero_att import HeterogeneousGraphTransformer
from dgf.src.learning.jax.layers.hetero_att import HeterogeneousGraphTransformerConfig

from dgf.src.learning.jax.layers.graph_attention import GraphAttentionConfig
from dgf.src.learning.jax.layers.graph_attention import DotProductAttentionConfig
from dgf.src.learning.jax.layers.graph_attention import GatAttentionConfig
from dgf.src.learning.jax.layers.graph_attention import Gatv2AttentionConfig

# Deprecated. Use HeterogeneousGraphConvolutionConfig.dot_product_attention().
from dgf.src.learning.jax.layers.hetero_graph_attention_network import HeterogeneousGraphAttentionNetwork
from dgf.src.learning.jax.layers.hetero_graph_attention_network import HeterogeneousGraphAttentionNetworkConfig

from dgf.src.learning.jax.layers.standard import GenericBlock
from dgf.src.learning.jax.layers.standard import GenericBlockConfig
from dgf.src.learning.jax.layers.standard import Sequential
from dgf.src.learning.jax.layers.standard import SequentialConfig
from dgf.src.learning.jax.layers.standard import modern_residual_mlp
from dgf.src.learning.jax.layers.standard import ingest_feature
from dgf.src.learning.jax.layers.standard import residual_ingest_feature
from dgf.src.learning.jax.layers.standard import residual_projection
from dgf.src.learning.jax.layers.standard import sequential_mlp
from dgf.src.learning.jax.layers.standard import identity

from dgf.src.learning.jax.layers.timeseries_cnn import TimeseriesCNNEncoder
from dgf.src.learning.jax.layers.timeseries_cnn import TimeseriesCNNEncoderConfig

from dgf.src.learning.jax.layers.timeseries_transformer import TimeseriesTransformerEncoder
from dgf.src.learning.jax.layers.timeseries_transformer import TimeseriesTransformerEncoderConfig

from dgf.src.learning.jax.layers.graph_masking import DropEdges
from dgf.src.learning.jax.layers.graph_masking import DropEdgesConfig
from dgf.src.learning.jax.layers.graph_masking import MaskNodeFeatures
from dgf.src.learning.jax.layers.graph_masking import MaskNodeFeaturesConfig
from dgf.src.learning.jax.layers.graph_masking import DropNodeFeatureValues
from dgf.src.learning.jax.layers.graph_masking import DropNodeFeatureValuesConfig

from dgf.src.learning.jax.layers.graphmae import GraphMAE
from dgf.src.learning.jax.layers.graphmae import GraphMAEConfig

from dgf.src.learning.jax.layers.graphdae import GraphDAE
from dgf.src.learning.jax.layers.graphdae import GraphDAEConfig

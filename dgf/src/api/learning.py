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

"""Top-level learning module."""

# pylint: disable=unused-import,g-importing-member,g-import-not-at-top,g-bad-import-order,reimported,disable=attribute-error


from dgf.src.learning.ten_lines.node_prediction_model import NodePredictionModel
from dgf.src.learning.ten_lines.node_prediction_train import train_node_model
from dgf.src.learning.ten_lines.link_prediction_train import LinkPredictionModel
from dgf.src.learning.ten_lines.link_prediction_train import train_link_model
from dgf.src.learning.ten_lines.node_embedding_model import NodeEmbeddingModel
from dgf.src.learning.ten_lines.node_embedding_model import NodeEmbeddingDAEHParam
from dgf.src.learning.ten_lines.node_embedding_model import NodeEmbeddingMAEHParam
from dgf.src.learning.ten_lines.node_embedding_train import train_node_embedding_model
from dgf.src.learning.ten_lines.common import Model
from dgf.src.learning.ten_lines.common import load_model
from dgf.src.learning.ten_lines.common import TFFunctionInputFormat
from dgf.src.learning.ten_lines.common import NodeEmbeddingMode

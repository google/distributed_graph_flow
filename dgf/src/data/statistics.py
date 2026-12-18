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

"""Statistics about graphs."""

import dataclasses
import math
import dataclasses_json
from dgf.src.analyse import reservoir_sampling
from dgf.src.data import histogram
from dgf.src.util import util


@dataclasses.dataclass
class DictionaryItem:
  index: int
  count: int


# Dictionary of key->(index, count). Non-utf8 characters are encoded using the
# 'surrogateescape' method.
Dictionary = dict[str, DictionaryItem]

# Dictionary of key->count. Non-utf8 characters are encoded using the
# 'surrogateescape' method.
AccumulatorDictionary = dict[str, int]


@dataclasses.dataclass
class FeatureStatistics:
  """Statistics for a feature.

  Attributes:
    count: The number of values for the feature. For multi-dim features, each
      observation counts as 1.
    minimum: Minimum value. For INTEGER and FLOAT only.
    maximum: Maximum value. For INTEGER and FLOAT only.
    dictionary: Dictionary of key->(index, count). For BYTES only. Notes:
      Non-utf8 characters are encoded using the 'surrogateescape' method.
    quantiles: Quantiles over the dataset distribution.
    mean: Mean value. For INTEGER and FLOAT only.
    num_nan: Number of NaN values. For FLOAT only.
    num_posinf: Number of +inf values. For FLOAT only.
    num_neginf: Number of -inf values. For FLOAT only.
  """

  count: int = 0
  minimum: float = math.nan
  maximum: float = math.nan
  dictionary: Dictionary = dataclasses.field(default_factory=dict)
  quantiles: list[float] = dataclasses.field(default_factory=list)
  mean: float = math.nan
  num_nan: int = 0
  num_posinf: int = 0
  num_neginf: int = 0

  def __str__(self) -> str:
    s = f"count={self.count}"
    # The minimum and maximum are not set (nan or inf) for non-numerical
    # features.
    if math.isfinite(self.minimum):
      s += f", min={self.minimum:.4f}"
    if math.isfinite(self.maximum):
      s += f", max={self.maximum:.4f}"
    if self.dictionary:
      dt = self.dictionary
      # Show the first 5 dictionary values.
      first_5_items = list(dt.items())[:5]
      s += f", dictionary=({len(dt)})["
      s += ", ".join([f"{k!r}: {v.count}" for k, v in first_5_items])
      if len(dt) > 5:
        s += ", ..."
      s += "]"
    if self.quantiles:
      qs = self.quantiles
      # Show the first 3 and last 3 quantile values.
      s += f", quantiles=({len(qs)})["
      if len(qs) > 6:
        s += (
            f"{qs[0]:.4f}, {qs[1]:.4f}, {qs[2]:.4f},"
            f" ..., {qs[-3]:.4f}, {qs[-2]:.4f}, {qs[-1]:.4f}"
        )
      else:
        s += ", ".join([f"{q:.4f}" for q in qs])
      s += "]"
    if math.isfinite(self.mean):
      s += f", mean={self.mean:.4f}"
    if self.num_nan > 0:
      s += f", num_nan={self.num_nan}"
    if self.num_posinf > 0:
      s += f", num_posinf={self.num_posinf}"
    if self.num_neginf > 0:
      s += f", num_neginf={self.num_neginf}"
    return s


@dataclasses.dataclass
class FeatureSetStatistics:
  """Statistics for a set of features."""

  features: dict[str, FeatureStatistics]

  def to_string(self, prefix: str) -> str:
    s = ""
    for feature_name in sorted(self.features.keys()):
      stats = self.features[feature_name]
      s += f"{prefix}{feature_name!r}: {stats}\n"
    return s


@dataclasses.dataclass
class GraphFeatureStatistics:
  """Statistics about the features in a graph.

  Attributes:
    node_sets: Statistics of the features of each node set.
    edge_sets: Statistics of the features of each edge set. Only contains the
      edge features with at least one value, and the edge sets with at least
      one such feature.
  """

  node_sets: dict[str, FeatureSetStatistics]
  edge_sets: dict[str, FeatureSetStatistics] = dataclasses.field(
      default_factory=dict
  )

  def __str__(self) -> str:
    return self.__repr__()

  def __repr__(self) -> str:
    s = "GraphFeatureStatistics:\n"
    if not self.node_sets and not self.edge_sets:
      s += "  No node sets."
      return s
    if self.node_sets:
      s += _feature_sets_to_string("Node Sets", self.node_sets)
    if self.edge_sets:
      s += _feature_sets_to_string("Edge Sets", self.edge_sets)
    return s


@dataclasses.dataclass
class FeatureStatisticsAccumulator:
  """In-computation statistics for a feature.

  Attributes:
    count: The number of values encountered. A multi-dim feature counts as one.
    minimum: The minimum value encountered.
    maximum: The maximum value encountered.
    dictionary: An dictionary mapping keys to their index + count. For
      categorical features.
    quantiles: An quantiles. For numerical and timeseries features.
    finite_sum: The sum of finite values encountered. For numerical features.
    num_finite: The number of finite values encountered. For numerical features.
    num_nan: The number of NaN values encountered. For numerical features.
    num_posinf: The number of +inf values encountered. For numerical features.
    num_neginf: The number of -inf values encountered. For numerical features.
  """

  count: int
  minimum: float
  maximum: float
  dictionary: dict[str, int] | None
  quantiles: reservoir_sampling.BatchReservoirSampling | None
  finite_sum: float = 0.0
  num_finite: int = 0
  num_nan: int = 0
  num_posinf: int = 0
  num_neginf: int = 0


@dataclasses.dataclass
class FeatureSetStatisticsAccumulator:
  """In-computation statistics for a set of features."""

  features: dict[str, FeatureStatisticsAccumulator]


@dataclasses.dataclass
class NodeSetTopologyStatistics:
  num_nodes: histogram.Histogram

  def __str__(self) -> str:
    num_nodes_str = util.indent_string(str(self.num_nodes))
    return f"""\
      num_nodes:
        {num_nodes_str}"""


@dataclasses.dataclass
class EdgeSetTopologyStatistics:
  num_edges: histogram.Histogram
  in_degree_distribution: histogram.Histogram
  out_degree_distribution: histogram.Histogram

  def __str__(self) -> str:
    num_edges_str = util.indent_string(str(self.num_edges))
    in_dist_str = util.indent_string(str(self.in_degree_distribution))
    out_dist_str = util.indent_string(str(self.out_degree_distribution))
    return f"""\
      num_edges:
        {num_edges_str}
      in_degree:
        {in_dist_str}
      out_degree:
        {out_dist_str}"""


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class GraphTopologyStatistics:
  """Statistics about the topology of a graph."""

  node_sets: dict[str, NodeSetTopologyStatistics]
  edge_sets: dict[str, EdgeSetTopologyStatistics]
  num_graphs: int = 1

  def __str__(self) -> str:
    return self.__repr__()

  def __repr__(self) -> str:
    if not self.node_sets:
      node_sets_str = "    empty"
    else:
      node_sets_str = "\n".join(
          f"    '{name}':\n{self.node_sets[name]}"
          for name in sorted(self.node_sets.keys())
      )

    if not self.edge_sets:
      edge_sets_str = "    empty"
    else:
      edge_sets_str = "\n".join(
          f"    '{name}':\n{self.edge_sets[name]}"
          for name in sorted(self.edge_sets.keys())
      )

    return f"""\
GraphTopologyStatistics (num_graphs={self.num_graphs}):
  Node Sets:
{node_sets_str}
  Edge Sets:
{edge_sets_str}
"""


def _feature_sets_to_string(
    title: str, feature_sets: dict[str, FeatureSetStatistics]
) -> str:
  """Formats the statistics of a group of node sets or edge sets."""
  s = f"  {title} ({len(feature_sets)}):\n"
  for name in sorted(feature_sets):
    s += f"    '{name}':\n"
    s += feature_sets[name].to_string(prefix="      ")
  return s

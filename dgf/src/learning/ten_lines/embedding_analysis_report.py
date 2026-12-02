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

"""Text and HTML reports of an EmbeddingAnalysis.

Main entry points:
  - text_embedding_analysis: Renders the report printed in a terminal.
  - html_embedding_analysis: Renders the interactive report displayed in a
    notebook.
"""

from collections.abc import Sequence
import colorsys
import dataclasses
import decimal
import html
import json
import math
import re
from typing import Any
import uuid

from dgf.src.data import schema as schema_lib
from dgf.src.learning.ten_lines import embedding_analysis
from dgf.src.learning.ten_lines import report
from dgf.src.util import util
import numpy as np
import pandas as pd

# Colors of the first clusters, and of the first categories in the projection.
# The next ones get a generated color, see _palette_color.
_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
]
# Color scale of the numerical values, from low to high.
_GRADIENT = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
# Shades of the categories in the distribution plots, from the first to the
# last category. They differ from the colors of the clusters.
_CATEGORY_SHADES = ("#3c4043", "#d5d8dc")
# Number of features listed for each cluster in the text report.
_NUM_TEXT_FEATURES = 5
# Number of categories listed in each cell of the table of the clusters.
_NUM_TABLE_CATEGORIES = 2

# Size in pixels of a distribution plot: the labels of the rows are followed
# by the area with the boxes or the bars.
_PLOT_WIDTH = 340
_PLOT_LABEL_WIDTH = 34
_PLOT_AREA_WIDTH = 300
_PLOT_ROW_HEIGHT = 18

_STYLE = """
<style>
  #__COMPONENT_ID__ .dgf-title { margin: 0 0 10px 0; }
  #__COMPONENT_ID__ .dgf-controls {
    display: flex; gap: 24px; align-items: center; margin: 0 0 12px 0;
  }
  #__COMPONENT_ID__ .dgf-controls select {
    margin-left: 6px; padding: 3px 6px; font-size: 13px;
    border: 1px solid #dadce0; border-radius: 4px; background: #ffffff;
  }
  #__COMPONENT_ID__ .dgf-controls input { vertical-align: middle; }
  #__COMPONENT_ID__ .dgf-note { color: #5f6368; margin: 8px 0; }
  #__COMPONENT_ID__ .dgf-projection {
    display: flex; gap: 16px; align-items: flex-start; position: relative;
  }
  #__COMPONENT_ID__ .dgf-projection canvas { border: 1px solid #e0e0e0; }
  #__COMPONENT_ID__ .dgf-legend { min-width: 140px; }
  #__COMPONENT_ID__ .dgf-swatch {
    display: inline-block; width: 10px; height: 10px; border-radius: 50%;
    margin-right: 6px;
  }
  #__COMPONENT_ID__ .dgf-gradient {
    width: 140px; height: 12px; border-radius: 2px;
  }
  #__COMPONENT_ID__ .dgf-gradient-labels {
    display: flex; justify-content: space-between; width: 140px;
  }
  #__COMPONENT_ID__ .dgf-tooltip {
    display: none; position: absolute; pointer-events: none; z-index: 1;
    grid-auto-flow: column; column-gap: 20px;
    background: #202124; color: #ffffff; padding: 6px 8px; border-radius: 4px;
    font-size: 12px; white-space: nowrap;
  }
  #__COMPONENT_ID__ .dgf-tooltip div {
    display: flex; justify-content: space-between; gap: 12px;
  }
  #__COMPONENT_ID__ .dgf-tooltip span:first-child { color: #bdc1c6; }
  #__COMPONENT_ID__ .dgf-item { margin-right: 14px; white-space: nowrap; }
  #__COMPONENT_ID__ .dgf-plots {
    display: flex; flex-wrap: wrap; gap: 14px 28px;
  }
  #__COMPONENT_ID__ .dgf-plot { width: __PLOT_WIDTH__px; }
  #__COMPONENT_ID__ .dgf-plot-title { font-weight: 600; margin-bottom: 2px; }
  #__COMPONENT_ID__ .dgf-clusters-table { overflow-x: auto; }
  #__COMPONENT_ID__ .dgf-matrix {
    border-collapse: collapse; font-size: inherit; margin-bottom: 16px;
  }
  #__COMPONENT_ID__ .dgf-matrix th {
    padding: 6px 10px; text-align: right; font-weight: 600; color: #5f6368;
    border-bottom: 1px solid #e0e0e0; white-space: nowrap;
  }
  #__COMPONENT_ID__ .dgf-matrix td {
    padding: 4px 10px; text-align: right; white-space: nowrap;
    font-variant-numeric: tabular-nums; border-top: 1px solid #f1f3f4;
  }
  #__COMPONENT_ID__ .dgf-matrix th:first-child,
  #__COMPONENT_ID__ .dgf-matrix td:first-child { text-align: left; }
  #__COMPONENT_ID__ .dgf-median { font-weight: 600; margin: 0 6px; }
  #__COMPONENT_ID__ .dgf-table td b { display: inline; }
  #__COMPONENT_ID__ svg text { font-size: 12px; fill: #3c4043; }
</style>
"""

# Sorts the features of the clusters tab and switches between plots and table.
_CLUSTERS_SCRIPT = """
<script>
(function() {
  var orders = __ORDERS__;
  var root = document.getElementById("__COMPONENT_ID__");
  var order = root.querySelector(".dgf-clusters-order");
  var asTable = root.querySelector(".dgf-clusters-as-table");

  function sort(container) {
    orders[order.value].forEach(function(featureIdx) {
      container.appendChild(
          container.querySelector('[data-feature="' + featureIdx + '"]'));
    });
  }

  order.onchange = function() {
    sort(root.querySelector(".dgf-plots"));
    sort(root.querySelector(".dgf-clusters-table table"));
  };
  asTable.onchange = function() {
    root.querySelector(".dgf-plots").style.display =
        asTable.checked ? "none" : "";
    root.querySelector(".dgf-clusters-table").style.display =
        asTable.checked ? "" : "none";
  };
})();
</script>
"""

# Draws the projection with the coloring selected in the drop-down menu.
_PROJECTION_SCRIPT = """
<script>
(function() {
  var data = __DATA__;
  var root = document.getElementById("__COMPONENT_ID__");
  var canvas = root.querySelector(".dgf-projection canvas");
  var legend = root.querySelector(".dgf-legend");
  var tooltip = root.querySelector(".dgf-tooltip");
  var select = root.querySelector(".dgf-projection-select");
  var size = 560, margin = 16, radius = 2;
  var ratio = window.devicePixelRatio || 1;
  canvas.width = size * ratio;
  canvas.height = size * ratio;
  canvas.style.width = size + "px";
  canvas.style.height = size + "px";
  var ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  function position(point) {
    return [margin + point[0] * (size - 2 * margin),
            size - margin - point[1] * (size - 2 * margin)];
  }

  function escapeHtml(text) {
    var div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  // Formats a number like _format_number in Python.
  function formatNumber(value) {
    var size = Math.abs(value);
    if (size >= 999.5) return value.toFixed(0);
    if (size >= 0.001 || size === 0) {
      return String(parseFloat(value.toPrecision(3)));
    }
    return value.toExponential(2);
  }

  function gradientColor(value, coloring) {
    var t = (value - coloring.low) / (coloring.high - coloring.low);
    t = Math.min(Math.max(t, 0), 1) * (data.gradient.length - 1);
    var i = Math.min(Math.floor(t), data.gradient.length - 2);
    var channels = [1, 3, 5].map(function(offset) {
      var a = parseInt(data.gradient[i].substr(offset, 2), 16);
      var b = parseInt(data.gradient[i + 1].substr(offset, 2), 16);
      return Math.round(a + (b - a) * (t - i));
    });
    return "rgb(" + channels.join(",") + ")";
  }

  function unknownType(coloring) {
    return new Error("Unknown type of coloring: " + coloring.type);
  }

  function isMissing(coloring, i) {
    if (coloring.type === "CATEGORICAL") return coloring.values[i] < 0;
    if (coloring.type === "NUMERICAL") return coloring.values[i] === null;
    throw unknownType(coloring);
  }

  function pointColor(coloring, i) {
    if (isMissing(coloring, i)) return data.missingColor;
    if (coloring.type === "CATEGORICAL") {
      return data.palette[coloring.values[i]];
    }
    if (coloring.type === "NUMERICAL") {
      return gradientColor(coloring.values[i], coloring);
    }
    throw unknownType(coloring);
  }

  function pointValue(coloring, i) {
    if (isMissing(coloring, i)) return "missing";
    if (coloring.type === "CATEGORICAL") {
      return coloring.categories[coloring.values[i]];
    }
    if (coloring.type === "NUMERICAL") return formatNumber(coloring.values[i]);
    throw unknownType(coloring);
  }

  function drawLegend(coloring) {
    var parts = [];
    var hasMissing = false;
    for (var i = 0; i < data.points.length; i++) {
      hasMissing = hasMissing || isMissing(coloring, i);
    }
    if (coloring.type === "CATEGORICAL") {
      coloring.categories.forEach(function(category, i) {
        parts.push('<div><span class="dgf-swatch" style="background:' +
            data.palette[i] + '"></span>' +
            escapeHtml(category) + '</div>');
      });
    } else if (coloring.type === "NUMERICAL") {
      parts.push('<div class="dgf-gradient" style="background:' +
          'linear-gradient(to right,' + data.gradient.join(",") + ')"></div>' +
          '<div class="dgf-gradient-labels"><span>' +
          formatNumber(coloring.low) + '</span><span>' +
          formatNumber(coloring.high) + '</span></div>');
    } else {
      throw unknownType(coloring);
    }
    if (hasMissing) {
      parts.push('<div><span class="dgf-swatch" style="background:' +
          data.missingColor + '"></span>missing</div>');
    }
    legend.innerHTML = parts.join("");
  }

  // The drop-down menu selects the cluster or the index of a feature.
  function selectedColoring() {
    return select.value === "cluster" ? data.cluster :
        data.features[select.value];
  }

  function draw() {
    var coloring = selectedColoring();
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, size, size);
    // The nodes with a missing value are drawn below the other ones.
    [true, false].forEach(function(missing) {
      for (var i = 0; i < data.points.length; i++) {
        if (isMissing(coloring, i) !== missing) continue;
        var xy = position(data.points[i]);
        ctx.fillStyle = pointColor(coloring, i);
        ctx.beginPath();
        ctx.arc(xy[0], xy[1], radius, 0, 2 * Math.PI);
        ctx.fill();
      }
    });
    ctx.font = "bold 16px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#ffffff";
    ctx.fillStyle = "#202124";
    data.centroids.forEach(function(centroid, clusterIdx) {
      var xy = position(centroid);
      ctx.strokeText(clusterIdx, xy[0], xy[1]);
      ctx.fillText(clusterIdx, xy[0], xy[1]);
    });
    drawLegend(coloring);
  }

  // Lists the cluster and the feature values of a node, in columns.
  function fillTooltip(i) {
    var rows = [["node", data.nodeIdxs[i]], ["cluster", data.cluster.values[i]]];
    data.features.forEach(function(feature) {
      rows.push([feature.name, pointValue(feature, i)]);
    });
    var numColumns = Math.ceil(rows.length / 20);
    tooltip.style.gridTemplateRows =
        "repeat(" + Math.ceil(rows.length / numColumns) + ", auto)";
    tooltip.innerHTML = rows.map(function(row) {
      return "<div><span>" + escapeHtml(row[0]) + "</span><span>" +
          escapeHtml(row[1]) + "</span></div>";
    }).join("");
  }

  var hovered = -1;
  canvas.onmousemove = function(event) {
    var box = canvas.getBoundingClientRect();
    var x = event.clientX - box.left, y = event.clientY - box.top;
    var closest = -1, closestDistance = 36;
    for (var i = 0; i < data.points.length; i++) {
      var xy = position(data.points[i]);
      var distance = (xy[0] - x) * (xy[0] - x) + (xy[1] - y) * (xy[1] - y);
      if (distance < closestDistance) {
        closest = i;
        closestDistance = distance;
      }
    }
    if (closest !== hovered) {
      hovered = closest;
      if (closest >= 0) fillTooltip(closest);
    }
    if (closest < 0) {
      tooltip.style.display = "none";
      return;
    }
    tooltip.style.display = "grid";
    // The tooltip stays inside of the report.
    var left = x + 12;
    if (left + tooltip.offsetWidth > canvas.parentNode.clientWidth) {
      left = Math.max(x - 12 - tooltip.offsetWidth, 0);
    }
    tooltip.style.left = left + "px";
    tooltip.style.top =
        Math.max(Math.min(y + 12, size - tooltip.offsetHeight), 0) + "px";
  };
  canvas.onmouseleave = function() {
    hovered = -1;
    tooltip.style.display = "none";
  };
  select.onchange = draw;
  draw();
})();
</script>
"""


@dataclasses.dataclass(frozen=True)
class _PlotRow:
  """Row of a distribution plot.

  Attributes:
    name: Name of the row, shown when the mouse is over the row.
    label: Short name of the row, written on its left.
    color: Color of the row.
    distribution: Distribution of the feature for the nodes of the row: a row
      of FeatureAnalysis.distribution.
  """

  name: str
  label: str
  color: str
  distribution: pd.Series


@dataclasses.dataclass(frozen=True)
class _PlotRange:
  """Range of values covered by a color scale or by an axis."""

  low: float
  high: float


def _format_number(value: float) -> str:
  """Formats a number for display.

  The function formatNumber of the projection script gives the same text.

  Args:
    value: The number.

  Returns:
    The number with 3 significant digits, or with all its digits before the
    decimal point if it has more.
  """
  if math.isnan(value):
    return "NaN"
  if not math.isfinite(value):
    return str(value)
  size = abs(value)
  if size >= 999.5:
    # The number is 1000 or more once rounded.
    return str(decimal.Decimal(value).to_integral_value(decimal.ROUND_HALF_UP))
  # Half-way values are rounded away from zero, like in JavaScript.
  rounded = decimal.Context(
      prec=3, rounding=decimal.ROUND_HALF_UP
  ).create_decimal_from_float(value)
  if size >= 0.001:
    return f"{rounded.normalize():f}"
  elif size == 0.0:
    return "0"
  else:
    return f"{rounded:.2e}"


def _feature_title(name: str, semantic: schema_lib.FeatureSemantic) -> str:
  """Formats the name of a feature followed by its semantic."""
  return f"{name} ({semantic.value.lower()})"


def _cluster_num_nodes(
    analysis: embedding_analysis.EmbeddingAnalysis,
) -> np.ndarray:
  """Counts the nodes of each cluster."""
  return np.bincount(analysis.cluster_idxs, minlength=len(analysis.centroids))


def _most_separable(
    features: list[embedding_analysis.FeatureAnalysis],
    feature_idxs: Sequence[int],
    cluster_idx: int,
) -> list[int]:
  """Sorts features by decreasing separability for a cluster.

  Args:
    features: The features.
    feature_idxs: Indices in features of the features to sort. Features with the
      same separability stay in this order.
    cluster_idx: Index of the cluster.

  Returns:
    The sorted indices. The features without separability are last.
  """
  return sorted(
      feature_idxs,
      key=lambda feature_idx: -np.nan_to_num(
          features[feature_idx].separability.iloc[cluster_idx], nan=-1.0
      ),
  )


def _text_feature(
    feature: embedding_analysis.FeatureAnalysis, cluster_idx: int
) -> str:
  """Formats the summary of a feature in a cluster and over all the nodes."""
  summary = feature.summary
  cluster, overall = summary.iloc[cluster_idx], summary.loc["all"]
  if feature.semantic == schema_lib.FeatureSemantic.NUMERICAL:
    name = feature.name
    return (
        f"{name}: {_format_number(cluster[name])}"
        f" (all: {_format_number(overall[name])})"
    )
  elif feature.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
    # The category whose frequency differs the most from all the nodes.
    name = (cluster - overall).abs().idxmax()
    return f"{name}: {cluster[name]:.1%} (all: {overall[name]:.1%})"
  else:
    raise ValueError(f"Unsupported semantic: {feature.semantic}")


def text_embedding_analysis(
    analysis: embedding_analysis.EmbeddingAnalysis,
) -> str:
  """Creates the text representation of an EmbeddingAnalysis."""
  features = list(analysis.features.values())
  lines = [
      "EmbeddingAnalysis(",
      (
          f"  target_nodeset={analysis.target_nodeset},"
          f" num_nodes={len(analysis.cluster_idxs)},"
          f" embedding_dim={analysis.centroids.shape[1]},"
          f" num_clusters={len(analysis.centroids)},"
          f" num_projected_nodes={len(analysis.projection)},"
          f" duration={util.format_duration(analysis.duration_seconds)}"
      ),
  ]
  for cluster_idx, num_nodes in enumerate(_cluster_num_nodes(analysis)):
    lines.append(
        f"  [Cluster {cluster_idx}] {num_nodes} nodes"
        f" ({num_nodes / len(analysis.cluster_idxs):.1%})"
    )
    lines.extend(
        f"    {_text_feature(features[feature_idx], cluster_idx)}"
        for feature_idx in _most_separable(
            features, range(len(features)), cluster_idx
        )[:_NUM_TEXT_FEATURES]
        if not np.isnan(features[feature_idx].separability.iloc[cluster_idx])
    )
  lines.append(")")
  return "\n".join(lines)


def _plot_range(
    low: float, high: float, minimum: float, maximum: float
) -> _PlotRange:
  """Selects the range of values covered by a color scale or by an axis.

  Args:
    low: Low percentile of the values.
    high: High percentile of the values.
    minimum: Minimum of the values.
    maximum: Maximum of the values.

  Returns:
    The range between the percentiles, which ignores the outliers, or a wider
    range if it is empty.
  """
  if low == high:
    # Most of the values are equal: the range covers all the values.
    low, high = minimum, maximum
  if low == high:
    # All the values are equal.
    high = low + 1.0
  return _PlotRange(low=float(low), high=float(high))


def _palette_color(idx: int) -> str:
  """Gets the color of a cluster, or of a category in the projection."""
  if idx >= len(_PALETTE):
    # The palette has no color left: a color with another hue is generated.
    channels = colorsys.hls_to_rgb(idx * 0.618034 % 1.0, 0.5, 0.65)
    return "#" + "".join(f"{round(255 * channel):02x}" for channel in channels)
  return _PALETTE[idx]


def _json_numbers(values: np.ndarray) -> list[float | None]:
  """Converts numerical values to JSON numbers with all their digits.

  Args:
    values: The values, of shape [N].

  Returns:
    The values. Integers stay integers, and NaN values are None.
  """
  if values.dtype.kind in "biu":
    return [int(value) for value in values]
  elif values.dtype.kind == "f":
    # The text of a value is the shortest one that identifies it in its type.
    return [None if np.isnan(value) else float(str(value)) for value in values]
  else:
    raise ValueError(f"Unsupported type of numerical values: {values.dtype}")


def _projection_data(
    analysis: embedding_analysis.EmbeddingAnalysis,
) -> dict[str, Any]:
  """Creates the data of the projection plot, given to the plotting script."""
  points = analysis.projection[["x", "y"]].to_numpy(dtype=np.float64)
  centroids = analysis.centroid_projection.astype(np.float64)
  # The projection is fitted in the unit square, keeping its aspect ratio.
  all_points = np.concatenate([points, centroids])
  low = all_points.min(axis=0)
  high = all_points.max(axis=0)
  span = max((high - low).max(), 1e-12)

  def fit(xy: np.ndarray) -> list[list[float]]:
    return np.round((xy - (low + high) / 2.0) / span + 0.5, 4).tolist()

  colorings = []
  # The clusters and the categories of each feature are colored.
  num_colors = len(analysis.centroids)
  for feature in analysis.features.values():
    if feature.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
      categories = list(feature.distribution.columns)
      num_colors = max(num_colors, len(categories))
      colorings.append({
          "name": feature.name,
          "type": feature.semantic.value,
          "categories": categories,
          "values": (
              pd.Categorical(
                  feature.projected_values, categories=categories
              ).codes.tolist()
          ),
      })
    elif feature.semantic == schema_lib.FeatureSemantic.NUMERICAL:
      values = feature.projected_values.astype(np.float64)
      value_range = _PlotRange(low=0.0, high=1.0)
      if not np.isnan(values).all():
        # The color scale ignores the outliers.
        value_range = _plot_range(
            np.nanpercentile(values, 2.0),
            np.nanpercentile(values, 98.0),
            np.nanmin(values),
            np.nanmax(values),
        )
      colorings.append({
          "name": feature.name,
          "type": feature.semantic.value,
          "low": value_range.low,
          "high": value_range.high,
          "values": _json_numbers(feature.projected_values),
      })
    else:
      raise ValueError(f"Unsupported semantic: {feature.semantic}")
  return {
      "points": fit(points),
      "centroids": fit(centroids),
      "nodeIdxs": analysis.projection.index.tolist(),
      "cluster": {
          "name": "cluster",
          "type": schema_lib.FeatureSemantic.CATEGORICAL.value,
          "categories": [str(idx) for idx in range(len(analysis.centroids))],
          "values": analysis.projection["cluster"].tolist(),
      },
      "features": colorings,
      "palette": [_palette_color(idx) for idx in range(num_colors)],
      "gradient": _GRADIENT,
      "missingColor": "#dadce0",
  }


def _html_visualization(
    analysis: embedding_analysis.EmbeddingAnalysis, component_id: str
) -> str:
  """Creates the tab with the projection of the nodes."""
  # A "<" in a string could close the script element.
  data = json.dumps(_projection_data(analysis), separators=(",", ":")).replace(
      "<", "\\u003c"
  )
  script = _PROJECTION_SCRIPT.replace("__COMPONENT_ID__", component_id).replace(
      "__DATA__", data
  )
  # The value of an option is the index of the feature in analysis.features.
  options = "".join(
      f'<option value="{feature_idx}">'
      f"{html.escape(_feature_title(feature.name, feature.semantic))}</option>"
      for feature_idx, feature in enumerate(analysis.features.values())
  )
  return f"""
<p class="dgf-title">UMAP projection of the embeddings from
{analysis.centroids.shape[1]} to 2 dimensions</p>
<div class="dgf-controls"><label>Color by
<select class="dgf-projection-select"><option value="cluster">cluster</option>
{options}
</select></label></div>
<div class="dgf-projection">
  <canvas></canvas>
  <div class="dgf-legend"></div>
  <div class="dgf-tooltip"></div>
</div>
{script}
"""


def _swatch(color: str) -> str:
  """Creates a dot with the color of a cluster or of a category."""
  return f'<span class="dgf-swatch" style="background:{color}"></span>'


def _category_colors(num_categories: int) -> list[str]:
  """Creates the color of each category of a feature in a distribution plot."""
  first, last = [
      np.array([int(shade[i : i + 2], 16) for i in (1, 3, 5)])
      for shade in _CATEGORY_SHADES
  ]
  return [
      "#" + "".join(f"{round(channel):02x}" for channel in color)
      for color in np.linspace(first, last, max(num_categories, 2))
  ][:num_categories]


def _plot_rows(distribution: pd.DataFrame) -> list[_PlotRow]:
  """Lists the rows of a distribution plot: all the nodes, then the clusters."""
  rows = [
      _PlotRow(
          name="All nodes",
          label="all",
          color="#9aa0a6",
          distribution=distribution.iloc[-1],
      )
  ]
  rows.extend(
      _PlotRow(
          name=f"Cluster {cluster_idx}",
          label=str(cluster_idx),
          color=_palette_color(cluster_idx),
          distribution=distribution.iloc[cluster_idx],
      )
      for cluster_idx in range(len(distribution) - 1)
  )
  return rows


def _svg_row_label(row_idx: int, label: str, color: str) -> str:
  """Draws the label of a row of a distribution plot."""
  y = _PLOT_ROW_HEIGHT * (row_idx + 0.5)
  return (
      f'<circle cx="5" cy="{y}" r="4" fill="{color}"/>'
      f'<text x="13" y="{y + 4}">{label}</text>'
  )


def _svg_box_plot(distribution: pd.DataFrame) -> str:
  """Plots the distribution of a numerical feature in each cluster."""
  if distribution.loc["all", "count"] == 0:
    return '<p class="dgf-note">No value.</p>'
  percentiles = list(embedding_analysis.PERCENTILES)
  # The axis ignores the outliers.
  axis = _plot_range(
      distribution[percentiles[0]].min(),
      distribution[percentiles[-1]].max(),
      distribution["min"].min(),
      distribution["max"].max(),
  )
  rows = _plot_rows(distribution)
  height = _PLOT_ROW_HEIGHT * len(rows)

  def x(value: float) -> float:
    ratio = min(max((value - axis.low) / (axis.high - axis.low), 0.0), 1.0)
    return _PLOT_LABEL_WIDTH + ratio * _PLOT_AREA_WIDTH

  parts = [f'<svg width="{_PLOT_WIDTH}" height="{height + 18}">']
  for tick, anchor in [
      (axis.low, "start"),
      ((axis.low + axis.high) / 2.0, "middle"),
      (axis.high, "end"),
  ]:
    parts.append(
        f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="0" y2="{height}"'
        ' stroke="#e8eaed"/>'
        f'<text x="{x(tick):.1f}" y="{height + 14}" text-anchor="{anchor}">'
        f"{_format_number(tick)}</text>"
    )
  for row_idx, row in enumerate(rows):
    y = _PLOT_ROW_HEIGHT * (row_idx + 0.5)
    parts.append(_svg_row_label(row_idx, row.label, row.color))
    if row.distribution["count"] == 0:
      # The cluster has no value for this feature.
      continue
    whisker_low, box_low, median, box_high, whisker_high = [
        x(row.distribution[percentile]) for percentile in percentiles
    ]
    parts.append(
        f"<g><title>{row.name}: "
        + ", ".join(
            f"{percentile} {_format_number(row.distribution[percentile])}"
            for percentile in percentiles
        )
        + "</title>"
        f'<line x1="{whisker_low:.1f}" x2="{whisker_high:.1f}" y1="{y}"'
        f' y2="{y}" stroke="#5f6368"/>'
        f'<rect x="{box_low:.1f}" y="{y - 6}"'
        f' width="{box_high - box_low:.1f}" height="12"'
        f' fill="{row.color}" stroke="#5f6368"/>'
        f'<line x1="{median:.1f}" x2="{median:.1f}"'
        f' y1="{y - 6}" y2="{y + 6}" stroke="#202124" stroke-width="2"/></g>'
    )
  parts.append("</svg>")
  return "".join(parts)


def _svg_stacked_bars(distribution: pd.DataFrame) -> str:
  """Plots the distribution of a categorical feature in each cluster."""
  rows = _plot_rows(distribution)
  colors = _category_colors(distribution.shape[1])
  parts = [
      f'<svg width="{_PLOT_WIDTH}" height="{_PLOT_ROW_HEIGHT * len(rows)}">'
  ]
  for row_idx, row in enumerate(rows):
    y = _PLOT_ROW_HEIGHT * row_idx
    parts.append(_svg_row_label(row_idx, row.label, row.color))
    left = float(_PLOT_LABEL_WIDTH)
    for category_idx, (category, fraction) in enumerate(
        row.distribution.items()
    ):
      if np.isnan(fraction):
        # The cluster has no value for this feature.
        continue
      width = fraction * _PLOT_AREA_WIDTH
      parts.append(
          f'<rect x="{left:.1f}" y="{y + 3}" width="{width:.1f}" height="12"'
          f' fill="{colors[category_idx]}" stroke="#ffffff" stroke-width="0.5">'
          f"<title>{row.name}, {html.escape(str(category))}: {fraction:.1%}"
          "</title></rect>"
      )
      left += width
  parts.append("</svg><div>")
  parts.extend(
      f'<span class="dgf-item">{_swatch(colors[category_idx])}'
      f"{html.escape(str(category))}</span>"
      for category_idx, category in enumerate(distribution.columns)
  )
  parts.append("</div>")
  return "".join(parts)


def _natural_key(name: str) -> list[tuple[int, str]]:
  """Creates a key to sort names alphabetically, with numbers in order."""
  # The split alternates texts and numbers.
  return [
      (int(part), "") if part_idx % 2 == 1 else (-1, part)
      for part_idx, part in enumerate(re.split(r"(\d+)", name.lower()))
  ]


def _html_table_row(feature: embedding_analysis.FeatureAnalysis) -> str:
  """Creates the row of a feature in the table of the clusters tab.

  Args:
    feature: The feature.

  Returns:
    The HTML of the row, with a cell for all the nodes followed by one cell per
    cluster. The cells of a numerical feature contain its quartiles. The cells
    of a categorical feature contain its most frequent categories.
  """
  distribution = feature.distribution
  # All the nodes come first.
  distribution = pd.concat([distribution.iloc[-1:], distribution.iloc[:-1]])
  _, box_low, median, box_high, _ = embedding_analysis.PERCENTILES
  cells = []
  for _, row in distribution.iterrows():
    if feature.semantic == schema_lib.FeatureSemantic.NUMERICAL:
      if row["count"] > 0:
        cell = (
            f"{_format_number(row[box_low])}"
            f'<span class="dgf-median">{_format_number(row[median])}</span>'
            f"{_format_number(row[box_high])}"
        )
        cells.append(f"<td>{cell}</td>")
      else:
        cells.append("<td>—</td>")
    elif feature.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
      if not row.isna().all():
        cell = ", ".join(
            f"{html.escape(str(category))}: {fraction:.1%}"
            for category, fraction in (
                row.sort_values(ascending=False, kind="stable")
                .head(_NUM_TABLE_CATEGORIES)
                .items()
            )
            if fraction > 0
        )
        cells.append(f"<td>{cell}</td>")
      else:
        cells.append("<td>—</td>")
    else:
      raise ValueError(f"Unsupported semantic: {feature.semantic}")
  title = html.escape(_feature_title(feature.name, feature.semantic))
  return f"<tr><td>{title}</td>{''.join(cells)}</tr>"


def _html_cluster_sizes(
    analysis: embedding_analysis.EmbeddingAnalysis,
) -> str:
  """Creates the table with the number of nodes of each cluster."""
  sizes = "".join(
      f"<tr><td>{_swatch(_palette_color(cluster_idx))}{cluster_idx}</td>"
      f"<td>{num_nodes}</td>"
      f"<td>{num_nodes / len(analysis.cluster_idxs):.1%}</td></tr>"
      for cluster_idx, num_nodes in enumerate(_cluster_num_nodes(analysis))
  )
  return f"""<table class="dgf-matrix"><thead><tr><th>Cluster</th><th>Nodes</th>
<th>Percentage</th></tr></thead><tbody>{sizes}</tbody></table>"""


def _html_clusters(
    analysis: embedding_analysis.EmbeddingAnalysis, component_id: str
) -> str:
  """Creates the tab with the distribution of each feature in the clusters."""
  sizes = _html_cluster_sizes(analysis)
  if not analysis.features:
    return f'{sizes}\n<p class="dgf-note">No feature to analyze.</p>'
  features = list(analysis.features.values())
  cluster_idxs = range(len(analysis.centroids))

  # The index of the features in each order of the drop-down menu.
  alphabetical = sorted(
      range(len(features)), key=lambda idx: _natural_key(features[idx].name)
  )
  orders = {"alphabetical": alphabetical}
  options = ['<option value="alphabetical">alphabetical</option>']
  for cluster_idx in cluster_idxs:
    orders[str(cluster_idx)] = _most_separable(
        features, alphabetical, cluster_idx
    )
    options.append(
        f'<option value="{cluster_idx}">most separable for cluster'
        f" {cluster_idx}</option>"
    )

  plots = []
  table = ["<thead><tr><th>Feature</th><th>All nodes</th>"]
  table.extend(
      f"<th>{_swatch(_palette_color(cluster_idx))}Cluster {cluster_idx}</th>"
      for cluster_idx in cluster_idxs
  )
  table.append("</tr></thead>")
  for feature_idx in alphabetical:
    feature = features[feature_idx]
    if feature.semantic == schema_lib.FeatureSemantic.CATEGORICAL:
      plot = _svg_stacked_bars(feature.distribution)
    elif feature.semantic == schema_lib.FeatureSemantic.NUMERICAL:
      plot = _svg_box_plot(feature.distribution)
    else:
      raise ValueError(f"Unsupported semantic: {feature.semantic}")
    title = html.escape(_feature_title(feature.name, feature.semantic))
    plots.append(
        f'<div class="dgf-plot" data-feature="{feature_idx}">'
        f'<div class="dgf-plot-title">{title}</div>'
        f"{plot}</div>"
    )
    table.append(
        f'<tbody data-feature="{feature_idx}">{_html_table_row(feature)}'
        "</tbody>"
    )
  script = _CLUSTERS_SCRIPT.replace("__COMPONENT_ID__", component_id).replace(
      "__ORDERS__", json.dumps(orders, separators=(",", ":"))
  )
  return f"""
<div class="dgf-controls"><label>Sort features
<select class="dgf-clusters-order">{"".join(options)}</select></label>
<label><input type="checkbox" class="dgf-clusters-as-table"> Table</label></div>
{sizes}
<div class="dgf-plots">{"".join(plots)}</div>
<div class="dgf-clusters-table" style="display:none">
<table class="dgf-matrix">{"".join(table)}</table>
</div>
{script}
"""


def _html_table(rows: list[tuple[str, str]]) -> str:
  """Creates a table with a column of names and a column of texts."""
  table_rows = "".join(
      f"<tr><td><b>{html.escape(name)}</b></td><td>{html.escape(text)}</td>"
      "</tr>\n"
      for name, text in rows
  )
  return f'<table class="dgf-table"><tbody>\n{table_rows}</tbody></table>'


def _html_setup(analysis: embedding_analysis.EmbeddingAnalysis) -> str:
  """Creates the tab with the setup of the analysis."""
  unused_features = [
      _feature_title(feature.name, feature.semantic)
      for feature in analysis.features.values()
      if not feature.used_by_model
  ]
  ignored_features = [
      _feature_title(feature_name, semantic)
      for feature_name, semantic in analysis.ignored_features.items()
  ]
  return _html_table([
      ("Target nodeset", analysis.target_nodeset),
      ("Analyzed nodes", str(len(analysis.cluster_idxs))),
      ("Embedding dimension", str(analysis.centroids.shape[1])),
      ("Clustering", f"k-means with {len(analysis.centroids)} clusters"),
      ("Projection", f"UMAP of {len(analysis.projection)} random nodes"),
      ("Analyzed features", str(len(analysis.features))),
      ("Features not used by the model", ", ".join(unused_features) or "None"),
      ("Ignored features", ", ".join(ignored_features) or "None"),
      ("Duration", util.format_duration(analysis.duration_seconds)),
  ])


def html_embedding_analysis(
    analysis: embedding_analysis.EmbeddingAnalysis,
) -> str:
  """Creates the HTML representation of an EmbeddingAnalysis, with tabs."""
  component_id = f"dgf-embedding-analysis-{uuid.uuid4().hex[:8]}"
  tabs = [
      ("Visualization", _html_visualization(analysis, component_id)),
      ("Clusters", _html_clusters(analysis, component_id)),
      ("Setup", _html_setup(analysis)),
  ]
  style = _STYLE.replace("__COMPONENT_ID__", component_id).replace(
      "__PLOT_WIDTH__", str(_PLOT_WIDTH)
  )
  return f'<div id="{component_id}">\n{style}\n{report.html_tabs(tabs)}\n</div>'

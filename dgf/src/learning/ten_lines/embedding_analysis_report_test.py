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

"""Tests for text and HTML reports of an EmbeddingAnalysis."""

import dataclasses
import json
import re
import time
from typing import Any

from absl.testing import absltest
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.ten_lines import embedding_analysis
from dgf.src.learning.ten_lines import embedding_analysis_report
from dgf.src.util import test_util
import numpy as np
import pandas as pd

_GROUPS = np.repeat([0, 1, 2], [50, 30, 20])


def _feature_schema(
    feature_format: schema_lib.FeatureFormat,
    semantic: schema_lib.FeatureSemantic,
) -> schema_lib.FeatureSchema:
  return schema_lib.FeatureSchema(format=feature_format, semantic=semantic)


@dataclasses.dataclass
class _Nodes:
  """Nodes to analyze.

  Attributes:
    nodeset: The nodeset.
    schema: Schema of the features used by the model.
    embeddings: The embedding of each analyzed node, of shape [N, 2].
  """

  nodeset: in_memory_graph.InMemoryNodeSet
  schema: schema_lib.NodeSchema
  embeddings: np.ndarray


def _make_nodes() -> _Nodes:
  """Creates 3 well separated groups of 50, 30 and 20 nodes.

  The features of the nodes depend on their group, which gen_test_graph does
  not provide. The features label and many are not used by the model.
  """
  rng = np.random.default_rng(0)
  centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
  embeddings = centers[_GROUPS] + 0.1 * rng.normal(size=(100, 2))
  nodeset = in_memory_graph.InMemoryNodeSet(
      num_nodes=100,
      features={
          "#id": np.char.mod("%d", np.arange(100)).astype(np.bytes_),
          "num": _GROUPS.astype(np.float32) * 2.0,
          "binary": (_GROUPS == 1).astype(np.int64),
          "cat": np.array([b"a", b"b", b"c"])[_GROUPS],
          "vector": rng.normal(size=(100, 3)).astype(np.float32),
          "label": np.array([0.0, 1.0, np.nan])[_GROUPS],
          "many": np.arange(100, dtype=np.int64) % 25,
      },
  )
  schema = schema_lib.NodeSchema(
      features={
          "#id": _feature_schema(
              schema_lib.FeatureFormat.BYTES,
              schema_lib.FeatureSemantic.PRIMARY_ID,
          ),
          "num": _feature_schema(
              schema_lib.FeatureFormat.FLOAT_32,
              schema_lib.FeatureSemantic.NUMERICAL,
          ),
          "binary": _feature_schema(
              schema_lib.FeatureFormat.INTEGER_64,
              schema_lib.FeatureSemantic.CATEGORICAL,
          ),
          "cat": _feature_schema(
              schema_lib.FeatureFormat.BYTES,
              schema_lib.FeatureSemantic.CATEGORICAL,
          ),
          "vector": schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.FLOAT_32,
              semantic=schema_lib.FeatureSemantic.EMBEDDING,
              shape=(3,),
          ),
      }
  )
  return _Nodes(
      nodeset=nodeset, schema=schema, embeddings=embeddings.astype(np.float32)
  )


def _analyze_nodes(
    nodes: _Nodes,
    node_idxs: np.ndarray,
    graph_nodeset_schema: schema_lib.NodeSchema | None,
    num_clusters: int,
    num_projected_nodes: int,
) -> embedding_analysis.EmbeddingAnalysis:
  """Analyzes the nodes of index node_idxs in the nodeset."""
  return embedding_analysis.analyze_embeddings(
      nodes.embeddings,
      node_idxs=node_idxs,
      nodeset_name="nodes",
      nodeset=nodes.nodeset,
      model_nodeset_schema=nodes.schema,
      graph_nodeset_schema=graph_nodeset_schema,
      num_clusters=num_clusters,
      num_projected_nodes=num_projected_nodes,
      start_time=time.time(),
      random_seed=0,
      verbose=0,
  )


def _analyze(
    nodes: _Nodes,
    graph_nodeset_schema: schema_lib.NodeSchema | None,
    num_projected_nodes: int,
) -> embedding_analysis.EmbeddingAnalysis:
  """Analyzes all the nodes in 3 clusters."""
  return _analyze_nodes(
      nodes,
      np.arange(len(nodes.embeddings)),
      graph_nodeset_schema,
      num_clusters=3,
      num_projected_nodes=num_projected_nodes,
  )


def _analyze_extra_feature(
    feature_value: np.ndarray, feature_schema: schema_lib.FeatureSchema | None
) -> embedding_analysis.EmbeddingAnalysis:
  """Analyzes the test nodeset with an extra feature named extra.

  Args:
    feature_value: Value of the extra feature for the 100 nodes.
    feature_schema: Schema of the extra feature, given as schema of the graph.
      If None, the schema is inferred.

  Returns:
    The analysis.
  """
  nodes = _make_nodes()
  nodes.nodeset.features["extra"] = feature_value
  graph_nodeset_schema = None
  if feature_schema is not None:
    graph_nodeset_schema = schema_lib.NodeSchema(
        features={"extra": feature_schema}
    )
  return _analyze(nodes, graph_nodeset_schema, num_projected_nodes=40)


def _analyze_feature(
    feature_name: str,
    semantic: schema_lib.FeatureSemantic,
    feature_value: np.ndarray,
) -> embedding_analysis.FeatureAnalysis | None:
  """Analyzes a feature of 4 nodes: 2 in each of 2 clusters, 2 projected."""
  return embedding_analysis._analyze_feature(
      feature_name,
      semantic,
      feature_value,
      used_by_model=True,
      cluster_idxs=np.array([0, 0, 1, 1]),
      num_clusters=2,
      projected_idxs=np.array([0, 3]),
  )


def _analysis_without_feature(
    num_clusters: int,
) -> embedding_analysis.EmbeddingAnalysis:
  """Creates an analysis without feature, with one node in each cluster."""
  idxs = np.arange(num_clusters)
  return embedding_analysis.EmbeddingAnalysis(
      target_nodeset="nodes",
      node_idxs=idxs,
      cluster_idxs=idxs,
      centroids=np.zeros((num_clusters, 2)),
      projection=pd.DataFrame(
          {"x": idxs.astype(np.float64), "y": 0.0, "cluster": idxs},
          index=pd.Index(idxs, name="node_idx"),
      ),
      centroid_projection=np.zeros((num_clusters, 2)),
      features={},
      ignored_features={},
      duration_seconds=1.0,
  )


def _projection_data(report: str) -> dict[str, Any]:
  """Extracts the data of the projection plot from an HTML report."""
  match = re.search(r"var data = (.*);\n", report)
  assert match is not None
  return json.loads(match.group(1))


def _feature_orders(report: str) -> dict[str, list[int]]:
  """Extracts the orders of the features from an HTML report."""
  match = re.search(r"var orders = (.*);\n", report)
  assert match is not None
  return json.loads(match.group(1))


class EmbeddingAnalysisReportTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.analysis = _analyze(_make_nodes(), None, num_projected_nodes=40)

  def test_graph_schema_gives_semantic_of_other_features(self):
    analysis = _analyze(
        _make_nodes(),
        schema_lib.NodeSchema(
            features={
                "label": _feature_schema(
                    schema_lib.FeatureFormat.FLOAT_64,
                    schema_lib.FeatureSemantic.CATEGORICAL,
                ),
                "many": _feature_schema(
                    schema_lib.FeatureFormat.INTEGER_64,
                    schema_lib.FeatureSemantic.CATEGORICAL,
                ),
            }
        ),
        num_projected_nodes=100,
    )
    label = analysis.features["label"]
    self.assertFalse(label.used_by_model)
    self.assertEqual(list(label.distribution.columns), ["0", "1"])
    np.testing.assert_allclose(label.distribution["1"][:2], [0.0, 1.0])
    # The cluster only has NaN values.
    self.assertTrue(np.isnan(label.distribution.loc[2, "1"]))
    self.assertAlmostEqual(label.distribution.loc["all", "1"], 30 / 80)
    self.assertEqual(list(label.summary.columns), ["label=1"])
    self.assertEqual(
        label.projected_values.tolist(), ["0"] * 50 + ["1"] * 30 + [None] * 20
    )
    # The least frequent categories are grouped.
    many = analysis.features["many"].distribution
    self.assertLen(many.columns, 11)
    self.assertEqual(many.columns[-1], "(other)")
    np.testing.assert_allclose(many.sum(axis=1), 1.0)
    self.assertAlmostEqual(many.loc["all", "(other)"], 0.6)
    report = analysis.html()
    # NaN categories have the code -1 in the projection.
    coloring = _projection_data(report)["features"][3]
    self.assertEqual(coloring["categories"], ["0", "1"])
    self.assertEqual(coloring["values"], [0] * 50 + [1] * 30 + [-1] * 20)
    # Cluster 2 has no label.
    self.assertIn(
        "<tr><td>label (categorical)</td><td>0: 62.5%, 1: 37.5%</td>"
        "<td>0: 100.0%</td><td>1: 100.0%</td><td>—</td></tr>",
        report,
    )
    bars = embedding_analysis_report._svg_stacked_bars(label.distribution)
    self.assertIn("<title>Cluster 1, 1: 100.0%</title>", bars)
    self.assertNotIn("Cluster 2", bars)

  def test_category_names_are_distinct(self):
    analysis = _analyze_extra_feature(
        np.array([b"", b"(empty)", b"x"])[_GROUPS],
        _feature_schema(
            schema_lib.FeatureFormat.BYTES,
            schema_lib.FeatureSemantic.CATEGORICAL,
        ),
    )
    self.assertEqual(
        list(analysis.features["extra"].distribution.columns),
        ["(empty)", "(empty)'", "x"],
    )
    self.assertIn("(empty)&#x27;: 100.0%", analysis.html())

  def test_unsupported_semantic(self):
    feature = self.analysis.features["num"]
    feature.semantic = schema_lib.FeatureSemantic.TEXT
    with self.assertRaisesRegex(ValueError, "Unsupported semantic"):
      _ = feature.summary
    with self.assertRaisesRegex(ValueError, "Unsupported semantic"):
      self.analysis.html()

  def test_text_report(self):
    text = repr(self.analysis)
    self.assertIn("target_nodeset=nodes, num_nodes=100, embedding_dim=2", text)
    self.assertIn("[Cluster 0] 50 nodes (50.0%)", text)
    self.assertIn("binary=1: 100.0% (all: 30.0%)", text)
    # The most separable features come first. Cluster 2 has no label.
    self.assertIn(
        "  [Cluster 2] 20 nodes (20.0%)\n"
        "    num: 4 (all: 1.4)\n"
        "    cat=c: 100.0% (all: 20.0%)\n"
        "    binary=1: 0.0% (all: 30.0%)\n"
        "    many: 14.5 (all: 12)\n"
        ")",
        text,
    )

  def test_html_report(self):
    report = self.analysis._repr_html_()
    self.assertEqual(
        re.findall(r">(\w+)</button>", report),
        ["Visualization", "Clusters", "Setup"],
    )
    self.assertIn(
        "UMAP projection of the embeddings from\n2 to 2 dimensions", report
    )
    self.assertIn('<option value="3">label (numerical)</option>', report)
    # The setup lists the features not used by the model and the ignored ones.
    self.assertIn("<td>label (numerical), many (numerical)</td>", report)
    self.assertIn("<td>#id (primary_id), vector (embedding)</td>", report)
    self.assertNotIn("·", report)
    data = _projection_data(report)
    self.assertLen(data["points"], 40)
    self.assertLen(data["centroids"], 3)
    self.assertEqual(data["nodeIdxs"], self.analysis.projection.index.tolist())
    self.assertEqual(
        [coloring["name"] for coloring in data["features"]],
        ["num", "binary", "cat", "label", "many"],
    )
    self.assertEqual(data["features"][2]["categories"], ["a", "b", "c"])
    # NaN numerical values are null.
    for node_idx, value in zip(data["nodeIdxs"], data["features"][3]["values"]):
      self.assertEqual(value is None, node_idx >= 80)

  def test_html_clusters(self):
    report = self.analysis.html()
    # The features are num, binary, cat, label and many.
    self.assertEqual(
        _feature_orders(report),
        {
            "alphabetical": [1, 2, 3, 4, 0],
            "0": [2, 3, 0, 1, 4],
            "1": [1, 2, 3, 0, 4],
            "2": [2, 0, 1, 4, 3],
        },
    )
    self.assertIn('<option value="2">most separable for cluster 2', report)
    # The plots and the rows of the table are in alphabetical order.
    for element in ["div", "tbody"]:
      self.assertEqual(
          re.findall(rf'<{element}[^>]* data-feature="(\d)"', report),
          ["1", "2", "3", "4", "0"],
      )
    # A numerical feature shows its quartiles over all the nodes, then in each
    # cluster.
    self.assertIn(
        '<tr><td>num (numerical)</td><td>0<span class="dgf-median">1</span>2'
        '</td><td>0<span class="dgf-median">0</span>0</td>',
        report,
    )
    self.assertIn('<div class="dgf-plot-title">cat (categorical)</div>', report)
    # The table of the clusters.
    self.assertIn("<td>50</td><td>50.0%</td></tr>", report)
    self.assertIn("<td>20</td><td>20.0%</td></tr>", report)
    # A categorical feature shows its most frequent categories.
    self.assertIn(
        "<tr><td>binary (categorical)</td><td>0: 70.0%, 1: 30.0%</td>"
        "<td>0: 100.0%</td>"
        "<td>1: 100.0%</td><td>0: 100.0%</td></tr>",
        report,
    )
    # Cluster 2 has no label.
    self.assertIn(
        '<tr><td>label (numerical)</td><td>0<span class="dgf-median">0</span>1'
        "</td>",
        report,
    )
    self.assertIn("<td>—</td></tr></tbody>", report)

  def test_html_report_keeps_large_values(self):
    analysis = _analyze_extra_feature(2010 + np.arange(100) % 10, None)
    data = _projection_data(analysis.html())
    extra = data["features"][-1]
    self.assertEqual(extra["name"], "extra")
    self.assertEqual(
        extra["values"], (2010 + analysis.projection.index % 10).tolist()
    )

  def test_html_report_escapes_names(self):
    nodes = _make_nodes()
    name = '<b>&"x'
    nodes.nodeset.features[name] = np.array(
        [b"</script>", b"<!--<script>", b"a"]
    )[_GROUPS]
    report = _analyze(
        nodes,
        schema_lib.NodeSchema(
            features={
                name: _feature_schema(
                    schema_lib.FeatureFormat.BYTES,
                    schema_lib.FeatureSemantic.CATEGORICAL,
                )
            }
        ),
        num_projected_nodes=40,
    ).html()
    self.assertNotIn("<b>&", report)
    self.assertNotIn("<!--<script>", report)
    # The only script elements are the ones of the report.
    self.assertEqual(report.count("</script>"), 3)
    self.assertEqual(
        _projection_data(report)["features"][-1]["categories"],
        ["<!--<script>", "</script>", "a"],
    )

  def test_html_golden(self):
    index = pd.Index([0, 1, "all"], name="cluster")
    analysis = embedding_analysis.EmbeddingAnalysis(
        target_nodeset="nodes",
        node_idxs=np.arange(4),
        cluster_idxs=np.array([0, 0, 1, 0]),
        centroids=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        projection=pd.DataFrame(
            {"x": [0.0, 1.0, 4.0], "y": [0.0, 2.0, 1.0], "cluster": [0, 0, 1]},
            index=pd.Index([0, 1, 2], name="node_idx"),
        ),
        centroid_projection=np.array([[0.5, 1.0], [4.0, 1.5]]),
        features={
            "age": embedding_analysis.FeatureAnalysis(
                name="age",
                semantic=schema_lib.FeatureSemantic.NUMERICAL,
                used_by_model=True,
                distribution=pd.DataFrame(
                    {
                        "count": [3.0, 1.0, 4.0],
                        "mean": [20.0, 60.0, 30.0],
                        "std": [10.0, np.nan, 21.6],
                        "min": [10.0, 60.0, 10.0],
                        "5%": [11.0, 60.0, 11.5],
                        "25%": [15.0, 60.0, 17.5],
                        "50%": [20.0, 60.0, 25.0],
                        "75%": [25.0, 60.0, 37.5],
                        "95%": [29.0, 60.0, 55.5],
                        "max": [30.0, 60.0, 60.0],
                    },
                    index=index,
                ),
                separability=pd.Series([1.0, 1.0], index=index[:-1]),
                projected_values=np.array([10.0, 20.0, 60.0]),
            ),
            "label": embedding_analysis.FeatureAnalysis(
                name="label",
                semantic=schema_lib.FeatureSemantic.CATEGORICAL,
                used_by_model=False,
                distribution=pd.DataFrame(
                    {"no": [1.0, 0.0, 0.75], "yes": [0.0, 1.0, 0.25]},
                    index=index,
                ),
                separability=pd.Series([1.0, 1.0], index=index[:-1]),
                projected_values=np.array(["no", None, "yes"], dtype=object),
            ),
        },
        ignored_features={"#id": schema_lib.FeatureSemantic.PRIMARY_ID},
        duration_seconds=1.5,
    )
    report = analysis.html()
    # Replace the random component ids to make the output deterministic.
    report = re.sub(
        r"(dgf-embedding-analysis|tabs)[-_][0-9a-f]{8}", r"\1-ID", report
    )
    test_util.assert_golden_string(self, report, "embedding_analysis.html")

  def test_without_analyzed_feature(self):
    nodes = _make_nodes()
    analysis = _analyze(
        _Nodes(
            nodeset=in_memory_graph.InMemoryNodeSet(
                num_nodes=100,
                features={"vector": nodes.nodeset.features["vector"]},
            ),
            schema=schema_lib.NodeSchema(
                features={
                    "vector": schema_lib.FeatureSchema(
                        format=schema_lib.FeatureFormat.FLOAT_32,
                        semantic=schema_lib.FeatureSemantic.EMBEDDING,
                        shape=(3,),
                    )
                }
            ),
            embeddings=nodes.embeddings,
        ),
        None,
        num_projected_nodes=40,
    )
    self.assertEmpty(analysis.features)
    self.assertEqual(analysis.clusters.shape, (4, 0))
    self.assertEqual(analysis.separability.shape, (3, 0))
    self.assertIn("[Cluster 1]", repr(analysis))
    self.assertIn("No feature to analyze", analysis.html())

  def test_constant_embeddings(self):
    analysis = _analyze(
        dataclasses.replace(
            _make_nodes(), embeddings=np.ones((100, 2), dtype=np.float32)
        ),
        None,
        num_projected_nodes=40,
    )
    self.assertTrue(np.isfinite(analysis.projection.to_numpy()).all())
    self.assertEqual(np.bincount(analysis.cluster_idxs).max(), 100)
    report = analysis.html()
    self.assertIn("Visualization", report)
    # All the nodes are in the first cluster: the other clusters are empty.
    self.assertIn(
        "  [Cluster 0] 100 nodes (100.0%)\n"
        "  [Cluster 1] 0 nodes (0.0%)\n"
        "  [Cluster 2] 0 nodes (0.0%)\n"
        ")",
        repr(analysis),
    )
    self.assertIn("</span>2</td><td>0</td><td>0.0%</td></tr>", report)
    self.assertTrue(analysis.separability.isna().all(axis=None))
    num = analysis.features["num"].distribution
    np.testing.assert_array_equal(num["count"], [100, 0, 0, 100])
    self.assertTrue(np.isnan(num.loc[1, "mean"]))
    cat = analysis.features["cat"].distribution
    np.testing.assert_allclose(cat.loc[0], [0.5, 0.3, 0.2])
    self.assertTrue(cat.loc[[1, 2]].isna().all(axis=None))

  def test_ignored_features(self):
    nodes = _make_nodes()
    # DGF has no int8 format, and special features can have no semantic.
    nodes.nodeset.features["small"] = np.zeros(100, dtype=np.int8)
    nodes.nodeset.features["#split"] = np.zeros(100, dtype=np.int64)
    analysis = _analyze(nodes, None, num_projected_nodes=40)
    self.assertEqual(
        list(analysis.ignored_features.items()),
        [
            ("small", schema_lib.FeatureSemantic.UNKNOWN),
            ("#id", schema_lib.FeatureSemantic.PRIMARY_ID),
            ("vector", schema_lib.FeatureSemantic.EMBEDDING),
            ("#split", schema_lib.FeatureSemantic.UNKNOWN),
        ],
    )
    self.assertIn(
        "<td>small (unknown), #id (primary_id), vector (embedding),"
        " #split (unknown)</td>",
        analysis.html(),
    )

  def test_categorical_feature_without_value(self):
    analysis = _analyze_extra_feature(
        np.full(100, np.nan),
        _feature_schema(
            schema_lib.FeatureFormat.FLOAT_64,
            schema_lib.FeatureSemantic.CATEGORICAL,
        ),
    )
    # There is nothing to tell about the feature in the text report.
    self.assertNotIn("extra", repr(analysis))
    extra = analysis.features["extra"]
    self.assertEqual(extra.distribution.shape, (4, 0))
    self.assertTrue(extra.separability.isna().all())
    self.assertEqual(extra.projected_values.tolist(), [None] * 40)
    report = analysis.html()
    self.assertIn(
        "<tr><td>extra (categorical)</td>" + "<td>—</td>" * 4 + "</tr>", report
    )
    coloring = _projection_data(report)["features"][-1]
    self.assertEqual(coloring["categories"], [])
    self.assertEqual(coloring["values"], [-1] * 40)

  def test_natural_key(self):
    names = ["feature_10", "Feature_2", "b", "feature_1", "area_10²"]
    self.assertEqual(
        sorted(names, key=embedding_analysis_report._natural_key),
        ["area_10²", "b", "feature_1", "Feature_2", "feature_10"],
    )

  def test_format_number(self):
    for value, expected in [
        (0.0, "0"),
        (4.0, "4"),
        (-0.5, "-0.5"),
        (0.12345, "0.123"),
        (14.5, "14.5"),
        (120.0, "120"),
        # Half-way values are rounded away from zero.
        (1.125, "1.13"),
        (112.5, "113"),
        (-112.5, "-113"),
        (999.4, "999"),
        # 1000 and above: all the digits before the decimal point.
        (999.6, "1000"),
        (1234.4, "1234"),
        (1234.5, "1235"),
        (-1234.5, "-1235"),
        (1_600_000_123, "1600000123"),
        # Below 0.001: scientific notation.
        (0.001, "0.001"),
        (0.000012345, "1.23e-5"),
        (-0.00001, "-1.00e-5"),
        (np.nan, "NaN"),
        (np.inf, "inf"),
        (-np.inf, "-inf"),
    ]:
      with self.subTest(value=value):
        self.assertEqual(
            embedding_analysis_report._format_number(value), expected
        )

  def test_html_report_keeps_all_digits(self):
    # Integers, e.g., timestamps, are exact.
    analysis = _analyze_extra_feature(1_600_000_123 + 7 * np.arange(100), None)
    self.assertEqual(
        _projection_data(analysis.html())["features"][-1]["values"],
        (1_600_000_123 + 7 * analysis.projection.index).tolist(),
    )
    analysis = _analyze_extra_feature(1e6 + np.arange(100) / 3.0, None)
    self.assertEqual(
        _projection_data(analysis.html())["features"][-1]["values"],
        (1e6 + analysis.projection.index / 3.0).tolist(),
    )
    # A float32 is written with its own digits: 0.1, not 0.10000000149011612.
    analysis = _analyze_extra_feature(
        np.where(_GROUPS == 0, 0.1, 2.5).astype(np.float32), None
    )
    self.assertEqual(
        _projection_data(analysis.html())["features"][-1]["values"],
        np.where(_GROUPS == 0, 0.1, 2.5)[analysis.projection.index].tolist(),
    )

  def test_html_clusters_without_feature(self):
    report = _analysis_without_feature(2).html()
    self.assertIn("<td>1</td><td>50.0%</td></tr>", report)
    self.assertIn("No feature to analyze", report)

  def test_html_more_clusters_than_palette_colors(self):
    report = _analysis_without_feature(13).html()
    palette = _projection_data(report)["palette"]
    self.assertLen(palette, 13)
    self.assertLen(set(palette), 13)
    self.assertEqual(palette[:11], embedding_analysis_report._PALETTE)
    # The table of the clusters has the same colors.
    self.assertEqual(
        re.findall(r'background:(#[0-9a-f]{6})"></span>\d+</td>', report),
        palette,
    )

  def test_palette_color(self):
    colors = [
        embedding_analysis_report._palette_color(idx) for idx in range(100)
    ]
    self.assertEqual(colors[:11], embedding_analysis_report._PALETTE)
    self.assertEqual(colors[11:13], ["#b02dd2", "#2dd27f"])
    self.assertLen(set(colors), 100)

  def test_json_numbers(self):
    json_numbers = embedding_analysis_report._json_numbers
    self.assertEqual(
        json.dumps(json_numbers(np.array([1, 2**40, -3]))),
        "[1, 1099511627776, -3]",
    )
    self.assertEqual(
        json.dumps(json_numbers(np.array([True, False]))), "[1, 0]"
    )
    self.assertEqual(
        json_numbers(np.array([0.1, np.nan, 1e6 + 1 / 3])),
        [0.1, None, 1e6 + 1 / 3],
    )
    self.assertEqual(
        json_numbers(np.array([0.1, 2.5], dtype=np.float32)), [0.1, 2.5]
    )
    with self.assertRaisesRegex(ValueError, "Unsupported type of numerical"):
      json_numbers(np.array([b"a"]))

  def test_feature_title(self):
    self.assertEqual(
        embedding_analysis_report._feature_title(
            "f", schema_lib.FeatureSemantic.PRIMARY_ID
        ),
        "f (primary_id)",
    )

  def test_most_separable(self):
    # The features are num, binary, cat, label and many. For cluster 2, their
    # separability is 1, 0.375, 1, NaN and 0.25.
    features = list(self.analysis.features.values())
    self.assertEqual(
        embedding_analysis_report._most_separable(features, range(5), 2),
        [0, 2, 1, 4, 3],
    )
    self.assertEqual(
        embedding_analysis_report._most_separable(features, [3, 2, 0, 4], 2),
        [2, 0, 4, 3],
    )

  def test_plot_range(self):
    plot_range = embedding_analysis_report._plot_range
    expected = embedding_analysis_report._PlotRange
    self.assertEqual(
        plot_range(1.0, 3.0, 0.0, 9.0), expected(low=1.0, high=3.0)
    )
    # Most of the values are equal.
    self.assertEqual(
        plot_range(2.0, 2.0, 0.0, 9.0), expected(low=0.0, high=9.0)
    )
    # All the values are equal.
    self.assertEqual(
        plot_range(2.0, 2.0, 2.0, 2.0), expected(low=2.0, high=3.0)
    )

  def test_plot_rows(self):
    distribution = self.analysis.features["binary"].distribution
    rows = embedding_analysis_report._plot_rows(distribution)
    self.assertEqual(
        [f"{row.name}|{row.label}|{row.color}" for row in rows],
        [
            "All nodes|all|#9aa0a6",
            "Cluster 0|0|#1f77b4",
            "Cluster 1|1|#ff7f0e",
            "Cluster 2|2|#2ca02c",
        ],
    )
    self.assertEqual(
        [row.distribution["1"] for row in rows], [0.3, 0.0, 1.0, 0.0]
    )

  def test_category_colors(self):
    category_colors = embedding_analysis_report._category_colors
    self.assertEqual(category_colors(0), [])
    self.assertEqual(category_colors(1), ["#3c4043"])
    self.assertEqual(category_colors(2), ["#3c4043", "#d5d8dc"])
    colors = category_colors(5)
    self.assertLen(set(colors), 5)
    self.assertEqual([colors[0], colors[-1]], ["#3c4043", "#d5d8dc"])

  def test_html_cluster_sizes(self):
    self.assertEqual(
        embedding_analysis_report._html_cluster_sizes(
            _analysis_without_feature(2)
        ),
        '<table class="dgf-matrix"><thead><tr><th>Cluster</th><th>Nodes</th>\n'
        "<th>Percentage</th></tr></thead><tbody>"
        '<tr><td><span class="dgf-swatch" style="background:#1f77b4"></span>0'
        "</td><td>1</td><td>50.0%</td></tr>"
        '<tr><td><span class="dgf-swatch" style="background:#ff7f0e"></span>1'
        "</td><td>1</td><td>50.0%</td></tr></tbody></table>",
    )

  def test_html_setup_without_feature(self):
    setup = embedding_analysis_report._html_setup(_analysis_without_feature(2))
    self.assertIn(
        "<td><b>Features not used by the model</b></td><td>None</td>", setup
    )
    self.assertIn("<td><b>Ignored features</b></td><td>None</td>", setup)

  def test_projection_data(self):
    data = embedding_analysis_report._projection_data(self.analysis)
    groups = _GROUPS[self.analysis.projection.index]
    # 3 clusters, and at most 3 categories in a feature.
    self.assertEqual(data["palette"], ["#1f77b4", "#ff7f0e", "#2ca02c"])
    self.assertEqual(
        data["cluster"],
        {
            "name": "cluster",
            "type": "CATEGORICAL",
            "categories": ["0", "1", "2"],
            "values": groups.tolist(),
        },
    )
    # The feature num is 0, 2 or 4.
    self.assertEqual(
        data["features"][0],
        {
            "name": "num",
            "type": "NUMERICAL",
            "low": 0.0,
            "high": 4.0,
            "values": (2.0 * groups).tolist(),
        },
    )
    # The feature binary is 1 in group 1.
    self.assertEqual(
        data["features"][1],
        {
            "name": "binary",
            "type": "CATEGORICAL",
            "categories": ["0", "1"],
            "values": (groups == 1).astype(int).tolist(),
        },
    )
    # The projection fills the unit square in its largest dimension.
    points = np.array(data["points"] + data["centroids"])
    self.assertEqual(points.shape, (43, 2))
    self.assertEqual(points.min(), 0.0)
    self.assertEqual(points.max(), 1.0)

  def test_numerical_feature_without_value(self):
    analysis = _analyze_extra_feature(np.full(100, np.nan), None)
    extra = analysis.features["extra"]
    self.assertEqual(extra.semantic, schema_lib.FeatureSemantic.NUMERICAL)
    self.assertTrue(extra.separability.isna().all())
    np.testing.assert_array_equal(extra.distribution["count"], [0, 0, 0, 0])
    self.assertNotIn("extra", repr(analysis))
    report = analysis.html()
    self.assertIn(
        '<div class="dgf-plot-title">extra (numerical)</div>'
        '<p class="dgf-note">No value.</p></div>',
        report,
    )
    self.assertIn(
        "<tr><td>extra (numerical)</td>" + "<td>—</td>" * 4 + "</tr>", report
    )
    self.assertEqual(
        _projection_data(report)["features"][-1],
        {
            "name": "extra",
            "type": "NUMERICAL",
            "low": 0.0,
            "high": 1.0,
            "values": [None] * 40,
        },
    )

  def test_cluster_num_nodes(self):
    # The last cluster has no node.
    analysis = dataclasses.replace(
        _analysis_without_feature(3), cluster_idxs=np.array([0, 1, 0])
    )
    np.testing.assert_array_equal(
        embedding_analysis_report._cluster_num_nodes(analysis), [2, 1, 0]
    )

  def test_text_feature(self):
    text_feature = embedding_analysis_report._text_feature
    features = self.analysis.features
    self.assertEqual(text_feature(features["num"], 2), "num: 4 (all: 1.4)")
    self.assertEqual(
        text_feature(features["cat"], 2), "cat=c: 100.0% (all: 20.0%)"
    )
    self.assertEqual(
        text_feature(features["binary"], 0), "binary=1: 0.0% (all: 30.0%)"
    )

  def test_html_visualization(self):
    visualization = embedding_analysis_report._html_visualization(
        self.analysis, "ID"
    )
    self.assertIn(
        '<p class="dgf-title">UMAP projection of the embeddings from\n2 to 2'
        " dimensions</p>",
        visualization,
    )
    self.assertIn(
        '<option value="cluster">cluster</option>\n'
        '<option value="0">num (numerical)</option>'
        '<option value="1">binary (categorical)</option>',
        visualization,
    )
    self.assertIn('document.getElementById("ID")', visualization)
    self.assertEqual(
        _projection_data(visualization),
        embedding_analysis_report._projection_data(self.analysis),
    )

  def test_swatch(self):
    self.assertEqual(
        embedding_analysis_report._swatch("#123456"),
        '<span class="dgf-swatch" style="background:#123456"></span>',
    )

  def test_svg_row_label(self):
    self.assertEqual(
        embedding_analysis_report._svg_row_label(1, "0", "#123456"),
        '<circle cx="5" cy="27.0" r="4" fill="#123456"/>'
        '<text x="13" y="31.0">0</text>',
    )

  def test_svg_box_plot(self):
    plot = embedding_analysis_report._svg_box_plot(
        pd.DataFrame(
            {
                "count": [2.0, 2.0, 4.0],
                "min": [10.0, 60.0, 10.0],
                "5%": [10.0, 60.0, 10.0],
                "25%": [20.0, 70.0, 30.0],
                "50%": [30.0, 80.0, 55.0],
                "75%": [40.0, 90.0, 85.0],
                "95%": [50.0, 110.0, 110.0],
                "max": [50.0, 110.0, 110.0],
            },
            index=pd.Index([0, 1, "all"], name="cluster"),
        )
    )
    # 3 rows of 18 pixels, and the axis.
    self.assertStartsWith(plot, '<svg width="340" height="72">')
    # The axis covers the 300 pixels after the labels, from 10 to 110.
    self.assertEqual(
        re.findall(r'<text x="([\d.]+)" y="68" text-anchor="\w+">(\d+)<', plot),
        [("34.0", "10"), ("184.0", "60"), ("334.0", "110")],
    )
    # The second row is cluster 0: whiskers from 10 to 50, box from 20 to 40,
    # median at 30.
    self.assertIn(
        "<g><title>Cluster 0: 5% 10, 25% 20, 50% 30, 75% 40, 95% 50</title>"
        '<line x1="34.0" x2="154.0" y1="27.0" y2="27.0" stroke="#5f6368"/>'
        '<rect x="64.0" y="21.0" width="60.0" height="12" fill="#1f77b4"'
        ' stroke="#5f6368"/>'
        '<line x1="94.0" x2="94.0" y1="21.0" y2="33.0" stroke="#202124"'
        ' stroke-width="2"/></g>',
        plot,
    )
    self.assertEqual(plot.count("<g>"), 3)

  def test_html_table_row(self):
    html_table_row = embedding_analysis_report._html_table_row
    # The quartiles over all the nodes, then in each cluster.
    self.assertEqual(
        html_table_row(self.analysis.features["num"]),
        "<tr><td>num (numerical)</td>"
        '<td>0<span class="dgf-median">1</span>2</td>'
        '<td>0<span class="dgf-median">0</span>0</td>'
        '<td>2<span class="dgf-median">2</span>2</td>'
        '<td>4<span class="dgf-median">4</span>4</td></tr>',
    )
    # The most frequent categories.
    self.assertEqual(
        html_table_row(self.analysis.features["binary"]),
        "<tr><td>binary (categorical)</td><td>0: 70.0%, 1: 30.0%</td>"
        "<td>0: 100.0%</td><td>1: 100.0%</td><td>0: 100.0%</td></tr>",
    )

  def test_html_clusters_tab(self):
    clusters = embedding_analysis_report._html_clusters(self.analysis, "ID")
    self.assertIn('document.getElementById("ID")', clusters)
    self.assertIn(
        '<select class="dgf-clusters-order">'
        '<option value="alphabetical">alphabetical</option>'
        '<option value="0">most separable for cluster 0</option>',
        clusters,
    )
    self.assertIn(
        embedding_analysis_report._html_cluster_sizes(self.analysis), clusters
    )
    # One plot and one row of the table for each feature.
    self.assertEqual(clusters.count('<div class="dgf-plot" data-feature='), 5)
    self.assertEqual(clusters.count("<tbody data-feature="), 5)
    self.assertEqual(_feature_orders(clusters)["2"], [2, 0, 1, 4, 3])
    analysis = _analysis_without_feature(2)
    self.assertEqual(
        embedding_analysis_report._html_clusters(analysis, "ID"),
        embedding_analysis_report._html_cluster_sizes(analysis)
        + '\n<p class="dgf-note">No feature to analyze.</p>',
    )

  def test_html_table(self):
    self.assertEqual(
        embedding_analysis_report._html_table([("a<", "b&"), ("c", "d")]),
        '<table class="dgf-table"><tbody>\n'
        "<tr><td><b>a&lt;</b></td><td>b&amp;</td></tr>\n"
        "<tr><td><b>c</b></td><td>d</td></tr>\n"
        "</tbody></table>",
    )


if __name__ == "__main__":
  absltest.main()

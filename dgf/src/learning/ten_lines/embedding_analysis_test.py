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

"""Tests for the analysis of node embeddings."""

import dataclasses
import time
from unittest import mock

from absl.testing import absltest
from dgf.src.data import in_memory_graph
from dgf.src.data import schema as schema_lib
from dgf.src.learning.ten_lines import embedding_analysis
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


class EmbeddingAnalysisTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.analysis = _analyze(_make_nodes(), None, num_projected_nodes=40)

  def test_clusters(self):
    np.testing.assert_array_equal(self.analysis.node_idxs, np.arange(100))
    # Clusters are sorted by decreasing size.
    np.testing.assert_array_equal(self.analysis.cluster_idxs, _GROUPS)
    np.testing.assert_allclose(
        self.analysis.centroids, [[0, 0], [10, 0], [0, 10]], atol=0.1
    )
    clusters = self.analysis.clusters
    self.assertEqual(
        list(clusters.columns),
        ["num", "binary=1", "cat=a", "cat=b", "cat=c", "label", "many"],
    )
    self.assertEqual(list(clusters.index), [0, 1, 2, "all"])
    np.testing.assert_allclose(clusters["num"], [0.0, 2.0, 4.0, 1.4])
    np.testing.assert_allclose(clusters["binary=1"], [0.0, 1.0, 0.0, 0.3])
    np.testing.assert_allclose(clusters["cat=c"], [0.0, 0.0, 1.0, 0.2])
    # NaN values are ignored.
    np.testing.assert_allclose(clusters["label"][:2], [0.0, 1.0])
    self.assertTrue(np.isnan(clusters["label"][2]))
    self.assertAlmostEqual(clusters["label"]["all"], 30 / 80)

  def test_features(self):
    self.assertEqual(
        [
            (feature.name, feature.semantic.value, feature.used_by_model)
            for feature in self.analysis.features.values()
        ],
        [
            ("num", "NUMERICAL", True),
            ("binary", "CATEGORICAL", True),
            ("cat", "CATEGORICAL", True),
            ("label", "NUMERICAL", False),
            ("many", "NUMERICAL", False),
        ],
    )
    self.assertEqual(
        self.analysis.ignored_features,
        {
            "#id": schema_lib.FeatureSemantic.PRIMARY_ID,
            "vector": schema_lib.FeatureSemantic.EMBEDDING,
        },
    )
    num = self.analysis.features["num"].distribution
    self.assertEqual(
        " ".join(num.columns), "count mean std min 5% 25% 50% 75% 95% max"
    )
    self.assertEqual(
        list(num.columns[4:9]), list(embedding_analysis.PERCENTILES)
    )
    self.assertEqual(num.loc["all", "count"], 100)
    self.assertEqual(num.loc[2, "50%"], 4.0)
    binary = self.analysis.features["binary"].distribution
    self.assertEqual(list(binary.columns), ["0", "1"])
    np.testing.assert_allclose(binary["0"], [1.0, 0.0, 1.0, 0.7])

  def test_unknown_semantic_in_graph_schema_is_inferred(self):
    analysis = _analyze_extra_feature(
        _GROUPS == 2,
        _feature_schema(
            schema_lib.FeatureFormat.BOOL, schema_lib.FeatureSemantic.UNKNOWN
        ),
    )
    extra = analysis.features["extra"]
    self.assertEqual(extra.semantic, schema_lib.FeatureSemantic.CATEGORICAL)
    self.assertEqual(list(extra.distribution.columns), ["False", "True"])

  def test_timestamp_is_analyzed_as_numerical(self):
    analysis = _analyze_extra_feature(
        1_600_000_000 + _GROUPS.astype(np.int64),
        _feature_schema(
            schema_lib.FeatureFormat.INTEGER_64,
            schema_lib.FeatureSemantic.TIMESTAMP,
        ),
    )
    extra = analysis.features["extra"]
    self.assertEqual(extra.semantic, schema_lib.FeatureSemantic.NUMERICAL)
    np.testing.assert_allclose(
        analysis.clusters["extra"][:3], 1_600_000_000 + np.arange(3)
    )

  def test_single_column_feature_is_analyzed(self):
    analysis = _analyze_extra_feature(_GROUPS.astype(np.float32)[:, None], None)
    np.testing.assert_allclose(analysis.clusters["extra"][:3], [0.0, 1.0, 2.0])

  def test_feature_of_schema_missing_in_graph(self):
    nodes = _make_nodes()
    del nodes.nodeset.features["num"]
    with self.assertRaisesRegex(ValueError, "'num' of the schema of nodeset"):
      _analyze(nodes, None, num_projected_nodes=40)

  def test_projection(self):
    projection = self.analysis.projection
    self.assertEqual(list(projection.columns), ["x", "y", "cluster"])
    self.assertLen(projection, 40)
    self.assertLen(np.unique(projection.index), 40)
    np.testing.assert_array_equal(
        projection["cluster"], self.analysis.cluster_idxs[projection.index]
    )
    self.assertEqual(self.analysis.centroid_projection.shape, (3, 2))
    np.testing.assert_array_equal(
        self.analysis.features["num"].projected_values,
        2.0 * _GROUPS[projection.index],
    )
    # Each centroid is projected inside of its cluster.
    for cluster_idx, centroid in enumerate(self.analysis.centroid_projection):
      distances = np.linalg.norm(
          projection[["x", "y"]].to_numpy() - centroid, axis=1
      )
      self.assertEqual(
          projection["cluster"].iloc[distances.argmin()], cluster_idx
      )

  def test_same_seed_gives_same_analysis(self):
    other = _analyze(_make_nodes(), None, num_projected_nodes=40)
    np.testing.assert_array_equal(
        other.cluster_idxs, self.analysis.cluster_idxs
    )
    pd.testing.assert_frame_equal(other.projection, self.analysis.projection)

  def test_subset_of_nodes(self):
    nodes = _make_nodes()
    # Only the nodes with an even index are analyzed, e.g., for lack of time.
    node_idxs = np.arange(0, 100, 2)
    analysis = _analyze_nodes(
        dataclasses.replace(nodes, embeddings=nodes.embeddings[node_idxs]),
        node_idxs,
        None,
        num_clusters=3,
        num_projected_nodes=20,
    )
    np.testing.assert_array_equal(analysis.node_idxs, node_idxs)
    np.testing.assert_array_equal(analysis.cluster_idxs, _GROUPS[node_idxs])
    self.assertEqual(
        analysis.features["num"].distribution.loc["all", "count"], 50
    )
    np.testing.assert_allclose(analysis.clusters["num"][:3], [0.0, 2.0, 4.0])
    # The projection is indexed by the indices of the nodes in the nodeset.
    self.assertLen(analysis.projection, 20)
    self.assertTrue(np.isin(analysis.projection.index, node_idxs).all())
    np.testing.assert_array_equal(
        analysis.projection["cluster"], _GROUPS[analysis.projection.index]
    )
    np.testing.assert_array_equal(
        analysis.features["num"].projected_values,
        2.0 * _GROUPS[analysis.projection.index],
    )

  def test_separability(self):
    separability = self.analysis.separability
    self.assertEqual(list(separability.index), [0, 1, 2])
    self.assertEqual(
        list(separability.columns), ["num", "binary", "cat", "label", "many"]
    )
    # The values of cluster 1 are between the values of the other clusters:
    # the best threshold leaves 50 of the 70 other nodes on the other side.
    np.testing.assert_allclose(separability["num"], [1.0, 50 / 70, 1.0])
    np.testing.assert_allclose(separability["binary"], [0.6, 1.0, 0.375])
    np.testing.assert_allclose(separability["cat"], [1.0, 1.0, 1.0])
    # Cluster 2 has no label.
    np.testing.assert_allclose(separability["label"], [1.0, 1.0, np.nan])
    np.testing.assert_allclose(
        separability["many"], [0.0, 10 / 30 - 10 / 70, 0.25], atol=1e-9
    )

  def test_invalid_arguments(self):
    nodes = _make_nodes()
    with self.assertRaisesRegex(ValueError, "num_clusters must be between"):
      _analyze(
          dataclasses.replace(nodes, embeddings=nodes.embeddings[:2]),
          None,
          num_projected_nodes=40,
      )
    with self.assertRaisesRegex(
        ValueError, r"num_clusters must be between 1 and .* Got 0\."
    ):
      _analyze_nodes(
          nodes,
          np.arange(100),
          None,
          num_clusters=0,
          num_projected_nodes=40,
      )
    with self.assertRaisesRegex(
        ValueError, r"num_projected_nodes must be positive\. Got 0\."
    ):
      _analyze(nodes, None, num_projected_nodes=0)
    nodes.embeddings[3, 1] = np.nan
    with self.assertRaisesRegex(ValueError, "contain NaN or infinite values"):
      _analyze(nodes, None, num_projected_nodes=40)

  def test_centroids_computed_on_subset_of_nodes(self):
    with mock.patch.object(embedding_analysis, "_MAX_NUM_KMEANS_NODES", 30):
      analysis = _analyze(_make_nodes(), None, num_projected_nodes=40)
    np.testing.assert_array_equal(analysis.cluster_idxs, _GROUPS)
    np.testing.assert_allclose(
        analysis.centroids, [[0, 0], [10, 0], [0, 10]], atol=0.1
    )
    # The centroids are the centers of 30 nodes, not of all the nodes.
    self.assertFalse(
        np.array_equal(analysis.centroids, self.analysis.centroids)
    )

  def test_feature_schemas(self):
    # 10 different sentences are detected as text.
    sentences = [b"sentence number %d" % idx for idx in range(10)]
    schemas = embedding_analysis._feature_schemas(
        "nodes",
        in_memory_graph.InMemoryNodeSet(
            num_nodes=10,
            features={
                "model": np.arange(10, dtype=np.int64),
                "graph": np.arange(10, dtype=np.float32),
                "flag": np.arange(10) < 5,
                "unicode": np.array(["a", "b"] * 5),
                "sentence": np.array(sentences),
                "small": np.arange(10, dtype=np.int8),
            },
        ),
        model_nodeset_schema=schema_lib.NodeSchema(
            features={
                "model": _feature_schema(
                    schema_lib.FeatureFormat.INTEGER_64,
                    schema_lib.FeatureSemantic.CATEGORICAL,
                )
            }
        ),
        graph_nodeset_schema=schema_lib.NodeSchema(
            features={
                # The schema of the model has the priority.
                "model": _feature_schema(
                    schema_lib.FeatureFormat.INTEGER_64,
                    schema_lib.FeatureSemantic.NUMERICAL,
                ),
                "graph": _feature_schema(
                    schema_lib.FeatureFormat.FLOAT_32,
                    schema_lib.FeatureSemantic.TIMESTAMP,
                ),
            }
        ),
    )
    # The feature small has no schema: DGF has no int8 format.
    self.assertEqual(
        {
            feature_name: f"{schema.format.value} {schema.semantic.value}"
            for feature_name, schema in schemas.items()
        },
        {
            "model": "INTEGER_64 CATEGORICAL",
            "graph": "FLOAT_32 TIMESTAMP",
            "flag": "BOOL CATEGORICAL",
            "unicode": "BYTES CATEGORICAL",
            "sentence": "BYTES TEXT",
        },
    )

  def test_numerical_separability(self):
    cluster_idxs = np.array([0, 0, 1, 1, 2])
    # After the value 1, the cumulative distributions are 0.5 for cluster 0 and
    # 0 for the other nodes. After the value 2, they are 1 and 0.5.
    separability = embedding_analysis._numerical_separability(
        np.array([1.0, 2.0, 2.0, 3.0, np.nan]), cluster_idxs, num_clusters=3
    )
    self.assertEqual(list(separability.index), [0, 1, 2])
    np.testing.assert_allclose(separability, [0.5, 0.5, np.nan])
    # Cluster 0 has all the values: there is nothing to compare it with.
    np.testing.assert_array_equal(
        embedding_analysis._numerical_separability(
            np.array([1.0, 2.0, np.nan, np.nan, np.nan]),
            cluster_idxs,
            num_clusters=3,
        ),
        [np.nan, np.nan, np.nan],
    )
    np.testing.assert_array_equal(
        embedding_analysis._numerical_separability(
            np.full(5, np.nan), cluster_idxs, num_clusters=3
        ),
        [np.nan, np.nan, np.nan],
    )

  def test_analyze_numerical_feature(self):
    feature = embedding_analysis._analyze_numerical_feature(
        "f",
        np.array([1, 2, 3, 5]),
        used_by_model=False,
        cluster_idxs=np.array([0, 0, 1, 1]),
        num_clusters=2,
        projected_idxs=np.array([3, 0]),
    )
    self.assertEqual(feature.name, "f")
    self.assertEqual(feature.semantic, schema_lib.FeatureSemantic.NUMERICAL)
    self.assertFalse(feature.used_by_model)
    np.testing.assert_allclose(feature.distribution["mean"], [1.5, 4.0, 2.75])
    np.testing.assert_allclose(feature.distribution["50%"], [1.5, 4.0, 2.5])
    np.testing.assert_allclose(feature.separability, [1.0, 1.0])
    np.testing.assert_array_equal(feature.projected_values, [5, 1])

  def test_analyze_categorical_feature(self):
    # Category 11 has 3 nodes and the 11 other categories have 2 nodes.
    feature = embedding_analysis._analyze_categorical_feature(
        "f",
        np.array([*range(12), *range(12), 11]),
        used_by_model=True,
        cluster_idxs=np.repeat([0, 1], [12, 13]),
        num_clusters=2,
        projected_idxs=np.array([0, 9, 11, 24]),
    )
    self.assertEqual(feature.semantic, schema_lib.FeatureSemantic.CATEGORICAL)
    # The 10 most frequent categories are kept: with the same frequency, the
    # first categories.
    self.assertEqual(
        list(feature.distribution.columns),
        ["0", "1", "2", "3", "4", "5", "6", "7", "8", "11", "(other)"],
    )
    np.testing.assert_allclose(
        feature.distribution.loc["all"], [2 / 25] * 9 + [3 / 25, 4 / 25]
    )
    np.testing.assert_allclose(
        feature.distribution.loc[1], [1 / 13] * 9 + [2 / 13, 2 / 13]
    )
    # Half of the sum of the differences between the fractions in the 2
    # clusters: 9 times 1/12 - 1/13, then 2/13 - 1/12 and 2/12 - 2/13.
    np.testing.assert_allclose(feature.separability, [11 / 156, 11 / 156])
    self.assertEqual(
        feature.projected_values.tolist(), ["0", "(other)", "11", "11"]
    )

  def test_analyze_categorical_feature_group_name_is_distinct(self):
    # 12 categories, among which a category has the name of the group.
    feature = embedding_analysis._analyze_categorical_feature(
        "f",
        np.array([b"(other)"] * 2 + [b"%d" % idx for idx in range(11)]),
        used_by_model=True,
        cluster_idxs=np.zeros(13, dtype=np.int64),
        num_clusters=1,
        projected_idxs=np.array([0, 12]),
    )
    # The categories are sorted like texts: 10 is before 2.
    self.assertEqual(
        list(feature.distribution.columns),
        ["(other)", "0", "1", "10", "2", "3", "4", "5", "6", "7", "(other)'"],
    )
    self.assertEqual(feature.projected_values.tolist(), ["(other)", "10"])

  def test_analyze_categorical_feature_without_value(self):
    feature = embedding_analysis._analyze_categorical_feature(
        "f",
        np.full(4, np.nan),
        used_by_model=True,
        cluster_idxs=np.array([0, 0, 1, 1]),
        num_clusters=2,
        projected_idxs=np.array([1, 2]),
    )
    self.assertEqual(feature.distribution.shape, (3, 0))
    np.testing.assert_array_equal(feature.separability, [np.nan, np.nan])
    self.assertEqual(feature.projected_values.tolist(), [None, None])

  def test_analyze_feature(self):
    feature_value = np.array([1, 2, 1, 2])
    for semantic in [
        schema_lib.FeatureSemantic.NUMERICAL,
        schema_lib.FeatureSemantic.TIMESTAMP,
        schema_lib.FeatureSemantic.TIMEDELTA,
    ]:
      with self.subTest(semantic=semantic):
        feature = _analyze_feature("f", semantic, feature_value)
        assert feature is not None
        self.assertEqual(feature.semantic, schema_lib.FeatureSemantic.NUMERICAL)
        self.assertEqual(feature.distribution.loc["all", "mean"], 1.5)
        np.testing.assert_array_equal(feature.projected_values, [1, 2])
    feature = _analyze_feature(
        "f", schema_lib.FeatureSemantic.CATEGORICAL, feature_value
    )
    assert feature is not None
    self.assertEqual(feature.semantic, schema_lib.FeatureSemantic.CATEGORICAL)
    self.assertEqual(list(feature.distribution.columns), ["1", "2"])
    self.assertEqual(feature.projected_values.tolist(), ["1", "2"])
    for semantic in [
        schema_lib.FeatureSemantic.EMBEDDING,
        schema_lib.FeatureSemantic.TIMESERIES,
        schema_lib.FeatureSemantic.PRIMARY_ID,
        schema_lib.FeatureSemantic.MASK,
        schema_lib.FeatureSemantic.TEXT,
    ]:
      with self.subTest(semantic=semantic):
        self.assertIsNone(_analyze_feature("f", semantic, feature_value))
    with self.assertRaisesRegex(
        ValueError, "Unsupported semantic of feature 'f'"
    ):
      _analyze_feature("f", schema_lib.FeatureSemantic.UNKNOWN, feature_value)

  def test_analyze_feature_shapes_and_special_features(self):
    numerical = schema_lib.FeatureSemantic.NUMERICAL
    feature_value = np.array([1, 2, 1, 2])
    # A single value per node, stored with shape [N, 1].
    feature = _analyze_feature("f", numerical, feature_value[:, None])
    assert feature is not None
    np.testing.assert_array_equal(feature.projected_values, [1, 2])
    self.assertIsNone(_analyze_feature("f", numerical, np.zeros((4, 2))))
    self.assertIsNone(_analyze_feature("#f", numerical, feature_value))

  def test_category_name(self):
    for category, expected in [
        (np.bytes_(b"a"), "a"),
        (np.bytes_(b""), "(empty)"),
        (np.bytes_(b"\xff"), "\ufffd"),
        (np.str_("a"), "a"),
        (np.str_(""), "(empty)"),
        (np.float64(2.0), "2"),
        (np.float32(2.5), "2.5"),
        (np.int64(3), "3"),
        (np.bool_(True), "True"),
    ]:
      with self.subTest(category=category):
        self.assertEqual(embedding_analysis._category_name(category), expected)
    with self.assertRaisesRegex(ValueError, "Unsupported category type"):
      embedding_analysis._category_name(np.datetime64("2020-01-01"))

  def test_cluster_index(self):
    index = embedding_analysis._cluster_index(2)
    self.assertEqual(list(index), [0, 1, "all"])
    self.assertEqual(index.name, "cluster")

  def test_numerical_distribution(self):
    distribution = embedding_analysis._numerical_distribution(
        np.array([1.0, 3.0, 10.0, np.nan]),
        cluster_idxs=np.array([0, 0, 1, 1]),
        num_clusters=2,
    )
    self.assertEqual(list(distribution.index), [0, 1, "all"])
    self.assertEqual(
        " ".join(distribution.columns),
        "count mean std min 5% 25% 50% 75% 95% max",
    )
    # NaN values are ignored.
    np.testing.assert_array_equal(distribution["count"], [2, 1, 3])
    np.testing.assert_allclose(distribution["mean"], [2.0, 10.0, 14 / 3])
    np.testing.assert_allclose(distribution["25%"], [1.5, 10.0, 2.0])
    np.testing.assert_allclose(distribution["50%"], [2.0, 10.0, 3.0])
    np.testing.assert_allclose(distribution["max"], [3.0, 10.0, 10.0])

  def test_distinct_names(self):
    self.assertEqual(
        embedding_analysis._distinct_names(["a", "b", "a", "a'"]),
        ["a", "b", "a'", "a''"],
    )

  def test_fractions(self):
    np.testing.assert_array_equal(
        embedding_analysis._fractions(np.array([[1, 3], [0, 0]])),
        [[0.25, 0.75], [np.nan, np.nan]],
    )


if __name__ == "__main__":
  absltest.main()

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

"""Tests for table_2_graph."""

from typing import Any
from absl.testing import absltest
from dgf.src.data import schema as schema_lib
from dgf.src.transform import table_2_graph as table_2_graph_lib
import numpy as np
import pandas as pd


class Table2GraphTest(absltest.TestCase):

  def test_dict_input(self):
    table = {
        "feature_a": np.array([1, 2, 3]),
        "feature_b": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    }
    graph, schema = table_2_graph_lib.table2graph(
        table, nodeset_name="my_nodes"
    )

    # Assert Graph
    self.assertIn("my_nodes", graph.node_sets)
    self.assertEqual(graph.node_sets["my_nodes"].num_nodes, 3)
    self.assertEmpty(graph.edge_sets)

    np.testing.assert_array_equal(
        graph.node_sets["my_nodes"].features["feature_a"], table["feature_a"]
    )
    np.testing.assert_array_equal(
        graph.node_sets["my_nodes"].features["feature_b"], table["feature_b"]
    )

    # Assert Schema
    self.assertIn("my_nodes", schema.node_sets)
    self.assertEmpty(schema.edge_sets)

    nodeset_schema = schema.node_sets["my_nodes"]
    self.assertIn("feature_a", nodeset_schema.features)
    self.assertIn("feature_b", nodeset_schema.features)

    self.assertEqual(
        nodeset_schema.features["feature_a"].format,
        schema_lib.FeatureFormat.INTEGER_64,
    )
    self.assertEqual(nodeset_schema.features["feature_a"].shape, ())
    self.assertEqual(
        nodeset_schema.features["feature_a"].semantic,
        schema_lib.FeatureSemantic.NUMERICAL,
    )

    self.assertEqual(
        nodeset_schema.features["feature_b"].format,
        schema_lib.FeatureFormat.FLOAT_64,
    )
    self.assertEqual(nodeset_schema.features["feature_b"].shape, (2,))
    self.assertEqual(
        nodeset_schema.features["feature_b"].semantic,
        schema_lib.FeatureSemantic.EMBEDDING,
    )

  def test_dataframe_input(self):
    df = pd.DataFrame({
        "feature_a": [1, 2, 3],
        "feature_b": [4.0, 5.0, 6.0],
    })
    graph, schema = table_2_graph_lib.table2graph(df)

    # Assert Graph
    self.assertIn("nodes", graph.node_sets)
    self.assertEqual(graph.node_sets["nodes"].num_nodes, 3)
    self.assertEmpty(graph.edge_sets)

    np.testing.assert_array_equal(
        graph.node_sets["nodes"].features["feature_a"],
        df["feature_a"].to_numpy(),
    )
    np.testing.assert_array_equal(
        graph.node_sets["nodes"].features["feature_b"],
        df["feature_b"].to_numpy(),
    )

    # Assert Schema
    self.assertIn("nodes", schema.node_sets)
    nodeset_schema = schema.node_sets["nodes"]
    self.assertEqual(
        nodeset_schema.features["feature_a"].format,
        schema_lib.FeatureFormat.INTEGER_64,
    )
    self.assertEqual(
        nodeset_schema.features["feature_a"].semantic,
        schema_lib.FeatureSemantic.NUMERICAL,
    )
    self.assertEqual(
        nodeset_schema.features["feature_b"].format,
        schema_lib.FeatureFormat.FLOAT_64,
    )
    self.assertEqual(
        nodeset_schema.features["feature_b"].semantic,
        schema_lib.FeatureSemantic.NUMERICAL,
    )

  def test_dataframe_nullable_numeric_columns(self):
    df = pd.DataFrame({
        "nullable_float": pd.array([1.5, None, 3.0], dtype="Float64"),
        "nullable_int_missing": pd.array([1, None, 3], dtype="Int64"),
        "nullable_int_full": pd.array([1, 2, 3], dtype="Int64"),
        "object_float": np.array([1.0, None, 2.0], dtype=np.object_),
        "timestamp": np.array(
            [1_760_000_060, None, 1_760_000_001], dtype=np.object_
        ),
    })
    graph, schema = table_2_graph_lib.table2graph(df)
    features = graph.node_sets["nodes"].features
    nodeset_schema = schema.node_sets["nodes"]

    for name in (
        "nullable_float",
        "nullable_int_missing",
        "object_float",
        "timestamp",
    ):
      self.assertEqual(features[name].dtype, np.float64, name)
      self.assertTrue(np.isnan(features[name][1]), name)
      self.assertEqual(
          nodeset_schema.features[name].format,
          schema_lib.FeatureFormat.FLOAT_64,
          name,
      )
      self.assertEqual(
          nodeset_schema.features[name].semantic,
          schema_lib.FeatureSemantic.NUMERICAL,
          name,
      )
    # Timestamps must stay exact (float32 would quantize them to 128 s).
    self.assertEqual(features["timestamp"][0], 1_760_000_060.0)

    self.assertEqual(features["nullable_int_full"].dtype, np.int64)
    self.assertEqual(
        nodeset_schema.features["nullable_int_full"].format,
        schema_lib.FeatureFormat.INTEGER_64,
    )

  def test_dict_object_numeric_column_with_none(self):
    table = {"a": np.array([1.0, None, 2.0], dtype=np.object_)}
    graph, schema = table_2_graph_lib.table2graph(table)
    values = graph.node_sets["nodes"].features["a"]
    self.assertEqual(values.dtype, np.float64)
    np.testing.assert_array_equal(values, [1.0, np.nan, 2.0])
    self.assertEqual(
        schema.node_sets["nodes"].features["a"].format,
        schema_lib.FeatureFormat.FLOAT_64,
    )

  def test_detect_semantic_false(self):
    table = {
        "feature_a": np.array([1, 2, 3]),
        "feature_b": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    }
    _, schema = table_2_graph_lib.table2graph(table, detect_semantic=False)
    nodeset_schema = schema.node_sets["nodes"]
    self.assertEqual(
        nodeset_schema.features["feature_a"].semantic,
        schema_lib.FeatureSemantic.UNKNOWN,
    )
    self.assertEqual(
        nodeset_schema.features["feature_b"].semantic,
        schema_lib.FeatureSemantic.UNKNOWN,
    )

  def test_bytes_semantic(self):
    table = {
        "feature_bytes": np.array([b"a", b"b", b"c"]),
    }
    _, schema = table_2_graph_lib.table2graph(table)
    nodeset_schema = schema.node_sets["nodes"]
    self.assertEqual(
        nodeset_schema.features["feature_bytes"].format,
        schema_lib.FeatureFormat.BYTES,
    )
    self.assertEqual(
        nodeset_schema.features["feature_bytes"].semantic,
        schema_lib.FeatureSemantic.CATEGORICAL,
    )

  def test_text_semantic_detected(self):
    num_rows = 20
    table = {
        "description": np.array([
            f"Detailed natural language description for row number {i} here."
            .encode("utf-8")
            for i in range(num_rows)
        ]),
        "category": np.array([b"type_a", b"type_b"] * (num_rows // 2)),
    }
    _, schema = table_2_graph_lib.table2graph(table)
    nodeset_schema = schema.node_sets["nodes"]
    self.assertEqual(
        nodeset_schema.features["description"].format,
        schema_lib.FeatureFormat.BYTES,
    )
    self.assertEqual(
        nodeset_schema.features["description"].semantic,
        schema_lib.FeatureSemantic.TEXT,
    )
    self.assertTrue(nodeset_schema.features["description"].is_utf8_string)
    self.assertEqual(
        nodeset_schema.features["category"].semantic,
        schema_lib.FeatureSemantic.CATEGORICAL,
    )

  def test_primary_id_semantic(self):
    table = {
        "id": np.array([1, 2, 3]),
        "#id": np.array([4, 5, 6]),
        "ID": np.array([7, 8, 9]),
        "other_id": np.array([10, 11, 12]),
    }
    _, schema = table_2_graph_lib.table2graph(table)
    nodeset_schema = schema.node_sets["nodes"]

    self.assertEqual(
        nodeset_schema.features["id"].semantic,
        schema_lib.FeatureSemantic.PRIMARY_ID,
    )
    self.assertEqual(
        nodeset_schema.features["#id"].semantic,
        schema_lib.FeatureSemantic.PRIMARY_ID,
    )
    self.assertEqual(
        nodeset_schema.features["ID"].semantic,
        schema_lib.FeatureSemantic.PRIMARY_ID,
    )
    self.assertEqual(
        nodeset_schema.features["other_id"].semantic,
        schema_lib.FeatureSemantic.NUMERICAL,
    )

  def test_invalid_input_type(self):
    with self.assertRaises(TypeError):
      table_2_graph_lib.table2graph([1, 2, 3])  # pyrefly: ignore[bad-argument-type]

  def test_empty_input(self):
    with self.assertRaises(ValueError):
      table_2_graph_lib.table2graph({})

    with self.assertRaises(ValueError):
      table_2_graph_lib.table2graph(pd.DataFrame())

  def test_mismatched_lengths(self):
    table = {
        "feature_a": np.array([1, 2, 3]),
        "feature_b": np.array([4, 5]),
    }
    with self.assertRaisesRegex(
        ValueError, "All columns must have the same length"
    ):
      table_2_graph_lib.table2graph(table)

  def test_missing_strings_become_empty_bytes(self):
    table = pd.DataFrame({"s": pd.Series(["a", None, "c"], dtype="string")})
    graph, schema = table_2_graph_lib.table2graph(table)
    self.assertEqual(
        schema.node_sets["nodes"].features["s"].format,
        schema_lib.FeatureFormat.BYTES,
    )
    np.testing.assert_array_equal(
        graph.node_sets["nodes"].features["s"],
        np.array([b"a", b"", b"c"], dtype=np.bytes_),
    )

  def test_boolean_columns_dict_and_dataframe(self):
    table: dict[str, Any] = {
        "bool_np": np.array([True, False, True], dtype=np.bool_),
        "bool_list": [True, False, True],
        "bool_2d": np.array(
            [[True, False], [False, True], [True, True]], dtype=np.bool_
        ),
    }
    graph, schema = table_2_graph_lib.table2graph(table)
    features = graph.node_sets["nodes"].features
    nodeset_schema = schema.node_sets["nodes"]

    for feature_name, expected_shape in (
        ("bool_np", ()),
        ("bool_list", ()),
        ("bool_2d", (2,)),
    ):
      self.assertEqual(features[feature_name].dtype, np.bool_)
      feature_schema = nodeset_schema.features[feature_name]
      self.assertEqual(feature_schema.format, schema_lib.FeatureFormat.BOOL)
      self.assertEqual(
          feature_schema.semantic, schema_lib.FeatureSemantic.CATEGORICAL
      )
      self.assertEqual(feature_schema.shape, expected_shape)
      self.assertIsNone(feature_schema.num_categorical_values)

    np.testing.assert_array_equal(
        features["bool_np"], np.array([True, False, True], dtype=np.bool_)
    )
    np.testing.assert_array_equal(
        features["bool_list"], np.array([True, False, True], dtype=np.bool_)
    )
    np.testing.assert_array_equal(
        features["bool_2d"],
        np.array([[True, False], [False, True], [True, True]], dtype=np.bool_),
    )

    _, raw_schema = table_2_graph_lib.table2graph(table, detect_semantic=False)
    self.assertEqual(
        raw_schema.node_sets["nodes"].features["bool_np"].semantic,
        schema_lib.FeatureSemantic.UNKNOWN,
    )

    df = pd.DataFrame({"flag": [True, False, True]})
    df_graph, df_schema = table_2_graph_lib.table2graph(df)
    self.assertEqual(
        df_graph.node_sets["nodes"].features["flag"].dtype, np.bool_
    )
    self.assertEqual(
        df_schema.node_sets["nodes"].features["flag"].format,
        schema_lib.FeatureFormat.BOOL,
    )
    self.assertEqual(
        df_schema.node_sets["nodes"].features["flag"].semantic,
        schema_lib.FeatureSemantic.CATEGORICAL,
    )

  def test_boolean_columns_missing_values_become_false(self):
    df = pd.DataFrame({
        "nullable_bool": pd.Series([True, pd.NA, False], dtype="boolean"),
        "all_missing_bool": pd.Series([pd.NA, pd.NA, pd.NA], dtype="boolean"),
        "object_bool": np.array([True, None, np.nan], dtype=np.object_),
    })
    graph, schema = table_2_graph_lib.table2graph(df)
    features = graph.node_sets["nodes"].features
    nodeset_schema = schema.node_sets["nodes"]

    for feature_name in ("nullable_bool", "all_missing_bool", "object_bool"):
      self.assertEqual(features[feature_name].dtype, np.bool_)
      feature_schema = nodeset_schema.features[feature_name]
      self.assertEqual(feature_schema.format, schema_lib.FeatureFormat.BOOL)
      self.assertEqual(
          feature_schema.semantic, schema_lib.FeatureSemantic.CATEGORICAL
      )

    np.testing.assert_array_equal(
        features["nullable_bool"],
        np.array([True, False, False], dtype=np.bool_),
    )
    np.testing.assert_array_equal(
        features["all_missing_bool"],
        np.array([False, False, False], dtype=np.bool_),
    )
    np.testing.assert_array_equal(
        features["object_bool"],
        np.array([True, False, False], dtype=np.bool_),
    )

    ext_table: dict[str, Any] = {
        "ext_bool": pd.array([True, None, False], dtype="boolean"),
        "obj_2d": np.array(
            [[True, None], [np.nan, False], [pd.NA, True]], dtype=np.object_
        ),
    }
    ext_graph, ext_schema = table_2_graph_lib.table2graph(ext_table)
    ext_features = ext_graph.node_sets["nodes"].features
    self.assertEqual(ext_features["ext_bool"].dtype, np.bool_)
    np.testing.assert_array_equal(
        ext_features["ext_bool"],
        np.array([True, False, False], dtype=np.bool_),
    )
    self.assertEqual(ext_features["obj_2d"].dtype, np.bool_)
    self.assertEqual(
        ext_schema.node_sets["nodes"].features["obj_2d"].shape, (2,)
    )
    np.testing.assert_array_equal(
        ext_features["obj_2d"],
        np.array(
            [[True, False], [False, False], [False, True]], dtype=np.bool_
        ),
    )


if __name__ == "__main__":
  absltest.main()

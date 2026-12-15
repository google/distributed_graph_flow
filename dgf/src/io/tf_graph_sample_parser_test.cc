#include "dgf/src/io/tf_graph_sample_parser.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "dgf/src/data/schema.h"
#include "dgf/src/data/tensorflow.pb.h"
#include "dgf/src/util/test_util.h"  // IWYU pragma: keep

namespace dgf::tf_graph_sample {
namespace {

using ::dgf::data::tensorflow::Example;
using Feature = ::dgf::data::GraphSchema::Feature;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

data::tensorflow::Feature& GetFeature(Example* example,
                                      const std::string& key) {
  return (*example->mutable_features()->mutable_feature())[key];
}

void AddInt64s(Example* example, const std::string& key,
               const std::vector<int64_t>& values) {
  GetFeature(example, key)
      .mutable_int64_list()
      ->mutable_value()
      ->Add(values.begin(), values.end());
}

void AddFloats(Example* example, const std::string& key,
               const std::vector<float>& values) {
  GetFeature(example, key)
      .mutable_float_list()
      ->mutable_value()
      ->Add(values.begin(), values.end());
}

void AddBytes(Example* example, const std::string& key,
              const std::vector<std::string>& values) {
  GetFeature(example, key)
      .mutable_bytes_list()
      ->mutable_value()
      ->Add(values.begin(), values.end());
}

template <typename T>
std::vector<T> Values(const Array& array) {
  std::vector<T> result;
  for (size_t i = 0; i < array.num_items(); i++) {
    T value;
    std::memcpy(&value, array.data.get() + i * sizeof(T), sizeof(T));
    result.push_back(value);
  }
  return result;
}

std::vector<std::string> BytesValues(const Array& array) {
  std::vector<std::string> result;
  for (size_t i = 0; i < array.num_items(); i++) {
    result.emplace_back(array.data.get() + i * array.itemsize, array.itemsize);
  }
  return result;
}

data::GraphSchema::FeatureSet CreateFeatureSet(std::vector<Feature> features) {
  data::GraphSchema::FeatureSet featureset;
  for (int i = 0; i < features.size(); i++) {
    featureset.feature_name_to_idx[features[i].name] = i;
  }
  featureset.features = std::move(features);
  return featureset;
}

data::GraphSchema TestSchema() {
  data::GraphSchema schema;
  schema.nodesets.push_back(
      {.name = "n",
       .featureset = CreateFeatureSet({
           {.name = "f", .shape = {2}, .format = Format::FLOAT_64},
           {.name = "i", .format = Format::INTEGER_32},
           {.name = "b", .format = Format::BOOL},
           {.name = "s", .format = Format::BYTES},
           {.name = "r", .shape = {-1}, .format = Format::INTEGER_64},
           {.name = "#id", .shape = {-1}, .format = Format::FLOAT_64},
       })});
  schema.edgesets.push_back(
      {.name = "e", .source_nodeset = 0, .target_nodeset = 0});
  return schema;
}

absl::StatusOr<std::unique_ptr<GraphSampleDecoder>> CreateTestDecoder() {
  return GraphSampleDecoder::Create(TestSchema(), /*import_node_ids=*/"#id");
}

Example TestExample() {
  Example example;
  AddInt64s(&example, "nodes/n.#size", {2});
  AddFloats(&example, "nodes/n.f", {1, 2, 3, 4});
  AddInt64s(&example, "nodes/n.i", {5, (int64_t{1} << 32) + 6});
  AddInt64s(&example, "nodes/n.b", {0, 3});
  AddBytes(&example, "nodes/n.s", {"a", "bcd"});
  AddInt64s(&example, "nodes/n.r", {7, 8, 9});
  AddInt64s(&example, "nodes/n.r.d1", {1, 2});
  AddFloats(&example, "nodes/n.#id", {10, 11});
  AddInt64s(&example, "edges/e.#size", {1});
  AddInt64s(&example, "edges/e.#source", {0});
  AddInt64s(&example, "edges/e.#target", {1});
  AddFloats(&example, "unused", {1});
  return example;
}

// Note: Most of the decoding logic is tested against the Python implementation
// in "tf_graph_sample_test.py".
TEST(GraphSampleDecoderTest, Decode) {
  ASSERT_OK_AND_ASSIGN(const auto decoder, CreateTestDecoder());
  DecodedGraph graph;
  ASSERT_OK(decoder->Decode(TestExample().SerializeAsString(), &graph));

  ASSERT_EQ(graph.node_sets.size(), 1);
  const auto& node_set = graph.node_sets[0];
  EXPECT_EQ(node_set.num_nodes, 2);
  ASSERT_EQ(node_set.features.size(), 6);

  const auto& f = node_set.features[0].values;
  EXPECT_THAT(f.shape, ElementsAre(2, 2));
  EXPECT_THAT(Values<double>(f), ElementsAre(1, 2, 3, 4));

  const auto& i = node_set.features[1].values;
  EXPECT_THAT(Values<int32_t>(i), ElementsAre(5, 6));  // Wrapping cast.

  const auto& b = node_set.features[2].values;
  EXPECT_THAT(Values<bool>(b), ElementsAre(false, true));

  const auto& s = node_set.features[3].values;
  EXPECT_EQ(s.itemsize, 3);
  EXPECT_THAT(BytesValues(s),
              ElementsAre(std::string("a\0\0", 3), std::string("bcd")));

  const auto& r = node_set.features[4];
  EXPECT_THAT(Values<int64_t>(r.values), ElementsAre(7, 8, 9));
  ASSERT_EQ(r.row_lengths.size(), 1);
  EXPECT_THAT(Values<int64_t>(r.row_lengths[0]), ElementsAre(1, 2));

  // The imported ids are returned "as is" i.e. with their storage format.
  const auto& id = node_set.features[5].values;
  EXPECT_EQ(id.format, Format::FLOAT_32);
  EXPECT_THAT(Values<float>(id), ElementsAre(10, 11));

  ASSERT_EQ(graph.edge_sets.size(), 1);
  const auto& edge_set = graph.edge_sets[0];
  EXPECT_EQ(edge_set.num_edges, 1);
  EXPECT_THAT(edge_set.adjacency.shape, ElementsAre(2, 1));
  EXPECT_THAT(Values<int64_t>(edge_set.adjacency), ElementsAre(0, 1));
}

TEST(GraphSampleDecoderTest, EmptySets) {
  ASSERT_OK_AND_ASSIGN(const auto decoder, CreateTestDecoder());
  Example example;
  AddInt64s(&example, "nodes/n.#size", {0});
  AddInt64s(&example, "edges/e.#size", {0});
  DecodedGraph graph;
  ASSERT_OK(decoder->Decode(example.SerializeAsString(), &graph));
  EXPECT_THAT(graph.node_sets[0].features[0].values.shape, ElementsAre(0, 2));
  // Empty bytes arrays have an item size of 1 (like NumPy).
  EXPECT_EQ(graph.node_sets[0].features[3].values.itemsize, 1);
  EXPECT_THAT(graph.edge_sets[0].adjacency.shape, ElementsAre(2, 0));
}

TEST(GraphSampleDecoderTest, DecodeBatch) {
  ASSERT_OK_AND_ASSIGN(const auto decoder, CreateTestDecoder());
  const std::string serialized = TestExample().SerializeAsString();
  const std::vector<std::string_view> inputs(10, serialized);
  std::vector<DecodedGraph> graphs(inputs.size());
  ASSERT_OK(decoder->DecodeBatch(inputs, absl::MakeSpan(graphs)));
  for (const auto& graph : graphs) {
    EXPECT_THAT(Values<double>(graph.node_sets[0].features[0].values),
                ElementsAre(1, 2, 3, 4));
  }
}

TEST(GraphSampleDecoderTest, Merge) {
  // Schema without variable-length features.
  data::GraphSchema schema = TestSchema();
  auto& featureset = schema.nodesets[0].featureset;
  featureset.features.resize(4);
  featureset.feature_name_to_idx.erase("r");
  featureset.feature_name_to_idx.erase("#id");
  ASSERT_OK_AND_ASSIGN(const auto decoder, GraphSampleDecoder::Create(schema));

  Example example_2;
  AddInt64s(&example_2, "nodes/n.#size", {1});
  AddFloats(&example_2, "nodes/n.f", {5, 6});
  AddInt64s(&example_2, "nodes/n.i", {7});
  AddInt64s(&example_2, "nodes/n.b", {1});
  AddBytes(&example_2, "nodes/n.s", {"efghi"});
  AddInt64s(&example_2, "edges/e.#size", {2});
  AddInt64s(&example_2, "edges/e.#source", {0, 0});
  AddInt64s(&example_2, "edges/e.#target", {0, 0});
  std::vector<DecodedGraph> graphs(2);
  ASSERT_OK(decoder->Decode(TestExample().SerializeAsString(), &graphs[0]));
  ASSERT_OK(decoder->Decode(example_2.SerializeAsString(), &graphs[1]));

  {
    ASSERT_OK_AND_ASSIGN(
        const MergedGraph merged,
        decoder->Merge(graphs, {/*num_nodes=*/{5}, /*num_edges=*/{5}}));
    EXPECT_FALSE(merged.overflow.has_value());
    EXPECT_THAT(merged.layout.node_offsets[0], ElementsAre(0, 2, 3));
    const auto& node_set = merged.graph.node_sets[0];
    EXPECT_EQ(node_set.num_nodes, 5);
    EXPECT_THAT(node_set.features[0].values.shape, ElementsAre(5, 2));
    EXPECT_THAT(Values<double>(node_set.features[0].values),
                ElementsAre(1, 2, 3, 4, 5, 6, 0, 0, 0, 0));
    EXPECT_THAT(Values<int32_t>(node_set.features[1].values),
                ElementsAre(5, 6, 7, 0, 0));
    EXPECT_THAT(Values<bool>(node_set.features[2].values),
                ElementsAre(false, true, true, false, false));
    EXPECT_THAT(
        BytesValues(node_set.features[3].values),
        ElementsAre(std::string("a\0\0\0\0", 5), std::string("bcd\0\0", 5),
                    "efghi", std::string(5, '\0'), std::string(5, '\0')));
    const auto& edge_set = merged.graph.edge_sets[0];
    EXPECT_EQ(edge_set.num_edges, 5);
    EXPECT_THAT(edge_set.adjacency.shape, ElementsAre(2, 5));
    // The two padding edges connect the two padding nodes.
    EXPECT_THAT(Values<int64_t>(edge_set.adjacency),
                ElementsAre(0, 2, 2, 4, 3, 1, 2, 2, 4, 3));
  }

  {
    ASSERT_OK_AND_ASSIGN(
        const MergedGraph merged,
        decoder->Merge(graphs, {/*num_nodes=*/{std::nullopt},
                                /*num_edges=*/{std::nullopt}}));
    EXPECT_EQ(merged.graph.node_sets[0].num_nodes, 3);
    EXPECT_THAT(Values<int32_t>(merged.graph.node_sets[0].features[1].values),
                ElementsAre(5, 6, 7));
    EXPECT_THAT(Values<int64_t>(merged.graph.edge_sets[0].adjacency),
                ElementsAre(0, 2, 2, 1, 2, 2));
  }

  {
    // The 3 nodes and the sentinel node do not fit in the padding.
    ASSERT_OK_AND_ASSIGN(
        const MergedGraph merged,
        decoder->Merge(graphs, {/*num_nodes=*/{3}, /*num_edges=*/{5}}));
    ASSERT_TRUE(merged.overflow.has_value());
    EXPECT_TRUE(merged.overflow->is_nodeset);
    EXPECT_EQ(merged.overflow->set_idx, 0);
    EXPECT_EQ(merged.overflow->required, 4);
    EXPECT_EQ(merged.overflow->padded, 3);
  }
}

// Schema with nodesets "a" (feature "s": pairs of bytes) and "b", and edgeset
// "e" from "a" to "b" (feature "w").
data::GraphSchema TwoNodeSetsSchema() {
  data::GraphSchema schema;
  schema.nodesets.push_back(
      {.name = "a",
       .featureset = CreateFeatureSet(
           {{.name = "s", .shape = {2}, .format = Format::BYTES}})});
  schema.nodesets.push_back({.name = "b"});
  schema.edgesets.push_back({.name = "e",
                             .source_nodeset = 0,
                             .target_nodeset = 1,
                             .featureset = CreateFeatureSet(
                                 {{.name = "w", .format = Format::FLOAT_32}})});
  return schema;
}

// Decodes two graphs of TwoNodeSetsSchema, with (1, 2) nodes in "a", (2, 1)
// nodes in "b" and (2, 1) edges.
std::vector<DecodedGraph> DecodeTwoNodeSetsGraphs(
    const GraphSampleDecoder& decoder) {
  Example example_1;
  AddInt64s(&example_1, "nodes/a.#size", {1});
  AddBytes(&example_1, "nodes/a.s", {"x", "yz"});
  AddInt64s(&example_1, "nodes/b.#size", {2});
  AddInt64s(&example_1, "edges/e.#size", {2});
  AddInt64s(&example_1, "edges/e.#source", {0, 0});
  AddInt64s(&example_1, "edges/e.#target", {0, 1});
  AddFloats(&example_1, "edges/e.w", {1, 2});
  Example example_2;
  AddInt64s(&example_2, "nodes/a.#size", {2});
  AddBytes(&example_2, "nodes/a.s", {"abc", "", "d", "e"});
  AddInt64s(&example_2, "nodes/b.#size", {1});
  AddInt64s(&example_2, "edges/e.#size", {1});
  AddInt64s(&example_2, "edges/e.#source", {1});
  AddInt64s(&example_2, "edges/e.#target", {0});
  AddFloats(&example_2, "edges/e.w", {3});
  std::vector<DecodedGraph> graphs(2);
  EXPECT_OK(decoder.Decode(example_1.SerializeAsString(), &graphs[0]));
  EXPECT_OK(decoder.Decode(example_2.SerializeAsString(), &graphs[1]));
  return graphs;
}

TEST(GraphSampleDecoderTest, MergeTwoNodeSetsAndEdgeFeatures) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  const std::vector<DecodedGraph> graphs = DecodeTwoNodeSetsGraphs(*decoder);
  ASSERT_OK_AND_ASSIGN(
      const MergedGraph merged,
      decoder->Merge(graphs, {/*num_nodes=*/{5, 4}, /*num_edges=*/{6}}));
  ASSERT_FALSE(merged.overflow.has_value());
  EXPECT_THAT(merged.layout.node_offsets[0], ElementsAre(0, 1, 3));
  EXPECT_THAT(merged.layout.node_offsets[1], ElementsAre(0, 2, 3));

  const auto& s = merged.graph.node_sets[0].features[0].values;
  EXPECT_THAT(s.shape, ElementsAre(5, 2));
  EXPECT_EQ(s.itemsize, 3);
  const std::string empty(3, '\0');
  EXPECT_THAT(BytesValues(s),
              ElementsAre(std::string("x\0\0", 3), std::string("yz\0", 3),
                          "abc", empty, std::string("d\0\0", 3),
                          std::string("e\0\0", 3), empty, empty, empty, empty));
  EXPECT_EQ(merged.graph.node_sets[1].num_nodes, 4);

  const auto& edge_set = merged.graph.edge_sets[0];
  EXPECT_EQ(edge_set.num_edges, 6);
  // The sources are offset by the nodes of "a" and the targets by the nodes of
  // "b". The padding edges connect the two padding nodes of "a" to the single
  // padding node of "b".
  EXPECT_THAT(Values<int64_t>(edge_set.adjacency),
              ElementsAre(0, 0, 2, 4, 3, 4, 0, 1, 2, 3, 3, 3));
  EXPECT_THAT(Values<float>(edge_set.features[0].values),
              ElementsAre(1, 2, 3, 0, 0, 0));
}

TEST(GraphSampleDecoderTest, MergeEdgeOverflow) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  const std::vector<DecodedGraph> graphs = DecodeTwoNodeSetsGraphs(*decoder);
  ASSERT_OK_AND_ASSIGN(
      const MergedGraph merged,
      decoder->Merge(graphs, {/*num_nodes=*/{5, 4}, /*num_edges=*/{2}}));
  ASSERT_TRUE(merged.overflow.has_value());
  EXPECT_FALSE(merged.overflow->is_nodeset);
  EXPECT_EQ(merged.overflow->set_idx, 0);
  EXPECT_EQ(merged.overflow->required, 3);
  EXPECT_EQ(merged.overflow->padded, 2);
}

TEST(GraphSampleDecoderTest, MergePaddedNodesAndUnpaddedEdges) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  const std::vector<DecodedGraph> graphs = DecodeTwoNodeSetsGraphs(*decoder);
  ASSERT_OK_AND_ASSIGN(const MergedGraph merged,
                       decoder->Merge(graphs, {/*num_nodes=*/{5, std::nullopt},
                                               /*num_edges=*/{std::nullopt}}));
  ASSERT_FALSE(merged.overflow.has_value());
  EXPECT_EQ(merged.graph.node_sets[0].num_nodes, 5);
  EXPECT_EQ(merged.graph.node_sets[1].num_nodes, 3);
  EXPECT_THAT(Values<int64_t>(merged.graph.edge_sets[0].adjacency),
              ElementsAre(0, 0, 2, 0, 1, 2));
}

TEST(GraphSampleDecoderTest, MergeNoGraphs) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  {
    ASSERT_OK_AND_ASSIGN(
        const MergedGraph merged,
        decoder->Merge({}, {/*num_nodes=*/{2, 1}, /*num_edges=*/{3}}));
    ASSERT_FALSE(merged.overflow.has_value());
    EXPECT_THAT(merged.layout.node_offsets[0], ElementsAre(0));
    const auto& s = merged.graph.node_sets[0].features[0].values;
    EXPECT_THAT(s.shape, ElementsAre(2, 2));
    EXPECT_THAT(BytesValues(s),
                ElementsAre(std::string(1, '\0'), std::string(1, '\0'),
                            std::string(1, '\0'), std::string(1, '\0')));
    EXPECT_THAT(Values<int64_t>(merged.graph.edge_sets[0].adjacency),
                ElementsAre(1, 0, 1, 0, 0, 0));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        const MergedGraph merged,
        decoder->Merge({}, {/*num_nodes=*/{std::nullopt, std::nullopt},
                            /*num_edges=*/{std::nullopt}}));
    EXPECT_EQ(merged.graph.node_sets[0].num_nodes, 0);
    EXPECT_THAT(merged.graph.edge_sets[0].adjacency.shape, ElementsAre(2, 0));
  }
}

TEST(GraphSampleDecoderTest, MergeInvalidPadding) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  const std::vector<DecodedGraph> graphs = DecodeTwoNodeSetsGraphs(*decoder);
  EXPECT_THAT(decoder->Merge(graphs, {}).status().message(),
              HasSubstr("The padding defines 0 node sets and 0 edge sets"));
  EXPECT_THAT(decoder
                  ->Merge(graphs, {/*num_nodes=*/{5, std::nullopt},
                                   /*num_edges=*/{6}})
                  .status()
                  .message(),
              HasSubstr("requires sentinel nodes"));
}

TEST(GraphSampleDecoderTest, MergeTooLargePadding) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  const std::vector<DecodedGraph> graphs = DecodeTwoNodeSetsGraphs(*decoder);
  // The number of bytes of the adjacency (2 * 2^62 * 8) overflows.
  EXPECT_THAT(decoder
                  ->Merge(graphs, {/*num_nodes=*/{5, 4},
                                   /*num_edges=*/{int64_t{1} << 62}})
                  .status()
                  .message(),
              HasSubstr("The merged array of shape [2, 4611686018427387904] "
                        "and item size 8 is too large"));
}

TEST(GraphSampleDecoderTest, MergeInconsistentNumberOfEdges) {
  ASSERT_OK_AND_ASSIGN(const auto decoder,
                       GraphSampleDecoder::Create(TwoNodeSetsSchema()));
  Example example;
  AddInt64s(&example, "nodes/a.#size", {0});
  AddInt64s(&example, "nodes/b.#size", {0});
  AddInt64s(&example, "edges/e.#size", {0});
  AddInt64s(&example, "edges/e.#source", {0});
  AddInt64s(&example, "edges/e.#target", {0});
  std::vector<DecodedGraph> graphs(1);
  ASSERT_OK(decoder->Decode(example.SerializeAsString(), &graphs[0]));
  EXPECT_THAT(decoder
                  ->Merge(graphs, {/*num_nodes=*/{std::nullopt, std::nullopt},
                                   /*num_edges=*/{std::nullopt}})
                  .status()
                  .message(),
              HasSubstr("has 1 edges but a size of 0"));
}

TEST(GraphSampleDecoderTest, MergeUnsupportedFeatures) {
  const MergePadding no_padding = {/*num_nodes=*/{std::nullopt},
                                   /*num_edges=*/{std::nullopt}};
  {
    // Variable-length feature.
    data::GraphSchema schema = TestSchema();
    schema.nodesets[0].featureset = CreateFeatureSet(
        {{.name = "r", .shape = {-1}, .format = Format::INTEGER_64}});
    ASSERT_OK_AND_ASSIGN(const auto decoder,
                         GraphSampleDecoder::Create(schema));
    EXPECT_THAT(decoder->CheckMergeable().message(),
                HasSubstr("\"nodes/n.r\") cannot be merged"));
    EXPECT_THAT(decoder->Merge({}, no_padding).status().message(),
                HasSubstr("cannot be merged"));
  }
  {
    // Imported ids.
    data::GraphSchema schema = TestSchema();
    schema.nodesets[0].featureset =
        CreateFeatureSet({{.name = "#id", .format = Format::BYTES}});
    ASSERT_OK_AND_ASSIGN(
        const auto decoder,
        GraphSampleDecoder::Create(schema, /*import_node_ids=*/"#id"));
    EXPECT_THAT(decoder->CheckMergeable().message(),
                HasSubstr("\"nodes/n.#id\") cannot be merged"));
  }
  {
    data::GraphSchema schema = TestSchema();
    schema.nodesets[0].featureset =
        CreateFeatureSet({{.name = "i", .format = Format::INTEGER_32}});
    ASSERT_OK_AND_ASSIGN(const auto decoder,
                         GraphSampleDecoder::Create(schema));
    EXPECT_OK(decoder->CheckMergeable());
  }
}

TEST(GraphSampleDecoderTest, InvalidExample) {
  ASSERT_OK_AND_ASSIGN(const auto decoder, CreateTestDecoder());
  const struct {
    std::function<void(Example*)> mutate;
    std::string_view error;
  } kCases[] = {
      {[](Example* e) { AddInt64s(e, "nodes/n.f", {1, 2, 3, 4}); },
       "float_list is expected"},
      {[](Example* e) { AddFloats(e, "nodes/n.f", {1, 2, 3}); },
       "cannot be reshaped"},
      {[](Example* e) {
         e->mutable_features()->mutable_feature()->erase("nodes/n.#size");
       },
       "missing"},
      {[](Example* e) { AddInt64s(e, "edges/e.#target", {1, 2}); }, "differ"},
      {[](Example* e) {
         GetFeature(e, "nodes/n.#size").mutable_int64_list()->set_value(0, -1);
       },
       "negative size (-1)"},
  };
  for (const auto& [mutate, error] : kCases) {
    Example example = TestExample();
    mutate(&example);
    DecodedGraph graph;
    EXPECT_THAT(decoder->Decode(example.SerializeAsString(), &graph).message(),
                HasSubstr(error));
  }
}

TEST(GraphSampleDecoderTest, InvalidSchema) {
  data::GraphSchema schema = TestSchema();
  schema.nodesets[0].featureset.features[0].shape = {-2};
  EXPECT_FALSE(GraphSampleDecoder::Create(schema).ok());
}

}  // namespace
}  // namespace dgf::tf_graph_sample

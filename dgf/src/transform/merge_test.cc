#include "dgf/src/transform/merge.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "dgf/src/data/schema.h"
#include "dgf/src/util/test_util.h"  // IWYU pragma: keep

namespace dgf::transform::merge {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;

// Schema with nodesets "a" and "b", and edgeset "e" from "a" to "b".
data::GraphSchema TestSchema() {
  data::GraphSchema schema;
  schema.nodesets.push_back({.name = "a"});
  schema.nodesets.push_back({.name = "b"});
  schema.edgesets.push_back(
      {.name = "e", .source_nodeset = 0, .target_nodeset = 1});
  return schema;
}

TEST(MergeTest, CheckMergePadding) {
  const data::GraphSchema schema = TestSchema();
  EXPECT_OK(CheckMergePadding({{10, 10}, {5}}, schema));
  EXPECT_OK(CheckMergePadding({{10, std::nullopt}, {std::nullopt}}, schema));
  EXPECT_OK(CheckMergePadding({{std::nullopt, std::nullopt}, {std::nullopt}},
                              schema));

  // The padding edges of "e" need padding nodes in "b".
  EXPECT_THAT(
      CheckMergePadding({{10, std::nullopt}, {5}}, schema).message(),
      HasSubstr("Padding for edge set 'e' requires sentinel nodes on both "
                "source and target node sets."));
  // A nodeset is missing.
  EXPECT_THAT(CheckMergePadding({{10}, {5}}, schema).message(),
              HasSubstr("The padding defines 1 node sets and 1 edge sets, but "
                        "the schema contains 2 node sets and 1 edge sets."));
  EXPECT_THAT(CheckMergePadding({}, schema).message(),
              HasSubstr("The padding defines 0 node sets and 0 edge sets"));
}

TEST(MergeTest, ComputeMergeLayout) {
  // 2 nodesets, 1 edgeset, 3 graphs. The first nodeset is padded.
  const MergeLayout layout = ComputeMergeLayout(
      /*graph_num_nodes=*/{{1, 2, 3}, {0, 4, 1}},
      /*graph_num_edges=*/{{2, 0, 5}},
      MergePadding{/*num_nodes=*/{10, std::nullopt},
                   /*num_edges=*/{std::nullopt}});
  EXPECT_THAT(layout.node_offsets,
              ElementsAre(ElementsAre(0, 1, 3, 6), ElementsAre(0, 0, 4, 5)));
  EXPECT_THAT(layout.edge_offsets, ElementsAre(ElementsAre(0, 2, 2, 7)));
  EXPECT_THAT(layout.num_nodes, ElementsAre(10, 5));
  EXPECT_THAT(layout.num_edges, ElementsAre(7));
}

TEST(MergeTest, ComputeMergeLayout_NoGraphs) {
  const MergeLayout layout = ComputeMergeLayout(
      {{}}, {{}},
      MergePadding{/*num_nodes=*/{4}, /*num_edges=*/{std::nullopt}});
  EXPECT_THAT(layout.node_offsets, ElementsAre(ElementsAre(0)));
  EXPECT_THAT(layout.num_nodes, ElementsAre(4));
  EXPECT_THAT(layout.num_edges, ElementsAre(0));
}

TEST(MergeTest, FindPaddingOverflow) {
  const auto overflow = [](std::optional<std::size_t> padded_nodes,
                           std::optional<std::size_t> padded_edges) {
    const MergePadding padding{{padded_nodes}, {padded_edges}};
    return FindPaddingOverflow(ComputeMergeLayout({{2, 3}}, {{4}}, padding),
                               padding);
  };
  // 5 nodes + 1 sentinel node, and 4 edges.
  EXPECT_FALSE(overflow(6, 4).has_value());
  EXPECT_FALSE(overflow(std::nullopt, std::nullopt).has_value());

  const auto node_overflow = overflow(5, 4);
  ASSERT_TRUE(node_overflow.has_value());
  EXPECT_TRUE(node_overflow->is_nodeset);
  EXPECT_EQ(node_overflow->set_idx, 0);
  EXPECT_EQ(node_overflow->required, 6);
  EXPECT_EQ(node_overflow->padded, 5);

  const auto edge_overflow = overflow(6, 3);
  ASSERT_TRUE(edge_overflow.has_value());
  EXPECT_FALSE(edge_overflow->is_nodeset);
  EXPECT_EQ(edge_overflow->required, 4);
  EXPECT_EQ(edge_overflow->padded, 3);
}

TEST(MergeTest, FillPaddingEdgeEndpoints) {
  // 5 real nodes and 3 padding nodes (5, 6 and 7).
  const MergePadding padding{{8}, {}};
  const MergeLayout layout = ComputeMergeLayout({{2, 3}}, {}, padding);
  std::vector<int64_t> endpoints(7, -1);
  // The padding edges cycle over the padding nodes, from the last one.
  FillPaddingEdgeEndpoints(layout, /*nodeset_idx=*/0, endpoints.data() + 1,
                           endpoints.data() + 6);
  EXPECT_THAT(endpoints, ElementsAre(-1, 7, 6, 5, 7, 6, -1));
}

}  // namespace
}  // namespace dgf::transform::merge

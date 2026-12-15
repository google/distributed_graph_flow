// Merging of graphs into a single (padded) graph. C++ counterpart of
// "dgf/src/transform/merge.py": The helpers of this file define where the
// nodes and edges of each graph go in the merged graph, and how the merged
// graph is padded.

#ifndef DGF_SRC_TRANSFORM_MERGE_H_
#define DGF_SRC_TRANSFORM_MERGE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "dgf/src/data/schema.h"

namespace dgf::transform::merge {

// Padding of a merged graph.
struct MergePadding {
  // Padded number of nodes for each nodeset. Nullopt means no padding.
  std::vector<std::optional<std::size_t>> num_nodes;
  // Padded number of edges for each edgeset. Nullopt means no padding.
  std::vector<std::optional<std::size_t>> num_edges;
};

// Position of the graphs in a merged graph.
struct MergeLayout {
  // node_offsets[i][j] is the index of the first node of the j-th graph in the
  // i-th nodeset. The last value is the number of non-padding nodes.
  std::vector<std::vector<std::size_t>> node_offsets;
  // Same as node_offsets, for the edges.
  std::vector<std::vector<std::size_t>> edge_offsets;
  // Number of nodes / edges of each nodeset / edgeset, including the padding.
  std::vector<std::size_t> num_nodes;
  std::vector<std::size_t> num_edges;
};

// A nodeset or edgeset that does not fit in the padding.
struct PaddingOverflow {
  bool is_nodeset;
  int set_idx;
  // Required number of nodes (including the sentinel node) or edges.
  std::size_t required;
  std::size_t padded;
};

// Checks that a padding matches a schema: It defines all the nodesets and
// edgesets of the schema, and the source and target nodesets of a padded
// edgeset are padded (the padding edges connect the padding nodes).
absl::Status CheckMergePadding(const MergePadding& padding,
                               const data::GraphSchema& schema);

// Computes the layout of merged graphs. graph_num_nodes[i][j] is the number of
// nodes of the j-th graph in the i-th nodeset. Same for graph_num_edges.
MergeLayout ComputeMergeLayout(
    const std::vector<std::vector<std::size_t>>& graph_num_nodes,
    const std::vector<std::vector<std::size_t>>& graph_num_edges,
    const MergePadding& padding);

// Returns the first nodeset / edgeset of a layout that does not fit in the
// padding, if any. A padded nodeset requires a sentinel node.
std::optional<PaddingOverflow> FindPaddingOverflow(const MergeLayout& layout,
                                                   const MergePadding& padding);

// Sets the padding edge endpoints [begin, end) of nodeset nodeset_idx,
// round-robin over its padding nodes.
void FillPaddingEdgeEndpoints(const MergeLayout& layout,
                              std::size_t nodeset_idx, int64_t* begin,
                              int64_t* end);

}  // namespace dgf::transform::merge

#endif  // DGF_SRC_TRANSFORM_MERGE_H_

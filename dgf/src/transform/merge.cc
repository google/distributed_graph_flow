#include "dgf/src/transform/merge.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "dgf/src/data/schema.h"

namespace dgf::transform::merge {

absl::Status CheckMergePadding(const MergePadding& padding,
                               const data::GraphSchema& schema) {
  if (padding.num_nodes.size() != schema.nodesets.size() ||
      padding.num_edges.size() != schema.edgesets.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The padding defines ", padding.num_nodes.size(), " node sets and ",
        padding.num_edges.size(), " edge sets, but the schema contains ",
        schema.nodesets.size(), " node sets and ", schema.edgesets.size(),
        " edge sets."));
  }
  for (std::size_t i = 0; i < schema.edgesets.size(); i++) {
    const auto& edgeset = schema.edgesets[i];
    if (padding.num_edges[i].has_value() &&
        (!padding.num_nodes[edgeset.source_nodeset].has_value() ||
         !padding.num_nodes[edgeset.target_nodeset].has_value())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Padding for edge set '", edgeset.name,
          "' requires sentinel nodes on both source and target node sets."));
    }
  }
  return absl::OkStatus();
}

MergeLayout ComputeMergeLayout(
    const std::vector<std::vector<std::size_t>>& graph_num_nodes,
    const std::vector<std::vector<std::size_t>>& graph_num_edges,
    const MergePadding& padding) {
  const auto compute_offsets =
      [](const std::vector<std::vector<std::size_t>>& counts,
         const std::vector<std::optional<std::size_t>>& padded,
         std::vector<std::vector<std::size_t>>* offsets,
         std::vector<std::size_t>* totals) {
        offsets->resize(counts.size());
        totals->resize(counts.size());
        for (std::size_t set_idx = 0; set_idx < counts.size(); set_idx++) {
          auto& set_offsets = (*offsets)[set_idx];
          set_offsets.assign(counts[set_idx].size() + 1, 0);
          for (std::size_t i = 0; i < counts[set_idx].size(); i++) {
            set_offsets[i + 1] = set_offsets[i] + counts[set_idx][i];
          }
          (*totals)[set_idx] = padded[set_idx].value_or(set_offsets.back());
        }
      };
  MergeLayout layout;
  compute_offsets(graph_num_nodes, padding.num_nodes, &layout.node_offsets,
                  &layout.num_nodes);
  compute_offsets(graph_num_edges, padding.num_edges, &layout.edge_offsets,
                  &layout.num_edges);
  return layout;
}

std::optional<PaddingOverflow> FindPaddingOverflow(
    const MergeLayout& layout, const MergePadding& padding) {
  for (std::size_t i = 0; i < layout.node_offsets.size(); i++) {
    const std::size_t required = layout.node_offsets[i].back() + 1;
    if (padding.num_nodes[i].has_value() && *padding.num_nodes[i] < required) {
      return PaddingOverflow{true, static_cast<int>(i), required,
                             *padding.num_nodes[i]};
    }
  }
  for (std::size_t i = 0; i < layout.edge_offsets.size(); i++) {
    const std::size_t required = layout.edge_offsets[i].back();
    if (padding.num_edges[i].has_value() && *padding.num_edges[i] < required) {
      return PaddingOverflow{false, static_cast<int>(i), required,
                             *padding.num_edges[i]};
    }
  }
  return std::nullopt;
}

void FillPaddingEdgeEndpoints(const MergeLayout& layout,
                              const std::size_t nodeset_idx, int64_t* begin,
                              int64_t* const end) {
  const std::size_t num_nodes = layout.num_nodes[nodeset_idx];
  const std::size_t num_real_nodes = layout.node_offsets[nodeset_idx].back();
  DCHECK_GT(num_nodes, num_real_nodes);
  const std::size_t num_sentinels = num_nodes - num_real_nodes;
  const auto last_node = static_cast<int64_t>(num_nodes - 1);
  std::size_t slot = 0;
  for (; begin != end; ++begin) {
    *begin = last_node - static_cast<int64_t>(slot);
    if (++slot == num_sentinels) slot = 0;
  }
}

}  // namespace dgf::transform::merge

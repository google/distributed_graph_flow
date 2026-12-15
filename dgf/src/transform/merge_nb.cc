#include "dgf/src/transform/merge_nb.h"

#include <cstddef>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "dgf/src/data/schema.h"
#include "dgf/src/transform/merge.h"
#include "dgf/src/util/util.h"

namespace dgf::transform::merge {
namespace nb = nanobind;

absl::StatusOr<MergePadding> CreateMergePadding(const data::GraphSchema& schema,
                                                const nb::dict& num_nodes,
                                                const nb::dict& num_edges) {
  MergePadding padding;
  padding.num_nodes.assign(schema.nodesets.size(), std::nullopt);
  padding.num_edges.assign(schema.edgesets.size(), std::nullopt);
  for (const auto [name, value] : num_nodes) {
    DGF_ASSIGN_OR_RETURN(const int idx, GetItem(schema.nodeset_name_to_idx,
                                                nb::cast<std::string>(name)));
    padding.num_nodes[idx] = nb::cast<std::size_t>(value);
  }
  for (const auto [name, value] : num_edges) {
    DGF_ASSIGN_OR_RETURN(const int idx, GetItem(schema.edgeset_name_to_idx,
                                                nb::cast<std::string>(name)));
    padding.num_edges[idx] = nb::cast<std::size_t>(value);
  }
  DGF_RETURN_IF_ERROR(CheckMergePadding(padding, schema));
  return padding;
}

nb::tuple ExportPaddingOverflow(const PaddingOverflow& overflow,
                                const data::GraphSchema& schema) {
  return nb::make_tuple(overflow.is_nodeset,
                        overflow.is_nodeset
                            ? schema.nodesets[overflow.set_idx].name
                            : schema.edgesets[overflow.set_idx].name,
                        overflow.required, overflow.padded);
}

}  // namespace dgf::transform::merge

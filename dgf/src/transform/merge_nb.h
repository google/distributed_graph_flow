// Nanobind helpers for the merging of graphs.
//
// This code can only be called in c++ lib/bin with exception support.

#ifndef DGF_SRC_TRANSFORM_MERGE_NB_H_
#define DGF_SRC_TRANSFORM_MERGE_NB_H_

#include "absl/status/statusor.h"
#include "nanobind/nanobind.h"
#include "dgf/src/data/schema.h"
#include "dgf/src/transform/merge.h"

namespace dgf::transform::merge {

// Creates the padding of the graphs of a schema. num_nodes and num_edges map
// the name of each padded nodeset / edgeset to its padded number of nodes /
// edges.
absl::StatusOr<MergePadding> CreateMergePadding(
    const data::GraphSchema& schema, const nanobind::dict& num_nodes,
    const nanobind::dict& num_edges);

// Exports a padding overflow as (is node set, set name, required number of
// nodes or edges, padded number of nodes or edges).
nanobind::tuple ExportPaddingOverflow(const PaddingOverflow& overflow,
                                      const data::GraphSchema& schema);

}  // namespace dgf::transform::merge

#endif  // DGF_SRC_TRANSFORM_MERGE_NB_H_

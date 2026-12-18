// Reusable Non-nanobind code (i.e. c++ code that can be used without nanobind)
// for the in memory sampler. This code is tested in in_memory_sampler_test.cc
//
// This code can be called from any c++ lib/bin.

#ifndef DGF_SRC_SAMPLING_IN_MEMORY_SAMPLER_H_
#define DGF_SRC_SAMPLING_IN_MEMORY_SAMPLER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "dgf/src/util/random.h"

namespace dgf::sampling::in_memory_sampler {

// Index to encode the index of a node in a sampled graph.
// TODO(gbm): Add control flag.
typedef std::uint32_t SampleIdx;

// Index to encode the index of a node or edge in the in-memory input graph.
typedef std::size_t InputIdx;

// Timestamp type for temporal graphs.
typedef std::int64_t Timestamp;

// Random number generator used by the samplers.
//
// A given seed always leads to the same samples, whatever the platform, the
// build mode (debug or optimized) or the process. For this reason, the absl
// generators (which mix a per-process or per-build salt into the seed) are not
// used here. See `dgf::DeterministicRng`.
//
// Note: The generator cannot be re-seeded in place. Use `MakeRng` to create a
// new (seeded) generator instead.
using Rng = ::dgf::DeterministicRng;

// Creates a random number generator seeded with `seed`.
inline Rng MakeRng(uint64_t seed) { return Rng(seed); }

// Index for fast retrieval of target nodes from source nodes in a directed
// graph. Represents outgoing edges where the `i`-th source node's targets are
// in `target_node_idxs` from index `source_blocks[i]` to
// `source_blocks[i+1]-1`.
//
// TODO(gbm): Should those be arrays? (e.g., numpy or jax array).
// TODO(gbm): Augment structure to support weighted sampling.
struct Empty {};

template <bool HasTimestamp, bool HasEdgeIdx>
struct Edge {
  InputIdx source;
  InputIdx target;
  [[no_unique_address]] std::conditional_t<HasTimestamp, Timestamp, Empty>
      timestamp;
  [[no_unique_address]] std::conditional_t<HasEdgeIdx, InputIdx, Empty>
      edge_idx;
};

struct AdjacencyIndex {
  // `source_blocks[i]` is the start index in `target_node_idxs` for source `i`.
  // Has size `n + 1`, where `n` is the number of source nodes.
  // `source_blocks[n]` equals `target_node_idxs.size()`.
  std::vector<InputIdx> source_blocks;
  // Contains target node indices. Segments `[source_blocks[i],
  // source_blocks[i+1])` are sorted by target node index, or by timestamp and
  // then target node index if `timestamps` is not empty.
  std::vector<InputIdx> target_node_idxs;
  // Parallel array containing edge timestamps, if the edgeset has timestamps.
  // Otherwise, is empty.
  std::vector<Timestamp> timestamps;
  // Parallel array containing edge indices, if edge masking or edge feature
  // tracking is enabled. Otherwise, is empty.
  std::vector<InputIdx> edge_idxs;

  template <bool HasTimestamp, bool HasEdgeIdx>
  static absl::StatusOr<AdjacencyIndex> CreateFromEdgeList(
      std::vector<Edge<HasTimestamp, HasEdgeIdx>>&& edges,
      size_t num_source_nodes, size_t num_target_nodes);

  static AdjacencyIndex CreateEmpty(size_t num_source_nodes,
                                    size_t num_target_nodes);

  // Example
  // =======
  // Suppose the following edges: 0->0, 0->1, 2->3. AdjacencyIndex will be as
  // follow:
  //   source_blocks = {0, 2, 2, 3}
  //   target_node_idxs = {0, 1, 3}
  //
  // Access example
  // ==============
  // The edges+destinations starting from node 'i' can be accessed with:
  //
  // size_t start_idx = source_blocks[i]
  // size_t end_idx = source_blocks[i+1]
  // size_t len = end_idx - start_idx
  // targets = absl::MakeConstSpan(target_node_idxs).subspan(start_idx, len)

  std::span<const InputIdx> Targets(InputIdx source_node) const {
    DCHECK_LT(source_node + 1, source_blocks.size());
    InputIdx start_idx = source_blocks[source_node];
    InputIdx end_idx = source_blocks[source_node + 1];
    DCHECK_LE(start_idx, end_idx);
    DCHECK_LE(end_idx, target_node_idxs.size());
    InputIdx num_neighbors = end_idx - start_idx;
    return absl::MakeConstSpan(target_node_idxs)
        .subspan(start_idx, num_neighbors);
  }

  // Checks if a directed edge exists from `source_node` to `target_node`.
  bool HasEdge(InputIdx source_node, InputIdx target_node) const {
    auto targets = Targets(source_node);
    if (!timestamps.empty()) {
      // The targets are not sorted by node index.
      return std::find(targets.begin(), targets.end(), target_node) !=
             targets.end();
    }
    return std::binary_search(targets.begin(), targets.end(), target_node);
  }

  // Returns a string representation of the AdjacencyIndex for debugging.
  std::string to_string() const {
    auto format_cropped = [](const auto& vec) {
      constexpr size_t kMaxSize = 10;
      std::string result = absl::StrJoin(
          absl::MakeConstSpan(vec).first(std::min(vec.size(), kMaxSize)), ", ");
      if (vec.size() > kMaxSize) {
        absl::StrAppend(&result, ", ...");
      }
      return result;
    };

    return absl::StrCat("AdjacencyIndex(source_blocks=(", source_blocks.size(),
                        ")[", format_cropped(source_blocks),
                        "], target_node_idxs=(", target_node_idxs.size(), ")[",
                        format_cropped(target_node_idxs), "])");
  }

  // Samples up to `num_samples` unique target nodes connected to the given
  // `source_node` uniformly at random without replacement. The sampled target
  // node indices are appended to the `result` vector.
  absl::Status SampleRandomUniform(InputIdx source_node,
                                   std::size_t num_samples,
                                   std::vector<InputIdx>* result, Rng* rng,
                                   InputIdx masked_edge_idx = -1) const;

  // Same as SampleRandomUniform, but appends positions in target_node_idxs
  // (and edge_idxs / timestamps) instead of target node indices.
  absl::Status SampleRandomUniformPositions(
      InputIdx source_node, std::size_t num_samples,
      std::vector<InputIdx>* result, Rng* rng,
      InputIdx masked_edge_idx = -1) const;

  // Samples the first num_samples target nodes connected to the given
  // source_node (in the order of target_node_idxs). The sampled target node
  // indices are appended to the result vector.
  absl::Status SampleFirst(InputIdx source_node, std::size_t num_samples,
                           std::vector<InputIdx>* result,
                           InputIdx masked_edge_idx = -1) const;

  // Same as SampleFirst, but appends positions in target_node_idxs.
  absl::Status SampleFirstPositions(InputIdx source_node,
                                    std::size_t num_samples,
                                    std::vector<InputIdx>* result,
                                    InputIdx masked_edge_idx = -1) const;

  // Samples up to num_samples unique target nodes anterior to
  // seed_timestamp uniformly at random without replacement.
  absl::Status SampleRandomUniformWithTimestamp(InputIdx source_node,
                                                Timestamp seed_timestamp,
                                                std::size_t num_samples,
                                                std::vector<InputIdx>* result,
                                                Rng* rng) const;

  // Same as SampleRandomUniformWithTimestamp, but appends positions in
  // target_node_idxs and supports optional edge masking.
  absl::Status SampleRandomUniformWithTimestampPositions(
      InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
      std::vector<InputIdx>* result, Rng* rng,
      InputIdx masked_edge_idx = -1) const;

  // Samples the first num_samples target nodes anterior to seed_timestamp.
  absl::Status SampleFirstWithTimestamp(InputIdx source_node,
                                        Timestamp seed_timestamp,
                                        std::size_t num_samples,
                                        std::vector<InputIdx>* result) const;

  // Same as SampleFirstWithTimestamp, but appends positions in
  // target_node_idxs and supports optional edge masking.
  absl::Status SampleFirstWithTimestampPositions(
      InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
      std::vector<InputIdx>* result, InputIdx masked_edge_idx = -1) const;

  // Samples the last (i.e., most recent) num_samples target nodes anterior to
  // seed_timestamp. Fails if the index has no timestamps.
  absl::Status SampleLastWithTimestamp(InputIdx source_node,
                                       Timestamp seed_timestamp,
                                       std::size_t num_samples,
                                       std::vector<InputIdx>* result) const;

  // Same as SampleLastWithTimestamp, but appends positions in
  // target_node_idxs and supports optional edge masking.
  absl::Status SampleLastWithTimestampPositions(
      InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
      std::vector<InputIdx>* result, InputIdx masked_edge_idx = -1) const;

 private:
  absl::Status SampleUniformPositionsInRange(InputIdx start_idx,
                                             InputIdx num_neighbors,
                                             std::size_t num_samples,
                                             std::vector<InputIdx>* result,
                                             Rng* rng,
                                             InputIdx masked_edge_idx) const;

  absl::Status SampleFirstPositionsInRange(InputIdx start_idx,
                                           InputIdx num_neighbors,
                                           std::size_t num_samples,
                                           std::vector<InputIdx>* result,
                                           InputIdx masked_edge_idx) const;
};

// How the neighbors are selected among the valid ones during temporal sampling.
enum class TemporalStrategy {
  // Selected uniformly at random.
  kUniform,
  // The most recent ones are selected.
  kLast,
};

// Names of the temporal strategies, as used in the Python API.
inline constexpr std::pair<TemporalStrategy, std::string_view>
    kTemporalStrategyNames[] = {
        {TemporalStrategy::kUniform, "UNIFORM"},
        {TemporalStrategy::kLast, "LAST"},
    };

// Returns the name of a temporal strategy.
std::string_view TemporalStrategyName(TemporalStrategy strategy);

// Returns the temporal strategy with the given name.
absl::StatusOr<TemporalStrategy> ParseTemporalStrategy(std::string_view name);

// Creates map "m" such that "m[string_list[i]] = i".
absl::flat_hash_map<std::string, int> IndexStringValues(
    absl::Span<const std::string> string_list);

// Defines the order of operations for sampling. This C++ struct mirrors the
// `SamplingPlan` class in `config.py` and is used for faster, multi-threaded
// execution.
struct SamplingPlan {
  struct Edge;
  struct Node {
    // Unique & dense identifier of the plan's node.
    int nodeset_idx;
    std::vector<Edge> children;

    // Unique and dense index of the this Node in the sampling plan. Computed by
    // calling "ComputeStepIdx".
    int step_idx = -1;

    // Debug string
    std::string to_string(int indent) const {
      std::string prefix(indent * 2, ' ');
      auto child_formatter = [&](std::string* out, const Edge& child) {
        absl::StrAppend(out, child.to_string(indent + 1));
      };
      std::string children_part =
          children.empty()
              ? "[]"
              : absl::StrCat("[\n",
                             absl::StrJoin(children, ",\n", child_formatter),
                             "\n", prefix, "]");
      return absl::StrCat(prefix, "Node(nodeset_idx=", nodeset_idx,
                          ", children=", children_part, ")");
    }
  };

  struct Edge {
    int edgeset_idx;
    bool reversed;
    std::unique_ptr<Node> node;
    int hop_width;
    TemporalStrategy temporal_strategy = TemporalStrategy::kUniform;

    // Debug string
    std::string to_string(int indent) const {
      std::string prefix(indent * 2, ' ');
      return absl::StrCat(
          prefix, "Edge(edgeset_idx=", edgeset_idx, ", reversed=", reversed,
          ", hop_width=", hop_width,
          temporal_strategy == TemporalStrategy::kUniform
              ? ""
              : absl::StrCat(", temporal_strategy=",
                             TemporalStrategyName(temporal_strategy)),
          ", node=\n", node->to_string(indent + 1), ")");
    }
  };

  std::unique_ptr<Node> root;
  bool with_replacement;
  bool multi_visit;

  // Total number of steps. "step_idx" in "Node" are in [0, num_steps).
  size_t num_steps;

  // Mapping between step index and the corresponding node.
  // Does not own the Node*.
  // Guarantee that "step_to_nodes[i]->step_idx == i".
  std::vector<Node*> step_to_nodes;

  // Assigns unique `step_idx` to each `Node` for efficient lookups. Call only
  // after the plan is fully built.
  void ComputeStepIdx();

  // Returns the Node for a given `step_idx`. Requires `ComputeStepIdx` to have
  // been called before.
  absl::StatusOr<const Node&> StepIdxToNode(int step_idx);

  // Debug string
  std::string to_string() const {
    return absl::StrCat("SamplingPlan(root=\n", root->to_string(0),
                        ",\n  with_replacement=", with_replacement, "\n)");
  }
};

// Traversal semantics of `SampleBuilder::Grow`.
enum class GrowMode {
  // Follows the `with_replacement` and `multi_visit` options of the sampling
  // plan. Used by `Sampler::Sample`.
  kPlan,
  // Sub-graph extraction: Samples without replacement, expands each node at
  // most once per plan step (i.e., `multi_visit=False`), and deduplicates the
  // edges. Used by `Sampler::SubGraph` and `Sampler::MultiSubGraphs`.
  kSubGraph,
};

// Graph indexes and sampling options used to grow samples. Base of the
// nanobind `Sampler`.
struct SamplerIndex {
  struct EdgeSet {
    std::string name;
    int source_nodeset = -1;
    int target_nodeset = -1;
    bool need_forward = false;
    bool need_backward = false;
    bool has_edge_idxs = false;
    std::optional<AdjacencyIndex> forward_index;
    std::optional<AdjacencyIndex> backward_index;
  };

  struct NodeSet {
    std::string name;
    std::size_t num_nodes;
  };

  // Sampling plan i.e. order of the sampling operations.
  SamplingPlan plan_;

  // Per edge-set information indexed by edgeset index.
  std::vector<EdgeSet> edgesets_;

  // Per nodeset-set information indexed by nodeset index.
  std::vector<NodeSet> nodesets_;

  // If true, the sampler runs a deterministic sampling useful for debugging:
  //   - When sampling k unique edges, the k edges comming from the k nodes with
  //   the lowest ids are sampled (and sorted). For edge sets with timestamps,
  //   the k earliest edges are sampled instead.
  bool debug_sampling_ = false;

  int edgeset_to_mask_idx_ = -1;

  // Used to track the nodes already expanded at a given plan step (when
  // `multi_visit=False`). `step_slots_[step_idx]` is the index of the step
  // among the non-leaf steps of the same nodeset, or -1 if the step is a leaf
  // (leaf steps have nothing to expand). `num_step_slots_[nodeset_idx]` is the
  // number of non-leaf steps of the nodeset.
  std::vector<int> step_slots_;
  std::vector<int> num_step_slots_;

  // Computes `step_slots_` and `num_step_slots_`.
  void ComputeStepSlots();
};

// A struct to hold data during the creation of a sample.
struct SampleBuilder {
  struct EdgeSet {
    // The pair of sampled edges (i.e., src/target node index).
    std::vector<std::pair<SampleIdx, SampleIdx>> edges;
    // Original edge indices in the input graph, parallel to edges. Empty when
    // the edge set is indexed without edge indices.
    std::vector<InputIdx> edge_idxs;
  };

  struct NodeSet {
    // Mapping from node idx in the sample to node idx in the original graph.
    std::vector<InputIdx> sampled_node_idx_to_node_idx;
    // Inverse mapping of "sampled_node_idx_to_node_idx".
    // Only used when sampling without replacement.
    absl::flat_hash_map<InputIdx, SampleIdx> node_idx_to_sampled_node_idx;
    // Bitmap of the (non-leaf) plan steps already expanded for each sampled
    // node. Only used when sampling without replacement and without
    // multi-visit. The bit `slot % 64` of `expanded_steps[sampled_node_idx *
    // words_per_node + slot / 64]` is set iff the node was expanded at the step
    // with slot `slot` (see `SamplerIndex::step_slots_`).
    std::vector<uint64_t> expanded_steps;
    int words_per_node = 0;
  };

  // Per edge-set information indexed by edgeset index.
  std::vector<EdgeSet> edgesets;
  // Per nodeset-set information indexed by nodeset index.
  std::vector<NodeSet> nodesets;

  // Cache to avoid heap allocations during recursive sampling.
  // recursion_cache[depth] stores the temporary sampled node indices at that
  // depth.
  std::vector<std::vector<InputIdx>> recursion_cache;

  // Scratch buffer reused across samples when sorting/deduplicating edges with
  // edge indices.
  std::vector<std::tuple<SampleIdx, SampleIdx, InputIdx>> dedup_scratch;

  // Traversal options of the current `Grow` call.
  bool with_replacement = false;
  bool multi_visit = true;
  // If true, the temporal strategies of the plan are ignored (sub-graph
  // extraction).
  bool ignore_temporal_strategy = false;

  // Random number generator. Re-seeded (via `MakeRng`) before each sample.
  Rng rng;

  // Grows a sample from one or multiple seed nodes. With multiple seed nodes,
  // the seed nodes are the first nodes of the sample (in order), and the
  // traversals from the different seed nodes are merged into a single graph.
  absl::Status Grow(const SamplerIndex& index,
                    std::span<const InputIdx> seed_node_idxs,
                    std::optional<Timestamp> seed_timestamp,
                    InputIdx masked_edge_idx, GrowMode mode);

  // Adds a node to the sample and returns its sampled node idx.
  SampleIdx AddNode(NodeSet& nodeset, InputIdx node_idx);

  // Marks a node as expanded for the given step slot. Returns false if the node
  // was already expanded for this slot.
  static bool MarkExpanded(NodeSet& nodeset, SampleIdx sampled_node_idx,
                           int slot);

  absl::Status RecursiveGrow(const SamplerIndex& index,
                             const SamplingPlan::Node& plan_node,
                             InputIdx source_node,
                             SampleIdx source_sampled_node,
                             std::optional<Timestamp> seed_timestamp,
                             InputIdx masked_edge_idx, int depth);
};

// Copies the rows `src[idxs[i]]` into `dst[i]` for i in [begin, end). If
// `idxs` is null, sets the rows of `dst` to zero instead.
struct GatherRowsTask {
  const char* src;
  std::size_t src_num_rows;
  char* dst;
  const InputIdx* idxs;
  std::size_t begin;
  std::size_t end;
  std::size_t row_bytes;
};

// Runs a gathering task. Returns false if an index is out of bounds.
bool GatherRows(const GatherRowsTask& task);

// Splits the gathering of `num_idxs` rows into `dst`, followed by the zeroing
// of the remaining `num_dst_rows - num_idxs` rows, into tasks of at most
// `rows_per_task` rows.
void AppendGatherRowsTasks(const char* src, std::size_t src_num_rows,
                           const InputIdx* idxs, std::size_t num_idxs,
                           char* dst, std::size_t num_dst_rows,
                           std::size_t row_bytes, std::size_t rows_per_task,
                           std::vector<GatherRowsTask>* tasks);

}  // namespace dgf::sampling::in_memory_sampler

#endif  // DGF_SRC_SAMPLING_IN_MEMORY_SAMPLER_H_

#include "dgf/src/sampling/in_memory_sampler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/distributions.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "dgf/src/util/util.h"

namespace dgf::sampling::in_memory_sampler {
namespace {

// Random-access iterator yielding consecutive indices starting at value.
class CountingIterator {
 public:
  using iterator_category = std::random_access_iterator_tag;
  using value_type = InputIdx;
  using difference_type = std::ptrdiff_t;
  using pointer = const InputIdx*;
  using reference = InputIdx;

  explicit CountingIterator(InputIdx value = 0) : value_(value) {}

  InputIdx operator*() const { return value_; }
  InputIdx operator[](difference_type n) const { return value_ + n; }
  CountingIterator& operator++() {
    value_++;
    return *this;
  }
  CountingIterator operator++(int) {
    CountingIterator copy = *this;
    value_++;
    return copy;
  }
  CountingIterator& operator--() {
    value_--;
    return *this;
  }
  CountingIterator operator--(int) {
    CountingIterator copy = *this;
    value_--;
    return copy;
  }
  CountingIterator& operator+=(difference_type n) {
    value_ += n;
    return *this;
  }
  CountingIterator& operator-=(difference_type n) {
    value_ -= n;
    return *this;
  }
  friend CountingIterator operator+(CountingIterator it, difference_type n) {
    return CountingIterator(it.value_ + n);
  }
  friend CountingIterator operator+(difference_type n, CountingIterator it) {
    return CountingIterator(it.value_ + n);
  }
  friend CountingIterator operator-(CountingIterator it, difference_type n) {
    return CountingIterator(it.value_ - n);
  }
  friend difference_type operator-(CountingIterator a, CountingIterator b) {
    return static_cast<difference_type>(a.value_) -
           static_cast<difference_type>(b.value_);
  }
  friend bool operator==(CountingIterator a, CountingIterator b) {
    return a.value_ == b.value_;
  }
  friend bool operator!=(CountingIterator a, CountingIterator b) {
    return a.value_ != b.value_;
  }
  friend bool operator<(CountingIterator a, CountingIterator b) {
    return a.value_ < b.value_;
  }
  friend bool operator<=(CountingIterator a, CountingIterator b) {
    return a.value_ <= b.value_;
  }
  friend bool operator>(CountingIterator a, CountingIterator b) {
    return a.value_ > b.value_;
  }
  friend bool operator>=(CountingIterator a, CountingIterator b) {
    return a.value_ >= b.value_;
  }

 private:
  InputIdx value_;
};

template <typename T>
bool GatherTypedRows(const GatherRowsTask& task) {
  const T* src = reinterpret_cast<const T*>(task.src);
  T* dst = reinterpret_cast<T*>(task.dst);
  for (std::size_t i = task.begin; i < task.end; i++) {
    const InputIdx j = task.idxs[i];
    if (j >= task.src_num_rows) return false;
    dst[i] = src[j];
  }
  return true;
}

// Appends num_samples distinct positions sampled uniformly at random without
// replacement from [start_idx, start_idx + num_candidates). Requires
// num_samples < num_candidates.
//
// The cost is O(num_samples) when num_samples is small compared to
// num_candidates (e.g., sampling the neighbors of a high-degree node), and
// O(num_candidates) otherwise.
void SampleDistinctPositions(const InputIdx start_idx,
                             const std::size_t num_candidates,
                             const std::size_t num_samples,
                             std::vector<InputIdx>* result, Rng* rng) {
  DCHECK_LT(num_samples, num_candidates);
  if (num_samples * 2 >= num_candidates) {
    // Selection sampling. O(num_candidates) = O(num_samples).
    std::sample(CountingIterator(start_idx),
                CountingIterator(start_idx + num_candidates),
                std::back_inserter(*result), num_samples, *rng);
  } else if (num_samples < 16) {
    // Rejection sampling with a linear scan for duplicates.
    size_t selected_indices[16];
    for (size_t i = 0; i < num_samples; i++) {
      while (true) {
        size_t idx = absl::Uniform<size_t>(*rng, 0, num_candidates);
        bool duplicate = false;
        for (size_t j = 0; j < i; j++) {
          if (selected_indices[j] == idx) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) {
          selected_indices[i] = idx;
          result->push_back(start_idx + idx);
          break;
        }
      }
    }
  } else {
    // Rejection sampling with a hash set for duplicates. Since less than half
    // of the candidates are selected, each draw succeeds with probability
    // > 1/2.
    absl::flat_hash_set<size_t> selected_indices;
    selected_indices.reserve(num_samples);
    while (selected_indices.size() < num_samples) {
      const size_t idx = absl::Uniform<size_t>(*rng, 0, num_candidates);
      if (selected_indices.insert(idx).second) {
        result->push_back(start_idx + idx);
      }
    }
  }
}

void PositionsToTargets(const std::vector<InputIdx>& target_node_idxs,
                        std::vector<InputIdx>* positions_in_out) {
  for (InputIdx& value : *positions_in_out) {
    value = target_node_idxs[value];
  }
}

absl::Status ValidateSourceNode(const InputIdx source_node,
                                const std::vector<InputIdx>& source_blocks) {
  if (source_blocks.empty() || source_node >= source_blocks.size() - 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The source node idx ", source_node,
        " is out of bounds. Should be lower than ",
        source_blocks.empty() ? 0 : source_blocks.size() - 1));
  }
  return absl::OkStatus();
}

// Samples positions of the neighbors of source_node anterior to seed_timestamp
// with the given temporal strategy.
absl::Status SampleWithTimestampPositions(
    const AdjacencyIndex& edges, const TemporalStrategy strategy,
    const bool debug_sampling, const InputIdx source_node,
    const Timestamp seed_timestamp, const std::size_t num_samples,
    std::vector<InputIdx>* result, Rng* rng, const InputIdx masked_edge_idx) {
  switch (strategy) {
    case TemporalStrategy::kUniform:
      if (debug_sampling) {
        return edges.SampleFirstWithTimestampPositions(
            source_node, seed_timestamp, num_samples, result, masked_edge_idx);
      }
      return edges.SampleRandomUniformWithTimestampPositions(
          source_node, seed_timestamp, num_samples, result, rng,
          masked_edge_idx);
    case TemporalStrategy::kLast:
      return edges.SampleLastWithTimestampPositions(
          source_node, seed_timestamp, num_samples, result, masked_edge_idx);
  }
  return absl::UnimplementedError(absl::StrCat("Temporal strategy ",
                                               TemporalStrategyName(strategy),
                                               " not implemented"));
}

}  // namespace

std::string_view TemporalStrategyName(const TemporalStrategy strategy) {
  for (const auto& [value, name] : kTemporalStrategyNames) {
    if (value == strategy) return name;
  }
  return "UNKNOWN";
}

absl::StatusOr<TemporalStrategy> ParseTemporalStrategy(
    const std::string_view name) {
  for (const auto& [value, value_name] : kTemporalStrategyNames) {
    if (value_name == name) return value;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown temporal strategy \"", name, "\""));
}

absl::Status AdjacencyIndex::SampleUniformPositionsInRange(
    const InputIdx start_idx, const InputIdx num_neighbors,
    const std::size_t num_samples, std::vector<InputIdx>* result, Rng* rng,
    const InputIdx masked_edge_idx) const {
  if (num_neighbors == 0) {
    return absl::OkStatus();
  }

  // Check if there is any masked edge for this node.
  bool has_masked_edge = false;
  if (masked_edge_idx != -1) {
    DGF_STATUS_CHECK(!edge_idxs.empty());
    for (size_t i = 0; i < num_neighbors; i++) {
      if (edge_idxs[start_idx + i] == masked_edge_idx) {
        has_masked_edge = true;
        break;
      }
    }
  }

  if (has_masked_edge) {
    // Count valid neighbors.
    size_t num_valid_neighbors = 0;
    for (size_t i = 0; i < num_neighbors; i++) {
      if (edge_idxs[start_idx + i] != masked_edge_idx) {
        num_valid_neighbors++;
      }
    }

    if (num_valid_neighbors == 0) {
      return absl::OkStatus();  // All neighbors are masked
    }

    if (num_samples >= num_valid_neighbors) {
      // Sample all available valid neighbors.
      result->reserve(result->size() + num_valid_neighbors);
      for (size_t i = 0; i < num_neighbors; i++) {
        if (edge_idxs[start_idx + i] != masked_edge_idx) {
          result->push_back(start_idx + i);
        }
      }
    } else {
      if (num_samples < 16 && num_samples * 2 < num_valid_neighbors) {
        // Fast path for small sample sizes with masking.
        size_t selected_indices[16];
        for (size_t i = 0; i < num_samples; i++) {
          while (true) {
            size_t idx = absl::Uniform<size_t>(*rng, 0, num_neighbors);
            if (edge_idxs[start_idx + idx] == masked_edge_idx) {
              continue;  // Skip masked
            }
            bool duplicate = false;
            for (size_t j = 0; j < i; j++) {
              if (selected_indices[j] == idx) {
                duplicate = true;
                break;
              }
            }
            if (!duplicate) {
              selected_indices[i] = idx;
              result->push_back(start_idx + idx);
              break;
            }
          }
        }
      } else {
        // Fallback to reservoir sampling.
        size_t initial_size = result->size();
        size_t valid_count = 0;
        for (size_t i = 0; i < num_neighbors; i++) {
          if (edge_idxs[start_idx + i] != masked_edge_idx) {
            valid_count++;
            if (result->size() - initial_size < num_samples) {
              result->push_back(start_idx + i);
            } else {
              size_t r = absl::Uniform<size_t>(*rng, 0, valid_count);
              if (r < num_samples) {
                (*result)[initial_size + r] = start_idx + i;
              }
            }
          }
        }
      }
    }
  } else {
    // No masking (or no masked edge found for this node).
    if (num_samples >= num_neighbors) {
      // Sample all available neighbors.
      result->reserve(result->size() + num_neighbors);
      for (size_t i = 0; i < num_neighbors; i++) {
        result->push_back(start_idx + i);
      }
    } else {
      SampleDistinctPositions(start_idx, num_neighbors, num_samples, result,
                              rng);
    }
  }
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleFirstPositionsInRange(
    const InputIdx start_idx, const InputIdx num_neighbors,
    const std::size_t num_samples, std::vector<InputIdx>* result,
    const InputIdx masked_edge_idx) const {
  if (num_neighbors == 0) {
    return absl::OkStatus();
  }
  if (masked_edge_idx != -1) {
    DGF_STATUS_CHECK(!edge_idxs.empty());
    for (size_t i = 0; i < num_neighbors && result->size() < num_samples; i++) {
      if (edge_idxs[start_idx + i] != masked_edge_idx) {
        result->push_back(start_idx + i);
      }
    }
  } else {
    std::size_t count = std::min(num_samples, num_neighbors);
    result->reserve(result->size() + count);
    for (size_t i = 0; i < count; i++) {
      result->push_back(start_idx + i);
    }
  }
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleRandomUniformPositions(
    const InputIdx source_node, const std::size_t num_samples,
    std::vector<InputIdx>* result, Rng* rng, InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(ValidateSourceNode(source_node, source_blocks));
  result->clear();
  const InputIdx start_idx = source_blocks[source_node];
  const InputIdx end_idx = source_blocks[source_node + 1];
  return SampleUniformPositionsInRange(start_idx, end_idx - start_idx,
                                       num_samples, result, rng,
                                       masked_edge_idx);
}

absl::Status AdjacencyIndex::SampleRandomUniform(
    const InputIdx source_node, const std::size_t num_samples,
    std::vector<InputIdx>* result, Rng* rng, InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(SampleRandomUniformPositions(
      source_node, num_samples, result, rng, masked_edge_idx));
  PositionsToTargets(target_node_idxs, result);
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleFirstPositions(
    InputIdx source_node, std::size_t num_samples,
    std::vector<InputIdx>* result, InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(ValidateSourceNode(source_node, source_blocks));
  result->clear();
  const InputIdx start_idx = source_blocks[source_node];
  const InputIdx end_idx = source_blocks[source_node + 1];
  return SampleFirstPositionsInRange(start_idx, end_idx - start_idx,
                                     num_samples, result, masked_edge_idx);
}

absl::Status AdjacencyIndex::SampleFirst(InputIdx source_node,
                                         std::size_t num_samples,
                                         std::vector<InputIdx>* result,
                                         InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(
      SampleFirstPositions(source_node, num_samples, result, masked_edge_idx));
  PositionsToTargets(target_node_idxs, result);
  return absl::OkStatus();
}

absl::flat_hash_map<std::string, int> IndexStringValues(
    absl::Span<const std::string> string_list) {
  absl::flat_hash_map<std::string, int> map;
  for (size_t i = 0; i < string_list.size(); i++) {
    map[string_list[i]] = i;
  }
  return map;
}

AdjacencyIndex AdjacencyIndex::CreateEmpty(const size_t num_source_nodes,
                                           const size_t num_target_nodes) {
  AdjacencyIndex index;
  index.source_blocks.assign(num_source_nodes + 1, 0);
  return index;
}

template <bool HasTimestamp, bool HasEdgeIdx>
absl::StatusOr<AdjacencyIndex> AdjacencyIndex::CreateFromEdgeList(
    std::vector<Edge<HasTimestamp, HasEdgeIdx>>&& edges,
    const size_t num_source_nodes, const size_t num_target_nodes) {
  auto custom_less = [&](const Edge<HasTimestamp, HasEdgeIdx>& a,
                         const Edge<HasTimestamp, HasEdgeIdx>& b) {
    if (a.source != b.source) return a.source < b.source;
    if constexpr (HasTimestamp) {
      if (a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
    }
    if (a.target != b.target) return a.target < b.target;
    if constexpr (HasEdgeIdx) {
      return a.edge_idx < b.edge_idx;
    }
    return false;
  };

  std::sort(edges.begin(), edges.end(), custom_less);

  AdjacencyIndex index;
  index.source_blocks.resize(num_source_nodes + 1);
  index.target_node_idxs.reserve(edges.size());
  if constexpr (HasTimestamp) index.timestamps.reserve(edges.size());
  if constexpr (HasEdgeIdx) index.edge_idxs.reserve(edges.size());

  std::size_t current_source = 0;
  index.source_blocks[0] = 0;
  for (size_t i = 0; i < edges.size(); i++) {
    InputIdx source_node = edges[i].source;
    InputIdx target_node = edges[i].target;
    while (source_node > current_source) {
      index.source_blocks[++current_source] = index.target_node_idxs.size();
    }
    index.target_node_idxs.push_back(target_node);
    if constexpr (HasTimestamp) index.timestamps.push_back(edges[i].timestamp);
    if constexpr (HasEdgeIdx) index.edge_idxs.push_back(edges[i].edge_idx);
  }
  while (current_source < num_source_nodes) {
    index.source_blocks[++current_source] = index.target_node_idxs.size();
  }
  return index;
}

// Explicit instantiations
template absl::StatusOr<AdjacencyIndex> AdjacencyIndex::CreateFromEdgeList<
    false, false>(std::vector<Edge<false, false>>&& edges, size_t, size_t);
template absl::StatusOr<AdjacencyIndex> AdjacencyIndex::CreateFromEdgeList<
    true, false>(std::vector<Edge<true, false>>&& edges, size_t, size_t);
template absl::StatusOr<AdjacencyIndex> AdjacencyIndex::CreateFromEdgeList<
    false, true>(std::vector<Edge<false, true>>&& edges, size_t, size_t);
template absl::StatusOr<AdjacencyIndex> AdjacencyIndex::CreateFromEdgeList<
    true, true>(std::vector<Edge<true, true>>&& edges, size_t, size_t);

void SamplingPlan::ComputeStepIdx() {
  step_to_nodes.clear();
  if (!root) {
    return;
  }
  std::queue<Node*> q;
  q.push(root.get());
  while (!q.empty()) {
    Node* current_node = q.front();
    q.pop();
    current_node->step_idx = step_to_nodes.size();
    step_to_nodes.push_back(current_node);
    for (const auto& edge : current_node->children) {
      if (edge.node) {
        q.push(edge.node.get());
      }
    }
  }
  num_steps = step_to_nodes.size();
}

absl::StatusOr<const SamplingPlan::Node&> SamplingPlan::StepIdxToNode(
    int step_idx) {
  if (step_to_nodes.empty()) {
    return absl::InvalidArgumentError(
        "The sampling plan is empty. Call ComputeStepIdx.");
  }
  if (step_idx < 0 || step_idx >= step_to_nodes.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "step_idx ", step_idx, " is out of bounds. Should be between 0 and ",
        step_to_nodes.size() - 1));
  }
  return *step_to_nodes[step_idx];
}

void SamplerIndex::ComputeStepSlots() {
  step_slots_.assign(plan_.num_steps, -1);
  num_step_slots_.assign(nodesets_.size(), 0);
  for (const SamplingPlan::Node* node : plan_.step_to_nodes) {
    if (!node->children.empty()) {
      step_slots_[node->step_idx] = num_step_slots_[node->nodeset_idx]++;
    }
  }
}

SampleIdx SampleBuilder::AddNode(NodeSet& nodeset, InputIdx node_idx) {
  const SampleIdx sampled_node_idx =
      nodeset.sampled_node_idx_to_node_idx.size();
  nodeset.sampled_node_idx_to_node_idx.push_back(node_idx);
  nodeset.expanded_steps.resize(
      nodeset.expanded_steps.size() + nodeset.words_per_node, 0);
  return sampled_node_idx;
}

bool SampleBuilder::MarkExpanded(NodeSet& nodeset, SampleIdx sampled_node_idx,
                                 int slot) {
  uint64_t& word =
      nodeset.expanded_steps[sampled_node_idx * nodeset.words_per_node +
                             slot / 64];
  const uint64_t mask = uint64_t{1} << (slot % 64);
  if (word & mask) {
    return false;
  }
  word |= mask;
  return true;
}

absl::Status SampleBuilder::RecursiveGrow(
    const SamplerIndex& index, const SamplingPlan::Node& plan_node,
    InputIdx source_node, SampleIdx source_sampled_node,
    std::optional<Timestamp> seed_timestamp, InputIdx masked_edge_idx,
    int depth) {
  DGF_STATUS_CHECK(depth < recursion_cache.size());
  auto& cache_positions = recursion_cache[depth];
  cache_positions.clear();

  for (const auto& plan_edge : plan_node.children) {
    // Get the edge data to sample from.
    const SamplerIndex::EdgeSet& edgeset =
        index.edgesets_[plan_edge.edgeset_idx];
    const std::optional<AdjacencyIndex>& edges =
        plan_edge.reversed ? edgeset.backward_index : edgeset.forward_index;
    DGF_STATUS_CHECK(edges.has_value());

    InputIdx current_masked_edge_idx = -1;
    if (plan_edge.edgeset_idx == index.edgeset_to_mask_idx_) {
      current_masked_edge_idx = masked_edge_idx;
    }

    // Sample target edge positions.
    if (seed_timestamp.has_value()) {
      DGF_RETURN_IF_ERROR(SampleWithTimestampPositions(
          *edges, plan_edge.temporal_strategy, index.debug_sampling_,
          source_node, *seed_timestamp, plan_edge.hop_width, &cache_positions,
          &rng, current_masked_edge_idx));
    } else {
      if (!ignore_temporal_strategy &&
          plan_edge.temporal_strategy != TemporalStrategy::kUniform) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Temporal strategy ",
            TemporalStrategyName(plan_edge.temporal_strategy),
            " requires temporal sampling (i.e., seed timestamps)"));
      }

      if (index.debug_sampling_) {
        DGF_RETURN_IF_ERROR(edges->SampleFirstPositions(
            source_node, plan_edge.hop_width, &cache_positions,
            current_masked_edge_idx));
      } else {
        DGF_RETURN_IF_ERROR(edges->SampleRandomUniformPositions(
            source_node, plan_edge.hop_width, &cache_positions, &rng,
            current_masked_edge_idx));
      }
    }

    // Recursively sample the sub-nodes.
    const SamplingPlan::Node& target_plan_node = *plan_edge.node;
    auto& sample_target_nodeset = nodesets[target_plan_node.nodeset_idx];
    auto& sample_edgeset = edgesets[plan_edge.edgeset_idx];
    const bool record_edge_idxs = !edges->edge_idxs.empty();
    // -1 if the target step is a leaf i.e. there is nothing to expand.
    const int step_slot = index.step_slots_[target_plan_node.step_idx];

    const auto add_edge = [&](SampleIdx src, SampleIdx trg, InputIdx pos) {
      if (!plan_edge.reversed) {
        sample_edgeset.edges.push_back({src, trg});
      } else {
        sample_edgeset.edges.push_back({trg, src});
      }
      if (record_edge_idxs) {
        sample_edgeset.edge_idxs.push_back(edges->edge_idxs[pos]);
      }
    };

    for (const InputIdx pos : cache_positions) {
      const InputIdx target_node = edges->target_node_idxs[pos];
      // Record the target node and create/reuse a sampled node.
      bool recurse = step_slot >= 0;

      SampleIdx target_sampled_node;
      if (!with_replacement) {
        // Sampling without replacement.
        // Note: The new sampled node idx is the number of sampled nodes (and
        // not the size of the map) since a seed node can be repeated.
        auto [target_sampled_node_it, inserted] =
            sample_target_nodeset.node_idx_to_sampled_node_idx.try_emplace(
                target_node,
                sample_target_nodeset.sampled_node_idx_to_node_idx.size());
        target_sampled_node = target_sampled_node_it->second;
        add_edge(source_sampled_node, target_sampled_node, pos);

        if (inserted) {
          AddNode(sample_target_nodeset, target_node);
        }

        if (!multi_visit && recurse) {
          // Further expand the node iff it was not already expanded at this
          // plan step. Note that the same node can be expanded multiple
          // times through different plan steps.
          recurse = MarkExpanded(sample_target_nodeset, target_sampled_node,
                                 step_slot);
        }

      } else {
        // Sampling with replacement.
        target_sampled_node = AddNode(sample_target_nodeset, target_node);
        add_edge(source_sampled_node, target_sampled_node, pos);
      }

      // Build the sub-sample.
      if (recurse) {
        DGF_RETURN_IF_ERROR(RecursiveGrow(index, target_plan_node, target_node,
                                          target_sampled_node, seed_timestamp,
                                          masked_edge_idx, depth + 1));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status SampleBuilder::Grow(const SamplerIndex& index,
                                 std::span<const InputIdx> seed_node_idxs,
                                 std::optional<Timestamp> seed_timestamp,
                                 InputIdx masked_edge_idx, GrowMode mode) {
  const bool subgraph = mode == GrowMode::kSubGraph;
  with_replacement = !subgraph && index.plan_.with_replacement;
  multi_visit = !subgraph && index.plan_.multi_visit;
  ignore_temporal_strategy = subgraph;

  // Pre-allocate recursion cache to avoid reallocations during recursion.
  if (recursion_cache.size() < index.plan_.num_steps) {
    recursion_cache.resize(index.plan_.num_steps);
  }

  // Reuse capacity of edgesets and nodesets.
  if (edgesets.size() < index.edgesets_.size()) {
    edgesets.resize(index.edgesets_.size());
  }
  for (auto& es : edgesets) {
    es.edges.clear();
    es.edge_idxs.clear();
  }

  if (nodesets.size() < index.nodesets_.size()) {
    nodesets.resize(index.nodesets_.size());
  }
  const bool track_expanded_steps = !with_replacement && !multi_visit;
  for (std::size_t i = 0; i < nodesets.size(); i++) {
    auto& ns = nodesets[i];
    ns.sampled_node_idx_to_node_idx.clear();
    ns.node_idx_to_sampled_node_idx.clear();
    ns.expanded_steps.clear();
    ns.words_per_node =
        track_expanded_steps ? (index.num_step_slots_[i] + 63) / 64 : 0;
  }

  // Record the seed nodes as the first sampled nodes.
  const SamplingPlan::Node& root = *index.plan_.root;
  auto& seed_nodeset = nodesets[root.nodeset_idx];
  const std::size_t num_seed_nodeset_nodes =
      index.nodesets_[root.nodeset_idx].num_nodes;
  for (const InputIdx seed_node_idx : seed_node_idxs) {
    if (seed_node_idx >= num_seed_nodeset_nodes) {
      return absl::InvalidArgumentError(
          absl::StrCat("Seed node idx ", seed_node_idx,
                       " is out of bounds. Should be lower than ",
                       num_seed_nodeset_nodes, "."));
    }
    const SampleIdx sample_seed_node_idx = AddNode(seed_nodeset, seed_node_idx);
    if (!with_replacement) {
      // Note: If a seed node is repeated, the last occurrence is used.
      seed_nodeset.node_idx_to_sampled_node_idx[seed_node_idx] =
          sample_seed_node_idx;
    }
  }

  // Recursive transversal.
  for (std::size_t i = 0; i < seed_node_idxs.size(); i++) {
    const InputIdx seed_node_idx = seed_node_idxs[i];
    const SampleIdx sample_seed_node_idx =
        with_replacement
            ? static_cast<SampleIdx>(i)
            : seed_nodeset.node_idx_to_sampled_node_idx[seed_node_idx];
    DGF_RETURN_IF_ERROR(RecursiveGrow(index, root, seed_node_idx,
                                      sample_seed_node_idx, seed_timestamp,
                                      masked_edge_idx,
                                      /*depth=*/0));
  }

  // Deduplicate the edges. Without replacement, the same edge can be reached
  // several times (e.g., from both of its nodes when `reverse=True`).
  // Note: We also sort edges in debug mode.
  const bool dedup_edges = !with_replacement;
  if (dedup_edges || index.debug_sampling_) {
    for (auto& sampled_edgeset : edgesets) {
      if (sampled_edgeset.edge_idxs.empty()) {
        std::sort(sampled_edgeset.edges.begin(), sampled_edgeset.edges.end());
        if (dedup_edges) {
          sampled_edgeset.edges.erase(std::unique(sampled_edgeset.edges.begin(),
                                                  sampled_edgeset.edges.end()),
                                      sampled_edgeset.edges.end());
        }
      } else {
        // Keep edge indices aligned with edges; when deduplicating parallel
        // edges, keep the one with the smallest original edge index.
        DGF_STATUS_CHECK(sampled_edgeset.edge_idxs.size() ==
                         sampled_edgeset.edges.size());
        const std::size_t n = sampled_edgeset.edges.size();
        dedup_scratch.clear();
        dedup_scratch.reserve(n);
        for (std::size_t i = 0; i < n; i++) {
          dedup_scratch.emplace_back(sampled_edgeset.edges[i].first,
                                     sampled_edgeset.edges[i].second,
                                     sampled_edgeset.edge_idxs[i]);
        }
        std::sort(dedup_scratch.begin(), dedup_scratch.end());
        if (dedup_edges) {
          dedup_scratch.erase(
              std::unique(dedup_scratch.begin(), dedup_scratch.end(),
                          [](const auto& a, const auto& b) {
                            return std::get<0>(a) == std::get<0>(b) &&
                                   std::get<1>(a) == std::get<1>(b);
                          }),
              dedup_scratch.end());
        }
        sampled_edgeset.edges.resize(dedup_scratch.size());
        sampled_edgeset.edge_idxs.resize(dedup_scratch.size());
        for (std::size_t i = 0; i < dedup_scratch.size(); i++) {
          sampled_edgeset.edges[i] = {std::get<0>(dedup_scratch[i]),
                                      std::get<1>(dedup_scratch[i])};
          sampled_edgeset.edge_idxs[i] = std::get<2>(dedup_scratch[i]);
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleRandomUniformWithTimestampPositions(
    const InputIdx source_node, Timestamp seed_timestamp,
    const std::size_t num_samples, std::vector<InputIdx>* result, Rng* rng,
    InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(ValidateSourceNode(source_node, source_blocks));
  result->clear();

  if (timestamps.empty()) {
    return SampleRandomUniformPositions(source_node, num_samples, result, rng,
                                        masked_edge_idx);
  }

  const InputIdx start_idx = source_blocks[source_node];
  const InputIdx end_idx = source_blocks[source_node + 1];
  auto first_time = timestamps.begin() + start_idx;
  auto last_time = timestamps.begin() + end_idx;
  auto end_valid_it = std::upper_bound(first_time, last_time, seed_timestamp);
  const InputIdx num_neighbors = std::distance(first_time, end_valid_it);

  return SampleUniformPositionsInRange(start_idx, num_neighbors, num_samples,
                                       result, rng, masked_edge_idx);
}

absl::Status AdjacencyIndex::SampleRandomUniformWithTimestamp(
    const InputIdx source_node, Timestamp seed_timestamp,
    const std::size_t num_samples, std::vector<InputIdx>* result,
    Rng* rng) const {
  DGF_RETURN_IF_ERROR(SampleRandomUniformWithTimestampPositions(
      source_node, seed_timestamp, num_samples, result, rng));
  PositionsToTargets(target_node_idxs, result);
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleFirstWithTimestampPositions(
    InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
    std::vector<InputIdx>* result, InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(ValidateSourceNode(source_node, source_blocks));
  result->clear();

  if (timestamps.empty()) {
    return SampleFirstPositions(source_node, num_samples, result,
                                masked_edge_idx);
  }

  const InputIdx start_idx = source_blocks[source_node];
  const InputIdx end_idx = source_blocks[source_node + 1];
  auto first_time = timestamps.begin() + start_idx;
  auto last_time = timestamps.begin() + end_idx;
  auto end_valid_it = std::upper_bound(first_time, last_time, seed_timestamp);
  const InputIdx num_neighbors = std::distance(first_time, end_valid_it);

  return SampleFirstPositionsInRange(start_idx, num_neighbors, num_samples,
                                     result, masked_edge_idx);
}

absl::Status AdjacencyIndex::SampleFirstWithTimestamp(
    InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
    std::vector<InputIdx>* result) const {
  DGF_RETURN_IF_ERROR(SampleFirstWithTimestampPositions(
      source_node, seed_timestamp, num_samples, result));
  PositionsToTargets(target_node_idxs, result);
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleLastWithTimestampPositions(
    InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
    std::vector<InputIdx>* result, InputIdx masked_edge_idx) const {
  DGF_RETURN_IF_ERROR(ValidateSourceNode(source_node, source_blocks));
  if (timestamps.size() != target_node_idxs.size()) {
    return absl::InvalidArgumentError(
        "The LAST temporal strategy requires edges with timestamps.");
  }
  result->clear();

  const InputIdx start_idx = source_blocks[source_node];
  const InputIdx end_idx = source_blocks[source_node + 1];
  const auto first_time = timestamps.begin() + start_idx;
  const auto end_valid_it = std::upper_bound(
      first_time, timestamps.begin() + end_idx, seed_timestamp);
  const std::size_t num_valid = std::distance(first_time, end_valid_it);
  if (num_valid == 0) {
    return absl::OkStatus();
  }

  if (masked_edge_idx != -1) {
    DGF_STATUS_CHECK(!edge_idxs.empty());
    result->reserve(std::min(num_samples, num_valid));
    for (std::size_t offset = num_valid;
         offset > 0 && result->size() < num_samples; offset--) {
      const InputIdx pos = start_idx + offset - 1;
      if (edge_idxs[pos] != masked_edge_idx) {
        result->push_back(pos);
      }
    }
    std::reverse(result->begin(), result->end());
  } else {
    const std::size_t count = std::min(num_samples, num_valid);
    result->reserve(count);
    const InputIdx begin_pos = start_idx + num_valid - count;
    for (std::size_t i = 0; i < count; i++) {
      result->push_back(begin_pos + i);
    }
  }
  return absl::OkStatus();
}

absl::Status AdjacencyIndex::SampleLastWithTimestamp(
    InputIdx source_node, Timestamp seed_timestamp, std::size_t num_samples,
    std::vector<InputIdx>* result) const {
  DGF_RETURN_IF_ERROR(SampleLastWithTimestampPositions(
      source_node, seed_timestamp, num_samples, result));
  PositionsToTargets(target_node_idxs, result);
  return absl::OkStatus();
}

bool GatherRows(const GatherRowsTask& task) {
  if (task.idxs == nullptr) {
    std::memset(task.dst + task.begin * task.row_bytes, 0,
                (task.end - task.begin) * task.row_bytes);
    return true;
  }
  switch (task.row_bytes) {
    case 8:
      return GatherTypedRows<int64_t>(task);
    case 4:
      return GatherTypedRows<int32_t>(task);
    case 2:
      return GatherTypedRows<int16_t>(task);
    case 1:
      return GatherTypedRows<int8_t>(task);
    default:
      for (std::size_t i = task.begin; i < task.end; i++) {
        const InputIdx j = task.idxs[i];
        if (j >= task.src_num_rows) return false;
        std::memcpy(task.dst + i * task.row_bytes,
                    task.src + j * task.row_bytes, task.row_bytes);
      }
      return true;
  }
}

void AppendGatherRowsTasks(const char* src, const std::size_t src_num_rows,
                           const InputIdx* idxs, const std::size_t num_idxs,
                           char* dst, const std::size_t num_dst_rows,
                           const std::size_t row_bytes,
                           const std::size_t rows_per_task,
                           std::vector<GatherRowsTask>* tasks) {
  DCHECK_GT(rows_per_task, 0);
  for (std::size_t begin = 0; begin < num_idxs; begin += rows_per_task) {
    tasks->push_back({src, src_num_rows, dst, idxs, begin,
                      std::min(num_idxs, begin + rows_per_task), row_bytes});
  }
  for (std::size_t begin = num_idxs; begin < num_dst_rows;
       begin += rows_per_task) {
    tasks->push_back({src, src_num_rows, dst, /*idxs=*/nullptr, begin,
                      std::min(num_dst_rows, begin + rows_per_task),
                      row_bytes});
  }
}

}  // namespace dgf::sampling::in_memory_sampler

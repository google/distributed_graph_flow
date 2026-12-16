#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"  // IWYU pragma: keep
#include "nanobind/stl/vector.h"  // IWYU pragma: keep
#include "dgf/src/util/concurrency.h"

namespace dgf::transform::normalize_ext {
namespace {

namespace nb = nanobind;
using AnyArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;
using Float1D =
    nb::ndarray<const float, nb::c_contig, nb::shape<-1>, nb::device::cpu>;
using OutArray = nb::ndarray<nb::numpy, float, nb::c_contig>;

constexpr float kClipLimit = 100.0f;

struct Task {
  AnyArray src;
  Float1D quantiles;
  OutArray dst;
  bool mask_non_finite;
};

template <typename T>
void RunLoop(const Task& t) {
  const T* __restrict__ src = static_cast<const T*>(t.src.data());
  float* __restrict__ dst = t.dst.data();
  const float* __restrict__ quantiles = t.quantiles.data();
  const size_t n = t.src.size();
  const size_t num_quantiles = t.quantiles.size();
  const float* inner_begin = quantiles + 1;
  const float* inner_end = quantiles + num_quantiles - 1;
  const float num_buckets = static_cast<float>(num_quantiles - 1);
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const bool mask_non_finite = t.mask_non_finite;

  for (size_t i = 0; i < n; i++) {
    if constexpr (std::is_floating_point_v<T>) {
      // Checked before the conversion to float: Converting a double that does
      // not fit in a float is undefined.
      constexpr T kMaxFloat = std::numeric_limits<float>::max();
      const T x = src[i];
      if (std::isnan(x)) {
        dst[i] = nan_val;
        continue;
      }
      if (x > kMaxFloat || x < -kMaxFloat) {
        // Infinite, or too large for a float.
        dst[i] = mask_non_finite ? nan_val : (x > 0 ? kClipLimit : -kClipLimit);
        continue;
      }
    }
    const float v = static_cast<float>(src[i]);
    const size_t lo = static_cast<size_t>(
        std::upper_bound(inner_begin, inner_end, v) - inner_begin);
    const float width = std::max(quantiles[lo + 1] - quantiles[lo], 1e-12f);
    const float sq =
        ((v - quantiles[lo]) / width + static_cast<float>(lo)) / num_buckets -
        0.5f;
    dst[i] = std::clamp(sq, -kClipLimit, kClipLimit);
  }
}

void ExecuteTask(const Task& t) {
  if (t.src.size() == 0) return;
  const nb::dlpack::dtype dt = t.src.dtype();
  if (dt == nb::dtype<float>()) {
    RunLoop<float>(t);
  } else if (dt == nb::dtype<double>()) {
    RunLoop<double>(t);
  } else if (dt == nb::dtype<int64_t>()) {
    RunLoop<int64_t>(t);
  } else if (dt == nb::dtype<int32_t>()) {
    RunLoop<int32_t>(t);
  }
}

// Converts a value into a C-contiguous float32 array of the same shape.
nb::object AsFloat32(nb::handle value) {
  return nb::module_::import_("numpy").attr("asarray")(
      value, nb::arg("dtype") = "float32", nb::arg("order") = "C");
}

bool IsFastDtype(nb::dlpack::dtype dt) {
  return dt == nb::dtype<float>() || dt == nb::dtype<double>() ||
         dt == nb::dtype<int64_t>() || dt == nb::dtype<int32_t>();
}

Task PrepareTask(nb::handle value, nb::handle quantiles_obj,
                 bool mask_non_finite) {
  AnyArray src;
  if (!nb::try_cast<AnyArray>(value, src) || !IsFastDtype(src.dtype())) {
    src = nb::cast<AnyArray>(AsFloat32(value));
  }
  Float1D quantiles;
  if (!nb::try_cast<Float1D>(quantiles_obj, quantiles)) {
    quantiles = nb::cast<Float1D>(AsFloat32(quantiles_obj));
  }
  if (quantiles.size() < 2) {
    throw nb::value_error("quantiles must contain at least 2 values.");
  }

  std::vector<size_t> shape(src.ndim());
  for (size_t i = 0; i < shape.size(); i++) shape[i] = src.shape(i);
  float* dst_data = new float[src.size()];
  nb::capsule owner(dst_data, [](void* p) noexcept {
    delete[] static_cast<float*>(p);
  });
  OutArray dst(dst_data, shape.size(), shape.data(), owner);
  return Task{std::move(src), std::move(quantiles), std::move(dst),
              mask_non_finite};
}

OutArray SoftQuantileNormalize(nb::object value, nb::object quantiles,
                               bool mask_non_finite) {
  Task task = PrepareTask(value, quantiles, mask_non_finite);
  {
    nb::gil_scoped_release release;
    ExecuteTask(task);
  }
  return std::move(task.dst);
}

std::vector<OutArray> SoftQuantileNormalizeBatch(nb::sequence items,
                                                 bool parallel) {
  std::vector<Task> tasks;
  tasks.reserve(nb::len(items));
  for (nb::handle item : items) {
    auto t = nb::cast<nb::tuple>(item);
    if (t.size() != 3) {
      throw nb::value_error(
          "Each item must be (value, quantiles, mask_non_finite).");
    }
    tasks.push_back(PrepareTask(t[0], t[1], nb::cast<bool>(t[2])));
  }
  if (!tasks.empty()) {
    nb::gil_scoped_release release;
    if (parallel && tasks.size() > 1) {
      // Never destroyed: The threads are used until the process exits.
      static auto* const pool = new util::concurrency::ThreadPool(
          std::clamp<int>(std::thread::hardware_concurrency(), 2, 8));
      util::concurrency::ConcurrentForLoop(
          std::min<size_t>(pool->num_threads() * 4, tasks.size()), pool,
          tasks.size(), [&tasks](size_t, size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) ExecuteTask(tasks[i]);
          });
    } else {
      for (const Task& task : tasks) ExecuteTask(task);
    }
  }
  std::vector<OutArray> results;
  results.reserve(tasks.size());
  for (auto& task : tasks) results.push_back(std::move(task.dst));
  return results;
}

NB_MODULE(normalize_ext, m) {
  m.def("soft_quantile_normalize", &SoftQuantileNormalize, nb::arg("value"),
        nb::arg("quantiles"), nb::arg("mask_non_finite"));
  m.def("soft_quantile_normalize_batch", &SoftQuantileNormalizeBatch,
        nb::arg("items"), nb::arg("parallel") = true);
}

}  // namespace
}  // namespace dgf::transform::normalize_ext

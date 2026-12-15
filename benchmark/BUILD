load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//dgf/src:__subpackages__"],
)

# Libraries
# =========

py_library(
    name = "in_process_io",
    srcs = ["in_process_io.py"],
    deps = [
        ":utils",
        "//dgf",
        "//dgf/src/io:spanner_graph",
        "//dgf/src/io:spanner_graph_in_memory",
        "//dgf/src/io/gcp:bigquery_graph",
    ],
)

py_library(
    name = "bq_parquet_io",
    srcs = ["bq_parquet_io.py"],
    deps = [
        ":utils",
        "//dgf",
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    deps = [],
)

py_library(
    name = "in_process_sampling",
    srcs = ["in_process_sampling.py"],
    deps = [
        ":utils",
        "//dgf",
        "//dgf/src/analyse:padding",
        "//dgf/src/transform:merge",
        "//dgf/src/util:log",
        # numpy dep,
    ],
)

py_library(
    name = "mpnn",
    srcs = ["mpnn.py"],
    deps = [
        ":utils",
        "//dgf",
        "//dgf/src/sampling:config",
        "//dgf/src/util:log",
        # flax:core dep,
        # jax dep,
        # numpy dep,
    ],
)

py_library(
    name = "training_input",
    srcs = ["training_input.py"],
    deps = [
        ":utils",
        "//dgf/src/data:schema",
        "//dgf/src/learning/ten_lines:common",
        "//dgf/src/learning/ten_lines:dataset",
        "//dgf/src/learning/ten_lines:node_prediction_dataset",
        # jax dep,
    ],
)

# Binaries
# ========

py_binary(
    name = "in_process_io_main",
    srcs = ["in_process_io_main.py"],
    deps = [
        ":in_process_io",
        ":utils",
        # "//learning/brain/research/jax:gpu_support",
        # absl:app dep,
        # absl/flags dep,
        "//dgf",
    ],
)

py_binary(
    name = "bq_parquet_io_main",
    srcs = ["bq_parquet_io_main.py"],
    deps = [
        ":bq_parquet_io",
        # absl:app dep,
        # absl/flags dep,
    ],
)

py_library(
    name = "bq_sampling",
    srcs = ["bq_sampling.py"],
    deps = [
        ":utils",
        "//dgf",
        "//dgf/src/io/gcp:bigquery_graph",
        "//dgf/src/io/gcp:bigquery_graph_metadata",
    ],
)

py_binary(
    name = "bq_sampling_main",
    srcs = ["bq_sampling_main.py"],
    deps = [
        ":bq_sampling",
        # absl:app dep,
        # absl/flags dep,
    ],
)

py_library(
    name = "spanner_graph_sampling",
    srcs = ["spanner_graph_sampling.py"],
    deps = [
        ":utils",
        "//dgf",
        "//dgf/src/data:schema",
        "//dgf/src/io/gcp:common",
        "//dgf/src/io/gcp:spanner_graph_metadata",
        "//dgf/src/sampling:spanner_graph_sampler",
    ],
)

py_binary(
    name = "spanner_graph_sampling_main",
    srcs = ["spanner_graph_sampling_main.py"],
    deps = [
        ":spanner_graph_sampling",
        # absl:app dep,
        # absl/flags dep,
        "//dgf",
        "//dgf/src/io/gcp:spanner_graph",
        "//dgf/src/io/google:spanner_graph",
        "//dgf/src/sampling:spanner_graph_sampler",
        # google/cloud/spanner dep,
    ],
)

py_binary(
    name = "in_process_sampling_main",
    srcs = ["in_process_sampling_main.py"],
    deps = [
        ":in_process_sampling",
        #  "//learning/brain/research/jax:gpu_support",
        # absl:app dep,
        # absl/flags dep,
    ],
)

py_binary(
    name = "mpnn_main",
    srcs = ["mpnn_main.py"],
    deps = [
        ":mpnn",
        # absl:app dep,
        # absl/flags dep,
    ],
)

py_binary(
    name = "training_input_main",
    srcs = ["training_input_main.py"],
    deps = [
        ":training_input",
        ":utils",
        # absl:app dep,
        # absl/flags dep,
        "//dgf",
    ],
)

# Tests
# =====

py_test(
    name = "training_input_test",
    srcs = ["training_input_test.py"],
    deps = [
        ":training_input",
        ":utils",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf",
        "//dgf/src/learning/ten_lines:node_prediction_dataset",
        "//dgf/src/util:gen_test_graph",
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "in_process_io_test",
    srcs = ["in_process_io_test.py"],
    deps = [
        ":in_process_io",
        ":utils",
        # absl/testing:absltest dep,
        "//dgf",
        "//dgf/src/util:gen_test_graph",
    ],
)

py_test(
    name = "in_process_sampling_test",
    srcs = ["in_process_sampling_test.py"],
    deps = [
        ":in_process_sampling",
        # absl/testing:absltest dep,
        "//dgf/src/util:gen_test_graph",
    ],
)

py_test(
    name = "mpnn_test",
    srcs = ["mpnn_test.py"],
    deps = [
        ":mpnn",
        # absl/testing:absltest dep,
        "//dgf",
        # jax dep,
    ],
)

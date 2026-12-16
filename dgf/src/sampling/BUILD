load("@nanobind_bazel//:build_defs.bzl", "nanobind_extension", "nanobind_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = [
        "//:internal_users",
        "//dgf/src:__subpackages__",
    ],
)

# Libraries
# =========

py_library(
    name = "config",
    srcs = ["config.py"],
    deps = [
        # dataclasses_json dep,
        "//dgf/src/data:schema",
        "//dgf/src/util:temporal",
    ],
)

py_library(
    name = "temporal",
    srcs = ["temporal.py"],
    deps = [
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/transform:temporal",
        "//dgf/src/util:temporal",
        # numpy dep,
    ],
)

py_library(
    name = "in_memory_sampler",
    srcs = ["in_memory_sampler.py"],
    deps = [
        ":_in_memory_sampler_ext",
        ":config",
        ":temporal",
        "//dgf/src/data:in_memory_graph",  # buildcleaner: keep
        "//dgf/src/data:padding",
        "//dgf/src/data:schema",
        "//dgf/src/transform:merge",
        "//dgf/src/util:temporal",
        # numpy dep,
    ],
)

cc_library(
    name = "in_memory_sampler_cc",
    srcs = ["in_memory_sampler.cc"],
    hdrs = ["in_memory_sampler.h"],
    deps = [
        "//dgf/src/util",
        "//dgf/src/util:random",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

py_library(
    name = "beam_semi_distributed_sampler",
    srcs = ["beam_semi_distributed_sampler.py"],
    deps = [
        # apache_beam dep,
        "//dgf/src/data:distributed_graph",
        "//dgf/src/util/weak_dep:weak_dep_apache_beam",
    ],
)

py_library(
    name = "beam_semi_distributed_sampler_v1",
    srcs = ["beam_semi_distributed_sampler_v1.py"],
    deps = [
        ":config",
        ":in_memory_sampler",
        # apache_beam dep,
        "//dgf/src/data:distributed_graph",
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/util/weak_dep:weak_dep_apache_beam",
        # numpy dep,
    ],
)

py_library(
    name = "beam_semi_distributed_sampler_v2",
    srcs = ["beam_semi_distributed_sampler_v2.py"],
    deps = [
        ":config",
        ":in_memory_sampler",
        # apache_beam dep,
        # apache_beam/utils:low_level dep,
        "//dgf/src/data:distributed_graph",
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:feature_format",
        "//dgf/src/io:graph_in_beam",
        "//dgf/src/io:graph_in_memory",
        "//dgf/src/io:schema",
        "//dgf/src/transform:schema",
        "//dgf/src/util/weak_dep:weak_dep_apache_beam",
        # numpy dep,
    ],
)

nanobind_library(
    name = "in_memory_sampler_nb",
    srcs = ["in_memory_sampler_nb.cc"],
    hdrs = ["in_memory_sampler_nb.h"],
    linkstatic = True,
    deps = [
        ":in_memory_sampler_cc",
        "//dgf/src/data:schema_cc",
        "//dgf/src/util",
        "//dgf/src/util:nanobind_util",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

# Nanobind
# =========
nanobind_extension(
    name = "_in_memory_sampler_ext",
    srcs = ["in_memory_sampler_ext.cc"],
    # TODO(gbm): Enable those copts externally.
    # copts = [
    #     "-fexceptions",
    #     "-fno-strict-aliasing",
    # ],
    deps = [
        ":in_memory_sampler_cc",
        ":in_memory_sampler_nb",
        "//dgf/src/data:schema_cc",
        "//dgf/src/data:schema_nb",
        "//dgf/src/transform:merge_cc",
        "//dgf/src/transform:merge_nb",
        "//dgf/src/util",
        "//dgf/src/util:concurrency",
        "//dgf/src/util:nanobind_util",
        "//dgf/src/util:status_caster",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

# Test
# =========

py_test(
    name = "config_test",
    srcs = ["config_test.py"],
    deps = [
        ":config",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:schema",
    ],
)

py_test(
    name = "in_memory_sampler_test",
    srcs = ["in_memory_sampler_test.py"],
    deps = [
        ":_in_memory_sampler_ext",
        ":config",
        ":in_memory_sampler",
        ":temporal",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:padding",
        "//dgf/src/data:schema",
        "//dgf/src/transform:merge",
        "//dgf/src/transform:temporal",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:schema_util",
        "//dgf/src/util:test_util",
        # numpy dep,
    ],
)

py_test(
    name = "temporal_test",
    srcs = ["temporal_test.py"],
    deps = [
        ":temporal",
        # absl/testing:absltest dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/util:schema_util",
        "//dgf/src/util:temporal",
        # numpy dep,
    ],
)

cc_test(
    name = "in_memory_sampler_cc_test",
    srcs = ["in_memory_sampler_test.cc"],
    deps = [
        ":in_memory_sampler_cc",
        "//dgf/src/util",
        "//dgf/src/util:test_util_cc",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest_main",
    ],
)

py_test(
    name = "beam_semi_distributed_sampler_test",
    srcs = ["beam_semi_distributed_sampler_test.py"],
    deps = [
        ":beam_semi_distributed_sampler",
        # absl/testing:absltest dep,
        # apache_beam dep,
        "//dgf/src/io:hgraph_in_beam",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:test_util",
    ],
)

py_test(
    name = "beam_semi_distributed_sampler_v1_test",
    srcs = ["beam_semi_distributed_sampler_v1_test.py"],
    deps = [
        ":beam_semi_distributed_sampler",
        ":beam_semi_distributed_sampler_v1",
        ":config",
        ":in_memory_sampler",
        # absl/testing:absltest dep,
        # apache_beam dep,
        "//dgf/src/io:hgraph_in_beam",
        "//dgf/src/io:tf_graph_sample",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:test_util",
    ],
)

py_test(
    name = "beam_semi_distributed_sampler_v2_test",
    srcs = ["beam_semi_distributed_sampler_v2_test.py"],
    deps = [
        ":beam_semi_distributed_sampler",
        ":beam_semi_distributed_sampler_v2",
        ":config",
        ":in_memory_sampler",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        # apache_beam dep,
        "//dgf/src/data:distributed_graph",
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:graph_in_beam",
        "//dgf/src/io:tf_graph_sample",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:test_util",
        # numpy dep,
    ],
)

py_library(
    name = "spanner_graph_sampler",
    srcs = ["spanner_graph_sampler.py"],
    deps = [
        ":config",
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:spanner_graph",
        "//dgf/src/io/gcp:common",
        "//dgf/src/io/gcp:spanner_graph_metadata",
        # numpy dep,
    ],
)

py_test(
    name = "spanner_graph_sampler_test",
    srcs = ["spanner_graph_sampler_test.py"],
    data = ["//test_data"],
    deps = [
        ":config",
        ":spanner_graph_sampler",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:spanner_graph",
        "//dgf/src/io/gcp:spanner_graph_metadata",
        "//dgf/src/util:schema_util",
        "//dgf/src/util:test_util",
        # numpy dep,
    ],
)

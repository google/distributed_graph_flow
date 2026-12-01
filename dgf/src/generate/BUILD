load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")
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
    name = "graphs",
    srcs = ["graphs.py"],
    type_checking = True,
    deps = [
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:feature_format",
        "//dgf/src/io:tf_graph_sample",
        "//dgf/src/sampling:config",
        "//dgf/src/validate:in_memory_graph",
        # numpy dep,
        # tqdm dep,
    ],
)

py_library(
    name = "signals",
    srcs = ["signals.py"],
    type_checking = True,
    deps = [
        # numpy dep,
    ],
)

py_library(
    name = "gen_temporal_alert_graph",
    srcs = ["gen_temporal_alert_graph.py"],
    type_checking = True,
    visibility = ["//dgf:__subpackages__"],
    deps = [
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:graph_in_memory",
        "//dgf/src/validate:in_memory_graph",
        # numpy dep,
    ],
)

# Test
# =========

py_test(
    name = "graphs_test",
    srcs = ["graphs_test.py"],
    type_checking = True,
    deps = [
        ":graphs",
        # absl/testing:absltest dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/io:tf_graph_sample",
        "//dgf/src/sampling:config",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/validate:in_memory_graph",
    ],
)

py_library(
    name = "edge_neighbor_generator",
    srcs = ["edge_neighbor_generator.py"],
    type_checking = True,
    deps = [
        # dataclasses_json dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/sampling:in_memory_sampler",
        "//dgf/src/util:dataclass_registry",
        # numpy dep,
    ],
)

py_library(
    name = "gen_temporal_alert_graph_main",
    srcs = ["gen_temporal_alert_graph_main.py"],
    type_checking = True,
)

py_test(
    name = "edge_neighbor_generator_test",
    srcs = ["edge_neighbor_generator_test.py"],
    type_checking = True,
    deps = [
        ":edge_neighbor_generator",
        # absl/testing:absltest dep,
        # dataclasses_json dep,
        "//dgf/src/sampling:config",
        "//dgf/src/sampling:in_memory_sampler",
        "//dgf/src/util:gen_test_graph",
        # numpy dep,
    ],
)

py_test(
    name = "signals_test",
    srcs = ["signals_test.py"],
    type_checking = True,
    deps = [
        ":signals",
        # absl/testing:absltest dep,
        # numpy dep,
    ],
)

py_test(
    name = "gen_temporal_alert_graph_test",
    srcs = ["gen_temporal_alert_graph_test.py"],
    type_checking = True,
    deps = [
        ":gen_temporal_alert_graph",
        # absl/testing:absltest dep,
        "//dgf/src/io:graph_in_memory",
        "//dgf/src/util:filesystem",
        "//dgf/src/validate:in_memory_graph",
        # numpy dep,
    ],
)

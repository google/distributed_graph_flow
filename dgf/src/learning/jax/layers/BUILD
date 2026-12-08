load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = [
        "//:internal_users",
        "//dgf:__subpackages__",
    ],
)

# Library
# =====

py_library(
    name = "all",
    srcs = ["all.py"],
    deps = [
        ":classification",
        ":graph_attention",
        ":graphdae",
        ":graphmae",
        ":hetero_gnn",
        ":hetero_graph_attention_network",
        ":homo_gnn_sparse_deferred",
        ":mlp",
        ":preprocess",
        ":regression",
        ":residual_mlp",
        ":standard",
        ":timeseries_cnn",
        ":timeseries_transformer",
    ],
)

py_library(
    name = "mlp",
    srcs = ["mlp.py"],
    deps = [
        # absl/logging dep,
        # chex dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "timeseries_cnn",
    srcs = ["timeseries_cnn.py"],
    deps = [
        ":registry",
        ":standard",
        # dataclasses_json dep,
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "timeseries_transformer",
    srcs = ["timeseries_transformer.py"],
    deps = [
        ":registry",
        ":standard",
        # dataclasses_json dep,
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "preprocess",
    srcs = ["preprocess.py"],
    deps = [
        ":message_passing_ops",
        ":registry",
        ":standard",
        ":timeseries_cnn",
        # dataclasses_json dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        "//dgf/src/transform:homogenize",
        "//dgf/src/util:log",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "residual_mlp",
    srcs = ["residual_mlp.py"],
    deps = [
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "classification",
    srcs = ["classification.py"],
    deps = [
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "registry",
    srcs = ["registry.py"],
    deps = ["//dgf/src/util:dataclass_registry"],
)

py_library(
    name = "graph_masking",
    srcs = ["graph_masking.py"],
    deps = [
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "message_passing_ops",
    srcs = ["message_passing_ops.py"],
    deps = [
        "//dgf/src/learning/jax:common",
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "graph_attention",
    srcs = ["graph_attention.py"],
    deps = [
        ":message_passing_ops",
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "graphmae",
    srcs = ["graphmae.py"],
    deps = [
        ":graph_masking",
        ":hetero_gnn",
        ":registry",
        ":standard",
        # dataclasses_json dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "graphdae",
    srcs = ["graphdae.py"],
    deps = [
        ":graph_masking",
        ":graphmae",
        ":hetero_gnn",
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/analyse:schema",
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        "//dgf/src/util:log",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "hetero_gnn",
    srcs = ["hetero_gnn.py"],
    deps = [
        ":graph_attention",
        ":message_passing_ops",
        ":registry",
        ":standard",
        # dataclasses_json dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

py_library(
    name = "hetero_graph_attention_network",
    srcs = ["hetero_graph_attention_network.py"],
    deps = [
        ":graph_attention",
        ":hetero_gnn",
        ":registry",
        ":standard",
        # dataclasses_json dep,
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        "//dgf/src/util:log",
    ],
)

py_library(
    name = "homo_gnn_sparse_deferred",
    srcs = ["homo_gnn_sparse_deferred.py"],
    deps = [
        ":mlp",
        # sparse_deferred",
        # sparse_deferred/jax",
        # sparse_deferred/nn:edges",
        # sparse_deferred/structs:graph_struct",
        "//dgf/src/data:schema",
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "regression",
    srcs = ["regression.py"],
    deps = [
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
    ],
)

py_library(
    name = "standard",
    srcs = ["standard.py"],
    deps = [
        ":registry",
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # flax:core dep,
        # jax dep,
        # jaxtyping dep,
    ],
)

# Test
# ====

py_test(
    name = "preprocess_test",
    srcs = ["preprocess_test.py"],
    deps = [
        ":preprocess",
        ":timeseries_cnn",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:padding",
        "//dgf/src/data:schema",
        "//dgf/src/io:jax",
        "//dgf/src/transform:merge",
        "//dgf/src/util:test_util",
        "//dgf/src/validate:in_memory_graph",
        # flax:core dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "mlp_test",
    srcs = ["mlp_test.py"],
    deps = [
        ":mlp",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        # flax:core dep,
        # jax dep,
    ],
)

py_test(
    name = "residual_mlp_test",
    srcs = ["residual_mlp_test.py"],
    deps = [
        ":residual_mlp",
        # absl/testing:absltest dep,
        # jax dep,
    ],
)

py_test(
    name = "classification_test",
    srcs = ["classification_test.py"],
    deps = [
        ":classification",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "regression_test",
    srcs = ["regression_test.py"],
    deps = [
        ":regression",
        # absl/testing:absltest dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "graph_masking_test",
    srcs = ["graph_masking_test.py"],
    deps = [
        ":graph_masking",
        # absl/testing:absltest dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/util:test_util",
        # flax:core dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "message_passing_ops_test",
    srcs = ["message_passing_ops_test.py"],
    deps = [
        ":message_passing_ops",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:in_memory_graph",
        "//dgf/src/data:padding",
        "//dgf/src/transform:merge",
        "//dgf/src/util:gen_test_graph",
        # flax:core dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "graph_attention_test",
    srcs = ["graph_attention_test.py"],
    deps = [
        ":graph_attention",
        ":message_passing_ops",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "graphdae_test",
    srcs = ["graphdae_test.py"],
    deps = [
        ":graphdae",
        ":graphmae",
        ":hetero_gnn",
        ":preprocess",
        # absl/testing:absltest dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:log",
        "//dgf/src/util:test_util",
        # jax dep,
        # numpy dep,
        # optax dep,
    ],
)

py_test(
    name = "graphmae_test",
    srcs = ["graphmae_test.py"],
    deps = [
        ":graphmae",
        ":hetero_gnn",
        ":preprocess",
        ":registry",
        ":standard",
        # absl/testing:absltest dep,
        # dataclasses_json dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        "//dgf/src/util:gen_test_graph",
        "//dgf/src/util:test_util",
        # flax:core dep,
        # jax dep,
        # numpy dep,
        # optax dep,
    ],
)

py_test(
    name = "hetero_gnn_test",
    srcs = ["hetero_gnn_test.py"],
    deps = [
        ":graph_attention",
        ":hetero_gnn",
        ":standard",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "hetero_gnn_reference_test",
    srcs = ["hetero_gnn_reference_test.py"],
    deps = [
        ":hetero_gnn",
        ":standard",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "hetero_graph_attention_network_test",
    srcs = ["hetero_graph_attention_network_test.py"],
    deps = [
        ":graph_attention",
        ":hetero_gnn",
        ":hetero_graph_attention_network",
        # absl/testing:absltest dep,
        "//dgf/src/data:jax_in_memory_graph",
        "//dgf/src/data:schema",
        # jax dep,
    ],
)

py_test(
    name = "homo_gnn_sparse_deferred_test",
    srcs = ["homo_gnn_sparse_deferred_test.py"],
    deps = [
        ":homo_gnn_sparse_deferred",
        # sparse_deferred/jax",
        # sparse_deferred/structs:graph_struct",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/learning/jax:test_utils",
        # flax:core dep,
        # jax dep,
    ],
)

py_test(
    name = "standard_test",
    srcs = ["standard_test.py"],
    deps = [
        ":registry",
        ":standard",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        # dataclasses_json dep,
        "//dgf/src/learning/jax:common",
        # jax dep,
        # numpy dep,
    ],
)

py_test(
    name = "registry_test",
    srcs = ["registry_test.py"],
    deps = [
        ":all",
        ":registry",
        # absl/testing:absltest dep,
    ],
)

py_test(
    name = "timeseries_cnn_test",
    srcs = ["timeseries_cnn_test.py"],
    deps = [
        ":registry",
        ":timeseries_cnn",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:schema",
        # jax dep,
    ],
)

py_test(
    name = "timeseries_transformer_test",
    srcs = ["timeseries_transformer_test.py"],
    deps = [
        ":registry",
        ":standard",
        ":timeseries_transformer",
        # absl/testing:absltest dep,
        # absl/testing:parameterized dep,
        "//dgf/src/data:schema",
        "//dgf/src/util:test_util",
        # jax dep,
        # numpy dep,
    ],
)

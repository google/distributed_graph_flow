load("@rules_python//python:py_library.bzl", "py_library")

package(
    default_visibility = ["//visibility:public"],
)

# Library
# =====

py_library(
    name = "jax",
    srcs = ["__init__.py"],
    deps = [
        ":layers",
        "//dgf/src/learning/jax:flax_train",
    ],
)

py_library(
    name = "layers",
    srcs = ["layers.py"],
    deps = [
        "//dgf/src/learning/jax/layers:classification",
        "//dgf/src/learning/jax/layers:graph_attention",
        "//dgf/src/learning/jax/layers:graph_masking",
        "//dgf/src/learning/jax/layers:graphdae",
        "//dgf/src/learning/jax/layers:graphmae",
        "//dgf/src/learning/jax/layers:hetero_att",
        "//dgf/src/learning/jax/layers:hetero_gnn",
        "//dgf/src/learning/jax/layers:hetero_graph_attention_network",
        "//dgf/src/learning/jax/layers:preprocess",
        "//dgf/src/learning/jax/layers:regression",
        "//dgf/src/learning/jax/layers:standard",
        "//dgf/src/learning/jax/layers:timeseries_cnn",
        "//dgf/src/learning/jax/layers:timeseries_transformer",
    ],
)

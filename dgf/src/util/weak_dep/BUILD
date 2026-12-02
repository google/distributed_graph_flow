load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = [
        "//dgf/src:__subpackages__",
    ],
)

py_library(
    name = "weak_dep_base",
    srcs = ["base.py"],
)

py_library(
    name = "weak_dep_ydf",
    srcs = ["weak_dep_ydf.py"],
    visibility = [
        "//:internal_users",
        "//dgf/src:__subpackages__",
    ],
    deps = [
        ":weak_dep_base",
        # ydf dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_tensorflow",
    srcs = ["weak_dep_tensorflow.py"],
    deps = [
        ":weak_dep_base",
        # tensorflow dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_apache_beam",
    srcs = ["weak_dep_apache_beam.py"],
    deps = [
        ":weak_dep_base",
        # apache_beam dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_tensorflow_gnn",
    srcs = ["weak_dep_tensorflow_gnn.py"],
    deps = [
        ":weak_dep_base",
        # tensorflow_gnn dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_clu",
    srcs = ["weak_dep_clu.py"],
    deps = [
        ":weak_dep_base",
        # clu/metric_writers dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_ogb",
    srcs = ["weak_dep_ogb.py"],
    deps = [":weak_dep_base"],
)

py_library(
    name = "weak_dep_bagz",
    srcs = ["weak_dep_bagz.py"],
    deps = [
        ":weak_dep_base",
    ],
)

py_library(
    name = "weak_dep_aiplatform",
    srcs = ["weak_dep_aiplatform.py"],
    deps = [
        ":weak_dep_base",
    ],
)

py_library(
    name = "weak_dep_tensorflow_hub",
    srcs = ["weak_dep_tensorflow_hub.py"],
    deps = [
        ":weak_dep_base",
        # tensorflow_hub dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_tensorflow_text",
    srcs = ["weak_dep_tensorflow_text.py"],
    deps = [
        ":weak_dep_base",
        # tensorflow_text dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep_keras_hub",
    srcs = ["weak_dep_keras_hub.py"],
    deps = [
        ":weak_dep_base",
        # keras_hub dep,  # build_cleaner: keep
    ],
)

py_library(
    name = "weak_dep",
    srcs = ["__init__.py"],
)

py_test(
    name = "weak_dep_test",
    srcs = ["weak_dep_test.py"],
    deps = [
        ":weak_dep_base",
        # absl/testing:absltest dep,
    ],
)

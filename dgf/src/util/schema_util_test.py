# Copyright 2022 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from dgf.src.data import schema as schema_lib
from dgf.src.util import schema_util


class SchemaUtilTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="float32_numerical",
          actual=schema_util.float32_numerical(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.FLOAT_32,
              semantic=schema_lib.FeatureSemantic.NUMERICAL,
          ),
      ),
      dict(
          testcase_name="int64_numerical",
          actual=schema_util.int64_numerical(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.NUMERICAL,
          ),
      ),
      dict(
          testcase_name="float32_embedding",
          actual=schema_util.float32_embedding(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.FLOAT_32,
              semantic=schema_lib.FeatureSemantic.EMBEDDING,
          ),
      ),
      dict(
          testcase_name="int64_timestamp",
          actual=schema_util.int64_timestamp(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.TIMESTAMP,
          ),
      ),
      dict(
          testcase_name="creation_time",
          actual=schema_util.creation_time(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.TIMESTAMP,
              is_creation_time=True,
          ),
      ),
      dict(
          testcase_name="bytes_primary_id",
          actual=schema_util.bytes_primary_id(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
          ),
      ),
      dict(
          testcase_name="int64_primary_id",
          actual=schema_util.int64_primary_id(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
          ),
      ),
      dict(
          testcase_name="int64_categorical",
          actual=schema_util.int64_categorical(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          ),
      ),
      dict(
          testcase_name="int32_categorical",
          actual=schema_util.int32_categorical(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_32,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          ),
      ),
      dict(
          testcase_name="bytes_categorical",
          actual=schema_util.bytes_categorical(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
          ),
      ),
      dict(
          testcase_name="bytes_text",
          actual=schema_util.bytes_text(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.TEXT,
          ),
      ),
      dict(
          testcase_name="bool_mask",
          actual=schema_util.bool_mask(),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BOOL,
              semantic=schema_lib.FeatureSemantic.MASK,
          ),
      ),
  )
  def test_factory_defaults(
      self,
      actual: schema_lib.FeatureSchema,
      expected: schema_lib.FeatureSchema,
  ):
    self.assertEqual(expected, actual)

  @parameterized.named_parameters(
      dict(
          testcase_name="float32_numerical_timeseries",
          actual=schema_util.float32_numerical(
              (3,), is_timeseries=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.FLOAT_32,
              semantic=schema_lib.FeatureSemantic.NUMERICAL,
              shape=(3,),
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="int64_numerical_timeseries",
          actual=schema_util.int64_numerical(
              shape=(None,), is_timeseries=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.NUMERICAL,
              shape=(None,),
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="float32_embedding_shaped",
          actual=schema_util.float32_embedding(
              shape=(None, 4), is_timeseries=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.FLOAT_32,
              semantic=schema_lib.FeatureSemantic.EMBEDDING,
              shape=(None, 4),
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="int64_timestamp_creation_time",
          actual=schema_util.int64_timestamp(
              shape=(), is_timeseries=True, is_creation_time=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.TIMESTAMP,
              shape=(),
              is_timeseries=True,
              is_creation_time=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="creation_time_timeseries",
          actual=schema_util.creation_time(
              shape=(None,), is_timeseries=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.TIMESTAMP,
              shape=(None,),
              is_timeseries=True,
              is_creation_time=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="bytes_primary_id_utf8",
          actual=schema_util.bytes_primary_id(shape=(), is_utf8_string=True),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
              shape=(),
              is_utf8_string=True,
          ),
      ),
      dict(
          testcase_name="int64_primary_id_shaped",
          actual=schema_util.int64_primary_id(shape=()),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
              shape=(),
          ),
      ),
      dict(
          testcase_name="int64_categorical_with_count",
          actual=schema_util.int64_categorical(
              shape=(2,),
              num_categorical_values=5,
              is_timeseries=True,
              group="g1",
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_64,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
              shape=(2,),
              num_categorical_values=5,
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="int32_categorical_with_count",
          actual=schema_util.int32_categorical(
              shape=(),
              num_categorical_values=3,
              is_timeseries=True,
              group="g1",
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.INTEGER_32,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
              shape=(),
              num_categorical_values=3,
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="bytes_categorical_all_options",
          actual=schema_util.bytes_categorical(
              shape=(2,),
              num_categorical_values=4,
              is_utf8_string=True,
              is_timeseries=True,
              group="g1",
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.CATEGORICAL,
              shape=(2,),
              num_categorical_values=4,
              is_utf8_string=True,
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="bytes_text_utf8",
          actual=schema_util.bytes_text(
              shape=(None,),
              is_utf8_string=True,
              is_timeseries=True,
              group="g1",
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BYTES,
              semantic=schema_lib.FeatureSemantic.TEXT,
              shape=(None,),
              is_utf8_string=True,
              is_timeseries=True,
              group="g1",
          ),
      ),
      dict(
          testcase_name="bool_mask_timeseries",
          actual=schema_util.bool_mask(
              shape=(5,), is_timeseries=True, group="g1"
          ),
          expected=schema_lib.FeatureSchema(
              format=schema_lib.FeatureFormat.BOOL,
              semantic=schema_lib.FeatureSemantic.MASK,
              shape=(5,),
              is_timeseries=True,
              group="g1",
          ),
      ),
  )
  def test_factory_overrides(
      self,
      actual: schema_lib.FeatureSchema,
      expected: schema_lib.FeatureSchema,
  ):
    self.assertEqual(expected, actual)

  @parameterized.named_parameters(
      ("float32_numerical", schema_util.float32_numerical),
      ("int64_numerical", schema_util.int64_numerical),
      ("float32_embedding", schema_util.float32_embedding),
      ("int64_timestamp", schema_util.int64_timestamp),
      ("creation_time", schema_util.creation_time),
      ("bytes_primary_id", schema_util.bytes_primary_id),
      ("int64_primary_id", schema_util.int64_primary_id),
      ("int64_categorical", schema_util.int64_categorical),
      ("int32_categorical", schema_util.int32_categorical),
      ("bytes_categorical", schema_util.bytes_categorical),
      ("bytes_text", schema_util.bytes_text),
      ("bool_mask", schema_util.bool_mask),
  )
  def test_factories_return_fresh_instances(self, factory):
    first = factory()
    second = factory()
    self.assertIsNot(first, second)
    first.shape = (3,)
    self.assertIsNone(second.shape)

  def test_factory_shape_methods(self):
    static = schema_util.float32_numerical(shape=(3, 4))
    self.assertTrue(static.is_static_shape())
    self.assertEqual(12, static.static_size())

    dynamic = schema_util.float32_embedding(
        shape=(None, 4), is_timeseries=True, group="g1"
    )
    self.assertFalse(dynamic.is_static_shape())
    self.assertEqual(4, dynamic.static_size())


if __name__ == "__main__":
  absltest.main()

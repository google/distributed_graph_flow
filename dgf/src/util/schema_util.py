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

"""Pre-made FeatureSchema factory helpers."""

from dgf.src.data import schema as schema_lib

# Pre-made FeatureSchema factories for the most common (format, semantic) pairs.
# Returned as fresh instances because FeatureSchema is mutable.


def float32_numerical(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns a FLOAT_32 NUMERICAL FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.FLOAT_32,
      semantic=schema_lib.FeatureSemantic.NUMERICAL,
      shape=shape,
      is_timeseries=is_timeseries,
      group=group,
  )


def int64_numerical(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_64 NUMERICAL FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_64,
      semantic=schema_lib.FeatureSemantic.NUMERICAL,
      shape=shape,
      is_timeseries=is_timeseries,
      group=group,
  )


def float32_embedding(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns a FLOAT_32 EMBEDDING FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.FLOAT_32,
      semantic=schema_lib.FeatureSemantic.EMBEDDING,
      shape=shape,
      is_timeseries=is_timeseries,
      group=group,
  )


def int64_timestamp(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    is_creation_time: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_64 TIMESTAMP FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_64,
      semantic=schema_lib.FeatureSemantic.TIMESTAMP,
      shape=shape,
      is_timeseries=is_timeseries,
      is_creation_time=is_creation_time,
      group=group,
  )


def creation_time(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_64 TIMESTAMP FeatureSchema marked as creation time."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_64,
      semantic=schema_lib.FeatureSemantic.TIMESTAMP,
      shape=shape,
      is_timeseries=is_timeseries,
      is_creation_time=True,
      group=group,
  )


def bytes_primary_id(
    shape: schema_lib.Shape = None,
    *,
    is_utf8_string: bool | None = False,
) -> schema_lib.FeatureSchema:
  """Returns a BYTES PRIMARY_ID FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.BYTES,
      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
      shape=shape,
      is_utf8_string=is_utf8_string,
  )


def int64_primary_id(
    shape: schema_lib.Shape = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_64 PRIMARY_ID FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_64,
      semantic=schema_lib.FeatureSemantic.PRIMARY_ID,
      shape=shape,
  )


def int64_categorical(
    shape: schema_lib.Shape = None,
    *,
    num_categorical_values: int | None = None,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_64 CATEGORICAL FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_64,
      semantic=schema_lib.FeatureSemantic.CATEGORICAL,
      shape=shape,
      num_categorical_values=num_categorical_values,
      is_timeseries=is_timeseries,
      group=group,
  )


def int32_categorical(
    shape: schema_lib.Shape = None,
    *,
    num_categorical_values: int | None = None,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns an INTEGER_32 CATEGORICAL FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.INTEGER_32,
      semantic=schema_lib.FeatureSemantic.CATEGORICAL,
      shape=shape,
      num_categorical_values=num_categorical_values,
      is_timeseries=is_timeseries,
      group=group,
  )


def bytes_categorical(
    shape: schema_lib.Shape = None,
    *,
    num_categorical_values: int | None = None,
    is_utf8_string: bool | None = False,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns a BYTES CATEGORICAL FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.BYTES,
      semantic=schema_lib.FeatureSemantic.CATEGORICAL,
      shape=shape,
      num_categorical_values=num_categorical_values,
      is_utf8_string=is_utf8_string,
      is_timeseries=is_timeseries,
      group=group,
  )


def bytes_text(
    shape: schema_lib.Shape = None,
    *,
    is_utf8_string: bool | None = False,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns a BYTES TEXT FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.BYTES,
      semantic=schema_lib.FeatureSemantic.TEXT,
      shape=shape,
      is_utf8_string=is_utf8_string,
      is_timeseries=is_timeseries,
      group=group,
  )


def bool_mask(
    shape: schema_lib.Shape = None,
    *,
    is_timeseries: bool = False,
    group: str | None = None,
) -> schema_lib.FeatureSchema:
  """Returns a BOOL MASK FeatureSchema."""
  return schema_lib.FeatureSchema(
      format=schema_lib.FeatureFormat.BOOL,
      semantic=schema_lib.FeatureSemantic.MASK,
      shape=shape,
      is_timeseries=is_timeseries,
      group=group,
  )

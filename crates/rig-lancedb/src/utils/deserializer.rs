use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, RecordBatch, RunArray, StructArray, UnionArray,
    cast::AsArray,
    types::{
        BinaryType, ByteArrayType, Date32Type, Date64Type, Decimal128Type, DurationMicrosecondType,
        DurationMillisecondType, DurationNanosecondType, DurationSecondType, Float32Type,
        Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, IntervalDayTimeType,
        IntervalMonthDayNanoType, IntervalYearMonthType, LargeBinaryType, LargeUtf8Type,
        RunEndIndexType, Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
        Time64NanosecondType, TimestampMicrosecondType, TimestampMillisecondType,
        TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type, Utf8Type,
    },
};
use lancedb::arrow::arrow_schema::{ArrowError, DataType, Fields, IntervalUnit, TimeUnit};
use rig_core::vector_store::VectorStoreError;
use serde::Serialize;
use serde_json::{Value, json};

/// Converts an Arrow record batch returned by LanceDB into JSON rows.
pub(super) fn record_batch_to_json(batch: &RecordBatch) -> Result<Vec<Value>, VectorStoreError> {
    build_struct(batch.schema().fields(), batch.columns(), batch.num_rows())
}

/// Converts one Arrow column into a JSON value per row, recursing through nested
/// types. Unsupported types are rejected.
/// Null rows become JSON null, and nothing under them is converted.
fn type_matcher(column: &ArrayRef) -> Result<Vec<Value>, VectorStoreError> {
    let Some(nulls) = column.logical_nulls() else {
        return valid_values(column);
    };
    let mut values = Vec::with_capacity(column.len());
    for (start, end) in nulls.valid_slices() {
        values.resize(start, Value::Null);
        values.extend(valid_values(&column.slice(start, end - start))?);
    }
    values.resize(column.len(), Value::Null);
    Ok(values)
}

fn cast_error(message: String) -> VectorStoreError {
    VectorStoreError::datastore(ArrowError::CastError(message))
}

/// Converts a column with no null rows. Call `type_matcher` instead.
fn valid_values(column: &ArrayRef) -> Result<Vec<Value>, VectorStoreError> {
    use DataType::*;
    use TimeUnit::*;

    match column.data_type() {
        Null => Ok(vec![Value::Null; column.len()]),
        Float32 => primitive_values::<Float32Type>(column),
        Float64 => primitive_values::<Float64Type>(column),
        Int8 => primitive_values::<Int8Type>(column),
        Int16 => primitive_values::<Int16Type>(column),
        Int32 => primitive_values::<Int32Type>(column),
        Int64 => primitive_values::<Int64Type>(column),
        UInt8 => primitive_values::<UInt8Type>(column),
        UInt16 => primitive_values::<UInt16Type>(column),
        UInt32 => primitive_values::<UInt32Type>(column),
        UInt64 => primitive_values::<UInt64Type>(column),
        Date32 => primitive_values::<Date32Type>(column),
        Date64 => primitive_values::<Date64Type>(column),
        Decimal128(..) => primitive_values::<Decimal128Type>(column),
        Time32(Second) => primitive_values::<Time32SecondType>(column),
        Time32(Millisecond) => primitive_values::<Time32MillisecondType>(column),
        Time64(Microsecond) => primitive_values::<Time64MicrosecondType>(column),
        Time64(Nanosecond) => primitive_values::<Time64NanosecondType>(column),
        Timestamp(Microsecond, ..) => primitive_values::<TimestampMicrosecondType>(column),
        Timestamp(Millisecond, ..) => primitive_values::<TimestampMillisecondType>(column),
        Timestamp(Second, ..) => primitive_values::<TimestampSecondType>(column),
        Timestamp(Nanosecond, ..) => primitive_values::<TimestampNanosecondType>(column),
        Duration(Microsecond) => primitive_values::<DurationMicrosecondType>(column),
        Duration(Millisecond) => primitive_values::<DurationMillisecondType>(column),
        Duration(Nanosecond) => primitive_values::<DurationNanosecondType>(column),
        Duration(Second) => primitive_values::<DurationSecondType>(column),
        Interval(IntervalUnit::YearMonth) => primitive_values::<IntervalYearMonthType>(column),
        Interval(IntervalUnit::DayTime) => Ok(column
            .as_primitive::<IntervalDayTimeType>()
            .values()
            .iter()
            .map(|v| json!({"days": v.days, "milliseconds": v.milliseconds}))
            .collect()),
        Interval(IntervalUnit::MonthDayNano) => Ok(column
            .as_primitive::<IntervalMonthDayNanoType>()
            .values()
            .iter()
            .map(|v| {
                json!({
                    "months": v.months,
                    "days": v.days,
                    "nanoseconds": v.nanoseconds,
                })
            })
            .collect()),
        Utf8 => byte_values::<Utf8Type>(column),
        LargeUtf8 => byte_values::<LargeUtf8Type>(column),
        Binary => byte_values::<BinaryType>(column),
        LargeBinary => byte_values::<LargeBinaryType>(column),
        FixedSizeBinary(_) => {
            json_values((0..column.len()).map(|i| column.as_fixed_size_binary().value(i)))
        }
        Boolean => Ok(column
            .as_boolean()
            .values()
            .iter()
            .map(Value::Bool)
            .collect()),
        FixedSizeList(..) => {
            let list_array = column.as_fixed_size_list();
            nested_values((0..list_array.len()).map(|i| list_array.value(i)))
        }
        List(..) => {
            let list_array = column.as_list::<i32>();
            nested_values((0..list_array.len()).map(|i| list_array.value(i)))
        }
        LargeList(..) => {
            let list_array = column.as_list::<i64>();
            nested_values((0..list_array.len()).map(|i| list_array.value(i)))
        }
        Struct(fields) => build_struct(fields, column.as_struct().columns(), column.len()),
        Map(..) => {
            let map_array = column.as_map();
            (0..map_array.len())
                .map(|row| build_map(&map_array.value(row)))
                .collect()
        }
        Dictionary(..) => dictionary_values(column),
        Union(..) => match column.as_any().downcast_ref::<UnionArray>() {
            Some(union_array) => {
                nested_values((0..union_array.len()).map(|i| union_array.value(i)))
            }
            None => Err(cast_error(format!(
                "Can't cast column {column:?} to union array"
            ))),
        },
        RunEndEncoded(index_type, ..) => match index_type.data_type() {
            Int16 => run_end_values::<Int16Type>(column),
            Int32 => run_end_values::<Int32Type>(column),
            Int64 => run_end_values::<Int64Type>(column),
            _ => Err(cast_error(format!(
                "RunEndEncoded index type is not accepted: {index_type:?}"
            ))),
        },
        kind @ (BinaryView | Utf8View | ListView(..) | LargeListView(..)) => Err(cast_error(
            format!("Data type: {kind} not yet fully supported"),
        )),
        kind @ (Float16 | Decimal256(..)) => {
            Err(cast_error(format!("Data type: {kind} currently unstable")))
        }
        kind => Err(cast_error(format!("Unsupported data type: {kind}"))),
    }
}

/// Expands a run-end encoded column into one JSON value per logical row.
fn run_end_values<T: RunEndIndexType>(column: &ArrayRef) -> Result<Vec<Value>, VectorStoreError>
where
    T::Native: Into<i64>,
{
    let Some(run_array) = column.as_any().downcast_ref::<RunArray<T>>() else {
        return Err(cast_error(format!(
            "Can't cast array: {column:?} to list array"
        )));
    };
    let lengths = run_array
        .run_ends()
        .sliced_values()
        .scan(0_i64, |previous, end| {
            let end: i64 = end.into();
            Some(end - std::mem::replace(previous, end))
        });

    Ok(lengths
        .zip(type_matcher(&run_array.values_slice())?)
        .flat_map(|(n, value)| std::iter::repeat_n(value, n as usize))
        .collect())
}

fn json_values(
    values: impl Iterator<Item = impl Serialize>,
) -> Result<Vec<Value>, VectorStoreError> {
    values
        .map(serde_json::to_value)
        .collect::<Result<_, _>>()
        .map_err(VectorStoreError::JsonError)
}

/// Returns a primitive Arrow column's values as JSON.
fn primitive_values<T: ArrowPrimitiveType>(
    column: &ArrayRef,
) -> Result<Vec<Value>, VectorStoreError>
where
    T::Native: Serialize,
{
    json_values(column.as_primitive::<T>().values().iter())
}

/// Returns a byte-backed Arrow column's values as JSON.
fn byte_values<T: ByteArrayType>(column: &ArrayRef) -> Result<Vec<Value>, VectorStoreError>
where
    T::Native: Serialize,
{
    let byte_array = column.as_bytes::<T>();
    json_values((0..byte_array.len()).map(|i| byte_array.value(i)))
}

/// Resolves a dictionary column to one JSON value per row, converting only the
/// values its rows select.
fn dictionary_values(column: &ArrayRef) -> Result<Vec<Value>, VectorStoreError> {
    let dictionary = column.as_any_dictionary();
    // `normalized_keys` panics on an empty dictionary, whose rows are all null.
    if dictionary.values().is_empty() {
        return Ok(vec![Value::Null; column.len()]);
    }
    let mut values = Vec::with_capacity(column.len());
    for key in dictionary.normalized_keys() {
        values.extend(type_matcher(&dictionary.values().slice(key, 1))?);
    }
    Ok(values)
}

/// Converts each nested array to one JSON array value.
fn nested_values(arrays: impl Iterator<Item = ArrayRef>) -> Result<Vec<Value>, VectorStoreError> {
    arrays
        .map(|array| type_matcher(&array).map(Value::Array))
        .collect()
}

/// Moves each decoded column directly into the batch or struct's row objects.
fn build_struct(
    fields: &Fields,
    columns: &[ArrayRef],
    num_rows: usize,
) -> Result<Vec<Value>, VectorStoreError> {
    let mut rows = vec![serde_json::Map::new(); num_rows];
    for (field, column) in fields.iter().zip(columns) {
        for (row, value) in rows.iter_mut().zip(type_matcher(column)?) {
            row.insert(field.name().clone(), value);
        }
    }
    Ok(rows.into_iter().map(Value::Object).collect())
}

/// Assembles one map row's JSON object from its key and value entries.
fn build_map(entries: &StructArray) -> Result<Value, VectorStoreError> {
    let [keys, values] = entries.columns() else {
        return Err(cast_error(format!(
            "Map entries need a key and a value column: {entries:?}"
        )));
    };
    let keys = type_matcher(keys)?;
    let values = type_matcher(values)?;

    Ok(Value::Object(
        keys.into_iter()
            .zip(values)
            .map(|(k, v)| match k {
                Value::String(key) => (key, v),
                other => (other.to_string(), v),
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests;

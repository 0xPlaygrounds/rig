use qdrant_client::qdrant::{
    Condition, FieldCondition, Filter, IsEmptyCondition, IsNullCondition, Match, Range,
    condition::ConditionOneOf, r#match::MatchValue,
};
use rig_core::vector_store::request::{FilterError, SearchFilter};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Qdrant metadata filter built as a JSON condition tree and translated into a
/// Qdrant `Filter` by [`QdrantFilter::interpret`].
///
/// Use this as the filter type for [`rig_core::vector_store::request::VectorSearchRequest`]
/// when querying [`crate::QdrantVectorStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdrantFilter(Value);

// Move operands into their parent instead of serializing the entire subtree again.
fn member(name: &str, value: Value) -> Value {
    Value::Object([(name.to_owned(), value)].into_iter().collect())
}

impl SearchFilter for QdrantFilter {
    type Value = Value;

    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::field(key.as_ref(), "match", member("value", value))
    }

    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::field(key.as_ref(), "range", member("gt", value))
    }

    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::field(key.as_ref(), "range", member("lt", value))
    }

    fn and(self, rhs: Self) -> Self {
        Self(member("must", Value::Array(vec![self.0, rhs.0])))
    }

    fn or(self, rhs: Self) -> Self {
        Self(member("should", Value::Array(vec![self.0, rhs.0])))
    }
}

impl QdrantFilter {
    fn field(key: &str, operation: &str, operand: Value) -> Self {
        let fields = [
            ("key".to_owned(), Value::from(key)),
            (operation.to_owned(), operand),
        ];
        Self(Value::Object(fields.into_iter().collect()))
    }

    pub fn not(self) -> Self {
        Self(member("must_not", Value::Array(vec![self.0])))
    }

    pub fn into_inner(self) -> Value {
        self.0
    }

    pub fn exists(key: &str) -> Self {
        Self::field(key, "is_null", member("value", Value::Bool(false)))
    }

    pub fn is_null(key: &str) -> Self {
        Self::field(key, "is_null", member("value", Value::Bool(true)))
    }

    pub fn is_empty(key: &str) -> Self {
        Self(member("is_empty", member("key", Value::from(key))))
    }

    /// Range filter matching `lo < value < hi`.
    pub fn range_exclusive(key: &str, lo: &Value, hi: &Value) -> Self {
        Self::field(key, "range", json!({ "gt": lo, "lt": hi }))
    }

    /// Range filter matching `lo < value <= hi`.
    pub fn range_lower_inclusive(key: &str, lo: &Value, hi: &Value) -> Self {
        Self::field(key, "range", json!({ "gt": lo, "lte": hi }))
    }

    /// Range filter matching `lo <= value < hi`.
    pub fn range_higher_inclusive(key: &str, lo: &Value, hi: &Value) -> Self {
        Self::field(key, "range", json!({ "gte": lo, "lt": hi }))
    }

    /// Range filter matching `lo <= value <= hi`.
    pub fn range_inclusive(key: &str, lo: &Value, hi: &Value) -> Self {
        Self::field(key, "range", json!({ "gte": lo, "lte": hi }))
    }

    /// Translates the condition tree into a Qdrant filter, returning `None` when
    /// the filter is null, empty, or contains no conditions. Range bounds are
    /// compared as `f64`, and match values accept strings, booleans, and integers.
    pub fn interpret(self) -> Result<Option<Filter>, FilterError> {
        self.compile()
    }

    pub(crate) fn compile(&self) -> Result<Option<Filter>, FilterError> {
        to_filter(&self.0)
    }
}

fn has_clause(value: &Value) -> bool {
    ["must", "should", "must_not"]
        .iter()
        .any(|name| value.get(*name).is_some())
}

fn to_filter(value: &Value) -> Result<Option<Filter>, FilterError> {
    if value.get("key").is_some() || value.get("is_empty").is_some() {
        // A leaf that also names a clause has no single reading.
        if has_clause(value) {
            return Err(FilterError::TypeError(value.to_string()));
        }
        return Ok(Some(Filter {
            must: vec![to_condition(value)?],
            ..Default::default()
        }));
    }

    let conditions = |key: &str| match value.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr.iter().map(to_condition).collect(),
        Some(_) => Err(FilterError::Must(key.into(), "be an array".into())),
    };
    let filter = Filter {
        must: conditions("must")?,
        should: conditions("should")?,
        must_not: conditions("must_not")?,
        ..Default::default()
    };
    let empty = filter.must.is_empty() && filter.should.is_empty() && filter.must_not.is_empty();
    Ok((!empty).then_some(filter))
}

fn empty_condition(key: String) -> Condition {
    Condition {
        condition_one_of: Some(ConditionOneOf::IsEmpty(IsEmptyCondition { key })),
    }
}

fn to_condition(value: &Value) -> Result<Condition, FilterError> {
    if let Some(empty) = value.get("is_empty") {
        let key = empty
            .get("key")
            .and_then(Value::as_str)
            .ok_or_else(|| FilterError::MissingField("key".into()))?;
        return Ok(empty_condition(key.to_owned()));
    }
    let key = value.get("key").and_then(Value::as_str);
    let condition_one_of = if let Some(null) = value.get("is_null") {
        let required =
            |name: &str| FilterError::Must("is_null".into(), format!("have a '{name}' field"));
        let is_null = null
            .get("value")
            .and_then(Value::as_bool)
            .ok_or_else(|| required("value"))?;
        let key = key.ok_or_else(|| required("key"))?.to_owned();
        Some(if is_null {
            ConditionOneOf::IsNull(IsNullCondition { key })
        } else {
            ConditionOneOf::Filter(Filter {
                must_not: vec![empty_condition(key)],
                ..Default::default()
            })
        })
    } else if has_clause(value) {
        to_filter(value)?.map(ConditionOneOf::Filter)
    } else {
        let key = key.ok_or_else(|| FilterError::TypeError(value.to_string()))?;
        let r#match = value
            .get("match")
            .and_then(|m| m.get("value"))
            .map(to_match)
            .transpose()?;
        let range = value.get("range").map(|bounds| Range {
            gt: bounds.get("gt").and_then(Value::as_f64),
            gte: bounds.get("gte").and_then(Value::as_f64),
            lt: bounds.get("lt").and_then(Value::as_f64),
            lte: bounds.get("lte").and_then(Value::as_f64),
        });
        Some(ConditionOneOf::Field(FieldCondition {
            key: key.to_owned(),
            r#match,
            range,
            ..Default::default()
        }))
    };
    Ok(Condition { condition_one_of })
}

fn to_match(value: &Value) -> Result<Match, FilterError> {
    let matched = match value {
        Value::String(s) => MatchValue::Keyword(s.clone()),
        Value::Bool(b) => MatchValue::Boolean(*b),
        Value::Number(n) => {
            MatchValue::Integer(n.as_i64().ok_or_else(|| FilterError::Expected {
                expected: "Integer".into(),
                got: n.to_string(),
            })?)
        }
        _ => return Err(FilterError::TypeError(value.to_string())),
    };
    Ok(Match {
        match_value: Some(matched),
    })
}

#[cfg(test)]
mod tests;

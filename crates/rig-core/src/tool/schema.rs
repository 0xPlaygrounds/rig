//! A tool's parameters derived from its arguments type, so the schema the
//! model sees and the type its arguments are parsed into cannot disagree:
//!
//! ```
//! use schemars::JsonSchema;
//! use serde::Deserialize;
//!
//! #[derive(Deserialize, JsonSchema)]
//! struct Args {
//!     /// How many lines to read.
//!     limit: Option<u32>,
//! }
//!
//! let schema = rig_core::tool::args_schema::<Args>();
//! let limit = serde_json::json!({"type": "integer", "minimum": 0,
//!     "description": "How many lines to read."});
//! assert_eq!(schema["properties"]["limit"], limit);
//! assert_eq!(schema["additionalProperties"], false);
//! ```

use crate::json_utils::remove_preserving_order;
use schemars::generate::SchemaSettings;
use schemars::transform::RecursiveTransform;
use schemars::{JsonSchema, Schema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How optional (`Option<T>`) properties are represented in a tool's JSON
/// schema.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptionalArguments {
    /// Default: optional properties are left out of `required` and stripped of
    /// `null` types. The validator reads `null` at an optional property as the
    /// property omitted.
    #[default]
    Omittable,
    /// Optional properties are listed in `required` and allow `null` (for
    /// example `{"type": ["string", "null"]}` or an `anyOf` branch with
    /// `{"type": "null"}`).
    NullableRequired,
}

/// The JSON schema of the arguments type `A`, in the plain shape tool
/// definitions use: inline, without `$schema`, `title`, `default`, `format`
/// (providers support it unevenly) or the type's own doc comment, with an
/// `Option` property that is not `required` optional, not nullable (no
/// `null` type, enum value or `anyOf` alternative; every other `null` stays,
/// as in a `Vec<Option<T>>`'s items), and each object refusing keys
/// it does not declare (`additionalProperties: false`, as
/// `deny_unknown_fields` says; a map keeps its own).
pub fn args_schema<A: JsonSchema>() -> Value {
    args_schema_with::<A>(OptionalArguments::Omittable)
}

/// The JSON schema of the arguments type `A`, applying `optional` to every
/// optional object property.
pub fn args_schema_with<A: JsonSchema>(optional: OptionalArguments) -> Value {
    let mut settings = match optional {
        OptionalArguments::Omittable => {
            SchemaSettings::draft2020_12().with_transform(RecursiveTransform(plain_omittable))
        }
        OptionalArguments::NullableRequired => SchemaSettings::draft2020_12()
            .with_transform(RecursiveTransform(plain_nullable_required)),
    };
    settings.inline_subschemas = true;
    settings.meta_schema = None;
    let mut schema = settings.into_generator().into_root_schema_for::<A>();
    if let Some(root) = schema.as_object_mut() {
        remove_preserving_order(root, "description");
    }
    schema.to_value()
}

/// Transform a JSON Schema value in place so optional properties follow
/// `optional`:
/// - [`OptionalArguments::Omittable`] strips `null` from non-required
///   properties.
/// - [`OptionalArguments::NullableRequired`] makes every non-required property
///   both nullable and listed in `required`.
pub fn apply_optional_arguments(schema: &mut Value, optional: OptionalArguments) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    if let Some(Value::Object(properties)) = object.get_mut("properties") {
        for property in properties.values_mut() {
            apply_optional_arguments(property, optional);
        }
    }
    if let Some(items) = object.get_mut("items") {
        apply_optional_arguments(items, optional);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = object.get_mut(key) {
            for branch in branches {
                apply_optional_arguments(branch, optional);
            }
        }
    }
    if let Some(Value::Object(defs)) = object.get_mut("$defs") {
        for def in defs.values_mut() {
            apply_optional_arguments(def, optional);
        }
    }
    if let Some(additional) = object.get_mut("additionalProperties") {
        apply_optional_arguments(additional, optional);
    }
    match optional {
        OptionalArguments::Omittable => strip_optional_nulls(object),
        OptionalArguments::NullableRequired => make_optional_nullable_required(object),
    }
}

/// Normalize one subschema and strip `null` from non-required properties.
fn plain_omittable(schema: &mut Schema) {
    let Some(schema) = schema.as_object_mut() else {
        return;
    };
    normalize_object(schema);
    strip_optional_nulls(schema);
}

/// Normalize one subschema and turn every non-required property into a
/// required property, preserving `schemars`'s own nullability (`Option<T>` is
/// already nullable; `#[serde(default)]` non-`Option` fields stay non-null so
/// `decode_args` can never fail on a model-emitted `null`).
fn plain_nullable_required(schema: &mut Schema) {
    let Some(schema) = schema.as_object_mut() else {
        return;
    };
    normalize_object(schema);
    require_all_properties(schema);
}

fn require_all_properties(schema: &mut serde_json::Map<String, Value>) {
    let existing: Vec<String> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let Some(Value::Object(properties)) = schema.get("properties") else {
        return;
    };
    let mut required = existing;
    for name in properties.keys() {
        if !required.iter().any(|entry| entry == name) {
            required.push(name.clone());
        }
    }
    if !required.is_empty() {
        schema.insert(
            "required".to_owned(),
            Value::Array(required.into_iter().map(Value::String).collect()),
        );
    }
}

fn normalize_object(schema: &mut serde_json::Map<String, Value>) {
    if let Some(Value::String(text)) = schema.get_mut("description") {
        let paragraphs: Vec<String> = text.split("\n\n").map(|p| p.replace('\n', " ")).collect();
        *text = paragraphs.join("\n\n");
    }
    for key in ["title", "default", "format"] {
        remove_preserving_order(schema, key);
    }
    if schema.contains_key("properties") && !schema.contains_key("additionalProperties") {
        schema.insert("additionalProperties".to_owned(), Value::Bool(false));
    }
}

fn strip_optional_nulls(schema: &mut serde_json::Map<String, Value>) {
    let required = schema.get("required").cloned().unwrap_or_default();
    if let Some(Value::Object(properties)) = schema.get_mut("properties") {
        let required = required.as_array().map(Vec::as_slice).unwrap_or_default();
        properties
            .iter_mut()
            .filter(|(name, _)| !required.iter().any(|r| r.as_str() == Some(name.as_str())))
            .for_each(|(_, property)| omit_null(property));
    }
}

fn make_optional_nullable_required(schema: &mut serde_json::Map<String, Value>) {
    let existing: Vec<String> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let Some(Value::Object(properties)) = schema.get_mut("properties") else {
        return;
    };
    let mut required = existing;
    for (name, property) in properties.iter_mut() {
        if !required.iter().any(|entry| entry == name) {
            add_null(property);
            required.push(name.clone());
        }
    }
    if !required.is_empty() {
        schema.insert(
            "required".to_owned(),
            Value::Array(required.into_iter().map(Value::String).collect()),
        );
    }
}

/// Ensure `schema` accepts JSON `null` in addition to its existing domain.
fn add_null(schema: &mut Value) {
    if let Value::Bool(allow) = schema {
        if !*allow {
            *schema = serde_json::json!({"type": "null"});
        }
        return;
    }
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    if object.is_empty() {
        return;
    }
    const NULL_REJECTING_SIBLINGS: [&str; 10] = [
        "const",
        "$ref",
        "allOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "dependentRequired",
    ];
    let has_restricting_siblings = NULL_REJECTING_SIBLINGS
        .iter()
        .any(|key| object.contains_key(*key));

    if !has_restricting_siblings {
        let has_any_of = object.contains_key("anyOf");
        if !has_any_of && let Some(Value::String(kind)) = object.get("type") {
            if kind == "null" {
                return;
            }
            let kind = kind.clone();
            object.insert(
                "type".to_owned(),
                Value::Array(vec![Value::String(kind), Value::String("null".to_owned())]),
            );
            if let Some(Value::Array(values)) = object.get_mut("enum")
                && !values.iter().any(Value::is_null)
            {
                values.push(Value::Null);
            }
            return;
        }
        if !has_any_of && let Some(Value::Array(types)) = object.get_mut("type") {
            if !types.iter().any(|kind| kind == "null") {
                types.push(Value::String("null".to_owned()));
            }
            if let Some(Value::Array(values)) = object.get_mut("enum")
                && !values.iter().any(Value::is_null)
            {
                values.push(Value::Null);
            }
            return;
        }
        let has_type = object.contains_key("type");
        let has_enum = object.contains_key("enum");
        if !has_type
            && !has_enum
            && let Some(Value::Array(alternatives)) = object.get_mut("anyOf")
        {
            let null = serde_json::json!({"type": "null"});
            if !alternatives.contains(&null) {
                alternatives.push(null);
            }
            return;
        }
        if !has_type
            && !has_any_of
            && let Some(Value::Array(values)) = object.get_mut("enum")
        {
            if !values.iter().any(Value::is_null) {
                values.push(Value::Null);
            }
            return;
        }
    }

    // Complex schema (const, $ref, oneOf, allOf, not, or mixed combinators):
    // wrap the entire original schema in anyOf with null, preserving an outer
    // description.
    let description = remove_preserving_order(object, "description");
    let inner = Value::Object(std::mem::take(object));
    if let Some(description) = description {
        object.insert("description".to_owned(), description);
    }
    object.insert(
        "anyOf".to_owned(),
        Value::Array(vec![inner, serde_json::json!({"type": "null"})]),
    );
}

/// Makes an omittable property optional rather than nullable: no `null`
/// type or enum value, and no `{"type": "null"}` alternative (the one left
/// is merged in). The validator reads `null` there as the property absent.
fn omit_null(schema: &mut Value) {
    let Some(schema) = schema.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(alternatives)) = schema.get_mut("anyOf") {
        let null = serde_json::json!({"type": "null"});
        let before = alternatives.len();
        alternatives.retain(|alternative| *alternative != null);
        if let [Value::Object(only)] = alternatives.as_slice()
            && before > 1
        {
            let only = only.clone();
            remove_preserving_order(schema, "anyOf");
            for (key, value) in only {
                schema.entry(key).or_insert(value);
            }
        }
    }
    if let Some(Value::Array(types)) = schema.get_mut("type")
        && types.iter().any(|kind| kind == "null")
    {
        types.retain(|kind| kind != "null");
        if let [kind] = types.as_slice() {
            let kind = kind.clone();
            schema.insert("type".to_owned(), kind);
        }
        if let Some(Value::Array(values)) = schema.get_mut("enum") {
            values.retain(|value| !value.is_null());
        }
    }
}

#[cfg(test)]
mod tests;

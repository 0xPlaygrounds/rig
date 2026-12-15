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
    // Schemars already marks Option<T> as nullable. A non-Option field
    // with a serde default can be omitted but does not accept null.
    let mut settings = SchemaSettings::draft2020_12().with_transform(RecursiveTransform(
        move |schema: &mut Schema| {
            if let Some(object) = schema.as_object_mut() {
                normalize_object(object);
                transform_optional_properties(object, optional, false);
            }
        },
    ));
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
    for key in ["properties", "$defs"] {
        if let Some(Value::Object(entries)) = object.get_mut(key) {
            for entry in entries.values_mut() {
                apply_optional_arguments(entry, optional);
            }
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child) = object.get_mut(key) {
            apply_optional_arguments(child, optional);
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = object.get_mut(key) {
            for branch in branches {
                apply_optional_arguments(branch, optional);
            }
        }
    }
    transform_optional_properties(object, optional, true);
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

fn transform_optional_properties(
    schema: &mut serde_json::Map<String, Value>,
    optional: OptionalArguments,
    make_nullable: bool,
) {
    let mut required: Vec<Value> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|entry| entry.is_string())
        .cloned()
        .collect();
    let Some(Value::Object(properties)) = schema.get_mut("properties") else {
        return;
    };
    for (name, property) in properties.iter_mut() {
        if required.iter().any(|entry| entry == name.as_str()) {
            continue;
        }
        match optional {
            OptionalArguments::Omittable => omit_null(property),
            OptionalArguments::NullableRequired => {
                if make_nullable {
                    add_null(property);
                }
                required.push(Value::String(name.clone()));
            }
        }
    }
    if optional == OptionalArguments::NullableRequired && !required.is_empty() {
        schema.insert("required".to_owned(), Value::Array(required));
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
        let has_enum = object.contains_key("enum");
        if !object.contains_key("anyOf") {
            let enum_only = matches!(object.get("enum"), Some(Value::Array(_)));
            match object.get_mut("type") {
                Some(Value::String(kind)) if kind == "null" => return,
                Some(kind @ Value::String(_)) => {
                    *kind = Value::Array(vec![kind.take(), Value::from("null")]);
                }
                Some(Value::Array(types)) => {
                    if !types.iter().any(|kind| kind == "null") {
                        types.push(Value::from("null"));
                    }
                }
                None if enum_only => {}
                _ => return wrap_nullable(object),
            }
            if let Some(Value::Array(values)) = object.get_mut("enum")
                && !values.iter().any(Value::is_null)
            {
                values.push(Value::Null);
            }
            return;
        }
        if !object.contains_key("type")
            && !has_enum
            && let Some(Value::Array(alternatives)) = object.get_mut("anyOf")
        {
            let null = serde_json::json!({"type": "null"});
            if !alternatives.contains(&null) {
                alternatives.push(null);
            }
            return;
        }
    }
    wrap_nullable(object);
}

fn wrap_nullable(object: &mut serde_json::Map<String, Value>) {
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
        if let [Value::Object(only)] = alternatives.as_mut_slice()
            && before > 1
        {
            let only = std::mem::take(only);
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

//! Descriptions of installed settings, generated from their readers on demand.

use super::Settings;
use rig_core::schemars::{JsonSchema, generate::SchemaSettings};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

#[derive(Debug, Clone, Copy)]
pub(super) struct Registration {
    schema: fn() -> Value,
    accepts: fn(&Settings, &str) -> bool,
}

impl Registration {
    pub(super) fn of<T: JsonSchema + DeserializeOwned + Default>() -> Self {
        Self {
            schema: || {
                SchemaSettings::default()
                    .with(|s| s.inline_subschemas = true)
                    .into_generator()
                    .into_root_schema_for::<T>()
                    .into()
            },
            accepts: |settings, name| settings.get::<T>(name).is_ok(),
        }
    }
}

/// A settings table read by an installed plugin. No unrecognized keys are listed.
#[derive(Debug, Serialize)]
pub struct Section {
    pub name: String,
    pub description: String,
    pub fields: Vec<Field>,
}

/// One declared field. A secret only reports whether the file sets it.
#[derive(Debug, Serialize)]
pub struct Field {
    pub path: Vec<String>,
    pub description: String,
    pub kind: &'static str,
    pub choices: Vec<(String, String)>,
    pub default: Value,
    pub apply: &'static str,
    pub secret: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

impl Settings {
    /// Describe the registered sections against a fresh file without applying it.
    pub fn sections(&self, file: &Settings) -> Vec<Section> {
        self.read
            .iter()
            .map(|(name, registration)| {
                let schema = (registration.schema)();
                let mut fields = Vec::new();
                fields_in(
                    &schema,
                    file.tables.get(name),
                    &mut vec![name.clone()],
                    &mut fields,
                );
                Section {
                    name: name.clone(),
                    description: description(&schema),
                    fields,
                }
            })
            .collect()
    }

    /// Whether the registered reader accepts this table. Unknown sections are refused.
    /// Do not send the reader's diagnostic to a client: it can quote private inputs.
    pub fn accepts(&self, file: &Settings, section: &str) -> bool {
        file.problems.is_empty()
            && self
                .read
                .get(section)
                .is_some_and(|reader| (reader.accepts)(file, section))
    }
}

fn description(schema: &Value) -> String {
    schema
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn ty(schema: &Value) -> Option<&str> {
    let types = schema.get("type")?;
    types.as_str().or_else(|| {
        types
            .as_array()?
            .iter()
            .filter_map(Value::as_str)
            .find(|ty| *ty != "null")
    })
}

fn kind(schema: &Value) -> &'static str {
    match ty(schema) {
        Some("boolean") => "switch",
        Some("integer" | "number") => "number",
        Some("string") if schema.get("enum").is_some() => "choice",
        Some("string") => "text",
        Some("array") if schema.get("items").and_then(ty) == Some("string") => "list",
        _ => "unsupported",
    }
}

// Never pass a whole table through a scalar field, even in a malformed file.
fn scalar(kind: &str, value: &Value) -> bool {
    match kind {
        "switch" => value.is_boolean(),
        "number" => value.is_number(),
        "choice" | "text" => value.is_string(),
        "list" => value
            .as_array()
            .is_some_and(|values| values.iter().all(Value::is_string)),
        _ => false,
    }
}

fn fields_in(
    schema: &Value,
    table: Option<&toml::Value>,
    path: &mut Vec<String>,
    out: &mut Vec<Field>,
) {
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return;
    };
    let public = schema.get("x-rig-public").and_then(Value::as_bool) == Some(true);
    for (key, field) in properties {
        path.push(key.clone());
        let current = table.and_then(|table| table.get(key));
        let private = ["writeOnly", "x-rig-secret"]
            .iter()
            .any(|k| field.get(*k).and_then(Value::as_bool) == Some(true));
        if !private && field.get("properties").is_some() {
            fields_in(field, current, path, out);
        } else {
            let kind = kind(field);
            let secret = private
                || !field
                    .get("x-rig-public")
                    .and_then(Value::as_bool)
                    .unwrap_or(public);
            let visible = |v: &Value| !secret && scalar(kind, v);
            let default = field
                .get("default")
                .filter(|v| visible(v))
                .cloned()
                .unwrap_or_default();
            let value = current
                .filter(|_| !secret && kind != "unsupported")
                .and_then(|v| serde_json::to_value(v).ok())
                .filter(visible);
            let choices = field
                .get("enum")
                .filter(|_| !secret)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(|name| (name.to_owned(), name.to_owned()))
                .collect();
            out.push(Field {
                path: path.clone(),
                kind,
                description: description(field),
                choices,
                default,
                secret,
                value,
                set: secret.then_some(current.is_some()),
                apply: if field.get("x-rig-apply").and_then(Value::as_str) == Some("now") {
                    "now"
                } else {
                    "reload"
                },
            });
        }
        path.pop();
    }
}

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use super::{OptionalArguments, apply_optional_arguments, args_schema, args_schema_with};
use crate::tool::decode_args;
use crate::tool::validate::validate;

#[derive(Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct PageArgs {
    query: String,
    after: Option<String>,
}

#[derive(Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
enum SortOrder {
    Asc,
    Desc,
}

#[derive(Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct NestedArgs {
    page: PageArgs,
    order: Option<SortOrder>,
    tags: Vec<Option<String>>,
}

#[test]
fn omittable_default_leaves_optional_fields_out_of_required_and_non_nullable() {
    let schema = args_schema::<PageArgs>();
    assert_eq!(
        schema,
        args_schema_with::<PageArgs>(OptionalArguments::Omittable)
    );
    assert_eq!(schema.get("required"), Some(&json!(["query"])));
    assert_eq!(
        schema.pointer("/properties/after"),
        Some(&json!({"type": "string"}))
    );
    assert_eq!(schema.get("additionalProperties"), Some(&json!(false)));

    // Omitting `after` validates and decodes to `None`.
    let omitted = json!({"query": "rust"});
    assert!(validate(&schema, &omitted).is_ok());
    let decoded: PageArgs =
        decode_args(&omitted).unwrap_or_else(|e| panic!("omitted decodes: {e}"));
    assert_eq!(
        decoded,
        PageArgs {
            query: "rust".into(),
            after: None,
        }
    );
}

#[test]
fn nullable_required_puts_optional_fields_in_required_with_null_type() {
    let schema = args_schema_with::<PageArgs>(OptionalArguments::NullableRequired);
    assert_eq!(schema.get("required"), Some(&json!(["query", "after"])));
    assert_eq!(
        schema.pointer("/properties/after"),
        Some(&json!({"type": ["string", "null"]}))
    );
    assert_eq!(schema.get("additionalProperties"), Some(&json!(false)));

    // Sending `after: null` validates and decodes to `None`.
    let with_null = json!({"query": "rust", "after": null});
    assert!(validate(&schema, &with_null).is_ok());
    let decoded: PageArgs = decode_args(&with_null).unwrap_or_else(|e| panic!("null decodes: {e}"));
    assert_eq!(
        decoded,
        PageArgs {
            query: "rust".into(),
            after: None,
        }
    );

    // Sending a string value validates and decodes to `Some(...)`.
    let with_value = json!({"query": "rust", "after": "cursor_2"});
    assert!(validate(&schema, &with_value).is_ok());
    let decoded: PageArgs =
        decode_args(&with_value).unwrap_or_else(|e| panic!("string decodes: {e}"));
    assert_eq!(
        decoded,
        PageArgs {
            query: "rust".into(),
            after: Some("cursor_2".into()),
        }
    );

    // Omitting `after` fails validation under NullableRequired because `after` is required.
    let omitted = json!({"query": "rust"});
    assert!(validate(&schema, &omitted).is_err());
}

#[test]
fn apply_optional_arguments_transforms_manual_and_nested_schemas() {
    let mut manual = json!({
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "after": {"type": "string"},
            "nested": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"}
                }
            }
        },
        "required": ["query"]
    });
    apply_optional_arguments(&mut manual, OptionalArguments::NullableRequired);
    assert_eq!(
        manual.get("required"),
        Some(&json!(["query", "after", "nested"]))
    );
    assert_eq!(
        manual.pointer("/properties/after"),
        Some(&json!({"type": ["string", "null"]}))
    );
    assert_eq!(
        manual.pointer("/properties/nested/required"),
        Some(&json!(["limit"]))
    );
    assert_eq!(
        manual.pointer("/properties/nested/properties/limit"),
        Some(&json!({"type": ["integer", "null"]}))
    );

    // Nested derived enum and Vec<Option<String>> work under NullableRequired.
    let nested = args_schema_with::<NestedArgs>(OptionalArguments::NullableRequired);
    assert_eq!(
        nested.get("required"),
        Some(&json!(["page", "tags", "order"]))
    );
    let valid = json!({
        "page": {"query": "a", "after": null},
        "order": null,
        "tags": ["x", null]
    });
    assert!(validate(&nested, &valid).is_ok());
    let decoded: NestedArgs = decode_args(&valid).unwrap_or_else(|e| panic!("nested decodes: {e}"));
    assert_eq!(decoded.order, None);
    assert_eq!(decoded.page.after, None);
    assert_eq!(decoded.tags, vec![Some("x".into()), None]);
}

#[derive(Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DefaultFieldArgs {
    query: String,
    after: Option<String>,
    #[serde(default)]
    limit: u32,
}

#[test]
fn serde_default_non_option_field_stays_non_nullable_under_nullable_required() {
    let schema = args_schema_with::<DefaultFieldArgs>(OptionalArguments::NullableRequired);
    assert_eq!(
        schema.get("required"),
        Some(&json!(["query", "after", "limit"]))
    );
    // `Option<String>` stays nullable while `#[serde(default)] limit: u32`
    // stays integer-only so the schema never authorizes `null` for a `u32`.
    assert_eq!(
        schema.pointer("/properties/after"),
        Some(&json!({"type": ["string", "null"]}))
    );
    assert_eq!(
        schema.pointer("/properties/limit/type"),
        Some(&json!("integer"))
    );

    let valid = json!({"query": "rust", "after": null, "limit": 25});
    assert!(validate(&schema, &valid).is_ok());
    let decoded: DefaultFieldArgs =
        decode_args(&valid).unwrap_or_else(|e| panic!("valid decodes: {e}"));
    assert_eq!(
        decoded,
        DefaultFieldArgs {
            query: "rust".into(),
            after: None,
            limit: 25,
        }
    );

    // Sending `limit: null` must be rejected by the schema itself.
    let null_limit = json!({"query": "rust", "after": null, "limit": null});
    assert!(validate(&schema, &null_limit).is_err());
}

#[test]
fn only_string_entries_select_required_properties() {
    let mut schema = json!({
        "properties": {
            "a": {"type": ["string", "null"]},
            "1": {"type": ["integer", "null"]}
        },
        "required": ["missing", 1, "a", "a"]
    });
    apply_optional_arguments(&mut schema, OptionalArguments::Omittable);
    assert_eq!(
        schema.get("required"),
        Some(&json!(["missing", 1, "a", "a"]))
    );
    assert_eq!(
        schema.pointer("/properties/1/type"),
        Some(&json!("integer"))
    );
    assert_eq!(
        schema.pointer("/properties/a/type"),
        Some(&json!(["string", "null"]))
    );

    apply_optional_arguments(&mut schema, OptionalArguments::NullableRequired);
    assert_eq!(
        schema.get("required"),
        Some(&json!(["missing", "a", "a", "1"]))
    );
}

#[test]
fn add_null_handles_const_and_boolean_false_soundly() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "order": {"type": "string", "const": "asc"},
            "never": false
        },
        "required": []
    });
    apply_optional_arguments(&mut schema, OptionalArguments::NullableRequired);
    let mut required: Vec<&str> = schema
        .get("required")
        .and_then(serde_json::Value::as_array)
        .map(|arr| arr.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    required.sort_unstable();
    assert_eq!(required, vec!["never", "order"]);

    // Both `null` and the original valid value pass; unrelated strings still fail.
    assert!(validate(&schema, &json!({"order": null, "never": null})).is_ok());
    assert!(validate(&schema, &json!({"order": "asc", "never": null})).is_ok());
    assert!(validate(&schema, &json!({"order": "desc", "never": null})).is_err());
    assert!(validate(&schema, &json!({"order": null, "never": 1})).is_err());
}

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

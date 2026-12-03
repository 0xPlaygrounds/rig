//! Shared JSON-schema sanitizer for providers with strict structured-output
//! restrictions (OpenAI, Anthropic). The common core drops optional opaque
//! properties, enforces `additionalProperties: false`, marks all remaining
//! properties required, recurses into `$defs`/`properties`/`items`/combinators,
//! and merges `oneOf` into `anyOf`; [`SanitizeOptions`] flags carry the
//! per-provider deltas.

/// Per-provider deltas applied by [`sanitize_schema`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct SanitizeOptions {
    /// OpenAI does not allow sibling keywords next to `$ref`; strip everything
    /// except `$ref` and stop descending into that node.
    pub(crate) strip_ref_siblings: bool,
    /// OpenAI requires `properties` on all object schemas, even empty ones.
    pub(crate) inject_empty_properties: bool,
    /// Anthropic does not support numerical constraints on integer/number
    /// types (`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`,
    /// `multipleOf`).
    pub(crate) strip_numeric_constraints: bool,
}

/// Whether `schema` is opaque: it states no JSON type, combinator, reference,
/// object properties, enum, or constant value, so strict constrained-decoding
/// modes cannot compile it.
fn is_opaque_schema(schema: &serde_json::Value) -> bool {
    match schema {
        serde_json::Value::Bool(true) => true,
        serde_json::Value::Object(obj) => ![
            "type",
            "anyOf",
            "oneOf",
            "allOf",
            "$ref",
            "properties",
            "enum",
            "const",
        ]
        .iter()
        .any(|key| obj.contains_key(*key)),
        _ => false,
    }
}

/// Drops optional opaque properties from an object schema before strict
/// encoders rewrite `required`.
///
/// Properties listed in `required` are never dropped. If every property in a
/// non-empty `properties` map is opaque, all of them are kept so strict
/// encoders that fall back to non-strict still do so instead of stripping a
/// tool's only parameters.
pub(crate) fn drop_optional_opaque_properties(
    obj: &mut serde_json::Map<String, serde_json::Value>,
) {
    let required: Vec<String> = obj
        .get("required")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    let Some(serde_json::Value::Object(properties)) = obj.get_mut("properties") else {
        return;
    };

    if properties.is_empty() {
        return;
    }

    let keeps_any = properties
        .iter()
        .any(|(name, prop)| required.iter().any(|req| req == name) || !is_opaque_schema(prop));
    if !keeps_any {
        return;
    }

    let to_remove: Vec<String> = properties
        .iter()
        .filter(|(name, prop)| !required.iter().any(|req| req == *name) && is_opaque_schema(prop))
        .map(|(name, _)| name.clone())
        .collect();

    for key in to_remove {
        crate::json_utils::remove_preserving_order(properties, &key);
    }
}

/// Recursively rewrites `schema` in place to respect a provider's structured
/// output restrictions. See [`SanitizeOptions`] for the provider-specific
/// behavior.
pub(crate) fn sanitize_schema(schema: &mut serde_json::Value, options: SanitizeOptions) {
    use serde_json::Value;

    if let Value::Object(obj) = schema {
        if options.strip_ref_siblings && obj.contains_key("$ref") {
            obj.retain(|k, _| k == "$ref");
            return;
        }

        let is_object_schema = obj.get("type") == Some(&Value::String("object".to_string()))
            || obj.contains_key("properties");

        if options.inject_empty_properties && is_object_schema && !obj.contains_key("properties") {
            obj.insert("properties".to_string(), Value::Object(Default::default()));
        }

        if is_object_schema && !obj.contains_key("additionalProperties") {
            obj.insert("additionalProperties".to_string(), Value::Bool(false));
        }

        if is_object_schema {
            drop_optional_opaque_properties(obj);
        }

        if let Some(Value::Object(properties)) = obj.get("properties") {
            let prop_keys = properties.keys().cloned().map(Value::String).collect();
            obj.insert("required".to_string(), Value::Array(prop_keys));
        }

        if options.strip_numeric_constraints {
            let is_numeric_schema = obj.get("type") == Some(&Value::String("integer".to_string()))
                || obj.get("type") == Some(&Value::String("number".to_string()));

            if is_numeric_schema {
                for key in [
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                    "multipleOf",
                ] {
                    crate::json_utils::remove_preserving_order(obj, key);
                }
            }
        }

        if let Some(defs) = obj.get_mut("$defs")
            && let Value::Object(defs_obj) = defs
        {
            for (_, def_schema) in defs_obj.iter_mut() {
                sanitize_schema(def_schema, options);
            }
        }

        if let Some(properties) = obj.get_mut("properties")
            && let Value::Object(props) = properties
        {
            for (_, prop_value) in props.iter_mut() {
                sanitize_schema(prop_value, options);
            }
        }

        if let Some(items) = obj.get_mut("items") {
            sanitize_schema(items, options);
        }

        // Neither provider supports oneOf; convert to anyOf, merging into an
        // existing anyOf array if present.
        if let Some(one_of) = crate::json_utils::remove_preserving_order(obj, "oneOf") {
            match obj.get_mut("anyOf") {
                Some(Value::Array(existing)) => {
                    if let Value::Array(mut incoming) = one_of {
                        existing.append(&mut incoming);
                    }
                }
                _ => {
                    obj.insert("anyOf".to_string(), one_of);
                }
            }
        }

        for key in ["anyOf", "allOf"] {
            if let Some(variants) = obj.get_mut(key)
                && let Value::Array(variants_array) = variants
            {
                for variant in variants_array.iter_mut() {
                    sanitize_schema(variant, options);
                }
            }
        }
    }
}

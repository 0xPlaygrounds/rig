//! The merge that assembles a streamed Chat tool call from its fragments and
//! folds stored reasoning details back into a message.

/// Whether `key` holds string fragments that concatenate across streamed chunks.
fn is_fragment_key(key: &str) -> bool {
    matches!(
        key,
        "content"
            | "input"
            | "refusal"
            | "reasoning"
            | "reasoning_content"
            | "reasoning_text"
            | "thinking"
            | "tool_plan"
            | "transcript"
            | "data"
            | "arguments"
            | "text"
            | "summary"
    )
}

/// Merge one streamed fragment of a provider object into what arrived so
/// far: fragment strings concatenate, arrays extend, objects merge key by key.
/// A value never replaces a non-null value of another JSON type, a `null` or
/// empty string never erases a value, and a literal `null` `arguments`
/// placeholder gives way to the first real fragment.
pub(crate) fn merge_fields(
    target: &mut serde_json::Map<String, serde_json::Value>,
    delta: &serde_json::Map<String, serde_json::Value>,
) {
    merge_fields_inner(target, delta, None);
}

/// [`merge_fields`] while omitting one top-level key (`skip`), avoiding
/// inserting and immediately removing stream-only fields such as `index`.
pub(crate) fn merge_fields_excluding(
    target: &mut serde_json::Map<String, serde_json::Value>,
    delta: &serde_json::Map<String, serde_json::Value>,
    skip: &str,
) {
    merge_fields_inner(target, delta, Some(skip));
}

fn merge_fields_inner(
    target: &mut serde_json::Map<String, serde_json::Value>,
    delta: &serde_json::Map<String, serde_json::Value>,
    skip: Option<&str>,
) {
    use serde_json::Value;
    for (key, value) in delta {
        if skip == Some(key.as_str()) {
            continue;
        }
        let fragment = is_fragment_key(key.as_str());
        match (target.get_mut(key), value) {
            (Some(_), Value::Null) => {}
            (Some(Value::String(existing)), Value::String(more)) if fragment => {
                if key == "arguments"
                    && existing.as_bytes().first() != Some(&b'{')
                    && existing.trim() == "null"
                    && !more.trim().is_empty()
                {
                    existing.clear();
                }
                existing.push_str(more);
            }
            (Some(Value::String(existing)), Value::String(more))
                if more.is_empty() && !existing.is_empty() => {}
            (Some(Value::Array(existing)), Value::Array(more)) => {
                existing.extend(more.iter().cloned());
            }
            (Some(Value::Object(existing)), Value::Object(more)) => {
                merge_fields_inner(existing, more, None);
            }
            (Some(existing), more)
                if !existing.is_null()
                    && std::mem::discriminant(existing) != std::mem::discriminant(more) => {}
            _ => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests;

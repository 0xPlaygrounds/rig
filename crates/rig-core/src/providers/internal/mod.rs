//! Shared frame classification and tool-call id spelling. Companion providers
//! use these helpers from their [`Decoder`](crate::wire::Decoder)s and
//! encoders.
//!
//! ```
//! use rig_core::providers::internal::wire::classify_untyped_line;
//! use rig_core::wire::WireEvent;
//!
//! let event: WireEvent<serde_json::Value> = classify_untyped_line(br#"{"done":true}"#);
//! assert!(matches!(event, WireEvent::Known(_)));
//! ```

pub(crate) mod chat;
pub(crate) mod schema;
/// The frame classifiers every JSON wire's decoder delegates to.
pub mod wire;
pub mod wire_ids;

/// A JSON object written as `json!` writes one, with each value moved in
/// through `Value::from`: `json!` copies every value it interpolates, so a
/// request body built around owned values is built with this instead.
macro_rules! object {
    ($($key:literal: $value:expr),* $(,)?) => {
        serde_json::Value::Object(serde_json::Map::from_iter([
            $(($key.to_owned(), serde_json::Value::from($value))),*
        ]))
    };
}
pub(crate) use object;

/// An object of the `fields` that are present, in order.
pub(crate) fn set_fields<const N: usize>(
    fields: [(&str, Option<serde_json::Value>); N],
) -> serde_json::Map<String, serde_json::Value> {
    fields
        .into_iter()
        .filter_map(|(key, value)| value.map(|value| (key.to_owned(), value)))
        .collect()
}

/// `option` refused for `reason`, but for a cache key, which is unrouted.
pub(crate) fn refuse_all(
    option: crate::completion::options::SetOption<'_>,
    reason: &str,
) -> crate::completion::options::Mapping {
    use crate::completion::options::{Mapping, SetOption};
    match option {
        SetOption::Reasoning(_)
        | SetOption::Cache(_)
        | SetOption::CacheMode(_)
        | SetOption::ServiceTier(_)
        | SetOption::Verbosity(_)
        | SetOption::ParallelToolCalls(_)
        | SetOption::TopP(_)
        | SetOption::Seed(_)
        | SetOption::Stop(_) => Mapping::unsupported(reason),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

/// Generate a 21-character URL-safe random identifier for transport headers.
/// Not cryptographically secure; collisions are possible.
fn transport_id() -> String {
    const ALPHABET: &[u8; 64] = b"_-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const LEN: usize = 21;
    std::iter::repeat_with(|| {
        let idx = fastrand::usize(..ALPHABET.len());
        ALPHABET.get(idx).copied().unwrap_or(b'_') as char
    })
    .take(LEN)
    .collect()
}

/// The id a transport header carries: the request's cache key, so one
/// conversation's requests share it, or a fresh id without one. The only way
/// to a random id, which must never reach a request body or a record.
pub(in crate::providers) fn session_id(cache_key: Option<&str>) -> String {
    cache_key.map_or_else(transport_id, str::to_owned)
}

/// `builder` with the credential header `name: value`, marked sensitive so
/// the request's `Debug` hides it. An unusable value stays the builder's error.
pub(crate) fn credential_header(
    builder: http::request::Builder,
    name: &str,
    value: &str,
) -> http::request::Builder {
    let mut builder = builder.header(name, value);
    if let Some(header) = builder.headers_mut().and_then(|h| h.get_mut(name)) {
        header.set_sensitive(true);
    }
    builder
}

/// [`session_id`] for `request`. The cache key is a routing hint, which a
/// header carries outside the option mapping.
pub(in crate::providers) fn request_session_id(
    request: &crate::completion::CompletionRequest,
) -> String {
    session_id(request.options.cache_key.as_deref())
}

/// Serde for a dialect that is a registered `const`: the name is the whole
/// wire format, so a host storing a wire cannot reconstitute a dialect
/// with somebody else's base URL, and an unknown name is an error rather
/// than a silent default.
pub(crate) mod named_dialect {
    /// Write the dialect's name, refusing a value that is not the registered
    /// constant of that name: writing only its name would silently lose
    /// its payload.
    pub(crate) fn serialize<S: serde::Serializer>(
        serializer: S,
        family: &str,
        name: &str,
        registered: bool,
    ) -> Result<S::Ok, S::Error> {
        if !registered {
            return Err(serde::ser::Error::custom(format!(
                "an unregistered or modified {family} dialect cannot be persisted by name; \
                 use configuration overrides"
            )));
        }
        serializer.serialize_str(name)
    }

    /// Read a name and look the dialect up among the family's constants.
    pub(crate) fn deserialize<'de, D, T>(
        deserializer: D,
        family: &str,
        by_name: impl FnOnce(&str) -> Option<T>,
    ) -> Result<T, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let name = <String as serde::Deserialize>::deserialize(deserializer)?;
        by_name(&name).ok_or_else(|| {
            serde::de::Error::custom(format!("`{name}` is not a registered {family} dialect"))
        })
    }
}

/// Append `pairs` to `path` as a percent-encoded query string.
/// Encoding preserves cursor delimiters and prevents query-parameter injection.
pub(crate) fn with_query_pairs(path: &str, pairs: &[(&str, &str)]) -> String {
    let query = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(pairs)
        .finish();
    format!("{path}?{query}")
}

#[cfg(test)]
mod tests;

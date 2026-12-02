//! The link to a session's tool calls in PostHog's activity explorer, which the agent can cite
//! instead of listing the calls it made.

use serde_json::json;

use crate::SPAN;

/// The explorer's table of the tool calls of session `session_id` of project `project_id`, in
/// the order they were made. `ingestion_host` is where events are sent: its app is the same host
/// without `.i`, as `us.i.posthog.com` is `us.posthog.com`.
pub fn session_calls(ingestion_host: &str, project_id: &str, session_id: &str) -> String {
    let app = ingestion_host
        .trim_end_matches('/')
        .replacen(".i.posthog.com", ".posthog.com", 1);
    let mut source = json!({
        "kind": "EventsQuery",
        "select": [
            "*",
            "timestamp",
            "properties.agent_name",
            "properties.intent",
            "properties.tool",
            "properties.command",
            "properties.arguments",
            "properties.success",
            "properties.error_kind",
            "properties.duration_ms",
        ],
        "event": SPAN,
        "properties": [{
            "type": "event",
            "key": "$session_id",
            "operator": "exact",
            "value": [session_id],
        }],
        "orderBy": ["timestamp ASC"],
    });
    if let (Some(start), Some(source)) = (started(session_id), source.as_object_mut()) {
        source.insert("after".into(), start.into());
    }
    let query = json!({ "kind": "DataTableNode", "full": true, "source": source });
    format!(
        "{app}/project/{}/activity/explore#q={}",
        encode(project_id),
        encode(&query.to_string())
    )
}

/// When a rig session started: its id begins with the Unix time in seconds.
fn started(session_id: &str) -> Option<String> {
    let seconds = session_id.split('-').next()?.parse().ok()?;
    let start = chrono::DateTime::from_timestamp(seconds, 0)?;
    Some(start.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
}

/// Percent-encodes every byte but the unreserved ones.
fn encode(text: &str) -> String {
    text.bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(byte).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests;

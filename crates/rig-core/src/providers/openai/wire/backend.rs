//! Responses-backend event classifier for GPT Live `response.event` frames.

use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::json_utils::Lenient;
use crate::live::{OptObj, OptStr};
use crate::providers::internal::wire::decode_known;
use crate::providers::openai::gpt_live::BackendEvent;
use crate::providers::openai::responses_api::streaming::{
    classify_response_frame, is_lifecycle_event, is_response_error, terminal_status,
};
use crate::wire::WireEvent;

/// Terminal classification of a nested Responses backend event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BackendTerminal {
    /// Non-terminal event.
    None,
    /// Backend response completed (`response.completed`).
    Completed,
    /// Backend response failed, ended incomplete, was cancelled, or errored.
    Failed,
}

/// Decoded nested Responses event from a `response.event` frame.
pub(crate) struct DecodedBackendEvent {
    pub(crate) delegation: Option<String>,
    pub(crate) response: Option<String>,
    pub(crate) event: BackendEvent,
    pub(crate) terminal: BackendTerminal,
}

// Read only ownership fields from the original frame. The value classifier
// checks duplicate tags, but a JSON map keeps only the last copy of other keys.
#[derive(Deserialize)]
struct ResponseIds<'a> {
    #[serde(default, borrow)]
    response_id: OptStr<'a>,
    #[serde(default, borrow)]
    response: OptObj<ResponseBody<'a>>,
}

#[derive(Deserialize)]
struct ResponseBody<'a> {
    #[serde(default, borrow)]
    id: OptStr<'a>,
}

/// Decode a nested Responses event from `response.event` using rig's Responses
/// stream classifier. Total: malformed payloads return `None` without closing
/// the live session.
pub(crate) fn decode_backend_response_event(
    delegation: Option<String>,
    top_response: Option<String>,
    raw_event: &RawValue,
) -> Option<DecodedBackendEvent> {
    let (frame, known) = match classify_response_frame(raw_event.get()) {
        WireEvent::Known(frame) => (frame, true),
        WireEvent::Unknown { event_type, value } if !event_type.is_empty() => {
            (value.value().clone(), false)
        }
        WireEvent::Unknown { .. } | WireEvent::Corrupt(_) => return None,
    };
    // Unknown and unary payloads are opaque. Only the envelope can bind them.
    let mut response = top_response;
    if known
        && frame.get("type").is_some()
        && (frame.get("response_id").is_some() || frame.get("response").is_some())
    {
        let ids: ResponseIds<'_> = decode_known(raw_event.get().as_bytes()).ok()?;
        let nested = ids.response_id.as_option();
        let body = ids.response.0.as_ref().and_then(|r| r.id.as_option());
        for id in [nested, body]
            .into_iter()
            .flatten()
            .filter(|s| !s.is_empty())
        {
            match response.as_deref() {
                Some(known) if known != id => return None,
                None => response = Some(id.to_owned()),
                Some(_) => {}
            }
        }
    }
    let mut terminal = BackendTerminal::None;
    let event = match frame.str("type").unwrap_or("response") {
        _ if known && is_response_error(&frame) => {
            terminal = BackendTerminal::Failed;
            BackendEvent::Lifecycle {
                kind: "error".to_owned(),
                status: Some("failed".to_owned()),
                error: Some(raw_event.get().to_owned()),
            }
        }
        tag if is_lifecycle_event(tag) => {
            let status = text(&frame, "/response/status");
            // Settle the round as Responses would, but publish the stated status.
            terminal = match terminal_status(tag, status) {
                Some("completed") => BackendTerminal::Completed,
                Some(_) => BackendTerminal::Failed,
                None => BackendTerminal::None,
            };
            BackendEvent::Lifecycle {
                kind: tag.to_owned(),
                status: status.map(str::to_owned),
                error: text(&frame, "/response/error/message")
                    .or_else(|| text(&frame, "/error/message"))
                    .map(str::to_owned),
            }
        }
        "response.output_text.delta" => {
            BackendEvent::TextDelta(frame.str("delta").unwrap_or_default().to_owned())
        }
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            BackendEvent::ReasoningDelta(frame.str("delta").unwrap_or_default().to_owned())
        }
        kind => {
            let call = match kind {
                "response.output_item.done" => tool_call(&frame),
                _ => None,
            };
            call.unwrap_or(BackendEvent::Other {
                kind: kind.to_owned(),
                payload: frame,
            })
        }
    };
    Some(DecodedBackendEvent {
        delegation,
        response,
        event,
        terminal,
    })
}

fn text<'a>(frame: &'a Value, path: &str) -> Option<&'a str> {
    frame.at(path)?.as_str().filter(|s| !s.is_empty())
}

fn tool_call(frame: &Value) -> Option<BackendEvent> {
    let item = frame.get("item")?;
    if item.str("type") != Some("function_call") {
        return None;
    }
    // An output item id cannot identify a function_call_output.
    let call = item.str("call_id").filter(|id| !id.is_empty())?;
    Some(BackendEvent::ToolCall {
        call: call.to_owned(),
        name: item.str("name").unwrap_or_default().to_owned(),
        arguments: item.str("arguments").unwrap_or_default().to_owned(),
    })
}

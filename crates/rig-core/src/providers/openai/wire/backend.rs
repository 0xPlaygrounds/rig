//! Responses-backend event classifier for GPT Live `response.event` frames.

use serde_json::Value;
use serde_json::value::RawValue;

use crate::providers::openai::gpt_live::BackendEvent;
use crate::providers::openai::responses_api::streaming::{
    ResponsesEvent, classify_responses_payload,
};
use crate::wire::WireEvent;

/// Terminal classification of a nested Responses backend event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BackendTerminal {
    /// Non-terminal event.
    None,
    /// Backend response completed (`response.completed`).
    Completed,
    /// Backend response failed, ended incomplete, or errored.
    Failed,
}

/// Decoded nested Responses event from a `response.event` frame.
pub(crate) struct DecodedBackendEvent {
    pub(crate) delegation: Option<String>,
    pub(crate) response: Option<String>,
    pub(crate) event: BackendEvent,
    pub(crate) terminal: BackendTerminal,
}

/// Decode a nested Responses event from `response.event` using rig's Responses
/// stream classifier. Total: malformed payloads return `None` without closing
/// the live session.
pub(crate) fn decode_backend_response_event(
    delegation: Option<String>,
    top_response: Option<String>,
    raw_event: &RawValue,
) -> Option<DecodedBackendEvent> {
    let classified = classify_responses_payload(raw_event.get());
    match classified {
        WireEvent::Known(ResponsesEvent::Frame { kind, frame, .. }) => {
            let response = frame
                .get("response_id")
                .and_then(Value::as_str)
                .or_else(|| frame.pointer("/response/id").and_then(Value::as_str))
                .filter(|id| !id.is_empty())
                .map(str::to_owned)
                .or(top_response);
            let terminal = match kind.as_str() {
                "response.completed" => BackendTerminal::Completed,
                "response.failed" | "response.incomplete" => BackendTerminal::Failed,
                _ => BackendTerminal::None,
            };
            let event = match kind.as_str() {
                "response.created"
                | "response.queued"
                | "response.in_progress"
                | "response.completed"
                | "response.failed"
                | "response.incomplete" => {
                    let status = frame
                        .pointer("/response/status")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    let error = frame
                        .pointer("/response/error/message")
                        .and_then(Value::as_str)
                        .or_else(|| frame.pointer("/error/message").and_then(Value::as_str))
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    BackendEvent::Lifecycle {
                        kind,
                        status,
                        error,
                    }
                }
                "response.output_text.delta" => BackendEvent::TextDelta(
                    frame
                        .get("delta")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                ),
                "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                    BackendEvent::ReasoningDelta(
                        frame
                            .get("delta")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    )
                }
                "response.output_item.done"
                    if frame.pointer("/item/type").and_then(Value::as_str)
                        == Some("function_call") =>
                {
                    // Require a non-empty `call_id`; never substitute the
                    // output item `id`, which is not a valid `call_id` for
                    // `function_call_output`.
                    match frame
                        .pointer("/item/call_id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                    {
                        Some(call_id) => {
                            let name = frame
                                .pointer("/item/name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            let arguments = frame
                                .pointer("/item/arguments")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            BackendEvent::ToolCall {
                                call: call_id.to_owned(),
                                name,
                                arguments,
                            }
                        }
                        None => BackendEvent::Other {
                            kind,
                            payload: frame,
                        },
                    }
                }
                _ => BackendEvent::Other {
                    kind,
                    payload: frame,
                },
            };
            Some(DecodedBackendEvent {
                delegation,
                response,
                event,
                terminal,
            })
        }
        WireEvent::Known(ResponsesEvent::Failure(message)) => Some(DecodedBackendEvent {
            delegation,
            response: top_response,
            event: BackendEvent::Lifecycle {
                kind: "error".to_owned(),
                status: Some("failed".to_owned()),
                error: Some(message),
            },
            terminal: BackendTerminal::Failed,
        }),
        WireEvent::Known(ResponsesEvent::Whole(payload)) => Some(DecodedBackendEvent {
            delegation,
            response: top_response,
            event: BackendEvent::Other {
                kind: "response".to_owned(),
                payload,
            },
            terminal: BackendTerminal::None,
        }),
        WireEvent::Known(ResponsesEvent::Sentinel) => None,
        WireEvent::Unknown { event_type, value } => {
            (!event_type.is_empty()).then(|| DecodedBackendEvent {
                delegation,
                response: top_response,
                event: BackendEvent::Other {
                    kind: event_type,
                    payload: value.value().clone(),
                },
                terminal: BackendTerminal::None,
            })
        }
        WireEvent::Corrupt(_) => None,
    }
}

//! Request and response types for the OpenAI Responses API.
//! Endpoint and dialect configuration lives in [`wire`].
//!
//! ```no_run
//! use rig_core::providers::openai::{self, OpenAI};
//!
//! # fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAI::from_env()?.responses(openai::GPT_5_2);
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

use super::wire::Route;
use crate::completion;
use crate::completion::history::Replay;
use crate::completion::options::{BaseInput, CacheRetention, FinalBody, RawAt, Rewrite};
use crate::error::EncodeError;
use crate::json_utils;
use crate::json_utils::Lenient;
use crate::message::{AssistantContent, Message, UserContent};
#[cfg(test)]
use crate::message::{DocumentSourceKind, ToolResultContent};
use crate::providers::internal::chat::nonempty;
use crate::providers::internal::wire_ids::WireIds;
use crate::providers::internal::{object, set_fields};
use crate::wire::Mode;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};
use std::sync::Arc;

pub mod streaming;
pub mod websocket;
pub mod wire;

/// `value` with `key` set to `field`, when `value` is an object.
fn set(value: &mut Value, key: &str, field: Value) {
    if let Some(fields) = value.as_object_mut() {
        fields.insert(key.to_owned(), field);
    }
}

/// A replayed output part needs an annotations list even when it cites nothing.
fn output_text(text: String) -> Value {
    object! {"type": "output_text", "text": text, "annotations": Value::Array(Vec::new())}
}

fn summary_text(text: String) -> Value {
    object! {"type": "summary_text", "text": text}
}

/// The refusal for a part a request was not prepared to carry.
fn unsendable(part: &str) -> EncodeError {
    EncodeError::request(format!(
        "the Responses API cannot carry this {part}; prepare the request first"
    ))
}

/// The custom tools of a request: a call to one is a `custom_tool_call`,
/// answered by a `custom_tool_call_output`, decided by name. A result
/// answering a call the request sends takes that call's kind.
#[derive(Default)]
struct Custom<'a> {
    /// The custom tools the request declares.
    tools: std::collections::HashSet<&'a str>,
    /// Whether each call id the request sends is a custom call.
    calls: std::collections::HashMap<String, bool>,
}

impl Custom<'_> {
    fn record(&mut self, item: &Value) {
        if let (Some(kind @ ("function_call" | "custom_tool_call")), Some(call_id)) =
            (item.str("type"), item.str("call_id"))
        {
            self.calls
                .insert(call_id.to_owned(), kind == "custom_tool_call");
        }
    }
}

/// A Responses `input` message item carrying system or developer text.
fn system_item(role: &str, text: &str) -> Value {
    json!({
        "type": "message",
        "role": role,
        "content": [{"type": "input_text", "text": text}],
    })
}

/// The input items of `history` for `target`, which addresses `model`. A
/// turn the target model produced keeps its provider items (the adapter
/// cleared the rest): a current item verbatim with its call id spelled, an
/// edited block rebuilt under its item's identity, and any other block
/// rebuilt as another model's turn is: text as
/// a completed output message under a synthetic id, and a call with no
/// item id. Reasoning only its item can carry goes only with its identity.
/// A `stateless` request resolves no stored item, so on an endpoint that
/// returns ciphertext, reasoning without it is left out and the block after
/// it is rebuilt with no item id, as another model's turn is. Elsewhere a
/// reasoning item carries its own text and goes as any other item.
fn input(
    history: &[Arc<Message>],
    target: &wire::Responses,
    model: &str,
    custom: &mut Custom<'_>,
    stateless: bool,
    (placement, system_role): (SystemInstructionsPlacement, &str),
    points: &[completion::CachePoint],
) -> Result<Vec<Value>, EncodeError> {
    use completion::CachePoint::{Messages, System, SystemPrefix, Within};
    // Index only requested boundaries, not every content item. Zero items
    // and a whole-message boundary refer to the same cut.
    let mut cuts = std::collections::BTreeSet::new();
    let mut prefixes = std::collections::BTreeSet::new();
    for &point in points {
        match point {
            completion::CachePoint::Tools => continue,
            SystemPrefix(n) => prefixes.insert(n),
            System => cuts.insert((0, 0)),
            Messages(n) => cuts.insert((n, 0)),
            Within { message, items } => cuts.insert((message, items)),
        };
    }
    let ids = WireIds::for_target(history, target, model);
    let responses = &target.provider.dialect.quirks.responses;
    // Leading instructions, if lifted, have no earlier input to mark.
    // When all instructions lift, a later one must be skipped as well.
    let all = placement == SystemInstructionsPlacement::AllInstructions;
    let mark_prefix = |items: &mut [Value]| {
        for item in items.iter_mut().rev() {
            if all && item.str("role") == Some(system_role) {
                continue;
            }
            if mark(item) {
                break;
            }
        }
    };
    let mut items = Vec::new();
    let mut turns = 0;
    for (position, message) in history.iter().enumerate() {
        // A part can disappear, so mark at the boundary in the source,
        // before converting the next part. Zero is the previous turn end.
        let before = |index: usize, prefix: &mut [Value]| {
            if index != 0 && cuts.contains(&(turns, index)) {
                mark_prefix(prefix);
            }
        };
        let count = match &**message {
            Message::System { content } => {
                if placement != SystemInstructionsPlacement::InputSystemMessages
                    || !content.trim().is_empty()
                {
                    items.push(system_item(system_role, content));
                }
                if turns == 0 && prefixes.contains(&(position + 1)) {
                    mark_prefix(&mut items);
                }
                if turns != 0
                    || matches!(
                        history.get(position + 1).map(Arc::as_ref),
                        Some(Message::System { .. })
                    )
                {
                    continue;
                }
                None
            }
            Message::User { content } => {
                for (index, part) in content.iter().enumerate() {
                    before(index, &mut items);
                    let part = match part {
                        // Blank text says nothing, and some backends reject it.
                        UserContent::Text(text) if text.text.trim().is_empty() => continue,
                        UserContent::Text(text) => Route::Responses.text_part(text.text.clone()),
                        // A function output has no error field: a failed
                        // result says so in its text.
                        UserContent::ToolResult(result) => {
                            let call_id = ids.spell(&result.call);
                            let output = Route::Responses
                                .result_output(&result.content, false)
                                .ok_or_else(|| unsendable("tool-result image"))?;
                            items.push(
                                if custom.calls.get(&call_id).copied().unwrap_or_else(|| {
                                    custom.tools.contains(result.name.as_str())
                                }) {
                                    object! {"type": "custom_tool_call_output", "call_id": call_id, "output": output}
                                } else {
                                    object! {"type": "function_call_output", "call_id": call_id, "output": output, "status": "completed"}
                                },
                            );
                            continue;
                        }
                        UserContent::Image(image) => Route::Responses
                            .image(image, true)
                            .ok_or_else(|| unsendable("image"))?,
                        UserContent::Document(document) => Route::Responses
                            .document_part(document)
                            .ok_or_else(|| unsendable("document"))?,
                        UserContent::Audio(_) => return Err(unsendable("audio")),
                        UserContent::Video(_) => return Err(unsendable("video")),
                    };
                    items.push(object! {"type": "message", "role": "user", "content": vec![part]});
                }
                Some(content.len())
            }
            Message::Assistant(turn) => {
                let mut texts = 0usize;
                let mut unpaired = false;
                for (index, block) in turn.content.iter().enumerate() {
                    before(index, &mut items);
                    let reasoning = matches!(block, AssistantContent::Reasoning(_));
                    let replay = if unpaired && !reasoning {
                        unpaired = false;
                        Replay::Rebuild
                    } else {
                        block.replay(target, &ids)
                    };
                    if stateless && responses.reasoning_ciphertext && reasoning {
                        let cipher = match &replay {
                            Replay::Item(item) => item.str("encrypted_content"),
                            Replay::Identity(fields) => {
                                fields.get("encrypted_content").and_then(Value::as_str)
                            }
                            Replay::Rebuild => continue,
                        };
                        if cipher.is_none_or(str::is_empty) {
                            unpaired = true;
                            continue;
                        }
                    }
                    let mut identity = match replay {
                        Replay::Item(item) => {
                            custom.record(&item);
                            items.push(item.into_owned());
                            continue;
                        }
                        Replay::Identity(identity) => identity,
                        Replay::Rebuild => Map::new(),
                    };
                    let mut take = |key: &str| identity.get_mut(key).map(Value::take);
                    let id = take("id").and_then(|id| match id {
                        Value::String(id) if !id.is_empty() && id.len() <= 64 => Some(id),
                        _ => None,
                    });
                    let item = match block {
                        AssistantContent::Text(text) => {
                            let id = id.unwrap_or_else(|| match texts {
                                0 => format!("msg_rig_{position}"),
                                n => format!("msg_rig_{position}_{n}"),
                            });
                            texts += 1;
                            let part = output_text(text.text.clone());
                            Value::Object(set_fields([
                                ("type", Some("message".into())),
                                ("role", Some("assistant".into())),
                                ("content", Some(Value::Array(vec![part]))),
                                ("status", Some("completed".into())),
                                ("id", Some(id.into())),
                                ("phase", take("phase").filter(Value::is_string)),
                            ]))
                        }
                        AssistantContent::ToolCall(call) => {
                            let call_id = ids.spell(&call.id);
                            let name = call.function.name.as_str();
                            let kind = take("type");
                            let kind = kind.as_ref().and_then(Value::as_str);
                            let arguments = || call.function.arguments_json();
                            let (kind, key, payload, prefix) = if kind == Some("custom_tool_call")
                                || (kind.is_none() && custom.tools.contains(name))
                            {
                                let input =
                                    call.function.arguments.get("input").and_then(Value::as_str);
                                let input = input.map_or_else(arguments, str::to_owned);
                                ("custom_tool_call", "input", input, "ctc_")
                            } else {
                                ("function_call", "arguments", arguments(), "fc_")
                            };
                            let mut item = object! {"type": kind, "call_id": call_id, "name": name};
                            custom.record(&item);
                            set(&mut item, key, Value::String(payload));
                            if let Some(id) = id.filter(|id| id.starts_with(prefix)) {
                                set(&mut item, "id", Value::String(id));
                            }
                            item
                        }
                        // An edited reasoning block keeps its item's id and
                        // ciphertext, so the items after it stay paired.
                        AssistantContent::Reasoning(reasoning) => {
                            let Some(rs) = id else { continue };
                            let summary = (!reasoning.text.is_empty())
                                .then(|| summary_text(reasoning.text.clone()));
                            Value::Object(set_fields([
                                ("type", Some("reasoning".into())),
                                ("id", Some(rs.into())),
                                ("summary", Some(Value::Array(summary.into_iter().collect()))),
                                ("encrypted_content", take("encrypted_content")),
                            ]))
                        }
                        AssistantContent::Opaque(opaque) if opaque.replay => opaque.item.clone(),
                        AssistantContent::Opaque(_) => continue,
                        AssistantContent::Image(_) => return Err(unsendable("assistant image")),
                    };
                    items.push(item);
                }
                Some(turn.content.len())
            }
        };
        // A cut past the last part and the next turn's zero cut coincide.
        let from = (turns, count.map_or(0, |len| len.max(1)));
        turns += usize::from(count.is_some());
        if cuts.range(from..=(turns, 0)).next().is_some() {
            mark_prefix(&mut items);
        }
    }
    Ok(items)
}

/// Ask for the reasoning ciphertext, without which reasoning replays only
/// from stored state.
pub(crate) fn include_ciphertext(body: &mut Map<String, Value>) {
    const CIPHERTEXT: &str = "reasoning.encrypted_content";
    let include = body.entry("include").or_insert(Value::Null);
    match include {
        Value::Array(items) if items.iter().any(|item| item == CIPHERTEXT) => {}
        Value::Array(items) => items.push(Value::from(CIPHERTEXT)),
        value => *value = json!([CIPHERTEXT]),
    }
}

/// Where a Responses body goes: the HTTP endpoint in a mode, or a WebSocket
/// session's `response.create` event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Delivery {
    /// `POST /responses`, streamed or not.
    Http(Mode),
    /// A WebSocket session, which ignores `stream` and `background`.
    WebSocket,
}

impl wire::Responses {
    /// The Responses request body this wire sends: its encoding of the
    /// request, then the mapped options, then the provider options, then
    /// `additional_params`, merged by [`crate::completion::options::request_params`], then the post-merge
    /// rewrites. The WebSocket session calls it too, so both transports send
    /// one body.
    pub(crate) fn responses_request(
        &self,
        request: &completion::CompletionRequest,
        delivery: Delivery,
    ) -> Result<FinalBody, EncodeError> {
        let contract = self.provider.dialect.quirks.responses.contract;
        if contract == wire::ResponsesContract::Siwc && delivery == Delivery::WebSocket {
            return Err(EncodeError::request(
                "The SIWC integration supports HTTP/SSE only",
            ));
        }
        let mut rewrites = Vec::new();
        match delivery {
            Delivery::Http(Mode::Streaming) => rewrites.push(Rewrite::Stream(true)),
            Delivery::Http(Mode::Unary) | Delivery::WebSocket => rewrites.push(Rewrite::NoStream),
        }
        if delivery == Delivery::WebSocket {
            rewrites.push(Rewrite::NoBackground);
        }
        match contract {
            wire::ResponsesContract::Codex => rewrites.push(Rewrite::CodexStore),
            wire::ResponsesContract::Siwc => rewrites.push(Rewrite::Siwc),
            wire::ResponsesContract::OpenAi | wire::ResponsesContract::Xai => {}
        }
        // Reasoning replays without stored state only with its ciphertext.
        if self.provider.dialect.quirks.responses.reasoning_ciphertext {
            rewrites.push(Rewrite::ReasoningCiphertext(contract.stateless_stream()));
        }
        // The fields that stay the same turn to turn first, then the
        // conversation, then the output cap, which one call may change: a
        // request that appended to the conversation starts with the bytes
        // of the one before, as the provider reads its prompt.
        rewrites.push(Rewrite::MoveLast("input"));
        rewrites.push(Rewrite::MoveLast("max_output_tokens"));
        Route::Responses.request_body(
            self,
            request,
            |layers| self.base(request, layers),
            RawAt::Top,
            &rewrites,
        )
    }

    /// This wire's own encoding of `request`: model, input, instructions,
    /// tools and the typed fields the dialect takes. The Codex backend takes
    /// no `max_output_tokens`, `temperature` or structured output, so it
    /// gets none of them.
    fn base(
        &self,
        request: &completion::CompletionRequest,
        layers: &mut BaseInput<'_>,
    ) -> Result<Map<String, Value>, EncodeError> {
        let contract = self.provider.dialect.quirks.responses.contract;
        let codex = contract == wire::ResponsesContract::Codex;
        let model = self.model.clone();
        let extra = layers.raw_tools()?;
        let extra =
            crate::json_utils::from_value::<Vec<ResponsesToolDefinition>>(&Value::Array(extra))
                .map_err(|err| {
                    EncodeError::request(format!(
                        "Invalid OpenAI Responses tools payload in additional_params: {err}"
                    ))
                })?;
        let mut custom = Custom {
            tools: extra
                .iter()
                .chain(&self.tools)
                .filter(|tool| tool.kind == "custom")
                .map(|tool| tool.name.as_str())
                .collect(),
            ..Custom::default()
        };
        let store = self.store.map(Value::Bool);
        let stateless = contract.stateless_stream()
            || layers.param("store").or(store.as_ref()) == Some(&json!(false));
        let mut caller = match layers.claim("input") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items,
            Some(other) => {
                return Err(EncodeError::request(format!(
                    "the OpenAI Responses `input` option must be an array of items, got {other}"
                )));
            }
        };
        // A result answering a held call takes that call's kind.
        for item in &caller {
            custom.record(item);
        }
        let points =
            if self.marks_cache_points(&model) && layers.cache() != Some(CacheRetention::None) {
                request.cache_points.as_slice()
            } else {
                &[]
            };
        let (placement, system_role, developer_system) = self.system_placement(&model, codex);
        let mut items = input(
            &request.chat_history,
            self,
            &model,
            &mut custom,
            stateless,
            (placement, system_role),
            points,
        )?;
        drop(custom);
        let system = |item: &Value| item.str("role") == Some(system_role);
        let leading = items.iter().take_while(|item| system(item)).count();
        let keep_prefix = points.iter().any(|point| {
            matches!(point, completion::CachePoint::SystemPrefix(n) if (1..=leading).contains(n))
        });
        // A marked prefix needs its parts, and a system-only request must
        // retain some input. Never lift caller-supplied items.
        let end = match placement {
            SystemInstructionsPlacement::AllInstructions if keep_prefix => {
                return Err(EncodeError::request(
                    "CachePoint::SystemPrefix cannot be placed when \
                     SystemInstructionsPlacement::AllInstructions lifts all system \
                     messages out of `input`",
                ));
            }
            SystemInstructionsPlacement::AllInstructions => items.len(),
            SystemInstructionsPlacement::Instructions
                if !keep_prefix && (leading < items.len() || !caller.is_empty()) =>
            {
                leading
            }
            SystemInstructionsPlacement::Instructions
            | SystemInstructionsPlacement::InputSystemMessages => 0,
        };
        let empty = items.is_empty();
        let mut lifted = String::new();
        for item in items.extract_if(..end, |item| system(item)) {
            let text = item
                .at("/content/0/text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            if !text.is_empty() {
                if !lifted.is_empty() {
                    lifted.push_str("\n\n");
                }
                lifted.push_str(text);
            }
        }
        if !caller.is_empty() {
            if developer_system && leading > 0 {
                let tail = items.split_off(leading);
                items.extend(caller);
                items.extend(tail);
            } else {
                caller.extend(items);
                items = caller;
            }
        }
        if developer_system
            && let Some(gateway) = self.provider.instructions.as_deref()
            && !gateway.trim().is_empty()
            && Some(gateway) != self.provider.dialect.quirks.default_instructions
        {
            let carried = items.first().is_some_and(|item| {
                item.str("role") == Some("developer")
                    && item
                        .at("/content/0/text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| text.contains(gateway))
            });
            if !carried {
                items.insert(0, system_item("developer", gateway));
            }
        }
        if items.is_empty() {
            return Err(EncodeError::request(if empty {
                "OpenAI Responses request input must contain at least one item"
            } else {
                "OpenAI Responses request input must contain at least one non-system item \
             (system messages were lifted into the top-level `instructions` field)"
            }));
        }
        // A gateway's own instructions go ahead of the caller's, once.
        let instructions = if developer_system {
            None
        } else {
            match &self.provider.instructions {
                Some(gateway) if lifted.is_empty() => Some(gateway.clone()),
                Some(gateway) if !lifted.contains(gateway.as_str()) => {
                    Some(format!("{gateway}\n\n{lifted}"))
                }
                _ => (!lifted.is_empty()).then_some(lifted),
            }
        };
        let functions = request.tools.iter().map(|tool| {
            ResponsesToolDefinition::function(
                tool.name.as_str(),
                &tool.description,
                tool.parameters.clone(),
            )
            .with_strictness(tool.strict.unwrap_or(self.tool_strictness))
        });
        let additional = extra
            .into_iter()
            .chain(self.tools.iter().cloned())
            .map(|tool| {
                if self.tool_strictness == completion::Strictness::On {
                    tool.with_strict()
                } else {
                    tool
                }
            });
        let tools: Vec<Value> = functions
            .chain(additional)
            .map(|tool| json!(tool))
            .collect();
        let text = request
            .output_schema
            .as_ref()
            .map(|schema| {
                let (name, schema) = super::structured_output_schema(schema);
                object! {"format": object! {"type": "json_schema", "name": name, "schema": schema, "strict": true}}
            });

        Ok(set_fields([
            ("model", Some(Value::String(model))),
            ("store", store),
            ("input", Some(Value::Array(items))),
            ("instructions", instructions.map(Value::from)),
            (
                "max_output_tokens",
                request.max_tokens.filter(|_| !codex).map(Value::from),
            ),
            (
                "temperature",
                request.temperature.filter(|_| !codex).map(Value::from),
            ),
            (
                "tool_choice",
                request
                    .tool_choice
                    .as_ref()
                    .map(|choice| Route::Responses.tool_choice(choice))
                    .transpose()?,
            ),
            ("tools", nonempty(tools)),
            ("text", text),
        ]))
    }
}

impl wire::Responses {
    /// Whether this wire places [`completion::CompletionRequest::cache_points`]
    /// for `model`: OpenAI's own API, from GPT-5.6 on.
    fn marks_cache_points(&self, model: &str) -> bool {
        self.provider.dialect.name == super::wire::OPENAI.name
            && super::options::caches_by_options(&self.facts, model)
    }

    /// Effective `(placement, system_role, developer_system)` for `model`.
    /// GPT-6.2 and later on OpenAI Responses and ChatGPT Codex keep system
    /// prompts in leading `developer` input items (and omit top-level
    /// `instructions`), unless placement was overridden explicitly.
    fn system_placement(
        &self,
        model: &str,
        codex: bool,
    ) -> (SystemInstructionsPlacement, &'static str, bool) {
        let default = self.provider.dialect.quirks.responses;
        let developer_system = (codex || self.provider.dialect.name == super::wire::OPENAI.name)
            && self.provider.system_instructions.is_none()
            && self.system_instructions == default.system_instructions
            && super::options::gpt_version(model).is_some_and(|version| version >= (6, 2));
        if developer_system {
            (
                SystemInstructionsPlacement::InputSystemMessages,
                "developer",
                true,
            )
        } else {
            (self.system_instructions, default.system_role, false)
        }
    }
}

/// Mark the last eligible part. A single tool output string becomes the
/// equivalent input text part, since strings cannot carry a breakpoint.
fn mark(item: &mut Value) -> bool {
    let field = match item.str("type") {
        Some("message") if item.str("role") != Some("assistant") => "content",
        Some("function_call_output" | "custom_tool_call_output") => "output",
        _ => return false,
    };
    let Some(content) = item.get_mut(field) else {
        return false;
    };
    if field == "output" && content.is_string() {
        *content = Value::Array(vec![object! {"type": "input_text", "text": content.take()}]);
    }
    let Some(part) = content.as_array_mut().and_then(|parts| {
        parts.iter_mut().rev().find(|part| {
            matches!(
                part.str("type"),
                Some("input_text" | "input_image" | "input_file")
            )
        })
    }) else {
        return false;
    };
    set(part, "prompt_cache_breakpoint", json!({"mode": "explicit"}));
    true
}

/// A function or hosted tool available to a Responses request.
#[derive(Debug, Deserialize, Clone, PartialEq)]
pub struct ResponsesToolDefinition {
    /// The type of tool.
    #[serde(rename = "type")]
    pub kind: String,
    /// Tool name
    #[serde(default)]
    pub name: String,
    /// The parameters' JSON schema. A strict function tool keeps to OpenAI's
    /// strict schema subset.
    #[serde(default)]
    pub parameters: serde_json::Value,
    /// Strict mode setting for a function tool: `Some(true)` sends
    /// `strict: true`, `Some(false)` sends `strict: false`, and `None` omits
    /// `strict` so the provider applies its default schema policy.
    ///
    /// Never serialized on a hosted tool, which rejects the field with a 400.
    #[serde(default)]
    pub strict: Option<bool>,
    /// Tool description.
    #[serde(default, deserialize_with = "json_utils::null_or_default")]
    pub description: String,
    /// Additional provider-specific configuration for hosted tools.
    #[serde(flatten, default)]
    pub config: Map<String, Value>,
}

impl Serialize for ResponsesToolDefinition {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeMap;

        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("type", &self.kind)?;
        if !self.name.is_empty() {
            map.serialize_entry("name", &self.name)?;
        }
        if !self.parameters.is_null() {
            map.serialize_entry("parameters", &self.parameters)?;
        }
        if self.kind == "function"
            && let Some(strict) = self.strict
        {
            map.serialize_entry("strict", &strict)?;
        }
        if !self.description.is_empty() {
            map.serialize_entry("description", &self.description)?;
        }
        for (key, value) in &self.config {
            if key == "strict" && (self.kind != "function" || self.strict.is_some()) {
                continue;
            }
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl ResponsesToolDefinition {
    /// Creates a function tool definition with strict mode disabled (`strict: false`).
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            name: name.into(),
            parameters,
            strict: Some(false),
            description: description.into(),
            config: Map::new(),
        }
    }

    /// Apply a three-state [`Strictness`](completion::Strictness) setting to
    /// this function tool. Hosted tools are returned unchanged.
    pub fn with_strictness(mut self, strictness: completion::Strictness) -> Self {
        if self.kind == "function" {
            self.strict = super::wire::route::strict_flag(strictness);
            if self.strict == Some(true) {
                super::sanitize_schema(&mut self.parameters);
            }
        }
        self
    }

    /// Enables strict mode for this function tool.
    ///
    /// Function schemas are sanitized to OpenAI's strict subset. Hosted tools are
    /// returned unchanged because strict mode only applies to function tools.
    pub fn with_strict(self) -> Self {
        self.with_strictness(completion::Strictness::On)
    }

    /// Creates a hosted tool definition for an arbitrary hosted tool type.
    pub fn hosted(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            name: String::new(),
            parameters: Value::Null,
            strict: None,
            description: String::new(),
            config: Map::new(),
        }
    }

    /// Creates a hosted `web_search` tool definition.
    pub fn web_search() -> Self {
        Self::hosted("web_search")
    }

    /// Creates a hosted `file_search` tool definition.
    pub fn file_search() -> Self {
        Self::hosted("file_search")
    }

    /// Creates a hosted `computer_use` tool definition.
    pub fn computer_use() -> Self {
        Self::hosted("computer_use")
    }

    /// Adds hosted-tool configuration fields.
    pub fn with_config(mut self, key: impl Into<String>, value: Value) -> Self {
        self.config.insert(key.into(), value);
        self
    }
}

impl From<completion::ToolDefinition> for ResponsesToolDefinition {
    fn from(value: completion::ToolDefinition) -> Self {
        // Annotations and provenance are host-only: never sent.
        let completion::ToolDefinition {
            name,
            parameters,
            description,
            annotations: _,
            strict,
            provenance: _,
        } = value;

        Self::function(name, description, parameters)
            .with_strictness(strict.unwrap_or(completion::Strictness::Off))
    }
}

/// Controls where Rig system instructions are placed in an OpenAI Responses request.
///
/// Serialized because it is a field of the [`wire::Responses`] wire, which is
/// data a host may store.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemInstructionsPlacement {
    /// Send the leading run of system instructions (the preamble and any system
    /// messages that open the conversation) through the official top-level
    /// `instructions` field. Mid-conversation system messages keep their
    /// position in `input`.
    #[default]
    Instructions,
    /// Send every system message through the top-level `instructions` field,
    /// including mid-conversation ones.
    ///
    /// Use this for backends that reject the `system` role in `input` entirely.
    AllInstructions,
    /// Send system instructions as `system` messages in `input`.
    ///
    /// Use this only for OpenAI-compatible providers that do not support top-level
    /// `instructions`.
    InputSystemMessages,
}

#[cfg(test)]
mod history_tests;
#[cfg(test)]
mod tests;

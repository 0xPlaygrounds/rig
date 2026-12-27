//! Codex as a model, over `codex app-server`: one process and one thread
//! for a whole conversation. The program runs on a home directory of its
//! own, so it finds no settings, instructions, hooks or MCP servers of the
//! user's, with each of its tools and features switched off, Rig's system
//! prompt as its base instructions, and Rig's tools registered directly as
//! app-server dynamic tools (no loopback MCP server, so managed MCP
//! policies cannot block the bridge). Only its sign-in is the user's.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use rig_harness::rig_core::ProviderResponseError;
use rig_harness::rig_core::completion::{FinishReason, ToolDefinition};
use rig_harness::rig_core::error::ErrorReport;
use rig_harness::rig_core::http_client::StatusCode;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;

use crate::harness::{
    Call, ContextSnapshot, Controls, Event, Harness, Launch, Listed, Outcome, Part, Prompt,
    Running, ToolChannel, effort_wire, env_path, failure, link_auth, parse_effort,
    parse_reasoning_levels, parse_usage, provider_failure, signed_out, spawn_driver,
};
use crate::rpc::{RpcCodec, RpcError, TurnCodec, Wire, method_not_found, positive_u32, startup};

#[cfg(test)]
mod tests;

/// The features of Codex's own that a model does not need.
const DISABLED: &[&str] = &[
    "apps",
    "plugins",
    "hooks",
    "shell_tool",
    "unified_exec",
    "view_image",
    "image_generation",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "browser_annotation_api",
    "computer_use",
    "in_app_browser",
    "in_app_chat",
    "in_app_dictation",
    "in_app_local_automation",
    "in_app_updates",
    "in_app_voice",
    "daemon_auto_start",
    "sleep_tool",
    "multi_agent",
    "multi_agent_v2",
    "code_mode_host",
    "memories",
    "goals",
    "tool_suggest",
    "skill_search",
    "skill_mcp_dependency_install",
    "remote_plugin",
    "plugin_sharing",
    "workspace_dependencies",
    "shell_snapshot",
];

/// Codex's id for its Fast tier.
const FAST_TIER: &str = "priority";

/// Settings that leave out what Codex adds to a conversation by itself.
/// Each value is TOML.
const SETTINGS: &[&str] = &[
    "web_search=\"disabled\"",
    "project_doc_max_bytes=0",
    "include_apps_instructions=false",
    "include_collaboration_mode_instructions=false",
    "include_environment_context=false",
    "include_permissions_instructions=false",
    "skills.include_instructions=false",
    "skills.bundled.enabled=false",
    "tools.experimental_request_user_input.enabled=false",
    "analytics.enabled=false",
    "history.persistence=\"none\"",
    "check_for_update_on_startup=false",
    "thread_unload_delay_secs=0",
];

/// Codex, with its model catalog rewritten so that no model brings tools.
pub(crate) struct Codex {
    catalog: Arc<str>,
}

impl Codex {
    /// Reads what `codex debug models` printed: the models to list, and
    /// Codex for them. `None` when the listing is not a catalog.
    pub(crate) fn new(listing: &str) -> Option<(Self, Vec<Listed>)> {
        let mut catalog: Value = serde_json::from_str(listing).ok()?;
        let models = catalog.get_mut("models")?.as_array_mut()?;
        let mut listed = Vec::new();
        for model in models.iter_mut() {
            let model = model.as_object_mut()?;
            // A model's catalog entry decides which tools it is sent, and
            // no setting overrides it: the code-running wrapper around MCP
            // tools, the multi-agent tools, patching and tool search.
            for (key, value) in [
                ("tool_mode", json!("direct")),
                ("multi_agent_version", Value::Null),
                ("experimental_supported_tools", json!([])),
                ("apply_patch_tool_type", Value::Null),
                ("supports_search_tool", json!(false)),
            ] {
                model.insert(key.to_owned(), value);
            }
            let text = |key: &str| model.get(key).and_then(Value::as_str);
            if let (Some(id), Some("list")) = (text("slug"), text("visibility")) {
                let window = model
                    .get("context_window")
                    .and_then(Value::as_u64)
                    .map(|raw| {
                        match model
                            .get("effective_context_window_percent")
                            .and_then(Value::as_u64)
                        {
                            Some(pct @ 1..=100) => raw.saturating_mul(pct) / 100,
                            _ => raw,
                        }
                    });
                let default = text("default_reasoning_level").and_then(parse_effort);
                let reasoning = parse_reasoning_levels(
                    model
                        .get("supported_reasoning_levels")
                        .and_then(Value::as_array),
                    "effort",
                    default,
                );
                let tiers = model.get("service_tiers").and_then(Value::as_array);
                let fast = tiers
                    .into_iter()
                    .flatten()
                    .any(|tier| tier.get("id").and_then(Value::as_str) == Some(FAST_TIER));
                listed.push(Listed {
                    id: id.to_owned(),
                    name: Some(text("display_name").unwrap_or(id).to_owned()),
                    context_window: window.and_then(|tokens| u32::try_from(tokens).ok()),
                    reasoning,
                    fast,
                });
            }
        }
        let codex = Self {
            catalog: catalog.to_string().into(),
        };
        Some((codex, listed))
    }
}

/// Where the user's sign-in is kept.
pub(crate) fn signed_in() -> Option<PathBuf> {
    let home = env_path("CODEX_HOME").or_else(|| Some(env_path("HOME")?.join(".codex")))?;
    Some(home.join("auth.json"))
}

impl Harness for Codex {
    /// Dynamic tools keep Rig's own tool names, so no MCP prefix note is needed.
    fn note(&self, _: Option<&Path>) -> String {
        String::new()
    }

    /// `thread/resume` restores the dynamic tools stored when the thread started.
    fn retools_saved(&self) -> bool {
        false
    }

    fn changes_effort(&self) -> bool {
        true
    }

    fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
        let mut command = launch.command;
        let dir = launch.dir;
        // The program's home, where it saves the thread.
        let home = dir.join("codex");
        let catalog = dir.join("models.json");
        std::fs::create_dir_all(&home)
            .and_then(|()| std::fs::write(&catalog, &*self.catalog))
            .map_err(|why| format!("could not write the session's files: {why}"))?;
        // The sign-in is shared, so a token the program renews is renewed
        // for the user's own sessions too.
        link_auth(signed_in(), &home.join("auth.json"))?;
        command.current_dir(dir).arg("app-server");
        for feature in DISABLED {
            command.args(["--disable", feature]);
        }
        let settings = SETTINGS
            .iter()
            .map(|setting| (*setting).to_owned())
            .chain([format!(
                "model_catalog_json={}",
                json!(catalog.to_string_lossy())
            )]);
        for setting in settings {
            command.args(["-c", &setting]);
        }
        command
            .env("CODEX_HOME", &home)
            // The sign-in answers, not an API key.
            .env_remove("OPENAI_API_KEY")
            .env_remove("OPENAI_BASE_URL");
        let (call_tx, call_rx) = mpsc::unbounded_channel();
        let (tool_map, dynamic_tools) = build_dynamic_tools(launch.tools);
        let opening = Opening {
            dir: dir.to_path_buf(),
            system: launch.system.to_owned(),
            model: launch.model.to_owned(),
            resume: launch.resume.map(str::to_owned),
            dynamic_tools,
        };
        spawn_driver(
            Some("codex"),
            command,
            ToolChannel::Direct(call_rx),
            |ends| async move {
                let codec = Codec::new(tool_map, call_tx);
                let mut wire = Wire::new(ends.stdout, ends.stdin, ends.events, codec);
                converse(&mut wire, opening, ends.controls).await
            },
        )
    }
}

fn invalid_dynamic_char(c: char) -> bool {
    !c.is_ascii_alphanumeric() && !matches!(c, '_' | '-')
}

/// Deterministic, collision-free mapping between Codex dynamic tool wire names
/// and Rig tool names, paired with the `dynamicTools` specs for `thread/start`.
pub(crate) fn build_dynamic_tools(
    tools: &[Arc<ToolDefinition>],
) -> (HashMap<String, String>, Vec<Value>) {
    // An alias must avoid names we have yet to emit as well as those already
    // on the wire. Removing a name also makes its first definition win.
    let mut remaining: HashSet<_> = tools.iter().map(|tool| tool.name.as_str()).collect();
    let mut wire_to_rig = HashMap::with_capacity(remaining.len());
    let mut specs = Vec::with_capacity(remaining.len());
    for tool in tools {
        let rig_name = tool.name.as_str();
        if !remaining.remove(rig_name) {
            continue;
        }
        let wire_name = if !rig_name.is_empty()
            && !rig_name.starts_with("mcp__")
            && !rig_name.contains(invalid_dynamic_char)
        {
            rig_name.to_owned()
        } else {
            let cleaned = rig_name.replace(invalid_dynamic_char, "_");
            let base = format!("rig_tool_{cleaned}");
            let mut candidate = base.clone();
            let mut suffix = 2usize;
            while remaining.contains(candidate.as_str()) || wire_to_rig.contains_key(&candidate) {
                candidate = format!("{base}_{suffix}");
                suffix += 1;
            }
            candidate
        };
        specs.push(json!({
            "type": "function",
            "name": wire_name,
            "description": tool.description,
            "inputSchema": tool.parameters,
        }));
        wire_to_rig.insert(wire_name, rig_name.to_owned());
    }
    (wire_to_rig, specs)
}

/// Encodes a Rig tool [`Outcome`] as a Codex `DynamicToolCallResponse` payload.
pub(crate) fn dynamic_tool_result(outcome: &Outcome) -> Value {
    let items: Vec<Value> = outcome
        .content
        .iter()
        .map(|part| match part {
            Part::Text { text } => json!({ "type": "inputText", "text": text }),
            Part::Image { media_type, data } => json!({
                "type": "inputImage",
                "imageUrl": format!("data:{media_type};base64,{data}"),
            }),
        })
        .collect();
    json!({ "result": { "contentItems": items, "success": !outcome.is_error } })
}

/// Parses `item/tool/call` `arguments` into an object map, handling either a
/// JSON object or a stringified JSON object.
fn call_arguments(value: Option<&Value>) -> serde_json::Map<String, Value> {
    match value {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(raw)) => serde_json::from_str(raw).unwrap_or_default(),
        _ => serde_json::Map::new(),
    }
}

/// What a thread opens with.
pub(crate) struct Opening {
    /// The session's private directory, the program's working directory.
    pub dir: PathBuf,
    /// The system prompt.
    pub system: String,
    /// The model's id.
    pub model: String,
    /// The thread a process before this one saved, to go on from.
    pub resume: Option<String>,
    /// `FunctionDynamicToolSpec` entries registered on `thread/start`.
    pub dynamic_tools: Vec<Value>,
}

/// What the program said that a turn waits for, and where dynamic tool calls go.
pub(crate) struct Codec {
    tools: HashMap<String, String>,
    calls: mpsc::UnboundedSender<Call>,
    replies: mpsc::UnboundedSender<(Value, Value)>,
    ready: mpsc::UnboundedReceiver<(Value, Value)>,
    /// How the turn being answered ended, once it did.
    ended: Option<Event>,
}

impl Codec {
    pub(crate) fn new(tools: HashMap<String, String>, calls: mpsc::UnboundedSender<Call>) -> Self {
        let (replies, ready) = mpsc::unbounded_channel();
        Self {
            tools,
            calls,
            replies,
            ready,
            ended: None,
        }
    }
}

impl TurnCodec for Codec {
    const TURN_ID: &'static str = "/turn/id";
    const NEEDS_TURN_ID: bool = true;

    fn command(session: &str, start: Option<&Prompt>) -> serde_json::Map<String, Value> {
        let mut params = serde_json::Map::new();
        params.insert("threadId".into(), session.into());
        if let Some(prompt) = start {
            params.insert("summary".into(), "auto".into());
            if let Some(effort) = prompt.effort {
                params.insert("effort".into(), effort_wire(effort, true).into());
            }
            if prompt.fast {
                params.insert("serviceTierForTurn".into(), FAST_TIER.into());
            }
        }
        params
    }

    fn refused(why: RpcError) -> ErrorReport {
        why.into()
    }

    fn take_end(&mut self) -> Option<Event> {
        self.ended.take()
    }
}

impl RpcCodec for Codec {
    const VERSIONED: bool = false;
    type Events = Vec<Event>;

    /// Forwards `item/tool/call` for registered Rig tools asynchronously, and
    /// refuses any other server request.
    fn decide(&mut self, id: &Value, method: &str, params: &Value) -> Option<Value> {
        if method != "item/tool/call" {
            return Some(method_not_found(method));
        }
        let wire_name = params
            .get("tool")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(rig_name) = self.tools.get(wire_name) else {
            return Some(dynamic_tool_result(&Outcome::error(format!(
                "No tool named `{wire_name}`."
            ))));
        };
        let arguments = call_arguments(params.get("arguments"));
        let answered = match Call::send(&self.calls, rig_name, arguments) {
            Ok(answer) => answer,
            Err(cancelled) => return Some(dynamic_tool_result(&cancelled)),
        };
        let (req_id, replies) = (id.clone(), self.replies.clone());
        tokio::spawn(async move {
            let outcome = answered.await;
            let _ = replies.send((req_id, dynamic_tool_result(&outcome)));
        });
        None
    }

    fn replies(&mut self) -> Option<&mut mpsc::UnboundedReceiver<(Value, Value)>> {
        Some(&mut self.ready)
    }

    fn step(&mut self, method: &str, params: &Value) -> Vec<Event> {
        let delta = || {
            params
                .get("delta")
                .and_then(Value::as_str)
                .filter(|delta| !delta.is_empty())
                .map(str::to_owned)
        };
        let event = match method {
            "item/agentMessage/delta" => delta().map(Event::Text),
            "item/reasoning/summaryTextDelta" | "item/reasoning/textDelta" => {
                delta().map(Event::Reasoning)
            }
            // A new part of a reasoning summary is a new paragraph.
            "item/reasoning/summaryPartAdded" => {
                (params.get("summaryIndex").and_then(Value::as_u64) > Some(0))
                    .then(|| Event::Reasoning("\n\n".to_owned()))
            }
            // The counters of one model call. Its input counts what was
            // read from the cache.
            "thread/tokenUsage/updated" => {
                let counted = params.get("tokenUsage").unwrap_or(&Value::Null);
                let window = positive_u32(counted.get("modelContextWindow"));
                let context = window.map(|window| ContextSnapshot {
                    used: None,
                    window: Some(window),
                });
                let last = counted
                    .get("last")
                    .and_then(|last| parse_usage(last, false));
                let usage = last.map(|usage| {
                    match counted
                        .pointer("/total/totalTokens")
                        .and_then(Value::as_u64)
                    {
                        Some(total) => Event::Metered { usage, total },
                        None => Event::Usage(usage),
                    }
                });
                let events = [context.map(Event::Context), usage];
                return events.into_iter().flatten().collect();
            }
            "thread/compacted" => Some(Event::Compacted),
            "item/completed"
                if params.pointer("/item/type").and_then(Value::as_str)
                    == Some("contextCompaction") =>
            {
                Some(Event::Compacted)
            }

            "turn/completed" => {
                let turn = params.get("turn").unwrap_or(&Value::Null);
                self.ended = Some(match turn.get("status").and_then(Value::as_str) {
                    Some("completed") => Event::Done(Ok(FinishReason::Stop)),
                    Some("interrupted") => Event::Stopped,
                    _ => Event::Done(Err(turn_failure(turn))),
                });
                None
            }
            _ => None,
        };
        event.into_iter().collect()
    }
}

/// The failure of a turn that ended neither completed nor interrupted: its
/// `error.message`, classified by what Codex's `codexErrorInfo` names (a
/// unit variant is its name, one with fields an object of one key) and the
/// HTTP status it carries. Its `additionalDetails` are the provider's reply,
/// whose own envelope classifies it when the variant does not.
fn turn_failure(turn: &Value) -> ErrorReport {
    let error = turn.get("error").unwrap_or(&Value::Null);
    let why = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("the turn failed");
    let (name, fields) = match error.get("codexErrorInfo") {
        Some(Value::String(name)) => (name.to_ascii_lowercase(), None),
        Some(Value::Object(info)) => match info.iter().next() {
            Some((name, fields)) => (name.to_ascii_lowercase(), Some(fields)),
            None => (String::new(), None),
        },
        _ => (String::new(), None),
    };
    let status = fields
        .and_then(|fields| fields.get("httpStatusCode"))
        .and_then(Value::as_u64)
        .and_then(|status| u16::try_from(status).ok())
        .and_then(|status| StatusCode::from_u16(status).ok());
    let (code, transient, status) = match name.as_str() {
        "usagelimitexceeded" => (Some("quota_exceeded"), None, status),
        "contextwindowexceeded" => (Some("context_length_exceeded"), None, status),
        "serveroverloaded" => (Some("server_is_overloaded"), None, status),
        "internalservererror" => (Some("server_error"), None, status),
        "unauthorized" => (None, None, status.or(Some(StatusCode::UNAUTHORIZED))),
        "httpconnectionfailed"
        | "responsestreamconnectionfailed"
        | "responsestreamdisconnected" => (None, Some(true), status),
        _ => (None, None, status),
    };
    let details = error.get("additionalDetails").and_then(Value::as_str);
    if code.is_none() && transient.is_none() && status.is_none() && details.is_none() {
        return failure(why);
    }
    let reply = ProviderResponseError::without_status(details.unwrap_or(why))
        .with_status(status)
        .with_code(code.map(str::to_owned))
        .with_transient(transient);
    provider_failure(why, reply)
}

/// Maps a MIME type to a safe filename extension for `localImage`.
pub(crate) fn image_extension(media_type: &str) -> &str {
    let subtype = media_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .split_once('/')
        .map(|(_, sub)| sub)
        .unwrap_or_default();
    match subtype {
        "png" => "png",
        "jpeg" | "jpg" => "jpg",
        "gif" => "gif",
        "webp" => "webp",
        other if !other.is_empty() && other.bytes().all(|b| b.is_ascii_alphanumeric()) => other,
        _ => "png",
    }
}

/// A prompt as a turn's input. An image is a file in `dir`, numbered from
/// `images`.
fn input(prompt: &[Part], dir: &Path, images: &mut usize) -> Result<Vec<Value>, String> {
    let mut items = Vec::new();
    for part in prompt {
        items.push(match part {
            Part::Text { .. } => json!(part),
            Part::Image { media_type, data } => {
                let bytes = base64::engine::general_purpose::STANDARD.decode(data);
                let bytes = bytes.map_err(|why| format!("an image is not base 64: {why}"))?;
                let kind = image_extension(media_type);
                *images += 1;
                // A process that went on from a saved thread counts from 1
                // again: its files are told apart from the ones before.
                let id = uuid::Uuid::new_v4().simple();
                let path = dir.join(format!("image-{images}-{id}.{kind}"));
                std::fs::write(&path, bytes)
                    .map_err(|why| format!("could not write an image: {why}"))?;
                json!({ "type": "localImage", "path": path.to_string_lossy() })
            }
        });
    }
    Ok(items)
}

/// Opens the thread, a new one or the saved one, then answers each prompt
/// until the prompts end. A steer goes into the turn being answered, and a
/// stop interrupts it.
pub(crate) async fn converse<R, W>(
    wire: &mut Wire<R, W, Codec>,
    opening: Opening,
    controls: Controls,
) -> Result<(), ErrorReport>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let thread = startup(async {
        let hello = json!({
            "clientInfo": { "name": "rig", "title": "Rig", "version": env!("CARGO_PKG_VERSION") },
            "capabilities": { "experimentalApi": true },
        });
        wire.request("initialize", hello).await?;
        wire.write(&json!({ "method": "initialized" })).await?;
        let account = wire
            .request("account/read", json!({ "refreshToken": false }))
            .await?;
        if account.get("account").is_none_or(Value::is_null) {
            return Err(signed_out("it is not signed in: run `codex login`"));
        }
        let mut thread = json!({
            "model": opening.model,
            "cwd": opening.dir.to_string_lossy(),
            // Nothing of Codex's own is left to approve or to sandbox.
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "baseInstructions": opening.system,
        });
        let open = match (&opening.resume, thread.as_object_mut()) {
            (Some(saved), Some(thread)) => {
                thread.insert("threadId".to_owned(), saved.as_str().into());
                // Its turns are the program's to keep, not ours to read.
                thread.insert("excludeTurns".to_owned(), true.into());
                "thread/resume"
            }
            (None, Some(thread)) => {
                thread.insert("dynamicTools".to_owned(), opening.dynamic_tools.into());
                "thread/start"
            }
            (_, None) => "thread/start",
        };
        let started = wire.request(open, thread).await?;
        let thread = started
            .pointer("/thread/id")
            .and_then(Value::as_str)
            .ok_or_else(|| failure("it started a thread without an id"))?
            .to_owned();
        Ok::<_, ErrorReport>(thread)
    })
    .await?;

    let mut images = 0;
    wire.turns(thread, controls, |parts| {
        input(parts, &opening.dir, &mut images)
    })
    .await
}

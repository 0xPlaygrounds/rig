//! Meta AI Muse (`muse`) as a model, over `muse serve` (MSP JSON-RPC).
//! The program runs with private XDG directories (sharing only `auth.json`),
//! `--preset empty`, and workspace tools disabled, so it
//! has none of its own tools, instructions, memory or skills. Rig's system
//! prompt is passed via `session/start` `config.developerPrompt` and Rig's
//! MCP server via `config.mcpServers`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use rig_harness::rig_core::ProviderResponseError;
use rig_harness::rig_core::completion::{FinishReason, Usage};
use rig_harness::rig_core::error::ErrorReport;
use rig_harness::rig_core::http_client::StatusCode;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;

use crate::harness::{
    Event, HANDSHAKE_TIMEOUT, Harness, Launch, Part, Prompt, Running, Steer, ToolChannel, arm,
    clear_nested_tmpdir, env_path, failure, link_auth, note, provider_failure, spawn, spawn_driver,
    sum_io,
};
use crate::rpc::{RpcCodec, RpcError, method_not_found};

#[cfg(test)]
mod tests;

/// The MCP server name Rig's tools are under: the model sees a tool as
/// `mcp__rig.<name>`.
const SERVER: &str = "rig";

/// Variables removed so Muse answers with its own sign-in.
const REMOVED_ENV: &[&str] = &[
    "META_API_KEY",
    "MUSE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
];

/// Meta AI Muse.
pub(crate) struct Muse;

/// Where the user's Muse sign-in lives.
fn signed_in() -> Option<PathBuf> {
    let config = env_path("XDG_CONFIG_HOME").or_else(|| Some(env_path("HOME")?.join(".config")))?;
    Some(config.join("muse").join("auth.json"))
}

impl Harness for Muse {
    fn note(&self, project: Option<&Path>) -> String {
        note(&format!("mcp__{SERVER}.read"), "", Some(project))
    }

    fn changes_effort(&self) -> bool {
        true
    }

    fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
        let Launch {
            mut command,
            dir,
            resume,
            system,
            model,
            effort: _,
            mcp,
            tools,
        } = launch;
        let (entry, calls) = mcp.open(Arc::clone(tools))?;
        let xdg_config = dir.join("xdg_config");
        let muse_config = xdg_config.join("muse");
        let xdg_data = dir.join("xdg_data");
        let xdg_state = dir.join("xdg_state");
        std::fs::create_dir_all(&muse_config)
            .and_then(|()| std::fs::create_dir_all(&xdg_data))
            .and_then(|()| std::fs::create_dir_all(&xdg_state))
            .map_err(|why| format!("could not write the session's files: {why}"))?;
        link_auth(signed_in(), &muse_config.join("auth.json"))?;
        command
            .current_dir(dir)
            .args([
                "serve",
                "--preset",
                "empty",
                "--disable-shell",
                "--disable-write",
                "--disable-request-user-input",
                "--model",
                model,
            ])
            .env("XDG_CONFIG_HOME", &xdg_config)
            .env("XDG_DATA_HOME", &xdg_data)
            .env("XDG_STATE_HOME", &xdg_state)
            .env("MUSE_NO_AUTO_UPDATE", "1");
        clear_nested_tmpdir(&mut command, dir);
        for name in REMOVED_ENV {
            command.env_remove(name);
        }
        let (process, pipes) = spawn(command)?;
        let opening = Opening {
            system: system.to_owned(),
            model: model.to_owned(),
            resume: resume.map(str::to_owned),
            mcp_url: entry.url().to_owned(),
            mcp_token: entry.token().to_owned(),
        };
        let (running, ends) = arm(process, pipes.stderr, ToolChannel::mcp(entry, calls, true));
        let events = ends.events.clone();
        spawn_driver("muse", ends.stderr, ends.events, async move {
            let mut wire = Wire::new(pipes.stdout, pipes.stdin, events);
            converse(
                &mut wire,
                opening,
                ends.prompted,
                ends.steered,
                ends.stopped,
            )
            .await
            .map_err(failure)
        });
        Ok(running)
    }
}

/// What a Muse MSP session opens with.
pub(crate) struct Opening {
    pub system: String,
    pub model: String,
    /// The session a process before this one saved, to go on from.
    pub resume: Option<String>,
    pub mcp_url: String,
    pub mcp_token: String,
}

/// A UUIDv7 string for MSP `commandId` fields (48-bit Unix ms timestamp +
/// version 7 + random payload from `Uuid::new_v4()`).
pub(crate) fn uuidv7() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or_default();
    let mut bytes = *uuid::Uuid::new_v4().as_bytes();
    let ts = millis.to_be_bytes();
    bytes[0] = ts[2];
    bytes[1] = ts[3];
    bytes[2] = ts[4];
    bytes[3] = ts[5];
    bytes[4] = ts[6];
    bytes[5] = ts[7];
    bytes[6] = (bytes[6] & 0x0f) | 0x70;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    uuid::Uuid::from_bytes(bytes).to_string()
}

/// The client's end of a Muse MSP stdio session.
pub(crate) type Wire<R, W> = crate::rpc::Wire<R, W, Codec>;

/// What the program said that a turn waits for.
#[derive(Default)]
pub(crate) struct Codec {
    /// `itemId` -> item `kind` (`agentMessage`, `reasoning`, ...).
    items: HashMap<String, String>,
    /// How the active turn ended, once `turn/completed` arrives.
    ended: Option<Event>,
}

impl RpcCodec for Codec {
    const VERSIONED: bool = true;

    /// Refuses unexpected server requests (`userInput/request` or non-Rig approvals).
    fn decide(&mut self, _: &Value, method: &str, params: &Value) -> Option<Value> {
        if method != "approval/request" {
            return Some(method_not_found(method));
        }
        let tool = params
            .pointer("/subject/tool")
            .or_else(|| params.pointer("/subject/toolName"))
            .and_then(Value::as_str);
        let ours = tool.is_some_and(|name| {
            name.starts_with(&format!("mcp__{SERVER}__"))
                || name.starts_with(&format!("mcp__{SERVER}."))
        });
        let wanted = if ours { "approved" } else { "denied" };
        let choice = params
            .get("availableChoices")
            .and_then(Value::as_array)
            .and_then(|choices| {
                choices
                    .iter()
                    .find(|choice| choice.get("decision").and_then(Value::as_str) == Some(wanted))
            })
            .and_then(|choice| choice.get("choiceId"))
            .and_then(Value::as_str);
        Some(match choice {
            Some(choice_id) => json!({ "result": { "choiceId": choice_id } }),
            None => json!({ "error": { "code": -32000, "message": "approval declined" } }),
        })
    }

    fn step(&mut self, method: &str, params: &Value) -> Vec<Event> {
        let text = |name: &str| params.get(name).and_then(Value::as_str);
        let event = match method {
            "item/started" => {
                let item = params.get("item").unwrap_or(&Value::Null);
                let text = |name: &str| item.get(name).and_then(Value::as_str);
                if let (Some(id), Some(kind)) = (text("itemId"), text("kind")) {
                    self.items.insert(id.to_owned(), kind.to_owned());
                }
                None
            }
            "item/delta" => {
                let kind = text("itemId").and_then(|id| self.items.get(id));
                let delta = text("delta").filter(|delta| !delta.is_empty());
                match (kind.map(String::as_str), delta, text("field")) {
                    (Some("agentMessage"), Some(delta), None | Some("text")) => {
                        Some(Event::Text(delta.to_owned()))
                    }
                    (Some("reasoning"), Some(delta), _) => Some(Event::Reasoning(delta.to_owned())),
                    _ => None,
                }
            }
            "item/completed" => {
                if let Some(id) = params.pointer("/item/itemId").and_then(Value::as_str) {
                    self.items.remove(id);
                }
                None
            }
            "turn/modelAttemptStarted" => Some(Event::Began),
            "session/tokenUsage" => token_usage(params).map(Event::Usage),
            "turn/completed" => {
                self.items.clear();
                self.ended = Some(match text("terminal") {
                    Some("completed") => Event::Done(Ok(FinishReason::Stop)),
                    Some("maxTokens" | "max_tokens" | "length") => {
                        Event::Done(Ok(FinishReason::Length))
                    }
                    Some("cancelled") => Event::Stopped,
                    _ => Event::Done(Err(turn_failure(params))),
                });
                None
            }
            _ => None,
        };
        event.into_iter().collect()
    }
}

/// The failure of a turn that ended neither completed nor cancelled: its
/// `error.message`, else its `reason`, with the code its `error` names, a
/// string as the provider's code and an HTTP status as one.
fn turn_failure(params: &Value) -> ErrorReport {
    let why = params
        .pointer("/error/message")
        .or_else(|| params.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("the turn failed");
    let code = params.pointer("/error/code");
    let status = code
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..=599).contains(code))
        .and_then(|code| StatusCode::from_u16(code).ok());
    let code = code.and_then(Value::as_str).map(str::to_owned);
    if code.is_none() && status.is_none() {
        return failure(why);
    }
    let reply = ProviderResponseError::without_status(why)
        .with_status(status)
        .with_code(code);
    provider_failure(why, reply)
}

/// Parses a `session/tokenUsage` notification into Rig's [`Usage`].
pub(crate) fn token_usage(params: &Value) -> Option<Usage> {
    let raw = params.get("usage")?;
    let count = |obj: &Value, key: &str| obj.get(key).and_then(Value::as_u64);
    let mut usage = Usage::new();
    usage.input_tokens = count(params, "promptTokens").or_else(|| count(raw, "inputTokens"));
    usage.output_tokens = count(raw, "outputTokens");
    usage.cached_input_tokens =
        count(raw, "cacheReadTokens").or_else(|| count(raw, "cachedTokens"));
    usage.cache_creation_input_tokens = count(raw, "cacheWriteTokens");
    usage.reasoning_tokens = count(raw, "reasoningTokens");
    usage.total_tokens =
        count(params, "totalTokens").or_else(|| sum_io(usage.input_tokens, usage.output_tokens));
    Some(usage)
}

/// A prompt's parts as a turn's input.
fn input(parts: &[Part]) -> Vec<Value> {
    parts
        .iter()
        .map(|part| match part {
            Part::Text(text) => json!({ "type": "text", "text": text }),
            Part::Image { media_type, data } => json!({
                "type": "image",
                "mediaType": media_type,
                "base64Data": data,
            }),
        })
        .collect()
}

/// Runs one Muse MSP session, a new one or the saved one, from
/// `initialize` through every prompt. A steer goes into the turn being
/// answered, and a stop interrupts it.
pub(crate) async fn converse<R, W>(
    wire: &mut Wire<R, W>,
    opening: Opening,
    mut prompts: mpsc::UnboundedReceiver<Prompt>,
    mut steers: mpsc::UnboundedReceiver<Steer>,
    mut stops: mpsc::UnboundedReceiver<u64>,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let session_id = tokio::time::timeout(HANDSHAKE_TIMEOUT, async {
        let init = wire
            .request(
                "initialize",
                json!({
                    "clientInfo": { "name": "rig", "version": env!("CARGO_PKG_VERSION") },
                    "capabilities": {
                        "requestedCapabilities": ["sessionMcp"],
                        "userInputDialogs": false,
                    },
                }),
            )
            .await
            .map_err(|why| format!("it did not start: {why}"))?;
        let has_mcp = init
            .get("grantedCapabilities")
            .and_then(Value::as_array)
            .is_some_and(|caps| caps.iter().any(|cap| cap.as_str() == Some("sessionMcp")));
        if !has_mcp {
            return Err("muse did not grant the `sessionMcp` capability".to_owned());
        }
        let initialized = json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} });
        wire.write(&initialized).await?;

        let mut config = json!({
            "mcpServers": {
                SERVER: {
                    "transport": "streamableHttp",
                    "url": opening.mcp_url,
                    "headers": {
                        "Authorization": format!("Bearer {}", opening.mcp_token),
                    },
                    "mode": "required",
                },
            },
        });
        if !opening.system.trim().is_empty()
            && let Some(obj) = config.as_object_mut()
        {
            obj.insert("developerPrompt".to_owned(), opening.system.into());
        }
        let mut session = json!({
            "commandId": uuidv7(),
            "modelId": opening.model,
            "config": config,
        });
        let open = match (&opening.resume, session.as_object_mut()) {
            (Some(saved), Some(session)) => {
                session.insert("sessionId".to_owned(), saved.as_str().into());
                // Its history is the program's to keep, not ours to read.
                session.insert("excludeItems".to_owned(), true.into());
                "session/resume"
            }
            (None, Some(session)) => {
                session.insert("approvalMode".to_owned(), "allowAll".into());
                "session/start"
            }
            (_, None) => "session/start",
        };
        let started = wire.request(open, session).await.map_err(|why| {
            format!("it opened no session (run `muse login` if signed out): {why}")
        })?;
        started
            .pointer("/session/sessionId")
            .or_else(|| started.get("sessionId"))
            .and_then(Value::as_str)
            .ok_or_else(|| "it opened a session without an id".to_owned())
            .map(str::to_owned)
    })
    .await
    .map_err(|_| "it did not finish starting in time".to_owned())??;

    let _ = wire.events.send(Event::Saved(session_id.clone()));
    let (mut turn, mut stopped) = (0u64, 0u64);
    while let Some(prompt) = wire
        .next_prompt(&mut prompts, &mut steers, &mut stops, &mut stopped)
        .await?
    {
        turn += 1;
        let mut interrupt = turn <= stopped;
        let mut params = json!({
            "commandId": uuidv7(),
            "sessionId": session_id,
            "input": input(&prompt.parts),
        });
        if let (Some(effort), Some(obj)) = (prompt.effort, params.as_object_mut()) {
            obj.insert("reasoningEffort".to_owned(), effort.as_str().into());
        }
        wire.codec.ended = None;
        let started = match wire.request("turn/start", params).await {
            Ok(started) => started,
            Err(RpcError::Closed) => return Err(RpcError::Closed.into()),
            Err(refused) => {
                let _ = wire.events.send(Event::Refused(failure(format!(
                    "the turn did not start: {refused}"
                ))));
                continue;
            }
        };
        let done = loop {
            if let Some(done) = wire.codec.ended.take() {
                break done;
            }
            if std::mem::take(&mut interrupt) {
                let mut asked = json!({ "commandId": uuidv7(), "sessionId": session_id });
                if let (Some(id), Some(asked)) = (started.get("turnId"), asked.as_object_mut()) {
                    asked.insert("turnId".to_owned(), id.clone());
                }
                if let Err(RpcError::Closed) = wire.request("turn/interrupt", asked).await {
                    return Err(RpcError::Closed.into());
                }
                continue;
            }
            tokio::select! {
                biased;
                Some(stop) = stops.recv() => {
                    stopped = stopped.max(stop);
                    interrupt = stop == turn;
                }
                event = wire.next() => { wire.process(event?, None).await?; }
                Some(steer) = steers.recv() => {
                    let taken = match started.get("turnId").and_then(Value::as_str) {
                        Some(turn) => wire
                            .request("turn/steer", json!({
                                "commandId": uuidv7(),
                                "sessionId": session_id,
                                "expectedTurnId": turn,
                                "input": input(&steer.parts),
                            }))
                            .await
                            .map(drop)
                            .map_err(String::from),
                        None => Err("the turn has no id".to_owned()),
                    };
                    let _ = steer.taken.send(taken);
                }
            }
        };
        if wire.events.send(done).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// The model ids `muse exec --list-models` prints, skipping diagnostic lines.
pub(crate) fn models(listing: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for id in listing
        .lines()
        .map(str::trim)
        .filter(|id| !id.is_empty() && !id.contains(char::is_whitespace) && !id.contains(':'))
    {
        if !ids.iter().any(|seen| seen == id) {
            ids.push(id.to_owned());
        }
    }
    ids
}

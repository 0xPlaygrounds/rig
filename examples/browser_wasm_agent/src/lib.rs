//! A scripted notes agent driven frame by frame, with JavaScript tools in the browser.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut agent = browser_wasm_agent::BrowserAgent::new(rig_ecs::tasks::Wake::default())?;
//! assert!(agent.step(Some("/help"))?.contains("sandbox"));
//! # Ok(())
//! # }
//! ```

use std::{collections::BTreeMap, time::Duration};

use bevy_app::{App, TaskPoolPlugin};
use bevy_ecs::prelude::*;
use rig_core::catalog::ModelSpec;
use rig_core::completion::{CompletionRequest, CompletionResponse, Message};
use rig_core::effect::{Answered, EffectKind, FamilyDescriptor, HandlerDescriptor, model_key};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{Origin as ModelOrigin, ToolName};
use rig_core::providers::registry::{ProviderId, SelectionError};
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_ecs::{Persist, WriteLogs, effects::Handler, prelude::*};
use rig_js_codemode::{JsCodeModePlugin, RUN_JS, WorkerSpawner, bridge::Limits};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

const MAX_NOTES: usize = 32;
const MAX_BYTES: usize = 4096;
const MODEL: &str = "browser-demo/notes";

#[derive(Resource)]
struct Notes(BTreeMap<String, String>);

#[derive(Deserialize, JsonSchema)]
struct ReadNote {
    name: String,
}

#[derive(Deserialize, JsonSchema)]
struct WriteNote {
    name: String,
    content: String,
}

fn note_read(call: On<ToolCalled<ReadNote>>, notes: Res<Notes>, mut commands: Commands) {
    let result = match notes.0.get(&call.args.name) {
        Some(content) => ToolResult::success(content.clone().into()),
        None => note_error(format!("No note named {:?}.", call.args.name)),
    };
    commands
        .entity(call.call)
        .try_insert_if_new(Outcome::from(result));
}

fn note_write(call: On<ToolCalled<WriteNote>>, mut notes: ResMut<Notes>, mut commands: Commands) {
    let WriteNote { name, content } = &call.args;
    let bytes = content.len();
    let valid = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_');
    let result = if name.is_empty() || name.len() > 64 || !name.bytes().all(valid) {
        note_error("Use 1–64 ASCII letters, digits, dots, dashes or underscores for a note name.")
    } else if bytes > MAX_BYTES {
        note_error(format!("A note cannot exceed {MAX_BYTES} bytes."))
    } else if notes.0.len() >= MAX_NOTES && !notes.0.contains_key(name) {
        note_error(format!("The workspace holds at most {MAX_NOTES} notes."))
    } else {
        notes.0.insert(name.clone(), content.clone());
        ToolResult::success(bytes.to_string().into())
    };
    commands
        .entity(call.call)
        .try_insert_if_new(Outcome::from(result));
}

fn note_error(why: impl Into<String>) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(why.into()))
}

struct DemoModel;

fn answer(request: &CompletionRequest) -> Result<AssistantContent, ErrorReport> {
    let last = request.chat_history.last().map(AsRef::as_ref);
    let Some(entry @ Message::User { content }) = last else {
        return Err(demo_error("Expected a user prompt or a run_js result."));
    };
    let prompt = content.iter().find_map(UserContent::as_text);
    let Some(prompt) = prompt else {
        let result = entry
            .results()
            .find(|r| r.name == RUN_JS)
            .ok_or_else(|| demo_error("Expected a run_js result."))?;
        let status = if result.is_error {
            "failed"
        } else {
            "returned"
        };
        let mut text = format!("run_js {status}:");
        for part in &result.content {
            text.push('\n');
            text.push_str(&part.to_text("[image]"));
        }
        return Ok(AssistantContent::text(text));
    };
    let data = serde_json::to_string(prompt).map_err(|e| demo_error(e.to_string()))?;
    let code = format!("const prompt = {data};\n{}", include_str!("notes.js"));
    let name = ToolName::new(RUN_JS).map_err(|e| demo_error(e.to_string()))?;
    Ok(AssistantContent::tool_call(
        "",
        name,
        json!({ "code": code }),
    ))
}

fn demo_error(why: impl Into<String>) -> ErrorReport {
    ErrorReport::new(ErrorKind::HandlerUnavailable, why.into())
}

impl Serve for DemoModel {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: model_key(MODEL),
            family: FamilyDescriptor::Completion {
                model: MODEL.into(),
                capabilities: Default::default(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, kind: EffectKind, _: Dispatch) -> Reply {
        let EffectKind::Completion { request, .. } = kind else {
            return Reply::Outcome(Err(demo_error("The demo only handles completions.")));
        };
        Reply::Outcome(answer(&request).map(|content| {
            let origin = ModelOrigin::new("browser-demo", "browser-demo", MODEL);
            let reply =
                CompletionResponse::new(vec![content], Default::default(), origin, json!(null));
            Answered::Completion(reply.into())
        }))
    }
}

#[derive(Serialize)]
#[serde(tag = "type", content = "data")]
enum UiEvent {
    User(String),
    Assistant(String),
    ToolCall(ToolCall),
    ToolResult(message::ToolResult),
    Notice(String),
    Recalled(String, Option<String>),
    Cleared,
}

#[derive(Resource)]
struct UiEvents(Entity, Vec<UiEvent>);

fn collect(
    mut changes: MessageReader<ConversationChanged>,
    mut notices: MessageReader<Notice>,
    mut recalled: MessageReader<Recalled>,
    mut ui: ResMut<UiEvents>,
) {
    let agent = ui.0;
    for change in changes.read().filter(|c| c.agent == agent) {
        match &change.change.change {
            Change::Push { entries } => append_entries(&mut ui.1, entries),
            Change::Reset { .. } => ui.1 = vec![UiEvent::Cleared],
            Change::Splice { .. } if change.change.by == Some(Author::plugin("clear")) => {
                ui.1 = vec![UiEvent::Cleared];
            }
            _ => (),
        }
    }
    for n in notices
        .read()
        .filter(|n| n.agent.is_none_or(|id| id == agent))
    {
        ui.1.push(UiEvent::Notice(n.text.clone()));
    }
    for r in recalled.read().filter(|r| r.agent == agent) {
        ui.1.push(UiEvent::Recalled(r.text.clone(), r.why.clone()));
    }
}

fn append_entries(ui: &mut Vec<UiEvent>, entries: &[Entry]) {
    for entry in entries {
        match entry.message.as_ref() {
            Message::User { content } => ui.extend(content.iter().filter_map(user_event)),
            Message::Assistant(reply) => {
                let text = reply.text();
                if !text.is_empty() {
                    ui.push(UiEvent::Assistant(text));
                }
                ui.extend(reply.tool_calls().cloned().map(UiEvent::ToolCall));
            }
            Message::System { .. } => (),
        }
    }
}

fn user_event(part: &UserContent) -> Option<UiEvent> {
    match part {
        UserContent::Text(text) => Some(UiEvent::User(text.text.clone())),
        UserContent::ToolResult(result) => Some(UiEvent::ToolResult(result.clone())),
        _ => None,
    }
}

fn help(In(args): In<NoArgs>, mut notices: MessageWriter<Notice>) {
    notices.write(Notice::info(args.agent, "/help shows this message. /clear clears the transcript, not the notes. A prompt runs JavaScript in a browser run_js sandbox."));
}

fn clear(
    In(args): In<NoArgs>,
    mut agents: Query<&mut Conversation, Without<ActiveTurn>>,
    mut ui: ResMut<UiEvents>,
    mut notices: MessageWriter<Notice>,
) {
    let text = if let Ok(mut conversation) = agents.get_mut(args.agent) {
        let had_entries = !conversation.messages().is_empty();
        conversation.set_entries(Vec::new(), Author::plugin("clear"));
        if !had_entries && args.agent == ui.0 {
            ui.1 = vec![UiEvent::Cleared];
        }
        "Conversation cleared. Notes were preserved."
    } else {
        "A turn is in progress; stop it before clearing."
    };
    notices.write(Notice::info(args.agent, text));
}

/// Single-agent demo with its own in-memory workspace.
pub struct BrowserAgent {
    app: App,
}

impl BrowserAgent {
    /// Creates the agent, with a wake that asks its host for a later frame.
    ///
    /// On `wasm32`, this enables `run_js` backed by `./sandbox.html`. On native
    /// targets, pass an explicit [`WorkerSpawner`] to [`Self::with_spawner`]
    /// when exercising `run_js`.
    pub fn new(wake: Wake) -> Result<Self, SelectionError> {
        #[cfg(target_arch = "wasm32")]
        {
            Self::with_spawner(wake, WorkerSpawner::sandbox_url("./sandbox.html"))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::build(wake, None)
        }
    }

    /// Creates the agent with `run_js` backed by `spawner`.
    pub fn with_spawner(wake: Wake, spawner: WorkerSpawner) -> Result<Self, SelectionError> {
        Self::build(wake, Some(spawner))
    }

    fn build(wake: Wake, spawner: Option<WorkerSpawner>) -> Result<Self, SelectionError> {
        let provider = ProviderId::declare("browser-demo")?;
        let limits = Limits {
            timeout: Duration::from_secs(15),
            ..Limits::default()
        };
        let notes = BTreeMap::from([
            ("welcome.txt".into(), "Welcome to the workspace.".into()),
            ("plan.txt".into(), "Read both notes and summarize.".into()),
        ]);
        let read_notes = ToolOptions {
            footprint: Some(Touches::Reads(Scope::Anything)),
        };
        let writes = ToolOptions::default();
        let mut app = App::new();
        app.add_plugins((TaskPoolPlugin::default(), AgentPlugin));
        if let Some(spawner) = spawner {
            app.add_plugins(JsCodeModePlugin::with_spawner(spawner).with_limits(limits));
        }
        app.insert_resource(wake)
            .insert_resource(Notes(notes))
            .add_open_tool("note_read", "Read a note.", read_notes, note_read)
            .add_open_tool("note_write", "Write a note.", writes, note_write)
            .add_command("help", "Show commands and sandbox help.", help)
            .add_command("clear", "Clear the conversation, not notes.", clear)
            // Read after the kernel saves every conversation change in the frame.
            .add_systems(Persist, collect.after(WriteLogs));
        app.finish();
        app.cleanup();
        let connection = Connection {
            spec: ModelSpec::new(provider, "notes").with_tools(true).into(),
            handler: Handler(ErasedHandler::new(DemoModel)),
        };
        let agent = spawn_root(app.world_mut(), connection).id();
        app.insert_resource(UiEvents(agent, Vec::new()));
        Ok(Self { app })
    }

    fn agent(&self) -> Entity {
        self.app.world().resource::<UiEvents>().0
    }

    /// Optionally delivers a prompt or command, then advances one frame and drains UI events.
    pub fn step(&mut self, input: Option<&str>) -> serde_json::Result<String> {
        if let Some(input) = input {
            let line = Deliver::new(self.agent(), input, DeliveryMode::Steer);
            self.app.world_mut().trigger(line);
        }
        self.app.update();
        let events = std::mem::take(&mut self.app.world_mut().resource_mut::<UiEvents>().1);
        serde_json::to_string(&events)
    }

    /// Cancels the turn, advances one frame, and drains the UI events.
    pub fn stop(&mut self) -> serde_json::Result<String> {
        let stop = StopTurn::new(self.agent());
        self.app.world_mut().trigger(stop);
        self.step(None)
    }

    /// Whether the agent still has a turn in progress.
    pub fn is_busy(&self) -> bool {
        self.app.world().get::<ActiveTurn>(self.agent()).is_some()
    }

    /// The current workspace as JSON, without changing it.
    pub fn notes_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(&self.app.world().resource::<Notes>().0)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(target_arch = "wasm32")]
mod wasm;

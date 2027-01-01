//! Bind one session's model and approved tools to its node's outside port.

use anyhow::ensure;
use rig_harness::activity::ActivityPlugin;
use rig_harness::prelude::{Home, Invoked, RigHome};
use rig_harness::rig_core::catalog::Catalog;
use rig_harness::rig_core::http_client::{
    Error as HttpError, HttpClientExt, Request, RequestBody, Response, ResponseBody, StatusCode,
};
use rig_harness::rig_core::message::ToolName;
use rig_harness::rig_core::operation::Completion;
use rig_harness::rig_core::providers::openai::{OpenAIConfig, wire::DEEPSEEK};
use rig_harness::rig_core::serve::{ErasedHandler, adapters::ModelAdapter};
use rig_harness::rig_core::tool::{Scope, Touches};
use rig_harness::rig_core::tool::{ToolErrorKind, ToolOutput};
use rig_harness::rig_core::wasm_compat::WasmCompatSend;
use rig_harness::rig_ecs::StartupSystems;
use rig_harness::rig_ecs::effects::Handler;
use rig_harness::rig_ecs::prelude::*;
use rig_harness::rig_ecs::session_log::SessionStore;
use rig_harness::secrets::Secrets;
use rig_memory::DirStore;
use rig_node::{NodePlugin, RigNodePlugin};
use rig_nodes_conformance::{
    AgentRef, CallStatus, ModelReply, ModelRequest, NodePort, Role, Said, Ticket, World as Outside,
    Written,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[derive(Deserialize, schemars::JsonSchema)]
struct WriteArgs {
    op: String,
    payload: String,
}

#[derive(Resource)]
struct Port {
    node: NodePort,
    writes: Writes,
    names: Names,
}

/// The story's names of agents whose ids the product gave, by these.
#[derive(Clone, Default)]
pub(super) struct Names(Arc<Mutex<BTreeMap<String, String>>>);

impl Names {
    pub(super) fn note(&self, id: &str, name: &str) {
        let mut names = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        names.insert(id.to_owned(), name.to_owned());
    }

    fn of(&self, id: &str) -> String {
        let names = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        names.get(id).cloned().unwrap_or_else(|| id.to_owned())
    }
}

/// What the tool says when it did nothing.
const FULL: &str = "The disk is full.";

/// Has the calls of a reply that write different things run side by side.
fn side_by_side(calls: Query<(Entity, &ToolRequest), Added<Admitted>>, mut commands: Commands) {
    for (call, request) in &calls {
        let op = request.call.function.arguments.get("op");
        let op = op.and_then(Value::as_str).unwrap_or_default();
        let place = std::path::PathBuf::from(format!("/outside/{op}"));
        let writes = Touches::Writes(Scope::Paths(vec![place]));
        let footprint = (Footprint(writes), DeclaredFootprint);
        commands.entity(call).insert(footprint);
    }
}

/// How many writes of each agent wait for the outside.
#[derive(Clone, Default)]
pub(super) struct Writes(
    Arc<Mutex<BTreeMap<String, usize>>>,
    /// Whether the session does not see how they end, and how many it made.
    Arc<(AtomicBool, AtomicUsize)>,
);

impl Writes {
    fn of(&self) -> MutexGuard<'_, BTreeMap<String, usize>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn hold(&self, hold: bool) {
        self.1.0.store(hold, Ordering::SeqCst);
    }

    pub(super) fn made(&self) -> usize {
        self.1.1.load(Ordering::SeqCst)
    }

    pub(super) fn any(&self) -> bool {
        self.of().values().any(|writes| *writes > 0)
    }

    pub(super) fn wait(&self, agent: &str) -> bool {
        self.of().get(agent).is_some_and(|writes| *writes > 0)
    }
}

/// What the tool says when its answer was lost.
fn lost() -> ToolResult {
    let text = "The result was lost. It may have partly run.";
    ToolResult::failed(ToolExecutionError::new(ToolErrorKind::Network, text))
}

/// The write a call started.
#[derive(Component)]
struct Writing(Ticket, String);

/// The provider of `agent`, in place of the network under the real provider
/// adapter. It answers the bytes of each request from the machine's port.
#[derive(Clone)]
struct Provider {
    agent: String,
    port: NodePort,
    issued: Issued,
}

/// The payload and id of each call the models made, by agent, in order. The
/// provider knows them still when a node starts again.
#[derive(Clone, Default)]
pub(super) struct Issued(Arc<Mutex<BTreeMap<String, Vec<(String, String)>>>>);

impl Issued {
    fn of(&self) -> MutexGuard<'_, BTreeMap<String, Vec<(String, String)>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The id of the call of `agent` whose payload is in `text`.
    fn by_payload(&self, agent: &str, text: &str) -> Option<String> {
        let issued = self.of();
        let mut calls = issued.get(agent)?.iter();
        let found = calls.find(|(payload, _)| text.contains(payload));
        found.map(|(_, id)| id.clone())
    }

    /// `fork` has all that `agent` has.
    pub(super) fn copy(&self, agent: &str, fork: &str) {
        let mut issued = self.of();
        let calls = issued.get(agent).cloned().unwrap_or_default();
        issued.insert(fork.to_owned(), calls);
    }

    fn note(&self, agent: &str, reply: &ModelReply) {
        if let ModelReply::Calls(calls) = reply {
            for call in calls {
                self.note(agent, call);
            }
        }
        if let ModelReply::Call { id, payload, .. } = reply {
            let call = (payload.clone(), id.clone());
            self.of().entry(agent.to_owned()).or_default().push(call);
        }
    }

    /// The id the model gave each call of a request, by the id it has there.
    /// Rig sends a repeated id under another one, for the call and its result
    /// alike. The calls of a request are in the order the model made them.
    fn own(&self, agent: &str, messages: &[Value]) -> BTreeMap<String, String> {
        let issued = self.of().get(agent).cloned().unwrap_or_default();
        let mut issued = issued.into_iter();
        let calls = messages
            .iter()
            .filter_map(|message| message.get("tool_calls"));
        let calls = calls.filter_map(Value::as_array).flatten();
        let own = calls.filter_map(|call| {
            let sent = call.get("id")?.as_str()?;
            let arguments = call.get("function")?.get("arguments")?.as_str()?;
            let (_, id) = issued.find(|(payload, _)| arguments.contains(payload))?;
            Some((sent.to_owned(), id))
        });
        own.collect()
    }
}

/// The text of a message as it was sent, or its JSON when it holds more.
fn text(message: &Value) -> String {
    let content = message.get("content");
    let parts = content.and_then(Value::as_array).map(Vec::as_slice);
    let text = match parts {
        Some([part]) => part.get("text"),
        _ => content,
    };
    match text {
        Some(Value::String(text)) if message.get("tool_calls").is_none() => text.clone(),
        _ => message.to_string(),
    }
}

/// The texts of a message, each as it was sent: one for each part, where all are
/// text.
fn texts(message: &Value) -> Vec<String> {
    let parts = message.get("content").and_then(Value::as_array);
    let parts = parts.filter(|_| message.get("tool_calls").is_none());
    let texts = parts.and_then(|parts| {
        let texts = parts.iter().map(|part| part.get("text")?.as_str());
        texts
            .map(|text| text.map(str::to_owned))
            .collect::<Option<Vec<_>>>()
    });
    let texts = texts.filter(|texts| !texts.is_empty());
    texts.unwrap_or_else(|| vec![text(message)])
}

/// What the text of a tool's result tells the model of the call, in words the
/// session or Rig has for it. `None` for any other text. The judge finds a
/// finished result by itself.
fn told(text: &str) -> Option<CallStatus> {
    if text.contains("uncertain") || text.contains("may have partly run") {
        Some(CallStatus::Uncertain)
    } else if text.contains("continues in the background") {
        Some(CallStatus::Running)
    } else if text.starts_with("Not run") || text.contains("denied") {
        Some(CallStatus::Refused)
    } else if text.contains(FULL) {
        Some(CallStatus::Failed)
    } else {
        None
    }
}

/// The effect that the receipt or the later result of a background call names.
fn effect(text: &str) -> Option<&str> {
    let named = text.split('`').find(|word| word.starts_with("effect:"));
    named.filter(|_| {
        text.contains("Background call") || text.contains("continues in the background")
    })
}

/// How a call ended that went on in the background, by its later result.
fn ended(text: &str) -> CallStatus {
    if text.contains("was stopped before it finished") {
        return CallStatus::Uncertain;
    }
    match told(text) {
        Some(CallStatus::Running) | None if text.contains("`) finished:") => CallStatus::Done,
        Some(CallStatus::Running) | None => CallStatus::Failed,
        Some(status) => status,
    }
}

#[test]
fn a_background_result_says_how_its_call_ended() {
    let said = |how: &str| {
        format!("[Output of rig \"deploy\"]\nBackground call `effect:7` (`deploy`) {how}")
    };
    for (how, status) in [
        ("finished:\nresult", CallStatus::Done),
        ("failed:\ndisk full", CallStatus::Failed),
        ("failed:\nIt may have partly run.", CallStatus::Uncertain),
    ] {
        let text = said(how);
        assert_eq!((effect(&text), ended(&text)), (Some("effect:7"), status));
    }
    assert_eq!(effect("The user wrote `effect:7`."), None);
}

#[test]
fn an_uncertain_result_is_told_as_uncertain() {
    let lost = lost().output().render();
    let cut =
        "Stopped: the session restarted. It may have partly run; check before running it again.";
    assert_eq!(told(&lost), Some(CallStatus::Uncertain));
    assert_eq!(told(cut), Some(CallStatus::Uncertain));
}

#[test]
fn a_call_that_never_ran_is_told_as_refused() {
    for text in ["Not run: the session restarted.", "The user denied this."] {
        assert_eq!(told(text), Some(CallStatus::Refused), "{text}");
    }
}

#[test]
fn a_finished_result_is_left_to_the_judge() {
    let world = Outside::new(&rig_nodes_conformance::stories::blink(), 1);
    assert_eq!(told(&world.token("result ship")), None);
}

#[test]
fn an_unknown_text_says_nothing_of_the_call() {
    for text in ["disk full", "", "<0123456789abcdef>"] {
        assert_eq!(told(text), None, "{text}");
    }
}

fn read(agent: &str, issued: &Issued, raw: String) -> Option<ModelRequest> {
    let body: Value = serde_json::from_str(&raw).ok()?;
    let messages = body.get("messages")?.as_array()?;
    let own = issued.own(agent, messages);
    let mut background = BTreeMap::new();
    let mut said = Vec::new();
    for message in messages {
        let call = message.get("tool_call_id").and_then(Value::as_str);
        let call = call.map(|sent| own.get(sent).map_or(sent, String::as_str));
        for text in texts(message) {
            let role = match message.get("role")?.as_str()? {
                "system" | "developer" => Role::System,
                "user" if text.starts_with("[Output of agent") => Role::Report,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => return None,
            };
            let mut call = call.map(str::to_owned);
            let mut status = told(&text).filter(|_| role == Role::Tool);
            // What a restart says of a call that went on in the background names it by
            // its arguments.
            if call.is_none() && text.contains("The background call of `") {
                call = issued.by_payload(agent, &text);
                status = call.as_ref().and_then(|_| told(&text));
            }
            if let Some(effect) = effect(&text).map(str::to_owned) {
                match &call {
                    Some(call) => drop(background.insert(effect, call.clone())),
                    None => {
                        call = background.get(&effect).cloned();
                        status = call.as_ref().map(|_| ended(&text));
                    }
                }
            }
            said.push(Said {
                role,
                call,
                status,
                text,
            });
        }
    }
    let tools = body.get("tools").and_then(Value::as_array);
    let tools = tools.into_iter().flatten().map(|tool| {
        let name = tool.get("function")?.get("name")?.as_str()?;
        Some(name.to_owned())
    });
    Some(ModelRequest {
        agent: agent.to_owned(),
        messages: said,
        tools: tools.collect::<Option<_>>()?,
        raw,
    })
}

/// A call as it goes over the wire, the `index`th of its reply.
fn called(index: usize, call: ModelReply) -> Option<Value> {
    let ModelReply::Call {
        id,
        op,
        tool,
        payload,
    } = call
    else {
        return None;
    };
    let arguments = json!({"op": op, "payload": payload}).to_string();
    Some(json!({"index": index, "id": id, "type": "function",
        "function": {"name": tool, "arguments": arguments}}))
}

fn stream(reply: ModelReply) -> String {
    let (delta, finish) = match reply {
        ModelReply::Fails => (json!({}), "stop"),
        ModelReply::Calls(calls) => {
            let calls = calls.into_iter().enumerate();
            let calls: Vec<Value> = calls.filter_map(|(at, call)| called(at, call)).collect();
            (
                json!({"role": "assistant", "tool_calls": calls}),
                "tool_calls",
            )
        }
        ModelReply::Say { words } => (
            json!({"role": "assistant", "content": format!("{}.", words.join(" "))}),
            "stop",
        ),
        ModelReply::Call {
            id,
            op,
            tool,
            payload,
        } => {
            let arguments = json!({"op": op, "payload": payload}).to_string();
            let call = json!({"index": 0, "id": id, "type": "function",
                "function": {"name": tool, "arguments": arguments}});
            (
                json!({"role": "assistant", "tool_calls": [call]}),
                "tool_calls",
            )
        }
    };
    let chunk = json!({"id": "c", "object": "chat.completion.chunk", "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

impl HttpClientExt for Provider {
    fn send(
        &self,
        request: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, HttpError>> + WasmCompatSend + 'static
    {
        let raw = match request.into_body() {
            RequestBody::Bytes(bytes) => String::from_utf8(bytes.to_vec()).ok(),
            RequestBody::Multipart(_) => None,
        };
        let asked = raw.and_then(|raw| read(&self.agent, &self.issued, raw));
        let (status, body) = match asked {
            Some(asked) => {
                let reply = self.port.model(asked);
                self.issued.note(&self.agent, &reply);
                match reply {
                    // No second try can mend it.
                    ModelReply::Fails => {
                        let error = json!({"error": {"message": "the model is gone",
                            "type": "invalid_request_error"}});
                        (StatusCode::BAD_REQUEST, error.to_string())
                    }
                    reply => (StatusCode::OK, stream(reply)),
                }
            }
            None => (StatusCode::BAD_REQUEST, "unreadable request".to_owned()),
        };
        let response = Response::builder()
            .status(status)
            .header("content-type", "text/event-stream")
            .body(ResponseBody::Complete(body.into()))
            .map_err(HttpError::from);
        std::future::ready(response)
    }
}

fn write(called: On<ToolCalled<WriteArgs>>, port: Res<Port>, mut commands: Commands) {
    let WriteArgs { op, payload } = &called.args;
    let agent = port.names.of(&called.agent_id.0);
    let ticket = port.node.write(&agent, op, payload);
    commands
        .entity(called.call)
        .insert(Writing(ticket, agent.clone()));
    port.writes.1.1.fetch_add(1, Ordering::SeqCst);
    let mut writes = port.writes.of();
    *writes.entry(agent).or_default() += 1;
}

fn written(mut calls: Query<(&Writing, &mut Decision), Without<Outcome>>, port: Res<Port>) {
    for (writing, mut decision) in &mut calls {
        if decision.is_decided() || port.writes.1.0.load(Ordering::SeqCst) {
            continue;
        }
        let result = match port.node.poll(writing.0) {
            Ok(Written::Pending) => continue,
            Ok(Written::Done { result }) => ToolResult::success(ToolOutput::text(result)),
            Ok(Written::Failed) => ToolResult::failed(ToolExecutionError::other(FULL)),
            Ok(Written::Lost) | Err(_) => lost(),
        };
        decision.decide(Decider::plugin("nodes"), result);
        if let Some(writes) = port.writes.of().get_mut(&writing.1) {
            *writes -= 1;
        }
    }
}

/// What an agent is started with: its name, instructions and model.
pub(super) fn mind(
    outside: &Outside,
    (agent, id): (&AgentRef, &str),
    issued: &Issued,
) -> anyhow::Result<(AgentId, SystemPrompt, Connection)> {
    let provider = Provider {
        agent: agent.name.clone(),
        port: outside.node(&agent.node),
        issued: issued.clone(),
    };
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")?
        .shared();
    // The node's secret is its credential. It goes in a header, and the body
    // alone is the request the judge reads.
    let served = OpenAIConfig::with_key(&DEEPSEEK, outside.secret(&agent.node))
        .connect(provider)
        .completion("deepseek-flash");
    let handler = ModelAdapter::<Completion>::new(spec.reference(), served);
    let connection = Connection {
        spec,
        handler: Handler(ErasedHandler::new(handler)),
    };
    let prompt = SystemPrompt(outside.context(agent));
    Ok((AgentId(id.to_owned()), prompt, connection))
}

/// Starts an agent, or gives a restored one its model again, which is not
/// saved.
pub(super) fn enter(
    world: &mut World,
    (id, prompt, connection): (AgentId, SystemPrompt, Connection),
) {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let restored = agents.iter(world).find(|(_, agent)| **agent == id);
    if let Some((agent, _)) = restored {
        // A fork was saved with the instructions of its source.
        world.entity_mut(agent).insert((prompt, connection));
    } else {
        spawn_root(world, (id, prompt, connection));
    }
}

pub(super) fn app(
    (outside, node): (&Outside, &str),
    plugins: &[String],
    agents: &[(AgentRef, String)],
    (store, writes, issued, names): (DirStore, Writes, Issued, Names),
    plugin: Result<NodePlugin, std::path::PathBuf>,
) -> anyhow::Result<(App, Receiver<()>)> {
    ensure!(
        agents.iter().all(|(agent, _)| agent.node == node),
        "an agent belongs to another node"
    );
    let port = outside.node(node);
    let minds = agents
        .iter()
        .map(|(agent, id)| mind(outside, (agent, id), &issued));
    let minds = minds.collect::<anyhow::Result<Vec<_>>>()?;
    // After the session log opened, before the kernel supplies a default agent.
    let root = move |world: &mut World| {
        for mind in &minds {
            enter(world, mind.clone());
        }
    };
    let (send, wakes) = channel();
    let mut app = App::new();
    app.insert_resource(Wake::new(move || {
        let _ = send.send(());
    }))
    .insert_resource(SessionStore::new(store))
    .insert_resource(Secrets::from_iter([("node", outside.secret(node))]))
    .insert_resource(Port {
        node: port,
        writes,
        names,
    })
    .add_systems(AgentPass, side_by_side.in_set(PrepareSystems::Edit))
    .add_plugins((AgentPlugin, SessionLogPlugin, ActivityPlugin));
    match plugin {
        Ok(plugin) => app.add_plugins(plugin),
        // As in a Rig that has not got the links: nobody is at a terminal here, so it
        // does not try to have them.
        Err(home) => app
            .insert_resource(RigHome(Home::at(home)))
            .insert_resource(Invoked::default())
            .add_plugins(RigNodePlugin),
    };
    app.add_systems(Startup, root.before(StartupSystems::FirstAgent))
        .add_systems(Update, written);
    for plugin in plugins {
        let name = ToolName::new(plugin.as_str())?;
        app.add_open_tool(
            name.as_str(),
            "Writes the payload.",
            ToolOptions::default(),
            write,
        );
    }
    app.finish();
    app.cleanup();
    app.update();
    Ok((app, wakes))
}

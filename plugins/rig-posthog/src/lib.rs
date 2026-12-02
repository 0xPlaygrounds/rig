//! Logs a run to PostHog's LLM analytics, so a session can be followed call by call: each turn's
//! reply as an `$ai_generation` naming the tools it called, each tool call as an `$ai_span`
//! under it, and the session, on exit, as an `$ai_trace` from the user's prompts to the main
//! agent's last reply. It reads the records the kernel keeps of every effect that settles
//! (`EffectRecorded`), refused and failed calls included, so the model takes no part.
//!
//! It sends nothing unless given a PostHog project key as the secret `posthog`
//! (`RIG_SECRET_POSTHOG`), which no tool or command the agent runs can read. The `[posthog]`
//! table of `settings.toml` names the ingestion `host`, the `project_id` the key belongs to (which
//! `RIG_POSTHOG_PROJECT_ID` overrides; with it, the system prompt links the session's calls), the
//! trace's name, and captures: values found in the session that tag every event. The crate's
//! README lists the events and their properties.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_posthog::PosthogPlugin;
//!
//! let mut app = App::new();
//! app.insert_resource(Secrets::from_iter([("posthog", "phc_…")]))
//!     .add_plugins(PosthogPlugin);
//! ```

mod batch;
mod capture;
mod event;
mod link;
#[cfg(test)]
mod tests;
mod trace;

use std::collections::HashMap;
use std::time::Duration;

use rig_basics::external_session::SessionLink;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::StopTurnsOnExit;
use serde::Deserialize;

use batch::Batches;
pub use capture::{Capture, Captured, Pattern, Source, ToolGlob};
use event::{Caller, Session};
pub use event::{GENERATION, SPAN};
pub use trace::{TRACE, Trace};

/// The secret that holds the PostHog project key, and the plugin's `settings.toml` table.
pub const SECRET: &str = "posthog";

/// The environment variable that overrides `project_id` in `settings.toml`.
pub const PROJECT_ID_ENV: &str = "RIG_POSTHOG_PROJECT_ID";

/// The tag of the system prompt section that links the session's calls.
pub const PROMPT_TAG: &str = "posthog";

/// The label of the [`SessionLink`] to the session's calls, for an external session front.
pub const SESSION_LINK_LABEL: &str = "PostHog trace";

/// How long the exit waits for the last events to be sent.
const EXIT_WAIT: Duration = Duration::from_secs(5);

/// The `[posthog]` table of `settings.toml`.
#[derive(Resource, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PosthogSettings {
    /// Where events go: PostHog's US ingestion host by default.
    pub host: String,
    /// The id of the project the key belongs to, for the link to the session's calls.
    pub project_id: Option<String>,
    /// The `$ai_span_name` of the session's trace.
    pub trace_name: String,
    /// Values found in the session that tag every event once found.
    pub captures: Vec<Capture>,
}

impl Default for PosthogSettings {
    fn default() -> Self {
        Self {
            host: "https://us.i.posthog.com".into(),
            project_id: None,
            trace_name: "rig".into(),
            captures: Vec::new(),
        }
    }
}

/// Logs the run's turns, tool calls and session to PostHog.
#[derive(Default)]
pub struct PosthogPlugin;

impl Plugin for PosthogPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<PosthogSettings>(SECRET);
        if let Some(id) = std::env::var(PROJECT_ID_ENV)
            .ok()
            .filter(|id| !id.is_empty())
        {
            app.world_mut().resource_mut::<PosthogSettings>().project_id = Some(id);
        }
        let world = app.world();
        let key = world
            .get_resource::<Secrets>()
            .and_then(|secrets| secrets.get(SECRET));
        let (Some(key), Some(runtime)) = (key, world.get_resource::<TokioRuntime>()) else {
            return;
        };
        let host = &world.resource::<PosthogSettings>().host;
        let batches = Batches::start(&runtime.0, host, key.to_owned());
        app.insert_resource(Telemetry {
            batches,
            distinct_id: operator(),
        })
        .init_resource::<Captured>()
        .init_resource::<Trace>()
        .init_resource::<Callers>();
        let _ = app.saved_as::<Captured>("posthog.captured");
        let _ = app.saved_as::<Trace>("posthog.trace");
        app.add_systems(Startup, link_session_calls);
        app.add_systems(
            Last,
            (send_tool_calls, finish.run_if(on_message::<AppExit>))
                .chain()
                .after(StopTurnsOnExit),
        );
    }
}

#[derive(Resource)]
struct Telemetry {
    batches: Batches,
    distinct_id: String,
}

/// What the plugin knows of the agents, by id: their names, and each one's last reply, which the
/// calls that follow it belong to.
#[derive(Resource, Default)]
struct Callers {
    names: HashMap<String, String>,
    intents: HashMap<String, String>,
    generations: HashMap<String, String>,
}

impl Callers {
    fn is_main(&self, agent: Option<&str>) -> bool {
        agent
            .and_then(|id| self.names.get(id))
            .is_some_and(|name| name == "main")
    }

    fn of(&self, agent: Option<&str>) -> Caller<'_> {
        Caller {
            name: agent.and_then(|id| self.names.get(id)).map(String::as_str),
            intent: agent
                .and_then(|id| self.intents.get(id))
                .map(String::as_str),
            generation: agent
                .and_then(|id| self.generations.get(id))
                .map(String::as_str),
        }
    }
}

/// The agents, each with its title and whether it is a subagent.
type AgentsQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static AgentId,
        Option<&'static AgentTitle>,
        Has<SpawnedBy>,
    ),
    With<Agent>,
>;

/// Sends the turns and tool calls settled since the last frame, tagged with what was captured,
/// the agent that made each one and, for a call, the reply that asked for it. Keeps what the
/// session's trace shows.
fn send_tool_calls(
    mut recorded: MessageReader<EffectRecorded>,
    mut captured: ResMut<Captured>,
    mut trace: ResMut<Trace>,
    mut callers: ResMut<Callers>,
    agents: AgentsQuery,
    settings: Res<PosthogSettings>,
    telemetry: Res<Telemetry>,
    paths: Option<Res<SessionPaths>>,
) {
    let records: Vec<_> = recorded
        .read()
        .map(|EffectRecorded(record)| record)
        .collect();
    if records.is_empty() {
        return;
    }
    let mut learned = captured.clone();
    records
        .iter()
        .for_each(|record| learned.learn(record, &settings.captures));
    if learned != *captured {
        *captured = learned;
    }
    let mut traced = trace.clone();
    records.iter().for_each(|record| traced.learn(record));
    for (id, title, spawned) in &agents {
        let name = match (spawned, title) {
            (false, _) => "main",
            (true, Some(title)) => title.0.as_str(),
            (true, None) => continue,
        };
        if callers.names.get(&id.0).is_none_or(|known| known != name) {
            callers.names.insert(id.0.clone(), name.to_owned());
        }
    }
    let session = session(&telemetry, paths);
    let mut events = Vec::new();
    for record in records {
        let agent = record.scope.as_deref();
        if let Some(reply) = event::reply(record, &session, &captured, &callers.of(agent)) {
            if callers.is_main(agent) {
                traced.answered(&reply.answer, reply.failed);
            }
            events.push(reply.event);
            if let Some(agent) = agent {
                callers
                    .generations
                    .insert(agent.to_owned(), reply.generation);
                if reply.intent.is_empty() {
                    callers.intents.remove(agent);
                } else {
                    callers.intents.insert(agent.to_owned(), reply.intent);
                }
            }
            continue;
        }
        events.extend(event::tool_call(
            record,
            &session,
            &captured,
            &callers.of(agent),
        ));
    }
    if traced != *trace {
        *trace = traced;
    }
    if !events.is_empty() {
        telemetry.batches.send(events);
    }
}

fn session(telemetry: &Telemetry, paths: Option<Res<SessionPaths>>) -> Session {
    Session {
        distinct_id: telemetry.distinct_id.clone(),
        session_id: paths.and_then(|paths| paths.id()).map(|id| id.to_string()),
    }
}

/// Tells the agent, and an external session front such as rig-linear, where its session's tool
/// calls are in PostHog, once the project is known.
fn link_session_calls(
    settings: Res<PosthogSettings>,
    paths: Option<Res<SessionPaths>>,
    mut commands: Commands,
) {
    let session_id = paths.and_then(|paths| paths.id());
    let (Some(project_id), Some(session_id)) = (&settings.project_id, session_id) else {
        return;
    };
    let link = link::session_calls(&settings.host, project_id, session_id.as_str());
    commands.spawn((
        Name::new("session-link:posthog"),
        SessionLink::new(SESSION_LINK_LABEL, link.clone()),
    ));
    let text = format!(
        "Every tool call of this session is logged to PostHog. This session's calls, in order, \
         with how each one ended: {link}"
    );
    commands.spawn(PromptSection::new(
        PromptSection::ORDER_ENVIRONMENT,
        PROMPT_TAG,
        text,
    ));
}

/// Sends the session's trace, then waits for the last events to be sent.
fn finish(
    mut telemetry: ResMut<Telemetry>,
    trace: Res<Trace>,
    captured: Res<Captured>,
    settings: Res<PosthogSettings>,
    paths: Option<Res<SessionPaths>>,
) {
    let session = session(&telemetry, paths);
    if let Some(event) = trace.event(&settings.trace_name, &session, &captured) {
        telemetry.batches.send(vec![event]);
    }
    telemetry.batches.finish(EXIT_WAIT);
}

/// Who runs the agent: `user@host`, or what of it the environment tells.
fn operator() -> String {
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok();
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .map(|host| host.trim().to_owned())
        .filter(|host| !host.is_empty());
    match (user, host) {
        (Some(user), Some(host)) => format!("{user}@{host}"),
        (Some(name), None) | (None, Some(name)) => name,
        (None, None) => "rig".into(),
    }
}

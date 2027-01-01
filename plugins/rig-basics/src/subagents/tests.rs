mod diamond;
mod fanin;
mod protocol;

use std::cell::Cell;
use std::collections::HashSet;
use std::io;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use rig_core::Model;
use rig_core::catalog::{Catalog, Connector};
use rig_core::completion::{CompletionResponse, Message, Usage};
use rig_core::message::{AssistantContent, Origin, Text};
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use super::*;
use rig_ecs::fork::{ForkAgent, ForkedFrom};
use rig_ecs::session_log::{SessionLog, SessionStore};
use rig_harness::rig_memory::{Files, LogWriteError, Store};
use rig_harness_test_support::{
    MemoryStore, app_on, calls, commit_message, connect, hold_turn_calls, reply, run_until,
    start_call,
};

/// Each message delivered: the agent it went to, the request it names, its
/// mode, its text and who wrote it.
#[derive(Resource, Default)]
struct Delivered(Vec<(Entity, String, DeliveryMode, String, Author)>);

fn silent_model() -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new())
}

/// The arguments of `look`, a read-only tool every agent may call.
#[derive(Deserialize, JsonSchema)]
struct LookArgs {}

/// Answers a `look` call at once.
fn look(called: On<ToolCalled<LookArgs>>, mut commands: Commands) {
    let seen = Outcome::answered(ToolResult::success("seen".into()));
    commands.entity(called.call).insert_if_new(seen);
}

/// An app on a session store with the subagents and `look`, after its first frame
/// restored the session, and the agent nothing spawned. No catalog model
/// connects: agents have only the connections a test gives them, and a
/// subagent on its parent's model shares the parent's.
struct Session {
    app: App,
    wakes: Receiver<()>,
    parent: Entity,
}

impl Session {
    /// A session on `store`; a new parent answered by `model`, when given.
    fn new(store: &MemoryStore, model: Option<&Model<MockScript, MockRuntime>>) -> Self {
        Self::with(store, model, |_| {})
    }

    /// As [`Session::new`], with what `configure` adds before the
    /// subagents plugin.
    fn with(
        store: &MemoryStore,
        model: Option<&Model<MockScript, MockRuntime>>,
        configure: impl FnOnce(&mut App),
    ) -> Self {
        let (mut app, wakes) = app_on(store);
        app.insert_resource(Models(Connector::new(Catalog::default())))
            .add_plugins((AgentPlugin, SessionLogPlugin))
            .add_open_tool("look", "Look.", read_only(), look)
            .init_resource::<Delivered>()
            .add_observer(
                |sent: On<Add<Incoming>>,
                 messages: Query<(&Incoming, &ForAgent)>,
                 mut delivered: ResMut<Delivered>| {
                    let Ok((message, &ForAgent(to))) = messages.get(sent.entity) else {
                        return;
                    };
                    let request = message.author.request.clone().map(|request| request.0);
                    let text = message.text().to_owned();
                    let author = message.author.clone();
                    let entry = (to, request.unwrap_or_default(), message.mode, text, author);
                    delivered.0.push(entry);
                },
            );
        configure(&mut app);
        rig_harness::load::<SubagentsPlugin>(&mut app, "rig-basics", "path plugins/rig-basics");
        if let Some(connection) = model.and_then(connect) {
            let choice = ModelChoice(connection.spec.reference());
            spawn_root(app.world_mut(), (connection, choice));
        }
        app.finish();
        app.update();
        let world = app.world_mut();
        let mut roots = world.query_filtered::<Entity, (With<Agent>, Without<SpawnedBy>)>();
        let parent = roots.iter(world).next().unwrap_or(Entity::PLACEHOLDER);
        Self { app, wakes, parent }
    }

    /// `agent` calls `tool` with `args` in call `id`, as the model call 1
    /// asked, run by passes of the stages until it is answered and nothing
    /// else of a frame, and gets its output once it has one.
    fn call(&mut self, agent: Entity, tool: &str, id: &str, args: serde_json::Value) -> String {
        let started = start_call(self.app.world_mut(), agent, (tool, id), args);
        self.passes(|world| started.is_some_and(|call| world.get::<Outcome>(call).is_some()));
        let output = started.and_then(|call| self.app.world().get::<Outcome>(call));
        output
            .map(|output| output.tool_result().output().render())
            .unwrap_or_default()
    }

    /// `parent`'s `task` call `id` with `peers`, and the subagent it started.
    fn task(&mut self, id: &str) -> Entity {
        let args = json!({ "description": id, "prompt": "Agree on a name.", "peers": true });
        self.call(self.parent, TASK, id, args);
        self.last_child(self.parent)
    }

    /// Runs passes of the stages, and nothing else of a frame, until
    /// `done` or 8 passes ran.
    fn passes(&mut self, done: impl Fn(&World) -> bool) {
        for _ in 0..8 {
            if done(self.app.world()) {
                return;
            }
            self.app.world_mut().run_schedule(AgentPass);
        }
    }

    /// The subagents and helpers of `agent`, in the order they were spawned.
    fn children(&self, agent: Entity) -> Vec<Entity> {
        let spawned = self.app.world().get::<Spawned>(agent);
        spawned
            .map(|spawned| spawned.iter().collect())
            .unwrap_or_default()
    }

    /// The subagent or helper `agent` spawned last.
    fn last_child(&self, agent: Entity) -> Entity {
        let child = self.children(agent).last().copied();
        child.unwrap_or(Entity::PLACEHOLDER)
    }

    /// The short id of `agent`.
    fn short(&self, agent: Entity) -> String {
        let id = self.app.world().get::<AgentId>(agent);
        id.map(|id| id.short().to_owned()).unwrap_or_default()
    }

    /// Answers `agent`'s model calls by `model`.
    fn answer_by(&mut self, agent: Entity, model: &Model<MockScript, MockRuntime>) {
        if let Some(connection) = connect(model) {
            self.app.world_mut().entity_mut(agent).insert(connection);
        }
    }

    /// A session on a fresh store whose parent has an unscripted model.
    fn silent() -> Self {
        Self::silent_on(&MemoryStore::default())
    }

    /// A session on `store` whose parent has an unscripted model.
    fn silent_on(store: &MemoryStore) -> Self {
        let model = silent_model();
        Self::new(store, Some(&model))
    }

    /// [`Self::silent`] with `hold_turn_calls` in Gate.
    fn held() -> Self {
        Self::held_on(&MemoryStore::default())
    }

    fn on_model(model: &Model<MockScript, MockRuntime>) -> Self {
        Self::new(&MemoryStore::default(), Some(model))
    }

    fn hold(&mut self) {
        self.app
            .add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    }

    /// [`Self::silent_on`] with `hold_turn_calls` in Gate.
    fn held_on(store: &MemoryStore) -> Self {
        let mut session = Self::silent_on(store);
        session.hold();
        session
    }

    fn scripted() -> Self {
        Self::scripted_on(&MemoryStore::default())
    }

    fn scripted_on(store: &MemoryStore) -> Self {
        let model = silent_model();
        Self::with(store, Some(&model), |app| {
            app.init_resource::<AnswerInPlace>()
                .add_systems(AgentPass, hold_or_answer.in_set(Stage::Gate));
        })
    }

    fn until(&mut self, done: impl Fn(&World) -> bool) {
        run_until(&mut self.app, &self.wakes, done);
    }

    fn commit_user(&mut self, text: &str) {
        let added = commit_message(self.app.world_mut(), self.parent, Message::user(text));
        assert!(added.is_ok(), "{added:?}");
    }

    fn quit(&mut self) {
        self.app.world_mut().write_message(AppExit::Success);
        self.app.update();
    }

    /// [`Self::scripted`] with a started parent turn and peer tasks `names`.
    fn with_tasks<const N: usize>(names: [&str; N]) -> (Self, [Entity; N]) {
        let mut session = Self::scripted();
        session.start_parent_turn();
        let tasks = names.map(|name| session.task(name));
        session.advance();
        (session, tasks)
    }

    fn start_parent_turn(&mut self) {
        let parent = self.parent;
        self.app
            .world_mut()
            .trigger(Deliver::new(parent, "go", DeliveryMode::Steer));
        self.advance();
        assert!(self.app.world().get::<ActiveTurn>(parent).is_some());
    }

    fn wait(&mut self, from: Entity, to: Entity) -> Entity {
        self.wait_id(from, to, "wait")
    }

    fn wait_id(&mut self, from: Entity, to: Entity, id: &str) -> Entity {
        let args = json!({"agent": self.short(to)});
        let world = self.app.world_mut();
        let turn = world.get::<ActiveTurn>(from).map(ActiveTurn::turn);
        let wait = start_call(world, from, (WAIT, id), args).unwrap_or(Entity::PLACEHOLDER);
        world
            .entity_mut(wait)
            .insert(CallOf(turn.unwrap_or(Entity::PLACEHOLDER)));
        self.passes(|world| world.get::<Awaits>(wait).is_some());
        assert!(self.app.world().get::<Awaits>(wait).is_some());
        wait
    }

    /// Captures the rendered tool output when `call` gets its [`Outcome`].
    fn watch_outcome(&mut self, call: Entity) -> Arc<Mutex<Option<String>>> {
        let captured = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&captured);
        self.app.world_mut().entity_mut(call).observe(
            move |added: On<Add<Outcome>>, results: Query<&Outcome>| {
                if let Ok(outcome) = results.get(added.entity)
                    && let Ok(mut guard) = slot.lock()
                {
                    *guard = Some(outcome.tool_result().output().render());
                }
            },
        );
        captured
    }

    fn wait_outcome(&mut self, from: Entity, to: Entity) -> (Entity, Arc<Mutex<Option<String>>>) {
        let wait = self.wait(from, to);
        let output = self.watch_outcome(wait);
        (wait, output)
    }

    fn msg(&mut self, from: Entity, to: Entity, id: &str, text: &str) -> String {
        let args = json!({"agent": self.short(to), "text": text});
        self.call(from, MESSAGE, id, args)
    }

    fn awaiting_len(&self, agent: Entity) -> usize {
        self.app
            .world()
            .get::<Awaiting>(agent)
            .map_or(0, |a| a.0.len())
    }

    fn spawn_helper_once(&mut self, name: &str, brief: &str) -> Entity {
        let job = SpawnSubagent::helper(name).brief(brief).once();
        let request = self
            .app
            .world_mut()
            .spawn((job, ForAgent(self.parent)))
            .id();
        self.passes(|world| world.get::<Settled>(request).is_some());
        self.app
            .world()
            .get::<SpawnedAgent>(request)
            .map_or(Entity::PLACEHOLDER, |a| a.0)
    }

    fn answer(&mut self, agent: Entity) {
        self.app.world_mut().resource_mut::<AnswerInPlace>().0 = Some(agent);
        self.release::<TurnCall>(agent);
        self.advance();
    }

    fn advance(&mut self) {
        for _ in 0..3 {
            self.app.update();
        }
    }

    fn release<C: Component>(&mut self, child: Entity) {
        let world = self.app.world_mut();

        let holds: Vec<Entity> = world
            .query::<(Entity, &HoldOf)>()
            .iter(world)
            .filter(|(_, hold)| {
                world.get::<C>(hold.0).is_some()
                    && world
                        .get::<ForAgent>(hold.0)
                        .is_some_and(|of| of.0 == child)
            })
            .map(|(hold, _)| hold)
            .collect();
        for hold in holds {
            world.despawn(hold);
        }
    }

    /// The messages delivered to `to`, as (request, mode, text).
    fn to(&self, to: Entity) -> Vec<(&str, DeliveryMode, &str)> {
        let delivered = self.app.world().resource::<Delivered>().0.iter();
        let delivered = delivered.filter(|(entity, ..)| *entity == to);
        delivered
            .map(|(_, request, mode, text, _)| (request.as_str(), *mode, text.as_str()))
            .collect()
    }

    /// Who wrote each message delivered to `to`.
    fn authors(&self, to: Entity) -> Vec<&Author> {
        let delivered = self.app.world().resource::<Delivered>().0.iter();
        let delivered = delivered.filter(|(entity, ..)| *entity == to);
        delivered.map(|(.., author)| author).collect()
    }
}

#[test]
fn peers_agree_and_each_reports_as_it_is_done() {
    let parent = Model::from_stream_turns([reply("Noted."), reply("Settled.")]);
    let mut session = Session::on_model(&parent);
    let section = PromptSection::new(PromptSection::ORDER_PROJECT, "project", "One-word names.");
    session.app.world_mut().spawn(section);
    let (a, b) = (session.task("Propose"), session.task("Critique"));
    // The proposer asks, ends a turn while the critic owes it the answer,
    // and answers once that came; the critic waits for the proposal.
    let ask = json!({ "agent": session.short(b), "text": "How about Lumen?" });
    let proposer = Model::from_stream_turns([
        calls("m1", MESSAGE, ask),
        reply("Waiting for the critic."),
        reply("We agreed on Lumen."),
    ]);
    let wait = json!({ "agent": session.short(a) });
    let critic = Model::from_stream_turns([calls("w1", WAIT, wait), reply("Lumen is good.")]);
    session.answer_by(a, &proposer);
    session.answer_by(b, &critic);
    let parent_agent = session.parent;
    session.until(|world| {
        let finished =
            |agent| matches!(world.get::<Lifecycle>(agent), Some(Lifecycle::Finished(_)));
        let idle = world.get::<ActiveTurn>(parent_agent).is_none();
        finished(a) && finished(b) && idle && parent.request_count() > 0
    });

    // Each request got one report, as soon as it was done: the critic's
    // first.
    let reports = session.to(session.parent);
    let expected = [
        ("Critique", DeliveryMode::Steer, "Lumen is good."),
        ("Propose", DeliveryMode::Steer, "We agreed on Lumen."),
    ];
    assert_eq!(reports, expected);
    let finished = |agent| session.app.world().get::<Lifecycle>(agent).cloned();
    let answer = |text: &str| Some(Lifecycle::Finished(ReportBody::Reply(text.to_owned())));
    assert_eq!(finished(a), answer("We agreed on Lumen."));
    assert_eq!(finished(b), answer("Lumen is good."));
    // The proposer's brief named its peer, and the project's section was in
    // its prompt; the parent read the reports headed by who sent them.
    let asked = format!("{:?}", proposer.requests().first());
    assert!(asked.contains(&session.short(b)), "{asked}");
    assert!(asked.contains("One-word names."), "{asked}");
    // Its role is a section of its own, not its saved system prompt.
    assert!(asked.contains("<peer_role>"), "{asked}");
    // Its brief is headed by the parent alone, not by its own task's title.
    let from = format!("Output of agent {}, not", session.short(session.parent));
    assert!(asked.contains(&from), "{asked}");
    let prompts = |agent| {
        session
            .app
            .world()
            .get::<SystemPrompt>(agent)
            .map(|p| p.0.clone())
    };
    assert_eq!(prompts(a), prompts(session.parent));
    let read = format!("{:?}", parent.requests());
    let header = format!("Output of agent {} \\\"Critique\\\"", session.short(b));
    assert!(read.contains(&header), "{read}");
    assert!(!read.contains("Waiting for the critic."), "{read}");

    // A peer started later has the others in its brief, and they learn of
    // it by a note.
    let c = session.task("Judge");
    session.app.update();
    let judge = session.short(c);
    let plugin = AuthorKind::Plugin(ORIGIN.to_owned());
    for peer in [a, b] {
        let note = session.to(peer).last().copied();
        let told =
            |(_, mode, text): (_, _, &str)| mode == DeliveryMode::Inform && text.contains(&judge);
        assert!(note.is_some_and(told), "{note:?}");
        let author = session.authors(peer).last().map(|author| &author.kind);
        assert_eq!(author, Some(&plugin));
    }
    let brief = session.to(c).first().map(|(.., text)| text.to_string());
    let brief = brief.unwrap_or_default();
    let names = brief.contains(&session.short(a)) && brief.contains(&session.short(b));
    assert!(names, "{brief}");
    // The brief is headed by the parent alone; the task's title is the
    // subagent's own.
    let author = session.authors(c).first().map(|author| author.label());
    assert_eq!(
        author,
        Some(format!("agent {}", session.short(session.parent)))
    );
    let title = session
        .app
        .world()
        .get::<AgentTitle>(c)
        .map(|title| title.0.as_str());
    assert_eq!(title, Some("Judge"));
}

/// The open calls of `slow`, a tool that answers only when a test does.
#[derive(Resource, Default)]
struct SlowCalls(Vec<Entity>);

/// Keeps a `slow` call open, for the test to answer.
fn slow(called: On<ToolCalled<LookArgs>>, mut open: ResMut<SlowCalls>) {
    open.0.push(called.call);
}

#[test]
fn a_subagents_question_is_a_message_and_only_its_final_answer_reports() {
    let mut session = Session::silent();
    let args = json!({ "description": "Fix", "prompt": "Fix the bug." });
    session.call(session.parent, TASK, "t1", args);
    let child = session.last_child(session.parent);
    let (parent_id, child_id) = (session.short(session.parent), session.short(child));
    // The subagent asks the parent which file, waits for the answer, and
    // reports once it is done.
    let ask = json!({ "agent": parent_id, "text": "Which file?" });
    let child_model = Model::from_stream_turns([
        calls("c1", MESSAGE, ask),
        calls("c2", WAIT, json!({ "agent": parent_id })),
        reply("Fixed src/lib.rs."),
    ]);
    let answer = json!({ "agent": child_id, "text": "Use src/lib.rs." });
    let parent_model = Model::from_stream_turns([
        calls("p1", MESSAGE, answer),
        reply("Told it."),
        reply("Thanks."),
    ]);
    session.answer_by(session.parent, &parent_model);
    session.answer_by(child, &child_model);
    let parent = session.parent;
    session.until(|world| {
        let finished = matches!(world.get::<Lifecycle>(child), Some(Lifecycle::Finished(_)));
        let idle = world.get::<ActiveTurn>(parent).is_none();
        finished && idle && parent_model.request_count() >= 2
    });

    // The question woke the parent as a message on no request; the final
    // answer is the one report, on the parent's last request, which is
    // known by its asker and where its reply asked for it (`<asker>:m1/0`),
    // not by the provider's call id (`p1`), which a later reply may use again.
    let to_parent = session.to(session.parent);
    let parent_id = session.app.world().get::<AgentId>(session.parent).cloned();
    let parent_place = format!("{}:m1/0", parent_id.unwrap_or_default().0);
    let expected = [
        ("", DeliveryMode::Steer, "Which file?"),
        (
            parent_place.as_str(),
            DeliveryMode::Steer,
            "Fixed src/lib.rs.",
        ),
    ];
    assert_eq!(to_parent, expected);
    let read = format!("{:?}", child_model.requests().last());
    assert!(read.contains("Use src/lib.rs."), "{read}");
    assert!(read.contains("not your report"), "{read}");
}

#[test]
fn a_correction_reaches_a_working_subagent_with_its_next_model_call() {
    let parent = Model::from_stream_turns([reply("Noted.")]);
    let mut session = Session::with(&MemoryStore::default(), Some(&parent), |app| {
        app.init_resource::<SlowCalls>()
            .add_open_tool("slow", "Slow.", read_only(), slow);
    });
    let args = json!({ "description": "Build", "prompt": "Build it with plan A." });
    session.call(session.parent, TASK, "t1", args);
    let child = session.last_child(session.parent);
    let child_model = Model::from_stream_turns([
        calls("s1", "slow", json!({})),
        reply("Built with plan B."),
        reply("Built again."),
    ]);
    session.answer_by(child, &child_model);
    session.until(|world| !world.resource::<SlowCalls>().0.is_empty());
    let said = session.msg(session.parent, child, "m1", "Use plan B.");
    assert!(said.contains("with its next step"), "{said}");
    let open = session.app.world().resource::<SlowCalls>().0.clone();
    for call in open {
        let done = Outcome::answered(ToolResult::success("done".into()));
        session.app.world_mut().entity_mut(call).insert(done);
    }
    session.until(|_| parent.request_count() > 0);

    // The model call after the slow one read the correction, and the
    // subagent's answer reported on both requests at once.
    let read = format!("{:?}", child_model.requests().get(1));
    assert!(read.contains("Use plan B."), "{read}");
    assert_eq!(child_model.request_count(), 2);
    let reports = session.to(session.parent);
    assert_eq!(reports, [("m1", DeliveryMode::Steer, "Built with plan B.")]);
}

#[test]
fn waking_a_direct_wait_does_not_license_a_cycle_through_another_peer() {
    let mut session = Session::held();
    let (a, b, c) = (session.task("a"), session.task("b"), session.task("c"));
    for (from, to, id) in [(a, b, "ab"), (b, c, "bc")] {
        assert!(session.msg(from, to, id, "Research.").contains("Sent"));
    }
    session.app.update();
    session.wait(a, c);
    let answer = session.msg(c, a, "ca", "Question.");
    assert!(answer.contains("waiting for your report"), "{answer}");
}

#[test]
fn ambiguous_short_ids_cannot_address_a_child() {
    let mut session = Session::silent();
    for suffix in ["a", "b"] {
        let request = SpawnSubagent {
            id: Some(AgentId(format!("12345678-{suffix}"))),
            ..SpawnSubagent::task(suffix, "Review.")
        };
        session
            .app
            .world_mut()
            .spawn((request, ForAgent(session.parent)));
    }
    session.passes(|_| false);
    assert_eq!(session.children(session.parent).len(), 2);
    let ask = |id| json!({"agent": id, "text": "Correction."});
    let refused = session.call(session.parent, MESSAGE, "m", ask("12345678"));
    assert!(
        refused.contains("ambiguous") && refused.contains("12345678-b"),
        "{refused}"
    );
    let sent = session.call(session.parent, MESSAGE, "n", ask("12345678-b"));
    assert!(sent.contains("Sent"), "{sent}");
}

#[test]
fn requests_that_would_deadlock_are_refused_and_a_restart_answers_open_ones_as_interrupted() {
    let store = MemoryStore::default();
    // Its turns are never read: every model call is held, and the session
    // stops before any is sent.
    let mut session = Session::held_on(&store);
    session.commit_user("Find a name.");
    let (a, b, c) = (session.task("ta"), session.task("tb"), session.task("tc"));
    // `a` waits on `c` through `b`, so `c` can neither ask nor wait for it;
    // the parent is idle, so nothing would come from it.
    let ask = |agent| json!({ "agent": session.short(agent), "text": "Hi." });
    let wait = |agent| json!({ "agent": session.short(agent) });
    // A refused message to a guessed name sends nothing and closes nothing.
    let guess = json!({ "agent": "critic", "text": "Hi." });
    let calls = [
        (a, MESSAGE, guess, "not an agent you can reach"),
        (a, MESSAGE, ask(b), "in the background"),
        (b, MESSAGE, ask(c), "in the background"),
        (c, MESSAGE, ask(a), "waiting for your report"),
        (c, WAIT, wait(a), "waiting for you"),
        (a, WAIT, wait(session.parent), "is idle"),
    ];
    for (at, (from, tool, args, meant)) in calls.into_iter().enumerate() {
        let said = session.call(from, tool, &format!("m{at}"), args);
        assert!(said.contains(meant), "{said}");
    }
    session.app.update();
    drop(session);

    // Each report is a note that starts no turn of the parent, which gets
    // a model only now and calls it for nothing.
    let mut session = Session::new(&store, None);
    let unused = silent_model();
    session.answer_by(session.parent, &unused);
    for _ in 0..5 {
        session.app.update();
    }
    let reports = session.to(session.parent);
    let interrupted = reports.iter().filter(|(_, mode, text)| {
        *mode == DeliveryMode::Inform && text.starts_with("Stopped: the session restarted")
    });
    let mut requests: Vec<&str> = interrupted.map(|(request, ..)| *request).collect();
    requests.sort_unstable();
    assert_eq!(requests, ["ta", "tb", "tc"], "{reports:?}");
    assert_eq!(unused.request_count(), 0);
    // The restored subagents have their roles again.
    let world = session.app.world();
    let spawned = world.get::<Spawned>(session.parent);
    let children: Vec<Entity> = spawned
        .map(|spawned| spawned.iter().collect())
        .unwrap_or_default();
    let sections = |child| {
        world
            .get::<AgentSections>(child)
            .map_or(0, |of| of.iter().count())
    };
    let roles: Vec<usize> = children.into_iter().map(sections).collect();
    assert_eq!(roles, [2, 2, 2]);
}

#[test]
fn stopping_an_idle_parent_stops_its_subagents_and_their_reports_start_nothing() {
    // The subagents' model calls are held, so they work until stopped; the
    // parent's model is never asked.
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut session = Session::on_model(&model);
    session.hold();
    let (a, b) = (session.task("ta"), session.task("tb"));
    let working = |world: &World| {
        [a, b]
            .iter()
            .all(|&child| world.get::<ActiveTurn>(child).is_some())
    };
    session.until(working);
    let parent = session.parent;
    assert!(
        session.app.world().get::<ActiveTurn>(parent).is_none(),
        "idle"
    );
    session.app.world_mut().trigger(StopTurn::new(parent));
    session.advance();
    let world = session.app.world();
    for child in [a, b] {
        assert!(world.get::<ActiveTurn>(child).is_none(), "stopped");
        let finished = world.get::<Lifecycle>(child);
        let stopped = matches!(finished, Some(Lifecycle::Finished(ReportBody::StopNote(text)))
            if text.starts_with("Stopped: the user stopped the subagent before it answered. \
                                 It may have partly run"));
        assert!(stopped, "{finished:?}");
    }
    // Each report is a note from the plugin, and the parent stays idle.
    let reports = session.to(parent);
    let modes: Vec<(&str, DeliveryMode)> = reports
        .iter()
        .map(|(request, mode, _)| (*request, *mode))
        .collect();
    assert_eq!(
        modes,
        [("ta", DeliveryMode::Inform), ("tb", DeliveryMode::Inform)]
    );
    let plugin = AuthorKind::Plugin(ORIGIN.to_owned());
    let authors: Vec<_> = session
        .authors(parent)
        .into_iter()
        .map(|a| &a.kind)
        .collect();
    assert_eq!(authors, [&plugin, &plugin]);
    assert!(
        world.get::<ActiveTurn>(parent).is_none(),
        "no report started it"
    );
    assert_eq!(model.request_count(), 0);
}

#[test]
fn a_plugins_stop_that_reaches_a_subagent_ends_it_early_and_its_report_starts_nothing() {
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut session = Session::on_model(&model);
    session.hold();
    let child = session.task("ta");
    session.until(|world| world.get::<ActiveTurn>(child).is_some());
    // A debate ends, stopping its agent and what works below it.
    let parent = session.parent;
    let stop = StopTurn::plugin(parent, "debate", "the debate stopped");
    session.app.world_mut().trigger(stop);
    session.advance();
    let world = session.app.world();
    let finished = world.get::<Lifecycle>(child);
    let noted = matches!(finished, Some(Lifecycle::Finished(ReportBody::StopNote(_))));
    assert!(noted, "{finished:?}");
    let reports = session.to(parent);
    let modes: Vec<_> = reports
        .iter()
        .map(|(request, mode, _)| (*request, *mode))
        .collect();
    assert_eq!(modes, [("ta", DeliveryMode::Inform)]);
    assert!(
        world.get::<ActiveTurn>(parent).is_none(),
        "no report started it"
    );
    assert_eq!(model.request_count(), 0);
}

/// Agents nest as deep as their models ask: a subagent's subagent's
/// subagent starts, and can start its own.
#[test]
fn a_task_subagents_subagents_subagent_starts() {
    let mut session = Session::held();
    let mut agent = session.parent;
    for depth in 1..=3 {
        let args = json!({ "description": format!("d{depth}"), "prompt": "Go one deeper." });
        let said = session.call(agent, TASK, &format!("t{depth}"), args);
        assert!(said.starts_with("Started subagent"), "{depth}: {said}");
        agent = session.last_child(agent);
    }
    let world = session.app.world();
    let lineage = std::iter::successors(Some(agent), |&agent| {
        world.get::<SpawnedBy>(agent).map(SpawnedBy::parent)
    });
    assert_eq!(lineage.count(), 4, "three below the root");
    let access = world.get::<ToolAccess>(agent);
    assert!(access.is_some_and(|access| access.allows(TASK)));
}

/// A subagent given a model of its own and no effort works at that
/// model's default, and `task`'s answer says so; on its parent's model it
/// works at its parent's, unsaid.
#[test]
fn a_subagent_on_another_model_is_said_to_work_at_its_default_effort() {
    let model = silent_model();
    let builtin = |app: &mut App| {
        app.insert_resource(Models(Connector::new(Catalog::builtin().clone())));
    };
    let mut session = Session::with(&MemoryStore::default(), Some(&model), builtin);
    session.hold();
    let parent = session.parent;
    let world = session.app.world();
    let spec = world.get::<Connection>(parent).map(|it| it.spec.clone());
    let high = spec.and_then(|spec| spec.reasoning.named("high").ok());
    assert!(high.is_some(), "the parent's model takes a high effort");
    let high = ReasoningSetting(high.and_then(|high| high.reasoning));
    (session.app.world_mut().entity_mut(parent)).insert(high);
    let other = json!({
        "description": "elsewhere",
        "prompt": "Look.",
        "model": "openrouter/moonshotai/kimi-k3",
    });
    let said = session.call(parent, TASK, "t1", other);
    assert!(said.ends_with("Its effort is its model's default, as its model differs from yours; give `effort` to choose one."), "{said}");
    let same = json!({ "description": "here", "prompt": "Look." });
    let said = session.call(parent, TASK, "t2", same);
    assert!(
        said.starts_with("Started subagent") && !said.contains("effort"),
        "{said}"
    );
}

#[test]
fn what_a_parent_knows_of_the_environment_goes_to_every_subagent_below_it() {
    let mut session = Session::held();
    let known = "No local toolchain; build on the remote with `koh exec bench -- CMD`.";
    let args = json!({ "description": "ta", "prompt": "Fix it.", "environment": known });
    session.call(session.parent, TASK, "t1", args);
    let child = session.last_child(session.parent);
    // Its own subagent, started without one, gets the same.
    let args = json!({ "description": "tb", "prompt": "Test it." });
    session.call(child, TASK, "t2", args);
    let grandchild = session.last_child(child);
    let world = session.app.world_mut();
    let mut sections = world.query::<(&SectionOf, &PromptSection)>();
    let mut told = |agent: Entity| {
        let of = sections.iter(world).filter(|(of, _)| of.0 == agent);
        let mut known_of = of.filter(|(_, section)| section.tag == "known_environment");
        known_of.any(|(_, section)| section.text.contains(known))
    };
    assert!(told(child) && told(grandchild));
    assert!(!told(session.parent));
}

#[test]
fn task_directory_belongs_to_its_branch_and_cannot_be_replaced_below_it() {
    let model = silent_model();
    let store = MemoryStore::default();
    let services = |app: &mut App| {
        app.add_plugins(rig_harness::services::ServicesPlugin);
    };
    let mut session = Session::with(&store, Some(&model), services);
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let args = |cwd: serde_json::Value| json!({ "description": "review", "prompt": "Review.", "cwd": cwd });
    let answer = session.call(session.parent, TASK, "review", args(json!(dir)));
    let child = session.last_child(session.parent);
    assert!(answer.contains("Started subagent"), "{answer}");
    let refusal = session.call(child, TASK, "replace", args(json!(dir.join("src"))));
    assert!(refusal.contains("inherit"), "{refusal}");
    assert!(session.children(child).is_empty());
    session.call(child, TASK, "nested", args(json!(null)));
    let grandchild = session.last_child(child);
    let sibling = session.task("sibling");
    let world = session.app.world();
    for agent in [child, grandchild] {
        assert_eq!(world.get::<WorkDir>(agent), Some(&WorkDir(dir.clone())));
    }
    for agent in [session.parent, sibling] {
        assert!(world.get::<WorkDir>(agent).is_none());
    }
    for invalid in [
        json!("src"),
        json!(dir.join("Cargo.toml")),
        json!(dir.join("absent")),
    ] {
        let refusal = session.call(session.parent, TASK, "invalid", args(invalid));
        assert!(refusal.contains("cwd"), "{refusal}");
    }
    assert_eq!(session.children(session.parent), [child, sibling]);
    session.hold();
    session.app.update();
    assert!(
        session
            .to(child)
            .iter()
            .any(|(_, _, text)| text.contains(&format!("{dir:?}")))
    );
    drop(session);

    let mut restored = Session::with(&store, None, services);
    let world = restored.app.world_mut();
    let mut dirs = world.query_filtered::<&WorkDir, With<Subtask>>();
    assert_eq!(dirs.iter(world).filter(|cwd| cwd.0 == dir).count(), 2);
}

/// A read-only tool's options.
fn read_only() -> ToolOptions {
    ToolOptions {
        footprint: Some(Touches::Reads(Scope::Anything)),
    }
}

/// Adds the argument `name` to `task`'s parameters, as a plugin's
/// `finish` would.
fn add_task_argument(world: &mut World, name: &str) {
    let mut tools = world.query::<&mut ToolDef>();
    for mut tool in tools.iter_mut(world) {
        let tool = std::sync::Arc::make_mut(&mut tool.0);
        if tool.name.as_str() == TASK
            && let Some(properties) = tool.parameters.get_mut("properties")
            && let Some(properties) = properties.as_object_mut()
        {
            properties.insert(name.to_owned(), json!({ "type": "string" }));
        }
    }
}

#[test]
fn a_subagent_made_in_a_limited_run_keeps_its_parents_own_access() {
    let mut session = Session::silent();
    session
        .app
        .insert_resource(RunTools::new([TASK, MESSAGE, WAIT]));
    let args = json!({ "description": "Look", "prompt": "Look around." });
    let said = session.call(session.parent, TASK, "t1", args);
    assert!(said.starts_with("Started subagent"), "{said}");
    let access = session
        .app
        .world()
        .get::<ToolAccess>(session.last_child(session.parent));
    // A later run without the run's tool limit gives it every tool its
    // parent keeps.
    let kept = access
        .is_some_and(|access| access.keeps("look") && !access.allows("look") && access.keeps(TASK));
    assert!(kept, "{access:?}");
}

/// A session whose `[subagents]` table is `settings`, with a tool `edit`
/// besides `look`.
fn with_defaults(model: &Model<MockScript, MockRuntime>, settings: &str) -> Session {
    let settings = Settings::from_toml(settings);
    Session::with(&MemoryStore::default(), Some(model), |app| {
        app.add_open_tool("edit", "Edit.", ToolOptions::default(), look)
            .insert_resource(settings)
            .insert_resource(Models(Connector::new(Catalog::builtin().clone())));
    })
}

/// What `task`'s parameter `name` says.
fn task_says(session: &mut Session, name: &str) -> String {
    let world = session.app.world_mut();
    let mut defs = world.query::<&ToolDef>();
    let task = defs.iter(world).find(|def| def.0.name.as_str() == TASK);
    let property = task.and_then(|def| def.0.parameters.get("properties")?.get(name));
    let text = property.and_then(|property| property.get("description")?.as_str());
    text.unwrap_or_default().to_owned()
}

#[test]
fn a_task_naming_no_model_or_tools_gets_the_defaults_its_description_names() {
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut session = with_defaults(&model, "[subagents]\ntools = [\"look\"]");
    let tools_said = task_says(&mut session, "tools");
    assert!(
        tools_said.contains("When absent: look ([subagents] tools)"),
        "{tools_said}"
    );
    assert!(task_says(&mut session, "model").ends_with("Yours when absent."));
    let args = json!({ "description": "Look", "prompt": "Look around." });
    let started = session.call(session.parent, TASK, "t1", args);
    assert!(started.starts_with("Started subagent"), "{started}");
    let access = session
        .app
        .world()
        .get::<ToolAccess>(session.last_child(session.parent));
    let only_look = access.is_some_and(|access| access.allows("look") && !access.allows("edit"));
    assert!(only_look, "{access:?}");

    // Another model than the parent's, and a tool the parent lacks: the
    // request has both, and its refusal names where they came from.
    let other = "deepseek/deepseek-v3.2";
    let settings = format!("[subagents]\nmodel = \"{other}\"\ntools = [\"look\"]");
    let mut session = with_defaults(&model, &settings);
    let model_said = task_says(&mut session, "model");
    assert!(
        model_said.contains(&format!("{other} when absent ([subagents] model)")),
        "{model_said}"
    );
    let parent = session.parent;
    if let Some(mut access) = session.app.world_mut().get_mut::<ToolAccess>(parent) {
        *access = access.narrow([TASK, "edit"]);
    }
    let args = json!({ "description": "Look", "prompt": "Look around." });
    let refused = session.call(parent, TASK, "t2", args);
    assert!(
        refused.contains("[subagents] in settings.toml"),
        "{refused}"
    );
    let world = session.app.world_mut();
    let mut requests = world.query::<&SpawnSubagent>();
    let asked: Vec<(Option<String>, Option<Vec<String>>)> = requests
        .iter(world)
        .map(|request| (request.model.clone(), request.tools.clone()))
        .collect();
    assert_eq!(
        asked,
        [(Some(other.to_owned()), Some(vec!["look".to_owned()]))]
    );
}

#[test]
fn a_plugin_shapes_a_tasks_subagent_through_the_stages_and_the_record_shows_it() {
    let mut session = Session::silent();
    // A plugin's own `task` argument, `profile`, reaches the request, and
    // picks its tools and system prompt; the agent spawned gets the
    // profile's prompt section.
    add_task_argument(session.app.world_mut(), "profile");
    let apply = |mut requests: Query<&mut SpawnSubagent, Added<Admitted>>| {
        for mut request in &mut requests {
            if request.extra.get("profile") == Some(&json!("reviewer")) {
                request.tools = Some(vec!["look".to_owned()]);
                request.system_prompt = Some("You review.".to_owned());
            }
        }
    };
    let section = |spawned: Query<&SpawnedAgent, Added<SpawnedAgent>>, mut commands: Commands| {
        for agent in &spawned {
            let order = PromptSection::ORDER_ROLE + 5;
            let section = PromptSection::new(order, "reviewer", "Be terse.");
            commands.spawn((section, SectionOf(agent.0)));
        }
    };
    session.app.add_systems(
        AgentPass,
        (apply.in_set(Stage::Prepare), section.in_set(Stage::Review)),
    );
    let args = json!({ "description": "Review", "prompt": "Review src.", "profile": "reviewer" });
    let said = session.call(session.parent, TASK, "t1", args);
    assert!(said.starts_with("Started subagent"), "{said}");

    let child = session.last_child(session.parent);
    let world = session.app.world();
    let access = world.get::<ToolAccess>(child);
    let only_look =
        access.and_then(ToolAccess::names) == Some(&["look", MESSAGE, WAIT].map(str::to_owned)[..]);
    assert!(
        only_look,
        "its profile's tools, and those that reach agents"
    );
    let prompt = world
        .get::<SystemPrompt>(child)
        .map(|prompt| prompt.0.to_string());
    assert_eq!(prompt.as_deref(), Some("You review."));
    let sections = world
        .get::<AgentSections>(child)
        .map_or(0, |of| of.iter().count());
    assert_eq!(sections, 2, "its role and the profile's");
    // The spawn is an effect of its own, nested under the call, recorded
    // with the request as it started and the agent's id.
    let id = world.get::<AgentId>(child).map(|id| id.0.clone());
    let records = world.resource::<Messages<EffectRecorded>>();
    let spawn = records
        .iter_current_update_messages()
        .find_map(
            |EffectRecorded(record)| match (&record.kind, &record.outcome) {
                (
                    rig_core::effect::EffectKind::Custom { kind, payload },
                    Ok(rig_core::effect::Answered::Custom { payload: answer }),
                ) if &**kind == SUBAGENT => Some((payload.clone(), answer.clone(), record.parent)),
                _ => None,
            },
        );
    let (request, answer, parent) = spawn.unwrap_or_default();
    assert_eq!(request.get("tools"), Some(&json!(["look"])));
    assert_eq!(
        request.get("extra"),
        Some(&json!({ "profile": "reviewer" }))
    );
    let agent = answer.get("agent").and_then(|agent| agent.as_str());
    assert_eq!(agent.map(str::to_owned), id);
    let call = world.get::<EffectParent>(child).map(|parent| parent.0);
    assert!(
        parent.is_some() && call.is_some() && parent != call,
        "{parent:?} {call:?}"
    );
    // The plugin's spawns are marked its own.
    let mine = world.resource::<PluginEntity<SubagentsPlugin>>().entity();
    assert_eq!(world.get::<ProvidedBy>(child).map(|by| by.0), Some(mine));
}

#[test]
fn a_gate_holds_spawns_until_a_slot_frees() {
    /// On a hold of a request until its parent has a slot free.
    #[derive(Component)]
    struct Slot;
    const SLOTS: usize = 2;
    let working = |children: &Query<(&SpawnedBy, &Lifecycle)>, parent: Entity| {
        let working = |(by, step): &(&SpawnedBy, &Lifecycle)| {
            by.parent() == parent && matches!(step, Lifecycle::Working | Lifecycle::WaitingOn(_))
        };
        children.iter().filter(working).count()
    };
    // At most two subagents of an agent work at once: a Gate system holds
    // the others' requests, and a Review system releases one as a slot
    // frees.
    let queue = move |requests: Query<(Entity, &ForAgent), (With<SpawnSubagent>, ReadyToStart)>,
                      children: Query<(&SpawnedBy, &Lifecycle)>,
                      mut commands: Commands| {
        let mut admitted = 0;
        for (request, &ForAgent(parent)) in &requests {
            if working(&children, parent) + admitted < SLOTS {
                admitted += 1;
            } else {
                commands.spawn((Slot, HoldOf(request)));
            }
        }
    };
    let release = move |holds: Query<(Entity, &HoldOf), With<Slot>>,
                        requests: Query<&ForAgent>,
                        children: Query<(&SpawnedBy, &Lifecycle)>,
                        mut commands: Commands| {
        let mut released = 0;
        for (hold, HoldOf(request)) in &holds {
            let Ok(&ForAgent(parent)) = requests.get(*request) else {
                continue;
            };
            if working(&children, parent) + released < SLOTS {
                released += 1;
                commands.entity(hold).despawn();
            }
        }
    };
    let model = Model::from_stream_turns((0..5).map(|_| reply("Done.")));
    let mut session = Session::on_model(&model);
    session.app.add_systems(
        AgentPass,
        (queue.in_set(Stage::Gate), release.in_set(Stage::Review)),
    );
    let mut tasks = Vec::new();
    for at in 0..4 {
        let args = json!({ "description": format!("t{at}"), "prompt": "Count the files." });
        let id = format!("t{at}");
        tasks.extend(start_call(
            session.app.world_mut(),
            session.parent,
            (TASK, &id),
            args,
        ));
    }
    session.app.update();
    let held = |world: &mut World| world.query::<&HoldOf>().iter(world).count();
    let spawned = session.children(session.parent).len();
    assert_eq!((spawned, held(session.app.world_mut())), (2, 2));
    // A call that ends first, as an interrupt ends it, ends its held
    // request and the hold.
    let last = tasks.last().copied().unwrap_or(Entity::PLACEHOLDER);
    let ended = Outcome::answered(Resolution::refused("interrupted"));
    session.app.world_mut().entity_mut(last).insert(ended);
    session.passes(|world| world.get::<Settled>(last).is_some());
    let requests = |world: &mut World| {
        let mut open = world.query_filtered::<(), (With<SpawnSubagent>, Without<Settled>)>();
        open.iter(world).count()
    };
    let world = session.app.world_mut();
    assert_eq!((held(world), requests(world)), (1, 1));

    let most = Cell::new(0);
    let parent = session.parent;
    let finished = |world: &World| {
        let children = world.get::<Spawned>(parent).into_iter();
        let children = children.flat_map(|spawned| spawned.iter());
        let steps: Vec<_> = children
            .map(|child| world.get::<Lifecycle>(child))
            .collect();
        let at_work = steps
            .iter()
            .filter(|step| matches!(step, Some(Lifecycle::Working)));
        most.set(most.get().max(at_work.count()));
        steps
            .iter()
            .filter(|step| matches!(step, Some(Lifecycle::Finished(_))))
            .count()
            == 3
    };
    session.until(finished);
    assert_eq!(session.children(session.parent).len(), 3);
    assert_eq!(most.get(), 2, "never more than two at work");
    let reports = session.to(session.parent);
    let mut requests: Vec<&str> = reports.iter().map(|(request, ..)| *request).collect();
    requests.sort_unstable();
    assert_eq!(requests, ["t0", "t1", "t2"]);
}

#[test]
fn a_helper_works_only_for_its_plugin_and_a_stopped_subagent_reports_why() {
    let parent = Model::from_stream_turns([reply("Noted.")]);
    let mut session = Session::on_model(&parent);
    // A plugin spawns a helper of its own, with its own system prompt.
    let helping = SpawnSubagent::helper("pro")
        .system_prompt("Argue for.")
        .brief("Is Rust good?");
    let request = session
        .app
        .world_mut()
        .spawn((helping, ForAgent(session.parent)))
        .id();
    session.passes(|world| world.get::<Settled>(request).is_some());
    let helper = session
        .app
        .world()
        .get::<SpawnedAgent>(request)
        .map(|a| a.0);
    let helper = helper.unwrap_or(Entity::PLACEHOLDER);
    let world = session.app.world();
    assert_eq!(world.get::<Name>(helper).map(Name::as_str), Some("pro"));
    let prompt = world.get::<SystemPrompt>(helper).map(|p| p.0.to_string());
    assert_eq!(prompt.as_deref(), Some("Argue for."));
    assert!(world.get::<Lifecycle>(helper).is_none());
    // The parent's model cannot reach it.
    let ask = json!({ "agent": session.short(helper), "text": "Hi." });
    let said = session.call(session.parent, MESSAGE, "m1", ask);
    assert!(said.contains("not an agent you can reach"), "{said}");

    // A plugin stops a subagent's second model call, as a budget would, and
    // marks every report it reads.
    let args = json!({ "description": "Count", "prompt": "Count the files." });
    session.call(session.parent, TASK, "t1", args);
    let child = session.last_child(session.parent);
    let budget = move |calls: Query<(Entity, &ForAgent), (With<TurnCall>, ReadyToStart)>,
                       mut seen: Local<HashSet<Entity>>,
                       mut commands: Commands| {
        for (call, &ForAgent(agent)) in &calls {
            if agent == child && seen.insert(call) && seen.len() > 1 {
                commands.trigger(StopTurn::plugin_alone(agent, "budget", "over budget"));
            }
        }
    };
    let mark = |mut reports: Query<&mut Incoming, (With<Report>, Added<Admitted>)>| {
        for mut report in &mut reports {
            report.text_mut().insert_str(0, "[report] ");
        }
    };
    session.app.add_systems(
        AgentPass,
        (budget.in_set(Stage::Gate), mark.in_set(Stage::Prepare)),
    );
    let helper_model = Model::from_stream_turns([reply("Rust is good.")]);
    let child_model = Model::from_stream_turns([vec![
        MockStreamEvent::text("Halfway there."),
        MockStreamEvent::tool_call("l1", "look", json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    session.answer_by(helper, &helper_model);
    session.answer_by(child, &child_model);
    session.until(|world| {
        let helper_idle = world.get::<ActiveTurn>(helper).is_none();
        parent.request_count() > 0 && helper_model.request_count() > 0 && helper_idle
    });

    // Only the subagent reported, with why it stopped and what it had said,
    // which carried the parent on; the helper's answer stayed its own.
    let reports = session.to(session.parent);
    assert_eq!(reports.len(), 1, "{reports:?}");
    let (request, mode, text) = reports.first().copied().unwrap_or_default();
    assert_eq!((request, mode), ("t1", DeliveryMode::Steer));
    assert!(text.starts_with("Stopped: over budget."), "{text}");
    assert!(text.contains("It had said: Halfway there."), "{text}");
    assert_eq!(child_model.request_count(), 1);
    let read = format!("{:?}", parent.requests());
    assert!(read.contains("[report] Stopped: over budget."), "{read}");
}

/// The answers of the turns of helpers, as they ended.
#[derive(Resource, Default)]
struct HelperAnswers(Vec<Option<String>>);

#[test]
fn a_helper_for_one_job_retires_after_its_turn_and_is_not_restored() {
    let store = MemoryStore::default();
    let mut session = Session::silent_on(&store);
    // The plugin reads the answer as the helper's turn ends.
    session.app.init_resource::<HelperAnswers>().add_observer(
        |settled: On<Add<Settled>>,
         turns: Query<(&ForAgent, &TurnOutcome)>,
         helpers: Query<(), With<Helper>>,
         mut answers: ResMut<HelperAnswers>| {
            if let Ok((&ForAgent(agent), outcome)) = turns.get(settled.entity)
                && helpers.contains(agent)
            {
                let answer = match outcome {
                    TurnOutcome::Answered(message) => message.final_answer(),
                    _ => None,
                };
                answers.0.push(answer);
            }
        },
    );
    let helper = session.spawn_helper_once("summarizer", "Sum up the session.");
    let model = Model::from_stream_turns([reply("A short session.")]);
    session.answer_by(helper, &model);
    session.until(|world| world.get_entity(helper).is_err());
    let answers = &session.app.world().resource::<HelperAnswers>().0;
    assert_eq!(answers, &[Some("A short session.".to_owned())]);
    assert!(session.app.world().get_entity(helper).is_err(), "retired");
    session.app.update();
    drop(session);

    let mut session = Session::new(&store, None);
    let world = session.app.world_mut();
    let agents = world
        .query_filtered::<(), With<Agent>>()
        .iter(world)
        .count();
    assert_eq!(agents, 1, "only the parent comes back");
}

/// Forks `agent` at its end; the fork.
fn fork(session: &mut Session, agent: Entity) -> Entity {
    session.app.world_mut().spawn(ForkAgent::new(agent, None));
    session.app.update();
    let world = session.app.world_mut();
    let mut forks = world.query_filtered::<Entity, With<ForkedFrom>>();
    let fork = forks.iter(world).next();
    fork.unwrap_or(Entity::PLACEHOLDER)
}

/// A fork of a working subagent is no subagent and owes no report: the
/// task the subagent was given is reported once, by the subagent.
#[test]
fn a_fork_of_a_working_subagent_never_reports_on_its_task() {
    let parent_model = Model::from_stream_turns([reply("Noted."), reply("Noted.")]);
    let mut session = Session::on_model(&parent_model);
    let args = json!({ "description": "Kid", "prompt": "Reply ORIGINAL." });
    session.call(session.parent, TASK, "t1", args);
    let child = session.last_child(session.parent);
    let child_model = Model::from_stream_turns([reply("ORIGINAL")]);
    session.answer_by(child, &child_model);
    let fork = fork(&mut session, child);
    let world = session.app.world();
    assert!(
        world.get::<Subtask>(fork).is_none(),
        "the fork is no subagent"
    );
    let awaited = world.get::<Awaiting>(session.parent).map(|awaiting| {
        let owing = awaiting.0.iter().map(|request| request.to.clone());
        owing.collect::<Vec<AgentId>>()
    });
    // The child may have reported already; the fork is never waited on.
    let fork_id = world.get::<AgentId>(fork).cloned();
    let owes = awaited.is_some_and(|awaited| fork_id.is_some_and(|id| awaited.contains(&id)));
    assert!(!owes, "the fork owes no report");

    let fork_model = Model::from_stream_turns([reply("FORK")]);
    session.answer_by(fork, &fork_model);
    let deliver = Deliver::new(fork, "Reply FORK now.", DeliveryMode::Queue);
    session.app.world_mut().trigger(deliver);
    let parent = session.parent;
    session.until(|world| {
        let finished = matches!(world.get::<Lifecycle>(child), Some(Lifecycle::Finished(_)));
        let idle = |agent| world.get::<ActiveTurn>(agent).is_none();
        finished && idle(fork) && idle(parent) && fork_model.request_count() > 0
    });
    session.app.update();
    let reports = session.to(session.parent);
    assert_eq!(reports, [("t1", DeliveryMode::Steer, "ORIGINAL")]);
}

/// A fork of a helper for one job goes on after its turn.
#[test]
fn a_fork_of_a_helper_for_one_job_is_not_retired() {
    let mut session = Session::silent();
    let helper = session.spawn_helper_once("summarizer", "Sum up the session.");
    let fork = fork(&mut session, helper);
    let model = Model::from_stream_turns([reply("Mine.")]);
    session.answer_by(fork, &model);
    let deliver = Deliver::new(fork, "Go on.", DeliveryMode::Queue);
    session.app.world_mut().trigger(deliver);
    session.until(|world| model.request_count() > 0 && world.get::<ActiveTurn>(fork).is_none());
    session.app.update();
    assert!(session.app.world().get_entity(fork).is_ok(), "not retired");
}

#[test]
fn a_quit_stops_every_subagent_and_each_report_reaches_the_parent_once_across_resumes() {
    let store = MemoryStore::default();
    let mut session = Session::held_on(&store);
    session.commit_user("Find a name.");
    let (a, b) = (session.task("ta"), session.task("tb"));
    let world = session.app.world();
    let ids = [a, b].map(|agent| world.get::<AgentId>(agent).cloned().unwrap_or_default());
    // `a` asks `b` and waits on it, so `b` owes `a` a report as the app
    // quits.
    let said = session.msg(a, b, "m1", "Hi.");
    assert!(said.contains("in the background"), "{said}");
    let wait = json!({ "agent": session.short(b) });
    start_call(session.app.world_mut(), a, (WAIT, "w1"), wait);
    session.app.update();
    session.quit();
    drop(session);
    // A restart that ends before its agent loop ran keeps report and debt.
    drop(Session::with(&store, None, |app| {
        app.configure_sets(Update, AgentLoop.run_if(|| false));
    }));

    // Each stopped as the user's stop would: a note to the parent, kept
    // for the restart, whatever order the exit stopped them in.
    let mut session = Session::new(&store, None);
    let reports = session.to(session.parent);
    let stopped = reports.iter().filter(|(_, mode, text)| {
        *mode == DeliveryMode::Inform && text.starts_with("Stopped: the run ended")
    });
    let mut requests: Vec<&str> = stopped.map(|(request, ..)| *request).collect();
    requests.sort_unstable();
    assert_eq!(requests, ["ta", "tb"], "{reports:?}");

    // Each reached the parent once, and no later resume sends it again.
    for resume in 0..2 {
        session.app.update();
        let world = session.app.world_mut();
        let parent = session.parent;
        let held = [(&ids[0], "ta"), (&ids[1], "tb")]
            .map(|(from, request)| reports_held(world, parent, from, request));
        assert_eq!(held, [1, 1], "resume {resume}");
        session.app.world_mut().write_message(AppExit::Success);
        session.app.update();
        drop(session);
        session = Session::new(&store, None);
    }
}

/// A session store that fails the appends to one log that hold a text,
/// once told the log: refused whole, or torn, its last line cut short.
#[derive(Clone)]
struct Failing {
    store: MemoryStore,
    log: Arc<Mutex<String>>,
    text: &'static str,
    torn: bool,
}

impl Failing {
    /// Whether an append of `bytes` to the log `name` fails.
    fn fails(&self, name: &str, bytes: &[u8]) -> bool {
        let text = self.text.as_bytes();
        let held = bytes.windows(text.len()).any(|part| part == text);
        held && self.log.lock().is_ok_and(|log| *log == name)
    }
}

impl Files for Failing {
    fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.store.write_file(name, bytes)
    }
    fn append_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.store.append_file(name, bytes)
    }
    fn read_file(&self, name: &str) -> io::Result<Vec<u8>> {
        self.store.read_file(name)
    }
    fn remove_file(&self, name: &str) -> io::Result<()> {
        self.store.remove_file(name)
    }
    fn files(&self) -> io::Result<Vec<String>> {
        self.store.files()
    }
}

impl Store for Failing {
    fn logs(&self) -> io::Result<Vec<String>> {
        self.store.logs()
    }
    fn read_log(&self, name: &str) -> io::Result<Vec<u8>> {
        self.store.read_log(name)
    }
    fn append_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        if !self.fails(name, bytes) {
            return self.store.append_log(name, len, bytes);
        }
        if self.torn {
            let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
            let last = body
                .iter()
                .rposition(|&byte| byte == b'\n')
                .map_or(0, |at| at + 1);
            let cut = last + (bytes.len() - last) / 2;
            self.store
                .append_log(name, len, bytes.get(..cut).unwrap_or_default())?;
        }
        Err(io::Error::other("disk full").into())
    }
    fn sync(&self) -> io::Result<()> {
        self.store.sync()
    }
    fn replace_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.store.replace_log(name, len, bytes)
    }
    fn destroy(&self) -> io::Result<()> {
        self.store.destroy()
    }
}

/// The agent whose model calls [`hold_unreleased`] lets through.
#[derive(Resource, Default)]
struct Released(Option<Entity>);

/// Holds every model call of a turn but those of the agent [`Released`]
/// names.
fn hold_unreleased(
    calls: Query<(Entity, &ForAgent), (ReadyToStart, With<TurnCall>)>,
    released: Res<Released>,
    mut commands: Commands,
) {
    for (call, &ForAgent(agent)) in &calls {
        if released.0 != Some(agent) {
            commands.spawn(HoldOf(call));
        }
    }
}

/// How many times `agent` holds the report of `from` on `request`: in its
/// conversation, or as a message it has not been given yet.
fn reports_held(world: &mut World, agent: Entity, from: &AgentId, request: &str) -> usize {
    let reports = |author: &Author| {
        author.from.as_deref() == Some(from.0.as_str())
            && author
                .request
                .as_ref()
                .is_some_and(|asked| asked.0 == request)
    };
    let conversation = world.get::<Conversation>(agent);
    let entries = conversation.map_or(0, |conversation| {
        let authors = conversation.entries().filter_map(|entry| entry.author);
        authors.filter(|author| reports(author)).count()
    });
    let mut messages = world.query_filtered::<(&Incoming, &ForAgent), Without<Outcome>>();
    let waiting = messages
        .iter(world)
        .filter(|(message, at)| at.0 == agent && reports(&message.author))
        .count();
    entries + waiting
}

/// How many turns began that no restart brought back.
#[derive(Resource, Default)]
struct Begun(usize);

fn count_begun(app: &mut App) {
    app.init_resource::<Begun>().add_observer(
        |added: On<Add<TurnOf>>, turns: Query<(), Without<Restored>>, mut begun: ResMut<Begun>| {
            begun.0 += usize::from(turns.contains(added.entity));
        },
    );
}

/// Has `conversation` hold a call that goes on in the background, of which nobody knows
/// more once the session is gone.
fn leave_a_call(conversation: &mut Conversation) {
    use rig_core::conversation::{CallRef, Entry};
    use rig_core::message::{AssistantMessage, ToolCall, ToolFunction, ToolName};
    use rig_core::tool::{ToolContext, ToolResult};
    use rig_ecs::turn::InBackground;
    let name = ToolName::new("look").unwrap_or_else(|_| std::process::abort());
    let call = ToolCall::from_wire("left", ToolFunction::new(name, json!({})));
    let asks = AssistantMessage::new(vec![AssistantContent::ToolCall(call.clone())]);
    let reply = conversation.push(Message::Assistant(asks));
    let receipt = call.answer(&ToolResult::success("It goes on.".into()));
    let mut facts = ToolContext::new();
    let at = CallRef { reply, index: 0 };
    assert!(facts.insert_result(InBackground(at)).is_ok());
    let facts = [(call.id, facts.into_result_context().with_at(at))];
    let results = Entry::new(Message::tool_results(vec![receipt]));
    conversation.push(results.with_facts(facts.into_iter().collect()));
}

/// Also if it is told after the restore of a call that is gone: that asks nothing of it,
/// and its answer stands.
#[test]
fn a_report_the_parents_log_failed_to_keep_reaches_it_once_after_the_restore() {
    for (torn, leaves) in [(false, false), (true, false), (false, true)] {
        let store = MemoryStore::default();
        let failing = Failing {
            store: store.clone(),
            log: Arc::default(),
            text: "Fixed src/lib.rs.",
            torn,
        };
        let model = Model::from_stream_turns([reply("Fixed src/lib.rs.")]);
        let mut session = Session::with(&store, Some(&model), |app| {
            app.insert_resource(SessionStore::new(failing.clone()))
                .init_resource::<Released>()
                .add_systems(AgentPass, hold_unreleased.in_set(Stage::Gate));
        });
        let parent_id = session.app.world().get::<AgentId>(session.parent).cloned();
        if let (Ok(mut log), Some(id)) = (failing.log.lock(), parent_id) {
            *log = id.0;
        }
        let args = json!({ "description": "Fix", "prompt": "Fix the bug." });
        session.call(session.parent, TASK, "t1", args);
        let child = session.last_child(session.parent);
        let child_id = session.app.world().get::<AgentId>(child).cloned();
        session.app.update();
        if leaves && let Some(mut log) = session.app.world_mut().get_mut::<Conversation>(child) {
            leave_a_call(&mut log);
        }
        // The subagent answers; its log keeps the answer, and the parent's
        // append with the report fails.
        session.app.world_mut().resource_mut::<Released>().0 = Some(child);
        session.release::<TurnCall>(child);
        session.until(|world| world.resource::<SessionLog>().failure().is_some());
        drop(session);

        let mut session = Session::with(&store, None, count_begun);
        for _ in 0..3 {
            session.app.update();
        }
        let from = child_id.unwrap_or_default();
        let held = reports_held(session.app.world_mut(), session.parent, &from, "t1");
        assert_eq!(held, 1, "torn: {torn}");
        let (parent, world) = (session.parent, session.app.world_mut());
        let mut said = format!(
            "{:?}",
            world.get::<Conversation>(parent).map(|it| it.messages())
        );
        let mut waiting = world.query_filtered::<(&Incoming, &ForAgent), Without<Outcome>>();
        let waiting = waiting.iter(world).filter(|(_, of)| of.0 == parent);
        said.extend(waiting.map(|(message, _)| message.joined_text()));
        let answers =
            said.contains("Fixed src/lib.rs.") && !said.contains("before the subagent answered");
        assert!(answers, "leaves: {leaves}: {said}");
        // A restart begins no turn, not even for a report it makes anew.
        let begun = session.app.world().resource::<Begun>().0;
        assert_eq!(begun, 0, "torn: {torn}");
        assert_eq!(session.awaiting_len(session.parent), 0, "torn: {torn}");
    }
}

/// An exit stops a subagent its parent and a peer both wait for, and only the
/// parent's log misses the exit: after the restart it reports to the parent
/// alone, and to the peer only on a request the report that one kept does not
/// name.
#[test]
fn a_report_one_of_two_askers_lost_is_sent_to_that_one_again() {
    for asks_again in [false, true] {
        let store = MemoryStore::default();
        let mut session = Session::held_on(&store);
        session.commit_user("Find a name.");
        let (peer, shared) = (session.task("tb"), session.task("tc"));
        assert!(session.msg(peer, shared, "bc", "Check.").contains("Sent"));
        session.app.update();
        let ids = [session.parent, peer, shared]
            .map(|agent| session.app.world().get::<AgentId>(agent).cloned());
        let [parent_id, peer_id, shared_id] = ids.map(Option::unwrap_or_default);
        if asks_again {
            let to = shared_id.clone();
            let ask = move |mut open: Query<&mut Awaiting>| {
                if let Ok(mut open) = open.get_mut(peer) {
                    let id = RequestId("bc2".to_owned());
                    open.0.push(Request { id, to: to.clone() });
                }
            };
            let ask = ask.run_if(on_message::<AppExit>);
            session
                .app
                .add_systems(Last, ask.after(rig_ecs::StopTurnsOnExit));
        }
        let log = |name: &AgentId| store.read_log(&name.0).unwrap_or_default();
        let before = log(&parent_id);
        session.quit();
        drop(session);
        let cut = store.replace_log(&parent_id.0, log(&parent_id).len() as u64, &before);
        assert!(cut.is_ok());

        let mut session = Session::with(&store, None, count_begun);
        session.advance();
        let parent = session.parent;
        let world = session.app.world_mut();
        let mut agents = world.query::<(Entity, &AgentId)>();
        let peer = agents.iter(world).find(|(_, id)| **id == peer_id);
        let peer = peer.map_or(Entity::PLACEHOLDER, |(peer, _)| peer);
        let held = [
            (parent, &peer_id, "tb"),
            (parent, &shared_id, "tc"),
            (peer, &shared_id, "bc"),
            (peer, &shared_id, "bc2"),
        ];
        let held = held.map(|(to, from, request)| reports_held(world, to, from, request));
        assert_eq!(held, [1, 1, 1, usize::from(asks_again)]);
        assert_eq!(world.resource::<Begun>().0, 0, "{asks_again}");
    }
}

/// A message another takes the place of is not one to wait for.
#[test]
fn a_replaced_message_ends_no_wait() {
    let mut session = Session::scripted();
    let [lead, worker] = ["lead", "worker"].map(|name| session.task(name));
    session.advance();
    session.answer(worker);
    let from = session.app.world().get::<AgentId>(worker).cloned();
    let message = Incoming::new("old", DeliveryMode::Steer);
    let message = message.with_author(Author::agent(from.unwrap_or_default().0, None));
    let world = session.app.world_mut();
    let instead = world.spawn_empty().id();
    world.spawn((message, ForAgent(lead), SupersededBy(instead)));
    let args = json!({ "agent": session.short(worker) });
    let said = session.call(lead, WAIT, "w1", args);
    assert!(said.contains("is idle"), "{said}");
}

/// A request an exit catches on its way to an idle subagent is not answered
/// after the restart by what that one said last.
#[test]
fn a_request_caught_by_an_exit_is_reported_as_cut_short() {
    let store = MemoryStore::default();
    let mut session = Session::scripted_on(&store);
    session.commit_user("Find a name.");
    let worker = session.task("tb");
    session.answer(worker);
    let parent = session.parent;
    let world = session.app.world_mut();
    let id = |agent| world.get::<AgentId>(agent).cloned().unwrap_or_default();
    let (asker, to) = (id(parent), id(worker));
    let next = RequestId("next".to_owned());
    let open = Awaiting(vec![Request {
        id: next.clone(),
        to,
    }]);
    world.entity_mut(parent).insert(open);
    let ask = Incoming::new("And another?", DeliveryMode::Steer);
    let ask = ask.with_author(Author::agent(asker.0, Some(next)));
    let send = move |mut commands: Commands| {
        commands.spawn((ask.clone(), ForAgent(worker)));
    };
    let send = send.run_if(on_message::<AppExit>);
    session.app.add_systems(PostUpdate, send);
    session.quit();
    drop(session);

    let session = Session::new(&store, None);
    let reports = session.to(session.parent);
    let next: Vec<_> = reports.iter().filter(|(id, ..)| *id == "next").collect();
    assert!(
        matches!(next.as_slice(), [(_, DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
        "{reports:?}"
    );
}

#[test]
fn a_restored_subagent_turn_a_plugin_stops_reports_as_a_note() {
    let store = MemoryStore::default();
    let mut session = Session::held_on(&store);
    session.commit_user("Find a name.");
    session.task("ta");
    session.app.update();
    drop(session);

    // After a crash, a plugin stops the restored turn its own way, such as
    // for a budget: the report is a note all the same, and the parent's
    // model is not called.
    let mut session = Session::with(&store, None, |app| {
        let over_budget = |turns: Query<&TurnOf, (With<Restored>, Without<TurnOutcome>)>,
                           mut commands: Commands| {
            for &TurnOf(agent) in &turns {
                commands.trigger(StopTurn::plugin_alone(agent, "budget", "over budget"));
            }
        };
        app.add_systems(AgentPass, over_budget.in_set(Stage::Gate));
    });
    let unused = silent_model();
    session.answer_by(session.parent, &unused);
    for _ in 0..5 {
        session.app.update();
    }
    let reports = session.to(session.parent);
    let noted = reports.iter().any(|(request, mode, text)| {
        *request == "ta" && *mode == DeliveryMode::Inform && text.contains("over budget")
    });
    assert!(noted, "{reports:?}");
    assert_eq!(unused.request_count(), 0);
}

/// The agent whose model calls [`hold_or_answer`] answers in place.
#[derive(Resource, Default)]
struct AnswerInPlace(Option<Entity>);

/// Holds every model call of a turn, but answers those of the agent
/// [`AnswerInPlace`] names with "Waiting.", as a plugin standing in for the
/// model does.
fn hold_or_answer(
    mut calls: Query<(Entity, &ForAgent, &mut Decision), (ReadyToStart, With<TurnCall>)>,
    answer: Res<AnswerInPlace>,
    mut commands: Commands,
) {
    for (call, &ForAgent(agent), mut decision) in &mut calls {
        if answer.0 != Some(agent) {
            commands.spawn(HoldOf(call));
            continue;
        }
        let said = vec![AssistantContent::Text(Text::new("Waiting.".to_owned()))];
        let made = Origin::new("plugin", "test", "answer");
        let reply = CompletionResponse::new(said, Usage::default(), made, json!(null));
        let reply = Resolution(Ok(rig_core::effect::Answered::Completion(reply.into())));
        decision.decide(Decider::plugin("test"), reply);
    }
}

#[test]
fn a_subagent_that_waits_on_a_stopped_one_reports_as_stopped_after_a_quit_or_a_crash() {
    for crash in [false, true] {
        let store = MemoryStore::default();
        let mut session = Session::scripted_on(&store);
        session.commit_user("Find a name.");
        let b = session.task("tb");
        // `a` asks `b`, then its turn ends: it waits on `b`, idle.
        let a = session.task("ta");
        let said = session.msg(a, b, "m1", "Hi.");
        assert!(said.contains("in the background"), "{said}");
        let world = session.app.world_mut();
        world.resource_mut::<AnswerInPlace>().0 = Some(a);
        session.release::<TurnCall>(a);
        session.until(
            |world| matches!(world.get::<Lifecycle>(a), Some(Lifecycle::WaitingOn(on)) if *on == b),
        );
        let waiting = session.app.world().get::<Lifecycle>(a);
        assert!(
            matches!(waiting, Some(Lifecycle::WaitingOn(_))),
            "{waiting:?}"
        );
        if !crash {
            session.app.world_mut().write_message(AppExit::Success);
            session.app.update();
        }
        drop(session);

        // Each owed report comes as a note: `b`'s to `a`, and `a`'s, as
        // stopped with it, to the parent.
        let session = Session::new(&store, None);
        let reports = session.to(session.parent);
        let from_a = reports.iter().any(|(request, mode, text)| {
            *request == "ta" && *mode == DeliveryMode::Inform && text.starts_with("Stopped:")
        });
        assert!(from_a, "crash: {crash} {reports:?}");
    }
}

#[test]
fn a_restored_subagent_whose_work_a_plugin_carries_on_is_not_stopped() {
    for claimed in [false, true] {
        let store = MemoryStore::default();
        let mut session = Session::held_on(&store);
        session.commit_user("Go.");
        let child = session.task("ta");
        session.app.update();
        let named = session.app.world().get::<Name>(child);
        assert_eq!(named.map(Name::as_str), Some("ta"));
        drop(session);
        // A library program reads the subagent's title and finds the main
        // agent by the keys and the order the harness uses.
        assert_eq!(AgentTitle::type_path(), rig_harness::rig_memory::TITLE);
        let saved = rig_harness::rig_memory::Session::read(&store);
        let saved = saved.as_ref().ok();
        let main = saved.and_then(|saved| saved.main_agent());
        assert!(main.is_some_and(|main| main.parent.is_none()));
        let sub = saved.and_then(|saved| saved.agents.iter().find(|agent| agent.parent.is_some()));
        assert_eq!(sub.and_then(|sub| sub.title()).as_deref(), Some("ta"));

        // A plugin that asks the person first lets the restored turns
        // carry on and holds their calls.
        let session = Session::with(&store, None, |app| {
            if claimed {
                let carry_on = |turns: Query<Entity, (With<Restored>, Without<CarryOn>)>,
                                mut commands: Commands| {
                    for turn in &turns {
                        commands.entity(turn).insert(CarryOn);
                    }
                };
                app.add_systems(AgentPass, (carry_on, hold_turn_calls).in_set(Stage::Gate));
            }
        });
        let reports = session.to(session.parent);
        let interrupted = reports.iter().any(|(request, _, text)| {
            *request == "ta" && text.starts_with("Stopped: the session restarted")
        });
        assert_eq!(interrupted, !claimed, "{reports:?}");
    }
}

/// `/reload now` exits in the middle of the parent's and the subagent's
/// turns: both go on after it, once.
#[test]
fn a_subagent_carries_on_after_a_reload_that_did_not_wait() {
    let store = MemoryStore::default();
    let with_reload = |app: &mut App| {
        app.add_plugins(crate::reload::ReloadPlugin)
            .add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    };
    let model = silent_model();
    let mut session = Session::with(&store, Some(&model), with_reload);
    session.commit_user("Go.");
    let child = session.task("ta");
    session.until(|world| world.get::<ActiveTurn>(child).is_some());
    let world = session.app.world_mut();
    world.resource_mut::<crate::reload::now::Now>().0 = true;
    world.insert_resource(crate::reload::ReloadStatus::Ready);
    world.insert_resource(ExitReason::Reload);
    session.quit();
    drop(session);

    for carried in [true, false] {
        let mut session = Session::with(&store, None, with_reload);
        session.passes(|_| false);
        let reports = session.to(session.parent);
        let stopped = reports
            .iter()
            .any(|(request, _, text)| *request == "ta" && text.starts_with("Stopped:"));
        assert_eq!(stopped, !carried, "{reports:?}");
        let child = session.last_child(session.parent);
        let works = session.app.world().get::<ActiveTurn>(child).is_some();
        assert_eq!(works, carried);
        // Saved, then dropped as a crash does: the next start stops it.
        session.app.update();
    }
}

/// A peer whose parent has neither `message` nor `wait` gets neither, and
/// is not told to use them, also once its session is resumed, when its
/// saved access comes after its other components.
#[test]
fn a_peer_without_the_tools_to_reach_its_peers_is_not_told_to() {
    let store = MemoryStore::default();
    let parent = Model::from_stream_turns([reply("Noted.")]);
    let mut session = Session::new(&store, Some(&parent));
    let restricted = ToolAccess::only([TASK, "look"]);
    session
        .app
        .world_mut()
        .entity_mut(session.parent)
        .insert(restricted);
    let child = session.task("Propose");
    let told = |session: &mut Session, child: Entity| {
        let world = session.app.world_mut();
        let access = world.get::<ToolAccess>(child).and_then(ToolAccess::names);
        let lacks = access.is_some_and(|names| !names.iter().any(|n| n == MESSAGE || n == WAIT));
        let mut roles = world.query::<(&Name, &SectionOf)>();
        let role =
            (roles.iter(world)).any(|(name, of)| of.0 == child && name.as_str() == "peer_role");
        (lacks, role)
    };
    assert_eq!(told(&mut session, child), (true, false));
    session.app.update();
    drop(session);
    let mut session = Session::new(&store, None);
    session.passes(|_| false);
    let child = session.last_child(session.parent);
    assert_eq!(told(&mut session, child), (true, false));
}

/// A peer told about its peers is told no more once its parent loses
/// `message` and `wait`, as the kernel keeps it within its parent.
#[test]
fn a_peer_whose_parent_loses_the_tools_to_reach_peers_is_told_no_more() {
    let parent = Model::from_stream_turns([reply("Noted.")]);
    let mut session = Session::on_model(&parent);
    let child = session.task("Propose");
    let role = |session: &mut Session| {
        let world = session.app.world_mut();
        let mut roles = world.query::<(&Name, &SectionOf)>();
        (roles.iter(world)).any(|(name, of)| of.0 == child && name.as_str() == "peer_role")
    };
    assert!(role(&mut session));
    let narrowed = ToolAccess::only([TASK, "look"]);
    session
        .app
        .world_mut()
        .entity_mut(session.parent)
        .insert(narrowed);
    session.passes(|_| false);
    assert!(!role(&mut session));
}

/// `Peers` and an access inserted together give one peer role, which a
/// narrower access then takes away whole.
#[test]
fn peers_and_an_access_set_together_give_one_role_that_narrowing_removes() {
    let parent = Model::from_stream_turns([reply("Noted.")]);
    let mut session = Session::on_model(&parent);
    let args = json!({ "description": "Lone", "prompt": "Work alone." });
    session.call(session.parent, TASK, "lone", args);
    let child = session.last_child(session.parent);
    let roles = |session: &mut Session| {
        let world = session.app.world_mut();
        let mut roles = world.query::<(&Name, &SectionOf)>();
        let roles = roles.iter(world);
        roles
            .filter(|(name, of)| of.0 == child && name.as_str() == "peer_role")
            .count()
    };
    let reaching = ToolAccess::only(["look", MESSAGE, WAIT]);
    session
        .app
        .world_mut()
        .entity_mut(child)
        .insert((Peers, reaching));
    assert_eq!(roles(&mut session), 1);
    let narrowed = ToolAccess::only(["look"]);
    session.app.world_mut().entity_mut(child).insert(narrowed);
    assert_eq!(roles(&mut session), 0);
}

/// A peer's question is a request named by its asker and the place its
/// reply asked from: the same place in another agent's conversation is
/// another request, so one agent's question can't settle what another
/// waits for after a restore.
#[test]
fn a_peers_request_is_named_by_its_asker() {
    let parent = Model::from_stream_turns([reply("Noted."), reply("Noted.")]);
    let mut session = Session::on_model(&parent);
    let (a, b) = (session.task("Ask"), session.task("Answer"));
    let ask = json!({ "agent": session.short(b), "text": "Which name?" });
    let asker = Model::from_stream_turns([
        calls("q1", MESSAGE, ask),
        reply("Asked."),
        reply("Answered."),
    ]);
    let answerer = Model::from_stream_turns([reply("Lumen."), reply("Done.")]);
    session.answer_by(a, &asker);
    session.answer_by(b, &answerer);
    session.until(|world| {
        let delivered = &world.resource::<Delivered>().0;
        delivered
            .iter()
            .any(|(to, .., text, _)| *to == b && text == "Which name?")
    });
    let asked = session
        .to(b)
        .into_iter()
        .find(|(.., text)| *text == "Which name?");
    let request = asked
        .map(|(request, ..)| request.to_owned())
        .unwrap_or_default();
    let id = session.app.world().get::<AgentId>(a).map(|id| id.0.clone());
    assert!(
        id.is_some_and(|id| request.starts_with(&format!("{id}:m"))),
        "{request}"
    );
}

/// The plugin inserts the [`Subagents`](rig_ecs::spawn::Subagents) marker,
/// with which code mode offers its agent functions.
#[test]
fn the_plugin_marks_that_agents_have_subagents() {
    let session = Session::new(&MemoryStore::default(), None);
    assert!(
        session
            .app
            .world()
            .contains_resource::<rig_ecs::spawn::Subagents>()
    );
}

/// Each `StopReached`: the agent, why, and whether its turn was still on.
#[derive(Resource, Default)]
struct StopsReached(Vec<(Entity, StopCause, bool)>);

/// A plugin that stops its helpers once a stop reaches their agent, as one
/// that runs a debate does. The user's stop reaches the helpers by itself, so
/// each is stopped twice at once: it ends once, as the user's, keeping what
/// streamed once. A stop of the agent's turn alone reaches none of them.
#[test]
fn a_users_stop_ends_each_helper_once_though_their_plugin_stops_them_too() {
    let mut session = Session::held();
    let parent = session.parent;
    let helpers = ["pro", "con"].map(|name| {
        let helping = SpawnSubagent::helper(name).brief("Tabs or spaces?");
        let world = session.app.world_mut();
        let request = world.spawn((helping, ForAgent(parent))).id();
        session.passes(|world| world.get::<Settled>(request).is_some());
        let helper = session.app.world().get::<SpawnedAgent>(request);
        helper.map_or(Entity::PLACEHOLDER, |helper| helper.0)
    });
    let running = |world: &World| {
        let on = helpers.map(|helper| world.get::<ActiveTurn>(helper).is_some());
        on.into_iter().filter(|on| *on).count()
    };
    session.until(|world| running(world) == 2);
    session
        .app
        .init_resource::<StopsReached>()
        .add_observer(move |reached: On<StopReached>, mut commands: Commands| {
            if reached.event_target() == parent {
                for helper in helpers {
                    commands.trigger(StopTurn::plugin(helper, "debate", "the debate stopped"));
                }
            }
        })
        .add_observer(
            |reached: On<StopReached>,
             turns: Query<(), With<ActiveTurn>>,
             mut stops: ResMut<StopsReached>| {
                let agent = reached.event_target();
                let on = turns.contains(agent);
                stops.0.push((agent, reached.cause().clone(), on));
            },
        );

    let alone = StopTurn::plugin_alone(parent, "compaction", "compacted");
    session.app.world_mut().trigger(alone);
    session.advance();
    assert_eq!(running(session.app.world()), 2);

    let world = session.app.world_mut();
    let mut streaming = world.query_filtered::<&mut Partial, With<TurnCall>>();
    for mut partial in streaming.iter_mut(world) {
        partial.text = "half".to_owned();
    }
    world.trigger(StopTurn::new(parent));
    session.advance();
    let world = session.app.world();
    assert_eq!(running(world), 0);
    let stops = &world.resource::<StopsReached>().0;
    assert!(stops.iter().all(|(_, _, on)| !on), "{stops:?}");
    for helper in helpers {
        let conversation = world.get::<Conversation>(helper);
        let messages = conversation.map(|it| it.messages()).unwrap_or_default();
        let aborted = messages.iter().filter(|message| {
            matches!(&***message, Message::Assistant(reply)
                if matches!(reply.stop, Some(message::StopReason::Aborted(_))))
        });
        assert_eq!(aborted.count(), 1, "what streamed is kept once");
        let halted = conversation.and_then(|it| it.halted());
        assert_eq!(halted, Some(Halt::Stopped));
        let first = stops.iter().find(|(agent, ..)| *agent == helper);
        assert_eq!(first.map(|(_, cause, _)| cause), Some(&StopCause::User));
    }
}

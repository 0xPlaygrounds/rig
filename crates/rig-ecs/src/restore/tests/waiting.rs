//! What waits for its agent when the app crashes or quits, and what a
//! restart makes of it. A crash is the app dropped after a whole frame.

use std::collections::HashSet;

use super::*;
use crate::agent::ActiveTurn;
use crate::fork::{AgentForked, ForkAgent};
use crate::inbox::Attachment;
use crate::session_log::Retire;
use crate::spawn::spawn_root;
use crate::stage::{Admitted, IncomingMessages};
use crate::test_support::find_agent;

/// What the gate does with a message whose text holds the given one; it
/// lets any other through.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Rule {
    /// Holds it until [`release`].
    Hold(&'static str),
    Refuse(&'static str),
}

/// A message as the gate was offered it, once however often it looked.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Offered {
    text: String,
    author: Author,
    mode: DeliveryMode,
    to: Option<AgentId>,
}

/// An ordinary gate for messages.
#[derive(Resource)]
struct Gate {
    rules: Vec<Rule>,
    offered: Vec<Offered>,
    known: HashSet<Entity>,
}

fn judge(
    mut messages: Query<
        (Entity, &Incoming, &ForAgent, &mut Decision),
        (IncomingMessages, ReadyToStart),
    >,
    ids: Query<&AgentId>,
    mut gate: ResMut<Gate>,
    mut commands: Commands,
) {
    for (message, incoming, &ForAgent(agent), mut decision) in &mut messages {
        if !gate.known.insert(message) {
            continue;
        }
        let text = incoming.joined_text();
        for rule in gate.rules.clone() {
            match rule {
                Rule::Hold(what) if text.contains(what) => {
                    commands.spawn(HoldOf(message));
                }
                Rule::Refuse(what) if text.contains(what) => {
                    decision.decide(Decider::plugin("gate"), Outcome::custom("refused"));
                }
                _ => {}
            }
        }
        gate.offered.push(Offered {
            text,
            author: incoming.author.clone(),
            mode: incoming.mode,
            to: ids.get(agent).ok().cloned(),
        });
    }
}

/// Adds the gate and keeps what is handed back to the input.
pub(super) fn gate(app: &mut App, rules: &[Rule]) {
    app.insert_resource(Gate {
        rules: rules.to_vec(),
        offered: Vec::new(),
        known: HashSet::new(),
    })
    .init_resource::<RecalledTexts>()
    .add_systems(AgentPass, judge.in_set(Stage::Gate))
    .add_systems(
        Last,
        |mut read: MessageReader<Recalled>, mut texts: ResMut<RecalledTexts>| {
            texts.0.extend(read.read().map(|it| it.text.clone()));
        },
    );
}

/// The session in `store` on `model` behind a gate with `rules`, which
/// carries on every turn a crash cut.
fn start(store: &MemoryStore, model: &Model<MockScript, MockRuntime>, rules: &[Rule]) -> App {
    start_with(store, model, rules, |_| {})
}

/// [`start`] with what `configure` adds.
fn start_with(
    store: &MemoryStore,
    model: &Model<MockScript, MockRuntime>,
    rules: &[Rule],
    configure: impl FnOnce(&mut App),
) -> App {
    tools_app(store, model, |app| {
        configure(app);
        let carry_on = |turns: Query<Entity, (With<Restored>, With<TurnOf>)>,
                        mut commands: Commands| {
            for turn in &turns {
                commands.entity(turn).insert(CarryOn);
            }
        };
        gate(app, rules);
        app.add_systems(AgentPass, carry_on.in_set(Stage::Gate));
    })
}

/// Enough frames for anything that is going to happen by itself.
fn settle(app: &mut App) {
    for _ in 0..20 {
        app.update();
        #[cfg(not(target_family = "wasm"))]
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn quit(mut app: App) {
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

fn watch() -> Author {
    Author::plugin("watch")
}

/// Sends `text` to `agent` and ends the frame.
fn send(
    app: &mut App,
    agent: Entity,
    (text, mode): (&str, DeliveryMode),
    author: Author,
) -> Entity {
    let message = Incoming::new(text, mode).with_author(author);
    let sent = app.world_mut().spawn((message, ForAgent(agent))).id();
    app.update();
    sent
}

/// Lets every held message go.
fn release(app: &mut App) {
    let mut holds = app.world_mut().query_filtered::<Entity, With<HoldOf>>();
    let holds: Vec<Entity> = holds.iter(app.world()).collect();
    assert!(!holds.is_empty(), "something is held");
    for hold in holds {
        app.world_mut().despawn(hold);
    }
    app.update();
}

/// Runs until `model` was asked `count` times and no turn runs, then a while
/// longer, and asserts that it was not asked again.
#[track_caller]
fn answered(app: &mut App, model: &Model<MockScript, MockRuntime>, count: usize) {
    let quiet = |world: &World| {
        let mut entities = world.iter_entities();
        model.request_count() >= count && !entities.any(|it| it.contains::<ActiveTurn>())
    };
    assert!(run_until(app, quiet), "{} requests", model.request_count());
    settle(app);
    assert_eq!(model.request_count(), count);
}

/// Leaves `agent` in a turn whose request, asked with `text`, stays open.
fn stall(app: &mut App, agent: Entity, text: &str) {
    if let Some(mut connection) = app.world_mut().get_mut::<Connection>(agent) {
        connection.handler = stalling_stream_handler("stalled", Vec::new());
    }
    send(app, agent, (text, DeliveryMode::Steer), Author::user());
    settle(app);
    assert!(app.world().get::<ActiveTurn>(agent).is_some());
}

/// The texts the gate was offered that hold `what`.
pub(super) fn offered(app: &App, what: &str) -> Vec<Offered> {
    let offered = &app.world().resource::<Gate>().offered;
    let found = offered.iter().filter(|it| it.text.contains(what));
    found.cloned().collect()
}

fn recalled(app: &App) -> &[String] {
    &app.world().resource::<RecalledTexts>().0
}

/// How often the entries of `agent` hold `text`.
fn entries(app: &App, agent: Entity, text: &str) -> usize {
    let conversation = app.world().get::<Conversation>(agent);
    let messages = conversation.map(|conversation| conversation.messages().to_vec());
    let messages = serde_json::to_string(&messages).unwrap_or_default();
    messages.matches(text).count()
}

/// What request `at` of `model` said.
fn sent(model: &Model<MockScript, MockRuntime>, at: usize) -> String {
    let requests = model.requests();
    let history = requests.get(at).map(|request| &request.chat_history);
    serde_json::to_string(&history).unwrap_or_default()
}

fn answers(count: usize) -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns((0..count).map(|_| done_turn()))
}

fn id_of(app: &App, agent: Entity) -> Option<AgentId> {
    app.world().get::<AgentId>(agent).cloned()
}

fn say_pair(app: &mut App, agent: Entity, asked: &str) {
    say(app, agent, Message::user(asked));
    say(app, agent, Message::assistant("Yes."));
    app.update();
}

/// Reopens the session and asserts that nothing is left of it to do: no
/// message is offered or handed back and no model is asked.
#[track_caller]
fn assert_quiet(store: &MemoryStore, about: &str) {
    let model = answers(1);
    let mut app = start(store, &model, &[]);
    settle(&mut app);
    assert!(offered(&app, about).is_empty());
    assert!(recalled(&app).is_empty());
    assert_eq!(model.request_count(), 0);
}

/// A: the user's held message is back in the input, never sent, whether its
/// agent is idle or its turn goes on.
#[test]
fn a_held_draft_comes_back_to_the_input_after_a_crash() {
    for busy in [false, true] {
        let store = MemoryStore::default();
        let mut app = start(&store, &answers(0), &[Rule::Hold("first-A")]);
        let agent = need!(first_agent(&mut app));
        if busy {
            stall(&mut app, agent, "begin-A");
        }
        let mut draft = Incoming::new("first-A", DeliveryMode::Steer);
        draft.parts.push(MessagePart::Text("second-A".to_owned()));
        app.world_mut().spawn((draft, ForAgent(agent)));
        settle(&mut app);
        drop(app);

        let model = answers(1);
        let mut app = start(&store, &model, &[]);
        let agent = need!(first_agent(&mut app));
        answered(&mut app, &model, usize::from(busy));
        assert_eq!(recalled(&app), ["first-A\nsecond-A"], "busy: {busy}");
        for text in ["first-A", "second-A"] {
            assert_eq!(entries(&app, agent, text), 0);
            assert!(!sent(&model, 0).contains(text));
        }
        assert_eq!(sent(&model, 0).contains("begin-A"), busy);
        drop(app);
        assert_quiet(&store, "first-A");
    }
}

/// B: a question no one answered is asked once in each run until it is.
#[test]
fn a_message_waiting_for_an_approval_waits_for_it_again_after_each_crash() {
    let store = MemoryStore::default();
    let hold = [Rule::Hold("approve-B")];
    let mut app = start(&store, &answers(0), &hold);
    let agent = need!(first_agent(&mut app));
    let message = ("approve-B", DeliveryMode::AfterCalls);
    send(&mut app, agent, message, watch());
    settle(&mut app);
    let asked = offered(&app, "approve-B");
    assert_eq!(asked.len(), 1);
    drop(app);

    let model = answers(1);
    for run in 0..2 {
        let mut app = start(&store, &model, &hold);
        let agent = need!(first_agent(&mut app));
        settle(&mut app);
        assert_eq!(offered(&app, "approve-B"), asked, "run {run}");
        assert_eq!(entries(&app, agent, "approve-B"), 0);
        assert_eq!((model.request_count(), recalled(&app).len()), (0, 0));
        if run == 1 {
            release(&mut app);
            answered(&mut app, &model, 1);
            assert_eq!(entries(&app, agent, "approve-B"), 1);
            let conversation = need!(app.world().get::<Conversation>(agent));
            let by_watch = conversation.entries().filter_map(|entry| entry.author);
            assert_eq!(by_watch.filter(|author| **author == watch()).count(), 1);
            assert_eq!(sent(&model, 0).matches("approve-B").count(), 1);
        }
    }
    assert_quiet(&store, "approve-B");
}

/// C: quitting lets nothing through a gate.
#[test]
fn a_clean_exit_lets_no_held_message_past_the_gate() {
    let store = MemoryStore::default();
    let hold = [Rule::Hold("draft-C"), Rule::Hold("deny-C")];
    let mut app = start(&store, &answers(0), &hold);
    let agent = need!(first_agent(&mut app));
    let steer = DeliveryMode::Steer;
    send(&mut app, agent, ("draft-C", steer), Author::user());
    send(&mut app, agent, ("deny-C", steer), watch());
    settle(&mut app);
    quit(app);

    let model = answers(1);
    let mut app = start(&store, &model, &[Rule::Refuse("deny-C")]);
    let agent = need!(first_agent(&mut app));
    settle(&mut app);
    assert_eq!(recalled(&app), ["draft-C"]);
    assert_eq!(offered(&app, "deny-C").len(), 1);
    assert_eq!(model.request_count(), 0);
    send(&mut app, agent, ("probe-C", steer), Author::user());
    answered(&mut app, &model, 1);
    for text in ["draft-C", "deny-C"] {
        assert_eq!(entries(&app, agent, text), 0, "{text}");
        assert!(!sent(&model, 0).contains(text), "{text}");
    }
    assert!(sent(&model, 0).contains("probe-C"));
    assert_eq!(offered(&app, "deny-C").len(), 1);
    drop(app);
    assert_quiet(&store, "-C");
}

/// D: a held message comes back as it was last edited, mode and files too.
#[test]
fn a_held_message_comes_back_as_it_was_last_edited() {
    let store = MemoryStore::default();
    let mut app = start(&store, &answers(0), &[Rule::Hold("initial-D")]);
    let agent = need!(first_agent(&mut app));
    let initial = ("initial-D", DeliveryMode::Steer);
    let message = send(&mut app, agent, initial, watch());
    settle(&mut app);
    {
        let mut held = need!(app.world_mut().get_mut::<Incoming>(message));
        held.mode = DeliveryMode::Inform;
        held.parts = vec![
            MessagePart::Text("revision-D".to_owned()),
            MessagePart::Attachment(Attachment {
                label: "notes".to_owned(),
                content: UserContent::text("body-D"),
            }),
        ];
    }
    app.update();
    app.update();
    drop(app);

    let model = answers(1);
    let mut app = start(&store, &model, &[]);
    let agent = need!(first_agent(&mut app));
    settle(&mut app);
    let back = Offered {
        text: "revision-D".to_owned(),
        author: watch(),
        mode: DeliveryMode::Inform,
        to: id_of(&app, agent),
    };
    assert_eq!(offered(&app, "-D"), [back]);
    assert_eq!(entries(&app, agent, "revision-D"), 1);
    assert_eq!(model.request_count(), 0);
    let probe = ("probe-D", DeliveryMode::Steer);
    send(&mut app, agent, probe, Author::user());
    answered(&mut app, &model, 1);
    let request = sent(&model, 0);
    for (text, count) in [("revision-D", 1), ("body-D", 1), ("initial-D", 0)] {
        assert_eq!(request.matches(text).count(), count, "{text}: {request}");
    }
    assert!(recalled(&app).is_empty());
}

/// E: a message sent on to another agent while it was held is that one's.
#[test]
fn a_held_message_sent_on_comes_back_to_its_new_agent_only() {
    let store = MemoryStore::default();
    let hold = [Rule::Hold("route-E")];
    let mut app = start(&store, &answers(0), &hold);
    let first = need!(first_agent(&mut app));
    let second = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, first, "history-one");
    say_pair(&mut app, second, "history-two");
    let route = ("route-E", DeliveryMode::AfterCalls);
    let message = send(&mut app, first, route, watch());
    app.world_mut().entity_mut(message).insert(ForAgent(second));
    settle(&mut app);
    let ids = (need!(id_of(&app, first)), need!(id_of(&app, second)));
    drop(app);

    let model = answers(1);
    let mut app = start(&store, &model, &hold);
    let first = need!(find_agent(app.world_mut(), &ids.0));
    let second = need!(find_agent(app.world_mut(), &ids.1));
    settle(&mut app);
    let to: Vec<_> = offered(&app, "route-E")
        .into_iter()
        .map(|it| it.to)
        .collect();
    assert_eq!(to, [Some(ids.1)]);
    let told = |app: &App| [first, second].map(|agent| entries(app, agent, "route-E"));
    assert_eq!(told(&app), [0, 0]);
    assert_eq!(model.request_count(), 0);
    release(&mut app);
    answered(&mut app, &model, 1);
    assert_eq!(told(&app), [0, 1]);
    let request = sent(&model, 0);
    assert_eq!(request.matches("route-E").count(), 1);
    assert!(request.contains("history-two") && !request.contains("history-one"));
    drop(app);
    assert_quiet(&store, "route-E");
}

/// F: of a held message and the one that took its place, the second comes
/// back. No gate holds it now, so it starts no turn by itself.
#[test]
fn a_message_another_took_the_place_of_does_not_come_back() {
    let store = MemoryStore::default();
    let hold = [Rule::Hold("old-F"), Rule::Hold("new-F")];
    let mut app = start(&store, &answers(0), &hold);
    let agent = need!(first_agent(&mut app));
    let steer = DeliveryMode::Steer;
    let old = send(&mut app, agent, ("old-F", steer), watch());
    let new = Incoming::new("new-F", steer).with_author(watch());
    let new = app.world_mut().spawn((new, ForAgent(agent))).id();
    app.world_mut().entity_mut(old).insert(SupersededBy(new));
    settle(&mut app);
    drop(app);

    let model = answers(1);
    let mut app = start(&store, &model, &[]);
    let agent = need!(first_agent(&mut app));
    settle(&mut app);
    let texts: Vec<_> = offered(&app, "-F").into_iter().map(|it| it.text).collect();
    assert_eq!(texts, ["new-F"]);
    let told = ["old-F", "new-F"].map(|text| entries(&app, agent, text));
    assert_eq!(told, [0, 1]);
    assert_eq!((model.request_count(), recalled(&app).len()), (0, 0));
    send(&mut app, agent, ("probe-F", steer), Author::user());
    answered(&mut app, &model, 1);
    assert_sent_in_order(
        &need!(model.requests().first().cloned()),
        &["new-F", "probe-F"],
    );
    assert!(!sent(&model, 0).contains("old-F"));
}

/// J: a fork has the history and not what waits for its source.
#[test]
fn a_fork_does_not_have_the_message_held_for_its_source() {
    let store = MemoryStore::default();
    let mut app = start(&store, &answers(0), &[Rule::Hold("source-only-J")]);
    let source = need!(first_agent(&mut app));
    say_pair(&mut app, source, "shared-J");
    let steer = DeliveryMode::Steer;
    send(&mut app, source, ("source-only-J", steer), watch());
    settle(&mut app);
    let source_id = need!(id_of(&app, source));
    app.init_resource::<Forked>().add_observer(
        |forked: On<AgentForked>, ids: Query<&AgentId>, mut made: ResMut<Forked>| {
            made.0 = ids.get(forked.fork).ok().cloned();
        },
    );
    app.world_mut().spawn(ForkAgent::new(source, None));
    settle(&mut app);
    let fork_id = need!(app.world().resource::<Forked>().0.clone());
    drop(app);

    let model = answers(2);
    let mut app = start(&store, &model, &[]);
    let source = need!(find_agent(app.world_mut(), &source_id));
    let fork = need!(find_agent(app.world_mut(), &fork_id));
    settle(&mut app);
    let to: Vec<_> = offered(&app, "source-only-J")
        .into_iter()
        .map(|it| it.to)
        .collect();
    assert_eq!(to, [Some(source_id)]);
    let told = [source, fork].map(|agent| entries(&app, agent, "source-only-J"));
    assert_eq!(told, [1, 0]);
    assert_eq!(model.request_count(), 0);
    send(&mut app, fork, ("probe-fork-J", steer), Author::user());
    answered(&mut app, &model, 1);
    assert!(sent(&model, 0).contains("shared-J"));
    assert!(!sent(&model, 0).contains("source-only-J"));
    send(&mut app, source, ("probe-source-J", steer), Author::user());
    answered(&mut app, &model, 2);
    let request = need!(model.requests().get(1).cloned());
    let texts = ["shared-J", "source-only-J", "probe-source-J"];
    assert_sent_in_order(&request, &texts);
}

/// The fork a test made.
#[derive(Resource, Default)]
struct Forked(Option<AgentId>);

/// K: what was approved before the crash is not judged again.
#[test]
fn a_message_approved_before_a_crash_is_not_judged_again() {
    let store = MemoryStore::default();
    let mut app = start(&store, &answers(0), &[Rule::Hold("approved-K")]);
    let agent = need!(first_agent(&mut app));
    stall(&mut app, agent, "begin-K");
    let message = ("approved-K", DeliveryMode::AfterCalls);
    send(&mut app, agent, message, watch());
    settle(&mut app);
    release(&mut app);
    settle(&mut app);
    drop(app);

    let model = answers(2);
    let mut app = start(&store, &model, &[Rule::Refuse("approved-K")]);
    answered(&mut app, &model, 2);
    assert!(offered(&app, "approved-K").is_empty());
    assert!(sent(&model, 0).contains("begin-K") && !sent(&model, 0).contains("approved-K"));
    assert_eq!(sent(&model, 1).matches("approved-K").count(), 1);
    assert!(recalled(&app).is_empty());
    drop(app);
    assert_quiet(&store, "approved-K");
}

/// The records of the asides that keep `text` in the logs of `store`: each
/// one's id and kind.
fn copies(store: &MemoryStore, text: &str) -> Vec<(u64, String)> {
    let logs = store.logs().unwrap_or_default();
    let logs = logs.iter().filter_map(|log| store.read_log(log).ok());
    let logs: Vec<u8> = logs.flatten().collect();
    let kept = |line: &str| {
        let line: Value = serde_json::from_str(line).ok()?;
        let kind = line.pointer("/aside/kind")?.as_str()?;
        let ours = kind.starts_with("rig.inbox") && line.to_string().contains(text);
        ours.then(|| Some((line.get("id")?.as_u64()?, kind.to_owned())))?
    };
    let logs = String::from_utf8_lossy(&logs).into_owned();
    logs.lines().filter_map(kept).collect()
}

/// A held message is written once and not in every frame, and the copy a
/// restart found is the one that says it was accepted.
#[test]
fn a_waiting_message_has_one_copy_in_the_log() {
    let store = MemoryStore::default();
    let hold = [Rule::Hold("once")];
    let mut app = start(&store, &answers(0), &hold);
    let agent = need!(first_agent(&mut app));
    stall(&mut app, agent, "begin");
    let message = ("once", DeliveryMode::AfterCalls);
    send(&mut app, agent, message, watch());
    settle(&mut app);
    let held = copies(&store, "once");
    assert_eq!(held.len(), 1, "{held:?}");
    drop(app);

    let mut app = start_with(&store, &answers(0), &hold, |app| {
        app.add_observer(
            |added: On<Insert<Connection>>, mut agents: Query<&mut Connection>| {
                if let Ok(mut connection) = agents.get_mut(added.entity) {
                    connection.handler = stalling_stream_handler("stalled", Vec::new());
                }
            },
        );
    });
    settle(&mut app);
    assert_eq!(copies(&store, "once"), held);
    release(&mut app);
    settle(&mut app);
    let copies = copies(&store, "once");
    let id = held.first().map(|(id, _)| *id).unwrap_or_default();
    let accepted = (id, "rig.inbox".to_owned());
    assert_eq!(copies.get(1..), Some(&[accepted][..]), "{copies:?}");
}

/// Stops the turn of an agent as it accepts the message `once`, in the same
/// pass, and holds what the turn left until [`release`].
fn stop_and_keep(app: &mut App) {
    app.add_observer(
        |started: On<Add<Started>>,
         messages: Query<(&Incoming, &ForAgent)>,
         mut commands: Commands| {
            if let Ok((message, &ForAgent(agent))) = messages.get(started.entity)
                && message.text() == "once"
            {
                commands.trigger(StopTurn::new(agent));
            }
        },
    )
    .add_systems(
        AgentPass,
        (|left: Query<Entity, Added<Unsent>>, mut commands: Commands| {
            for message in &left {
                commands.spawn(HoldOf(message));
            }
        })
        .in_set(Stage::Gate),
    );
}

/// A message is accepted from the moment it is: one whose turn ends in that
/// very frame, and that a plugin keeps until another turn runs, goes into
/// that turn and not back to the input.
#[test]
fn a_message_accepted_as_its_turn_ends_goes_into_the_next_turn() {
    let store = MemoryStore::default();
    let mut app = start(&store, &answers(0), &[Rule::Hold("once")]);
    let agent = need!(first_agent(&mut app));
    stall(&mut app, agent, "begin");
    let queued = ("once", DeliveryMode::Queue);
    let message = send(&mut app, agent, queued, Author::user());
    settle(&mut app);
    stop_and_keep(&mut app);
    release(&mut app);
    let world = app.world();
    assert!(world.get::<ActiveTurn>(agent).is_none(), "it ended");
    assert!(world.get::<Unsent>(message).is_some() && world.get::<Holds>(message).is_some());
    stall(&mut app, agent, "next");
    release(&mut app);
    settle(&mut app);
    assert!(recalled(&app).is_empty(), "{:?}", recalled(&app));
    let world = app.world();
    assert!(world.get::<Unsent>(message).is_none() && world.get::<Outcome>(message).is_none());
    let kinds: Vec<_> = copies(&store, "once").into_iter().map(|it| it.1).collect();
    assert_eq!(kinds, ["rig.inbox.held", "rig.inbox"]);
}

/// What waits for an agent goes with it when it is retired.
#[test]
fn a_message_held_for_a_retired_agent_does_not_come_back() {
    let store = MemoryStore::default();
    let mut app = start(&store, &answers(0), &[Rule::Hold("gone")]);
    let agent = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, agent, "history");
    send(&mut app, agent, ("gone", DeliveryMode::Steer), watch());
    settle(&mut app);
    assert_eq!(copies(&store, "gone").len(), 1);
    app.world_mut().trigger(Retire { entity: agent });
    settle(&mut app);
    drop(app);
    assert_quiet(&store, "gone");
}

/// N: a plugin that keeps what a restart hands back does not let through a
/// message no gate had judged, held once more or not: it goes back all the
/// same.
#[test]
fn a_held_draft_goes_back_also_when_a_plugin_keeps_it() {
    for held in [false, true] {
        let store = MemoryStore::default();
        let mut app = start(&store, &answers(0), &[Rule::Hold("draft-N")]);
        let agent = need!(first_agent(&mut app));
        let steer = DeliveryMode::Steer;
        send(&mut app, agent, ("draft-N", steer), Author::user());
        settle(&mut app);
        drop(app);

        let model = answers(1);
        let mut app = start_with(&store, &model, &[], |app| {
            app.add_systems(AgentPass, keep_unsent.in_set(Stage::Gate));
            if held {
                let hold = |back: Query<Entity, Added<Unsent>>, mut commands: Commands| {
                    for message in &back {
                        commands.spawn(HoldOf(message));
                    }
                };
                app.add_systems(AgentPass, hold.in_set(Stage::Gate));
            }
        });
        let agent = need!(first_agent(&mut app));
        settle(&mut app);
        let back = |held: bool| {
            if held {
                vec![]
            } else {
                vec!["draft-N".to_owned()]
            }
        };
        assert_eq!(recalled(&app), back(held));
        send(&mut app, agent, ("next-N", steer), Author::user());
        answered(&mut app, &model, 1);
        if held {
            release(&mut app);
        }
        settle(&mut app);
        assert_eq!(recalled(&app), back(false), "held: {held}");
        assert_eq!(entries(&app, agent, "draft-N"), 0, "held: {held}");
        assert!(!sent(&model, 0).contains("draft-N"), "held: {held}");
        assert_eq!(model.request_count(), 1);
        drop(app);
        assert_quiet(&store, "draft-N");
    }
}

/// O: a message a restart hands back and a plugin replaces is neither sent
/// nor handed back beside the one in its place.
#[test]
fn a_replaced_message_a_restart_hands_back_is_gone() {
    for (busy, accepted) in [(false, false), (false, true), (true, false), (true, true)] {
        let store = MemoryStore::default();
        let hold = [Rule::Hold("old-O")];
        let rules = if accepted { &[] } else { &hold[..] };
        let mut app = start(&store, &answers(0), rules);
        let agent = need!(first_agent(&mut app));
        stall(&mut app, agent, "begin-O");
        let queue = DeliveryMode::Queue;
        let old = send(&mut app, agent, ("old-O", queue), Author::user());
        settle(&mut app);
        assert_eq!(app.world().get::<Started>(old).is_some(), accepted);
        if busy {
            drop(app);
        } else {
            quit(app);
        }

        let model = answers(4);
        let replace = |back: Query<(Entity, &Incoming, &ForAgent), Added<Admitted>>,
                       mut commands: Commands| {
            for (old, incoming, &ForAgent(agent)) in &back {
                if incoming.text() == "old-O" {
                    let new = Incoming::new("new-O", DeliveryMode::Queue);
                    let new = commands.spawn((new, ForAgent(agent))).id();
                    commands.entity(old).insert(SupersededBy(new));
                }
            }
        };
        let mut app = start_with(&store, &model, &[], |app| {
            app.add_systems(AgentPass, replace.in_set(Stage::Gate));
        });
        let agent = need!(first_agent(&mut app));
        let sent = |world: &World| {
            let log = world
                .get::<Conversation>(agent)
                .map(|it| it.messages().to_vec());
            serde_json::to_string(&log).is_ok_and(|log| log.contains("new-O"))
        };
        let case = format!("busy: {busy}, accepted: {accepted}");
        assert!(run_until(&mut app, sent), "{case}");
        settle(&mut app);
        assert_eq!(entries(&app, agent, "old-O"), 0, "{case}");
        assert_eq!(entries(&app, agent, "new-O"), 1, "{case}");
        assert!(recalled(&app).is_empty(), "{case}: {:?}", recalled(&app));
    }
}

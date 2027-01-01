//! Faults that readers found, each by its smallest case.

use super::ordinary::ended;
use super::*;
use rig_basics::compaction::{Compact, CompactionPlugin};
use rig_harness::rig_core::test_utils::{MockError, MockStreamEvent};

/// A copy of `store`, its log `cut` only as long as that says.
fn copy(store: &MemoryStore, cut: Option<(&str, usize)>) -> MemoryStore {
    let copy = MemoryStore::default();
    for name in store.logs().unwrap_or_default() {
        let bytes = store.read_log(&name).unwrap_or_default();
        let end = cut.filter(|(log, _)| *log == name).map(|(_, end)| end);
        let bytes = bytes.get(..end.unwrap_or(bytes.len())).unwrap_or_default();
        assert!(copy.append_log(&name, 0, bytes).is_ok());
    }
    copy
}

/// Starts the session again where only `known` are paired, and lets it settle.
fn again(store: &MemoryStore, model: &Model<MockScript, MockRuntime>, known: &[&str]) -> Running {
    let mut running = Running::boot_with(app_on(store), model, &Runs::default(), known);
    for _ in 0..10 {
        running.app.update();
    }
    running
}

fn count(rows: &[Row], text: &str) -> usize {
    rows.iter().filter(|row| row.text == text).count()
}

const LAPTOP: &str = "from the laptop";
const TABLET: &str = "from the tablet";

/// A restart puts what waited in the conversation. Wherever the power goes while
/// that is written, each message is there once, and that of a machine which was
/// taken out meanwhile goes to no model.
#[test]
fn a_message_that_moves_is_there_once_wherever_the_log_is_cut() {
    let store = ended();
    let before = copy(&store, None);
    drop(again(&store, &calling("work"), &["laptop", "tablet"]));
    let mut cuts = Vec::new();
    for name in store.logs().unwrap_or_default() {
        let old = before.read_log(&name).map_or(0, |log| log.len());
        let log = store.read_log(&name).unwrap_or_default();
        let ends = log.iter().enumerate().skip(old);
        let ends = ends
            .filter(|(_, byte)| **byte == b'\n')
            .map(|(at, _)| at + 1);
        cuts.extend([old].into_iter().chain(ends).map(|end| (name.clone(), end)));
    }
    assert!(cuts.len() > 3, "{cuts:?}");
    for (name, end) in &cuts {
        for known in [&["laptop", "tablet"][..], &["laptop"]] {
            let cut = copy(&store, Some((name, *end)));
            let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
            let mut running = again(&cut, &model, known);
            let wanted = (1, known.len() - 1);
            let rows = running.rows();
            let there = (count(&rows, LAPTOP), count(&rows, TABLET));
            assert_eq!(there, wanted, "{end} of {name}: {rows:#?}");
            assert_eq!(requests(&model), 0, "{end} of {name}: it began by itself");
            running.take(submit("3", "go on"));
            running.says("here");
            let told = told(&model);
            let there = (told.matches(LAPTOP).count(), told.matches(TABLET).count());
            assert_eq!(there, wanted, "{end} of {name}");
        }
    }
}

/// An agent can have a turn that is about something else, as a compaction is. What
/// waits for its next one is dropped all the same as its machine is taken out.
#[test]
fn a_removal_drops_what_waits_while_another_turn_runs() {
    let store = ended();
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
    let mut running = again(&store, &model, &["laptop", "tablet"]);
    let agent = running.entity();
    let turn = running.app.world_mut().spawn(TurnOf(agent)).id();
    running.app.update();
    assert!(running.app.world().get::<ActiveTurn>(agent).is_some());
    let mut gone = running.client().remove("tablet");
    running.app.update();
    assert_eq!(gone.try_recv(), Ok(()));
    running.app.world_mut().despawn(turn);
    let rows = running.rows();
    assert_eq!(
        (count(&rows, LAPTOP), count(&rows, TABLET)),
        (1, 0),
        "{rows:#?}"
    );
    running.take(submit("3", "go on"));
    running.says("here");
    assert!(!told(&model).contains(TABLET));
}

/// The plugin where a conversation can be compacted.
struct Compacting;

impl Plugin for Compacting {
    fn build(&self, app: &mut App) {
        let known = ["laptop", "tablet"];
        app.add_plugins((NodePlugin::new("node", "session", known), CompactionPlugin));
    }
}

/// The same with a real `/compact` of a long conversation, whose summary the model
/// still writes as the machine is taken out.
#[test]
fn a_removal_drops_what_waits_while_the_conversation_is_compacted() {
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &calling("hang"), &Runs::default());
    running.fill(400);
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for (peer, text) in [("laptop", LAPTOP), ("tablet", TABLET)] {
        let waits = Op::Submit {
            id: "2".into(),
            text: text.into(),
            from: Origin::Person,
            queue: true,
        };
        assert!(matches!(
            running.ask_as(peer, waits),
            Reply::Accepted { .. }
        ));
    }
    drop(running);

    let model: Model<MockScript, MockRuntime> =
        Model::from_stream_turns([reply("here"), reply("here"), reply("here")]);
    let mut running = Running::boot_as(app_on(&store), &model, &Runs::default(), Compacting);
    for _ in 0..10 {
        running.app.update();
    }
    let agent = running.entity();
    let compact = Compact {
        entity: agent,
        focus: String::new(),
    };
    running.app.world_mut().trigger(compact);
    running.app.update();
    let busy = |running: &Running| running.app.world().get::<ActiveTurn>(agent).is_some();
    assert!(busy(&running), "it is not compacted");
    let mut gone = running.client().remove("tablet");
    running.app.update();
    assert_eq!(gone.try_recv(), Ok(()));
    let began = Instant::now();
    while busy(&running) {
        running.app.update();
        assert!(began.elapsed() < Duration::from_secs(20), "it never ends");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(requests(&model) > 0, "no summary was asked for");
    let rows = running.rows();
    assert_eq!(
        (count(&rows, LAPTOP), count(&rows, TABLET)),
        (1, 0),
        "{rows:#?}"
    );
    running.take(submit("3", "go on"));
    running.says("here");
    let last = model.requests().into_iter().next_back();
    let last = serde_json::to_string(&last).unwrap_or_default();
    assert!(last.contains(LAPTOP) && !last.contains(TABLET), "{last}");
}

/// One call of a reply ended, nobody knows how, and the session dies while the
/// next one runs. Neither is said to have not run, or to have failed.
#[test]
fn what_is_known_of_a_call_outlives_a_restart() {
    let store = MemoryStore::default();
    let call = |id: &str, how: &str| MockStreamEvent::tool_call(id, "act", json!({"how": how}));
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([vec![
        call("one", "lose"),
        call("two", "hang"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut running = Running::start(&store, &model, &Runs::default());
    running.take(submit("1", "go"));
    let both = [CallStatus::Uncertain, CallStatus::Running];
    running.until("second call", |rows| statuses(rows) == both);
    drop(running);
    let mut running = again(&store, &calling("work"), &["laptop"]);
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain; 2], "{rows:#?}");
}

/// A tool that only reads has no mark that it began, and may have run.
#[test]
fn a_read_that_was_cut_off_is_uncertain() {
    let store = MemoryStore::default();
    let model: Model<MockScript, MockRuntime> =
        Model::from_stream_turns([calls("one", "look", json!({"how": "hang"}))]);
    let mut running = Running::start(&store, &model, &Runs::default());
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    drop(running);
    let mut running = again(&store, &calling("work"), &["laptop"]);
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain], "{rows:#?}");
}

/// A call that goes on in the background, as the person says something meanwhile.
fn in_background(store: &MemoryStore) -> Running {
    let mut running = Running::start(store, &calling("hang"), &Runs::default());
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    running.take(submit("2", "and this"));
    let rows = running.says("finished");
    assert_eq!(statuses(&rows), [CallStatus::Running], "{rows:#?}");
    running
}

/// The result of a call in the background only says that it goes on. Its row says
/// how it ended, and that nobody knows if the session died first.
#[test]
fn a_call_in_the_background_says_how_it_ended() {
    let store = MemoryStore::default();
    drop(in_background(&store));
    let mut running = again(&store, &calling("work"), &["laptop"]);
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain], "{rows:#?}");

    let store = MemoryStore::default();
    let mut running = in_background(&store);
    let world = running.app.world_mut();
    let mut calls = world.query_filtered::<&mut Decision, With<Hangs>>();
    for mut decision in calls.iter_mut(world) {
        let failed = ToolResult::failed(ToolExecutionError::other("disk full"));
        decision.decide(Decider::plugin("test"), failed);
    }
    running.says("and more");
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Failed], "{rows:#?}");
    drop(running);
    let mut running = again(&store, &calling("work"), &["laptop"]);
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Failed], "{rows:#?}");
}

/// Once a call began, only the tool itself says that it failed.
#[test]
fn a_call_without_an_answer_of_the_tool_is_uncertain() {
    for (how, status) in [
        ("fail", CallStatus::Failed),
        ("serve", CallStatus::Uncertain),
        ("crash", CallStatus::Uncertain),
    ] {
        let (mut running, _) = Running::of(how);
        running.take(submit("1", "go"));
        running.says("finished");
        let rows = running.rows();
        assert_eq!(statuses(&rows), [status], "{how}: {rows:#?}");
    }
}

/// What the local terminal is given back to edit.
#[derive(Resource, Default)]
struct Back(Vec<String>);

/// The model fails for good. What was sent from a page stays where its sender sees
/// it, with what happened, and is not put in the editor of this machine. What was
/// typed here comes back here, as before.
#[test]
fn a_message_from_a_page_stays_with_its_sender_when_the_model_fails() {
    let fails = || {
        vec![MockStreamEvent::Error(MockError::request(
            "this model is gone",
        ))]
    };
    let model: Model<MockScript, MockRuntime> =
        Model::from_stream_turns([fails(), fails(), reply("here")]);
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &model, &Runs::default());
    running.app.init_resource::<Back>().add_systems(
        PostUpdate,
        |mut read: MessageReader<Recalled>, mut back: ResMut<Back>| {
            back.0.extend(read.read().map(|it| it.text.clone()));
        },
    );
    running.take(submit("1", LAPTOP));
    let failed = |rows: &[Row]| {
        let failed = rows
            .iter()
            .filter(|row| row.text.starts_with("The turn failed"));
        failed.count()
    };
    let rows = running.until("failure", |rows| failed(rows) == 1);
    assert_eq!(count(&rows, LAPTOP), 1, "{rows:#?}");
    assert_eq!(
        running.app.world().resource::<Back>().0,
        Vec::<String>::new()
    );

    let agent = running.entity();
    let typed = Deliver::new(agent, "typed here", DeliveryMode::Steer);
    running.app.world_mut().trigger(typed);
    let rows = running.until("second failure", |rows| failed(rows) == 2);
    running.app.update();
    assert_eq!(running.app.world().resource::<Back>().0, ["typed here"]);
    assert_eq!(
        (count(&rows, LAPTOP), count(&rows, "typed here")),
        (1, 0),
        "{rows:#?}"
    );

    // It goes with the next one, unless its machine is taken out.
    drop(running);
    for known in [&["laptop", "tablet"][..], &["tablet"]] {
        let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
        let mut running = again(&copy(&store, None), &model, known);
        let taken = running.ask_as("tablet", submit("2", "go on"));
        assert!(matches!(taken, Reply::Accepted { .. }));
        running.says("here");
        assert_eq!(told(&model).contains(LAPTOP), known.contains(&"laptop"));
    }
}

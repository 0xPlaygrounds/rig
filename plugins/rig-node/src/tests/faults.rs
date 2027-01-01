//! Faults that readers found, each by its smallest case.

use super::ordinary::ended;
use super::*;
use rig_basics::compaction::{Compact, CompactionPlugin, PURPOSE};
use rig_harness::rig_core::test_utils::{MockError, MockStreamEvent};
use rig_harness_test_support::hold_turn_calls;
use std::collections::BTreeSet;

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

/// Every place where a log of `store` can be cut after what `before` has of it: the
/// end of each record.
fn cuts(store: &MemoryStore, before: &MemoryStore) -> Vec<(String, usize)> {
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
    cuts
}

/// A restart puts what waited in the conversation. Wherever the power goes while
/// that is written, each message is there once, and that of a machine which was
/// taken out meanwhile goes to no model.
#[test]
fn a_message_that_moves_is_there_once_wherever_the_log_is_cut() {
    let store = ended();
    let before = copy(&store, None);
    drop(again(&store, &calling("work"), &["laptop", "tablet"]));
    let cuts = cuts(&store, &before);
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

/// The same while a turn takes what waited, which is where it moves from the inbox into
/// the conversation. A second cut, just after the next start, changes nothing.
#[test]
fn a_message_that_a_turn_takes_is_there_once_wherever_the_log_is_cut() {
    let (store, both) = (ended(), ["laptop", "tablet"]);
    let before = copy(&store, None);
    let mut running = again(&store, &calling("work"), &both);
    running.take(submit("3", "go on"));
    running.says("finished");
    drop(running);
    let there = |rows: &[Row]| (count(rows, LAPTOP), count(rows, TABLET));
    let cuts = cuts(&store, &before);
    assert!(cuts.len() > 8, "{cuts:?}");
    for (name, end) in &cuts {
        let cut = copy(&store, Some((name, *end)));
        for time in ["first", "second"] {
            let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
            let mut running = again(&cut, &model, &both);
            let rows = running.rows();
            assert_eq!(there(&rows), (1, 1), "{time} {end} of {name}: {rows:#?}");
        }
        let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
        let mut running = again(&cut, &model, &both);
        running.take(submit("4", "and on"));
        running.says("here");
        let told = told(&model);
        let times = [LAPTOP, TABLET].map(|text| told.matches(text).count());
        assert_eq!(times, [1, 1], "{end} of {name}");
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
    // The machine is taken out as soon as the summary is asked for.
    let (client, gone) = (running.client(), Arc::new(Mutex::new(None)));
    let removed = gone.clone();
    let remove = move |calls: Query<&Effect>, turns: Query<&ActiveTurn>| {
        let asks = |effect: &Effect| effect.purpose.as_deref() == Some(PURPOSE);
        let mut removed = need(removed.lock().ok(), "no place");
        if removed.is_none() && calls.iter().any(asks) {
            assert!(turns.contains(agent), "the agent has no turn for it");
            *removed = Some(client.remove("tablet"));
        }
    };
    running
        .app
        .add_systems(AgentPass, remove.in_set(Stage::Gate));
    let compact = Compact {
        entity: agent,
        focus: String::new(),
    };
    running.app.world_mut().trigger(compact);
    let began = Instant::now();
    let mut confirmed = false;
    while !confirmed || running.app.world().get::<ActiveTurn>(agent).is_some() {
        running.app.update();
        let mut gone = need(gone.lock().ok(), "no place");
        confirmed |= gone.as_mut().is_some_and(|gone| gone.try_recv().is_ok());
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
    assert_eq!(
        holds(&rows, "was cut off"),
        0,
        "the model knows how it ended"
    );
}

/// What the model was told when its call went on was that a message brings the result.
/// None does once the session is gone. So it is told that, once, and it starts nothing.
#[test]
fn the_model_is_told_once_of_a_call_in_the_background_that_is_gone() {
    const GONE: &str = "was cut off as rig ended";
    for stopped in [false, true] {
        let store = MemoryStore::default();
        let mut running = in_background(&store);
        if stopped {
            // And what was typed next has a turn when the session goes.
            let held = hold_turn_calls.in_set(Stage::Gate);
            running.app.add_systems(AgentPass, held);
            running.take(submit("3", "and that"));
        }
        drop(running);
        for _ in 0..3 {
            let model = calling("work");
            let mut running = again(&store, &model, &["laptop"]);
            let rows = running.rows();
            assert_eq!(holds(&rows, GONE), 1, "{rows:#?}");
            let waits = rows.iter().any(|row| row.kind == RowKind::Kept);
            assert!(!waits, "each had its turn: {rows:#?}");
            assert_eq!(count(&rows, "and that"), usize::from(stopped));
            assert_eq!(requests(&model), 0, "it began by itself");
        }
        let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
        let mut running = again(&store, &model, &["laptop"]);
        running.take(submit("4", "go on"));
        running.says("here");
        assert_eq!(told(&model).matches(GONE).count(), 1);
    }
}

/// Once a call began, only the tool itself says that it failed.
#[test]
fn a_call_without_an_answer_of_the_tool_is_uncertain() {
    for (how, status) in [
        ("fail", CallStatus::Failed),
        ("serve", CallStatus::Uncertain),
        ("crash", CallStatus::Uncertain),
        ("exit 0", CallStatus::Done),
        ("exit 1", CallStatus::Failed),
        ("signal", CallStatus::Uncertain),
        ("time", CallStatus::Uncertain),
    ] {
        let (mut running, _) = Running::of(how);
        running.take(submit("1", "go"));
        running.says("finished");
        let rows = running.rows();
        assert_eq!(statuses(&rows), [status], "{how}: {rows:#?}");
    }
}

/// A session that an older Rig saved says less of its calls. What is not known is said to
/// be so: a call that a stop cut off did not fail, and one in the background is not done.
#[test]
fn calls_of_an_older_session_that_nobody_knows_of_are_uncertain() {
    let older = |store: &MemoryStore| {
        let old = MemoryStore::default();
        for name in store.logs().unwrap_or_default() {
            let log = store.read_log(&name).unwrap_or_default();
            let log = String::from_utf8_lossy(&log).replace("\"rig.node.ended\"", "\"other\"");
            let log = log.replace("\"rig.background\"", "\"another\"");
            assert!(old.append_log(&name, 0, log.as_bytes()).is_ok());
        }
        old
    };
    let stopped = MemoryStore::default();
    let mut running = Running::start(&stopped, &calling("hang"), &Runs::default());
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let agent = running.entity();
    running.app.world_mut().trigger(StopTurn::new(agent));
    running.until("stop", |rows| statuses(rows) == [CallStatus::Uncertain]);
    drop(running);
    let detached = MemoryStore::default();
    drop(in_background(&detached));
    for store in [stopped, detached] {
        let mut running = again(&older(&store), &calling("work"), &["laptop"]);
        let rows = running.rows();
        assert_eq!(statuses(&rows), [CallStatus::Uncertain], "{rows:#?}");
    }
}

/// Takes the tablet out once it may, after all that looks for it and in the stage before
/// a turn takes what waits.
fn removes(running: &mut Running, stage: Stage) -> Arc<AtomicBool> {
    let (client, now) = (running.client(), Arc::new(AtomicBool::new(false)));
    let may = now.clone();
    let remove = move |answers: Query<(), (With<TurnCall>, With<Outcome>, Without<Settled>)>| {
        let due = stage == Stage::Gate || !answers.is_empty();
        if due && may.swap(false, Ordering::SeqCst) {
            drop(client.remove("tablet"));
        }
    };
    running.app.add_systems(AgentPass, remove.in_set(stage));
    now
}

#[test]
fn a_removal_is_in_time_until_a_turn_begins_with_the_message() {
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
    let mut running = again(&ended(), &model, &["laptop", "tablet"]);
    let now = removes(&mut running, Stage::Gate);
    let agent = running.entity();
    let typed = Deliver::new(agent, "go on", DeliveryMode::Steer);
    running.app.world_mut().trigger(typed);
    now.store(true, Ordering::SeqCst);
    running.says("here");
    assert!(!now.load(Ordering::SeqCst), "nobody was taken out");
    let told_it = told(&model);
    assert!(
        told_it.contains(LAPTOP) && !told_it.contains(TABLET),
        "{told_it}"
    );
}

#[test]
fn a_removal_is_in_time_until_a_turn_goes_on_with_the_message() {
    let (model, runs) = (calling("hang"), Runs::default());
    let mut running = Running::start(&MemoryStore::default(), &model, &runs);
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
    let now = removes(&mut running, Stage::Review);
    now.store(true, Ordering::SeqCst);
    runs.1.store(true, Ordering::SeqCst);
    running.says("and more");
    assert!(!now.load(Ordering::SeqCst), "nobody was taken out");
    let told_it = told(&model);
    assert!(
        told_it.contains(LAPTOP) && !told_it.contains(TABLET),
        "{told_it}"
    );
}

/// What other agents and plugins sent stays when the model fails, as it is their work
/// that somebody counts on. Only what a person wrote is given back.
#[test]
fn a_report_of_an_agent_stays_when_the_model_fails() {
    let mut running = Running::start(&MemoryStore::default(), &gone_model(1), &Runs::default());
    let agent = running.entity();
    let author = Author::agent("worker", Some(RequestId("r1".to_owned())));
    let report = Incoming::new("a report", DeliveryMode::Steer).with_author(author);
    running.app.world_mut().spawn((report, ForAgent(agent)));
    let rows = running.until("failure", |rows| holds(rows, "The turn failed") == 1);
    let there = (holds(&rows, "a report"), holds(&rows, "Not answered"));
    assert_eq!(there, (1, 0), "{rows:#?}");
}

/// A Rig from before reads what is saved with nothing in it that it does not know of, so
/// it does the right thing when somebody goes back to it.
#[test]
fn the_log_has_nothing_that_an_older_rig_would_pass_over() {
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &gone_model(1), &Runs::default());
    running.take(submit("1", LAPTOP));
    running.until("the note", |rows| holds(rows, "Not answered") == 1);
    running.take(submit("2", "go on"));
    running.says("here");
    drop(running);
    let known = |kind: &str| -> &[&str] {
        match kind {
            "push" => &["entries"],
            "splice" => &["from", "to", "removed", "with"],
            "aside" => &["id", "aside"],
            _ => &[],
        }
    };
    let mut seen = BTreeSet::new();
    for name in store.logs().unwrap_or_default() {
        let log = store.read_log(&name).unwrap_or_default();
        for line in log.split(|byte| *byte == b'\n').filter(|it| !it.is_empty()) {
            let line: serde_json::Value = serde_json::from_slice(line).unwrap_or_default();
            let kind = line.get("type").and_then(|kind| kind.as_str());
            let kind = kind.unwrap_or_default();
            let fields = line.as_object().into_iter().flatten().map(|(name, _)| name);
            let mut fields = fields.map(String::as_str);
            let all = ["seq", "n", "t", "type", "by"];
            if !known(kind).is_empty() {
                seen.insert(kind.to_owned());
                let new = fields.find(|it| !all.contains(it) && !known(kind).contains(it));
                assert_eq!(new, None, "{line}");
            }
        }
    }
    assert_eq!(seen.len(), 3, "{seen:?}");
}

/// What the local terminal is given back to edit.
#[derive(Resource, Default)]
struct Back(Vec<String>);

/// How often a row has `text`, whatever else it says.
fn holds(rows: &[Row], text: &str) -> usize {
    rows.iter().filter(|row| row.text.contains(text)).count()
}

fn gone_model(then: usize) -> Model<MockScript, MockRuntime> {
    let fails = || {
        vec![MockStreamEvent::Error(MockError::request(
            "this model is gone",
        ))]
    };
    let turns = (0..then).map(|_| fails()).chain([reply("here")]);
    Model::from_stream_turns(turns.collect::<Vec<_>>())
}

/// The model fails for good. What was sent from a page is given back where its sender
/// sees it, and not in the editor of this machine. It never goes out again by itself,
/// nor as it is sent again with its id. What was typed here comes back here, as before.
#[test]
fn a_message_from_a_page_is_given_back_to_it_when_the_model_fails() {
    let model = gone_model(2);
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &model, &Runs::default());
    running.app.init_resource::<Back>().add_systems(
        PostUpdate,
        |mut read: MessageReader<Recalled>, mut back: ResMut<Back>| {
            back.0.extend(read.read().map(|it| it.text.clone()));
        },
    );
    running.take(submit("1", LAPTOP));
    let rows = running.until("the note", |rows| holds(rows, "Not answered") == 1);
    let note = rows.iter().find(|row| row.text.contains("Not answered"));
    let note = note.map(|row| (row.kind, row.sent.as_deref(), row.text.contains(LAPTOP)));
    assert_eq!(note, Some((RowKind::Notice, Some("1"), true)), "{rows:#?}");
    assert_eq!(holds(&rows, LAPTOP), 1, "{rows:#?}");
    let back = |running: &Running| running.app.world().resource::<Back>().0.clone();
    assert_eq!(back(&running), Vec::<String>::new());

    let agent = running.entity();
    let typed = Deliver::new(agent, "typed here", DeliveryMode::Steer);
    running.app.world_mut().trigger(typed);
    let rows = running.until("second failure", |rows| holds(rows, "The turn failed") == 1);
    running.app.update();
    assert_eq!(back(&running), ["typed here"]);
    let there = (holds(&rows, LAPTOP), holds(&rows, "typed here"));
    assert_eq!(there, (1, 0), "{rows:#?}");

    running.take(submit("1", LAPTOP));
    for _ in 0..10 {
        running.app.update();
    }
    assert_eq!(requests(&model), 2, "it ran again");
    drop(running);
    for known in [&["laptop", "tablet"][..], &["tablet"]] {
        let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here")]);
        let mut running = again(&copy(&store, None), &model, known);
        let taken = running.ask_as("tablet", submit("2", "go on"));
        assert!(matches!(taken, Reply::Accepted { .. }));
        let rows = running.says("here");
        assert_eq!(holds(&rows, LAPTOP), 1, "{rows:#?}");
        assert!(!told(&model).contains(LAPTOP));
    }
}

/// Wherever the power goes as the model fails, what was sent is there once: as it
/// was, or given back.
#[test]
fn a_message_is_given_back_once_wherever_the_log_is_cut() {
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &gone_model(1), &Runs::default());
    running.take(submit("1", LAPTOP));
    let accepted = copy(&store, None);
    running.until("the note", |rows| holds(rows, "Not answered") == 1);
    drop(running);
    let mut tried = 0;
    for (name, end) in cuts(&store, &MemoryStore::default()) {
        let log = store.read_log(&name).unwrap_or_default();
        let log = String::from_utf8_lossy(log.get(..end).unwrap_or_default());
        if !log.contains(TAKEN) {
            continue;
        }
        tried += 1;
        let confirmed = accepted.read_log(&name).is_ok_and(|log| end >= log.len());
        let model: Model<MockScript, MockRuntime> =
            Model::from_stream_turns([reply("here"), reply("here")]);
        let mut running = again(&copy(&store, Some((&name, end))), &model, &["laptop"]);
        let there = holds(&running.rows(), LAPTOP);
        assert!(there == 1 || there == 0 && !confirmed, "{end}: {there}");
        let asked = running.ask(submit("1", LAPTOP));
        let known = match there {
            1 => matches!(asked, Reply::Accepted { .. }),
            _ => asked == Reply::Rejected(Reject::Uncertain),
        };
        assert!(known, "{end}: {asked:?}");
        for _ in 0..10 {
            running.app.update();
        }
        assert_eq!(holds(&running.rows(), LAPTOP), there, "{end}");
    }
    assert!(tried > 2, "{tried}");
}

#[test]
fn diagnose_the_old_test() {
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
    if !busy(&running) {
        // What is there instead, now and after a while.
        let summary = |running: &mut Running| {
            running
                .rows()
                .iter()
                .filter(|row| row.kind == RowKind::Summary)
                .count()
        };
        let now = (requests(&model), summary(&mut running));
        for _ in 0..200 {
            running.app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
        println!(
            "DIAG not busy: asked and summary at once {now:?}, later {:?}",
            (requests(&model), summary(&mut running))
        );
        return;
    }
    println!("DIAG busy: asked {}", requests(&model));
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

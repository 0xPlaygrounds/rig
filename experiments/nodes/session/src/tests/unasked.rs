//! Tools that run without a question, and sessions that die under them.

use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(serde::Deserialize, schemars::JsonSchema)]
pub(super) struct Args {
    how: String,
}

/// How often the tool ran.
#[derive(Resource, Clone, Default)]
pub(super) struct Runs(Arc<AtomicUsize>);

/// The file a `write` adds to, which outlives the process.
#[derive(Resource)]
pub(super) struct Ledger(pub std::path::PathBuf);

impl Runs {
    pub(super) fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

/// Ends as its argument says. `hang` never ends, nor does `write` once it
/// wrote.
fn ran(
    call: On<ToolCalled<Args>>,
    runs: Res<Runs>,
    ledger: Option<Res<Ledger>>,
    mut decisions: Query<&mut Decision>,
) {
    use std::io::Write;
    if let Some(ledger) = ledger.filter(|_| call.args.how == "write") {
        let mut file = std::fs::File::options();
        let file = file.append(true).create(true).open(&ledger.0);
        assert!(file.is_ok_and(|mut file| file.write_all(b"X").is_ok()));
    }
    runs.0.fetch_add(1, Ordering::SeqCst);
    let result = match call.args.how.as_str() {
        "work" => ToolResult::success(ToolOutput::text("worked")),
        "fail" => ToolResult::failed(ToolExecutionError::other("disk full")),
        "lose" => lost(),
        "late" => ToolResult::failed(ToolExecutionError::timeout("took too long")),
        _ => return,
    };
    if let Ok(mut decision) = decisions.get_mut(call.call) {
        decision.decide(Decider::plugin("test"), result);
    }
}

pub(super) type Scripted = Model<MockScript, MockRuntime>;

pub(super) fn calling(how: &str) -> Scripted {
    Model::from_stream_turns([calls("same", "act", json!({"how": how})), reply("finished")])
}

/// The session of `store` and the journal at `dir`, as a process starts it.
pub(super) fn start(
    store: &MemoryStore,
    dir: &Path,
    model: &Scripted,
    runs: &Runs,
) -> Option<(Session, String)> {
    let (app, _wakes) = app_on(store);
    boot(app, dir, model, runs)
}

/// [`start`] with an app that has its store.
pub(super) fn boot(
    mut app: App,
    dir: &Path,
    model: &Scripted,
    runs: &Runs,
) -> Option<(Session, String)> {
    app.add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
        .insert_resource(runs.clone())
        .add_open_tool("act", "Acts.", ToolOptions::default(), ran);
    app.finish();
    app.cleanup();
    app.update();
    let agent = first_agent(app.world_mut())?;
    let connection = connect(model)?;
    app.world_mut().entity_mut(agent).insert(connection);
    let id = app.world().get::<AgentId>(agent)?.0.clone();
    let session = Session::open(app, &dir.join("log"), "remote".into(), "s".into());
    let mut session = session.ok()?;
    session.grant("peer".into(), id.clone(), Some(rights()));
    Some((session, id))
}

/// Ticks until the tool ran.
fn run_tool(session: &mut Session, runs: &Runs) {
    let began = Instant::now();
    while runs.count() == 0 && began.elapsed() < Duration::from_secs(30) {
        assert!(session.tick().is_ok());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(runs.count(), 1);
}

pub(super) fn statuses(session: &mut Session, id: &str) -> Vec<terminal::Status> {
    let view = reread(session, id);
    assert!(view.is_some(), "the conversation cannot be read");
    let calls = view.into_iter().flat_map(|view| view.calls);
    calls.map(|call| call.status).collect()
}

pub(super) fn told(model: &Scripted) -> String {
    serde_json::to_string(&model.requests()).unwrap_or_default()
}

/// One unasked call that ends as `how`: what a window shows, and what the
/// model was sent.
fn ends(how: &str) -> Option<(Vec<terminal::Status>, String)> {
    let dir = tempfile::tempdir().ok()?;
    let (model, runs) = (calling(how), Runs::default());
    let (mut session, id) = start(&MemoryStore::default(), dir.path(), &model, &runs)?;
    let taken = ask(&mut session, &id, submit("go"));
    assert_eq!(taken, Reply::Accepted { through: 1 });
    assert!(until(&mut session, &id, "answer").is_some());
    assert_eq!(runs.count(), 1);
    Some((statuses(&mut session, &id), told(&model)))
}

#[test]
fn an_unasked_call_keeps_the_conversation_readable() {
    let ended = ends("work");
    assert!(ended.is_some_and(|(calls, _)| calls == [terminal::Status::Done]));
}

#[test]
fn a_lost_result_is_uncertain_and_a_failure_is_not() {
    let lost = ends("lose");
    assert!(lost.is_some_and(|(calls, told)| {
        calls == [terminal::Status::Uncertain] && told.contains("the effect is uncertain")
    }));
    let late = ends("late");
    assert!(late.is_some_and(|(calls, told)| {
        calls == [terminal::Status::Uncertain]
            && told.contains("took too long")
            && told.contains("The effect is uncertain")
    }));
    let failed = ends("fail");
    assert!(failed.is_some_and(|(calls, told)| {
        calls == [terminal::Status::Failed]
            && told.contains("disk full")
            && !told.contains("uncertain")
    }));
}

#[test]
fn a_start_is_in_the_journal_before_the_call_runs() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (model, runs) = (calling("hang"), Runs::default());
    let started = start(&MemoryStore::default(), dir.path(), &model, &runs);
    let Some((mut session, id)) = started else {
        panic!("no session")
    };
    let taken = ask(&mut session, &id, submit("go"));
    assert_eq!(taken, Reply::Accepted { through: 1 });
    // Returns in the frame that recorded it.
    assert!(until(&mut session, &id, "started").is_some());
    assert_eq!(runs.count(), 0, "it ran before it was recorded");
    assert_eq!(statuses(&mut session, &id), [terminal::Status::Running]);
    run_tool(&mut session, &runs);
}

#[test]
fn an_interrupted_agent_takes_the_next_message_and_repeats_nothing() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (store, runs) = (MemoryStore::default(), Runs::default());
    let model = calling("hang");
    let Some((mut session, id)) = start(&store, dir.path(), &model, &runs) else {
        panic!("no session")
    };
    let first = submit("go");
    let taken = ask(&mut session, &id, first.clone());
    assert_eq!(taken, Reply::Accepted { through: 1 });
    run_tool(&mut session, &runs);
    drop(session);

    let next = Model::from_stream_turns([reply("here again")]);
    let Some((mut session, same)) = start(&store, dir.path(), &next, &runs) else {
        panic!("the session did not come back")
    };
    assert_eq!(same, id);
    assert_eq!(statuses(&mut session, &id), [terminal::Status::Uncertain]);
    let cut = until(&mut session, &id, "uncertain");
    assert!(cut.is_some_and(|text| text.contains("act")));
    let old = ask(&mut session, &id, first.clone());
    assert_eq!(old, Reply::Rejected(Reject::Uncertain));
    assert!(next.requests().is_empty(), "the restart asked the model");

    let second = Op::Submit {
        id: "p2".into(),
        text: "are you there".into(),
    };
    let taken = ask(&mut session, &id, second.clone());
    assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
    let answer = until(&mut session, &id, "answer");
    assert_eq!(answer.as_deref(), Some("here again"));
    let told = told(&next);
    assert!(told.contains("The session restarted"), "{told}");
    assert!(told.contains("the effect is uncertain: act"), "{told}");
    drop(session);

    // The second restart finds nothing to end, and keeps each receipt.
    let Some((mut session, _)) = start(&store, dir.path(), &next, &runs) else {
        panic!("the session did not come back twice")
    };
    assert_eq!(ask(&mut session, &id, second), taken);
    let old = ask(&mut session, &id, first);
    assert_eq!(old, Reply::Rejected(Reject::Uncertain));
    assert_eq!(statuses(&mut session, &id), [terminal::Status::Uncertain]);
    assert_eq!(runs.count(), 1, "a restart ran the call again");
    assert_eq!(next.requests().len(), 1);
}

#[test]
fn a_call_stopped_by_its_person_is_uncertain_to_the_model_too() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (model, runs) = (calling("hang"), Runs::default());
    let started = start(&MemoryStore::default(), dir.path(), &model, &runs);
    let Some((mut session, id)) = started else {
        panic!("no session")
    };
    let taken = ask(&mut session, &id, submit("go"));
    assert_eq!(taken, Reply::Accepted { through: 1 });
    run_tool(&mut session, &runs);
    let stop = Op::Cancel {
        id: "stop".into(),
        turn: "1".into(),
    };
    let taken = ask(&mut session, &id, stop);
    assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
    assert!(until(&mut session, &id, "cancelled").is_some());
    assert_eq!(statuses(&mut session, &id), [terminal::Status::Uncertain]);
    let next = Op::Submit {
        id: "p2".into(),
        text: "what happened".into(),
    };
    let taken = ask(&mut session, &id, next);
    assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
    assert!(until(&mut session, &id, "answer").is_some());
    assert!(told(&model).contains("The effect is uncertain"));
}

#[test]
fn a_call_whose_start_was_cut_off_did_not_run() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (store, runs) = (MemoryStore::default(), Runs::default());
    let model = calling("hang");
    let Some((mut session, id)) = start(&store, dir.path(), &model, &runs) else {
        panic!("no session")
    };
    let taken = ask(&mut session, &id, submit("go"));
    assert_eq!(taken, Reply::Accepted { through: 1 });
    assert!(until(&mut session, &id, "started").is_some());
    drop(session);
    let path = dir.path().join("log");
    let whole = std::fs::read(&path).unwrap_or_default();
    let cut = whole.get(..whole.len().saturating_sub(9));
    assert!(std::fs::write(&path, cut.unwrap_or_default()).is_ok());

    let next = Model::from_stream_turns([reply("here again")]);
    let Some((mut session, _)) = start(&store, dir.path(), &next, &runs) else {
        panic!("the session did not come back")
    };
    assert!(statuses(&mut session, &id).is_empty());
    let notices = reread(&mut session, &id).map(|view| {
        let lines = view.entries.iter();
        let dropped = lines.filter(
            |line| matches!(line, terminal::Line::Notice(text) if text.contains("was dropped")),
        );
        dropped.count()
    });
    assert_eq!(notices, Some(1));
    let next_op = Op::Submit {
        id: "p2".into(),
        text: "are you there".into(),
    };
    let taken = ask(&mut session, &id, next_op);
    assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
    assert!(until(&mut session, &id, "answer").is_some());
    assert!(told(&next).contains("No tool call was running"));
    assert_eq!(runs.count(), 0, "it ran without a whole start record");
}

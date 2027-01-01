//! One process per cell of the experiment frozen in FANOUT.md.

use super::*;
use anyhow::{Result, ensure};
use rig_nodes_transport::Event;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc;
use std::thread;
use terminal::{Status, Transcript};
use tokio::runtime::{Builder, Runtime};

const ROOTS: usize = 20;
const HISTORY: usize = 500;
static TICKS: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicUsize = AtomicUsize::new(0);
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static WRITTEN: AtomicUsize = AtomicUsize::new(0);
static PUBLICATIONS: AtomicUsize = AtomicUsize::new(0);
static REBUILT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

#[allow(dead_code)]
pub(crate) fn publish() {
    PUBLICATIONS.fetch_add(1, SeqCst);
}

#[allow(dead_code)]
pub(crate) fn copied(events: &[Event], full: bool) {
    let prefix = if full { HISTORY } else { 0 };
    if full {
        REBUILT.fetch_add(1, SeqCst);
    }
    let tail: usize = events.iter().skip(prefix).map(|e| e.text.len()).sum();
    BYTES.fetch_add(prefix * 256 + tail, SeqCst);
}

fn label(i: usize) -> String {
    format!("A{i:02}")
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Deposit {
    root: usize,
}

#[derive(Component)]
struct Held(usize);

fn begin(call: On<ToolCalled<Deposit>>, mut commands: Commands) {
    let i = call.args.root;
    assert_eq!(call.agent_id.0, label(i));
    let bit = 1 << i;
    assert_eq!(STARTED.fetch_or(bit, SeqCst) & bit, 0);
    commands.entity(call.call).insert(Held(bit));
}

fn complete(mut calls: Query<(&Held, &mut Decision), Without<Outcome>>) {
    for (held, mut decision) in &mut calls {
        if RELEASE.load(SeqCst) & held.0 != 0 && !decision.is_decided() {
            assert_eq!(WRITTEN.fetch_or(held.0, SeqCst) & held.0, 0);
            let result = ToolResult::success(ToolOutput::text("written"));
            decision.decide(Decider::plugin("trial"), result);
        }
    }
}

fn seed(path: &Path) -> Result<()> {
    let mut bytes = Vec::new();
    for i in 0..ROOTS {
        let target = target(&label(i));
        for seq in 1..=HISTORY {
            let text = format!("A{i:02}/{seq:0>252}");
            let (kind, command) = if seq % 2 == 1 {
                let op = Op::Submit {
                    id: format!("seed-{seq}"),
                    text: text.clone(),
                };
                ("prompt", Some(("peer", op)))
            } else {
                ("answer", None)
            };
            let event = json!({"seq":seq, "kind":kind, "text":text});
            let record = json!({"target":target, "command":command, "event":event});
            serde_json::to_writer(&mut bytes, &record)?;
            bytes.push(b'\n');
        }
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

fn check(response: Reply, i: usize, active: usize, done: bool) -> Result<Transcript> {
    let Reply::Snapshot {
        events, through, ..
    } = response
    else {
        anyhow::bail!("no snapshot for {i}")
    };
    let marker = format!("{}/", label(i));
    ensure!(through == events.len() as u64);
    ensure!(
        events
            .iter()
            .take(HISTORY)
            .all(|e| e.text.starts_with(&marker) && e.text.len() == 256)
    );
    let view = Transcript::from_events(&events)?;
    if i >= active {
        ensure!(through == 500 && !view.busy && view.calls.is_empty());
    } else {
        ensure!(through == if done { 506 } else { 504 });
        ensure!(view.busy != done && view.calls.len() == 1);
        let expected = if done { Status::Done } else { Status::Running };
        ensure!(
            view.calls
                .first()
                .is_some_and(|call| call.status == expected)
        );
        if done {
            ensure!(events.last().is_some_and(|e| e.text == label(i)));
        }
    }
    Ok(view)
}

fn serve(owner: Owner, active: usize, ready: mpsc::SyncSender<mpsc::Sender<Order>>) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("journal");
    seed(&path)?;
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
        .add_open_tool(
            "deposit",
            "Record one effect",
            ToolOptions::default(),
            begin,
        )
        .add_systems(AgentPass, guard.in_set(Stage::Gate))
        .add_systems(Update, complete)
        .add_systems(First, || {
            TICKS.fetch_add(1, SeqCst);
        });
    let mut scripts = Vec::new();
    for i in 0..ROOTS {
        let script = Model::from_stream_turns([
            calls("held", "deposit", json!({"root": i})),
            reply(&label(i)),
        ]);
        let connection = connect(&script).ok_or_else(|| anyhow::anyhow!("no model"))?;
        spawn_root(app.world_mut(), (AgentId(label(i)), connection));
        scripts.push(script);
    }
    app.finish();
    app.cleanup();
    app.update();
    let mut session = Session::open(app, &path, "remote".into(), "s".into())?;
    for i in 0..ROOTS {
        session.grant("peer".into(), label(i), Some(rights()));
        if i < active {
            ensure!(
                ask(&mut session, &label(i), submit("write")) == Reply::Accepted { through: 501 }
            );
        }
    }
    for i in 0..active {
        let id = label(i);
        ensure!(until(&mut session, &id, "approval").is_some());
        let view = reread(&mut session, &id).ok_or_else(|| anyhow::anyhow!("no view"))?;
        let approval = view.calls.first().and_then(|call| call.approve());
        let op = approval.ok_or_else(|| anyhow::anyhow!("no approval"))?;
        ensure!(ask(&mut session, &id, op) == Reply::Accepted { through: 503 });
    }
    let mask = (1 << active) - 1;
    while STARTED.load(SeqCst) != mask {
        session.tick()?;
        thread::sleep(Duration::from_millis(1));
    }
    for i in 0..ROOTS {
        let reply = ask(&mut session, &label(i), Op::Read { after: None });
        check(reply, i, active, false)?;
    }
    ensure!(WRITTEN.load(SeqCst) == 0);
    TICKS.store(0, SeqCst);
    ready
        .send(session.orders())
        .map_err(|_| anyhow::anyhow!("lost driver"))?;
    owner.run(session)?;
    ensure!(WRITTEN.load(SeqCst) == mask && STARTED.load(SeqCst) == mask);
    for (i, script) in scripts.iter().enumerate() {
        ensure!(script.request_count() == if i < active { 2 } else { 0 });
    }
    Ok(())
}

fn send(rt: &Runtime, client: &Client, i: usize, op: Op) -> Reply {
    let request = Request {
        target: target(&label(i)),
        op,
    };
    rt.block_on(client.request("peer".into(), request))
}

fn wait(at: Instant) {
    thread::sleep(at.saturating_duration_since(Instant::now()));
}

fn pull(
    client: Client,
    start: Instant,
    lane: usize,
    active: usize,
    burst: bool,
) -> Result<serde_json::Value> {
    let rt = Builder::new_current_thread().build()?;
    let i = lane % ROOTS;
    let step = if burst { 2 } else { 1 };
    let mut cursor = if i < active { 504 } else { 500 };
    let mut seen = None;
    let mut samples = Vec::new();
    let mut missed = Vec::new();
    for slot in (lane / ROOTS..100).step_by(step) {
        let ms = if burst {
            (slot / 2) * 40
        } else {
            slot * 20 + i
        };
        let due = start + Duration::from_millis(ms as u64);
        wait(due);
        let began = Instant::now();
        if began >= due + Duration::from_millis(20 * step as u64) {
            missed.push(slot);
            continue;
        }
        let after = (slot % 5 != 0).then_some(cursor);
        let response = send(&rt, &client, i, Op::Read { after });
        let end = Instant::now();
        let elapsed = ((end - due).as_micros(), (end - began).as_micros());
        let (events, through) = match response {
            Reply::Rejected(Reject::Busy) => {
                samples.push((slot, elapsed.0, elapsed.1, None));
                continue;
            }
            Reply::Delta { events, through } if after.is_some() => (events, through),
            Reply::Snapshot {
                events, through, ..
            } if after.is_none() => (events, through),
            other => anyhow::bail!("unexpected response: {other:?}"),
        };
        let base = after.unwrap_or_default();
        let last = if i < active { 506 } else { 500 };
        ensure!((cursor..=last).contains(&through));
        ensure!(events.iter().map(|e| e.seq).eq(base + 1..=through));
        if after.is_none() {
            ensure!(
                events
                    .first()
                    .is_some_and(|e| e.text.starts_with(&label(i)))
            );
        }
        if through == 506 && seen.is_none() {
            ensure!(
                events
                    .last()
                    .is_some_and(|e| e.kind == "answer" && e.text == label(i))
            );
            seen = Some((end - start).as_micros());
        }
        cursor = through;
        samples.push((slot, elapsed.0, elapsed.1, Some(through)));
    }
    Ok(json!({"lane":lane, "samples":samples, "missed":missed, "seen_us":seen}))
}

#[test]
#[ignore = "CI parity check before timed cells"]
fn parity() -> Result<()> {
    let (client, owner) = channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = thread::spawn(move || serve(owner, 0, tx));
    let orders = rx.recv()?;
    let rt = Builder::new_current_thread().build()?;
    let read = Op::Read { after: None };
    check(send(&rt, &client, 0, read.clone()), 0, 0, false)?;
    let stale = send(&rt, &client, 0, Op::Read { after: Some(501) });
    ensure!(stale == Reply::Rejected(Reject::Stale));
    let delta = send(&rt, &client, 1, Op::Read { after: Some(499) });
    ensure!(
        matches!(delta, Reply::Delta { events, through: 500 } if events.len() == 1 && events.first().is_some_and(|e| e.text.starts_with("A01/")))
    );
    // The supervisor wakes the owner with a command, not a cached read.
    ensure!(
        orders
            .send(Box::new(|s| s.grant("peer".into(), label(0), None)))
            .is_ok()
    );
    let barrier = send(&rt, &client, 1, submit(""));
    ensure!(barrier == Reply::Rejected(Reject::Invalid));
    ensure!(send(&rt, &client, 0, read.clone()) == Reply::Rejected(Reject::Denied));
    check(send(&rt, &client, 1, read), 1, 0, false)?;
    drop(client);
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("owner failed"))??;
    Ok(())
}

#[test]
#[ignore = "fresh CI process per cell, run with fanout.py"]
fn trial() -> Result<()> {
    let active: usize = std::env::var("ACTIVE")?.parse()?;
    ensure!(matches!(active, 1 | 5));
    let load = std::env::var("LOAD")?;
    let lanes = match load.as_str() {
        "none" => 0,
        "steady" => ROOTS,
        "burst" => 2 * ROOTS,
        _ => anyhow::bail!("unexpected load"),
    };
    let (client, owner) = channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = thread::spawn(move || serve(owner, active, tx));
    let _orders = rx.recv()?;
    let rt = Builder::new_current_thread().build()?;
    let start = Instant::now() + Duration::from_millis(100);
    let mut jobs = Vec::new();
    for lane in 0..lanes {
        let reader = client.clone();
        jobs.push(thread::spawn(move || {
            pull(reader, start, lane, active, lanes > ROOTS)
        }));
    }
    let mut releases = Vec::new();
    for (i, ms) in [(1, 950), (2, 975), (0, 1000), (3, 1025), (4, 1050)] {
        if i < active {
            wait(start + Duration::from_millis(ms));
            releases.push((i, start.elapsed().as_micros()));
            RELEASE.fetch_or(1 << i, SeqCst);
        }
    }
    wait(start + Duration::from_secs(2));
    let mut pulls = Vec::new();
    for job in jobs {
        pulls.push(job.join().map_err(|_| anyhow::anyhow!("reader failed"))??);
    }
    for i in 0..ROOTS {
        check(
            send(&rt, &client, i, Op::Read { after: None }),
            i,
            active,
            true,
        )?;
    }
    drop(client);
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("owner failed"))??;
    let report = json!({
        "pulls":pulls, "release_us":releases, "ticks":TICKS.load(SeqCst),
        "publications":PUBLICATIONS.load(SeqCst), "rebuilt":REBUILT.load(SeqCst),
        "publish_text_bytes":BYTES.load(SeqCst),
    });
    println!("READERS {report}");
    Ok(())
}

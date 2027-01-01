//! One isolated process per reader cell. See READERS.md for the paired design.

use super::*;
use anyhow::{Result, ensure};
use rig_harness::rig_core::tool::ToolOutput;
use rig_nodes_transport::Event;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::thread;
use terminal::{Status, Transcript};
use tokio::runtime::{Builder, Runtime};

const HISTORY: usize = 500;
const WIDTH: usize = 256;
const PERIOD: Duration = Duration::from_millis(20);
const SLOTS: u32 = 75;
static TICKS: AtomicUsize = AtomicUsize::new(0);
static STARTS: AtomicUsize = AtomicUsize::new(0);
static RELEASE: AtomicBool = AtomicBool::new(false);
static LEDGER: AtomicUsize = AtomicUsize::new(0);
static PUBLICATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

// The runner inserts this probe only in the projected owner, once per grant.
#[allow(dead_code)]
pub(crate) fn published(events: &[Event]) {
    let tail: usize = events.iter().skip(HISTORY).map(|e| e.text.len()).sum();
    BYTES.fetch_add(HISTORY * WIDTH + tail, SeqCst);
    PUBLICATIONS.fetch_add(1, SeqCst);
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Write {
    byte: u8,
}

#[derive(Component)]
struct Held(u8);

fn begin(call: On<ToolCalled<Write>>, mut commands: Commands) {
    STARTS.fetch_add(1, SeqCst);
    commands.entity(call.call).insert(Held(call.args.byte));
}

fn complete(mut held: Query<(&Held, &mut Decision), Without<Outcome>>) {
    if RELEASE.load(SeqCst) {
        for (byte, mut decision) in &mut held {
            if !decision.is_decided() {
                LEDGER.fetch_add(usize::from(byte.0), SeqCst);
                let result = ToolResult::success(ToolOutput::text("written"));
                decision.decide(Decider::plugin("trial"), result);
            }
        }
    }
}

fn serve(owner: Owner) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("journal");
    let mut bytes = Vec::new();
    for seq in 1..=HISTORY {
        let text = format!("{seq:0>WIDTH$}");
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
        let record = json!({"target":target("a"), "command":command, "event":event});
        serde_json::to_writer(&mut bytes, &record)?;
        bytes.push(b'\n');
    }
    std::fs::write(&path, bytes)?;
    let model = Model::from_stream_turns([
        calls("held", "deposit", json!({"byte":1})),
        reply("finished"),
    ]);
    let connection = connect(&model).ok_or_else(|| anyhow::anyhow!("no scripted model"))?;
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
        .add_open_tool("deposit", "Add one byte", ToolOptions::default(), begin)
        .add_systems(AgentPass, guard.in_set(Stage::Gate))
        .add_systems(Update, complete)
        .add_systems(First, || {
            TICKS.fetch_add(1, SeqCst);
        });
    spawn_root(app.world_mut(), (AgentId("a".into()), connection));
    app.finish();
    app.cleanup();
    app.update();
    let mut session = Session::open(app, &path, "remote".into(), "s".into())?;
    session.grant("peer".into(), "a".into(), Some(rights()));
    ensure!(ask(&mut session, "a", submit("write")) == Reply::Accepted { through: 501 });
    ensure!(until(&mut session, "a", "approval").is_some());
    TICKS.store(0, SeqCst);
    owner.run(session)?;
    ensure!(model.request_count() == 2);
    Ok(())
}

fn send(rt: &Runtime, client: &Client, op: Op) -> Reply {
    let request = Request {
        target: target("a"),
        op,
    };
    rt.block_on(client.request("peer".into(), request))
}

fn snapshot(rt: &Runtime, client: &Client, expected: u64) -> Result<Transcript> {
    let Reply::Snapshot {
        events, through, ..
    } = send(rt, client, Op::Read { after: None })
    else {
        anyhow::bail!("missing snapshot");
    };
    ensure!(through == expected && through == events.len() as u64);
    Ok(Transcript::from_events(&events)?)
}

fn wait_until(at: Instant) {
    thread::sleep(at.saturating_duration_since(Instant::now()));
}

fn pull(client: Client, start: Instant, offset: Duration) -> Result<serde_json::Value> {
    let rt = Builder::new_current_thread().build()?;
    let mut cursor = 502;
    let mut samples = Vec::new();
    let mut seen = None;
    for slot in 0..SLOTS {
        let due = start + offset + PERIOD * slot;
        wait_until(due);
        let began = Instant::now();
        if began >= due + PERIOD {
            continue;
        }
        let after = (slot % 5 != 0).then_some(cursor);
        let response = send(&rt, &client, Op::Read { after });
        let end = Instant::now();
        let (events, through) = match response {
            Reply::Delta { events, through } if after.is_some() => (events, through),
            Reply::Snapshot {
                events, through, ..
            } if after.is_none() => (events, through),
            other => anyhow::bail!("unexpected reply: {other:?}"),
        };
        let base = after.unwrap_or_default();
        ensure!((cursor..=505).contains(&through));
        ensure!(events.iter().map(|e| e.seq).eq(base + 1..=through));
        if through == 505 && seen.is_none() {
            ensure!(
                events
                    .last()
                    .is_some_and(|e| e.kind == "answer" && e.text == "finished")
            );
            seen = Some((end - start).as_micros());
        }
        cursor = through;
        samples.push((slot, (end - due).as_micros(), (end - began).as_micros()));
    }
    let missed = SLOTS as usize - samples.len();
    Ok(json!({"samples":samples, "missed":missed, "seen_us":seen}))
}

#[test]
#[ignore = "dedicated CI process per cell, run with readers.py"]
fn reader_trial() -> Result<()> {
    let readers: u32 = std::env::var("READERS")?.parse()?;
    ensure!(matches!(readers, 0 | 1 | 8));
    let (client, owner) = channel();
    let worker = thread::spawn(move || serve(owner));
    let rt = Builder::new_current_thread().build()?;
    let initial = snapshot(&rt, &client, 502)?;
    let approve = initial.calls.first().and_then(|call| call.approve());
    let approve = approve.ok_or_else(|| anyhow::anyhow!("no challenge"))?;
    let start = Instant::now() + Duration::from_millis(100);
    let mut jobs = Vec::new();
    for at in 0..readers {
        let reader = client.clone();
        jobs.push(thread::spawn(move || {
            pull(reader, start, PERIOD * at / readers)
        }));
    }
    wait_until(start + Duration::from_millis(250));
    ensure!(STARTS.load(SeqCst) == 0);
    let sent = Instant::now();
    ensure!(send(&rt, &client, approve) == Reply::Accepted { through: 503 });
    let ack = sent.elapsed();
    wait_until(start + Duration::from_secs(1));
    ensure!(STARTS.load(SeqCst) == 1 && LEDGER.load(SeqCst) == 0);
    let released = start.elapsed();
    RELEASE.store(true, SeqCst);
    wait_until(start + PERIOD * SLOTS);
    let mut pulls = Vec::new();
    for job in jobs {
        pulls.push(job.join().map_err(|_| anyhow::anyhow!("reader failed"))??);
    }
    let view = snapshot(&rt, &client, 505)?;
    ensure!(!view.busy && view.calls.len() == 1);
    ensure!(
        view.calls
            .first()
            .is_some_and(|call| call.status == Status::Done)
    );
    ensure!(view.entries.len() == HISTORY + 3);
    ensure!(matches!(view.entries.last(), Some(terminal::Line::Assistant(t)) if t == "finished"));
    drop(client);
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("owner failed"))??;
    ensure!(STARTS.load(SeqCst) == 1 && LEDGER.load(SeqCst) == 1);
    let report = json!({
        "readers":readers, "pulls":pulls, "ack_us":ack.as_micros(),
        "release_us":released.as_micros(), "ticks":TICKS.load(SeqCst),
        "publications":PUBLICATIONS.load(SeqCst), "publish_text_bytes":BYTES.load(SeqCst),
    });
    println!("READERS {report}");
    Ok(())
}

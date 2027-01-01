//! How long a person's submit and stop take while many windows read. The
//! numbers are for the log. What fails is a command or an ordinary read that
//! is turned away, or a command that has no effect.

use super::unasked::{Runs, Scripted, calling, start};
use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval_at, sleep};

const WINDOWS: usize = 20;
const HISTORY: u64 = 500;
const TIMES: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Load {
    None,
    /// Twenty windows, each with one read at a time, at 50 Hz.
    Steady,
    /// Forty reads at once, 25 times a second. No client does so today.
    Burst,
}

fn window(at: usize) -> String {
    format!("window {at}")
}

/// A journal in which the agent of each window has a long history.
fn seed(path: &Path) -> io::Result<()> {
    let mut lines = String::new();
    for at in 0..WINDOWS {
        for seq in 1..=HISTORY {
            let kind = if seq % 2 == 1 { "prompt" } else { "answer" };
            let event = json!({"seq": seq, "kind": kind, "text": "x".repeat(256)});
            let target = target(&window(at));
            lines += &json!({"target": target, "command": null, "event": event}).to_string();
            lines.push('\n');
        }
    }
    std::fs::write(path, lines)
}

async fn send(client: &Client, agent: &str, op: Op) -> Reply {
    let target = target(agent);
    client.request("peer".into(), Request { target, op }).await
}

/// Reads for ever. Every fifth read is a snapshot.
fn reader(
    client: Client,
    agent: String,
    every: Duration,
    busy: Arc<AtomicUsize>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let begin = tokio::time::Instant::now() + every;
        let mut ticks = interval_at(begin, every);
        ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
        for at in 0_u64.. {
            ticks.tick().await;
            let after = (at % 5 != 0).then_some(HISTORY);
            if send(&client, &agent, Op::Read { after }).await == Reply::Rejected(Reject::Busy) {
                busy.fetch_add(1, Ordering::SeqCst);
            }
        }
    })
}

fn readers(client: &Client, load: Load, busy: &Arc<AtomicUsize>) -> Vec<JoinHandle<()>> {
    let (lanes, every) = match load {
        Load::None => (0, 20),
        Load::Steady => (1, 20),
        Load::Burst => (2, 40),
    };
    let every = Duration::from_millis(every);
    (0..WINDOWS * lanes)
        .map(|at| reader(client.clone(), window(at % WINDOWS), every, busy.clone()))
        .collect()
}

/// Sends `op` until the queue has room, as a person who presses again.
async fn command(client: &Client, agent: &str, op: Op, busy: &AtomicUsize) -> io::Result<u64> {
    loop {
        match send(client, agent, op.clone()).await {
            Reply::Accepted { through } => return Ok(through),
            Reply::Rejected(Reject::Busy) => {
                busy.fetch_add(1, Ordering::SeqCst);
                sleep(Duration::from_millis(1)).await;
            }
            other => return Err(io::Error::other(format!("{op:?}: {other:?}"))),
        }
    }
}

/// Until a window of `agent` has an event of `kind` after `after`.
async fn shown(client: &Client, agent: &str, after: u64, kind: &str) -> io::Result<()> {
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(20) {
        let after = Some(after);
        if let Reply::Delta { events, .. } = send(client, agent, Op::Read { after }).await
            && events.iter().any(|event| event.kind == kind)
        {
            return Ok(());
        }
        sleep(Duration::from_millis(1)).await;
    }
    Err(io::Error::other(format!("{agent} never had {kind}")))
}

type Runner = std::thread::JoinHandle<io::Result<()>>;

/// A session with the agents of the windows, one that talks, one whose tool
/// hangs, and a last one that works all along, so it is never idle.
async fn busy_session() -> io::Result<(Client, Runner, tempfile::TempDir)> {
    let dir = tempfile::tempdir()?;
    seed(&dir.path().join("log"))?;
    let path = dir.path().to_owned();
    let (client, owner) = channel();
    let (ready, started) = tokio::sync::oneshot::channel();
    let runner = std::thread::spawn(move || {
        let (store, runs) = (MemoryStore::default(), Runs::default());
        let session = start(&store, &path, &calling("hang"), &runs);
        let (mut session, stuck) = session.ok_or_else(|| io::Error::other("no session"))?;
        let times = 3 * TIMES;
        let talks: Scripted = Model::from_stream_turns((0..times).map(|_| reply("yes")));
        let hangs: Scripted = Model::from_stream_turns(
            (0..times).map(|_| calls("same", "act", json!({"how": "hang"}))),
        );
        let windows = (0..WINDOWS).map(|at| (window(at), &talks));
        let agents = [("talks".to_owned(), &talks), ("hangs".to_owned(), &hangs)];
        for (id, model) in agents.into_iter().chain(windows) {
            let connection = connect(model).ok_or_else(|| io::Error::other("no model"))?;
            spawn_root(session.world_mut(), (AgentId(id.clone()), connection));
            session.grant("peer".into(), id, Some(rights()));
        }
        ready
            .send(stuck)
            .map_err(|_| io::Error::other("nobody waits"))?;
        owner.run(session)
    });
    let stuck = started.await.map_err(io::Error::other)?;
    let none = AtomicUsize::new(0);
    command(&client, &stuck, submit("work"), &none).await?;
    shown(&client, &stuck, 0, "started").await?;
    Ok((client, runner, dir))
}

fn ended(client: Client, runner: Runner) -> io::Result<()> {
    drop(client);
    let joined = runner.join();
    joined.map_err(|_| io::Error::other("the session failed"))?
}

/// As many reads at once as no client sends, and a stop among them, pressed
/// once. An owner answers what waits at one beat of 5 ms.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_is_taken_at_once_when_reads_fill_the_queue() -> io::Result<()> {
    let (client, runner, _dir) = busy_session().await?;
    let none = AtomicUsize::new(0);
    let (mut times, mut refused, mut wrong) = (Vec::new(), 0, Vec::new());
    for at in 0..TIMES {
        let (id, text) = (format!("go {at}"), "hello".to_owned());
        let seq = command(&client, "hangs", Op::Submit { id, text }, &none).await?;
        shown(&client, "hangs", seq, "started").await?;
        let reads: Vec<_> = (0..2 * WINDOWS)
            .map(|at| {
                let (client, agent) = (client.clone(), window(at % WINDOWS));
                tokio::spawn(async move { send(&client, &agent, Op::Read { after: None }).await })
            })
            .collect();
        tokio::task::yield_now().await;
        let (id, turn) = (format!("stop {at}"), seq.to_string());
        let began = Instant::now();
        let stopped = send(&client, "hangs", Op::Cancel { id, turn }).await;
        times.push(began.elapsed());
        if !matches!(stopped, Reply::Accepted { .. }) {
            wrong.push(format!("{stopped:?}"));
            break;
        }
        for read in reads {
            let busy = Reply::Rejected(Reject::Busy);
            refused += usize::from(read.await.is_ok_and(|reply| reply == busy));
        }
        shown(&client, "hangs", seq, "cancelled").await?;
    }
    times.sort_unstable();
    let middle = times.get(times.len() / 2).copied().unwrap_or_default();
    println!(
        "stop among 40 reads: p50={middle:?} max={:?}, reads turned away={refused}",
        times.last()
    );
    ended(client, runner)?;
    // A beat, the work of it, and the sync of the stop to disk.
    if !wrong.is_empty() || middle > Duration::from_millis(15) {
        return Err(io::Error::other(format!("{middle:?} {wrong:?}")));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn commands_are_taken_while_many_windows_read() -> io::Result<()> {
    let (client, runner, _dir) = busy_session().await?;
    let mut ids = 0..;
    let mut id = || format!("command {}", ids.next().unwrap_or(0));
    let mut turned_away = Vec::new();
    for load in [Load::None, Load::Steady, Load::Burst] {
        let (reads, commands) = (Arc::new(AtomicUsize::new(0)), AtomicUsize::new(0));
        let windows = readers(&client, load, &reads);
        sleep(Duration::from_millis(100)).await;
        let mut delays = BTreeMap::<&str, Vec<u128>>::new();
        let mut took = |what, began: Instant| {
            let all = delays.entry(what).or_default();
            all.push(began.elapsed().as_micros());
        };
        for _ in 0..TIMES {
            let (id, text) = (id(), "hello".to_owned());
            let began = Instant::now();
            let seq = command(&client, "talks", Op::Submit { id, text }, &commands).await?;
            took("1 submit taken", began);
            shown(&client, "talks", seq, "answer").await?;
            took("2 answer shown", began);
        }
        for _ in 0..TIMES {
            let (id1, id2, text) = (id(), id(), "hello".to_owned());
            let op = Op::Submit { id: id1, text };
            let seq = command(&client, "hangs", op, &commands).await?;
            shown(&client, "hangs", seq, "started").await?;
            let began = Instant::now();
            let turn = seq.to_string();
            let op = Op::Cancel { id: id2, turn };
            command(&client, "hangs", op, &commands).await?;
            took("3 stop taken", began);
            shown(&client, "hangs", seq, "cancelled").await?;
            took("4 stop shown", began);
        }
        for window in windows {
            window.abort();
            let _ = window.await;
        }
        let (reads, commands) = (
            reads.load(Ordering::SeqCst),
            commands.load(Ordering::SeqCst),
        );
        for (what, mut times) in delays {
            times.sort_unstable();
            let at = |percent: usize| times.get((times.len() * percent).div_ceil(100) - 1);
            println!(
                "delay {load:?} {what}: p50_us={:?} p95_us={:?} max_us={:?}",
                at(50),
                at(95),
                times.last()
            );
        }
        println!("delay {load:?} turned away: reads={reads} commands={commands}");
        if commands != 0 || (load != Load::Burst && reads != 0) {
            turned_away.push(format!("{load:?}: {reads} reads, {commands} commands"));
        }
    }
    ended(client, runner)?;
    match turned_away.as_slice() {
        [] => Ok(()),
        some => Err(io::Error::other(some.join("; "))),
    }
}

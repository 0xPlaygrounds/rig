//! Twenty agents in one session, and what a person waits while their windows
//! read. The numbers are for the log.

use super::*;
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval, sleep};

const WINDOWS: usize = 20;
const TIMES: usize = 25;

fn name(at: usize) -> String {
    format!("agent {at}")
}

/// A session whose first agent's tool hangs, with the agents `name(..)`, each
/// with a long history and a model of its own.
fn with_agents(how: &str, history: usize) -> Running {
    let (mut running, _) = Running::of("hang");
    for at in 0..WINDOWS {
        let model = need(connect(&calling(how)), "no model");
        let history = (0..history).map(|at| match at % 2 {
            0 => Message::user("x".repeat(256)),
            _ => Message::assistant("y".repeat(256)),
        });
        let conversation = Conversation(Saved::from_messages(history));
        let world = running.app.world_mut();
        spawn_root(world, (AgentId(name(at)), model, conversation));
    }
    running
}

async fn send(client: &Client, agent: &str, op: Op) -> Reply {
    let target = target(agent);
    client
        .request("laptop".into(), Request { target, op })
        .await
}

/// Runs the loop on its wakes while `work` goes on, as an app without a screen
/// does.
fn drive<T: Send + 'static>(
    running: &mut Running,
    work: impl Future<Output = T> + Send + 'static,
) -> T {
    let work = running.runtime.spawn(work);
    let mut frames = 0;
    while !work.is_finished() {
        running.app.update();
        frames += 1;
        let _ = running._wakes.recv_timeout(Duration::from_millis(5));
        while running._wakes.try_recv().is_ok() {}
    }
    println!("{frames} frames");
    let done = running.runtime.block_on(work);
    need(done.ok(), "the work failed")
}

#[test]
fn a_stuck_agent_holds_up_none_of_twenty() {
    let mut running = with_agents("work", 0);
    running.take(submit("1", "go"));
    let client = running.app.world().resource::<Node>().client();
    let done = drive(&mut running, async move {
        for at in 0..WINDOWS {
            let taken = send(&client, &name(at), submit("1", "go")).await;
            assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
        }
        let began = Instant::now();
        loop {
            let mut done = 0;
            for at in 0..WINDOWS {
                if let Reply::Snapshot { rows, turn, .. } =
                    send(&client, &name(at), Op::Read { after: None }).await
                {
                    let said = rows.iter().any(|row| row.text == "finished");
                    done += usize::from(said && turn.is_none());
                }
            }
            if done == WINDOWS || began.elapsed() > Duration::from_secs(20) {
                return done;
            }
        }
    });
    assert_eq!(done, WINDOWS);
    assert_eq!(statuses(&running.rows()), [CallStatus::Running]);
}

/// Reads for ever in `lanes` lanes for each window.
fn readers(client: &Client, lanes: usize, busy: &Arc<AtomicUsize>) -> Vec<JoinHandle<()>> {
    let every = Duration::from_millis(20 * lanes as u64);
    let reader = |at: usize| {
        let (client, busy) = (client.clone(), busy.clone());
        tokio::spawn(async move {
            let mut ticks = interval(every);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            let mut reader = Reader::new(target(&name(at % WINDOWS)));
            loop {
                ticks.tick().await;
                let asked = reader.next();
                let reply = client.request("laptop".into(), asked.clone()).await;
                if reply == Reply::Rejected(Reject::Busy) {
                    busy.fetch_add(1, Ordering::SeqCst);
                } else {
                    reader.take(&asked, reply);
                }
            }
        })
    };
    (0..WINDOWS * lanes).map(reader).collect()
}

#[test]
fn commands_are_taken_while_many_windows_read() {
    let mut running = with_agents("work", 500);
    running.take(submit("1", "go"));
    let client = running.app.world().resource::<Node>().client();
    let wrong = drive(&mut running, async move {
        let mut wrong = Vec::new();
        for lanes in 0..=2_usize {
            let busy = Arc::new(AtomicUsize::new(0));
            let reads = readers(&client, lanes.max(1), &busy);
            if lanes == 0 {
                reads.iter().for_each(JoinHandle::abort);
            }
            sleep(Duration::from_millis(100)).await;
            let mut times = Vec::new();
            for at in 0..TIMES {
                // It names a turn that is not there, so it changes nothing,
                // and waits as any command does.
                let op = Op::Cancel {
                    id: format!("{lanes} {at}"),
                    turn: u64::MAX,
                };
                let began = Instant::now();
                let taken = send(&client, &name(0), op).await;
                times.push(began.elapsed());
                if taken != Reply::Rejected(Reject::Stale) {
                    wrong.push(format!("{lanes}: {taken:?}"));
                }
                sleep(Duration::from_millis(7)).await;
            }
            reads.iter().for_each(JoinHandle::abort);
            times.sort_unstable();
            let busy = busy.load(Ordering::SeqCst);
            println!(
                "command with {lanes} reads a window: p50={:?} max={:?}, reads turned away={busy}",
                times.get(TIMES / 2),
                times.last()
            );
            if lanes < 2 && busy > 0 {
                wrong.push(format!("{lanes}: {busy} reads"));
            }
            let middle = times.get(TIMES / 2).copied().unwrap_or_default();
            if middle > Duration::from_millis(20) {
                wrong.push(format!("{lanes}: a command took {middle:?}"));
            }
        }
        wrong
    });
    assert!(wrong.is_empty(), "{wrong:?}");
}

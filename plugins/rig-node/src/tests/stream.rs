//! Measure the owner between receiving new text and handing back the delta.
use super::*;
use bevy_ecs::system::SystemState;

fn cpu() -> u128 {
    let times = need(
        std::fs::read_to_string("/proc/thread-self/schedstat").ok(),
        "Linux schedstat",
    );
    need(
        times.split_whitespace().next().and_then(|s| s.parse().ok()),
        "runtime",
    )
}

#[test]
#[ignore = "Linux CPU and latency measurements, run with --profile laws"]
fn stream_cost() {
    for rows in [100, 10_000, 50_000] {
        for count in [1, 20] {
            let mut world = World::new();
            let mut agents = Vec::new();
            for _ in 0..count {
                let messages = (0..rows).map(|i| {
                    if i % 2 == 0 {
                        Message::user("x".repeat(256))
                    } else {
                        Message::assistant("y".repeat(256))
                    }
                });
                let conversation = Conversation(Saved::from_messages(messages));
                let agent = spawn_root(
                    &mut world,
                    (Activity::default(), conversation, View::default()),
                )
                .id();
                let turn = world.spawn(TurnOf(agent)).id();
                let call = world.spawn((TurnCall, CallOf(turn))).id();
                agents.push((agent, call));
            }
            let mut state = SystemState::<Agents>::new(&mut world);
            let mut last = 0;
            let mut step = |streaming: usize, piece: usize| {
                for (_, call) in agents.iter().take(streaming) {
                    let mut partial = need(world.get_mut::<Partial>(*call), "no call");
                    if piece % 32 == 0 {
                        partial.text.clear();
                    }
                    partial.text.push_str("word");
                }
                let mut views = need(state.get_mut(&mut world).ok(), "agents");
                for (agent, _) in &agents {
                    let before =
                        need(views.agents.get(*agent).ok().and_then(|it| it.4), "no view").through;
                    let reply = views.view(*agent, &mut last, |view| {
                        since(
                            view,
                            "run",
                            Some(Cursor {
                                run: "run".into(),
                                at: before,
                            }),
                        )
                    });
                    if piece != 0 {
                        assert!(matches!(reply, Some(Reply::Delta { at, .. }) if at >= rows));
                    }
                    std::hint::black_box(reply);
                }
            };
            step(count, 0);
            for streaming in [1, count].into_iter().take(if count == 1 { 1 } else { 2 }) {
                let mut rounds = Vec::new();
                let start = Instant::now();
                let before = cpu();
                while rounds.len() < 16 || start.elapsed() < Duration::from_millis(300) {
                    let now = Instant::now();
                    step(streaming, rounds.len() + 1);
                    rounds.push(now.elapsed().as_nanos());
                }
                let total = cpu() - before;
                rounds.sort_unstable();
                let n = rounds.len();
                let median = need(rounds.get(n / 2), "median");
                let p95 = need(rounds.get(n * 95 / 100), "p95");
                println!(
                    "rows={rows} agents={count} streaming={streaming} rounds={n} cpu_ns_per_piece={} wall_ns_per_round_median={median} p95={p95}",
                    total / (n * streaming) as u128
                );
            }
        }
    }
}

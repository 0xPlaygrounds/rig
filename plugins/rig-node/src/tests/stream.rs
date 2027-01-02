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
            world.init_resource::<files::Files>();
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
                    if piece.is_multiple_of(32) {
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

/// Compare the complete projection and the reader's exact rollback point on every step.
#[test]
fn cached_rows_match_full_rendering() {
    use rig_harness::rig_core::conversation::CallRef;
    use rig_harness::rig_core::message::{AssistantContent, ToolName};
    let tool = need(ToolName::new("lookup").ok(), "tool");
    for seed in 1..=12_u32 {
        let mut random = seed;
        let mut conversation = Saved::from_messages([Message::user("start")]);
        let mut archive = BTreeMap::new();
        let mut ticks = (Tick::new(0), None);
        let mut view = View::default();
        let mut live = Live::default();
        let mut last = 0;
        let mut turn = Some(1);
        for step in 1..=384 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            match random >> 27 {
                0 => live.partial.clear(),
                1 => live.reasoning.push_str("why "),
                2 => live.opening.push(("lookup".into(), step.to_string())),
                3 => live.opening.clear(),
                4 => live.waiting.push((
                    step.into(),
                    Author::user(),
                    format!("ask {step}"),
                    RowKind::Waiting,
                )),
                5 => live.waiting.clear(),
                6 => live.notices.push(notices::Line {
                    id: format!("note {step}"),
                    after: conversation.entries().next_back().map(|e| (e.id, 0)),
                    by: "test".into(),
                    text: format!("saw {step}"),
                }),
                7 => live.notices.clear(),
                8 => turn = turn.is_none().then_some(step.into()),
                9 => {
                    conversation.push(Message::assistant(std::mem::take(&mut live.partial)));
                }
                10 => {
                    let call =
                        AssistantContent::tool_call(format!("id{step}"), tool.clone(), json!({}));
                    let reply = conversation.push(Message::from(call));
                    live.calls.push((CallRef { reply, index: 0 }, true, None));
                }
                11 => {
                    if let Some((_, _, result)) = live.calls.last_mut() {
                        *result = Some((CallStatus::Done, format!("late {step}")));
                    }
                }
                12 => live.calls.clear(),
                13 => {
                    let before = conversation.messages().to_vec();
                    let entries = (0..before.len())
                        .filter_map(|n| conversation.entry(n))
                        .collect();
                    if let Some(summary) = apply_summary(&mut conversation, &before, "summary") {
                        archive.insert(need(summary.changed.first().copied(), "summary"), entries);
                        ticks.1 = Some(Tick::new(step));
                    }
                }
                14 => {
                    conversation = Saved::from_messages([Message::user(format!("reset {step}"))]);
                    ticks.0 = Tick::new(step);
                    archive.clear();
                    ticks.1 = None;
                }
                15 => {
                    if let Some(entries) = archive.values_mut().next_back() {
                        *entries = vec![Entry::new(Message::user(format!("archive {step}")))];
                        ticks.1 = Some(Tick::new(step));
                    }
                }
                _ => live.partial.push_str(" 🦊"),
            }
            let (expected, tail) = rows(&conversation, &archive, &live, None);
            let at = first_change(&view.rows, &expected)
                .or((step == 1 || view.turn != turn).then_some(expected.len()));
            let before = last;
            view.refresh(
                &conversation,
                &archive,
                ticks,
                live.clone(),
                turn,
                &mut last,
            );
            assert_eq!(view.rows, expected, "seed={seed} step={step}");
            assert_eq!(view.tail, tail);
            assert_eq!(last, before + u64::from(at.is_some()));
            if let Some(at) = at {
                assert_eq!(view.changes.back(), Some(&(last, at)));
            }
        }
    }
}

/// The finished text stays allocated while a model streams. A fresh projection
/// allocates its strings before it drops the previous ones, so cannot reuse them.
#[test]
fn a_streamed_piece_keeps_the_existing_history() {
    let mut world = World::new();
    world.init_resource::<files::Files>();
    let conversation = Conversation(Saved::from_messages([Message::user("first")]));
    let agent = spawn_root(
        &mut world,
        (Activity::default(), conversation, View::default()),
    )
    .id();
    let turn = world.spawn(TurnOf(agent)).id();
    let call = world.spawn((TurnCall, CallOf(turn))).id();
    let mut state = SystemState::<Agents>::new(&mut world);
    let mut last = 0;
    let mut piece = |text: &str| {
        need(world.get_mut::<Partial>(call), "no call")
            .text
            .push_str(text);
        let mut agents = need(state.get_mut(&mut world).ok(), "agents");
        need(
            agents.view(agent, &mut last, |view| {
                let first = need(view.rows.first(), "no history");
                let reply = need(view.rows.last(), "no answer");
                (first.text.as_ptr(), reply.text.clone())
            }),
            "no view",
        )
    };
    let (first, _) = piece("one");
    assert_eq!(piece(" two"), (first, "one two".to_owned()));
}

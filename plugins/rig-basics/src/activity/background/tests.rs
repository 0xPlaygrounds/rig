use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_ecs::model::ModelChoice;
use rig_ecs::nudge::NudgePlugin;
use rig_harness::settings::Settings;
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, calls, log_ended, reply, run_until, scripted_models, tui_view,
};
use rig_tui::TuiTestScreen;
use serde_json::json;

use super::*;
use crate::test_support::need;

const LOOP: &str = "until [ \"$(gh run view 7)\" = completed ]; do sleep 45; done";

/// The row of a call that started `ran` seconds before `now` and was last
/// heard of as `heard`.
fn row(ran: Option<u64>, heard: Heard, now: SystemTime) -> Row {
    Row {
        name: "shell".to_owned(),
        command: LOOP.to_owned(),
        ran,
        heard: said(&heard, now),
    }
}

/// A moment, and the one `ago` seconds before it.
fn moments(ago: u64) -> (SystemTime, SystemTime) {
    let now = SystemTime::now();
    let then = now.checked_sub(Duration::from_secs(ago));
    (now, then.unwrap_or(SystemTime::UNIX_EPOCH))
}

#[test]
fn a_row_tells_silence_output_and_failure_apart() {
    let (now, then) = moments(12);
    let silent = row(Some(3300), Heard::Nothing, now).text(120);
    assert_eq!(silent, format!(" shell 55m00s · no output yet · {LOOP}"));
    let error = Heard::Said(then, "SyntaxError: bad".to_owned());
    let error = row(Some(19_080), error, now).text(120);
    assert_eq!(
        error,
        format!(" shell 5h18m · 12s ago: SyntaxError: bad · {LOOP}")
    );
    let failing = Row {
        command: String::new(),
        ..row(Some(60), Heard::Failing(then, "HTTP 401".to_owned()), now)
    };
    assert_eq!(
        failing.text(120),
        " shell 1m00s · failing for 12s: HTTP 401"
    );
    let queued = row(None, Heard::Nothing, now).text(120);
    assert_eq!(queued, format!(" shell not started · {LOOP}"));
}

#[test]
fn a_narrow_row_keeps_the_clock_and_what_was_heard() {
    let (now, then) = moments(20);
    let line = "in_progress 9/11 jobs, 0 failed, and a tail far too long for the row";
    let row = row(Some(2040), Heard::Said(then, line.to_owned()), now);
    for width in 0..=80 {
        let text = row.text(width);
        assert!(text.width() <= width, "{width}: {text}");
    }
    let text = row.text(60);
    assert!(
        text.starts_with(" shell 34m00s · 20s ago: in_progress"),
        "{text}"
    );
    assert!(text.contains(" · until"), "{text}");
}

/// An app with the terminal view and the rows, whose shown agent ended its
/// turn with `count` calls of a tool that never answers in the background,
/// and those calls.
fn waiting(count: usize) -> Option<(App, Receiver<()>, Vec<Entity>)> {
    let mut replies: Vec<_> = (0..count)
        .map(|n| {
            calls(
                &format!("c{n}"),
                "wait",
                json!({ "command": format!("job {n}") }),
            )
        })
        .collect();
    replies.push(reply("Waiting."));
    let model = Model::from_stream_turns(replies);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(Settings::default())
        .insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(TuiTestScreen::new(80, 24))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_plugins(NudgePlugin {
            after: Duration::ZERO,
        })
        .add_open_tool(
            "wait",
            "Wait.",
            ToolOptions::default(),
            |_: On<ToolCalled<serde_json::Value>>| {},
        );
    tui_view(&mut app);
    show(&mut app);
    let agent = spawn_root(app.world_mut(), ModelChoice("test/model".into())).id();
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(agent);
    app.world_mut()
        .trigger(Deliver::new(agent, "Wait.", DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let world = app.world_mut();
    let mut open = world.query_filtered::<(Entity, &ToolRequest), With<Detached>>();
    let mut open: Vec<_> = open
        .iter(world)
        .map(|(call, request)| (command(request), call))
        .collect();
    open.sort();
    let open: Vec<_> = open.into_iter().map(|(_, call)| call).collect();
    for call in &open {
        started(&mut app, *call, 0);
    }
    (open.len() == count).then_some((app, wakes, open))
}

/// Makes `call` one that started `ago` seconds ago.
fn started(app: &mut App, call: Entity, ago: u64) {
    let at = SystemTime::now().checked_sub(Duration::from_secs(ago));
    let at = at.unwrap_or(SystemTime::UNIX_EPOCH);
    app.world_mut().entity_mut(call).insert(Started { at });
}

/// How many panels of rows keep the loop awake.
fn awake(world: &mut World) -> usize {
    world.query::<(&Rows, &KeepAwake)>().iter(world).count()
}

/// The rows of the screen that hold `text`, after a frame.
fn drawn(app: &mut App, text: &str) -> Vec<String> {
    app.update();
    let rows = app.world().resource::<TuiTestScreen>().rows();
    rows.into_iter().filter(|row| row.contains(text)).collect()
}

#[test]
fn each_background_call_has_its_own_clock_and_output() {
    let (mut app, _wakes, open) = need!(waiting(2));
    let [first, second] = open.as_slice() else {
        return;
    };
    started(&mut app, *first, 60);
    started(&mut app, *second, 7200);
    let error = ToolProgress("SyntaxError: bad".to_owned());
    app.world_mut().entity_mut(*first).insert(error);

    let rows = drawn(&mut app, " · job ");
    let [oldest, newest] = rows.as_slice() else {
        assert_eq!(rows.len(), 2, "{rows:?}");
        return;
    };
    assert!(
        oldest.contains("wait 2h00m · no output yet · job 1"),
        "{rows:?}"
    );
    assert!(
        newest.contains("wait 1m0") && newest.contains("ago: SyntaxError: bad · job 0"),
        "{rows:?}"
    );

    // The rows go with their calls, and the loop sleeps again.
    let world = app.world_mut();
    assert_eq!(awake(world), 1);
    for call in &open {
        world
            .entity_mut(*call)
            .insert(Outcome::answered(ToolResult::success("done".into())));
    }
    assert_eq!(drawn(&mut app, "no output yet"), Vec::<String>::new());
    assert_eq!(awake(app.world_mut()), 0);
}

#[test]
fn many_background_calls_take_a_bounded_height() {
    let (mut app, _wakes, _) = need!(waiting(6));
    assert_eq!(drawn(&mut app, "no output yet").len(), 4);
    assert_eq!(drawn(&mut app, "2 more in the background").len(), 1);
}

#[test]
fn another_agents_background_calls_are_not_shown() {
    let (mut app, _wakes, _) = need!(waiting(1));
    assert_eq!(drawn(&mut app, "no output yet").len(), 1);
    let other = spawn_root(app.world_mut(), ()).id();
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(other);
    assert_eq!(drawn(&mut app, "no output yet"), Vec::<String>::new());
}

#[test]
fn what_an_agent_waits_on_has_a_row_too() {
    let (mut app, _wakes, _) = need!(waiting(1));
    let agent = need!(app.world().resource::<ShownAgent>().0);
    let (_, then) = moments(400);
    let waited = Waited {
        label: "CI".to_owned(),
        since: then,
        heard: Heard::Said(SystemTime::now(), "in_progress\n9/11 jobs".to_owned()),
    };
    app.world_mut().spawn((waited, ForAgent(agent)));
    let rows = drawn(&mut app, "ago: in_progress 9/11 jobs");
    assert!(
        rows.len() == 1 && rows.iter().all(|row| row.contains(" CI 6m")),
        "{rows:?}"
    );
}

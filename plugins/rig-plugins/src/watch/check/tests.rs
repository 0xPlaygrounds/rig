use rig_core::Model;
use rig_harness::rig_tools::Shell;
use rig_harness_test_support::{MemoryStore, calls, reply, run_until, scratch_dir};

use super::super::tests::{later, settle, start};
use super::*;

fn lines(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|line| (*line).to_owned()).collect()
}

fn check(until: &[&str], pending: &[&str]) -> Check {
    Check {
        label: "deploy".to_owned(),
        until: lines(until),
        pending: lines(pending),
        ..Check::default()
    }
}

/// What `check` says to runs 45 seconds apart from the time 1000: a line it
/// printed, or why it failed.
fn takes(check: &mut Check, runs: &[Result<&str, &str>]) -> Vec<Option<News>> {
    let mut at = 1000;
    let mut take = |run: &Result<&str, &str>| {
        let news = check.take(run.map(str::to_owned).map_err(str::to_owned), at);
        at += EVERY;
        news
    };
    runs.iter().map(|run| take(run)).collect()
}

#[test]
fn a_listed_line_ends_the_wait_only_as_the_whole_first_line() {
    let mut run = check(&["completed"], &["in_progress"]);
    let said = takes(
        &mut run,
        &[
            Ok("in_progress\ncompleted"),
            Ok("not completed"),
            Ok("in_progress"),
            Ok("completed\nfailure"),
        ],
    );
    assert_eq!(said, [None, None, None, Some(News::Ended)]);
    assert!(
        run.message(News::Ended, 1200)
            .ends_with("Ended: deploy\ncompleted\nfailure")
    );
}

#[test]
fn an_unlisted_line_is_told_once_when_it_stays() {
    let mut deploy = check(&["live"], &["building"]);
    let said = takes(
        &mut deploy,
        &[
            Ok("building"),
            Ok("<html>"),
            Ok("building"),
            Ok("verifying"),
            Ok("verifying"),
            Ok("verifying"),
            Ok("rolled_back"),
            Ok("rolled_back"),
        ],
    );
    let told = Some(News::Unlisted);
    assert_eq!(said, [None, None, None, None, told, None, None, told]);
}

#[test]
fn without_waiting_lines_any_other_line_waits() {
    let mut queue = check(&["0"], &[]);
    let said = takes(&mut queue, &[Ok("12"), Ok("12"), Ok("10"), Ok("0")]);
    assert_eq!(said, [None, None, None, Some(News::Ended)]);
}

#[test]
fn a_broken_check_is_told_once_an_outage() {
    let mut run = check(&["completed"], &["in_progress"]);
    let outage = [Err("HTTP 401"); 9];
    let told = |said: &[Option<News>]| said.iter().flatten().copied().collect::<Vec<_>>();
    let said = takes(&mut run, &outage);
    assert_eq!(told(&said), [News::Broken]);
    // Five minutes after the first failure, not before.
    assert_eq!(said.iter().position(Option::is_some), Some(7));
    assert!(
        run.status(1400).contains("HTTP 401"),
        "{}",
        run.status(1400)
    );

    assert!(told(&takes(&mut run, &[Ok("in_progress")])).is_empty());
    // An empty answer is no answer.
    assert_eq!(told(&takes(&mut run, &[Ok(" \n"); 9])), [News::Broken]);
}

/// An app whose agent armed a check of the file `state`, and how many times
/// its model was asked.
macro_rules! armed {
    ($dir:ident, $app:ident, $wakes:ident, $agent:ident, $model:ident, $store:ident) => {
        let state = $dir.join("state");
        assert!(std::fs::write(&state, "running\n").is_ok());
        let command = format!("cat '{}'", state.display());
        let arming = json!({ "add": [{
            "label": "job", "kind": "check", "check": command,
            "until": ["finished"], "while": ["running"],
        }] });
        let $model = Model::from_stream_turns([
            calls("w1", NAME, arming),
            reply("Armed."),
            reply("Seen."),
        ]);
        let $store = MemoryStore::default();
        let (mut $app, $wakes, $agent) = start(&$store, &$model);
        $app.add_tool(Shell::default());
        let ask = Deliver::new($agent, "Wait for the job.", DeliveryMode::Queue);
        $app.world_mut().trigger(ask);
        settle(&mut $app, &$wakes, $agent, &$model, 2);
    };
}

/// The agent's first check.
fn first(world: &World, agent: Entity) -> Option<&Check> {
    world.get::<Checking>(agent)?.checks.first()
}

/// Makes the agent's checks due.
fn due(app: &mut App, agent: Entity) {
    if let Some(mut checking) = app.world_mut().get_mut::<Checking>(agent) {
        checking.checks.iter_mut().for_each(|check| check.due = 0);
    }
}

#[cfg(unix)]
#[test]
fn a_check_runs_with_shell_and_wakes_its_agent_once() {
    let dir = scratch_dir("rig-watch-check-wakes");
    armed!(dir, app, wakes, agent, model, store);
    later(&mut app);
    run_until(&mut app, &wakes, |world| {
        first(world, agent).is_some_and(|check| check.said == "running")
    });
    assert_eq!(model.request_count(), 2, "waiting wakes nobody");

    // It goes on after a restart.
    drop(app);
    let (mut app, wakes, agent) = start(&store, &model);
    app.add_tool(Shell::default());
    assert!(first(app.world(), agent).is_some());
    assert!(std::fs::write(dir.join("state"), "finished\nexit code 3\n").is_ok());
    due(&mut app, agent);
    later(&mut app);
    settle(&mut app, &wakes, agent, &model, 3);
    let asked = format!("{:?}", model.requests().last());
    assert!(asked.contains("Ended: job"), "{asked}");
    assert!(asked.contains("exit code 3"), "{asked}");
    assert_eq!(first(app.world(), agent), None);
    later(&mut app);
    assert_eq!(model.request_count(), 3);
    std::fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn a_command_that_fails_is_broken_and_a_stop_ends_the_check() {
    let dir = scratch_dir("rig-watch-check-stop");
    armed!(dir, app, wakes, agent, model, store);
    assert!(std::fs::remove_file(dir.join("state")).is_ok());
    later(&mut app);
    run_until(&mut app, &wakes, |world| {
        first(world, agent).is_some_and(|check| check.bad > 0)
    });
    let why = first(app.world(), agent).map(|check| check.why.clone());
    assert!(
        why.as_ref().is_some_and(|why| why.contains("exit code 1")),
        "{why:?}"
    );

    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    assert_eq!(first(app.world(), agent), None);
    later(&mut app);
    assert_eq!(model.request_count(), 2, "a stop wakes nobody");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_check_needs_a_command_and_a_line_to_read() {
    let watch = |check: &str, until: &[&str]| Watch {
        kind: super::super::Kind::Check,
        check: check.to_owned(),
        until: lines(until),
        ..Watch::default()
    };
    assert_eq!(watch("true", &["done"]).refused(), None);
    assert!(watch("", &["done"]).refused().is_some());
    assert!(watch("true", &[]).refused().is_some());
}

/// A file watch saved before checks existed has none of their fields.
#[test]
fn a_file_watch_saved_without_a_checks_fields_is_restored() {
    let mut saved = bevy_reflect::structs::DynamicStruct::default();
    saved.insert("label", "report".to_owned());
    saved.insert("kind", super::super::Kind::Exists);
    saved.insert("path", "/work/report".to_owned());
    saved.insert("text", String::new());
    let watch = Watch {
        label: "report".to_owned(),
        path: "/work/report".to_owned(),
        ..Watch::default()
    };
    assert_eq!(Watch::from_reflect(&saved), Some(watch));
}

use super::PluginProfilerPlugin;
use crate::kit::{Companion, Kit, Reply, Run, Until, What, count, json};

fn kit(name: &str) -> Kit {
    Kit::new(name).plugin::<PluginProfilerPlugin>()
}

/// What `/perf` tells.
#[track_caller]
fn perf(run: &mut Run) -> Vec<String> {
    let before = run.notices().len();
    run.say("/perf");
    let notices = run.notices();
    assert_eq!(notices.len(), before + 1, "{notices:?}");
    let text = notices.last().cloned().unwrap_or_default();
    text.lines().map(str::to_owned).collect()
}

/// The start of the line about `who`: its total time.
fn total(lines: &[String], who: &str) -> Option<String> {
    let start = format!("{who}: ");
    let line = lines.iter().find_map(|line| line.strip_prefix(&start))?;
    line.split(" (").next().map(str::to_owned)
}

fn slow() -> Companion {
    Companion::holds("slow", What::Requests, Until::Millis(300))
}

fn shell() -> Reply {
    Reply::calls("shell", json!({ "command": "rm x" }))
}

#[test]
fn a_two_at_once() {
    let slower = Companion::holds("slower", What::Requests, Until::Millis(500));
    let mut run = kit("p06-a").with(slow()).with(slower).start();
    run.will("own", [Reply::says("hello")]);
    run.say("hi");
    run.wait(1);
    assert_eq!(run.turns(), ["answered"]);
    let lines = perf(&mut run);
    assert_eq!(total(&lines, "slow").as_deref(), Some("300 ms"));
    assert_eq!(total(&lines, "slower").as_deref(), Some("500 ms"));
    // Free: how often, and what waited longest.
    let slow = "slow: 300 ms (1x), at most 300 ms (a model request)";
    assert!(lines.iter().any(|line| line == slow), "{lines:?}");
    // Free: that it says so when the build does not count runs.
    let last = lines.last().map(String::as_str);
    assert!(last.is_some_and(|line| line.contains("not measured in this build")));
}

#[test]
fn b_the_users_time() {
    let kit = kit("p06-b").at_once("shell", |_| "ok".to_owned());
    let mut run = kit.with(Companion::asks("careful", "shell", "")).start();
    run.will("own", [shell(), Reply::says("done")]);
    run.say("clean up");
    run.wait(5);
    run.choose("Yes");
    assert_eq!(run.turns(), ["answered"]);
    let told = run.notices();
    let lines = perf(&mut run);
    assert_eq!(total(&lines, "the user").as_deref(), Some("5000 ms"));
    assert_eq!(total(&lines, "careful"), None);
    // Free: nobody is named as slow.
    assert_eq!(told, Vec::<String>::new());
}

#[test]
fn c_named_once() {
    let kit = kit("p06-c").at_once("shell", |_| "ok".to_owned());
    let mut run = kit.with(slow()).start();
    for _ in 0..2 {
        run.will("own", [shell(), shell(), shell(), Reply::says("done")]);
        run.say("work");
        run.wait(3);
    }
    assert_eq!(run.turns(), ["answered", "answered"]);
    // Free: once in the session.
    assert_eq!(run.told("slow kept a turn waiting"), 1);
    let lines = perf(&mut run);
    assert_eq!(total(&lines, "slow").as_deref(), Some("2400 ms"));
}

#[test]
fn d_stopped_while_waiting() {
    let lock = Companion::holds("lock", What::Calls("shell"), Until::Never);
    let mut run = kit("p06-d").with(lock).start();
    run.will("own", [shell()]);
    run.say("clean up");
    run.wait_ms(200);
    // While it waits, up to now.
    assert_eq!(total(&perf(&mut run), "lock").as_deref(), Some("200 ms"));
    run.stop();
    let lines = perf(&mut run);
    assert_eq!(total(&lines, "lock").as_deref(), Some("200 ms"));
    run.wait(5);
    assert_eq!(perf(&mut run), lines);
}

#[test]
fn results_and_ends_wait_too_and_a_reset_forgets() {
    let checks = Companion::holds("checks", What::Results("shell"), Until::Millis(400));
    let lingers = Companion::holds("lingers", What::Ends, Until::Millis(200));
    let kit = kit("p06-others").at_once("shell", |_| "ok".to_owned());
    let mut run = kit.with(checks).with(lingers).start();
    run.will("own", [shell(), Reply::says("done")]);
    run.say("work");
    run.wait(1);
    assert_eq!(run.turns(), ["answered"]);
    let lines = perf(&mut run);
    assert_eq!(total(&lines, "checks").as_deref(), Some("400 ms"));
    assert_eq!(total(&lines, "lingers").as_deref(), Some("200 ms"));
    // Free: what waited, and the reset.
    assert!(lines.iter().any(|line| line.ends_with("(a tool result)")));
    assert!(
        lines
            .iter()
            .any(|line| line.ends_with("(the end of a turn)"))
    );
    run.say("/perf reset");
    assert_eq!(total(&perf(&mut run), "checks"), None);
    assert_eq!(total(&perf(&mut run), "lingers"), None);
}

#[test]
fn a_call_sent_again_is_no_plugins_wait() {
    let mut run = kit("p06-retry").start();
    run.will("own", [Reply::overloaded(), Reply::says("hello")]);
    run.say("hi");
    run.wait(3);
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(perf(&mut run).len(), 2);
    assert_eq!(run.told("No plugin kept a turn waiting"), 1);
}

#[test]
fn it_only_watches() {
    let story = |name: &str, watched: bool| {
        let mut kit = Kit::new(name).with(slow());
        if watched {
            kit = kit.plugin::<PluginProfilerPlugin>();
        }
        let mut run = kit.start();
        run.will("own", [shell(), Reply::says("done")]);
        run.say("work");
        run.wait(1);
        if watched {
            perf(&mut run);
        }
        run.finish("shell", "ok");
        run.wait(1);
        run.will("own", [Reply::says("bye")]);
        run.say("thanks");
        run.wait(1);
        let calls = run.started("shell");
        (run.asked("own"), calls, run.conversation())
    };
    let watched = story("p06-watched", true);
    assert_eq!((watched.0.len(), watched.1.len()), (3, 1));
    assert_eq!(count(&watched.2, "/perf"), 0);
    assert_eq!(watched, story("p06-unwatched", false));
}

use std::cell::Cell;

// The app, only to add a plugin to it.
use rig_harness::App;

use super::SessionReplayPlugin;
use crate::kit::{Companion, Ended, Kit, Line, Reply, Run, count, json};
use crate::p01_auto_continue::AutoContinuePlugin;

fn start(name: &str) -> Run {
    Kit::new(name).plugin::<SessionReplayPlugin>().start()
}

/// Starts with what `add` adds, which the replays do without.
fn then_only(name: &str, add: impl Fn(&mut App) + 'static) -> Run {
    let first = Cell::new(true);
    let kit = Kit::new(name).plugin::<SessionReplayPlugin>();
    let add = move |app: &mut App| {
        if first.replace(false) {
            add(app);
        }
    };
    kit.setup(add).start()
}

fn write() -> Reply {
    Reply::calls("write", json!({ "path": "a.txt", "content": "x" }))
}

fn grep() -> Reply {
    Reply::calls("grep", json!({ "query": "x" }))
}

/// A turn that wrote `x` to `a.txt`, after which the file is gone.
fn recorded(name: &str) -> Run {
    let mut run = start(name);
    run.will("own", [write(), Reply::says("done")]);
    run.say("write it");
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.file("a.txt").as_deref(), Some("x"));
    run.remove_file("a.txt");
    run
}

/// Quits, and replays the session on what `change` makes of the kit; its
/// conversation, how the replay ended, and what it told.
#[track_caller]
fn replay(run: &mut Run, change: impl FnOnce(Kit) -> Kit) -> (Vec<Line>, Ended, String) {
    let conversation = run.conversation();
    run.quit();
    let session = run.session();
    replay_of(run, &session, change);
    let ended = run.ended();
    assert!(ended.is_some(), "the replay does not end");
    let ended = ended.unwrap_or(Ended {
        success: false,
        why: String::new(),
    });
    (conversation, ended, run.notices().join("\n"))
}

fn replay_of(run: &mut Run, session: &str, change: impl FnOnce(Kit) -> Kit) {
    run.new_session(|kit| change(kit.option("replay", Some(session))));
}

/// Replays the session as it was, which must come to the same and ask no
/// model; what it told.
#[track_caller]
fn replays(run: &mut Run) -> String {
    let asked = run.asked("own").len();
    let (conversation, ended, told) = replay(run, |kit| kit);
    assert!(ended.success, "{told}");
    assert!(told.contains("the same conversation"), "{told}");
    assert_eq!(run.conversation(), conversation);
    assert_eq!(run.asked("own").len(), asked);
    told
}

#[test]
fn a_clean() {
    let mut run = recorded("p10-a");
    let told = replays(&mut run);
    assert_eq!(run.file("a.txt"), None);
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.started("write").len(), 1);
    // Free: how many calls it says.
    assert!(told.contains("2 model calls and 1 tool calls"), "{told}");
}

#[test]
fn b_todays_rules_ask() {
    let mut run = recorded("p10-b");
    let careful = Companion::asks("careful", "write", "");
    let (conversation, ended, _) = replay(&mut run, |kit| kit.with(careful));
    assert!(run.questions().is_empty());
    assert!(ended.success);
    assert_eq!(run.conversation(), conversation);
    assert_eq!(run.file("a.txt"), None);
    assert!(!run.transcript().contains("the user is asked"));
}

#[test]
fn todays_rules_refuse() {
    let mut run = recorded("p10-refuse");
    let strict = Companion::refuses("strict", "write", "");
    let (conversation, ended, _) = replay(&mut run, |kit| kit.with(strict));
    assert!(ended.success);
    assert_eq!(run.conversation(), conversation);
}

#[test]
fn c_a_changed_prompt() {
    let mut run = recorded("p10-c");
    let french = "Always answer in French.";
    let (_, ended, told) = replay(&mut run, |kit| kit.instructions(french));
    assert!(!ended.success);
    assert!(told.contains("Request 1 is not"), "{told}");
    // Free: it shows the line, and goes no further.
    assert!(told.contains("system prompt:"), "{told}");
    assert!(told.contains("+ Always answer in French."), "{told}");
    assert!(!told.contains("Request 2"));
    assert_eq!(count(&run.conversation(), "a.txt"), 0);
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.started("write").len(), 1);
}

#[test]
fn d_a_killed_session() {
    let mut run = start("p10-d");
    run.will("own", [write()]);
    run.say("write it");
    assert_eq!(run.waiting("own"), 1);
    run.remove_file("a.txt");
    let session = run.session();
    run.kill();
    replay_of(&mut run, &session, |kit| kit);
    assert_eq!(run.ended().map(|ended| ended.success), Some(false));
    assert_eq!(run.told("Request 2 has no answer"), 1);
    // The first request and its call were replayed.
    assert_eq!(count(&run.conversation(), "write"), 3);
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.started("write").len(), 1);
    assert_eq!(run.file("a.txt"), None);
}

#[test]
fn refused_failed_and_stopped_calls_end_as_they_did() {
    let strict = Companion::refuses("strict", "shell", "push");
    let mut run = then_only("p10-outcomes", move |app| {
        app.add_plugins(strict.clone());
    });
    let shell = |command: &str| Reply::calls("shell", json!({ "command": command }));
    run.will("own", [shell("git push"), shell("make"), shell("sleep")]);
    run.say("ship it");
    run.fail_call("shell", "no rule");
    run.stop();
    run.will("own", [Reply::says("fine")]);
    run.say("leave it");
    replays(&mut run);
    assert_eq!(run.started("shell").len(), 2);
    let conversation = run.conversation();
    assert_eq!(count(&conversation, "strict refuses it"), 1);
    assert_eq!(count(&conversation, "no rule"), 1);
    assert_eq!(count(&conversation, "sleep"), 2);
}

#[test]
fn a_reply_stopped_on_the_way_and_a_failure_are_replayed() {
    let mut run = start("p10-stopped");
    run.say("a plan?");
    run.stream("own", "The plan is");
    run.stop();
    run.say("go on");
    run.reply("own", Reply::overloaded());
    run.wait(3);
    run.reply("own", Reply::says("to wait"));
    run.say("and?");
    run.reply("own", Reply::refused("no credit"));
    assert_eq!(count(&run.conversation(), "The plan is"), 1);
    replays(&mut run);
}

#[test]
fn messages_keep_their_place() {
    let mut run = start("p10-messages");
    run.say("look");
    run.say("only at src");
    run.reply("own", Reply::says("looking"));
    run.reply("own", grep());
    run.queue("then the docs");
    run.finish("grep", "one");
    run.reply("own", Reply::says("src is done"));
    run.reply("own", Reply::says("docs are done"));
    run.will("own", [Reply::says("bye")]);
    run.say("thanks");
    assert_eq!(run.asked("own").len(), 5);
    replays(&mut run);
    assert_eq!(run.turns(), ["answered", "answered"]);
}

/// A receipt names a call by its effect's id, which each run gives anew, so
/// such a session does not replay clean, and the replay says so.
#[test]
fn a_call_left_in_the_background_differs_and_is_told() {
    let mut run = start("p10-background");
    run.say("look");
    run.reply("own", grep());
    run.say("hurry");
    run.reply("own", Reply::says("waiting for it"));
    run.finish("grep", "one");
    run.reply("own", Reply::says("done"));
    let (_, ended, told) = replay(&mut run, |kit| kit);
    assert!(!ended.success);
    assert!(told.contains("Request 2 is not"), "{told}");
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(run.started("grep").len(), 1);
}

#[test]
fn identical_calls_get_their_own_results() {
    let mut run = start("p10-identical");
    run.will("own", [grep().call("grep", json!({ "query": "x" }))]);
    run.say("look twice");
    run.finish("grep", "one");
    run.finish("grep", "two");
    run.reply("own", Reply::says("done"));
    replays(&mut run);
    let conversation = run.conversation().into_iter();
    let results = conversation.filter(|line| line.who == "result");
    let results: Vec<_> = results.map(|line| line.text).collect();
    assert_eq!(results, ["one", "two"]);
}

#[test]
fn what_is_left_over_is_a_failure() {
    // Recorded with a plugin that asks for the rest of a cut reply.
    let mut run = then_only("p10-left", |app| {
        app.add_plugins(AutoContinuePlugin);
    });
    run.will("own", [Reply::says("one, ").cut(), Reply::says("two")]);
    run.say("count");
    assert_eq!(count(&run.conversation(), "one, two"), 1);
    let (_, ended, told) = replay(&mut run, |kit| kit);
    assert!(!ended.success);
    assert!(
        told.contains("Left over in the record: 1 model calls"),
        "{told}"
    );
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn the_recorded_session_stays_as_it_was() {
    let mut run = recorded("p10-twice");
    let conversation = run.conversation();
    run.quit();
    let session = run.session();
    for _ in 0..2 {
        replay_of(&mut run, &session, |kit| kit);
        assert_eq!(run.ended().map(|ended| ended.success), Some(true));
        assert_eq!(run.conversation(), conversation);
        run.quit();
    }
}

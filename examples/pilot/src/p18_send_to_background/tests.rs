use super::SendToBackgroundPlugin;
use crate::kit::{Companion, Kit, Reply, Run, State, count, json};

fn kit(name: &str) -> Kit {
    Kit::new(name)
        .plugin::<SendToBackgroundPlugin>()
        .reminds_after(60)
}

fn shell(command: &str) -> Reply {
    Reply::calls("shell", json!({ "command": command }))
}

/// `make` runs, and the user sent it to the background.
fn sent(name: &str) -> Run {
    let mut run = kit(name).start();
    run.will("own", [shell("make")]);
    run.say("build it");
    assert_eq!(run.asked("own").len(), 1);
    run.say("/background");
    assert_eq!(run.asked("own").len(), 2);
    run
}

/// The same, once the model answered and its turn ended.
fn idle(name: &str) -> Run {
    let mut run = sent(name);
    run.reply("own", Reply::says("meanwhile, the docs"));
    assert_eq!(run.turns(), ["answered"]);
    run
}

fn result(run: &Run, call: &str) -> String {
    let asked = run.last_asked("own");
    let line = asked.result_of(call);
    line.map(|line| line.text.clone()).unwrap_or_default()
}

#[test]
fn a_go_on_result_later() {
    let mut run = sent("p18-a");
    let text = result(&run, "make");
    assert!(text.contains("continues in the background"), "{text}");
    assert!(text.contains("will arrive"), "{text}");
    run.reply("own", Reply::says("meanwhile, the docs"));
    assert_eq!(run.turns(), ["answered"]);
    run.finish("shell", "ok, built");
    // Free: it starts a turn, with a message of its own.
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(run.last_asked("own").count("ok, built"), 1);
    assert_eq!(run.started("shell").len(), 1);
    run.reply("own", Reply::says("it is built"));
    assert_eq!(run.turns(), ["answered", "answered"]);
    assert_eq!(count(&run.conversation(), "ok, built"), 1);
}

#[test]
fn a_two_calls_each_have_their_result() {
    let mut run = kit("p18-a-two").start();
    let query = |query: &str| json!({ "query": query });
    let both = Reply::calls("grep", query("one")).call("grep", query("two"));
    run.will("own", [both]);
    run.say("look");
    run.finish_about("grep", "one", Ok("first find"));
    run.say("/background");
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(result(&run, "one"), "first find");
    assert!(result(&run, "two").contains("continues in the background"));
    run.finish("grep", "second find");
    run.reply("own", Reply::says("one so far"));
    run.reply("own", Reply::says("both"));
    assert_eq!(count(&run.conversation(), "first find"), 1);
    assert_eq!(count(&run.conversation(), "second find"), 1);
    assert_eq!(run.started("grep").len(), 2);
}

#[test]
fn b_still_waiting_for_approval() {
    let ask = Companion::asks("careful", "shell", "rm");
    let mut run = kit("p18-b").with(ask).start();
    run.will("own", [shell("rm x")]);
    run.say("clean up");
    run.say("/background");
    assert!(result(&run, "rm x").contains("has not started"));
    assert_eq!(run.questions().len(), 1);
    assert!(run.started("shell").is_empty());
    run.reply("own", Reply::says("meanwhile"));
    run.choose("Yes");
    assert_eq!(run.started("shell").len(), 1);
    run.finish("shell", "removed it");
    assert_eq!(run.last_asked("own").count("removed it"), 1);
    assert_eq!(run.started("shell").len(), 1);
}

#[test]
fn b_a_call_behind_another_keeps_its_place() {
    let mut run = kit("p18-b-behind").start();
    let second = json!({ "command": "test" });
    run.will("own", [shell("make").call("shell", second)]);
    run.say("build and test");
    run.say("/background");
    assert!(result(&run, "make").contains("continues"));
    assert!(result(&run, "test").contains("has not started"));
    assert_eq!(run.started("shell").len(), 1);
    run.reply("own", Reply::says("meanwhile"));
    run.finish("shell", "built");
    assert_eq!(run.started("shell").len(), 2);
    run.finish("shell", "all pass");
    run.reply("own", Reply::says("built"));
    assert_eq!(run.last_asked("own").count("all pass"), 1);
    assert_eq!(run.started("shell").len(), 2);
}

#[test]
fn c_wait() {
    let mut run = kit("p18-c").start();
    run.will("own", [shell("make")]);
    run.say("build it");
    run.say("/wait");
    run.wait(120);
    // Free: no reminder.
    assert_eq!(run.asked("own").len(), 1);
    run.finish("shell", "ok, built");
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(result(&run, "make"), "ok, built");
}

#[test]
fn c_the_user_still_gets_through() {
    let mut run = kit("p18-c-user").start();
    run.will("own", [shell("make")]);
    run.say("build it");
    run.say("/wait");
    run.say("how is it going?");
    // Free: the user's words end the wait.
    assert_eq!(run.last_asked("own").count("how is it going?"), 1);
}

#[test]
fn d_stopped() {
    let mut run = idle("p18-d");
    run.stop();
    assert_eq!(run.cancelled("shell"), 1);
    assert_eq!(run.asked("own").len(), 2);
    assert!(!run.busy());
    run.say("hi");
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(run.last_asked("own").count("was stopped"), 1);
    let last = run.last_asked("own").messages.pop();
    assert_eq!(last.map(|line| line.text), Some("hi".to_owned()));
}

#[test]
fn nothing_to_send_is_said_and_changes_nothing() {
    let mut run = kit("p18-none").start();
    // Free, all of it.
    run.say("/background");
    assert_eq!(run.told("No call is running"), 1);
    assert!(run.asked("own").is_empty() && run.conversation().is_empty());
    run.will("own", [shell("make")]);
    run.say("build it");
    run.say("/background");
    run.say("/background");
    assert_eq!(run.told("No call is running"), 2);
    assert_eq!(run.asked("own").len(), 2);
    // Nor does the app remind of it.
    run.reply("own", Reply::says("meanwhile"));
    run.wait(120);
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn the_list_names_what_runs() {
    let mut run = kit("p18-list").start();
    // Free, all of it.
    run.say("/background list");
    assert_eq!(run.told("No call is in the background"), 1);
    run.will("own", [shell("make")]);
    run.say("build it");
    run.say("/background");
    run.wait(30);
    run.say("/background list");
    assert_eq!(run.told("shell {\"command\":\"make\"}: 30 s"), 1);
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn after_a_restart_no_call_runs_again() {
    let mut run = idle("p18-restart");
    run.kill();
    run.restart();
    assert_eq!(run.asked("own").len(), 2);
    run.say("and?");
    let states: Vec<_> = run.started("shell").into_iter().map(|it| it.1).collect();
    assert_eq!(states, [State::Lost]);
    assert_eq!(run.last_asked("own").count("finished:"), 0);
    assert!(result(&run, "make").contains("Not finished yet"));
}

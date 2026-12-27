use super::CrashResumePlugin;
use crate::kit::{Kit, Reply, Run, State, count, json};

const UNKNOWN: &str = "may or may not have completed";

fn kit(name: &str) -> Kit {
    let kit = Kit::new(name).plugin::<CrashResumePlugin>();
    kit.file("notes", "buy milk")
}

fn shell(command: &str) -> Reply {
    Reply::calls("shell", json!({ "command": command }))
}

/// Started again after a kill in the third call of a reply.
fn after_calls(name: &str) -> Run {
    let mut run = kit(name).start();
    let reply = Reply::calls("read", json!({ "path": "notes" }));
    let reply = reply.call("shell", json!({ "command": "one" }));
    run.will("own", [reply.call("shell", json!({ "command": "two" }))]);
    run.say("do the work");
    run.finish("shell", "did one");
    assert_eq!(run.started("shell").len(), 2);
    run.kill();
    run.restart();
    run
}

/// Started again after a kill while the model streamed `The plan is`.
fn after_words(name: &str) -> Run {
    let mut run = kit(name).start();
    run.say("make a plan");
    run.stream("own", "The plan is");
    run.wait(1);
    run.kill();
    run.restart();
    run
}

/// How many questions are open, with no more requests than `asked`.
#[track_caller]
fn waits(run: &mut Run, asked: usize) {
    run.wait(20);
    assert_eq!(run.questions().len(), 1);
    assert_eq!(run.asked("own").len(), asked);
}

/// Checks that the last request tells how the three calls went.
#[track_caller]
fn tells_the_calls(run: &Run) {
    let asked = run.last_asked("own");
    let of = |call: &str| asked.result_of(call).map(|line| line.text.clone());
    assert!(of("read").is_some_and(|text| text.contains("buy milk")));
    assert_eq!(of("one").as_deref(), Some("did one"));
    // Free: the words.
    assert!(of("two").is_some_and(|text| text.contains(UNKNOWN)));
}

#[test]
fn a_continue() {
    let mut run = after_calls("p09-a");
    waits(&mut run, 1);
    let shown = run.conversation();
    assert_eq!(count(&shown, "buy milk"), 1);
    assert_eq!(count(&shown, "did one"), 1);
    assert_eq!(count(&shown, UNKNOWN), 1);
    // Free: the choices.
    let choices = run.question().choices;
    let choices: Vec<_> = choices.iter().map(|it| it.text.as_str()).collect();
    assert_eq!(choices, ["Continue", "Discard", "Leave"]);
    run.choose("Continue");
    assert!(run.questions().is_empty());
    assert_eq!(run.asked("own").len(), 2);
    tells_the_calls(&run);
    run.reply("own", Reply::says("all done"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.started("shell").len(), 2);
}

#[test]
fn b_discard() {
    let mut run = after_words("p09-b");
    waits(&mut run, 1);
    assert!(run.sees("The plan is"));
    run.choose("Discard");
    assert!(run.questions().is_empty() && !run.busy());
    assert_eq!(run.input(), "make a plan");
    assert!(run.conversation().is_empty());
    run.say("something else");
    assert_eq!(run.asked("own").len(), 2);
    let asked = run.last_asked("own");
    assert!(asked.has("something else"));
    assert!(!asked.has("make a plan") && !asked.has("The plan is"));
}

#[test]
fn c_leave_then_a_message() {
    let mut run = after_calls("p09-c");
    let before = run.conversation();
    run.choose("Leave");
    assert!(run.questions().is_empty());
    assert_eq!(run.conversation(), before);
    run.say("hello");
    // Free: that it is asked again.
    waits(&mut run, 1);
    run.choose("Continue");
    assert_eq!(run.asked("own").len(), 2);
    tells_the_calls(&run);
    run.reply("own", Reply::says("all done"));
    while run.waiting("own") > 0 {
        run.reply("own", Reply::says("hello to you"));
    }
    assert!(!run.busy());
    assert_eq!(run.last_asked("own").count("hello"), 1);
    assert_eq!(run.started("shell").len(), 2);
}

#[test]
fn d_a_later_request() {
    let mut run = kit("p09-d").start();
    run.will("own", [shell("one")]);
    run.say("do the work");
    run.finish("shell", "did one");
    run.stream("own", "Now I ");
    run.wait(1);
    run.stream("own", "will");
    run.wait(1);
    run.kill();
    run.restart();
    assert!(run.sees("Now I will"));
    waits(&mut run, 2);
    run.choose("Continue");
    assert_eq!(run.asked("own").len(), 3);
    let asked = run.last_asked("own");
    let one = asked.result_of("one").map(|line| line.text.as_str());
    assert_eq!(one, Some("did one"));
    // Free: the text is kept.
    assert_eq!(asked.count("Now I will"), 1);
    // The text is no whole reply: the turn ends with the next one.
    assert!(run.busy());
    run.reply("own", Reply::says("go on working"));
    // Free: the same turn goes on.
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(count(&run.conversation(), "Now I will"), 1);
}

#[test]
fn what_never_started_or_only_reads_is_not_run() {
    let mut run = kit("p09-not-run").start();
    let more =
        |reply: Reply, tool: &str, key: &str, text: &str| reply.call(tool, json!({ key: text }));
    let greps = Reply::calls("grep", json!({ "query": "milk" }));
    let reply = more(greps, "shell", "command", "later");
    run.will("own", [reply]);
    run.say("do the work");
    assert_eq!(run.started("grep").len(), 1);
    assert!(run.started("shell").is_empty());
    run.kill();
    run.restart();
    run.choose("Continue");
    let asked = run.last_asked("own");
    for call in ["milk", "later"] {
        // Free: the words.
        let said = asked
            .result_of(call)
            .map(|line| line.text.contains("not run"));
        assert_eq!(said, Some(true), "{call}");
    }
    let lost = ("{\"query\":\"milk\"}".to_owned(), State::Lost);
    assert_eq!(run.started("grep"), [lost]);
    assert!(run.started("shell").is_empty());
}

#[test]
fn discard_keeps_the_files_and_what_came_before() {
    let mut run = kit("p09-files").start();
    run.will("own", [Reply::says("hello yourself")]);
    run.say("good morning");
    let write = json!({ "path": "made", "content": "text" });
    run.will("own", [Reply::calls("write", write)]);
    run.say("make it");
    run.kill();
    run.restart();
    run.choose("Discard");
    assert_eq!(run.file("made").as_deref(), Some("text"));
    assert_eq!(run.input(), "make it");
    let kept = run.conversation();
    assert_eq!(kept.len(), 2);
    assert_eq!(count(&kept, "hello yourself"), 1);
    // It is over for good.
    run.kill();
    run.restart();
    assert!(run.questions().is_empty());
    assert_eq!(run.asked("own").len(), 3);
}

#[test]
fn a_turn_stopped_or_over_is_not_asked_about() {
    let mut run = kit("p09-over").start();
    run.say("stop this");
    run.stop();
    run.kill();
    run.restart();
    assert!(run.questions().is_empty() && !run.busy());
    run.will("own", [Reply::says("fine")]);
    run.say("answer this");
    run.kill();
    run.restart();
    assert!(run.questions().is_empty() && !run.busy());
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn the_question_outlives_a_crash_and_a_quit() {
    let mut run = after_calls("p09-again");
    // Free: all of it.
    run.kill();
    run.restart();
    waits(&mut run, 1);
    run.choose("Leave");
    run.say("hello");
    assert!(run.quit().success);
    run.restart();
    waits(&mut run, 1);
    run.choose("Continue");
    tells_the_calls(&run);
    run.reply("own", Reply::says("all done"));
    while run.waiting("own") > 0 {
        run.reply("own", Reply::says("hello to you"));
    }
    assert_eq!(run.last_asked("own").count("hello"), 1);
}

#[test]
fn nobody_there_goes_on() {
    for (name, words) in [("p09-nobody-calls", false), ("p09-nobody-words", true)] {
        let start = if words { after_words } else { after_calls };
        let mut run = start(name);
        assert_eq!(run.asked("own").len(), 1);
        run.kill();
        // Free: all of it.
        run.restart_with(Kit::nobody_there);
        assert!(run.questions().is_empty());
        assert_eq!(run.asked("own").len(), 2);
        let text = if words { "The plan is" } else { UNKNOWN };
        assert_eq!(run.last_asked("own").count(text), 1);
        run.reply("own", Reply::says("done"));
        assert_eq!(run.turns(), ["answered"]);
    }
}

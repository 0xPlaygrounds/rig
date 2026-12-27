use super::AutoContinuePlugin;
use crate::kit::{Kit, Line, Reply, Run, count, json};

fn start(name: &str) -> Run {
    Kit::new(name).plugin::<AutoContinuePlugin>().start()
}

fn file(path: &str) -> serde_json::Value {
    json!({ "path": path, "content": "text" })
}

/// What the model said in the conversation, one text per message.
fn said(run: &mut Run) -> Vec<String> {
    let lines = run.conversation().into_iter();
    let model = lines.filter(|line| line.who == "model");
    model.map(|Line { text, .. }| text).collect()
}

/// The files the calls of `write` that started name, in order.
fn written(run: &Run) -> Vec<String> {
    let calls = run.started("write").into_iter();
    let arguments = calls.map(|(json, _)| serde_json::from_str(&json).unwrap_or_default());
    let paths = arguments.map(|it: serde_json::Value| it.get("path").cloned());
    let paths = paths.map(|path| path.unwrap_or_default());
    paths
        .map(|path| path.as_str().unwrap_or_default().to_owned())
        .collect()
}

#[test]
fn a_joined_at_the_seam() {
    let mut run = start("p01-a");
    run.say("a plan?");
    run.reply("own", Reply::says("1. parse 2. val").cut());
    assert_eq!(run.asked("own").len(), 2);
    assert!(run.last_asked("own").has("1. parse 2. val"));
    assert!(run.busy() && said(&mut run).is_empty());
    run.reply("own", Reply::says("2. validate 3. run"));
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.turns(), ["answered"]);
    // Free: one message, and what is repeated appears once.
    assert_eq!(said(&mut run), ["1. parse 2. validate 3. run"]);
    // The next request reads as if the reply had come in one piece.
    run.say("go");
    let asked = run.last_asked("own");
    assert_eq!(asked.messages.len(), 3);
    assert_eq!(asked.count("validate"), 1);
}

#[test]
fn b_a_cut_call() {
    let mut run = start("p01-b");
    run.say("write both");
    let first = Reply::says("Both, then.").call("write", file("a.txt"));
    let cut = first.cut_in_call("write", "{\"path\":\"b.txt\",\"con");
    run.reply("own", cut);
    // Free: nothing runs before the whole reply is there.
    assert_eq!((run.file("a.txt"), run.file("b.txt")), (None, None));
    let asked = run.last_asked("own");
    assert!(asked.has("did not run"));
    // Free: it names the tool.
    assert!(asked.has("Your call to `write` was cut off"));
    run.reply("own", Reply::calls("write", file("b.txt")));
    assert_eq!(written(&run), ["a.txt", "b.txt"]);
    assert_eq!(run.file("a.txt").as_deref(), Some("text"));
    assert_eq!(run.file("b.txt").as_deref(), Some("text"));
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 3);
    for path in ["a.txt", "b.txt"] {
        let result = asked.result_of(path).map(|line| line.who.as_str());
        assert_eq!(result, Some("result"), "{path}");
    }
    run.reply("own", Reply::says("done"));
    assert_eq!(said(&mut run), ["Both, then.", "done"]);
}

#[test]
fn c_stopped_while_continuing() {
    let mut run = start("p01-c");
    run.say("write it");
    let reply = Reply::says("First the file.").call("write", file("a.txt"));
    run.reply("own", reply.cut());
    assert_eq!(run.waiting("own"), 1);
    run.stop();
    assert!(!run.busy());
    run.say("go on");
    assert_eq!(run.file("a.txt"), None);
    assert!(written(&run).is_empty());
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(asked.count("First the file."), 1);
    let unrun = asked.messages.iter().find(|it| it.text.contains("not run"));
    let unrun = unrun.map(|line| line.text.as_str()).unwrap_or_default();
    assert!(
        unrun.contains("write {") && unrun.contains("a.txt"),
        "{unrun}"
    );
    assert!(asked.before("First the file.", "did not run"));
    assert!(asked.before("did not run", "go on"));
}

#[test]
fn d_cut_too_often() {
    let mut run = start("p01-d");
    let pieces = ["one, ", "two, ", "three, ", "four, "];
    run.will("own", pieces.map(|piece| Reply::says(piece).cut()));
    run.say("count");
    // Free: how often it is continued.
    assert_eq!(run.asked("own").len(), 4);
    assert!(!run.busy());
    // Free: that it is one answer.
    assert_eq!(said(&mut run), ["one, two, three, four, "]);
    assert_eq!(run.told("not complete"), 1);
    assert_eq!(run.notices().len(), 1);
}

#[test]
fn a_call_cut_at_the_last_piece_is_dropped_and_the_model_learns_it() {
    let mut run = start("p01-last-cut");
    let first = Reply::says("one, ").call("write", file("a.txt")).cut();
    let last = Reply::says("four").cut_in_call("write", "{\"path\":\"b.txt\"");
    let middle = ["two, ", "three, "].map(|piece| Reply::says(piece).cut());
    run.will("own", [first]);
    run.will("own", middle);
    run.will("own", [last]);
    run.say("count and write");
    // Free: the complete call runs.
    assert_eq!(written(&run), ["a.txt"]);
    assert_eq!(run.told("not complete"), 1);
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 5);
    assert_eq!(asked.count("one, two, three, four"), 1);
    assert_eq!(asked.count("`write` was cut off and did not run"), 1);
    run.reply("own", Reply::says("again, then"));
    assert_eq!(run.turns(), ["answered"]);
}

#[test]
fn a_reply_that_ended_is_left_alone() {
    let mut run = start("p01-ended");
    let ends = [Reply::says("whole"), Reply::says("plain").without_reason()];
    run.will("own", ends);
    run.say("one");
    assert_eq!(run.asked("own").len(), 1);
    // Free: without a reason too.
    run.say("two");
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(said(&mut run), ["whole", "plain"]);
    assert!(run.notices().is_empty());
}

#[test]
fn every_piece_counts_towards_what_was_used() {
    let mut run = start("p01-used");
    let first = Reply::says("one, ").tokens(100, 7).cut();
    run.will("own", [first, Reply::says("two").tokens(110, 9)]);
    run.say("count");
    assert_eq!(run.used().get("own"), Some(&(210, 16)));
}

#[test]
fn a_failure_on_the_way_loses_nothing() {
    let mut run = start("p01-failure");
    let first = Reply::says("one, ").call("write", file("a.txt")).cut();
    run.will("own", [first, Reply::overloaded()]);
    run.say("count and write");
    assert_eq!(run.asked("own").len(), 2);
    run.wait(3);
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(asked.count("one, "), 1);
    run.reply("own", Reply::says("two"));
    assert_eq!(said(&mut run), ["one, two"]);
    assert_eq!(written(&run), ["a.txt"]);

    // One for good ends the reply with what there is.
    run.reply("own", Reply::says("done"));
    run.will(
        "own",
        [Reply::says("half").cut(), Reply::refused("no credit")],
    );
    run.say("once more");
    assert_eq!(run.told("not complete"), 1);
    assert_eq!(count(&run.conversation(), "half"), 1);
    assert_eq!(count(&run.conversation(), "once more"), 1);
    assert!(!run.busy());
}

#[test]
fn a_short_text_said_twice_is_no_seam() {
    let mut run = start("p01-short");
    run.will("own", [Reply::says("ha ha").cut(), Reply::says("ha ha!")]);
    run.say("laugh");
    // Free, both: five repeated characters go, two stay.
    assert_eq!(said(&mut run), ["ha ha!"]);
    run.will("own", [Reply::says("no").cut(), Reply::says("no!")]);
    run.say("deny");
    assert_eq!(said(&mut run), ["ha ha!", "nono!"]);
}

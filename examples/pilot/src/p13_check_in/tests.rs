use super::CheckInPlugin;
use crate::kit::{Kit, Reply, Run, State, count, json};

/// The plugin asking every two requests, and three files to read.
fn every_two(name: &str) -> Kit {
    Kit::new(name)
        .plugin::<CheckInPlugin>()
        .settings("[check_in]\nevery = 2")
        .file("one.txt", "first text")
        .file("two.txt", "second text")
}

fn reads(path: &str) -> Reply {
    Reply::calls("read", json!({ "path": path }))
}

/// At the first question: the model read both files.
fn paused(name: &str) -> Run {
    let mut run = every_two(name).start();
    run.will("own", [reads("one.txt"), reads("two.txt")]);
    run.say("look around");
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.questions().len(), 1);
    run
}

/// Whether one turn ended, as stopped.
fn stopped_once(run: &mut Run) -> bool {
    matches!(run.turns().as_slice(), [how] if how.starts_with("stopped"))
}

#[test]
fn a_it_goes_on_when_the_user_says_so() {
    let mut run = every_two("p13-a").start();
    let answer = Reply::says("all read");
    let read = || reads("one.txt");
    run.will("own", [read(), read(), read(), read(), answer]);
    run.say("look around");
    assert_eq!(run.asked("own").len(), 2);
    // Free: what it shows.
    assert!(run.question().says("2 requests"));
    assert!(run.question().says("2 tool calls"));
    run.choose("Continue");
    // Free: how many until the next question.
    assert_eq!(run.asked("own").len(), 4);
    run.choose("Continue");
    assert_eq!(run.asked("own").len(), 5);
    assert!(run.questions().is_empty());
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(count(&run.conversation(), "all read"), 1);

    // Free: a new turn counts from zero.
    run.will("own", [read(), Reply::says("read again")]);
    run.say("once more");
    assert_eq!(run.turns(), ["answered", "answered"]);
}

#[test]
fn b_a_word_on_the_way_is_a_yes() {
    let mut run = paused("p13-b");
    run.say("only look at src");
    assert!(run.questions().is_empty());
    let asked = run.last_asked("own");
    // Free: that it is the request that waited, and where the text stands.
    assert_eq!(run.asked("own").len(), 3);
    assert!(asked.before("second text", "only look at src"));
    assert_eq!(asked.count("only look at src"), 1);
    run.reply("own", Reply::says("only src then"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(count(&run.conversation(), "only look at src"), 1);
}

#[test]
fn b_a_queued_word_is_a_yes_and_keeps_its_place() {
    let mut run = paused("p13-b-queued");
    run.queue("then the docs");
    assert!(run.questions().is_empty());
    assert!(!run.last_asked("own").has("then the docs"));
    run.reply("own", Reply::says("src is done"));
    run.reply("own", Reply::says("docs are done"));
    assert_eq!(run.last_asked("own").count("then the docs"), 1);
}

#[test]
fn c_the_users_stop_ends_the_turn() {
    let mut run = paused("p13-c");
    run.stop();
    assert!(run.questions().is_empty());
    assert_eq!(run.asked("own").len(), 2);
    assert!(stopped_once(&mut run));
    run.say("what do you have?");
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 3);
    assert!(asked.has("first text") && asked.has("second text"));
    assert!(asked.has("what do you have?"));
}

#[test]
fn c_the_answer_stop_does_the_same() {
    let mut run = paused("p13-c-answer");
    run.choose("Stop");
    assert!(run.questions().is_empty() && !run.busy());
    assert_eq!(run.asked("own").len(), 2);
    assert!(stopped_once(&mut run));
    let conversation = run.conversation();
    assert_eq!(count(&conversation, "first text"), 1);
    assert_eq!(count(&conversation, "second text"), 1);
}

#[test]
fn d_a_failure_on_the_way_is_no_request_of_its_own() {
    let mut run = every_two("p13-d").start();
    run.will("own", [reads("one.txt"), Reply::overloaded()]);
    run.say("look around");
    assert_eq!(run.asked("own").len(), 2);
    run.will("own", [reads("two.txt")]);
    // Free, from here on: a request sent again counts once.
    run.wait(3);
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(run.questions().len(), 1);
    run.will("own", [Reply::overloaded(), Reply::says("done")]);
    run.choose("Continue");
    assert!(run.questions().is_empty());
    run.wait(3);
    assert!(run.questions().is_empty());
    assert_eq!(run.asked("own").len(), 5);
    assert_eq!(run.turns(), ["answered"]);
}

#[test]
fn nobody_there_stops_it_and_says_why() {
    let mut run = every_two("p13-nobody").nobody_there().start();
    run.will("own", [reads("one.txt"), reads("two.txt")]);
    run.say("look around");
    assert!(run.questions().is_empty() && !run.busy());
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.told("nobody is there"), 1);
    assert!(stopped_once(&mut run));
}

#[test]
fn a_question_does_not_come_back_without_its_turn() {
    let mut run = paused("p13-restart");
    run.kill();
    run.restart();
    assert!(run.questions().is_empty());
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.started("read").len(), 2);
    assert!(run.started("read").iter().all(|it| it.1 == State::Answered));
}

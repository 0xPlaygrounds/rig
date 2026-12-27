use super::TryBothPlugin;
use crate::kit::{Kit, MAIN, Reply, Run, count, json};

/// A conversation in which the user said `my name is Ada`, with `B` as the
/// other model.
fn ada(name: &str) -> Run {
    let mut run = Kit::new(name).plugin::<TryBothPlugin>().model("B").start();
    run.will("own", [Reply::says("hello Ada")]);
    run.say("my name is Ada");
    assert_eq!(run.turns(), ["answered"]);
    run
}

/// The same, with both attempts under way.
fn both(name: &str) -> Run {
    let mut run = ada(name);
    run.say("/both kit/B who am I?");
    // Free: side by side.
    assert_eq!((run.waiting("own"), run.waiting("B")), (1, 1));
    run
}

/// The same, once both answered.
fn answered(name: &str) -> Run {
    let mut run = both(name);
    run.reply("own", Reply::says("no idea").tokens(20, 4));
    assert!(run.questions().is_empty());
    run.reply("B", Reply::says("it is Ada").tokens(30, 6));
    assert_eq!(run.questions().len(), 1);
    run
}

#[test]
fn a_the_other_one_wins() {
    let mut run = answered("p19-a");
    for model in ["own", "B"] {
        let asked = run.last_asked(model);
        assert!(asked.before("my name is Ada", "who am I?"));
        assert_eq!(asked.messages.len(), 3);
        // Free: no tool that may change something.
        assert_eq!(asked.tools, ["grep", "read"]);
    }
    let question = run.question();
    for text in ["kit/own", "no idea", "kit/B", "it is Ada"] {
        assert!(question.says(text), "{text}");
    }
    run.choose("kit/B");
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (2, 1));
    run.say("sure?");
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (3, 1));
    let asked = run.last_asked("own");
    assert_eq!(asked.agent, MAIN);
    assert_eq!(asked.count("it is Ada"), 1);
    assert_eq!(asked.count("who am I?"), 1);
    assert!(!asked.has("no idea"));
    assert_eq!(asked.tools, ["edit", "grep", "read", "shell", "write"]);
    let used = run.used();
    assert_eq!(used.get("own"), Some(&(30, 9)));
    assert_eq!(used.get("B"), Some(&(30, 6)));
    assert_eq!(run.agents(), [MAIN]);
}

#[test]
fn a_closing_the_question_picks_the_own_one() {
    let mut run = answered("p19-a-closed");
    run.close_question();
    // Free, all of it.
    assert_eq!(count(&run.conversation(), "no idea"), 1);
    assert_eq!(count(&run.conversation(), "it is Ada"), 0);
}

#[test]
fn a_what_the_winner_read_stays_and_it_changed_nothing() {
    let mut run = both("p19-a-tools");
    let grep = Reply::calls("grep", json!({ "query": "name" }));
    run.reply("B", grep.call("shell", json!({ "command": "rm x" })));
    assert!(run.started("shell").is_empty());
    run.finish("grep", "Ada, twice");
    let result = run.last_asked("B").result_of("shell").cloned();
    assert_eq!(result.map(|line| line.who), Some("failed".to_owned()));
    assert!(!run.last_asked("own").has("Ada, twice"));
    run.reply("B", Reply::says("it is Ada"));
    run.reply("own", Reply::says("no idea"));
    run.choose("kit/B");
    run.say("sure?");
    let asked = run.last_asked("own");
    let found = asked.result_of("grep").map(|line| line.text.as_str());
    assert_eq!(found, Some("Ada, twice"));
    assert!(asked.before("Ada, twice", "it is Ada"));
}

#[test]
fn b_one_fails() {
    let mut run = both("p19-b");
    run.reply("B", Reply::refused("no credit"));
    run.reply("own", Reply::says("no idea"));
    assert_eq!(run.told("kit/B failed"), 1);
    assert_eq!(run.told("HTTP 400"), 1);
    // Free: no question.
    assert!(run.questions().is_empty());
    assert_eq!(run.input(), "");
    run.say("think again");
    let asked = run.last_asked("own");
    assert!(asked.before("no idea", "think again"));
    assert_eq!(asked.count("who am I?"), 1);
}

#[test]
fn b_both_fail() {
    let mut run = both("p19-b-both");
    let before = run.conversation();
    run.reply("B", Reply::refused("no credit"));
    run.reply("own", Reply::refused("no key"));
    assert_eq!(run.told("kit/B failed"), 1);
    assert_eq!(run.told("kit/own failed"), 1);
    // Free: where the prompt is, and that nothing else changed.
    assert_eq!(run.input(), "who am I?");
    assert_eq!(run.conversation(), before);
    assert_eq!(run.agents(), [MAIN]);
}

#[test]
fn c_stopped() {
    let mut run = both("p19-c");
    run.stop();
    assert_eq!((run.waiting("own"), run.waiting("B")), (0, 0));
    run.reply_late("B", Reply::says("it is Ada"));
    assert!(run.questions().is_empty());
    // Free: the prompt is in the input and not in the conversation.
    assert_eq!(run.input(), "who am I?");
    run.say("hi");
    let asked = run.last_asked("own");
    assert!(asked.has("my name is Ada") && !asked.has("who am I?"));
    assert!(!asked.has("it is Ada"));
}

#[test]
fn c_stopped_after_one_or_both_answered() {
    let mut run = both("p19-c-one");
    run.reply("own", Reply::says("no idea"));
    run.stop();
    // Free: the same as if both had failed.
    assert_eq!(run.input(), "who am I?");
    assert_eq!(count(&run.conversation(), "no idea"), 0);
    drop(run);
    let mut run = answered("p19-c-question");
    run.stop();
    assert!(run.questions().is_empty());
    assert_eq!(run.input(), "who am I?");
    assert_eq!(count(&run.conversation(), "no idea"), 0);
}

#[test]
fn d_sent_too_early() {
    let mut run = answered("p19-d");
    run.say("and how old?");
    // Free: it waits.
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (2, 1));
    run.choose("kit/B");
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (3, 1));
    let asked = run.last_asked("own");
    assert_eq!(asked.count("and how old?"), 1);
    // Free: the order.
    assert!(asked.before("it is Ada", "and how old?"));
    run.reply("own", Reply::says("37"));
    assert_eq!(run.waiting("own"), 0);
}

#[test]
fn d_sent_too_early_and_stopped() {
    let mut run = answered("p19-d-stopped");
    run.say("and how old?");
    run.stop();
    assert_eq!(run.waiting("own"), 0);
    // Free: both texts are back in the input.
    assert_eq!(run.input(), "who am I?\n\nand how old?");
}

#[test]
fn a_busy_agent_or_an_unknown_model_refuses_it() {
    let mut run = ada("p19-refused");
    let before = run.conversation();
    // Free, all of it but the turn that goes on.
    run.say("/both kit/C who am I?");
    assert_eq!(run.input(), "/both kit/C who am I?");
    assert_eq!(run.conversation(), before);
    assert_eq!(run.agents(), [MAIN]);
    run.say("tell me more");
    run.say("/both kit/B who am I?");
    assert_eq!(run.input(), "/both kit/B who am I?");
    assert!(run.asked("B").is_empty());
    run.reply("own", Reply::says("more"));
    assert_eq!(run.turns(), ["answered", "answered"]);
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn after_a_restart_neither_works_on() {
    let mut run = answered("p19-restart");
    run.kill();
    run.restart();
    assert!(run.questions().is_empty());
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (2, 1));
    assert_eq!(run.agents(), [MAIN]);
    run.say("hi");
    let asked = run.last_asked("own");
    assert!(asked.has("my name is Ada") && asked.has("hi"));
    assert!(!asked.has("no idea") && !asked.has("it is Ada"));
}

#[test]
fn b_the_own_one_fails() {
    let mut run = both("p19-b-own");
    run.reply("own", Reply::refused("no credit"));
    run.reply("B", Reply::says("it is Ada"));
    assert_eq!(run.told("kit/own failed"), 1);
    run.say("sure?");
    let asked = run.last_asked("own");
    assert_eq!(asked.agent, MAIN);
    assert!(asked.before("who am I?", "it is Ada"));
}

#[test]
fn after_a_restart_on_the_way_neither_works_on() {
    let mut run = both("p19-restart-early");
    let before = run.conversation();
    run.kill();
    run.restart();
    assert_eq!((run.asked("own").len(), run.asked("B").len()), (2, 1));
    assert_eq!(run.agents(), [MAIN]);
    assert_eq!(run.conversation(), before);
}

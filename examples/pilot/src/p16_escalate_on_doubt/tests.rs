use super::EscalateOnDoubtPlugin;
use crate::kit::{Asked, Companion, Kit, Reply, Run, count, json};

fn start(name: &str) -> Run {
    Kit::new(name)
        .plugin::<EscalateOnDoubtPlugin>()
        .settings("[escalate_on_doubt]\nmodel = \"kit/strong\"")
        .with(Companion::asks("careful", "shell", "rm"))
        .file("x", "here")
        .start()
}

/// The small model's reply in doubt, which would remove a file.
fn doubted() -> Reply {
    Reply::says("UNSURE: maybe").call("shell", json!({ "command": "rm x" }))
}

fn asks_for_doubt(asked: &Asked) -> bool {
    let sections = &asked.system;
    sections.iter().any(|it| it.text.contains("`UNSURE:`"))
}

#[test]
fn a_changed_over() {
    let mut run = start("p16-a");
    run.say("how?");
    assert!(asks_for_doubt(&run.last_asked("own")));
    run.reply("own", doubted());
    let strong = run.last_asked("strong");
    assert!(strong.has("how?") && !strong.has("maybe"));
    // It is the same request.
    assert_eq!(strong.messages, run.last_asked("own").messages);
    assert_eq!(strong.tools, run.last_asked("own").tools);
    run.reply("strong", Reply::says("use a lock"));
    assert!(run.questions().is_empty() && run.started("shell").is_empty());
    assert_eq!(run.file("x").as_deref(), Some("here"));
    assert_eq!(run.asked("strong").len(), 1);
    assert_eq!(count(&run.conversation(), "use a lock"), 1);
    // Free: nothing else is in the conversation.
    assert_eq!(run.conversation().len(), 2);
    // Free: the next turn starts with the small model again.
    run.say("and then?");
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(run.asked("strong").len(), 1);
    assert!(!run.last_asked("own").has("maybe"));
}

#[test]
fn b_the_strong_model_is_out() {
    let mut run = start("p16-b");
    run.will("own", [doubted()]);
    run.will("strong", [Reply::refused("no credit")]);
    run.say("how?");
    assert_eq!(run.told("no credit"), 1);
    let conversation = run.conversation();
    // Free: the doubted reply counts, without the word.
    assert_eq!(count(&conversation, "maybe"), 1);
    assert_eq!(count(&conversation, "UNSURE"), 0);
    // Free: that its call is asked about now.
    assert_eq!(run.question().title, "Run rm x?");
    assert!(run.started("shell").is_empty() && run.file("x").is_some());
    run.choose("Yes");
    run.finish("shell", "");
    assert_eq!(run.file("x"), None);
    // The strong model is not asked again in this turn.
    assert_eq!(run.asked("strong").len(), 1);
    run.reply("own", Reply::says("removed"));
    assert_eq!(run.turns(), ["answered"]);
}

#[test]
fn c_stopped_in_between() {
    let mut run = start("p16-c");
    run.will("own", [doubted()]);
    run.say("how?");
    assert_eq!(run.waiting("strong"), 1);
    assert!(run.questions().is_empty());
    run.stop();
    assert!(!run.busy() && run.questions().is_empty());
    assert!(matches!(run.turns().as_slice(), [how] if how.starts_with("stopped")));
    run.say("how else?");
    assert!(run.questions().is_empty() && run.started("shell").is_empty());
    assert_eq!(run.file("x").as_deref(), Some("here"));
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 2);
    assert!(asked.has("how else?"));
    // Free: the doubted reply does not come back.
    assert!(!asked.has("maybe"));
}

#[test]
fn the_rest_of_the_turn_stays_and_changes_over_once() {
    let mut run = start("p16-rest");
    run.will("own", [Reply::says("UNSURE: maybe")]);
    let look = Reply::calls("grep", json!({ "query": "lock" }));
    run.will("strong", [look, Reply::says("UNSURE: a lock")]);
    run.say("how?");
    run.finish("grep", "none");
    // Free, all of it.
    assert_eq!(run.asked("strong").len(), 2);
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(count(&run.conversation(), "a lock"), 1);
    assert_eq!(count(&run.conversation(), "UNSURE"), 0);
}

#[test]
fn a_passing_failure_is_tried_again() {
    let mut run = start("p16-again");
    run.will("own", [doubted()]);
    run.will("strong", [Reply::overloaded(), Reply::refused("no credit")]);
    run.say("how?");
    assert_eq!(count(&run.conversation(), "maybe"), 0);
    run.wait(3);
    // Free: tried again; the reply is not lost over it.
    assert_eq!(run.asked("strong").len(), 2);
    assert_eq!(count(&run.conversation(), "maybe"), 1);
    assert_eq!(run.told("so the doubted reply counts"), 1);
    assert_eq!(run.questions().len(), 1);
}

#[test]
fn both_replies_count_for_their_own_model() {
    let mut run = start("p16-used");
    run.will("own", [Reply::says("UNSURE: maybe").tokens(100, 7)]);
    run.will("strong", [Reply::says("a lock").tokens(90, 5)]);
    run.say("how?");
    let used = run.used();
    assert_eq!(used.get("own"), Some(&(100, 7)));
    assert_eq!(used.get("strong"), Some(&(90, 5)));
}

#[test]
fn elsewhere_the_word_means_nothing() {
    let mut run = start("p16-elsewhere");
    run.will("own", [Reply::says("They wrote UNSURE: maybe")]);
    run.say("what did they write?");
    // Free, all of it.
    assert!(run.asked("strong").is_empty());
    assert_eq!(count(&run.conversation(), "UNSURE: maybe"), 1);
}

#[test]
fn an_agent_on_the_strong_model_is_left_alone() {
    let kit = Kit::new("p16-same").plugin::<EscalateOnDoubtPlugin>();
    let kit = kit.settings("[escalate_on_doubt]\nmodel = \"kit/own\"");
    let mut run = kit.start();
    run.will("own", [Reply::says("UNSURE: maybe")]);
    run.say("how?");
    // Free, all of it.
    assert!(!asks_for_doubt(&run.last_asked("own")));
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(count(&run.conversation(), "UNSURE: maybe"), 1);
}

use super::ScriptedAnswersPlugin;
use crate::kit::{Companion, Kit, Reply, Run, State, json};

const RM_X: &str = "[[answer]]\nwhen = \"rm x\"\nanswer = \"yes\"\n";

/// A run nobody watches, with a plugin that asks `Run <command>?` before
/// each `rm`.
fn kit(name: &str, answers: &str) -> Kit {
    Kit::new(name)
        .plugin::<ScriptedAnswersPlugin>()
        .with(Companion::asks("careful", "shell", "rm"))
        .file("answers.toml", answers)
        .option("answers", Some("answers.toml"))
        .at_once("shell", |_| "removed".to_owned())
        .nobody_there()
}

fn removes(file: &str) -> Reply {
    Reply::calls("shell", json!({ "command": format!("rm {file}") }))
}

/// The model gives `replies`, one after the other, to the user's prompt.
fn play(kit: Kit, replies: Vec<Reply>) -> Run {
    let mut run = kit.start();
    run.will("own", replies);
    run.say("clean up");
    run
}

/// How many commands ran.
fn ran(run: &Run) -> usize {
    let calls = run.started("shell");
    calls.iter().filter(|it| it.1 == State::Answered).count()
}

#[test]
fn a_answered() {
    let mut run = play(kit("p20-a", RM_X), vec![removes("x"), Reply::says("done")]);
    assert_eq!(ran(&run), 1);
    assert_eq!(run.turns(), ["answered"]);
    let notices = run.notices();
    let shown = |it: &&String| it.contains("Run rm x?") && it.contains("yes");
    assert_eq!(notices.iter().filter(shown).count(), 1);
    // The entry too.
    assert_eq!(run.told("`rm x`"), 1);
    assert!(run.quit().success);
}

#[test]
fn b_nothing_fits() {
    let replies = vec![removes("x"), removes("x"), Reply::says("done")];
    let mut run = play(kit("p20-b", RM_X), replies);
    assert!(run.questions().is_empty());
    assert_eq!(ran(&run), 1);
    assert_eq!(run.last_asked("own").count("The user said no."), 1);
    // Free: the turn goes on.
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.told("No scripted answer fits “Run rm x?”"), 1);
    assert!(!run.quit().success);
}

#[test]
fn c_a_list() {
    let branch = "[[answer]]\nwhen = \"Branch\"\nanswer = \"dev\"\n";
    let lists = Companion::lists("git", "branch", "Branch", &["main", "dev"]);
    let mut run = kit("p20-c", branch).with(lists).start();
    run.say("/branch");
    // Free: a list is answered as a question is.
    assert!(run.questions().is_empty());
    assert_eq!(run.told("chosen: dev"), 1);
    assert!(run.quit().success);
}

#[test]
fn d_a_broken_file() {
    let broken = "[[answer]]\nwhen = \"rm x\"\nanswer = \n";
    let mut run = kit("p20-d", broken).start();
    let ended = run.quit();
    assert!(!ended.success);
    // Free: the line.
    assert!(ended.why.contains("line 3"), "{}", ended.why);
    assert!(run.asked("own").is_empty());
}

#[test]
fn a_missing_file() {
    let mut run = Kit::new("p20-missing")
        .plugin::<ScriptedAnswersPlugin>()
        .option("answers", Some("none.toml"))
        .nobody_there()
        .start();
    let ended = run.quit();
    assert!(!ended.success && ended.why.contains("none.toml"));
    assert!(run.asked("own").is_empty());
}

#[test]
fn an_answer_the_question_does_not_offer_does_not_fit() {
    let answers = "[[answer]]\nwhen = \"rm\"\nanswer = \"maybe\"\n".to_owned() + RM_X;
    let replies = || vec![removes("x"), Reply::says("done")];
    let mut run = play(kit("p20-second", &answers), replies());
    assert_eq!(ran(&run), 1);
    assert!(run.quit().success);
    drop(run);

    let answers = "[[answer]]\nwhen = \"rm\"\nanswer = \"maybe\"\n";
    let mut run = play(kit("p20-maybe", answers), replies());
    assert_eq!(ran(&run), 0);
    // Free: the failure says so.
    assert_eq!(run.told("does not offer “maybe”"), 1);
    assert!(!run.quit().success);
}

#[test]
fn an_entry_can_answer_again() {
    let answers = RM_X.to_owned() + "always = true\n";
    let replies = vec![removes("x"), removes("x"), Reply::says("done")];
    let mut run = play(kit("p20-always", &answers), replies);
    assert_eq!(ran(&run), 2);
    assert!(run.quit().success);
}

#[test]
fn an_unused_entry_is_named() {
    let mut run = play(kit("p20-unused", RM_X), vec![Reply::says("nothing to do")]);
    run.will("own", [Reply::says("still nothing")]);
    run.say("really?");
    let ended = run.quit();
    // Free: that it is named; the transcript keeps what the app said last.
    assert!(run.transcript().contains("for `rm x` was not used"));
    assert!(ended.success);
}

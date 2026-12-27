use super::ApprovalBatchingPlugin;
use crate::kit::{Companion, Kit, Reply, Run, State, json};

const RULES: &str = r#"
[approval_batching]
rules = [{ tool = "shell", text = "rm *" }, { tool = "shell", text = "git push*" }]
"#;

fn kit(name: &str) -> Kit {
    Kit::new(name)
        .settings(RULES)
        .file("README.md", "about it")
        .file("a.txt", "a")
        .file("b.txt", "b")
}

fn shell(command: &str) -> Reply {
    Reply::calls("shell", json!({ "command": command }))
}

/// Scenario A's reply arrives.
fn asks_for_four(run: &mut Run) {
    run.say("clean up and publish");
    let reply = Reply::calls("read", json!({ "path": "README.md" }))
        .call("shell", json!({ "command": "rm a.txt" }))
        .call("shell", json!({ "command": "rm b.txt" }))
        .call("shell", json!({ "command": "git push" }));
    run.reply("own", reply);
}

/// What the lines of the one open question say, by the command in each.
#[track_caller]
fn lines(run: &mut Run) -> Vec<&'static str> {
    assert_eq!(run.questions().len(), 1);
    let choices = run.question().choices;
    let commands = ["rm a.txt", "rm b.txt", "git push"];
    let lines = choices.iter().map(|line| {
        let of = commands.iter().find(|it| line.text.contains(**it));
        *of.unwrap_or(&"something else")
    });
    lines.collect()
}

/// The shell commands that started, and where they stand.
fn ran(run: &Run) -> Vec<(String, State)> {
    run.started("shell")
}

fn job(command: &str, state: State) -> (String, State) {
    (json!({ "command": command }).to_string(), state)
}

#[test]
fn a_one_question() {
    let mut run = kit("p08-a").plugin::<ApprovalBatchingPlugin>().start();
    asks_for_four(&mut run);
    assert_eq!(lines(&mut run), ["rm a.txt", "rm b.txt", "git push"]);
    assert_eq!(ran(&run), []);
    // Free: ticked at first, and the read is not held up.
    assert!(run.question().choices.iter().all(|line| line.ticked));
    assert_eq!(run.started("read").len(), 1);

    run.tick("rm a.txt", false);
    run.confirm("keep it");
    assert!(run.questions().is_empty());
    // The push waits for the removal before it.
    assert_eq!(ran(&run), [job("rm b.txt", State::Open)]);
    run.finish("shell", "removed");
    let both = [
        job("rm b.txt", State::Answered),
        job("git push", State::Open),
    ];
    assert_eq!(ran(&run), both);
    run.finish("shell", "pushed");
    assert_eq!(run.file("a.txt").as_deref(), Some("a"));
    assert_eq!(run.file("b.txt"), None);
    assert_eq!(ran(&run).len(), 2);

    let asked = run.last_asked("own");
    let denied = asked.result_of("rm a.txt").map(|it| it.text.clone());
    let denied = denied.unwrap_or_default();
    assert!(denied.contains("keep it"));
    // Free: the words.
    assert!(denied.contains("denied by user"));
    assert_eq!(asked.count("removed"), 1);
    assert_eq!(asked.count("pushed"), 1);
    assert_eq!(asked.count("about it"), 1);
}

#[test]
fn b_refused_elsewhere() {
    let guard = || Companion::refuses("guard", "shell", "git push");
    let before = kit("p08-b-before")
        .with(guard())
        .plugin::<ApprovalBatchingPlugin>();
    let after = kit("p08-b")
        .plugin::<ApprovalBatchingPlugin>()
        .with(guard());
    for kit in [before, after] {
        let mut run = kit.start();
        asks_for_four(&mut run);
        assert_eq!(lines(&mut run), ["rm a.txt", "rm b.txt"]);
        run.confirm("");
        run.finish("shell", "removed a");
        run.finish("shell", "removed b");
        assert_eq!(ran(&run).len(), 2);
        assert!(run.last_asked("own").has("guard refuses it"));
    }
}

#[test]
fn b_refused_elsewhere_after_a_question_of_its_own() {
    let mut run = kit("p08-b-asked")
        .plugin::<ApprovalBatchingPlugin>()
        .with(Companion::asks("careful", "shell", "git push"))
        .start();
    asks_for_four(&mut run);
    assert_eq!(run.questions().len(), 1);
    assert_eq!(run.question().title, "Run git push?");
    run.choose("No");
    assert_eq!(lines(&mut run), ["rm a.txt", "rm b.txt"]);
}

#[test]
fn c_stopped() {
    let mut run = kit("p08-c").plugin::<ApprovalBatchingPlugin>().start();
    asks_for_four(&mut run);
    assert_eq!(lines(&mut run).len(), 3);
    run.stop();
    assert!(run.questions().is_empty());
    run.confirm_late();
    assert_eq!(ran(&run), []);
    assert_eq!(run.file("a.txt").as_deref(), Some("a"));
    assert_eq!(run.file("b.txt").as_deref(), Some("b"));
}

#[test]
fn d_nobody_there() {
    let mut run = kit("p08-d")
        .plugin::<ApprovalBatchingPlugin>()
        .nobody_there()
        .start();
    asks_for_four(&mut run);
    // Free: without a question.
    assert!(run.questions().is_empty());
    assert_eq!(ran(&run), []);
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 2);
    for command in ["rm a.txt", "rm b.txt", "git push"] {
        assert_eq!(
            asked.result_of(command).map(|it| it.who.as_str()),
            Some("failed")
        );
    }
    assert_eq!(asked.count("about it"), 1);
    run.reply("own", Reply::says("could not"));
    assert_eq!(run.turns(), ["answered"]);
}

#[test]
fn a_closed_question_denies_all() {
    let mut run = kit("p08-closed").plugin::<ApprovalBatchingPlugin>().start();
    asks_for_four(&mut run);
    run.close_question();
    assert_eq!(ran(&run), []);
    assert_eq!(run.last_asked("own").count("denied by user"), 3);
}

#[test]
fn an_answer_allows_nothing_it_did_not_show() {
    let mut run = kit("p08-others").plugin::<ApprovalBatchingPlugin>().start();
    run.add_agent("Q");
    run.say("clean up");
    run.reply("own", shell("rm a.txt"));
    run.say_to("Q", "clean up too");
    run.reply("own", shell("rm b.txt"));
    assert_eq!(lines(&mut run), ["rm a.txt"]);
    run.confirm("");
    assert_eq!(ran(&run), [job("rm a.txt", State::Open)]);
    // Free: a question of its own, once the first is answered.
    assert_eq!(lines(&mut run), ["rm b.txt"]);
    assert_eq!(run.question().agent, "Q");
    run.close_question();
    assert_eq!(ran(&run).len(), 1);
}

#[test]
fn what_no_rule_names_is_not_asked_about() {
    let mut run = kit("p08-free").plugin::<ApprovalBatchingPlugin>().start();
    run.say("look");
    run.reply("own", shell("ls rm"));
    assert!(run.questions().is_empty());
    assert_eq!(ran(&run), [job("ls rm", State::Open)]);
}

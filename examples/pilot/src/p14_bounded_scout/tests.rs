use super::BoundedScoutPlugin;
use crate::kit::{Kit, Reply, Run, json};

/// The plugin with its helpers on the model `helper`.
fn kit(name: &str) -> Kit {
    Kit::new(name)
        .plugin::<BoundedScoutPlugin>()
        .settings("[scout]\nmodel = \"kit/helper\"")
}

fn scout(question: &str, max: u32) -> Reply {
    Reply::calls(
        "scout",
        json!({ "question": question, "max_requests": max }),
    )
}

fn grep(query: &str) -> Reply {
    Reply::calls("grep", json!({ "query": query }))
}

/// Two scouts at work, `the retry` and `the cache`.
fn two(name: &str) -> Run {
    let mut run = kit(name).start();
    let second = json!({ "question": "where is the cache?" });
    run.will(
        "own",
        [scout("where is the retry?", 6).call("scout", second)],
    );
    run.say("look around");
    // Free: side by side.
    assert_eq!(run.waiting("helper"), 2);
    run
}

/// What the agent reads as the result of the scout about `question`.
fn result(run: &Run, question: &str) -> (String, String) {
    let asked = run.last_asked("own");
    let line = asked.result_of(question).cloned();
    line.map_or_else(Default::default, |line| (line.who, line.text))
}

#[test]
fn a_found_in_time() {
    let mut run = kit("p14-a").start();
    let call = Reply::calls("scout", json!({ "question": "where is the retry?" }));
    run.will("own", [call]);
    run.say("a secret plan");
    let asked = run.last_asked("helper");
    assert_eq!(asked.count("where is the retry?"), 1);
    // Free: nothing of the conversation, and no tool that writes.
    assert!(!asked.has("a secret plan"));
    assert_eq!(asked.tools, ["grep", "read"]);
    run.reply("helper", grep("retry").tokens(20, 4));
    run.finish("grep", "net.rs: retry");
    assert!(run.last_asked("helper").has("net.rs: retry"));
    run.reply("helper", Reply::says("in net.rs").tokens(30, 6));
    assert_eq!(
        result(&run, "the retry"),
        ("result".into(), "in net.rs".into())
    );
    // Free: only the result.
    assert!(!run.last_asked("own").has("net.rs: retry"));
    run.reply("own", Reply::says("found"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.used().get("helper"), Some(&(50, 10)));
    assert_eq!(run.agents(), ["main"]);
}

#[test]
fn b_cut_short() {
    let mut run = kit("p14-b").at_once("grep", |_| "hm".into()).start();
    run.will(
        "helper",
        [grep("a"), grep("b"), Reply::says("probably net.rs")],
    );
    run.will("own", [scout("where is the retry?", 3)]);
    run.say("look around");
    let asked = run.asked("helper");
    assert_eq!(asked.len(), 3);
    // Free: the last one without tools.
    let offered: Vec<_> = asked.iter().map(|it| it.tools.len()).collect();
    assert_eq!(offered, [2, 2, 0]);
    assert!(asked.last().is_some_and(|it| it.has("your last request")));
    let (who, text) = result(&run, "the retry");
    assert_eq!(who, "result");
    assert!(text.contains("probably net.rs") && text.contains("cut short"));
}

#[test]
fn b_a_last_reply_that_only_calls_fails_the_call() {
    let mut run = kit("p14-b-silent").at_once("grep", |_| "hm".into()).start();
    run.will("helper", [grep("a"), grep("b")]);
    run.will("own", [scout("where is the retry?", 2)]);
    run.say("look around");
    assert_eq!(run.asked("helper").len(), 2);
    assert_eq!(run.started("grep").len(), 1);
    let (who, text) = result(&run, "the retry");
    assert_eq!(who, "failed");
    // Free: it names the tools.
    assert!(text.contains("grep"), "{text}");
}

#[test]
fn b_a_last_reply_that_calls_and_says_something_is_an_answer() {
    let mut run = kit("p14-b-both").start();
    let both = Reply::says("maybe net.rs").call("grep", json!({ "query": "a" }));
    run.will("helper", [both]);
    run.will("own", [scout("where is the retry?", 1)]);
    run.say("look around");
    assert_eq!(run.asked("helper").len(), 1);
    assert!(run.started("grep").is_empty());
    let (who, text) = result(&run, "the retry");
    assert_eq!(who, "result");
    assert!(text.contains("maybe net.rs"));
}

#[test]
fn b_a_request_sent_again_counts() {
    let mut run = kit("p14-b-again").start();
    run.will("helper", [Reply::overloaded(), Reply::overloaded()]);
    run.will("own", [scout("where is the retry?", 2)]);
    run.say("look around");
    run.wait(60);
    assert_eq!(run.asked("helper").len(), 2);
    let (who, text) = result(&run, "the retry");
    assert_eq!(who, "failed");
    assert!(text.contains("overloaded"), "{text}");
}

#[test]
fn c_one_of_two_fails() {
    let mut run = two("p14-c");
    run.reply_about("helper", "the cache", Reply::refused("no credit"));
    assert_eq!(run.asked("own").len(), 1);
    run.reply_about("helper", "the retry", Reply::says("in net.rs"));
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(
        result(&run, "the retry"),
        ("result".into(), "in net.rs".into())
    );
    let (who, text) = result(&run, "the cache");
    assert_eq!(who, "failed");
    assert!(text.contains("HTTP 400"), "{text}");
    run.reply("own", Reply::says("one of them"));
    assert_eq!(run.turns(), ["answered"]);
}

#[test]
fn d_stopped() {
    let mut run = two("p14-d");
    run.stop();
    assert_eq!(run.waiting("helper"), 0);
    run.reply_late("helper", grep("retry"));
    run.reply_late("helper", Reply::says("in net.rs"));
    assert_eq!(run.asked("helper").len(), 2);
    assert!(run.started("grep").is_empty() && !run.busy());
    assert_eq!(run.asked("own").len(), 1);
    run.say("and now?");
    for question in ["the retry", "the cache"] {
        let (who, text) = result(&run, question);
        assert_eq!(who, "failed");
        assert!(text.contains("the user stopped"), "{text}");
    }
}

#[test]
fn a_helper_changes_nothing_and_starts_no_scout() {
    let mut run = kit("p14-refused").start();
    run.will("own", [scout("where is the retry?", 6)]);
    run.say("look around");
    let more = json!({ "question": "deeper" });
    let shell = Reply::calls("shell", json!({ "command": "rm x" }));
    run.reply("helper", shell.call("scout", more));
    assert!(run.started("shell").is_empty());
    let asked = run.last_asked("helper");
    assert_eq!(run.asked("helper").len(), 2);
    for call in ["shell", "scout"] {
        let result = asked.result_of(call).map(|line| line.who.as_str());
        assert_eq!(result, Some("failed"), "{call}");
    }
}

#[test]
fn an_unfinished_call_of_the_helper_is_waited_for() {
    let mut run = kit("p14-background").start();
    run.will("own", [scout("where is the retry?", 6)]);
    run.say("look around");
    run.reply("helper", grep("retry"));
    run.will("own", [Reply::says("meanwhile")]);
    // Both are reminded of what they wait for.
    run.wait(20);
    run.reply("helper", Reply::says("waiting for grep"));
    assert!(!run.last_asked("own").has("waiting for grep"));
    run.finish("grep", "net.rs: retry");
    run.reply("helper", Reply::says("in net.rs"));
    assert!(run.last_asked("own").has("in net.rs"));
}

#[test]
fn after_a_restart_no_helper_works_on() {
    let mut run = two("p14-restart");
    run.kill();
    run.restart();
    assert_eq!(run.asked("helper").len(), 2);
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(run.agents(), ["main"]);
    run.say("go on");
    assert_eq!(run.asked("helper").len(), 2);
    for question in ["the retry", "the cache"] {
        let (who, text) = result(&run, question);
        assert_eq!(who, "failed");
        assert!(text.contains("restarted"), "{text}");
    }
}

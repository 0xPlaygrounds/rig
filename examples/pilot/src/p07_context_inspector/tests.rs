use super::ContextInspectorPlugin;
use crate::kit::{Companion, Kit, Reply, Run, Until, What, count, json};

/// What the user is told last once `line` is typed.
#[track_caller]
fn told(run: &mut Run, line: &str) -> String {
    let before = run.notices().len();
    run.say(line);
    let notices = run.notices();
    assert_eq!(notices.len(), before + 1, "{line}: {notices:?}");
    notices.last().cloned().unwrap_or_default()
}

/// The line of `text` that starts with `start`.
#[track_caller]
fn line<'a>(text: &'a str, start: &str) -> &'a str {
    let line = text.lines().find(|line| line.starts_with(start));
    assert!(line.is_some(), "no {start:?} in {text}");
    line.unwrap_or_default()
}

fn house() -> Companion {
    Companion::adds_section("house", "House rules", "Be brief.")
}

fn trim() -> Companion {
    Companion::drops_tool("trim", "shell")
}

#[test]
fn a_who_added_what() {
    let kit = Kit::new("p07-a").plugin::<ContextInspectorPlugin>();
    let mut run = kit.with(house()).with(trim()).start();
    run.will("own", [Reply::says("hello")]);
    run.say("hi");
    let conversation = run.conversation();
    let why = told(&mut run, "/why");
    assert!(why.contains("kit/own"), "{why}");
    assert!(why.contains("House rules (house)"), "{why}");
    assert_eq!(line(&why, "Tools:"), "Tools: edit, grep, read, write");
    // Free: what was changed for the request, and how many messages it had.
    assert_eq!(
        line(&why, "Changed"),
        "Changed by plugins: tool shell left out"
    );
    assert!(line(&why, "Messages:").contains("1 user"));
    assert!(line(&why, "Messages:").contains("0 model"));
    // Free: that it shows an estimate.
    assert!(line(&why, "Last request").contains(" tokens"));
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(run.conversation(), conversation);
}

#[test]
fn the_order_of_the_plugins_does_not_matter() {
    let kit = Kit::new("p07-order").with(house()).with(trim());
    let mut run = kit.plugin::<ContextInspectorPlugin>().start();
    run.will("own", [Reply::says("hello")]);
    run.say("hi");
    let why = told(&mut run, "/why");
    assert!(why.contains("House rules (house)"), "{why}");
    assert_eq!(line(&why, "Tools:"), "Tools: edit, grep, read, write");
}

#[test]
fn b_waiting_and_sent() {
    let gate = Companion::holds("gate", What::Requests, Until::Millis(1000)).after(1);
    let kit = Kit::new("p07-b").plugin::<ContextInspectorPlugin>();
    let mut run = kit.with(gate).start();
    run.will("own", [Reply::says("one")]);
    run.say("first");
    let first = told(&mut run, "/why");
    run.say("second");
    assert_eq!(run.asked("own").len(), 1);
    let waiting = told(&mut run, "/why");
    assert!(!line(&waiting, "Messages:").contains("2 user"));
    // Free: that it shows the first meanwhile.
    assert_eq!(waiting, first);
    run.wait(1);
    assert_eq!(run.waiting("own"), 1);
    // Free: before the model answered.
    let second = told(&mut run, "/why");
    assert!(line(&second, "Messages:").contains("2 user"));
    assert!(line(&second, "Messages:").contains("1 model"));
}

/// The request `/why full` wrote.
#[track_caller]
fn full(run: &mut Run) -> String {
    let told = told(run, "/why full");
    let path = told.split_whitespace().find(|it| it.ends_with(".json"));
    let text = path.and_then(|path| run.file(path)).unwrap_or_default();
    let json: Result<serde_json::Value, _> = serde_json::from_str(&text);
    assert!(json.is_ok(), "{told}: {text}");
    text
}

#[test]
fn c_a_failed_request() {
    let mut run = Kit::new("p07-c").plugin::<ContextInspectorPlugin>().start();
    run.say("a very long story");
    run.reply("own", Reply::too_long());
    assert!(run.turns().iter().all(|how| how.starts_with("failed")));
    assert_eq!(run.turns().len(), 1);
    let why = told(&mut run, "/why");
    assert!(why.contains("kit/own"));
    assert!(line(&why, "Messages:").contains("1 user"));
    // Free: the file.
    assert!(full(&mut run).contains("a very long story"));
}

#[test]
fn an_answered_request_is_not_passed_off_as_the_failed_one() {
    let mut run = Kit::new("p07-failed")
        .plugin::<ContextInspectorPlugin>()
        .start();
    run.will("own", [Reply::says("one"), Reply::refused("no credit")]);
    run.say("first");
    run.say("second");
    assert_eq!(run.turns().len(), 2);
    let why = told(&mut run, "/why");
    assert!(line(&why, "Messages:").contains("2 user"));
    assert!(full(&mut run).contains("second"));
}

#[test]
fn d_the_other_name() {
    let theirs = || Companion::says("other", "context", "theirs");
    for (name, first) in [("p07-d", false), ("p07-d-first", true)] {
        let mut kit = Kit::new(name);
        if first {
            kit = kit.with(theirs());
        }
        kit = kit.plugin::<ContextInspectorPlugin>();
        if !first {
            kit = kit.with(theirs());
        }
        let mut run = kit.with(house()).with(trim()).start();
        run.will("own", [Reply::says("hello")]);
        run.say("hi");
        // Free, all of it.
        let why = told(&mut run, "/why");
        assert_eq!(told(&mut run, "/context --last"), why);
        assert_eq!(told(&mut run, "/context"), "theirs");
        assert_eq!(run.asked("own").len(), 1);
    }
}

#[test]
fn it_leaves_no_trace() {
    let story = |name: &str, looks: bool| {
        let mut run = Kit::new(name)
            .plugin::<ContextInspectorPlugin>()
            .with(house())
            .start();
        let look = |run: &mut Run| {
            if looks {
                told(run, "/why");
                told(run, "/why full");
            }
        };
        run.say("look around");
        look(&mut run);
        run.reply("own", Reply::calls("grep", json!({ "query": "x" })));
        // Free: while a turn runs.
        look(&mut run);
        run.finish("grep", "nothing");
        run.reply("own", Reply::says("done"));
        look(&mut run);
        run.will("own", [Reply::says("bye")]);
        run.say("thanks");
        (run.asked("own"), run.conversation())
    };
    let (requests, conversation) = story("p07-looks", true);
    assert_eq!(requests.len(), 3);
    assert_eq!(count(&conversation, "/why"), 0);
    assert_eq!((requests, conversation), story("p07-does-not", false));
}

#[test]
fn it_says_that_there_is_none_and_what_it_takes() {
    let mut run = Kit::new("p07-none")
        .plugin::<ContextInspectorPlugin>()
        .start();
    // Free, all of it.
    assert!(told(&mut run, "/why").contains("No model request"));
    run.will("own", [Reply::says("hello")]);
    run.say("hi");
    run.say("/why not");
    assert_eq!(run.input(), "/why not");
    assert_eq!(run.told("`full`"), 1);
}

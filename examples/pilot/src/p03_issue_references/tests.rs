use super::{Issue, IssueReferencesPlugin, Tracker};
use crate::kit::{Kit, Reply, State, count, json};

/// The plugin on a tracker the test answers, as `tracker`.
fn tracked(name: &str) -> Kit {
    let kit = Kit::new(name);
    let tracker = kit.outside("tracker");
    kit.setup(move |app| {
        let tracker = tracker.clone();
        let look_up = move |number: u64| {
            let answer = tracker.clone().ask(format!("#{number}"));
            async move {
                let issue = answer.await?;
                serde_json::from_str::<Issue>(&issue).map_err(|why| why.to_string())
            }
        };
        let tracker = Tracker::new(look_up);
        app.add_plugins(IssueReferencesPlugin { tracker });
    })
}

fn issue(title: &str) -> String {
    let body = format!("How to see {title}.");
    json!({ "title": title, "state": "open", "body": body }).to_string()
}

#[test]
fn a_two_issues() {
    let mut run = tracked("p03-a").start();
    let typed = "fix #142 like #87, not `#5`";
    run.say(typed);
    // Free: side by side, and what is in code is no reference.
    let open = |number: &str| (number.to_owned(), State::Open);
    assert_eq!(run.started("tracker"), [open("#142"), open("#87")]);
    run.finish_about("tracker", "#87", Ok(&issue("a slow start")));
    assert!(run.asked("own").is_empty());
    run.finish_about("tracker", "#142", Ok(&issue("a crash")));
    assert_eq!(run.asked("own").len(), 1);
    let asked = run.last_asked("own");
    assert_eq!(
        asked.messages.first().map(|it| it.text.as_str()),
        Some(typed)
    );
    assert!(asked.has("How to see a crash.") && asked.has("How to see a slow start."));
    // Free: the order, and what a block holds.
    assert!(asked.before(typed, "a crash") && asked.before("a crash", "a slow start"));
    assert!(asked.has("#142 a crash (open)"));
    // The conversation shows the user's words, and the blocks as no words of theirs.
    let shown = run.conversation();
    let users: Vec<_> = shown.iter().filter(|line| line.who == "user").collect();
    assert_eq!(users.len(), 1);
    assert_eq!(users.first().map(|line| line.text.as_str()), Some(typed));
    assert_eq!(count(&shown, "a crash"), 1);
}

#[test]
fn b_one_fails_one_hangs() {
    let mut run = tracked("p03-b").start();
    run.say("see #1 and #2");
    run.finish_about("tracker", "#1", Err("not found"));
    run.wait(4);
    // Free: that it takes 5 seconds.
    assert!(run.asked("own").is_empty());
    run.wait(1);
    assert_eq!(run.asked("own").len(), 1);
    let asked = run.last_asked("own");
    assert_eq!(asked.count("see #1 and #2"), 1);
    assert_eq!(asked.count("could not load #1: not found"), 1);
    assert_eq!(asked.count("could not load #2: timed out"), 1);
    assert_eq!(run.cancelled("tracker"), 1);
}

#[test]
fn c_kept_for_the_session() {
    let mut run = tracked("p03-c").start();
    run.will("own", ["one", "two", "three"].map(Reply::says));
    run.say("fix #142");
    run.finish("tracker", &issue("the old title"));
    run.say("again #142");
    // Free: from here on.
    assert_eq!(run.started("tracker").len(), 1);
    assert_eq!(run.last_asked("own").count("the old title"), 2);
    run.say("/refresh #142");
    run.finish("tracker", &issue("the new title"));
    run.say("once more #142");
    assert_eq!(run.started("tracker").len(), 2);
    let asked = run.last_asked("own");
    assert!(asked.before("once more #142", "the new title"));
    assert_eq!(asked.count("the new title"), 1);
}

#[test]
fn a_failed_issue_is_tried_again_and_a_loaded_one_outlives_a_restart() {
    let mut run = tracked("p03-again").start();
    run.will("own", ["one", "two", "three"].map(Reply::says));
    // Free: all of it.
    run.say("fix #7");
    run.fail_call("tracker", "no network");
    run.say("now #7");
    run.finish("tracker", &issue("a leak"));
    assert!(run.last_asked("own").before("now #7", "a leak"));
    assert!(run.quit().success);
    run.restart();
    run.say("and #7");
    assert_eq!(run.started("tracker").len(), 2);
    assert_eq!(run.last_asked("own").count("How to see a leak."), 2);
}

#[test]
fn only_what_stands_outside_code_is_a_reference() {
    let mut run = tracked("p03-code").start();
    // Free: all of it.
    run.say("C#4, #4a and ``a ` #5``\n```\n#6\n```\nbut (#8), #8 and #9.");
    let asked: Vec<_> = run.started("tracker").into_iter().map(|it| it.0).collect();
    assert_eq!(asked, ["#8", "#9"]);
    run.finish("tracker", &issue("eight"));
    run.finish("tracker", &issue("nine"));
    run.reply("own", Reply::says("done"));
    run.say("nothing named");
    assert!(run.last_asked("own").has("nothing named"));
    assert_eq!(run.started("tracker").len(), 2);
}

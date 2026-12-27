use super::DuplicateCallsPlugin;
use crate::kit::{Asked, Companion, Kit, Reply, Run, State, Until, What, json};

fn kit(name: &str) -> Kit {
    Kit::new(name)
        .plugin::<DuplicateCallsPlugin>()
        .reading_tool("fetch", "url")
}

/// Starts it with the agents `names`, each of which asks for `fetch x`.
fn all_fetch(kit: Kit, names: &[&str]) -> Run {
    let mut run = kit.start();
    for name in names {
        run.add_agent(name);
        fetch(&mut run, name);
    }
    run
}

/// The user asks `agent`, which answers with a call of `fetch x`.
fn fetch(run: &mut Run, agent: &str) {
    let question = format!("{agent}, what is x?");
    run.say_to(agent, &question);
    let reply = Reply::calls("fetch", json!({ "url": "x" }));
    run.reply_about("own", &question, reply);
}

/// Where each `fetch` that started stands.
fn fetches(run: &Run) -> Vec<State> {
    run.started("fetch").into_iter().map(|it| it.1).collect()
}

/// The requests `agent` made.
fn asked_by(run: &Run, agent: &str) -> Vec<Asked> {
    let mut asked = run.asked("own");
    asked.retain(|it| it.agent == agent);
    asked
}

/// What `agent` read as the result of its `fetch x`: who says it, and what.
#[track_caller]
fn read_by(run: &Run, agent: &str) -> (String, String) {
    let asked = asked_by(run, agent);
    assert_eq!(asked.len(), 2, "requests of {agent}");
    let result = asked.last().and_then(|it| it.result_of("fetch"));
    result
        .map(|it| (it.who.clone(), it.text.clone()))
        .unwrap_or_default()
}

fn result(text: &str) -> (String, String) {
    ("result".to_owned(), text.to_owned())
}

#[test]
fn a_two_agents() {
    let mut run = all_fetch(kit("p11-a"), &["P", "Q"]);
    assert_eq!(fetches(&run), [State::Open]);
    run.finish("fetch", "42");
    assert_eq!(fetches(&run), [State::Answered]);
    // Free: nothing tells that it was shared.
    assert_eq!(read_by(&run, "P"), result("42"));
    assert_eq!(read_by(&run, "Q"), result("42"));
}

#[test]
fn b_a_change_in_between() {
    let mut run = kit("p11-b").file("a.txt", "old").start();
    let read = json!({ "path": "a.txt" });
    run.say("renew it");
    let reply = Reply::calls("read", read.clone())
        .call("write", json!({ "path": "a.txt", "content": "new" }))
        .call("read", read);
    run.reply("own", reply);
    let lines = run.last_asked("own").messages;
    let reads = lines
        .iter()
        .filter(|it| it.who == "result" && it.call.starts_with("read"));
    let reads: Vec<_> = reads.map(|it| it.text.trim_end()).collect();
    assert_eq!(reads, ["old", "new"]);
    assert_eq!(run.started("read").len(), 2);
}

#[test]
fn c_the_first_is_stopped() {
    let mut run = all_fetch(kit("p11-c"), &["P", "Q"]);
    run.stop_agent("P");
    assert_eq!(fetches(&run), [State::GivenUp, State::Open]);
    run.finish("fetch", "42");
    assert_eq!(read_by(&run, "Q"), result("42"));
    assert_eq!(asked_by(&run, "P").len(), 1);
}

#[test]
fn d_refused_for_one() {
    let guard = || Companion::refuses("guard", "fetch", "").only_for("P");
    for names in [["P", "Q"], ["Q", "P"]] {
        let name = format!("p11-d-{}-first", names.concat());
        let mut run = all_fetch(kit(&name).with(guard()), &names);
        assert_eq!(fetches(&run), [State::Open]);
        let (who, why) = read_by(&run, "P");
        assert_eq!(who, "failed");
        assert!(why.contains("guard refuses it"));
        run.finish("fetch", "42");
        assert_eq!(read_by(&run, "Q"), result("42"));
    }
}

#[test]
fn twice_in_one_reply() {
    let mut run = kit("p11-reply").start();
    run.say("look for it");
    let query = json!({ "query": "it" });
    let other = json!({ "query": "that" });
    let reply = Reply::calls("grep", query.clone())
        .call("grep", other.clone())
        .call("grep", query.clone());
    run.reply("own", reply);
    let started: Vec<_> = run.started("grep").into_iter().map(|it| it.0).collect();
    assert_eq!(started, [query.to_string(), other.to_string()]);
    run.finish("grep", "here");
    run.finish("grep", "there");
    let lines = run.last_asked("own").messages;
    let results = lines.iter().filter(|it| it.who == "result");
    let results: Vec<_> = results.map(|it| it.text.as_str()).collect();
    assert_eq!(results, ["here", "there", "here"]);
}

#[test]
fn a_waiting_one_is_stopped() {
    let mut run = all_fetch(kit("p11-waiting"), &["P", "Q"]);
    run.stop_agent("Q");
    assert_eq!(fetches(&run), [State::Open]);
    run.finish("fetch", "42");
    assert_eq!(read_by(&run, "P"), result("42"));
    assert_eq!(asked_by(&run, "Q").len(), 1);
}

#[test]
fn nothing_is_kept() {
    let mut run = all_fetch(kit("p11-kept"), &["P"]);
    run.finish("fetch", "42");
    run.add_agent("Q");
    fetch(&mut run, "Q");
    assert_eq!(fetches(&run), [State::Answered, State::Open]);
}

#[test]
fn the_first_fails() {
    let mut run = all_fetch(kit("p11-fails"), &["P", "Q", "R"]);
    run.fail_call("fetch", "no network");
    assert_eq!(read_by(&run, "P").0, "failed");
    // Free: one of the others runs in its place, for both.
    assert_eq!(fetches(&run), [State::Answered, State::Open]);
    run.finish("fetch", "42");
    assert_eq!(fetches(&run).len(), 2);
    assert_eq!(read_by(&run, "Q"), result("42"));
    assert_eq!(read_by(&run, "R"), result("42"));
}

#[test]
fn a_held_first_keeps_nobody_waiting() {
    let held = Companion::holds("careful", What::Calls("fetch"), Until::Never).only_for("P");
    let mut run = all_fetch(kit("p11-held").with(held), &["P", "Q"]);
    // Free: the one that needs no approval runs.
    assert_eq!(fetches(&run), [State::Open]);
    run.finish("fetch", "42");
    assert_eq!(read_by(&run, "Q"), result("42"));
    assert_eq!(asked_by(&run, "P").len(), 1);
}

#[test]
fn a_shared_read_is_as_good_as_ones_own() {
    // Both reads are let go at the same moment.
    let slow = Companion::holds("slow", What::Calls("read"), Until::Millis(1000));
    let mut run = kit("p11-seen").with(slow).file("a.txt", "old").start();
    for name in ["P", "Q"] {
        run.add_agent(name);
        run.say_to(name, "look");
        run.reply("own", Reply::calls("read", json!({ "path": "a.txt" })));
    }
    run.wait(1);
    assert_eq!(run.started("read").len(), 1);
    let write = |text| Reply::calls("write", json!({ "path": "a.txt", "content": text }));
    // Free: whose read did not run cannot tell, not from its write either.
    run.stop_agent("P");
    run.reply("own", write("new"));
    assert_eq!(run.file("a.txt").as_deref(), Some("new"));
}

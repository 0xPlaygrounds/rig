use super::SearchPartyPlugin;
use crate::kit::{Asked, Companion, Kit, Line, MAIN, Reply, Run, Until, What, count, json};

/// The plugin with its searchers on the model `helper`.
fn kit(name: &str) -> Kit {
    Kit::new(name)
        .plugin::<SearchPartyPlugin>()
        .settings("[search_party]\nmodel = \"kit/helper\"")
}

fn search(places: &[&str]) -> Reply {
    let question = "where is the retry?";
    Reply::calls(
        "search_party",
        json!({ "question": question, "places": places }),
    )
}

fn report(text: &str) -> Reply {
    Reply::calls("report", json!({ "text": text }))
}

fn redirect(name: &str, text: &str) -> Reply {
    Reply::calls("redirect", json!({ "name": name, "text": text }))
}

/// `src` and `docs` search, and the agent's turn is over.
fn searching(kit: Kit) -> Run {
    let mut run = kit.start();
    run.will("own", [search(&["src", "docs"]), Reply::says("looking")]);
    run.say("find the retry");
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.waiting("helper"), 2);
    run
}

/// The last request of the searcher `name`.
fn asked_by(run: &Run, name: &str) -> Asked {
    let mut all = run.asked("helper").into_iter();
    let last = all.rfind(|asked| asked.agent == name);
    assert!(last.is_some(), "{name} made no request");
    last.unwrap_or_else(|| run.last_asked("helper"))
}

fn requests_of(run: &Run, name: &str) -> usize {
    let all = run.asked("helper").into_iter();
    all.filter(|asked| asked.agent == name).count()
}

/// How many messages of `asked` are from the searcher `name` and say `text`.
fn said_by(asked: &Asked, name: &str, text: &str) -> usize {
    let title = format!("{name:?}");
    let says =
        |line: &&Line| line.who == "user" && line.text.contains(&title) && line.text.contains(text);
    asked.messages.iter().filter(says).count()
}

#[test]
fn a_a_find_on_the_way() {
    let mut run = searching(kit("p17-a"));
    let asked = run.last_asked("own");
    let names = asked.result_of("search_party").map(|it| it.text.clone());
    assert!(names.is_some_and(|it| it.contains("src") && it.contains("docs")));
    let docs = asked_by(&run, "docs");
    assert!(docs.has("where is the retry?") && docs.has("Look in: docs"));
    // Free: no tool that may change something.
    assert_eq!(docs.tools, ["grep", "read", "report"]);
    assert!(!asked.tools.contains(&"report".to_owned()));

    run.reply_about("helper", "Look in: src", report("retry in net.rs"));
    // Free: it starts a turn.
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(said_by(&run.last_asked("own"), "src", "retry in net.rs"), 1);
    assert_eq!(requests_of(&run, "src"), 2);
    let grep = Reply::calls("grep", json!({ "query": "retry" }));
    run.reply_about("helper", "Look in: docs", grep);
    run.finish("grep", "nothing in the docs");
    run.reply("own", redirect("docs", "look for net.rs"));
    // The instructions wait for the request after the one under way.
    run.reply_about("helper", "Look in: docs", Reply::says("nothing"));
    let docs = asked_by(&run, "docs");
    assert!(docs.before("nothing in the docs", "look for net.rs"));
    assert_eq!(requests_of(&run, "src"), 2);
    assert_eq!(run.waiting("helper"), 2);
    run.reply("own", Reply::says("told docs"));
    assert_eq!(count(&run.conversation(), "retry in net.rs"), 1);
}

#[test]
fn a_find_leaves_the_agents_own_call_alone() {
    let mut run = searching(kit("p17-a-calls"));
    run.say("and the cache?");
    run.reply("own", Reply::calls("grep", json!({ "query": "cache" })));
    let requests = run.asked("own").len();
    run.reply_about("helper", "Look in: src", report("retry in net.rs"));
    run.reply_about("helper", "Look in: docs", Reply::says("nothing"));
    assert_eq!(run.asked("own").len(), requests);
    run.finish("grep", "cache.rs");
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), requests + 1);
    let result = asked.result_of("grep").map(|line| line.text.as_str());
    assert_eq!(result, Some("cache.rs"));
    assert_eq!(said_by(&asked, "src", "retry in net.rs"), 1);
    assert_eq!(said_by(&asked, "docs", "Done. nothing"), 1);
}

#[test]
fn b_called_off() {
    let mut run = searching(kit("p17-b"));
    run.reply_about("helper", "Look in: docs", report("see faq.md"));
    let call = Reply::calls("call_off", json!({ "name": "docs" }));
    run.reply("own", call);
    assert_eq!(run.waiting("helper"), 1);
    let grep = Reply::calls("grep", json!({ "query": "more" }));
    run.reply_late("helper", grep);
    run.reply("own", Reply::says("docs is off"));
    run.wait(60);
    assert_eq!(requests_of(&run, "docs"), 2);
    assert!(run.started("grep").is_empty());
    assert_eq!(count(&run.conversation(), "see faq.md"), 1);
    run.reply("helper", report("retry in net.rs"));
    assert_eq!(said_by(&run.last_asked("own"), "src", "retry in net.rs"), 1);
    assert_eq!(requests_of(&run, "src"), 2);
}

#[test]
fn c_stopped() {
    let keeps = Companion::holds("keeps", What::Reports, Until::Stopped);
    let mut run = searching(kit("p17-c").with(keeps.only_for(MAIN)));
    run.reply_about("helper", "Look in: src", report("retry in net.rs"));
    assert_eq!(run.asked("own").len(), 2);
    run.stop();
    run.wait(60);
    assert_eq!(run.waiting("helper"), 0);
    assert_eq!((run.asked("own").len(), run.asked("helper").len()), (2, 3));
    run.say("what do we know?");
    let asked = run.last_asked("own");
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(said_by(&asked, "src", "retry in net.rs"), 1);
    assert_eq!(said_by(&asked, "src", "Stopped"), 1);
    assert_eq!(said_by(&asked, "docs", "Stopped"), 1);
}

#[test]
fn c_stopped_in_a_turn_or_alone() {
    let mut run = searching(kit("p17-c-turn"));
    run.say("and the cache?");
    run.stop_agent("docs");
    assert_eq!(run.waiting("helper"), 1);
    run.reply("own", Reply::calls("grep", json!({ "query": "cache" })));
    run.finish("grep", "cache.rs");
    assert_eq!(said_by(&run.last_asked("own"), "docs", "Stopped"), 1);
    run.stop();
    assert_eq!(run.waiting("helper"), 0);
    run.say("what do we know?");
    let asked = run.last_asked("own");
    assert_eq!(said_by(&asked, "src", "Stopped"), 1);
    assert_eq!(said_by(&asked, "docs", "Stopped"), 1);
}

#[test]
fn d_restart() {
    let mut run = kit("p17-d").start();
    run.will("own", [search(&["src", "docs"])]);
    run.say("find the retry");
    // The agent waits for its model.
    run.reply_about("helper", "Look in: src", report("retry in net.rs"));
    assert_eq!((run.asked("own").len(), run.asked("helper").len()), (2, 3));
    run.kill();
    run.restart();
    // Free: nothing goes on by itself.
    assert_eq!((run.asked("own").len(), run.asked("helper").len()), (2, 3));
    run.say("go on");
    let asked = run.last_asked("own");
    assert_eq!(asked.count("retry in net.rs"), 1);
    assert_eq!(said_by(&asked, "src", "Interrupted"), 1);
    assert_eq!(said_by(&asked, "docs", "Interrupted"), 1);
    run.reply("own", redirect("src", "look for net.rs"));
    let src = asked_by(&run, "src");
    assert_eq!(requests_of(&run, "src"), 3);
    // Free: it goes on with what it knows.
    assert!(src.before("retry in net.rs", "look for net.rs"));
    assert_eq!(requests_of(&run, "docs"), 1);
}

#[test]
fn d_a_report_that_was_held_is_not_lost() {
    let slow = Companion::holds("slow", What::Reports, Until::Millis(1000));
    let mut run = searching(kit("p17-d-held").with(slow.only_for(MAIN)));
    run.reply_about("helper", "Look in: src", report("retry in net.rs"));
    assert_eq!(run.asked("own").len(), 2);
    run.kill();
    run.restart();
    run.wait(2);
    assert_eq!(run.asked("own").len(), 2);
    run.say("go on");
    let asked = run.last_asked("own");
    assert_eq!(said_by(&asked, "src", "retry in net.rs"), 1);
    assert_eq!(said_by(&asked, "src", "Interrupted"), 1);
    // Nor does it come again.
    run.reply("own", Reply::says("fine"));
    run.kill();
    run.restart();
    run.wait(2);
    assert_eq!(count(&run.conversation(), "retry in net.rs"), 1);
    assert_eq!(count(&run.conversation(), "Interrupted"), 2);
}

#[test]
fn a_last_word_is_a_report_and_so_is_a_failure() {
    let mut run = searching(kit("p17-ends"));
    let nothing = Reply::says("nothing here").tokens(20, 4);
    run.reply_about("helper", "Look in: docs", nothing);
    let asked = run.last_asked("own");
    assert_eq!(said_by(&asked, "docs", "Done. nothing here"), 1);
    assert_eq!(asked.count("No searcher is working"), 0);
    run.reply("own", Reply::says("one left"));
    run.reply("helper", Reply::refused("no credit"));
    let asked = run.last_asked("own");
    assert_eq!(said_by(&asked, "src", "HTTP 400"), 1);
    // Free: that all are done.
    assert_eq!(asked.count("No searcher is working"), 1);
    assert_eq!(run.used().get("helper"), Some(&(20, 4)));
    // Free: one that is done starts again.
    run.reply("own", redirect("docs", "look again"));
    let docs = asked_by(&run, "docs");
    assert!(docs.before("nothing here", "look again"));
    run.reply("own", Reply::says("again"));
    run.reply("helper", Reply::says("found it now"));
    let asked = run.last_asked("own");
    assert_eq!(said_by(&asked, "docs", "Done. found it now"), 1);
}

#[test]
fn a_searcher_changes_nothing_and_sends_nobody() {
    let mut run = searching(kit("p17-refused"));
    let shell = Reply::calls("shell", json!({ "command": "rm x" }));
    let more = json!({ "question": "deeper", "places": ["a"] });
    run.reply_about("helper", "Look in: src", shell.call("search_party", more));
    assert!(run.started("shell").is_empty());
    let src = asked_by(&run, "src");
    for call in ["shell", "search_party"] {
        let result = src.result_of(call).map(|line| line.who.as_str());
        assert_eq!(result, Some("failed"), "{call}");
    }
    let mut agents = run.agents();
    agents.sort();
    assert_eq!(agents, ["docs", MAIN, "src"]);
}

#[test]
fn too_many_places_and_an_unknown_name_are_refused() {
    let mut run = kit("p17-bounds").start();
    // Free, all of it.
    let many = ["a", "b", "c", "d", "e", "f"];
    run.will("own", [search(&many), redirect("x", "go")]);
    run.say("find the retry");
    let asked = run.last_asked("own");
    for call in ["search_party", "redirect"] {
        let result = asked.result_of(call).map(|line| line.who.as_str());
        assert_eq!(result, Some("failed"), "{call}");
    }
    assert_eq!(run.agents(), [MAIN]);
}

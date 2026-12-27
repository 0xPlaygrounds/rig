use super::SteerAndQueuePlugin;
use crate::kit::{Kit, Line, Reply, Run, count, json};

fn start(name: &str) -> Run {
    Kit::new(name).plugin::<SteerAndQueuePlugin>().start()
}

fn shell() -> Reply {
    Reply::calls("shell", json!({ "command": "make" }))
}

/// The user stopped a turn whose model had not answered, with `X` sent as
/// steering and `Z` queued.
fn stopped(name: &str) -> Run {
    let mut run = start(name);
    run.say("begin");
    run.say("X");
    run.queue("Z");
    run.stop();
    assert!(!run.busy());
    run
}

/// `go on`, after [`stopped`]: with `X`, and then `Z` on its own.
fn goes_on(run: &mut Run) {
    run.wait(5);
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(run.input(), "");
    run.say("go on");
    assert_eq!(run.asked("own").len(), 2);
    let asked = run.last_asked("own");
    assert_eq!(
        (said(&asked.messages, "X"), said(&asked.messages, "Z")),
        (1, 0)
    );
    assert_eq!(said(&asked.messages, "go on"), 1);
    // Free: the order.
    assert!(asked.before("X", "go on"));
    run.reply("own", Reply::says("I went on"));
    // Free: that `Z` starts right then.
    assert_eq!(run.asked("own").len(), 3);
    let asked = run.last_asked("own");
    assert_eq!(
        (said(&asked.messages, "X"), said(&asked.messages, "Z")),
        (1, 1)
    );
    run.reply("own", Reply::says("done"));
    assert!(!run.busy());
    assert_eq!(run.asked("own").len(), 3);
}

/// How many lines the user wrote that are just `text`.
fn said(lines: &[Line], text: &str) -> usize {
    let is = |line: &&Line| line.who == "user" && line.text == text;
    lines.iter().filter(is).count()
}

/// What `/pending` lists.
fn listed(run: &mut Run) -> String {
    run.say("/pending");
    run.notices().pop().unwrap_or_default()
}

#[test]
fn a_steer_past_a_running_tool() {
    let mut run = start("p02-a");
    run.will("own", [shell()]);
    run.say("build it");
    assert_eq!(run.asked("own").len(), 1);
    run.say("use tabs");
    // Free: at once.
    assert_eq!(run.asked("own").len(), 2);
    let asked = run.last_asked("own");
    let note = asked.result_of("shell").map(|line| line.text.clone());
    assert!(note.is_some_and(|note| note.contains("Not finished yet")));
    assert!(asked.before("Not finished yet", "use tabs"));
    run.finish("shell", "built");
    run.reply("own", Reply::says("with tabs"));
    let asked = run.last_asked("own");
    assert_eq!((asked.count("built"), asked.count("use tabs")), (1, 1));
    run.reply("own", Reply::says("done"));
    assert!(!run.busy());
    assert_eq!(count(&run.conversation(), "built"), 1);
}

#[test]
fn b_one_queued_message_per_turn() {
    let mut run = start("p02-b");
    run.say("fix it");
    run.queue("update docs");
    run.queue("bump version");
    assert_eq!(run.asked("own").len(), 1);
    run.reply("own", Reply::says("fixed"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.asked("own").len(), 2);
    let asked = run.last_asked("own");
    assert_eq!(asked.count("update docs"), 1);
    // Free: only one.
    assert!(!asked.has("bump version"));
    run.reply("own", Reply::says("updated"));
    assert_eq!(run.asked("own").len(), 3);
    let asked = run.last_asked("own");
    assert_eq!(asked.count("update docs"), 1);
    assert_eq!(asked.count("bump version"), 1);
    assert!(asked.before("update docs", "bump version"));
    run.reply("own", Reply::says("bumped"));
    assert_eq!(run.turns(), ["answered"; 3]);
    assert_eq!(run.asked("own").len(), 3);
}

#[test]
fn c_stop() {
    let mut run = stopped("p02-c");
    goes_on(&mut run);
}

#[test]
fn d_restart() {
    let mut run = stopped("p02-d");
    run.kill();
    run.restart();
    // Free: that no request is made.
    assert_eq!(run.asked("own").len(), 1);
    // Free: the layout.
    assert_eq!(listed(&mut run), "1. (steering) X\n2. (queued) Z");
    goes_on(&mut run);
}

#[test]
fn a_crash_in_a_running_turn_loses_nothing() {
    let mut run = start("p02-crash");
    run.say("begin");
    run.say("X");
    run.queue("Z");
    // Free: the layout.
    assert_eq!(listed(&mut run), "1. (steering) X\n2. (queued) Z");
    run.kill();
    run.restart();
    assert_eq!(listed(&mut run), "1. (steering) X\n2. (queued) Z");
    goes_on(&mut run);
}

#[test]
fn a_failed_turn_keeps_the_queue_too() {
    let mut run = start("p02-failed");
    run.say("begin");
    run.queue("Z");
    // Free: all of it.
    run.reply("own", Reply::refused("out of credit"));
    assert_eq!(run.asked("own").len(), 1);
    assert_eq!(listed(&mut run), "1. (queued) Z");
    run.say("begin");
    assert!(!run.last_asked("own").has("Z"));
    run.reply("own", Reply::says("begun"));
    assert_eq!(run.last_asked("own").count("Z"), 1);
    assert_eq!(run.asked("own").len(), 3);
}

#[test]
fn queueing_after_a_stop_keeps_the_order() {
    let mut run = stopped("p02-order");
    run.queue("W");
    // `W` is the user's word to go on, and `Z` was first.
    let asked = run.last_asked("own");
    assert_eq!(
        (said(&asked.messages, "Z"), said(&asked.messages, "W")),
        (1, 0)
    );
    run.reply("own", Reply::says("Z is done"));
    assert_eq!(said(&run.last_asked("own").messages, "W"), 1);
    run.reply("own", Reply::says("W is done"));
    let conversation = run.conversation();
    let each = ["X", "Z", "W"].map(|text| said(&conversation, text));
    assert_eq!((each, run.asked("own").len()), ([1; 3], 3));
}

#[test]
fn pending_drops_and_steers() {
    let mut run = start("p02-pending");
    run.will("own", [shell()]);
    run.say("build it");
    run.queue("first");
    run.queue("second");
    // Free: all of it.
    run.say("/pending drop 1");
    assert_eq!(listed(&mut run), "1. (queued) second");
    run.say("/pending steer 1");
    let asked = run.last_asked("own");
    assert_eq!((run.asked("own").len(), asked.count("second")), (2, 1));
    assert_eq!(listed(&mut run), "Nothing waits to be sent.");
    run.say("third");
    assert_eq!(listed(&mut run), "1. (steering) third");
    run.say("/pending drop 1");
    run.say("/pending drop 7");
    assert_eq!(run.input(), "/pending drop 7");
    run.finish("shell", "built");
    run.will("own", [Reply::says("done")]);
    run.reply("own", Reply::says("working"));
    assert!(!run.busy());
    let conversation = run.conversation();
    assert_eq!(
        (count(&conversation, "first"), count(&conversation, "third")),
        (0, 0)
    );
}

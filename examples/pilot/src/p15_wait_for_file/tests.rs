use super::WaitForFilePlugin;
use crate::kit::{Kit, Reply, Run, json};

fn kit(name: &str) -> Kit {
    Kit::new(name).plugin::<WaitForFilePlugin>()
}

fn wait_for_log() -> Reply {
    let wanted = json!({ "path": "server.log", "contains": "listening" });
    Reply::calls("wait_for_file", wanted)
}

/// Waiting for a line of `server.log`, which has another one.
fn starting(name: &str) -> Run {
    let mut run = kit(name).start();
    run.will("own", [wait_for_log()]);
    run.say("start the server");
    run.wait(2);
    assert_eq!(run.asked("own").len(), 1);
    run.write_file("server.log", "starting\n");
    run.wait(2);
    assert_eq!(run.asked("own").len(), 1);
    run
}

/// How the last request shows the result of the wait: who says it, and what.
#[track_caller]
fn result(run: &Run) -> (String, String) {
    let asked = run.last_asked("own");
    let line = asked.result_of("wait_for_file");
    line.map(|line| (line.who.clone(), line.text.clone()))
        .unwrap_or_default()
}

#[test]
fn a_a_line_appears() {
    let mut run = starting("p15-a");
    run.write_file("server.log", "starting\nlistening on 80\n");
    // Free: within one second.
    run.wait(1);
    assert_eq!(run.asked("own").len(), 2);
    let (who, text) = result(&run);
    assert_eq!(who, "result");
    // Free: the line, and how long it took.
    assert!(text.contains("listening on 80") && !text.contains("starting"));
    assert!(text.contains(" s)"));
}

#[test]
fn b_written_in_the_same_reply() {
    let mut run = kit("p15-b").start();
    let write = json!({ "path": "out.txt", "content": "made" });
    let wait = Reply::calls("wait_for_file", json!({ "path": "out.txt" }));
    run.will("own", [wait.call("write", write)]);
    run.say("make it");
    run.wait(1);
    assert_eq!(run.file("out.txt").as_deref(), Some("made"));
    // Free: that nothing holds the write up.
    assert_eq!(run.asked("own").len(), 2);
    assert_eq!(result(&run).0, "result");
    assert!(result(&run).1.contains("out.txt"));
}

#[test]
fn c_not_in_time() {
    let log: String = (1..=8).map(|nth| format!("line {nth}\n")).collect();
    let mut run = kit("p15-c").file("server.log", &log).start();
    let wanted = json!({ "path": "server.log", "contains": "listening", "timeout_secs": 20 });
    run.will("own", [Reply::calls("wait_for_file", wanted)]);
    run.say("wait for it");
    run.wait(19);
    // Free: no reminder after 15 seconds.
    assert_eq!(run.asked("own").len(), 1);
    run.wait(1);
    assert_eq!(run.asked("own").len(), 2);
    let (who, text) = result(&run);
    assert!(text.contains("not happened yet"));
    // Free: no failure, with the last 5 lines.
    assert_eq!(who, "result");
    assert!(text.ends_with("line 4\nline 5\nline 6\nline 7\nline 8"));
    assert!(!text.contains("line 3"));
    // The wait changed nothing.
    assert_eq!(run.file("server.log").as_ref(), Some(&log));
}

#[test]
fn d_stopped() {
    let mut run = starting("p15-d");
    run.stop();
    assert!(!run.busy());
    run.say("what is up?");
    assert_eq!(run.asked("own").len(), 2);
    let (who, text) = result(&run);
    assert_eq!(who, "failed");
    assert!(text.contains("Stopped"));
    // Free: the lines seen until then.
    assert!(text.contains("starting"));
    run.reply("own", Reply::says("nothing"));
    run.write_file("server.log", "listening on 80\n");
    run.wait(5);
    assert_eq!(run.asked("own").len(), 2);
    assert!(!run.sees("listening on 80"));
}

#[test]
fn what_is_so_already_is_found() {
    let kit = kit("p15-already").file("server.log", "listening on 80\n");
    let mut run = kit.start();
    run.will("own", [wait_for_log()]);
    run.say("is it up?");
    // Free: at once.
    assert_eq!(run.asked("own").len(), 2);
    assert!(result(&run).1.contains("listening on 80"));
}

#[test]
fn a_wait_without_a_limit_of_its_own_ends_too() {
    let mut run = kit("p15-ends").start();
    let forever = json!({ "path": "never", "timeout_secs": 100_000 });
    let forever = Reply::calls("wait_for_file", forever);
    run.will("own", [wait_for_log(), forever]);
    run.say("wait");
    // Free: after 60 seconds, and 600 at most.
    run.wait(59);
    assert_eq!(run.asked("own").len(), 1);
    run.wait(1);
    assert_eq!(run.asked("own").len(), 2);
    assert!(result(&run).1.contains("not happened yet"));
    run.wait(599);
    assert_eq!(run.asked("own").len(), 2);
    run.wait(1);
    assert_eq!(run.asked("own").len(), 3);
}

#[test]
fn a_word_gets_through_and_the_file_may_come_and_go() {
    let mut run = starting("p15-steer");
    // Free: all of it.
    run.remove_file("server.log");
    run.wait(1);
    run.say("use port 80");
    assert!(run.last_asked("own").has("use port 80"));
    run.reply("own", Reply::says("I will"));
    run.write_file("server.log", "listening on 80\n");
    run.wait(1);
    assert_eq!(run.last_asked("own").count("listening on 80"), 1);
}

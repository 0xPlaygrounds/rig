use super::LeftoverDetectorPlugin;
use crate::kit::{Kit, Reply, Run, count, json};

const OLD: &str = "// TODO: old\nfn a() {}\n";

fn kit(name: &str) -> Kit {
    let kit = Kit::new(name).plugin::<LeftoverDetectorPlugin>();
    kit.file("lib.rs", OLD)
}

fn edit(old: &str, new: &str) -> Reply {
    let edits = json!([{ "old_text": old, "new_text": new }]);
    Reply::calls("edit", json!({ "path": "lib.rs", "edits": edits }))
}

fn read() -> Reply {
    Reply::calls("read", json!({ "path": "lib.rs" }))
}

/// Adds a function with a `dbg!`, above the old line.
fn adds() -> Reply {
    edit(
        "// TODO: old",
        "fn b(x: u8) {\n    dbg!(x);\n}\n// TODO: old",
    )
}

/// The turn added a `dbg!` and answered `done`.
fn told(name: &str) -> Run {
    let mut run = kit(name).start();
    run.will("own", [read(), adds(), Reply::says("done")]);
    run.say("add b");
    assert!(
        run.file("lib.rs")
            .is_some_and(|text| text.contains("dbg!(x);"))
    );
    run
}

/// How many messages of the plugin the conversation has.
fn messages(run: &mut Run) -> usize {
    let conversation = run.conversation();
    conversation
        .iter()
        .filter(|it| it.who == "plugin leftovers")
        .count()
}

#[test]
fn a_one_nudge() {
    let mut run = told("p04-a");
    // Free: the same turn goes on, with the line's number.
    assert!(run.busy() && run.turns().is_empty());
    assert_eq!(run.asked("own").len(), 4);
    let asked = run.last_asked("own");
    let nudge = asked.messages.last().map(|it| it.text.clone());
    let nudge = nudge.unwrap_or_default();
    assert!(nudge.contains("dbg!(x);") && !nudge.contains("TODO: old"));
    assert!(nudge.contains("lib.rs:2: dbg!(x);"));
    run.will("own", [edit("    dbg!(x);\n", ""), Reply::says("removed")]);
    run.reply("own", read());
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(run.asked("own").len(), 6);
    assert_eq!(messages(&mut run), 1);
}

#[test]
fn b_kept_on_purpose() {
    let mut run = told("p04-b");
    run.reply("own", Reply::says("it stays"));
    assert_eq!(run.turns(), ["answered"]);
    // Free: from here on.
    run.will(
        "own",
        [edit("fn a() {}", "fn c() {}"), Reply::says("renamed")],
    );
    run.say("rename a");
    assert!(
        run.file("lib.rs")
            .is_some_and(|text| text.contains("fn c()"))
    );
    assert_eq!(run.turns(), ["answered", "answered"]);
    assert_eq!(messages(&mut run), 1);
}

#[test]
fn c_stopped() {
    let mut run = kit("p04-c").start();
    run.will("own", [read(), adds()]);
    run.say("add b");
    assert_eq!(run.asked("own").len(), 3);
    run.stop();
    assert!(!run.busy());
    assert_eq!(run.asked("own").len(), 3);
    assert_eq!(messages(&mut run), 0);
    // Free: what a stopped turn left is no news in the next.
    run.will("own", [Reply::says("nothing to do")]);
    run.say("and now?");
    assert!(!run.busy());
    assert_eq!(run.asked("own").len(), 4);
    assert_eq!(messages(&mut run), 0);
}

#[test]
fn d_off_across_a_restart() {
    let mut run = kit("p04-d").start();
    run.say("/leftovers off");
    assert!(run.quit().success);
    run.restart();
    // Free: all of it.
    run.will("own", [read(), adds(), Reply::says("done")]);
    run.say("add b");
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!(messages(&mut run), 0);
    run.say("/leftovers on");
    let more = edit("fn a() {}", "fn a() {} // FIXME");
    run.will("own", [more, Reply::says("done"), Reply::says("it stays")]);
    run.say("mark a");
    assert_eq!(messages(&mut run), 1);
    let conversation = run.conversation();
    assert_eq!(count(&conversation, "lib.rs:5: fn a() {} // FIXME"), 1);
}

#[test]
fn a_line_that_only_moved_is_not_listed() {
    let mut run = kit("p04-moved").start();
    let moves = edit(OLD, "fn a() {}\n// TODO: old\n// TODO: new\n");
    run.will("own", [read(), moves, Reply::says("done")]);
    run.say("move it");
    let asked = run.last_asked("own");
    let nudge = asked.messages.last().map(|it| it.text.clone());
    let nudge = nudge.unwrap_or_default();
    assert!(nudge.contains("TODO: new") && !nudge.contains("TODO: old"));
}

#[test]
fn a_new_file_is_checked_and_a_removed_one_is_not() {
    let mut run = kit("p04-files").start();
    let write =
        |path: &str, text: &str| Reply::calls("write", json!({ "path": path, "content": text }));
    let gone = Reply::calls("shell", json!({ "command": "rm b.js" }));
    let log = "console.log(1);\n";
    run.will("own", [write("a.js", log), write("b.js", log), gone]);
    run.say("write them");
    run.finish("shell", "");
    run.reply("own", Reply::says("done"));
    let conversation = run.conversation();
    assert_eq!(count(&conversation, "a.js:1: console.log(1);"), 1);
    assert_eq!(count(&conversation, "b.js:1:"), 0);
}

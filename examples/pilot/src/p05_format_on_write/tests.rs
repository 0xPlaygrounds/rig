use super::FormatOnWritePlugin;
use crate::kit::{Companion, Kit, Line, Reply, Run, json};

/// Writes the file in upper case, and notes that it ran.
const UPPER: &str = "echo ran >> runs\ntr a-z A-Z < \"$1\" > \"$1.up\" && mv \"$1.up\" \"$1\"\n";
/// Reports the lines over 10 characters.
const LONG: &str = "echo checked >> checks
awk 'length($0) > 10 { print \"line \" NR \" is too long\"; bad = 1 } END { exit bad }' \"$1\"\n";
/// Empties the file and fails.
const BROKEN: &str = ": > \"$1\"\necho bad syntax\nexit 1\n";

/// Writes half of the file, says so, and never ends.
const STUCK: &str = "echo ha > \"$1\"\necho > started
while [ ! -e never ]; do sleep 0.05; done\n";

const SETTINGS: &str = "
[format_on_write.txt]
formatter = 'sh upper.sh'
linter = 'sh long.sh'
[format_on_write.x]
formatter = 'sh broken.sh'
linter = 'sh long.sh'
[format_on_write.y]
formatter = 'sh stuck.sh'";

fn plain(name: &str) -> Kit {
    Kit::new(name)
        .file("upper.sh", UPPER)
        .file("long.sh", LONG)
        .file("broken.sh", BROKEN)
        .file("stuck.sh", STUCK)
}

fn kit(name: &str) -> Kit {
    plain(name)
        .plugin::<FormatOnWritePlugin>()
        .settings(SETTINGS)
}

fn write(path: &str, text: &str) -> Reply {
    Reply::calls("write", json!({ "path": path, "content": text }))
}

fn read(path: &str) -> Reply {
    Reply::calls("read", json!({ "path": path }))
}

/// What the model reads as the result of its last call.
#[track_caller]
fn result(run: &Run) -> Line {
    let last = run.last_asked("own").messages.pop();
    assert!(last.is_some());
    last.unwrap_or_else(|| Line {
        who: String::new(),
        text: String::new(),
        call: String::new(),
    })
}

/// Scenario A: one reply writes the file and reads it.
fn written(name: &str) -> Run {
    let mut run = kit(name).start();
    run.say("note it");
    let reply = write("a.txt", "hello world wide").call("read", json!({ "path": "a.txt" }));
    run.reply("own", reply);
    run
}

#[test]
fn a_written_then_read() {
    let run = written("p05-a");
    assert_eq!(run.file("a.txt").as_deref(), Some("HELLO WORLD WIDE"));
    let asked = run.last_asked("own");
    let wrote = asked.result_of("write").cloned();
    let wrote = wrote.unwrap_or_else(|| result(&run));
    assert_eq!(wrote.who, "result");
    assert!(wrote.text.contains("sh upper.sh"));
    assert!(wrote.text.contains("line 1 is too long"));
    // Free: the lines as they are now.
    assert!(wrote.text.contains("HELLO WORLD WIDE"));
    let read = asked.result_of("read").map(|it| it.text.trim_end());
    assert_eq!(read, Some("HELLO WORLD WIDE"));
}

#[test]
fn b_two_writes_in_a_row() {
    let mut run = written("p05-b");
    run.reply("own", write("a.txt", "bye"));
    assert_eq!(result(&run).who, "result");
    // Free: no new read is needed.
    assert_eq!(run.file("a.txt").as_deref(), Some("BYE"));
}

#[test]
fn c_the_formatter_fails() {
    let mut run = kit("p05-c").start();
    run.say("note it");
    run.reply("own", write("a.x", "x = ("));
    assert_eq!(run.file("a.x").as_deref(), Some("x = ("));
    let said = result(&run);
    assert_eq!(said.who, "result");
    assert!(said.text.contains("failed"));
    // Free: why, and that the linter runs.
    assert!(said.text.contains("bad syntax"));
    assert_eq!(run.file("checks").as_deref(), Some("checked\n"));
}

#[test]
fn d_changed_by_someone_else() {
    let mut run = written("p05-d");
    run.reply("own", write("a.txt", "bye"));
    run.write_file("a.txt", "mine");
    run.reply("own", write("a.txt", "again"));
    assert_eq!(result(&run).who, "failed");
    assert_eq!(run.file("a.txt").as_deref(), Some("mine"));
}

#[test]
fn an_edit_is_formatted_too() {
    let mut run = kit("p05-edit").file("sub/b.txt", "ONE\nTWO\n").start();
    run.say("change it");
    run.reply("own", read("sub/b.txt"));
    let edits = json!([{ "old_text": "TWO", "new_text": "three" }]);
    let edit = json!({ "path": "sub/b.txt", "edits": edits });
    run.reply("own", Reply::calls("edit", edit));
    assert_eq!(run.file("sub/b.txt").as_deref(), Some("ONE\nTHREE\n"));
    let said = result(&run);
    assert_eq!(said.who, "result");
    assert!(said.text.contains("Formatted by `sh upper.sh`"));
    // Free: only the line that changed.
    assert!(said.text.contains("now read:\nTHREE\n"));
}

#[test]
fn what_was_not_written_is_not_formatted() {
    let guard = Companion::refuses("guard", "write", "secret");
    let mut run = kit("p05-not").with(guard).file("a.txt", "old").start();
    run.say("change it");
    let edits = json!([{ "old_text": "not there", "new_text": "x" }]);
    let edit = json!({ "path": "a.txt", "edits": edits });
    let reply = write("secret.txt", "x").call("edit", edit);
    run.reply("own", reply);
    let lines = run.last_asked("own").messages;
    assert_eq!(lines.iter().filter(|it| it.who == "failed").count(), 2);
    assert_eq!(run.file("runs"), None);
    // Free: nor checked.
    assert_eq!(run.file("checks"), None);
    assert_eq!(run.file("a.txt").as_deref(), Some("old"));
}

#[test]
fn other_files_are_left_alone() {
    let told = |kit: Kit| {
        let mut run = kit.start();
        run.say("note it");
        run.reply("own", write("a.md", "hello world wide"));
        assert_eq!(run.file("a.md").as_deref(), Some("hello world wide"));
        result(&run)
    };
    // Free: the result is the one without the plugin.
    assert_eq!(told(kit("p05-md")), told(plain("p05-md-plain")));
}

#[test]
fn a_stop_leaves_the_file_whole() {
    let mut run = kit("p05-stop").start();
    run.say("note it");
    run.act_until(
        "the formatter wrote half",
        // A process may say so before it is listed.
        |run| run.file("started").is_some() && run.processes().len() == 1,
        |run| run.reply("own", write("a.y", "half and half")),
    );
    run.stop();
    run.processes_end();
    // Free: that it is the text before formatting.
    assert_eq!(run.file("a.y").as_deref(), Some("half and half"));
    assert_eq!(run.asked("own").len(), 1);
    run.say("go on");
    let asked = run.last_asked("own");
    let wrote = asked.result_of("write").map(|it| it.who.as_str());
    assert_eq!(wrote, Some("result"));
}

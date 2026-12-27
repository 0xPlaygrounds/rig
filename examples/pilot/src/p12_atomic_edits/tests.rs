use super::AtomicEditsPlugin;
use crate::kit::{Companion, Kit, Line, Reply, Run, Until, What, json};

fn plain(name: &str) -> Kit {
    Kit::new(name).file("a.txt", "one").file("b.txt", "other")
}

fn kit(name: &str) -> Kit {
    plain(name).plugin::<AtomicEditsPlugin>()
}

/// A reply being put together.
fn reply() -> Reply {
    Reply::says("")
}

trait Changes {
    fn edit(self, path: &str, old: &str, new: &str) -> Self;
    fn write(self, path: &str, text: &str) -> Self;
    fn read(self, path: &str) -> Self;
}

impl Changes for Reply {
    fn edit(self, path: &str, old: &str, new: &str) -> Self {
        let edits = json!([{ "old_text": old, "new_text": new }]);
        self.call("edit", json!({ "path": path, "edits": edits }))
    }

    fn write(self, path: &str, text: &str) -> Self {
        self.call("write", json!({ "path": path, "content": text }))
    }

    fn read(self, path: &str) -> Self {
        self.call("read", json!({ "path": path }))
    }
}

/// The model answers the user with `reply`.
fn play(kit: Kit, reply: Reply) -> Run {
    let mut run = kit.start();
    run.say("change it");
    run.reply("own", reply);
    run
}

/// The results the model reads in its last request, in order.
fn results(run: &Run) -> Vec<Line> {
    let mut lines = run.last_asked("own").messages;
    lines.retain(|it| matches!(it.who.as_str(), "result" | "failed"));
    lines
}

fn who(lines: &[Line]) -> Vec<&str> {
    lines.iter().map(|it| it.who.as_str()).collect()
}

fn a_txt(run: &Run) -> String {
    run.file("a.txt").unwrap_or_default()
}

#[test]
fn a_the_second_fails() {
    let changes = reply()
        .edit("a.txt", "one", "two")
        .edit("b.txt", "not there", "x")
        .write("c.txt", "new")
        .read("a.txt");
    let run = play(kit("p12-a"), changes);
    assert_eq!(a_txt(&run), "one");
    assert_eq!(run.file("c.txt"), None);
    let results = results(&run);
    assert_eq!(who(&results), ["failed", "failed", "failed", "result"]);
    // Free: what each says.
    for line in results.iter().take(3) {
        assert!(line.text.contains("Nothing was kept"), "{line}");
        assert!(line.text.contains("`edit b.txt`"), "{line}");
    }
    let read = results.last().map(|it| it.text.trim_end().to_owned());
    assert_eq!(read.as_deref(), Some("one"));
}

#[test]
fn b_same_file_twice() {
    let changes = reply()
        .edit("a.txt", "one", "two")
        .edit("a.txt", "two", "three");
    let run = play(kit("p12-b"), changes);
    assert_eq!(a_txt(&run), "three");
    // Free: both succeed.
    assert_eq!(who(&results(&run)), ["result", "result"]);
}

#[test]
fn c_asked_in_the_middle() {
    let asks = Companion::asks("careful", "write", "c.txt");
    let changes = reply().edit("a.txt", "one", "two").write("c.txt", "new");
    let mut run = play(kit("p12-c").with(asks), changes);
    assert_eq!(run.questions().len(), 1);
    assert_eq!(run.file("c.txt"), None);
    // Free: nor does the edit run.
    assert_eq!(a_txt(&run), "one");
    run.choose("No");
    assert_eq!(a_txt(&run), "one");
    assert_eq!(run.file("c.txt"), None);
    let results = results(&run);
    assert_eq!(who(&results), ["failed", "failed"]);
    // Free: both say why.
    for line in &results {
        assert!(line.text.contains("The user said no."), "{line}");
    }
}

#[test]
fn c_allowed_in_the_middle() {
    let asks = Companion::asks("careful", "write", "c.txt");
    let changes = reply().edit("a.txt", "one", "two").write("c.txt", "new");
    let mut run = play(kit("p12-c-yes").with(asks), changes);
    run.choose("Yes");
    assert_eq!(a_txt(&run), "two");
    assert_eq!(run.file("c.txt").as_deref(), Some("new"));
}

/// A group whose second call waits for ever, with `what` of it.
fn half_done(name: &str, what: What) -> Run {
    let slow = Companion::holds("slow", what, Until::Never);
    let changes = reply().edit("a.txt", "one", "two").write("c.txt", "new");
    play(kit(name).with(slow), changes)
}

/// The user stops it and goes on; what the model then reads.
fn after_a_stop(run: &mut Run) -> Vec<Line> {
    run.stop();
    run.say("go on");
    results(run)
}

#[test]
fn d_stopped_in_the_middle() {
    let mut run = half_done("p12-d", What::Results("write"));
    // The edit is done, the write is not.
    assert_eq!(a_txt(&run), "two");
    let results = after_a_stop(&mut run);
    assert_eq!(a_txt(&run), "one");
    assert_eq!(run.file("c.txt"), None);
    assert_eq!(who(&results), ["failed", "failed"]);
}

#[test]
fn d_stopped_before_the_second_starts() {
    let mut run = half_done("p12-d-calls", What::Calls("write"));
    let results = after_a_stop(&mut run);
    assert_eq!(a_txt(&run), "one");
    assert_eq!(run.file("c.txt"), None);
    assert_eq!(who(&results), ["failed", "failed"]);
}

#[test]
fn a_file_changed_since_is_left_alone() {
    let mut run = half_done("p12-since", What::Results("write"));
    run.write_file("a.txt", "mine");
    let results = after_a_stop(&mut run);
    assert_eq!(a_txt(&run), "mine");
    assert_eq!(run.file("c.txt"), None);
    assert_eq!(results.len(), 2);
    for line in &results {
        let left = line.text.split("Not put back").nth(1).unwrap_or_default();
        assert!(left.contains("a.txt") && !left.contains("c.txt"), "{line}");
    }
}

#[test]
fn all_succeed_as_without_the_plugin() {
    let made = |kit: Kit| {
        let changes = reply()
            .read("a.txt")
            .write("a.txt", "two")
            .edit("b.txt", "other", "another")
            .write("sub/c.txt", "new")
            .read("b.txt");
        let run = play(kit, changes);
        let files = ["a.txt", "b.txt", "sub/c.txt"].map(|path| run.file(path));
        // The results name no directory, so those of two runs are alike.
        (files, results(&run))
    };
    let (files, results) = made(kit("p12-all"));
    let expected = ["two", "another", "new"].map(|text| Some(text.to_owned()));
    assert_eq!(files, expected);
    assert_eq!(results.len(), 5);
    // Free: the results are alike too.
    assert_eq!((files, results), made(plain("p12-all-plain")));
}

#[test]
fn one_refused_keeps_all_from_running() {
    let guard = Companion::refuses("guard", "write", "c.txt");
    let changes = reply().edit("a.txt", "one", "two").write("c.txt", "new");
    let run = play(kit("p12-refused").with(guard), changes);
    assert_eq!(a_txt(&run), "one");
    assert_eq!(run.file("c.txt"), None);
    let results = results(&run);
    assert_eq!(who(&results), ["failed", "failed"]);
    assert!(
        results
            .iter()
            .all(|it| it.text.contains("guard refuses it"))
    );
}

#[test]
fn other_calls_are_no_part_of_it() {
    let changes = reply()
        .edit("a.txt", "one", "two")
        .call("shell", json!({ "command": "ls" }))
        .edit("b.txt", "not there", "x");
    let mut run = play(kit("p12-others"), changes);
    // It sees what the group left.
    assert_eq!(a_txt(&run), "one");
    run.finish("shell", "a.txt b.txt");
    let results = results(&run);
    assert_eq!(who(&results), ["failed", "result", "failed"]);
    assert!(results.iter().any(|it| it.text == "a.txt b.txt"));
}

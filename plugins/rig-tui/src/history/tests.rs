use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bevy_app::prelude::*;
use bevy_ecs::system::RunSystemOnce;
use rig_core::completion::Message;
use rig_core::conversation::{self, Author, Entry};
use rig_harness::commands::{AppCommandsExt, CommandArgs};
use rig_harness::pick::{Picked, Picker};
use rig_harness::rig_ecs::spawn::spawn_root;
use rig_harness::rig_memory::MemoryStore;

use super::*;
use crate::tests::{edit, input, press, type_text, typed, view_app};
use crate::view::{ShowAgent, TuiView};
use crate::{InputSystems, TuiKeys};

/// Sends `prompt`, which comes back to the input with no model to answer
/// it, and empties the input.
fn send(app: &mut App, prompt: &str) {
    type_text(app, prompt);
    press(app, "enter");
    edit(app, |input| drop(input.take()));
}

/// A conversation of the typed `prompts`, each answered, among messages
/// the user did not type: a plugin's note, a compaction summary, an
/// attached file and a helper agent's request.
fn conversation(prompts: &[&str]) -> Conversation {
    let mut conversation = conversation::Conversation::new();
    conversation.push(Entry::new(Message::user("summary")).by(Author::plugin("compaction")));
    for prompt in prompts {
        conversation.push(Message::user(*prompt));
        conversation.push(Message::assistant("ok"));
    }
    conversation.push(Message::user("<file path=\"a.txt\">\nfile text\n</file>"));
    conversation.push(Entry::new(Message::user("helper asks")).by(Author::agent("helper", None)));
    conversation.push(Entry::new(Message::user("build failed")).by(Author::plugin("build")));
    Conversation(conversation)
}

/// The history's entries.
fn entries(app: &App) -> Vec<String> {
    app.world().resource::<PromptHistory>().entries.clone()
}

/// Whether a completion list is open.
fn listing(app: &App) -> bool {
    let view = app.world().resource::<TuiView>();
    view.completion.open().is_some()
}

/// A first Up on typed text goes to its start, and only the next leaves it
/// for the history, which Down past the newest brings it back from.
#[test]
fn up_and_down_browse_the_history_a_plugin_supplies() {
    let (mut app, _) = view_app();
    app.world_mut().resource_mut::<PromptHistory>().entries = vec!["one".into(), "two".into()];
    type_text(&mut app, "first line");
    press(&mut app, "shift+enter");
    type_text(&mut app, "draft");
    press(&mut app, "up up");
    assert_eq!(
        (typed(&app).as_str(), input(&app).cursor()),
        ("first line\ndraft", 0)
    );
    press(&mut app, "up");
    assert_eq!(typed(&app), "two");
    press(&mut app, "up up");
    assert_eq!(typed(&app), "one");
    press(&mut app, "down down");
    assert_eq!(typed(&app), "first line\ndraft");
    assert_eq!(entries(&app), ["one", "two"]);
    // Down on the last line goes to the end of the text.
    press(&mut app, "ctrl+a down !");
    assert_eq!(typed(&app), "first line\ndraft!");
    // Ctrl+P goes to the history from anywhere on the first line.
    press(&mut app, "up ctrl+p");
    assert_eq!(typed(&app), "two");
}

/// A recalled slash command opens no list, so Up and Down walk past it both
/// ways; Tab makes it the person's to complete, and typing opens the list
/// as ever, which Up and Down then move in.
#[test]
fn up_and_down_walk_past_a_recalled_command_and_typing_still_completes() {
    let (mut app, _) = view_app();
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {});
    app.add_command("more", "Show more", |_: In<CommandArgs>| {});
    app.world_mut().resource_mut::<PromptHistory>().entries =
        vec!["older".into(), "/mo".into(), "newer".into()];
    type_text(&mut app, "draft");
    press(&mut app, "up up up");
    assert_eq!((typed(&app).as_str(), listing(&app)), ("/mo", false));
    press(&mut app, "up");
    assert_eq!(typed(&app), "older");
    press(&mut app, "down");
    assert_eq!((typed(&app).as_str(), listing(&app)), ("/mo", false));
    press(&mut app, "down down");
    assert_eq!(typed(&app), "draft");
    press(&mut app, "up up up tab");
    assert_eq!((typed(&app).as_str(), listing(&app)), ("/mo", true));
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/mo");
    assert!(listing(&app));
    press(&mut app, "down tab");
    assert_eq!(typed(&app), "/more ");
}

/// What the person typed and did not send goes to the history whenever
/// the input drops it, once, as typed, and blank text never.
#[test]
fn text_the_input_drops_unsent_goes_to_the_history() {
    let (mut app, _) = view_app();
    app.world_mut().resource_mut::<PromptHistory>().entries = vec!["old".into()];
    // A recalled prompt sent in place of the draft.
    type_text(&mut app, "draft one");
    press(&mut app, "ctrl+a up enter");
    edit(&mut app, |input| drop(input.take()));
    assert_eq!(entries(&app), ["draft one", "old"]);
    // Cleared.
    type_text(&mut app, "cleared");
    press(&mut app, "ctrl+c");
    assert_eq!(entries(&app).last().map(String::as_str), Some("cleared"));
    // Cleared while a prompt is recalled: the draft behind it.
    type_text(&mut app, "draft cleared");
    press(&mut app, "ctrl+a up ctrl+c");
    assert_eq!(
        entries(&app).last().map(String::as_str),
        Some("draft cleared")
    );
    // Replaced by a plugin while a prompt is recalled.
    type_text(&mut app, "draft two");
    press(&mut app, "ctrl+a up");
    edit(&mut app, |input| input.set("a template"));
    app.update();
    assert_eq!(entries(&app).last().map(String::as_str), Some("draft two"));
    // A recalled prompt edited is the person's: the draft before it is
    // kept, and Up keeps the edit as the draft.
    edit(&mut app, |input| drop(input.take()));
    type_text(&mut app, "draft three");
    press(&mut app, "ctrl+a up");
    type_text(&mut app, "!");
    press(&mut app, "ctrl+a up");
    assert_eq!(typed(&app), "draft three");
    press(&mut app, "down");
    assert_eq!(typed(&app), "draft two!");
    // Blank text is not kept, and nothing twice: the last cleared is the
    // newest, also within a frame.
    press(&mut app, "ctrl+c space ctrl+c a ctrl+c b ctrl+c a ctrl+c");
    // A recalled prompt edited and cleared in one frame: the edit is the
    // newest, after the draft behind it.
    type_text(&mut app, "draft four");
    press(&mut app, "ctrl+a up");
    press(&mut app, "! ctrl+c");
    // A prompt sent, then another cleared, in one frame: in that order.
    press(&mut app, "x enter y ctrl+c");
    edit(&mut app, |input| drop(input.take()));
    let kept = [
        "draft one",
        "old",
        "cleared",
        "draft cleared",
        "draft two",
        "draft three",
        "draft two!",
        "b",
        "a",
        "draft four",
        "a!",
        "x",
        "y",
    ];
    assert_eq!(entries(&app), kept);
}

#[test]
fn a_prompt_filtered_out_before_the_save_never_reaches_the_file() {
    let (mut app, _) = view_app();
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    app.world_mut().resource_mut::<PromptHistory>().file = Some(files.clone());
    app.add_systems(
        Update,
        (|mut history: ResMut<PromptHistory>| {
            history.entries.retain(|prompt| !prompt.contains("sk-"));
        })
        .after(HistorySystems::Record)
        .before(HistorySystems::Save),
    );
    for prompt in ["hello", "my key is sk-123", "bye"] {
        type_text(&mut app, prompt);
        press(&mut app, "enter");
        // No model answers it, so it comes back to the input.
        edit(&mut app, |input| drop(input.take()));
    }
    let saved = files.read_file(HISTORY_FILE).unwrap_or_default();
    assert_eq!(saved, b"\"hello\"\n\"bye\"\n");
    assert_eq!(
        app.world().resource::<PromptHistory>().entries,
        ["hello", "bye"]
    );
    // Read back by the next session.
    assert_eq!(PromptHistory::load(files).entries, ["hello", "bye"]);
}

/// A prompt a plugin rewrites before the save, such as with a key
/// redacted, is kept and saved rewritten.
#[test]
fn a_prompt_rewritten_before_the_save_is_saved_rewritten() {
    let (mut app, _) = view_app();
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    app.world_mut().resource_mut::<PromptHistory>().file = Some(files.clone());
    app.add_systems(
        Update,
        (|mut history: ResMut<PromptHistory>| {
            history.rewrite(|prompt| Some(prompt.replace("sk-123", "‹SECRET_1›")));
        })
        .after(HistorySystems::Record)
        .before(HistorySystems::Save),
    );
    type_text(&mut app, "my key is sk-123");
    press(&mut app, "enter");
    edit(&mut app, |input| drop(input.take()));
    let kept = ["my key is ‹SECRET_1›"];
    assert_eq!(app.world().resource::<PromptHistory>().entries, kept);
    assert_eq!(PromptHistory::load(files).entries, kept);
}

#[test]
fn a_repeated_prompt_moves_to_the_newest_and_is_kept_once() {
    let (mut app, _) = view_app();
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    app.world_mut().resource_mut::<PromptHistory>().file = Some(files.clone());
    for prompt in ["fix it", "test it", "fix it"] {
        send(&mut app, prompt);
    }
    let history = app.world().resource::<PromptHistory>();
    assert_eq!(history.entries, ["test it", "fix it"]);
    assert_eq!(PromptHistory::load(files).entries, ["test it", "fix it"]);
}

/// Every distinct prompt is kept, however many; a file of more than twice
/// as many lines, as repeats make it, is rewritten with them once each.
#[test]
fn a_long_file_loads_every_distinct_prompt_and_is_rewritten_without_repeats() {
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    let lines: String = (0..700)
        .map(|n| format!("prompt {n}"))
        .chain(std::iter::repeat_n("prompt 699".to_owned(), 800))
        .map(|prompt| format!("{prompt:?}\n"))
        .chain(["not json\n".to_owned()])
        .collect();
    files.write_file(HISTORY_FILE, lines.as_bytes()).ok();
    let every: Vec<String> = (0..700).map(|n| format!("prompt {n}")).collect();
    assert_eq!(PromptHistory::load(files.clone()).entries, every);
    let rewritten = files.read_file(HISTORY_FILE).unwrap_or_default();
    assert_eq!(String::from_utf8_lossy(&rewritten).lines().count(), 700);
    assert_eq!(PromptHistory::load(files).entries, every);
}

#[test]
fn the_history_is_the_projects() {
    let project: Arc<dyn Files> = Arc::new(MemoryStore::default());
    let user: Arc<dyn Files> = Arc::new(MemoryStore::default());
    project
        .write_file(HISTORY_FILE, b"\"in this project\"\n")
        .ok();
    user.write_file(HISTORY_FILE, b"\"in another project\"\n")
        .ok();
    let mut world = World::new();
    world.insert_resource(PluginData {
        session: Arc::new(MemoryStore::default()),
        project,
        user,
    });
    world.init_resource::<PromptHistory>();
    world.run_system_once(load).ok();
    assert_eq!(
        world.resource::<PromptHistory>().entries,
        ["in this project"]
    );
}

#[test]
fn a_resumed_conversations_prompts_come_first_filtered_and_are_not_saved_again() {
    let (mut app, agent) = view_app();
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    *app.world_mut().resource_mut::<PromptHistory>() = PromptHistory {
        entries: vec!["older".into(), "fix the build".into()],
        file: Some(files.clone()),
        unsaved: Vec::new(),
        failed: None,
    };
    app.add_systems(
        TuiKeys,
        (|mut history: ResMut<PromptHistory>| {
            history.entries.retain(|prompt| !prompt.contains("sk-"));
        })
        .after(HistorySystems::Seed)
        .before(InputSystems::Dispatch),
    );
    let resumed = conversation(&["fix the build", "run the tests", "my key is sk-123"]);
    app.world_mut().entity_mut(agent).insert(resumed);
    for expected in ["run the tests", "fix the build", "older", "older"] {
        press(&mut app, "up");
        assert_eq!(typed(&app), expected);
    }
    assert!(files.read_file(HISTORY_FILE).is_err());
}

#[test]
fn showing_another_agent_seeds_its_prompts_and_keeps_the_draft() {
    let (mut app, _) = view_app();
    app.world_mut().resource_mut::<PromptHistory>().entries = vec!["older".into()];
    let other = spawn_root(app.world_mut(), conversation(&["review the diff"])).id();
    // Picking the agent shows it, and the Up after it in the same frame
    // browses its prompts.
    app.add_observer(move |_: On<Picked>, mut commands: Commands| {
        commands.trigger(ShowAgent { entity: other });
    });
    type_text(&mut app, "draft");
    app.world_mut()
        .spawn(Picker::new("Agents").item("other", ""));
    app.update();
    press(&mut app, "enter ctrl+a up");
    assert_eq!(typed(&app), "review the diff");
    press(&mut app, "up");
    assert_eq!(typed(&app), "older");
    press(&mut app, "down down");
    assert_eq!(typed(&app), "draft");
}

#[test]
fn browsing_follows_the_prompt_shown_when_the_history_moves() {
    let (mut app, _) = view_app();
    app.world_mut().resource_mut::<PromptHistory>().entries =
        vec!["one".into(), "two".into(), "three".into()];
    type_text(&mut app, "draft");
    press(&mut app, "ctrl+a up up");
    assert_eq!(typed(&app), "two");
    app.world_mut()
        .resource_mut::<PromptHistory>()
        .seed(["one".to_owned()]);
    for expected in ["three", "one", "draft"] {
        press(&mut app, "down");
        assert_eq!(typed(&app), expected);
    }
}

/// More than 500 prompts typed in a run are all kept, in the history and
/// in the file.
#[test]
fn every_prompt_typed_is_kept_and_saved() {
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    let mut world = World::new();
    world.insert_resource(PromptHistory::load(files.clone()));
    let typed: Vec<String> = (0..600).map(|n| format!("prompt {n}")).collect();
    {
        let mut history = world.resource_mut::<PromptHistory>();
        for prompt in &typed {
            history.newest(prompt.clone());
            history.unsaved.push(prompt.clone());
        }
    }
    world.run_system_once(save).ok();
    assert_eq!(world.resource::<PromptHistory>().entries, typed);
    assert_eq!(PromptHistory::load(files).entries, typed);
}

#[test]
fn rewriting_history_deduplicates_entries_by_last_occurrence() {
    let files: Arc<dyn Files> = Arc::new(MemoryStore::default());
    let mut history = PromptHistory {
        entries: vec!["use sk-1".into(), "middle".into(), "use sk-2".into()],
        file: Some(files.clone()),
        unsaved: vec!["use sk-1".into(), "middle".into(), "use sk-2".into()],
        failed: None,
    };
    history.rewrite(|prompt| prompt.contains("sk-").then(|| "use ‹SECRET›".to_owned()));
    assert_eq!(history.entries, ["middle", "use ‹SECRET›"]);
    assert_eq!(history.unsaved, ["middle", "use ‹SECRET›"]);

    let mut world = World::new();
    world.insert_resource(history);
    world.run_system_once(save).ok();
    let raw = files.read_file(HISTORY_FILE).unwrap_or_default();
    let raw_text = String::from_utf8_lossy(&raw);
    let raw_lines: Vec<&str> = raw_text.lines().collect();
    assert_eq!(raw_lines, ["\"middle\"", "\"use ‹SECRET›\""]);
    assert_eq!(
        PromptHistory::load(files).entries,
        ["middle", "use ‹SECRET›"]
    );
}

/// Files whose appends fail while `fail_append` is set, leaving the first
/// `left` bytes of what was to be appended behind, and count themselves.
struct FlakyFiles {
    inner: MemoryStore,
    fail_append: AtomicBool,
    append_calls: AtomicUsize,
    left: usize,
}

impl Files for FlakyFiles {
    fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.inner.write_file(name, bytes)
    }
    fn append_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.append_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_append.load(Ordering::SeqCst) {
            let left = bytes.get(..self.left).unwrap_or(bytes);
            let _ = self.inner.append_file(name, left);
            return Err(io::Error::other("disk unavailable"));
        }
        self.inner.append_file(name, bytes)
    }
    fn read_file(&self, name: &str) -> io::Result<Vec<u8>> {
        self.inner.read_file(name)
    }
    fn remove_file(&self, name: &str) -> io::Result<()> {
        self.inner.remove_file(name)
    }
    fn files(&self) -> io::Result<Vec<String>> {
        self.inner.files()
    }
}

#[test]
fn a_failed_save_retains_pending_entries_for_retry() {
    let flaky = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: "\"keep".len(),
    });
    let files: Arc<dyn Files> = flaky.clone();
    let mut world = World::new();
    world.insert_resource(PromptHistory {
        entries: vec!["keep me".into()],
        file: Some(files.clone()),
        unsaved: vec!["keep me".into()],
        failed: None,
    });

    let mut schedule = Schedule::default();
    schedule.add_systems(save_system());

    for _ in 0..3 {
        schedule.run(&mut world);
    }
    assert_eq!(flaky.append_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        files.read_file(HISTORY_FILE).ok().as_deref(),
        Some(b"\"keep".as_slice())
    );

    flaky.fail_append.store(false, Ordering::SeqCst);
    {
        let mut history = world.resource_mut::<PromptHistory>();
        history.newest("second prompt".into());
        history.unsaved.push("second prompt".into());
    }
    schedule.run(&mut world);
    schedule.run(&mut world);
    assert_eq!(flaky.append_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        PromptHistory::load(files).entries,
        ["keep me", "second prompt"]
    );
}

/// Prompts a failed save left are tried once more as the app exits, and
/// only once when that fails too.
#[test]
fn a_failed_save_is_tried_once_more_as_the_app_exits() {
    for works_on_exit in [true, false] {
        let flaky = Arc::new(FlakyFiles {
            inner: MemoryStore::default(),
            fail_append: true.into(),
            append_calls: 0.into(),
            // Too few for a retry to finish the line while it fails.
            left: 2,
        });
        let files: Arc<dyn Files> = flaky.clone();
        let (mut app, _) = view_app();
        app.insert_resource(PromptHistory {
            entries: vec!["keep me".into()],
            file: Some(files.clone()),
            unsaved: vec!["keep me".into()],
            failed: None,
        });
        app.update();
        app.update();
        assert_eq!(flaky.append_calls.load(Ordering::SeqCst), 1);
        flaky.fail_append.store(!works_on_exit, Ordering::SeqCst);
        app.world_mut().write_message(AppExit::Success);
        app.update();
        app.update();
        assert_eq!(flaky.append_calls.load(Ordering::SeqCst), 2);
        let saved = PromptHistory::load(files).entries;
        assert_eq!(saved == ["keep me"], works_on_exit, "{saved:?}");
    }
}

/// An append that failed after a whole entry and part of the next is
/// finished by the retry: the file holds each entry once, on a line of its
/// own.
#[test]
fn a_retry_adds_only_what_a_failed_save_left_out() {
    let whole = "\"one\"\n\"t".len();
    for left in [0, "\"on".len(), whole, "\"one\"\n".len()] {
        let flaky = Arc::new(FlakyFiles {
            inner: MemoryStore::default(),
            fail_append: true.into(),
            append_calls: 0.into(),
            left,
        });
        let files: Arc<dyn Files> = flaky.clone();
        assert!(files.write_file(HISTORY_FILE, b"\"zero\"\n").is_ok());
        let (mut app, _) = view_app();
        app.insert_resource(PromptHistory {
            entries: vec!["zero".into(), "one".into(), "two".into()],
            file: Some(files.clone()),
            unsaved: vec!["one".into(), "two".into()],
            failed: None,
        });
        app.update();
        flaky.fail_append.store(false, Ordering::SeqCst);
        app.world_mut().write_message(AppExit::Success);
        app.update();
        let raw = files.read_file(HISTORY_FILE).unwrap_or_default();
        let raw = String::from_utf8_lossy(&raw);
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines, ["\"zero\"", "\"one\"", "\"two\""], "left {left}");
        assert_eq!(PromptHistory::load(files).entries, ["zero", "one", "two"]);
    }
}

/// Saves `unsaved` to a file holding `saved`, the append failing after
/// `left` bytes, then again, working, once `filter` has had the history.
/// Returns the file and the prompts it loads.
fn retried(
    saved: &str,
    unsaved: &[&str],
    left: usize,
    filter: impl FnOnce(&mut PromptHistory),
) -> (String, Vec<String>) {
    let flaky = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left,
    });
    let files: Arc<dyn Files> = flaky.clone();
    if !saved.is_empty() {
        let _ = files.write_file(HISTORY_FILE, saved.as_bytes());
    }
    let unsaved: Vec<String> = unsaved.iter().map(|prompt| (*prompt).to_owned()).collect();
    let mut history = PromptHistory::load(files.clone());
    history.entries.extend(unsaved.iter().cloned());
    history.unsaved = unsaved;
    let mut world = World::new();
    world.insert_resource(history);
    let mut schedule = Schedule::default();
    schedule.add_systems(save_system());
    schedule.run(&mut world);
    flaky.fail_append.store(false, Ordering::SeqCst);
    filter(&mut world.resource_mut::<PromptHistory>());
    schedule.run(&mut world);
    let raw = files.read_file(HISTORY_FILE).unwrap_or_default();
    let raw = String::from_utf8_lossy(&raw).into_owned();
    (raw, PromptHistory::load(files).entries)
}

/// A prompt whose line is how an earlier line ends is not taken for
/// written by an append that wrote none of it: the retry adds it.
#[test]
fn a_retry_adds_a_prompt_an_earlier_line_ends_in() {
    let (raw, loaded) = retried("\"say \\\"one\"\n", &["one"], 0, |_| {});
    assert_eq!(raw, "\"say \\\"one\"\n\"one\"\n");
    assert_eq!(loaded, ["say \"one", "one"]);
}

/// What a failed append left of prompts a filter has rewritten or dropped
/// since is replaced by what is kept now: the file holds no part of the
/// old line, alone or run into a new one.
#[test]
fn a_retry_replaces_what_a_failed_save_left_of_prompts_changed_since() {
    let rewrite = |from: &'static str, to: &'static str| {
        move |history: &mut PromptHistory| {
            history.rewrite(|prompt| (prompt == from).then(|| to.to_owned()));
        }
    };
    let leave_out = |gone: &'static str| {
        move |history: &mut PromptHistory| history.entries.retain(|prompt| prompt != gone)
    };
    let zero = "\"zero\"\n";

    let redact = rewrite("secret", "redacted");
    let (raw, loaded) = retried(zero, &["secret"], "\"sec".len(), redact);
    assert_eq!(raw, "\"zero\"\n\"redacted\"\n");
    assert_eq!(loaded, ["zero", "redacted"]);

    let (raw, loaded) = retried("", &["hello"], "\"hel".len(), rewrite("hello", "hi"));
    assert_eq!(raw, "\"hi\"\n");
    assert_eq!(loaded, ["hi"]);

    let (raw, loaded) = retried(zero, &["secret"], "\"sec".len(), leave_out("secret"));
    assert_eq!(raw, zero);
    assert_eq!(loaded, ["zero"]);

    // A whole line but its end, which every other line starts as.
    let left = "\"secret\"".len();
    let (raw, loaded) = retried(zero, &["secret", "ok"], left, leave_out("secret"));
    assert_eq!(raw, "\"zero\"\n\"ok\"\n");
    assert_eq!(loaded, ["zero", "ok"]);

    // One that started in a line broken off before it starts a new line.
    let (raw, loaded) = retried("\"zer", &["one"], "\"on".len(), |_| {});
    assert_eq!(raw, "\"zer\n\"one\"\n");
    assert_eq!(loaded, ["one"]);
}

/// Another session appending between a failed save and its retry keeps its
/// saved prompts, whether the failed save wrote zero bytes or a partial
/// prefix; an externally rewritten file whose recorded range no longer
/// matches is left untouched.
#[test]
fn a_retry_preserves_prompts_another_session_saved_meanwhile() {
    // 1. Session A fails with 0 bytes written; Session B appends; A retries.
    let flaky = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: 0,
    });
    let files: Arc<dyn Files> = flaky.clone();
    assert!(files.write_file(HISTORY_FILE, b"\"zero\"\n").is_ok());
    let mut history = PromptHistory::load(files.clone());
    history.entries.push("from A".into());
    history.unsaved.push("from A".into());
    let mut world = World::new();
    world.insert_resource(history);
    let mut schedule = Schedule::default();
    schedule.add_systems(save_system());
    schedule.run(&mut world);

    // Session B appends directly to the shared history file.
    flaky.fail_append.store(false, Ordering::SeqCst);
    assert!(files.append_file(HISTORY_FILE, b"\"from B\"\n").is_ok());

    // Session A retries.
    world.resource_mut::<PromptHistory>().set_changed();
    schedule.run(&mut world);
    let raw =
        String::from_utf8_lossy(&files.read_file(HISTORY_FILE).unwrap_or_default()).into_owned();
    assert_eq!(raw, "\"zero\"\n\"from B\"\n\"from A\"\n");
    assert_eq!(
        PromptHistory::load(files).entries,
        ["zero", "from B", "from A"]
    );

    // 2. Session A fails after writing partial `"sec`, Session B appends, A retries rewritten.
    let flaky2 = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: "\"sec".len(),
    });
    let files2: Arc<dyn Files> = flaky2.clone();
    assert!(files2.write_file(HISTORY_FILE, b"\"zero\"\n").is_ok());
    let mut h2 = PromptHistory::load(files2.clone());
    h2.entries.push("secret".into());
    h2.unsaved.push("secret".into());
    let mut w2 = World::new();
    w2.insert_resource(h2);
    let mut s2 = Schedule::default();
    s2.add_systems(save_system());
    s2.run(&mut w2);

    flaky2.fail_append.store(false, Ordering::SeqCst);
    assert!(files2.append_file(HISTORY_FILE, b"\"from B\"\n").is_ok());
    w2.resource_mut::<PromptHistory>()
        .rewrite(|p| (p == "secret").then(|| "redacted".to_owned()));
    s2.run(&mut w2);
    let raw2 =
        String::from_utf8_lossy(&files2.read_file(HISTORY_FILE).unwrap_or_default()).into_owned();
    assert_eq!(raw2, "\"zero\"\n\"from B\"\n\"redacted\"\n");
    assert_eq!(
        PromptHistory::load(files2).entries,
        ["zero", "from B", "redacted"]
    );

    // 3. Unverifiable range (file externally replaced) preserves the replacement
    // bytes verbatim AND appends our still-kept prompts (including newly queued ones).
    let flaky3 = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: "\"sec".len(),
    });
    let files3: Arc<dyn Files> = flaky3.clone();
    assert!(files3.write_file(HISTORY_FILE, b"\"zero\"\n").is_ok());
    let mut h3 = PromptHistory::load(files3.clone());
    h3.entries.push("old".into());
    h3.unsaved.push("old".into());
    let mut w3 = World::new();
    w3.insert_resource(h3);
    let mut s3 = Schedule::default();
    s3.add_systems(save_system());
    s3.run(&mut w3);

    flaky3.fail_append.store(false, Ordering::SeqCst);
    assert!(files3.write_file(HISTORY_FILE, b"\"rewritten\"\n").is_ok());
    {
        let mut h = w3.resource_mut::<PromptHistory>();
        h.entries.push("new".into());
        h.unsaved.push("new".into());
    }
    s3.run(&mut w3);
    let raw3 =
        String::from_utf8_lossy(&files3.read_file(HISTORY_FILE).unwrap_or_default()).into_owned();
    assert_eq!(raw3, "\"rewritten\"\n\"old\"\n\"new\"\n");
    assert_eq!(
        PromptHistory::load(files3).entries,
        ["rewritten", "old", "new"]
    );

    // 4. Repeated failure after a 0-byte failure on a non-newline-terminated file
    // tracks the prepended newline separately so the second retry neither duplicates
    // completed entries nor leaves a stale prefix after redaction.
    let flaky4 = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: 0,
    });
    let files4: Arc<dyn Files> = flaky4.clone();
    assert!(files4.write_file(HISTORY_FILE, b"\"zer").is_ok());
    let mut h4 = PromptHistory::load(files4.clone());
    h4.entries.extend(["one".into(), "two".into()]);
    h4.unsaved.extend(["one".into(), "two".into()]);
    let mut w4 = World::new();
    w4.insert_resource(h4);
    let mut s4 = Schedule::default();
    s4.add_systems(save_system());
    // First failure writes 0 bytes.
    s4.run(&mut w4);
    // Second failure writes `\n"one"\n` (newline + first complete line).
    let flaky4_step2 = Arc::new(FlakyFiles {
        inner: MemoryStore::default(),
        fail_append: true.into(),
        append_calls: 0.into(),
        left: "\n\"one\"\n".len(),
    });
    let files4b: Arc<dyn Files> = flaky4_step2.clone();
    assert!(files4b.write_file(HISTORY_FILE, b"\"zer").is_ok());
    w4.resource_mut::<PromptHistory>().file = Some(files4b.clone());
    s4.run(&mut w4);
    // Third try succeeds and finishes only `"two"\n` without duplicating `"one"`.
    flaky4_step2.fail_append.store(false, Ordering::SeqCst);
    w4.resource_mut::<PromptHistory>().set_changed();
    s4.run(&mut w4);
    let raw4 =
        String::from_utf8_lossy(&files4b.read_file(HISTORY_FILE).unwrap_or_default()).into_owned();
    assert_eq!(raw4, "\"zer\n\"one\"\n\"two\"\n");
    assert_eq!(PromptHistory::load(files4b).entries, ["one", "two"]);
}

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::StreamExt as _;

use super::{Watch, WatchEvent};
use crate::workspace::tests::Memory;
use crate::workspace::{Listing, Local, Workspace};

/// The events `watch` tells, on a channel to wait on with a timeout.
fn events(watch: Watch) -> Receiver<WatchEvent> {
    let (sender, events) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut watch = watch;
        while let Some(event) = futures::executor::block_on(watch.next()) {
            if sender.send(event).is_err() {
                return;
            }
        }
    });
    events
}

/// The batches of changes `watch` tells after its snapshot, on a channel
/// to wait on with a timeout, once the snapshot came: what changes from
/// then on is told as a change. The system's watch may also tell one made
/// while it took the snapshot, which the snapshot already holds.
fn batches(watch: Watch) -> Receiver<Vec<PathBuf>> {
    let (sender, batches) = std::sync::mpsc::channel();
    let events = events(watch);
    let first = events.recv_timeout(Duration::from_secs(10));
    assert!(matches!(first, Ok(WatchEvent::Snapshot(_))), "{first:?}");
    std::thread::spawn(move || {
        while let Ok(event) = events.recv() {
            if let WatchEvent::Changed(paths) = event
                && sender.send(paths).is_err()
            {
                return;
            }
        }
    });
    batches
}

/// Failure timeout when waiting for an expected watch event under load.
const WAIT: Duration = Duration::from_secs(5);
/// Quiet tail for native absence checks: outlasts `LONGEST` (500 ms) with margin.
const NATIVE_QUIET: Duration = super::LONGEST.saturating_add(Duration::from_millis(250));
/// Fast poll/retry interval used by tests that exercise periodic re-listing.
const FAST: Duration = Duration::from_millis(50);
/// Quiet tail for polled-only checks (four `FAST` poll cycles).
const POLL_QUIET: Duration = Duration::from_millis(200);

/// Writes `text` to a scratch file in `outside` and renames it to `dest`, so
/// a polling watch never observes a truncated intermediate file.
fn write_atomic(outside: &Path, dest: &Path, text: &str) {
    let name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = outside.join(format!(".tmp-{}-{name}", std::process::id()));
    std::fs::write(&tmp, text).ok();
    std::fs::rename(&tmp, dest).ok();
}

/// Receives from `rx` into `acc` until `ready` holds (up to [`WAIT`]), then
/// drains any more within `quiet`.
fn recv_until<T, A>(
    rx: &Receiver<T>,
    quiet: Duration,
    mut acc: A,
    mut push: impl FnMut(&mut A, T),
    mut ready: impl FnMut(&A) -> bool,
) -> A {
    let deadline = std::time::Instant::now() + WAIT;
    while !ready(&acc) {
        let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
            return acc;
        };
        let Ok(item) = rx.recv_timeout(left) else {
            return acc;
        };
        push(&mut acc, item);
    }
    while !quiet.is_zero()
        && let Ok(item) = rx.recv_timeout(quiet)
    {
        push(&mut acc, item);
    }
    acc
}

/// The paths of the batches that come until `ready` holds (up to [`WAIT`]),
/// then any more within `quiet`.
fn seen_until(
    batches: &Receiver<Vec<PathBuf>>,
    quiet: Duration,
    ready: impl FnMut(&Vec<PathBuf>) -> bool,
) -> Vec<PathBuf> {
    recv_until(batches, quiet, Vec::new(), Vec::extend, ready)
}

/// The paths of the batches until every path in `want` appears, plus `quiet`.
fn seen_want(batches: &Receiver<Vec<PathBuf>>, quiet: Duration, want: &[&PathBuf]) -> Vec<PathBuf> {
    seen_until(batches, quiet, |got| {
        want.iter().all(|path| got.contains(path))
    })
}

/// The paths of the batches that come within `wait`.
fn seen(batches: &Receiver<Vec<PathBuf>>, wait: Duration) -> Vec<PathBuf> {
    seen_until(batches, wait, |_| true)
}

/// A polling watch of `/project` on `memory` at [`FAST`].
fn poll_fast(memory: &Arc<Memory>) -> std::io::Result<Watch> {
    let root = Path::new("/project");
    super::poll_every(memory.clone(), root, true, Listing::Visible, FAST)
}

/// A watch of this machine hears of a created file, and not of one that
/// `files` would leave out: under `target/`, hidden, or matched by an
/// ignore file.
#[test]
fn a_local_watch_reports_what_files_would_list() {
    let root = std::env::temp_dir().join(format!("rig-tools-watch-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(root.join("target")).ok();
    std::fs::write(root.join(".ignore"), "*.log\n").ok();
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let watch = Arc::new(Local).watch(&root, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let batches = batches(watch);
    for name in ["target/built.o", ".env", "noise.log", "src.rs"] {
        std::fs::write(root.join(name), "x").ok();
    }
    let src = root.join("src.rs");
    let seen = seen_want(&batches, NATIVE_QUIET, &[&src]);
    assert_eq!(seen, [src]);
    std::fs::remove_dir_all(root).ok();
}

/// A recursive watch reports the files of a directory moved in from outside
/// it, nested ones too, as it does for a directory created there, and hears
/// of a later edit inside it.
#[test]
fn a_recursive_watch_reports_the_files_of_a_directory_moved_in() {
    let base = std::env::temp_dir().join(format!("rig-tools-watch-moved-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("root")).ok();
    std::fs::create_dir_all(base.join("staging/nested")).ok();
    std::fs::write(base.join("staging/top.rs"), "x").ok();
    std::fs::write(base.join("staging/nested/deep.rs"), "x").ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let root = base.join("root");
    let watch = Arc::new(Local).watch(&root, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let batches = batches(watch);
    let (deep, top) = (root.join("moved/nested/deep.rs"), root.join("moved/top.rs"));
    std::fs::rename(base.join("staging"), root.join("moved")).ok();
    let mut moved_in = seen_want(&batches, NATIVE_QUIET, &[&deep, &top]);
    moved_in.sort();
    moved_in.dedup();
    std::fs::write(&deep, "edited").ok();
    let mut edited = seen_want(&batches, NATIVE_QUIET, &[&deep]);
    edited.dedup();
    std::fs::remove_dir_all(&base).ok();
    assert_eq!((moved_in, edited), (vec![deep.clone(), top], vec![deep]));
}

/// A watch of a relative directory and one of a relative file each hear of a
/// change. The fixture is below the current directory, which the test leaves
/// alone because tests may share a process.
#[test]
fn a_relative_watch_sees_a_change() {
    let root = Path::new("target").join(format!("rig-tools-watch-relative-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(&root).ok();
    let made = root.join("made.rs");
    let file = root.join("watched.txt");
    std::fs::write(&file, "before").ok();
    let directory_watch = Arc::new(Local).watch(&root, true, Listing::Visible);
    let file_watch = Arc::new(Local).watch(&file, true, Listing::Visible);
    assert!(directory_watch.is_ok(), "{directory_watch:?}");
    assert!(file_watch.is_ok(), "{file_watch:?}");
    let (Ok(directory_watch), Ok(file_watch)) = (directory_watch, file_watch) else {
        return;
    };
    let (directory_batches, file_batches) = (batches(directory_watch), batches(file_watch));
    std::fs::write(&made, "x").ok();
    std::fs::write(&file, "after").ok();
    let directory_saw = seen_until(&directory_batches, Duration::ZERO, |got| {
        got.iter().any(|path| path.ends_with(&made))
    });
    let file_saw = seen_until(&file_batches, Duration::ZERO, |got| {
        got.iter().any(|path| path.ends_with(&file))
    });
    std::fs::remove_dir_all(&root).ok();
    assert!(
        directory_saw.iter().any(|path| path.ends_with(&made))
            && file_saw.iter().any(|path| path.ends_with(&file)),
        "a relative directory watch saw {directory_saw:?}, a relative file watch saw {file_saw:?}"
    );
}

/// The default watch looks again every second, and sees an edit that keeps
/// the size even when the workspace cannot tell a file's change time.
#[test]
fn the_default_watch_sees_a_same_size_edit() {
    let memory = Arc::new(Memory::default());
    let note = Path::new("/project/note.txt");
    memory.write(note, b"one").ok();
    let watch = memory
        .clone()
        .watch(Path::new("/project"), true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let batches = batches(watch);
    memory.write(note, b"two").ok();
    assert_eq!(
        batches.recv_timeout(Duration::from_secs(5)).ok(),
        Some(vec![note.to_path_buf()])
    );
}

/// A watch of a directory that an ignore rule above it leaves out still
/// reports its files, as `files` lists them when asked for that directory.
#[test]
fn a_watch_of_an_ignored_directory_reports_what_files_lists_there() {
    let top = std::env::temp_dir().join(format!("rig-tools-watch-ignored-{}", std::process::id()));
    std::fs::remove_dir_all(&top).ok();
    std::fs::create_dir_all(top.join(".git")).ok();
    std::fs::create_dir_all(top.join("generated")).ok();
    std::fs::write(top.join(".gitignore"), "generated/\n").ok();
    let top = std::fs::canonicalize(&top).unwrap_or(top);
    let root = top.join("generated");
    let made = root.join("made.txt");
    let watch = Arc::new(Local).watch(&root, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let batches = batches(watch);
    std::fs::write(&made, "x").ok();
    let seen = seen_want(&batches, NATIVE_QUIET, &[&made]);
    let listed = Local
        .files(&root, None, Listing::Visible)
        .map(|listed| listed.files)
        .unwrap_or_default();
    std::fs::remove_dir_all(&top).ok();
    assert_eq!((listed, seen), (vec![made.clone()], vec![made]));
}

/// [`super::send_batches`] of `tree`, with no system watcher to arm again.
fn send_batches(
    raw: &Receiver<super::Heard>,
    sender: &futures::channel::mpsc::UnboundedSender<WatchEvent>,
    tree: &super::Tree,
) {
    let target = tree.root.clone();
    let mut armed = super::Armed::new(Weak::new(), target, notify::RecursiveMode::Recursive);
    super::send_batches(raw, sender, tree, &mut armed, FAST);
}

/// The thread that gathers a watch's events into batches ends once the
/// watch is gone, at its next batch, though the watcher still sends.
#[test]
fn the_batching_thread_ends_with_its_watch() {
    let root = std::env::temp_dir();
    let file = root.join("rig-tools-watch-gone.txt");
    let (raw_sender, raw) = std::sync::mpsc::channel();
    let (sender, watch) = futures::channel::mpsc::unbounded();
    drop(watch);
    raw_sender
        .send(super::Heard::Paths(vec![file.clone()]))
        .ok();
    let tree = super::Tree {
        root: file,
        recursive: false,
        listing: Listing::All,
    };
    let (done, ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        send_batches(&raw, &sender, &tree);
        done.send(()).ok();
    });
    assert!(ended.recv_timeout(Duration::from_secs(10)).is_ok());
    drop(raw_sender);
}

/// A watch follows the ignore rules as they change: an edited `.gitignore`
/// counts from the next event, a rule's exception is reported, and a new
/// directory is not; a root that does not exist yet is looked at every
/// second until it does.
#[test]
fn a_local_watch_follows_edited_rules_and_waits_for_a_missing_root() {
    let top = std::env::temp_dir().join(format!("rig-tools-watch-rules-{}", std::process::id()));
    std::fs::remove_dir_all(&top).ok();
    std::fs::create_dir_all(top.join(".git")).ok();
    std::fs::write(top.join(".gitignore"), "*.log\n!keep.log\n").ok();
    let top = std::fs::canonicalize(&top).unwrap_or(top);
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    std::fs::create_dir_all(top.join("sub")).ok();
    std::fs::write(top.join("keep.log"), "x").ok();
    std::fs::write(top.join(".gitignore"), "*.log\n!keep.log\n*.tmp\n").ok();
    std::fs::write(top.join("scratch.tmp"), "x").ok();
    std::fs::write(top.join("sub/new.rs"), "x").ok();
    let (keep, new_rs) = (top.join("keep.log"), top.join("sub/new.rs"));
    let mut reported = seen_want(&events, NATIVE_QUIET, &[&keep, &new_rs]);
    reported.sort();
    assert_eq!(reported, [keep, new_rs]);

    let later = top.join("later");
    let watch = super::notified_every(&later, true, Listing::Visible, FAST);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    std::fs::create_dir_all(&later).ok();
    let made = later.join("made.rs");
    write_atomic(&top, &made, "x");
    let reported = seen_want(&events, POLL_QUIET, &[&made]);
    std::fs::remove_dir_all(&top).ok();
    assert_eq!(reported, [made]);
}

/// A directory moved out takes its ignore rules with it, its
/// subdirectories' too, even after its own ignore file was edited: a
/// replacement moved in at the same path is filtered by its own rules, with
/// or without ignore files of its own.
#[test]
fn a_directory_moved_in_where_another_was_follows_its_own_rules() {
    let base =
        std::env::temp_dir().join(format!("rig-tools-watch-replaced-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("top/.git")).ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let top = base.join("top");
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    let reused = top.join("reused");
    let visible_path = reused.join("inner/visible.txt");
    let hide_path = reused.join("hide.tmp");
    let new_path = reused.join("inner/new.rs");
    let (mut edited, mut replaced) = (Vec::new(), Vec::new());
    for (name, ignore) in [("bare", None), ("own", Some(""))] {
        let old = base.join(format!("{name}-old"));
        std::fs::create_dir_all(old.join("inner")).ok();
        std::fs::write(old.join(".gitignore"), "*.log\n").ok();
        std::fs::write(old.join("inner/.gitignore"), "*.rs\n").ok();
        std::fs::write(old.join("inner/visible.txt"), "x").ok();
        std::fs::write(old.join("hide.tmp"), "x").ok();
        std::fs::rename(&old, &reused).ok();
        seen_until(&events, Duration::ZERO, |got| {
            got.contains(&visible_path) && got.contains(&hide_path)
        });
        // An edit inside reads the moved-in directories' rules.
        std::fs::write(&visible_path, "edited").ok();
        edited.push(seen_want(&events, NATIVE_QUIET, &[&visible_path]));
        std::fs::write(reused.join(".gitignore"), "*.log\n*.tmp\n").ok();
        let hidden = seen_until(&events, Duration::ZERO, |got| got.contains(&hide_path));
        assert!(hidden.contains(&hide_path), "{hidden:?}");
        std::fs::rename(&reused, base.join(format!("{name}-parked"))).ok();
        seen_until(&events, Duration::ZERO, |got| got.contains(&visible_path));
        let new = base.join(name);
        std::fs::create_dir_all(new.join("inner")).ok();
        std::fs::write(new.join("inner/new.rs"), "x").ok();
        if let Some(rules) = ignore {
            std::fs::write(new.join("inner/.gitignore"), rules).ok();
        }
        std::fs::rename(&new, &reused).ok();
        replaced.push(seen_want(&events, NATIVE_QUIET, &[&new_path]));
        std::fs::rename(&reused, base.join(format!("{name}-out"))).ok();
        seen_until(&events, Duration::ZERO, |got| got.contains(&new_path));
    }
    std::fs::remove_dir_all(&base).ok();
    let visible = vec![reused.join("inner/visible.txt")];
    assert_eq!(edited, [visible.clone(), visible]);
    let new = vec![reused.join("inner/new.rs")];
    assert_eq!(replaced, [new.clone(), new]);
}

/// Editing only an ignore file reports the files whose listing it changed,
/// as a look that lists them again would: those it now leaves out and
/// those it lets back in, in the root and in a directory below it, and
/// not the files it leaves alone. Edits in one batch count together: a file
/// one hides and another shows again is not reported, a file created just
/// before its rule goes is, and so is one removed, or removed and made
/// again, or in a directory removed and made again, just before a rule
/// hides it.
#[test]
fn an_edited_ignore_file_reports_the_files_it_hides_or_shows() {
    let top = std::env::temp_dir().join(format!("rig-tools-watch-edited-{}", std::process::id()));
    std::fs::remove_dir_all(&top).ok();
    std::fs::create_dir_all(top.join(".git")).ok();
    std::fs::create_dir_all(top.join("nested")).ok();
    std::fs::write(top.join(".gitignore"), "").ok();
    std::fs::write(top.join("existing.rs"), "x").ok();
    std::fs::write(top.join("notes.txt"), "x").ok();
    std::fs::write(top.join("nested/.gitignore"), "").ok();
    std::fs::write(top.join("nested/deep.rs"), "x").ok();
    let top = std::fs::canonicalize(&top).unwrap_or(top);
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    let mut reported = Vec::new();
    // A file with no text is removed; a directory is removed and made again.
    let steps: [&[(&str, Option<&str>)]; 11] = [
        &[(".gitignore", Some("*.rs\n"))],
        &[(".gitignore", Some(""))],
        &[("nested/.gitignore", Some("*.rs\n"))],
        &[("nested/.gitignore", Some(""))],
        &[
            (".gitignore", Some("*.rs\n")),
            ("nested/.gitignore", Some("!deep.rs\n")),
        ],
        &[("fresh.rs", Some("x")), (".gitignore", Some(""))],
        &[("fresh.rs", None), (".gitignore", Some("*.rs\n"))],
        &[(".gitignore", Some(""))],
        &[
            ("existing.rs", None),
            ("existing.rs", Some("x")),
            (".gitignore", Some("*.rs\n")),
        ],
        &[(".gitignore", Some(""))],
        &[
            ("nested", None),
            ("nested/new.txt", Some("x")),
            (".gitignore", Some("nested/*.rs\n")),
        ],
    ];
    let [existing, deep, fresh] =
        ["existing.rs", "nested/deep.rs", "fresh.rs"].map(|f| top.join(f));
    let both = vec![existing.clone(), deep.clone()];
    let expected = [
        both.clone(),
        both,
        vec![deep.clone()],
        vec![deep.clone()],
        vec![existing.clone()],
        vec![existing.clone(), fresh.clone()],
        vec![existing.clone(), fresh],
        vec![existing.clone()],
        vec![existing.clone()],
        vec![existing],
        vec![deep, top.join("nested/new.txt")],
    ];
    for (writes, want) in steps.iter().zip(&expected) {
        for (file, text) in *writes {
            let path = top.join(file);
            match text {
                Some(text) => std::fs::write(path, text).ok(),
                None if path.is_dir() => std::fs::remove_dir_all(&path)
                    .and_then(|()| std::fs::create_dir(&path))
                    .ok(),
                None => std::fs::remove_file(path).ok(),
            };
        }
        let mut seen = seen_until(&events, NATIVE_QUIET, |got| {
            want.iter().all(|path| got.contains(path))
        });
        seen.sort();
        reported.push(seen);
    }
    std::fs::remove_dir_all(&top).ok();
    assert_eq!(reported, expected);
}

/// Rules read for an edited ignore file below an ignored directory are
/// dropped with that directory when it is moved away: its replacement is
/// filtered by its own rules once the parent's rule goes.
#[test]
fn rules_read_for_an_edit_go_with_their_moved_directory() {
    let base = std::env::temp_dir().join(format!("rig-tools-watch-closure-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("top/.git")).ok();
    std::fs::create_dir_all(base.join("top/a/b")).ok();
    std::fs::create_dir_all(base.join("new/b")).ok();
    std::fs::write(base.join("top/.gitignore"), "a/\n").ok();
    std::fs::write(base.join("top/a/b/.gitignore"), "").ok();
    std::fs::write(base.join("new/b/new.rs"), "x").ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let top = base.join("top");
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    std::fs::write(top.join("a/b/.gitignore"), "*.rs\n").ok();
    let ack = top.join("ack.txt");
    std::fs::write(&ack, "x").ok();
    let acked = seen_until(&events, Duration::ZERO, |got| got.contains(&ack));
    assert!(acked.contains(&ack), "{acked:?}");
    std::fs::rename(top.join("a"), base.join("parked")).ok();
    std::fs::rename(base.join("new"), top.join("a")).ok();
    std::fs::write(top.join(".gitignore"), "").ok();
    let target = top.join("a/b/new.rs");
    let reported = seen_until(&events, Duration::ZERO, |got| got.contains(&target));
    std::fs::remove_dir_all(&base).ok();
    assert!(reported.contains(&target), "{reported:?}");
}

/// A line taken out of `.git/info/exclude` once the watch started shows
/// the file it hid, as a look that lists the files again would.
#[test]
fn an_edited_exclude_file_shows_what_it_hid() {
    let top = std::env::temp_dir().join(format!("rig-tools-watch-exclude-{}", std::process::id()));
    std::fs::remove_dir_all(&top).ok();
    std::fs::create_dir_all(top.join(".git/info")).ok();
    std::fs::write(top.join(".git/info/exclude"), "secret.txt\n").ok();
    std::fs::write(top.join("secret.txt"), "x").ok();
    let top = std::fs::canonicalize(&top).unwrap_or(top);
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    seen(&events, Duration::from_millis(500));
    std::fs::write(top.join(".git/info/exclude"), "").ok();
    let secret = top.join("secret.txt");
    let reported = seen_want(&events, NATIVE_QUIET, &[&secret]);
    std::fs::remove_dir_all(&top).ok();
    assert_eq!(reported, [secret]);
}

/// Events until `ready` holds (up to [`WAIT`]), then any more within `quiet`.
fn told_until(
    events: &Receiver<WatchEvent>,
    quiet: Duration,
    ready: impl FnMut(&Vec<(&'static str, Vec<PathBuf>)>) -> bool,
) -> Vec<(&'static str, Vec<PathBuf>)> {
    recv_until(
        events,
        quiet,
        Vec::new(),
        |told, event| {
            let kind = match event {
                WatchEvent::Snapshot(_) => "snapshot",
                WatchEvent::Changed(_) => "changed",
                WatchEvent::Unavailable(_) => "unavailable",
                WatchEvent::Closed => "closed",
            };
            told.push((kind, event.paths().to_vec()));
        },
        ready,
    )
}

/// At least `count` events (plus `quiet`) when `cond` holds, else none.
fn told_if(
    cond: bool,
    events: &Receiver<WatchEvent>,
    count: usize,
    quiet: Duration,
) -> Vec<(&'static str, Vec<PathBuf>)> {
    match cond {
        true => told_until(events, quiet, |got| got.len() >= count),
        false => Vec::new(),
    }
}

/// At least one event, then any more within `quiet`.
fn told_one(events: &Receiver<WatchEvent>, quiet: Duration) -> Vec<(&'static str, Vec<PathBuf>)> {
    told_if(true, events, 1, quiet)
}

/// A polling watch whose workspace fails to list once reports no file
/// removed, and none made again when it lists again: it says the listing
/// failed, once, then the files there as a snapshot, and what really
/// changed.
#[test]
fn a_failed_look_reports_no_change() {
    let memory = Arc::new(Memory::default());
    let [a, b] = ["a.txt", "b.txt"].map(|name| Path::new("/project").join(name));
    memory.write(&a, b"x").ok();
    memory.write(&b, b"x").ok();
    let watch = poll_fast(&memory);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = events(watch);
    let started = told_one(&events, POLL_QUIET);
    memory.1.store(true, std::sync::atomic::Ordering::SeqCst);
    let failing = told_until(&events, POLL_QUIET, |got| !got.is_empty());
    memory.write(&b, b"edited").ok();
    memory.1.store(false, std::sync::atomic::Ordering::SeqCst);
    let recovered = told_until(&events, POLL_QUIET, |got| got.len() >= 2);
    assert_eq!(
        (started, failing, recovered),
        (
            vec![("snapshot", vec![a.clone(), b.clone()])],
            vec![("unavailable", vec![])],
            vec![("snapshot", vec![a, b.clone()]), ("changed", vec![b])]
        )
    );
}

/// A polling watch whose first listing fails says so and keeps looking:
/// it is no empty directory, and once a listing works it tells the files
/// there, then what changes. A root that is not there is one with no
/// files, whose files are told as they come.
#[test]
fn a_failed_start_is_not_an_empty_directory() {
    let memory = Arc::new(Memory::default());
    let note = Path::new("/project/note.txt");
    memory.write(note, b"x").ok();
    memory.1.store(true, std::sync::atomic::Ordering::SeqCst);
    let watch = poll_fast(&memory);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let memory_events = events(watch);
    let failed = told_until(&memory_events, POLL_QUIET, |got| !got.is_empty());
    memory.1.store(false, std::sync::atomic::Ordering::SeqCst);
    let listed = told_one(&memory_events, POLL_QUIET);
    memory.write(note, b"edited").ok();
    let edited = told_one(&memory_events, POLL_QUIET);
    assert_eq!(
        (failed, listed, edited),
        (
            vec![("unavailable", vec![])],
            vec![("snapshot", vec![note.to_path_buf()])],
            vec![("changed", vec![note.to_path_buf()])]
        )
    );

    let base = std::env::temp_dir().join(format!("rig-tools-watch-later-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(&base).ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let later = base.join("later");
    let watch = super::notified_every(&later, true, Listing::Visible, FAST);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let later_events = events(watch);
    let before = told_one(&later_events, POLL_QUIET);
    std::fs::create_dir_all(&later).ok();
    write_atomic(&base, &later.join("made.rs"), "x");
    let after = told_one(&later_events, POLL_QUIET);
    std::fs::remove_dir_all(&base).ok();
    assert_eq!(
        (before, after),
        (
            vec![("snapshot", vec![])],
            vec![("changed", vec![later.join("made.rs")])]
        )
    );
}

/// A local watch of a root it may not look into at first, a locked
/// directory or one behind a locked directory, says so and keeps trying:
/// once it opens, it tells the files there, then what changes.
#[cfg(unix)]
#[test]
fn a_local_watch_of_a_locked_root_starts_once_it_opens() {
    use std::os::unix::fs::PermissionsExt as _;
    let base = std::env::temp_dir().join(format!("rig-tools-watch-behind-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("locked/project")).ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    for (locked, root) in [
        (base.join("locked"), base.join("locked/project")),
        (base.join("locked"), base.join("locked")),
    ] {
        let file = root.join("f.txt");
        std::fs::write(&file, "one").ok();
        let mode = |mode| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode));
        mode(0o000).ok();
        // Whoever may read it anyway (root) can watch it.
        let refused = std::fs::read_dir(&root).is_err();
        let watch = super::notified_every(&root, true, Listing::Visible, FAST);
        if watch.is_err() {
            mode(0o755).ok();
        }
        assert!(watch.is_ok(), "{root:?}: {watch:?}");
        let Ok(watch) = watch else { return };
        let events = events(watch);
        let failed = told_one(&events, POLL_QUIET);
        mode(0o755).ok();
        let listed = told_if(refused, &events, 1, NATIVE_QUIET);
        write_atomic(&base, &file, "two");
        let edited = told_one(&events, NATIVE_QUIET);
        std::fs::remove_file(&file).ok();
        if refused {
            assert_eq!(
                (failed, listed, edited),
                (
                    vec![("unavailable", vec![])],
                    vec![("snapshot", vec![file.clone()])],
                    vec![("changed", vec![file])]
                ),
                "{root:?}"
            );
        }
    }
    std::fs::remove_dir_all(&base).ok();
}

/// A watched file whose mark cannot be read, though it is listed, cannot
/// be looked at: the watch says so, and is no watch of a missing file.
#[test]
fn a_watched_file_that_cannot_be_looked_at_is_unavailable() {
    let watch = Arc::new(Unstatable).watch(Path::new("/watched.txt"), false, Listing::All);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = events(watch);
    assert_eq!(told_one(&events, POLL_QUIET), [("unavailable", vec![])]);
}

/// A workspace that lists the file it is asked about and cannot look at
/// any.
#[derive(Debug)]
struct Unstatable;

impl Workspace for Unstatable {
    fn stat(&self, _: &Path) -> std::io::Result<crate::workspace::Stat> {
        Err(std::io::ErrorKind::PermissionDenied.into())
    }

    fn read(&self, _: &Path, _: u64) -> std::io::Result<crate::workspace::Contents> {
        Err(std::io::ErrorKind::PermissionDenied.into())
    }

    fn write(&self, _: &Path, _: &[u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    fn remove(&self, _: &Path) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    fn rename(&self, _: &Path, _: &Path) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    fn canonical(&self, path: &Path) -> PathBuf {
        path.to_path_buf()
    }

    fn files(
        &self,
        root: &Path,
        _: Option<&str>,
        _: Listing,
    ) -> std::io::Result<crate::workspace::Listed> {
        Ok(crate::workspace::Listed {
            files: vec![root.to_path_buf()],
            failed: Vec::new(),
        })
    }

    fn spawn(
        &self,
        _: &crate::process::Launcher,
        _: Option<&Path>,
        _: &std::ffi::OsStr,
        _: &[std::ffi::OsString],
        _: crate::process::Spawn,
    ) -> std::io::Result<crate::process::Process> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// A local watch whose listing fails, of a directory below the root or of
/// the root itself, reports a file edited meanwhile once a listing works,
/// as the default watch does: within a second, though no event says so.
#[cfg(unix)]
#[test]
fn an_edit_made_while_a_listing_fails_is_reported_once_it_works() {
    use std::os::unix::fs::PermissionsExt as _;
    let root = std::env::temp_dir().join(format!("rig-tools-watch-failing-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(root.join("sub")).ok();
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let [a, sub] = ["a.txt", "sub"].map(|name| root.join(name));
    let f = sub.join("f.txt");
    std::fs::write(&a, "one").ok();
    std::fs::write(&f, "one").ok();
    let mode =
        |dir: &Path, mode| std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode));
    let (raw_sender, raw) = std::sync::mpsc::channel();
    let (sender, watch) = futures::channel::mpsc::unbounded();
    let tree = super::Tree {
        root: root.clone(),
        recursive: true,
        listing: Listing::Visible,
    };
    std::thread::spawn(move || send_batches(&raw, &sender, &tree));
    let events = events(Watch::new(watch, ()));
    let started = told_one(&events, POLL_QUIET);
    // Written to, not listed: the edit's event names the file. A second event
    // on `a` confirms `send_batches` attempted the failed listing of `sub`
    // before permissions are restored.
    mode(&sub, 0o300).ok();
    let unreadable = std::fs::read_dir(&sub).is_err();
    std::fs::write(&f, "two").ok();
    raw_sender.send(super::Heard::Paths(vec![f.clone()])).ok();
    std::fs::write(&a, "probe").ok();
    raw_sender.send(super::Heard::Paths(vec![a.clone()])).ok();
    let sub_failing = told_until(&events, POLL_QUIET, |got| {
        got.iter().any(|(_, paths)| paths.contains(&a))
    });
    mode(&sub, 0o755).ok();
    let sub_back = told_if(unreadable, &events, 1, POLL_QUIET);
    mode(&root, 0o300).ok();
    std::fs::write(&a, "two").ok();
    raw_sender.send(super::Heard::Paths(vec![a.clone()])).ok();
    let root_failing = told_if(unreadable, &events, 1, POLL_QUIET);
    mode(&root, 0o755).ok();
    let root_back = told_if(unreadable, &events, 2, POLL_QUIET);
    std::fs::remove_dir_all(&root).ok();
    if !unreadable {
        return;
    }
    assert_eq!(
        (started, sub_failing, sub_back, root_failing, root_back),
        (
            vec![("snapshot", vec![a.clone(), f.clone()])],
            vec![("changed", vec![a.clone()])],
            vec![("changed", vec![f.clone()])],
            vec![("unavailable", vec![])],
            vec![("snapshot", vec![a.clone(), f]), ("changed", vec![a])],
        )
    );
}

/// A local watch whose root cannot be looked at for a while, here behind
/// a directory locked after it started, says so and keeps watching: once
/// the directory opens again it tells the files there, then an edit.
#[cfg(unix)]
#[test]
fn a_root_locked_for_a_while_is_watched_again() {
    use std::os::unix::fs::PermissionsExt as _;
    let top = std::env::temp_dir().join(format!("rig-tools-watch-locked-{}", std::process::id()));
    std::fs::remove_dir_all(&top).ok();
    std::fs::create_dir_all(top.join(".git")).ok();
    std::fs::create_dir_all(top.join("a/root")).ok();
    let top = std::fs::canonicalize(&top).unwrap_or(top);
    let root = top.join("a/root");
    let file = root.join("f.txt");
    std::fs::write(&file, "one").ok();
    let mode =
        |mode| std::fs::set_permissions(top.join("a"), std::fs::Permissions::from_mode(mode));
    let watch = super::notified_every(&root, true, Listing::Visible, FAST);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = events(watch);
    let started = told_one(&events, NATIVE_QUIET);
    mode(0o000).ok();
    // Whoever may enter it anyway (root) never sees it fail.
    let locked = std::fs::metadata(&root).is_err();
    let failing = told_if(locked, &events, 1, POLL_QUIET);
    mode(0o755).ok();
    let back = told_if(locked, &events, 1, NATIVE_QUIET);
    std::fs::write(&file, "two").ok();
    let edited = told_one(&events, NATIVE_QUIET);
    std::fs::remove_dir_all(&top).ok();
    if !locked {
        return;
    }
    assert_eq!(
        (started, failing, back, edited),
        (
            vec![("snapshot", vec![file.clone()])],
            vec![("unavailable", vec![])],
            vec![("snapshot", vec![file.clone()])],
            vec![("changed", vec![file])],
        )
    );
}

/// When the system's watcher says it may have missed events, the watch
/// lists everything again and reports a file edited meanwhile, though no
/// event named it.
#[test]
fn a_rescan_reports_a_file_edited_unheard() {
    let root = std::env::temp_dir().join(format!("rig-tools-watch-rescan-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(&root).ok();
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let [a, b] = ["a.txt", "b.txt"].map(|name| root.join(name));
    std::fs::write(&a, "one").ok();
    std::fs::write(&b, "one").ok();
    let (raw_sender, raw) = std::sync::mpsc::channel();
    let (sender, watch) = futures::channel::mpsc::unbounded();
    let tree = super::Tree {
        root: root.clone(),
        recursive: true,
        listing: Listing::Visible,
    };
    std::thread::spawn(move || send_batches(&raw, &sender, &tree));
    let events = events(Watch::new(watch, ()));
    let started = told_one(&events, POLL_QUIET);
    std::fs::write(&a, "two").ok();
    raw_sender.send(super::Heard::Everything).ok();
    let rescanned = told_one(&events, POLL_QUIET);
    std::fs::remove_dir_all(&root).ok();
    assert_eq!(
        (started, rescanned),
        (
            vec![("snapshot", vec![a.clone(), b])],
            vec![("changed", vec![a])]
        )
    );
}

/// A directory swapped in for another under the same name, holding files
/// of the same names and sizes with other content, reports them: they are
/// other files.
#[test]
fn a_directory_swapped_in_with_the_same_names_reports_its_files() {
    let base = std::env::temp_dir().join(format!("rig-tools-watch-swap-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("top/dir")).ok();
    std::fs::write(base.join("top/dir/x.rs"), "one").ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let top = base.join("top");
    let watch = Arc::new(Local).watch(&top, true, Listing::Visible);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    std::fs::create_dir_all(base.join("new")).ok();
    std::fs::write(base.join("new/x.rs"), "two").ok();
    // Written within one tick of the clock, both would have the same time.
    let later = std::time::SystemTime::now() + Duration::from_secs(5);
    let new = std::fs::File::options()
        .write(true)
        .open(base.join("new/x.rs"));
    assert!(new.and_then(|file| file.set_modified(later)).is_ok());
    std::fs::rename(top.join("dir"), base.join("old")).ok();
    std::fs::rename(base.join("new"), top.join("dir")).ok();
    let swapped = top.join("dir/x.rs");
    let mut reported = seen_want(&events, NATIVE_QUIET, &[&swapped]);
    reported.dedup();
    std::fs::remove_dir_all(&base).ok();
    assert_eq!(reported, [swapped]);
}

/// A local watch of a directory that is moved away and replaced, or
/// removed and made again, watches the one now there: what it held is
/// removed, and a later edit in the new one is told.
#[test]
fn a_replaced_root_is_watched_again() {
    let base = std::env::temp_dir().join(format!(
        "rig-tools-watch-replaced-root-{}",
        std::process::id()
    ));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("root")).ok();
    std::fs::write(base.join("root/old.txt"), "old").ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let root = base.join("root");
    let watch = super::notified_every(&root, true, Listing::Visible, FAST);
    assert!(watch.is_ok(), "{watch:?}");
    let Ok(watch) = watch else { return };
    let events = batches(watch);
    let [old, new] = ["old.txt", "new.txt"].map(|name| root.join(name));
    std::fs::rename(&root, base.join("root.old")).ok();
    std::fs::create_dir_all(&root).ok();
    std::fs::write(&new, "new").ok();
    let replaced = seen_want(&events, NATIVE_QUIET, &[&old, &new]);
    std::fs::write(&new, "edited").ok();
    let edited = seen_want(&events, NATIVE_QUIET, &[&new]);
    std::fs::remove_dir_all(&root).ok();
    let removed = seen_want(&events, NATIVE_QUIET, &[&new]);
    std::fs::create_dir_all(&root).ok();
    std::fs::write(&old, "again").ok();
    let remade = seen_want(&events, NATIVE_QUIET, &[&old]);
    std::fs::write(&old, "edited again").ok();
    let edited_again = seen_want(&events, NATIVE_QUIET, &[&old]);
    std::fs::remove_dir_all(&base).ok();
    let set = |paths: Vec<PathBuf>| paths.into_iter().collect::<BTreeSet<_>>();
    assert_eq!(
        [replaced, edited, removed, remade, edited_again].map(set),
        [
            BTreeSet::from([old.clone(), new.clone()]),
            BTreeSet::from([new.clone()]),
            BTreeSet::from([new]),
            BTreeSet::from([old.clone()]),
            BTreeSet::from([old]),
        ]
    );
}

/// One change to a tree, its paths relative to the directory that holds
/// it: text written to a file (its directories made), a file or directory
/// removed, or one renamed.
#[derive(Clone, Debug)]
enum Op {
    Write(&'static str, &'static str),
    Remove(&'static str),
    Rename(&'static str, &'static str),
}

impl Op {
    fn apply(&self, base: &Path) {
        match self {
            Self::Write(file, text) => {
                let path = base.join(file);
                path.parent().map(std::fs::create_dir_all);
                std::fs::write(path, text).ok();
            }
            Self::Remove(path) => {
                let path = base.join(path);
                match path.is_dir() {
                    true => std::fs::remove_dir_all(path).ok(),
                    false => std::fs::remove_file(path).ok(),
                };
            }
            Self::Rename(from, to) => {
                std::fs::rename(base.join(from), base.join(to)).ok();
            }
        }
    }
}

/// The steps every watch of the tree goes through: each is applied at
/// once, then the watches settle.
const SCRIPT: &[&[Op]] = {
    use Op::{Remove, Rename, Write};
    &[
        &[Write("top/a.rs", "a")],
        &[Write("top/sub/b.rs", "b")],
        &[Write("top/sub/deep/c.rs", "c")],
        &[Write("top/a.rs", "edited")],
        &[
            Write("top/.gitignore", "*.log\n"),
            Write("top/sub/x.log", "x"),
        ],
        &[Write("top/.gitignore", "")],
        &[Write("top/sub/.ignore", "*.rs\n")],
        &[Remove("top/sub/.ignore")],
        &[Write("top/.git/info/exclude", "secret.txt\n")],
        &[
            Write("top/secret.txt", "s"),
            Write("top/sub/secret.txt", "s"),
            Write("tree/secret.txt", "s"),
        ],
        &[Write("top/.git/info/exclude", "")],
        &[Write("top/secret.txt", "edited")],
        &[
            Write("staging/n/m.rs", "m"),
            Rename("staging", "top/sub/moved"),
        ],
        &[Rename("top/sub/moved", "parked")],
        &[
            Write("new/inner/r.rs", "r"),
            Rename("top/sub/deep", "old-deep"),
            Rename("new", "top/sub/deep"),
        ],
        &[Write("top/sub/swap/x.rs", "one")],
        &[
            Write("swapped/x.rs", "two"),
            Rename("top/sub/swap", "unswapped"),
            Rename("swapped", "top/sub/swap"),
        ],
        &[Remove("top/a.rs")],
        &[
            Write("top/target/t.rs", "t"),
            Write("top/.hidden/h.rs", "h"),
        ],
        &[Write("top/.gitignore", "sub/deep/\n")],
        &[
            Write("top/sub/deep/inner/r.rs", "edited"),
            Write("top/sub/deep/d.rs", "d"),
        ],
        &[Write("top/.gitignore", "")],
        &[
            Write("newsub/z.rs", "z"),
            Rename("top/sub", "oldsub"),
            Rename("newsub", "top/sub"),
        ],
        &[Write("top/sub/z.rs", "edited")],
        &[Remove("top/sub")],
        &[Write("top/sub/y.rs", "y")],
        &[Write("top/sub/y.rs", "edited")],
    ]
};

/// What a seeded walk over `count` steps does: writes, edits and removes
/// files, and edits the rules that hide some of them.
fn generated(seed: u64, count: usize) -> Vec<Op> {
    const FILES: [&str; 6] = [
        "top/p.rs",
        "top/q.txt",
        "top/sub/p.rs",
        "top/sub/q.txt",
        "top/sub/deep/p.rs",
        "top/sub/deep/q.log",
    ];
    const RULES: [Op; 6] = [
        Op::Write("top/sub/.gitignore", "*.txt\n"),
        Op::Write("top/sub/.gitignore", ""),
        Op::Write("top/.git/info/exclude", "*.log\n"),
        Op::Write("top/.git/info/exclude", ""),
        Op::Write("top/.ignore", "deep/\n"),
        Op::Write("top/.ignore", ""),
    ];
    const TEXTS: [&str; 3] = ["one", "two two", "three three three"];
    let mut state = seed;
    let mut next = move |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    (0..count)
        .map(|_| {
            let file = FILES.get(next(FILES.len())).copied().unwrap_or("top/p.rs");
            match next(4) {
                0 => Op::Remove(file),
                1 => RULES
                    .get(next(RULES.len()))
                    .cloned()
                    .unwrap_or(Op::Remove(file)),
                _ => Op::Write(file, TEXTS.get(next(TEXTS.len())).copied().unwrap_or("x")),
            }
        })
        .collect()
}

/// What `settled` requires before accepting agreement across watch pairs.
#[derive(Clone, Copy)]
enum Expect {
    All,
    Any,
    MaybeEmpty,
}

/// The events of each watch since the last call, until `expect` holds, each
/// pair of watches (the system's and the polling one of a root) told the
/// same, and none came for a quiet window (outlasting `LONGEST` when none
/// came at all), or for at most [`WAIT`], failing if `expect` never held:
/// each watch's paths, a failed listing as the path `!unavailable`.
fn settled(watches: &[Receiver<WatchEvent>], expect: Expect) -> Vec<BTreeSet<PathBuf>> {
    let mut told = vec![BTreeSet::new(); watches.len()];
    let mut received = vec![false; watches.len()];
    let started = std::time::Instant::now();
    let mut last = started;
    let agree = |told: &[BTreeSet<PathBuf>]| told.chunks(2).all(|pair| pair.first() == pair.last());
    loop {
        for ((events, told), seen) in watches.iter().zip(&mut told).zip(&mut received) {
            while let Ok(event) = events.try_recv() {
                *seen = true;
                last = std::time::Instant::now();
                match event {
                    WatchEvent::Unavailable(_) => {
                        told.insert(PathBuf::from("!unavailable"));
                    }
                    event => told.extend(event.paths().iter().cloned()),
                }
            }
        }
        let any = received.iter().any(|&seen| seen);
        let ready = match expect {
            Expect::All => received.iter().all(|&seen| seen),
            Expect::Any => any,
            Expect::MaybeEmpty => true,
        };
        // After an event a short tail is enough: a pair's late batch lands in
        // the next step or the trailing drain, where its pair must agree again.
        let quiet = if any { POLL_QUIET } else { NATIVE_QUIET };
        if ready && agree(&told) && last.elapsed() >= quiet {
            return told;
        }
        if started.elapsed() >= WAIT {
            assert!(ready, "not every watch that had to report did: {told:?}");
            return told;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The system's watch tells what listing again would: run beside a watch
/// that lists every 30 ms, on the same steps (files made, edited, removed
/// and moved, a directory moved in, out and replaced, also by one with
/// the same names, `.gitignore`, `.ignore` and `.git/info/exclude`
/// edited, a watched directory replaced, removed and made again), of the
/// whole work tree, a directory in it, the tree's top
/// alone, its hidden files too, and a linked work tree, each pair tells
/// the same snapshot and the same files changed at each step.
#[test]
fn the_system_watch_tells_what_listing_again_would() {
    let base = std::env::temp_dir().join(format!("rig-tools-watch-same-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("top/.git/info")).ok();
    std::fs::create_dir_all(base.join("top/sub/deep")).ok();
    std::fs::write(base.join("top/start.rs"), "x").ok();
    std::fs::write(base.join("top/sub/deep/start.rs"), "x").ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    // A linked work tree of `top`'s repository, laid out as `git worktree
    // add` makes it: its `.git` is a file naming its git directory, whose
    // `commondir` leads back to `top/.git`, where its excludes are.
    let linked = base.join("top/.git/worktrees/tree");
    std::fs::create_dir_all(&linked).ok();
    std::fs::write(linked.join("commondir"), "../..\n").ok();
    std::fs::create_dir_all(base.join("tree")).ok();
    let gitdir = format!("gitdir: {}\n", linked.display());
    std::fs::write(base.join("tree/.git"), gitdir).ok();
    let roots = [
        (base.join("top"), true, Listing::Visible),
        (base.join("top/sub"), true, Listing::Visible),
        (base.join("top"), false, Listing::Visible),
        (base.join("top"), true, Listing::Hidden),
        (base.join("tree"), true, Listing::Visible),
    ];
    let mut watches = Vec::new();
    for (root, recursive, listing) in &roots {
        let native = super::notified_every(root, *recursive, *listing, FAST);
        let every = Duration::from_millis(30);
        let polled = super::poll_every(Arc::new(Local), root, *recursive, *listing, every);
        assert!(native.is_ok() && polled.is_ok(), "{native:?} {polled:?}");
        let (Ok(native), Ok(polled)) = (native, polled) else {
            return;
        };
        watches.extend([events(native), events(polled)]);
    }
    let mut steps: Vec<(Vec<Op>, Expect)> = SCRIPT
        .iter()
        .enumerate()
        .map(|(index, step)| {
            let expect = match index {
                8 | 9 | 20 => Expect::MaybeEmpty,
                _ => Expect::Any,
            };
            (step.to_vec(), expect)
        })
        .collect();
    steps.extend(
        generated(0x5eed, 16)
            .into_iter()
            .map(|op| (vec![op], Expect::MaybeEmpty)),
    );
    let mut told = vec![(String::from("snapshot"), settled(&watches, Expect::All))];
    for (step, expect) in steps {
        step.iter().for_each(|op| op.apply(&base));
        let got = settled(&watches, expect);
        if matches!(expect, Expect::Any) {
            assert!(
                got.iter().any(|paths| !paths.is_empty()),
                "step produced no changes: {step:?}"
            );
        }
        told.push((format!("{step:?}"), got));
    }
    told.push((
        String::from("trailing"),
        settled(&watches, Expect::MaybeEmpty),
    ));
    std::fs::remove_dir_all(&base).ok();
    let pairs = |told: &[BTreeSet<PathBuf>], at: usize| {
        let pick = |index| told.get(index).cloned().unwrap_or_default();
        (pick(at), pick(at + 1))
    };
    let differ: Vec<_> = told
        .iter()
        .flat_map(|(step, told)| {
            (0..roots.len()).filter_map(move |root| {
                let (native, polled) = pairs(told, 2 * root);
                (native != polled).then(|| (step.clone(), root, native, polled))
            })
        })
        .collect();
    // A line taken out of the excludes shows its files, and an edit of one
    // is told after.
    let at = |name: &str| {
        told.iter()
            .find(|(step, _)| step == name)
            .map(|(_, told)| pairs(told, 0).0)
    };
    let shown = at(r#"[Write("top/.git/info/exclude", "")]"#);
    let edited = at(r#"[Write("top/secret.txt", "edited")]"#);
    let shown_linked = told
        .iter()
        .find(|(step, _)| step == r#"[Write("top/.git/info/exclude", "")]"#)
        .map(|(_, told)| pairs(told, 8).0);
    assert_eq!(differ, []);
    let secret = base.join("top/secret.txt");
    assert_eq!(
        (shown, edited, shown_linked),
        (
            Some(BTreeSet::from([
                secret.clone(),
                base.join("top/sub/secret.txt")
            ])),
            Some(BTreeSet::from([secret])),
            Some(BTreeSet::from([base.join("tree/secret.txt")]))
        )
    );
}

/// A recursive watch whose system watch cannot be armed, because a folder
/// under the root cannot be read, still tells the files it can list, and
/// an edit to one of them. Only inotify refuses such a folder below the
/// root; FSEvents and the others arm the root alone.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_watch_the_system_cannot_arm_lists_instead() {
    use std::os::unix::fs::PermissionsExt as _;
    let base = std::env::temp_dir().join(format!("rig-tools-watch-unarmed-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("root/locked")).ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let root = base.join("root");
    let file = root.join("a.txt");
    std::fs::write(&file, "one").ok();
    let locked = root.join("locked");
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).ok();
    // Whoever may read it anyway (root) arms the watch.
    let refused = std::fs::read_dir(&locked).is_err();
    let watch = super::notified_every(&root, true, Listing::Visible, FAST);
    let started = watch.map(|watch| {
        let events = events(watch);
        let started = told_one(&events, POLL_QUIET);
        write_atomic(&base, &file, "two");
        (started, told_one(&events, POLL_QUIET))
    });
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).ok();
    std::fs::remove_dir_all(&base).ok();
    if refused {
        assert_eq!(
            started.ok(),
            Some((
                vec![("snapshot", vec![file.clone()])],
                vec![("changed", vec![file])]
            ))
        );
    }
}

/// A watch listing every second because its system watch cannot be armed
/// tells the files of a root moved away as removed, at the next listing,
/// and those of one put back in its place as made.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn an_unarmed_watch_tells_a_root_moved_away_and_back() {
    use std::os::unix::fs::PermissionsExt as _;
    let base = std::env::temp_dir().join(format!("rig-tools-watch-gone-{}", std::process::id()));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("root/locked")).ok();
    let base = std::fs::canonicalize(&base).unwrap_or(base);
    let (root, away) = (base.join("root"), base.join("away"));
    let file = root.join("a.txt");
    std::fs::write(&file, "one").ok();
    let locked = root.join("locked");
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).ok();
    // Whoever may read it anyway (root) arms the watch.
    let refused = std::fs::read_dir(&locked).is_err();
    let watch = super::notified_every(&root, true, Listing::Visible, FAST);
    let told_all = watch.map(|watch| {
        let events = events(watch);
        let started = told_one(&events, POLL_QUIET);
        std::fs::rename(&root, &away).ok();
        let gone = told_one(&events, POLL_QUIET);
        std::fs::create_dir(&root).ok();
        write_atomic(&base, &file, "two");
        (started, gone, told_one(&events, POLL_QUIET))
    });
    let unlock = |dir: &Path| {
        std::fs::set_permissions(dir.join("locked"), std::fs::Permissions::from_mode(0o755))
    };
    unlock(&root).ok();
    unlock(&away).ok();
    std::fs::remove_dir_all(&base).ok();
    if refused {
        assert_eq!(
            told_all.ok(),
            Some((
                vec![("snapshot", vec![file.clone()])],
                vec![("changed", vec![file.clone()])],
                vec![("changed", vec![file])],
            ))
        );
    }
}

/// A system watch that cannot be armed is tried again after a wait that
/// doubles, and is armed once it can be. The waits are cut short by
/// moving the time of the next try, so a slow machine cannot change what
/// the test sees.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_watch_that_cannot_be_armed_is_tried_again_later() {
    use std::os::unix::fs::PermissionsExt as _;
    use std::time::Instant;
    let root = std::env::temp_dir().join(format!("rig-tools-watch-retry-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(root.join("locked")).ok();
    let locked = root.join("locked");
    let mode = |mode| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode));
    mode(0o000).ok();
    let refused = std::fs::read_dir(&locked).is_err();
    let watcher = notify::recommended_watcher(|_: notify::Result<notify::Event>| {});
    let Ok(watcher) = watcher else {
        mode(0o755).ok();
        return;
    };
    let watcher = Arc::new(std::sync::Mutex::new(watcher));
    let mut armed = super::Armed::new(
        Arc::downgrade(&watcher),
        root.clone(),
        notify::RecursiveMode::Recursive,
    );
    let next_try = |armed: &mut super::Armed, at| {
        armed.retry = armed.retry.map(|(_, wait)| (at, wait));
    };
    let first = (armed.follow(), armed.watching());
    let waits = armed.retry.map(|(_, wait)| wait);
    next_try(&mut armed, Instant::now());
    let second = (armed.follow(), armed.watching());
    let doubled = armed.retry.map(|(_, wait)| wait);
    mode(0o755).ok();
    next_try(&mut armed, Instant::now() + Duration::from_secs(3600));
    let waiting = (armed.follow(), armed.watching());
    next_try(&mut armed, Instant::now());
    let after = (armed.follow(), armed.watching(), armed.retry.is_some());
    std::fs::remove_dir_all(&root).ok();
    if refused {
        assert_eq!(
            (first, waits, second, doubled, waiting, after),
            (
                (true, false),
                Some(Duration::from_secs(1)),
                (true, false),
                Some(Duration::from_secs(2)),
                (true, false),
                (true, true, false),
            )
        );
    }
}

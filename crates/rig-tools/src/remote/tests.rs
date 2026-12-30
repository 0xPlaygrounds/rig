#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use crate::workspace::Root;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rig_core::tool::{FilesChanged, FilesRead, Scope, Tool, ToolContext, ToolOutput, Touches};

use super::{Hosts, Remote};
use crate::process::Launcher;
use crate::workspace::{Local, Workspace};
use crate::{
    Edit, EditArgs, List, ListArgs, Read, ReadArgs, Replacement, Search, SearchArgs, Shell,
    ShellArgs, split_status,
};

/// A fresh directory under the temporary one, with `local` (this
/// machine's project) and `home` (the remote user's home) in it.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rig-tools-remote-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    for sub in ["local", "home/strata/src"] {
        std::fs::create_dir_all(dir.join(sub)).ok();
    }
    dir
}

/// A transport that runs its last argument with `sh` in `home`, as the
/// remote user's shell does there.
fn transport(home: &Path) -> Vec<String> {
    vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\"".to_owned(),
        home.display().to_string(),
    ]
}

fn call<T: Tool<Error = rig_core::tool::ToolExecutionError>>(
    tool: &T,
    args: T::Args,
) -> (
    Result<T::Output, rig_core::tool::ToolExecutionError>,
    ToolContext,
) {
    let mut context = ToolContext::new();
    let output = futures::executor::block_on(tool.call(&mut context, args));
    (output, context)
}

/// `read`, `edit`, `search` and `shell` reach a `HOST:PATH` through the
/// host's transport while a plain path stays on this machine, and every
/// path they give back for the remote file keeps the `HOST:` form.
#[test]
fn tools_reach_a_host_path_through_its_transport() {
    let dir = scratch("tools");
    let home = dir.join("home");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    std::fs::write(dir.join("local/notes.txt"), "here\n").ok();
    let bench = Remote::new("bench", transport(&home), Launcher::default);
    let root = Root {
        workspace: Arc::new(Hosts::new(Arc::new(Local), bench)),
        base: Some(dir.join("local")),
        confine: false,
    };
    let file = "bench:~/strata/src/lib.rs";

    let read = Read {
        root: root.clone(),
        seen: crate::Seen::default(),
    };
    let (shown, context) = call(&read, ReadArgs::new("bench:~/strata/src/../src/lib.rs"));
    assert_eq!(
        shown.ok().as_ref().and_then(ToolOutput::as_text),
        Some("fn old() {}\n")
    );
    let facts: FilesRead = context.result().ok().flatten().unwrap_or_default();
    let read_paths: Vec<&str> = facts.0.iter().map(|it| it.path.as_str()).collect();
    assert_eq!(read_paths, [file]);
    let (local, _) = call(&read, ReadArgs::new("notes.txt"));
    assert_eq!(
        local.ok().as_ref().and_then(ToolOutput::as_text),
        Some("here\n")
    );
    let (missing, _) = call(&read, ReadArgs::new("bench:~/strata/gone.rs"));
    let missing = missing
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        missing.contains("bench:~/strata/gone.rs: no such file"),
        "{missing}"
    );

    let edit = Edit {
        root: root.clone(),
        seen: crate::Seen::default(),
    };
    let args = EditArgs::new(file, [Replacement::new("old", "new")]);
    let footprint = edit.footprint(&args);
    let wanted = Touches::Writes(Scope::Paths(vec![PathBuf::from(file)]));
    assert_eq!(footprint, wanted);
    let (edited, context) = call(&edit, args);
    assert!(edited.is_ok(), "{edited:?}");
    let on_disk = std::fs::read_to_string(home.join("strata/src/lib.rs"));
    assert_eq!(on_disk.ok().as_deref(), Some("fn new() {}\n"));
    let changed: FilesChanged = context.result().ok().flatten().unwrap_or_default();
    let changed: Vec<&str> = changed.0.iter().map(|it| it.path.as_str()).collect();
    assert_eq!(changed, [file]);

    let search = Search { root: root.clone() };
    let (found, _) = call(&search, SearchArgs::new("fn new").in_path("bench:~/strata"));
    let found = found.unwrap_or_default();
    assert_eq!(found, "bench:~/strata/src/lib.rs:1: fn new() {}");

    let shell = Shell {
        workspace: root.workspace,
        launcher: Launcher::default().in_dir(dir.join("local")),
        ..Shell::default()
    };
    let (ran, _) = call(
        &shell,
        ShellArgs::new("pwd && ls src").in_dir("bench:~/strata"),
    );
    let ran = ran.unwrap_or_default();
    let there = home.join("strata").display().to_string();
    assert!(ran.contains(&there) && ran.contains("lib.rs"), "{ran}");
    assert!(ran.ends_with("[exit code 0]"), "{ran}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A path right after `HOST:` has no directory to split it from: the file
/// deleted is the host's, not one of that name here.
#[test]
fn a_delete_takes_the_file_of_a_bare_host_path() {
    let home = scratch("bare");
    std::fs::write(home.join("old.txt"), "old\n").ok();
    let bench = Remote::new("bench", transport(&home), Launcher::default);
    let delete = crate::Delete {
        root: Root {
            workspace: Arc::new(Hosts::new(Arc::new(Local), bench)),
            ..Root::default()
        },
    };
    let (deleted, _) = call(&delete, crate::DeleteArgs::new("bench:old.txt"));
    let gone = !home.join("old.txt").exists();
    std::fs::remove_dir_all(&home).ok();
    assert_eq!(deleted.ok().as_deref(), Some("Deleted bench:old.txt."));
    assert!(gone);
}

/// A transport that ends with 255 fails a file operation with what it
/// said; the command of a `shell` call there ends with that status.
#[test]
fn a_failed_transport_fails_the_call() {
    let down = Remote::new(
        "down",
        ["sh", "-c", "echo 'no route to host' >&2; exit 255"],
        Launcher::default,
    );
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), down));
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: crate::Seen::default(),
    };
    let (failed, _) = call(&read, ReadArgs::new("down:/etc/hostname"));
    let failed = failed
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        failed.contains(
            "the transport to down failed (exit status 255): no route to host (tried twice)"
        ),
        "{failed}"
    );
    let shell = Shell {
        workspace,
        ..Shell::default()
    };
    let (ran, _) = call(&shell, ShellArgs::new("true").in_dir("down:~"));
    let ran = ran.unwrap_or_default();
    assert!(ran.ends_with("[exit code 255]"), "{ran}");
}

/// A batch read whose transport ends with another status, such as 2, fails
/// each file with that status and what it said, not as missing.
#[test]
fn batch_transport_failure_keeps_its_diagnostic() {
    let broken = Remote::new(
        "broken",
        ["sh", "-c", "echo 'batch failed' >&2; exit 2"],
        Launcher::default,
    );
    assert!(broken.is_ok());
    let Ok(broken) = broken else {
        return;
    };
    let read = broken.read_files(&[PathBuf::from("/etc/hostname")], 1024);
    assert_eq!(read.len(), 1);
    for file in read {
        let error = match file {
            crate::workspace::Observation::Failed(error) => Some(error),
            _ => None,
        };
        assert!(error.is_some());
        let Some(error) = error else {
            return;
        };
        assert_eq!(error.kind(), std::io::ErrorKind::Other);
        assert!(error.to_string().contains("batch failed"), "{error}");
    }
}

/// Paths fold without asking the host, a relative one under its home; a
/// `HOST:` path is kept whole when joined onto a base, and an unknown
/// host's is this machine's. A path starting with `~` is in the home of the
/// host its base is on. A confined call refuses another host's path.
#[test]
fn host_paths_fold_and_join_as_scp_reads_them() {
    let bench = Remote::new("bench", ["true"], Launcher::default);
    let hosts: &dyn Workspace = &Hosts::new(Arc::new(Local), bench);
    let base = Path::new("/project");
    for (path, resolved) in [
        ("bench:~/a/./b/../c.rs", "bench:~/a/c.rs"),
        ("bench:src/lib.rs", "bench:~/src/lib.rs"),
        ("bench:", "bench:~"),
        ("bench:~/../other", "bench:~/../other"),
        ("bench:/srv/../app", "bench:/app"),
        ("bench:~/a/~/../b", "bench:~/a/b"),
        ("other:~/x", "/project/other:~/x"),
    ] {
        let got = hosts.resolve(Some(base), path);
        assert_eq!(got, Path::new(resolved), "{path}");
    }
    let remote_base = Path::new("bench:~/strata");
    let joined = hosts.resolve(Some(remote_base), "src/lib.rs");
    assert_eq!(joined, Path::new("bench:~/strata/src/lib.rs"));
    let home = hosts.resolve(Some(remote_base), "~/notes");
    assert_eq!(home, Path::new("bench:~/notes"));
    // A `HOST:` path is the host's, so it is read off a thread that must
    // not wait; any other is this machine's.
    assert_eq!(hosts.host_for(&home), Some("bench"));
    assert_eq!(hosts.host_for(Path::new("/project/other:~/x")), None);
    let alone = Remote::new("solo", ["true"], Launcher::default).map(|remote| {
        let remote: &dyn Workspace = &remote;
        remote.resolve(Some(Path::new("/srv")), "~/x")
    });
    assert_eq!(alone.ok().as_deref(), Some(Path::new("~/x")));
    assert!(hosts.place(Some(remote_base), true, "~/x").is_err());
    let refused = hosts.place(Some(base), true, "bench:~/x").is_err();
    let kept = hosts
        .place(Some(remote_base), true, "src/../lib.rs")
        .is_ok();
    let escaped = hosts.place(Some(remote_base), true, "../lib.rs").is_err();
    assert!(refused && kept && escaped, "{refused} {kept} {escaped}");
    assert!(Remote::new("a:b", ["ssh"], Launcher::default).is_err());
    assert!(Remote::new("a", Vec::<String>::new(), Launcher::default).is_err());
}

/// A confined call stays in the home of another machine, whose `..` above it
/// is kept for the `sh` there.
#[test]
fn a_confined_path_does_not_leave_a_remote_home() {
    let bench = Remote::new("bench", ["true"], Launcher::default);
    assert!(bench.is_ok());
    let Ok(bench) = bench else {
        return;
    };
    let hosts = Hosts::new(Arc::new(Local), [bench.clone()]);
    let (remote, hosts): (&dyn Workspace, &dyn Workspace) = (&bench, &hosts);
    let (home, named) = (Some(Path::new("~")), Some(Path::new("bench:~")));
    let bare = Some(Path::new("bench:"));
    for (workspace, base, path, inside) in [
        (remote, None, "../etc/passwd", false),
        (remote, None, "sub/../../outside", false),
        (remote, home, "~/../../etc/passwd", false),
        (remote, home, "..", false),
        (remote, home, "~/../~", false),
        (remote, home, "src/../lib.rs", true),
        (remote, home, "src/~/../lib.rs", true),
        (remote, home, "..notes", true),
        (hosts, named, "../other", false),
        (hosts, named, "bench:../other", false),
        (hosts, named, "sub/../../outside", false),
        (hosts, bare, "../other", false),
        (hosts, bare, "/etc/passwd", false),
        (hosts, bare, "bench:/etc/passwd", false),
        (hosts, bare, "etc/passwd", true),
        (hosts, bare, "bench:~/notes", true),
        (hosts, named, "bench:~/../other", false),
        (hosts, named, "src/../lib.rs", true),
    ] {
        let placed = workspace.place(base, true, path);
        assert_eq!(placed.is_ok(), inside, "{base:?} {path}");
        assert!(workspace.place(base, false, path).is_ok(), "{path}");
    }
    let resolved = hosts.resolve(bare, "etc/passwd");
    assert_eq!(resolved, Path::new("bench:~/etc/passwd"));
}

/// [`transport`], first appending a line to `log` for each call.
fn counted(home: &Path, log: &Path) -> Vec<String> {
    vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "echo call >> \"$1\"; cd \"$0\" && HOME=\"$0\" exec sh -c \"$2\"".to_owned(),
        home.display().to_string(),
        log.display().to_string(),
    ]
}

/// How many lines `log` holds, emptying it.
fn calls(log: &Path) -> usize {
    let count = std::fs::read_to_string(log).map_or(0, |log| log.lines().count());
    std::fs::remove_file(log).ok();
    count
}

/// A `read` is one transport call, as is a `write`, of a new file or over
/// an old one, and an `edit` of a file read whole, written or edited
/// before; an
/// edit of a file that changed since is two (the write that finds it
/// changed and sends it back, then the write), as is a `search` that finds
/// files (the listing, then every file in one script).
#[test]
fn each_file_operation_is_one_transport_call() {
    let dir = scratch("calls");
    let home = dir.join("home");
    let log = dir.join("calls.log");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    let bench = Remote::new("bench", counted(&home, &log), Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let file = "bench:~/strata/src/lib.rs";
    let seen = crate::Seen::default();
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let edit = Edit {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let write = crate::Write {
        root: Root::from(workspace.clone()),
        seen,
    };
    let search = Search {
        root: Root::from(workspace),
    };
    let (shown, _) = call(&read, ReadArgs::new(file));
    let read_calls = calls(&log);
    let (edited, _) = call(&edit, EditArgs::new(file, [Replacement::new("old", "new")]));
    let edit_calls = calls(&log);
    let (again, _) = call(
        &edit,
        EditArgs::new(file, [Replacement::new("new", "newest")]),
    );
    let again_calls = calls(&log);
    std::fs::write(
        home.join("strata/src/lib.rs"),
        "fn newest() {}\nfn other() {}\n",
    )
    .ok();
    let (stale, _) = call(
        &edit,
        EditArgs::new(file, [Replacement::new("newest", "new")]),
    );
    let stale_calls = calls(&log);
    let edited_text = std::fs::read_to_string(home.join("strata/src/lib.rs")).ok();
    let (wrote, _) = call(&write, crate::WriteArgs::new(file, "fn newer() {}\n"));
    let write_calls = calls(&log);
    let new_file = "bench:~/strata/src/new.rs";
    let (created, _) = call(&write, crate::WriteArgs::new(new_file, "fn new() {}\n"));
    let create_calls = calls(&log);
    let (fresh, _) = call(
        &edit,
        EditArgs::new(new_file, [Replacement::new("new", "fresh")]),
    );
    let fresh_calls = calls(&log);
    let fresh_text = std::fs::read_to_string(home.join("strata/src/new.rs")).ok();
    let (found, _) = call(&search, SearchArgs::new("newer").in_path("bench:~/strata"));
    let search_calls = calls(&log);
    std::fs::remove_dir_all(&dir).ok();
    assert!(shown.is_ok() && edited.is_ok() && again.is_ok() && stale.is_ok());
    assert!(found.is_ok() && fresh.is_ok());
    assert_eq!(fresh_text.as_deref(), Some("fn fresh() {}\n"));
    assert_eq!(edited_text.as_deref(), Some("fn new() {}\nfn other() {}\n"));
    assert_eq!(
        wrote.ok().as_deref(),
        Some("Replaced bench:~/strata/src/lib.rs, which had 2 lines.")
    );
    assert_eq!(
        created.ok().as_deref(),
        Some("Created bench:~/strata/src/new.rs.")
    );
    assert_eq!(
        (read_calls, edit_calls, again_calls, stale_calls),
        (1, 1, 1, 2)
    );
    assert_eq!(
        (write_calls, create_calls, fresh_calls, search_calls),
        (1, 1, 1, 2)
    );
}

/// A write there over a file the model never read, or one changed since
/// it read it, is refused in one transport call and leaves the file as it
/// was; after a read, the write goes through.
#[test]
fn a_write_there_replaces_only_what_was_read() {
    let dir = scratch("unseen");
    let home = dir.join("home");
    let log = dir.join("calls.log");
    let on_disk = home.join("strata/src/lib.rs");
    std::fs::write(&on_disk, "fn old() {}\n").ok();
    let bench = Remote::new("bench", counted(&home, &log), Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let seen = crate::Seen::default();
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let write = crate::Write {
        root: Root::from(workspace),
        seen,
    };
    let file = "bench:~/strata/src/lib.rs";
    let (unread, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let unread_calls = calls(&log);
    let unread_text = std::fs::read_to_string(&on_disk).ok();
    let (shown, _) = call(&read, ReadArgs::new(file));
    std::fs::write(&on_disk, "fn users() {}\n").ok();
    calls(&log);
    let (stale, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let stale_calls = calls(&log);
    let stale_text = std::fs::read_to_string(&on_disk).ok();
    let (again, _) = call(&read, ReadArgs::new(file));
    let (wrote, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let wrote_text = std::fs::read_to_string(&on_disk).ok();
    std::fs::remove_dir_all(&dir).ok();
    let said = |result: Result<String, rig_core::tool::ToolExecutionError>| {
        result.map_err(|error| error.to_string())
    };
    assert!(shown.is_ok() && again.is_ok());
    assert!(
        said(unread).is_err_and(|why| why.contains("has not been read by you")),
        "an unread file was replaced"
    );
    assert!(
        said(stale).is_err_and(|why| why.contains("changed since")),
        "a changed file was replaced"
    );
    assert_eq!(
        (unread_text.as_deref(), stale_text.as_deref()),
        (Some("fn old() {}\n"), Some("fn users() {}\n"))
    );
    assert_eq!((unread_calls, stale_calls), (1, 1));
    assert_eq!(
        said(wrote).ok().as_deref(),
        Some("Replaced bench:~/strata/src/lib.rs, which had 1 line.")
    );
    assert_eq!(wrote_text.as_deref(), Some("fn new() {}\n"));
}

/// A write there never replaces a file that changed between its check
/// and the moment it is put in place: here `mktemp`, which runs between
/// them for a write's temporary file, writes the user's text to
/// `raced.rs` and makes a directory `dir.rs`. A new file is refused and
/// the user's kept, as is a file read before; a name a directory took is
/// refused, with nothing left in the directory.
#[cfg(unix)]
#[test]
fn a_write_there_keeps_a_file_that_changed_meanwhile() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = scratch("raced");
    let home = dir.join("home");
    let bin = home.join("bin");
    std::fs::create_dir_all(&bin).ok();
    let shim = bin.join("mktemp");
    std::fs::write(
        &shim,
        "#!/bin/sh\ncase \"$1\" in *.rig-write.*) printf 'user\\n' > \"$HOME/strata/src/raced.rs\"; \
         mkdir -p \"$HOME/strata/src/dir.rs\";; esac\n\
         PATH=${PATH#*:} exec mktemp \"$@\"\n",
    )
    .ok();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).ok();
    let racing = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "cd \"$0\" && PATH=\"$0/bin:$PATH\" HOME=\"$0\" exec sh -c \"$1\"".to_owned(),
        home.display().to_string(),
    ];
    let bench = Remote::new("bench", racing, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let seen = crate::Seen::default();
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let write = crate::Write {
        root: Root::from(workspace),
        seen,
    };
    let (into_dir, _) = call(
        &write,
        crate::WriteArgs::new("bench:~/strata/src/dir.rs", "x\n"),
    );
    let in_dir = std::fs::read_dir(home.join("strata/src/dir.rs")).map_or(0, Iterator::count);
    let file = "bench:~/strata/src/raced.rs";
    let on_disk = home.join("strata/src/raced.rs");
    let (created, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let created_text = std::fs::read_to_string(&on_disk).ok();
    std::fs::write(&on_disk, "fn old() {}\n").ok();
    let (shown, _) = call(&read, ReadArgs::new(file));
    let (replaced, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let replaced_text = std::fs::read_to_string(&on_disk).ok();
    std::fs::remove_dir_all(&dir).ok();
    let said = |result: Result<String, rig_core::tool::ToolExecutionError>| {
        result.map_err(|error| error.to_string())
    };
    assert!(shown.is_ok());
    assert!(
        said(into_dir).is_err(),
        "a directory that appeared was written into"
    );
    assert_eq!(in_dir, 0, "the directory that appeared is left empty");
    assert!(said(created).is_err(), "a file that appeared was replaced");
    assert!(
        said(replaced).is_err_and(|why| why.contains("changed since")),
        "a file that changed was replaced"
    );
    assert_eq!(
        (created_text.as_deref(), replaced_text.as_deref()),
        (Some("user\n"), Some("user\n"))
    );
}

/// Where `ln` cannot make a hard link, as on vfat or some network mounts,
/// a new file is still created there, by a create that refuses a name a
/// file has; one there is kept, and one the copy fails to fill is
/// removed and the write fails.
#[cfg(unix)]
#[test]
fn a_new_file_there_is_created_where_links_fail() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = scratch("nolink");
    let home = dir.join("home");
    let bin = home.join("bin");
    std::fs::create_dir_all(&bin).ok();
    let shim = bin.join("ln");
    std::fs::write(
        &shim,
        "#!/bin/sh\necho 'ln: Operation not permitted' >&2\nexit 1\n",
    )
    .ok();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).ok();
    // Once `race` exists, a write's `mktemp` makes `kept.rs` first.
    let shim = bin.join("mktemp");
    std::fs::write(
        &shim,
        "#!/bin/sh\n[ -e \"$HOME/race\" ] && printf 'user\\n' > \"$HOME/strata/src/kept.rs\"\n\
         PATH=${PATH#*:} exec mktemp \"$@\"\n",
    )
    .ok();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).ok();
    // Once `copyfail` exists, copying a write's temporary file fails, as
    // on a full disk.
    let shim = bin.join("cat");
    std::fs::write(
        &shim,
        "#!/bin/sh\ncase \"$*\" in *.rig-write.*) [ -e \"$HOME/copyfail\" ] && exit 1;; esac\n\
         PATH=${PATH#*:} exec cat \"$@\"\n",
    )
    .ok();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).ok();
    let linkless = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "cd \"$0\" && PATH=\"$0/bin:$PATH\" HOME=\"$0\" exec sh -c \"$1\"".to_owned(),
        home.display().to_string(),
    ];
    let bench = Remote::new("bench", linkless, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let write = crate::Write {
        root: Root::from(workspace),
        seen: crate::Seen::default(),
    };
    let (created, _) = call(
        &write,
        crate::WriteArgs::new("bench:~/strata/src/new.rs", "fn new() {}\n"),
    );
    let made = std::fs::read_to_string(home.join("strata/src/new.rs")).ok();
    std::fs::write(home.join("race"), "").ok();
    let (raced, _) = call(
        &write,
        crate::WriteArgs::new("bench:~/strata/src/kept.rs", "model\n"),
    );
    let kept = std::fs::read_to_string(home.join("strata/src/kept.rs")).ok();
    std::fs::write(home.join("copyfail"), "").ok();
    let (half, _) = call(
        &write,
        crate::WriteArgs::new("bench:~/strata/src/half.rs", "model\n"),
    );
    let half_left = home.join("strata/src/half.rs").exists();
    let left = std::fs::read_dir(home.join("strata/src"))
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| {
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".rig-write")
                })
                .count()
        })
        .unwrap_or(0);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        created.map_err(|error| error.to_string()).as_deref(),
        Ok("Created bench:~/strata/src/new.rs.")
    );
    assert_eq!(made.as_deref(), Some("fn new() {}\n"));
    assert!(raced.is_err(), "a file that appeared was replaced");
    let half = half.map_err(|error| error.to_string());
    assert!(
        half.as_ref()
            .is_err_and(|why| !why.contains("has not been read")),
        "a failed copy is a failed write: {half:?}"
    );
    assert!(!half_left, "a half-written file was left");
    assert_eq!(kept.as_deref(), Some("user\n"));
    assert_eq!(left, 0, "a temporary file was left");
}

/// [`transport`], first appending to `log` how many bytes each call sent
/// back.
fn metered(home: &Path, log: &Path) -> Vec<String> {
    vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "o=$(mktemp) || exit 255; (cd \"$0\" && HOME=\"$0\" exec sh -c \"$2\") > \"$o\"; s=$?; \
         wc -c < \"$o\" >> \"$1\"; cat \"$o\"; rm -f \"$o\"; exit $s"
            .to_owned(),
        home.display().to_string(),
        log.display().to_string(),
    ]
}

/// A `read` of some lines of a long file is sent only those lines, and
/// still says how many lines the file has and publishes the hash of all
/// of it; a last line without a line end counts.
#[test]
fn a_read_of_some_lines_is_sent_only_those() {
    let dir = scratch("excerpt");
    let home = dir.join("home");
    let log = dir.join("sent.log");
    let long: String = (1..=20_000).map(|n| format!("line {n}\n")).collect();
    std::fs::write(home.join("strata/long.log"), &long).ok();
    std::fs::write(home.join("strata/short.txt"), "one\ntwo").ok();
    let bench = Remote::new("bench", metered(&home, &log), Launcher::default);
    let read = Read {
        root: Root::from(Arc::new(Hosts::new(Arc::new(Local), bench)) as Arc<dyn Workspace>),
        seen: crate::Seen::default(),
    };
    let args = ReadArgs::new("bench:~/strata/long.log").lines(10_000, 2);
    let (shown, context) = call(&read, args);
    let sent = std::fs::read_to_string(&log).unwrap_or_default();
    let (short, _) = call(&read, ReadArgs::new("bench:~/strata/short.txt").lines(2, 5));
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        shown.ok().as_ref().and_then(ToolOutput::as_text),
        Some("line 10000\nline 10001\n[9999 more lines; read on with offset 10002]\n")
    );
    let facts: FilesRead = context.result().ok().flatten().unwrap_or_default();
    let hashes: Vec<_> = facts.0.iter().map(|it| it.hash.clone()).collect();
    assert_eq!(hashes, [rig_core::tool::content_hash(long.as_bytes())]);
    let sent: Vec<usize> = sent.lines().filter_map(|n| n.trim().parse().ok()).collect();
    assert!(
        matches!(sent.as_slice(), [bytes] if *bytes < 200),
        "{sent:?}"
    );
    assert_eq!(
        short.ok().as_ref().and_then(ToolOutput::as_text),
        Some("two\n")
    );
}

/// A `read` of some lines of a file of at most [`crate::MAX_BYTES`] gets
/// the whole file in its one call, so an `edit` after it is one call too,
/// while a larger file is still sent only the lines asked.
#[test]
fn an_edit_after_a_read_of_some_lines_of_a_small_file_is_one_call() {
    let dir = scratch("slice-edit");
    let home = dir.join("home");
    let log = dir.join("calls.log");
    let small: String = (1..=400).map(|n| format!("let x{n} = {n};\n")).collect();
    std::fs::write(home.join("strata/src/lib.rs"), &small).ok();
    let bench = Remote::new("bench", counted(&home, &log), Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let seen = crate::Seen::default();
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let edit = Edit {
        root: Root::from(workspace),
        seen,
    };
    let file = "bench:~/strata/src/lib.rs";
    let (shown, _) = call(&read, ReadArgs::new(file).lines(200, 2));
    let read_calls = calls(&log);
    let (edited, _) = call(
        &edit,
        EditArgs::new(file, [Replacement::new("x200 = 200", "x200 = 0")]),
    );
    let edit_calls = calls(&log);
    let on_disk = std::fs::read_to_string(home.join("strata/src/lib.rs")).unwrap_or_default();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        shown.ok().as_ref().and_then(ToolOutput::as_text),
        Some("let x200 = 200;\nlet x201 = 201;\n[199 more lines; read on with offset 202]\n")
    );
    assert!(edited.is_ok(), "{edited:?}");
    assert!(on_disk.contains("let x200 = 0;\nlet x201"), "{on_disk}");
    assert_eq!((read_calls, edit_calls), (1, 1));
}

/// Reads sent all at once run at most [`super::CALLS_PER_HOST`] at a time
/// on their host, and every one is answered.
#[test]
fn a_host_runs_a_few_file_operations_at_once() {
    let dir = scratch("burst");
    let home = dir.join("home");
    let running = dir.join("running");
    std::fs::create_dir_all(&running).ok();
    for n in 0..8 {
        std::fs::write(home.join(format!("strata/src/{n}.rs")), format!("{n}\n")).ok();
    }
    let seen = dir.join("seen.log");
    let transport = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "touch \"$1/$$\"; sleep 0.2; ls \"$1\" | wc -l >> \"$2\"; rm \"$1/$$\"; \
         cd \"$0\" && HOME=\"$0\" exec sh -c \"$3\""
            .to_owned(),
        home.display().to_string(),
        running.display().to_string(),
        seen.display().to_string(),
    ];
    let bench = Remote::new("bench", transport, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let read = Read {
        root: Root::from(workspace),
        seen: crate::Seen::default(),
    };
    let shown: Vec<Option<String>> = std::thread::scope(|scope| {
        let reads: Vec<_> = (0..8)
            .map(|n| {
                let read = &read;
                scope.spawn(move || {
                    call(read, ReadArgs::new(format!("bench:~/strata/src/{n}.rs")))
                        .0
                        .ok()
                        .and_then(|shown| shown.as_text().map(str::to_owned))
                })
            })
            .collect();
        reads
            .into_iter()
            .map(|read| read.join().ok().flatten())
            .collect()
    });
    let most = std::fs::read_to_string(&seen)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.trim().parse::<usize>().ok())
        .max();
    std::fs::remove_dir_all(&dir).ok();
    let wanted: Vec<Option<String>> = (0..8).map(|n| Some(format!("{n}\n"))).collect();
    assert_eq!(shown, wanted);
    assert!(
        most.is_some_and(|most| most <= super::CALLS_PER_HOST),
        "{most:?}"
    );
}

/// A read whose transport failed (exit 255) or was killed, as a dropped
/// connection's is, is sent once more; a write never is: the file is
/// checked again instead, and when that fails too, its error says the
/// write may have happened.
#[cfg(unix)]
#[test]
fn a_failed_transport_is_tried_again_for_a_read_only() {
    let dir = scratch("again");
    let home = dir.join("home");
    let log = dir.join("calls.log");
    let failed = dir.join("failed");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    let mut shown = Vec::new();
    // The first call of each fails, as a connection the server dropped
    // does, and as one cut on this machine does.
    for fails in ["echo 'closed by peer' >&2; exit 255", "kill -9 $$"] {
        std::fs::remove_file(&failed).ok();
        let flaky = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!(
                "echo call >> \"$1\"; if [ ! -e \"$2\" ]; then touch \"$2\"; {fails}; fi; \
                 cd \"$0\" && HOME=\"$0\" exec sh -c \"$3\""
            ),
            home.display().to_string(),
            log.display().to_string(),
            failed.display().to_string(),
        ];
        let bench = Remote::new("bench", flaky, Launcher::default);
        let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
        let read = Read {
            root: Root::from(workspace),
            seen: crate::Seen::default(),
        };
        let (read, _) = call(&read, ReadArgs::new("bench:~/strata/src/lib.rs"));
        shown.push(read.ok().and_then(|read| read.as_text().map(str::to_owned)));
    }
    let read_calls = calls(&log);
    let down = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "echo call >> \"$0\"; echo 'closed by peer' >&2; exit 255".to_owned(),
        log.display().to_string(),
    ];
    let wrote = Remote::new("bench", down, Launcher::default)
        .and_then(|bench| bench.write(Path::new("~/strata/src/lib.rs"), b"fn new() {}\n"));
    let write_calls = calls(&log);
    let on_disk = std::fs::read_to_string(home.join("strata/src/lib.rs"));
    std::fs::remove_dir_all(&dir).ok();
    let old = Some("fn old() {}\n".to_owned());
    assert_eq!(shown, [old.clone(), old]);
    assert_eq!((read_calls, write_calls), (4, 3));
    let refused = wrote
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        refused.contains(
            "The file was checked again: that failed too (the transport to bench failed (exit \
             status 255): closed by peer (tried twice)), so the write may or may not have \
             happened; read the file before going on"
        ),
        "{refused}"
    );
    assert_eq!(on_disk.ok().as_deref(), Some("fn old() {}\n"));
}

/// A write whose transport dies mid-write, as a dropped link does, fails
/// naming the file and saying whether the write happened, from the file's
/// hash read there again: a write that was lost, and one that landed
/// before the transport was killed. The edit forgets the text it kept of
/// the file, so the next edit starts from the file itself (a read, then the
/// write).
#[cfg(unix)]
#[test]
fn a_write_cut_off_mid_way_says_whether_it_happened() {
    let mut said = Vec::new();
    let mut texts = Vec::new();
    let mut next_calls = Vec::new();
    for (name, dies) in [
        ("lost", "head -c 3 > /dev/null; exit 1"),
        (
            "landed",
            "cd \"$0\" && HOME=\"$0\" sh -c \"$3\"; kill -9 $$",
        ),
    ] {
        let dir = scratch(name);
        let home = dir.join("home");
        let log = dir.join("calls.log");
        let armed = dir.join("armed");
        std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
        let transport = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!(
                "echo call >> \"$1\"; if [ -e \"$2\" ]; then rm -f \"$2\"; {dies}; fi; \
                 cd \"$0\" && HOME=\"$0\" exec sh -c \"$3\""
            ),
            home.display().to_string(),
            log.display().to_string(),
            armed.display().to_string(),
        ];
        let bench = Remote::new("bench", transport, Launcher::default);
        let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
        let seen = crate::Seen::default();
        let read = Read {
            root: Root::from(workspace.clone()),
            seen: seen.clone(),
        };
        let edit = Edit {
            root: Root::from(workspace),
            seen,
        };
        let file = "bench:~/strata/src/lib.rs";
        let (shown, _) = call(&read, ReadArgs::new(file));
        std::fs::write(&armed, "").ok();
        let (cut_off, _) = call(&edit, EditArgs::new(file, [Replacement::new("old", "new")]));
        said.push(
            cut_off
                .err()
                .map(|error| error.to_string())
                .unwrap_or_default(),
        );
        texts.push(std::fs::read_to_string(home.join("strata/src/lib.rs")).unwrap_or_default());
        calls(&log);
        let (again, _) = call(
            &edit,
            EditArgs::new(file, [Replacement::new("fn", "pub fn")]),
        );
        next_calls.push(again.is_ok().then(|| calls(&log)));
        std::fs::remove_dir_all(&dir).ok();
        assert!(shown.is_ok());
    }
    let ended = [
        "the operation on bench ended with exit status 1 and said nothing",
        "the transport to bench was killed by SIGKILL (signal 9), which rig did not send and \
         said nothing",
    ];
    let found = [
        "it does not hold what this write sent, so the write may or may not have happened; \
         read the file before going on",
        "it holds what this write sent, so the write happened",
    ];
    let wanted: Vec<String> = ended
        .iter()
        .zip(found)
        .map(|(ended, found)| {
            format!(
                "bench:~/strata/src/lib.rs: the write failed: {ended}. The file was checked \
                 again: {found}"
            )
        })
        .collect();
    assert_eq!(said, wanted);
    assert_eq!(texts, ["fn old() {}\n", "fn new() {}\n"]);
    assert_eq!(next_calls, [Some(2), Some(2)]);
}

/// A command there stops when its call does, however the call ends: when
/// it times out, and when its transport is cut off from outside, as a
/// dropped connection's is. Its whole process group goes, not only the
/// process the transport started, and nothing is left running there.
#[cfg(unix)]
#[test]
fn a_command_there_stops_with_its_call() {
    use std::time::{Duration, Instant};

    let dir = scratch("stop");
    let home = dir.join("home");
    let child = home.join("child");
    // The other machine's side runs in a session of its own, as it does
    // behind `ssh`, so a signal to the transport here never reaches it; it
    // reads the transport's stdin, as `ssh` forwards it.
    let apart = |then: &str| {
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!("exec 3<&0; cd \"$0\" && HOME=\"$0\" setsid sh -c \"$1\" <&3 3<&- & {then}"),
            home.display().to_string(),
        ]
    };
    let mut ended = Vec::new();
    let mut left = Vec::new();
    for (transport, timeout) in [
        (apart("wait"), Some(1)),
        (apart("sleep 1; kill -9 $$"), None),
    ] {
        std::fs::remove_file(&child).ok();
        let bench = Remote::new("bench", transport, Launcher::default);
        let shell = Shell {
            workspace: Arc::new(Hosts::new(Arc::new(Local), bench)),
            ..Shell::default()
        };
        let mut args =
            ShellArgs::new("sleep 300 & echo $! > ~/child; echo started; wait").in_dir("bench:~");
        args.timeout_secs = timeout;
        let ran = futures::executor::block_on(shell.run(args));
        let output = ran.map(|ran| ran.output).unwrap_or_default();
        ended.push(split_status(&output).1.unwrap_or_default().to_owned());
        let pid = std::fs::read_to_string(&child).unwrap_or_default();
        let alive = || {
            std::process::Command::new("kill")
                .args(["-0", pid.trim()])
                .status()
                .is_ok_and(|status| status.success())
        };
        let started = Instant::now();
        while alive() && started.elapsed() < crate::process::STOP_GRACE * 3 {
            std::thread::sleep(Duration::from_millis(50));
        }
        left.push(!pid.trim().is_empty() && alive());
    }
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        ended.first().map(String::as_str),
        Some("[timed out after 1s and stopped, on bench too]")
    );
    assert!(
        ended.get(1).is_some_and(|it| it
            .starts_with("[killed by SIGKILL (signal 9), which this tool did not send")
            && it.ends_with(
                "It was the connection to bench, and the command there was stopped with it]"
            )),
        "{ended:?}"
    );
    assert_eq!(left, [false, false]);
}

/// A file in a remote's home, listed alone, is shown as the remote names
/// it, `~` and all, so a tool given it back reaches that file.
#[test]
fn a_remote_home_file_is_listed_as_named() {
    let dir = scratch("list");
    let home = dir.join("home");
    std::fs::write(home.join("notes.txt"), "remote\n").ok();
    let listed = Remote::new("solo", transport(&home), Launcher::default).map(|remote| {
        let list = List {
            root: Root::from(Arc::new(remote) as Arc<dyn Workspace>),
        };
        call(&list, ListArgs::new("~/notes.txt")).0
    });
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        listed.ok().and_then(Result::ok).as_deref(),
        Some("~/notes.txt\n")
    );
}

/// A failed batch read there names each file it was to read, so a search
/// says what it could not read rather than "No matches."; a file under a
/// directory there that may not be searched is not taken for missing.
#[cfg(unix)]
#[test]
fn what_could_not_be_read_there_is_not_taken_for_absent() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = scratch("unread");
    let home = dir.join("home");
    std::fs::write(home.join("strata/src/lib.rs"), "fn needle() {}\n").ok();
    // Every script that copies files aside, as a batch read does, fails.
    let mut refusing = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "case \"$1\" in *mktemp*) echo 'reads refused' >&2; exit 1;; esac; \
         cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\""
            .to_owned(),
    ];
    refusing.push(home.display().to_string());
    let bench = Remote::new("bench", refusing, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let search = Search {
        root: Root::from(workspace.clone()),
    };
    let (found, _) = call(&search, SearchArgs::new("needle").in_path("bench:~/strata"));
    let found = found.unwrap_or_default();
    assert!(
        found.starts_with(
            "No matches in the files read.\n[could not read 1 path, so it was not searched: \
             bench:~/strata/src/lib.rs ("
        ) && found.contains("reads refused"),
        "{found}"
    );
    let locked = home.join("locked");
    std::fs::create_dir_all(&locked).ok();
    std::fs::write(locked.join("a.txt"), "a\n").ok();
    let link = home.join("strata/link.txt");
    std::os::unix::fs::symlink("../locked/a.txt", &link).ok();
    std::fs::create_dir_all(locked.join("inner")).ok();
    std::os::unix::fs::symlink("locked/inner", home.join("hidden")).ok();
    // A link to a directory that may be searched hides nothing.
    std::os::unix::fs::symlink("strata", home.join("alias")).ok();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).ok();
    let hidden = std::fs::read(locked.join("a.txt")).is_err();
    let stat = workspace.stat(Path::new("bench:~/locked/a.txt"));
    let linked = workspace.stat(Path::new("bench:~/strata/link.txt"));
    let slashed = workspace.stat(Path::new("bench:~/hidden/"));
    let gone = workspace.stat(Path::new("bench:~/strata/gone/a.txt"));
    let aliased = workspace.stat(Path::new("bench:~/alias/gone.txt"));
    let all = crate::workspace::Listing::All;
    let listing = workspace.files(Path::new("bench:~/locked"), None, all);
    let missing = workspace.files(Path::new("bench:~/strata/gone"), None, all);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).ok();
    std::fs::remove_dir_all(&dir).ok();
    assert!(gone.is_ok_and(|gone| gone == crate::workspace::Stat::Missing));
    assert!(aliased.is_ok_and(|gone| gone == crate::workspace::Stat::Missing));
    let not_found = Some(std::io::ErrorKind::NotFound);
    assert_eq!(missing.err().map(|error| error.kind()), not_found);
    if hidden {
        assert_eq!(
            stat.err().map(|error| error.kind()),
            Some(std::io::ErrorKind::PermissionDenied)
        );
        // Nor a link there whose target such a directory hides.
        assert_eq!(
            linked.err().map(|error| error.kind()),
            Some(std::io::ErrorKind::PermissionDenied)
        );
        // Written with a trailing `/` too.
        assert_eq!(
            slashed.err().map(|error| error.kind()),
            Some(std::io::ErrorKind::PermissionDenied)
        );
        // A directory there that may not be entered is no missing one.
        let kind = listing.err().map(|error| error.kind());
        assert!(kind.is_some() && kind != not_found, "{kind:?}");
    }
}

/// A command that ran on a host, whose output is spilled on this machine,
/// says where a cut failure word is but gives no command for the spill
/// file, which a command there would not find.
#[cfg(unix)]
#[test]
fn a_cut_line_of_a_command_there_gives_no_command_for_the_spill_here() {
    let dir = scratch("spill");
    let bench = Remote::new("bench", transport(&dir.join("home")), Launcher::default);
    let shell = Shell {
        workspace: Arc::new(Hosts::new(Arc::new(Local), bench)),
        spill: Some(crate::Spill(dir.join("spill"))),
        ..Shell::default()
    };
    let command = "seq 1 1500; head -c 3000 /dev/zero | tr '\\0' x; echo ' FAILED'; seq 1 1500";
    let (ran, _) = call(&shell, ShellArgs::new(command).in_dir("bench:~"));
    let ran = ran.unwrap_or_default();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        ran.contains("[… cut at byte 300 of 3007; `FAILED` is at bytes 3002-3007]"),
        "{ran:.600}"
    );
}

/// Whether the process `pid` runs: there and not a zombie.
#[cfg(target_os = "linux")]
fn alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
        !stat
            .rsplit(')')
            .next()
            .unwrap_or_default()
            .trim_start()
            .starts_with('Z')
    })
}

/// Polls `future` once, as an executor that starts it does.
fn start<F: std::future::Future>(future: &mut std::pin::Pin<Box<F>>) -> bool {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    future.as_mut().poll(&mut context).is_ready()
}

/// Waits at most five seconds for `done`; whether it came.
fn soon(done: impl Fn() -> bool) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !done() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    done()
}

/// A write stopped while its transport is still on its way there, as Esc
/// stops a call, never lands, and its transport is gone.
#[cfg(target_os = "linux")]
#[test]
fn a_stopped_write_never_lands() {
    let dir = scratch("stopped");
    let home = dir.join("home");
    let pid = dir.join("transport.pid");
    let slow = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "echo $$ > \"$1\"; sleep 3; cd \"$0\" && HOME=\"$0\" exec sh -c \"$2\"".to_owned(),
        home.display().to_string(),
        pid.display().to_string(),
    ];
    let bench = Remote::new("bench", slow, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let mut writing = Box::pin(crate::blocking(move || {
        let late = Path::new("bench:~/late.txt");
        workspace
            .write(late, b"AFTER_STOP")
            .map_err(|error| rig_core::tool::ToolExecutionError::other(error.to_string()))
    }));
    assert!(!start(&mut writing));
    assert!(soon(|| pid.exists()));
    drop(writing);
    let transport = std::fs::read_to_string(&pid).ok();
    let transport = transport.and_then(|pid| pid.trim().parse::<u32>().ok());
    std::thread::sleep(std::time::Duration::from_secs(4));
    let landed = home.join("late.txt").exists();
    std::fs::remove_dir_all(&dir).ok();
    assert!(!landed, "the stopped write landed");
    assert!(transport.is_some_and(|pid| !alive(pid)));
}

/// Reads stopped while two run and a third waits for its turn on the
/// host, as Esc stops parallel calls: the third never starts.
#[cfg(unix)]
#[test]
fn a_read_queued_behind_a_stop_never_starts() {
    let dir = scratch("queued");
    let home = dir.join("home");
    let log = dir.join("calls.log");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    let slow = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "echo call >> \"$1\"; sleep 3; cd \"$0\" && HOME=\"$0\" exec sh -c \"$2\"".to_owned(),
        home.display().to_string(),
        log.display().to_string(),
    ];
    let bench = Remote::new("bench", slow, Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let started = || std::fs::read_to_string(&log).map_or(0, |log| log.lines().count());
    let read = || {
        let workspace = workspace.clone();
        Box::pin(crate::blocking(move || {
            let file = Path::new("bench:~/strata/src/lib.rs");
            workspace
                .read(file, 4096)
                .map_err(|error| rig_core::tool::ToolExecutionError::other(error.to_string()))
        }))
    };
    // Two take the host's turns, then the third waits for one.
    let mut running = [read(), read()];
    assert!(running.iter_mut().all(|read| !start(read)));
    assert!(soon(|| started() == super::CALLS_PER_HOST));
    let mut queued = read();
    assert!(!start(&mut queued));
    // Stopped while it waits, before the turns are given back.
    drop(queued);
    drop(running);
    std::thread::sleep(std::time::Duration::from_secs(4));
    let count = started();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(count, super::CALLS_PER_HOST);
}

/// A write whose input reaches the host cut short, as when its call is
/// stopped or the link drops while it is sent, never lands half written.
#[cfg(unix)]
#[test]
fn a_write_cut_short_never_lands() {
    let dir = scratch("short");
    let home = dir.join("home");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    let short = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "head -c 3 | (cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\")".to_owned(),
        home.display().to_string(),
    ];
    let wrote = Remote::new("bench", short, Launcher::default)
        .and_then(|bench| bench.write(Path::new("~/strata/src/lib.rs"), b"fn new() {}\n"));
    let on_disk = std::fs::read_to_string(home.join("strata/src/lib.rs"));
    std::fs::remove_dir_all(&dir).ok();
    assert!(wrote.is_err());
    assert_eq!(on_disk.ok().as_deref(), Some("fn old() {}\n"));
}

/// A host's transport starts under the policy of the moment, so one set
/// after the host was made, such as a sandbox's, holds from the next
/// operation on.
#[cfg(unix)]
#[test]
fn a_policy_set_later_holds_from_the_next_operation() {
    let dir = scratch("policy");
    let home = dir.join("home");
    let mark = dir.join("wrapped");
    std::fs::write(home.join("strata/src/lib.rs"), "fn old() {}\n").ok();
    let policy = Arc::new(std::sync::Mutex::new(Launcher::default()));
    let current = policy.clone();
    let bench = Remote::new("bench", transport(&home), move || {
        current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    });
    let Ok(bench) = bench else {
        return assert!(bench.is_ok());
    };
    let file = Path::new("~/strata/src/lib.rs");
    let before = bench.read(file, 4096).is_ok() && !mark.exists();
    let wrapper = ["sh", "-c", "touch \"$0\"; exec \"$@\""].map(String::from);
    let wrapper = wrapper.into_iter().chain([mark.display().to_string()]);
    *policy
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Launcher::default().wrapped(wrapper);
    let after = bench.read(file, 4096).is_ok() && mark.exists();
    std::fs::remove_dir_all(&dir).ok();
    assert!(before && after, "{before} {after}");
}

/// A write there, or an edit, of a link is refused, naming where it
/// points, and leaves the link and its target as they were: a remote path
/// is checked without following links, so following one would write where
/// no check looked.
#[cfg(unix)]
#[test]
fn a_write_there_to_a_link_is_refused() {
    let dir = scratch("link");
    let home = dir.join("home");
    std::fs::write(home.join("strata/src/target.rs"), "fn old() {}\n").ok();
    std::os::unix::fs::symlink("target.rs", home.join("strata/src/lib.rs")).ok();
    let bench = Remote::new("bench", transport(&home), Launcher::default);
    let workspace: Arc<dyn Workspace> = Arc::new(Hosts::new(Arc::new(Local), bench));
    let seen = crate::Seen::default();
    let read = Read {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let edit = Edit {
        root: Root::from(workspace.clone()),
        seen: seen.clone(),
    };
    let write = crate::Write {
        root: Root::from(workspace),
        seen,
    };
    let file = "bench:~/strata/src/lib.rs";
    let pub_fn = || EditArgs::new(file, [Replacement::new("fn", "pub fn")]);
    let (wrote, _) = call(&write, crate::WriteArgs::new(file, "fn new() {}\n"));
    let (edited, _) = call(&edit, pub_fn());
    let (shown, _) = call(&read, ReadArgs::new(file));
    let (edited_after_read, _) = call(&edit, pub_fn());
    let link = std::fs::symlink_metadata(home.join("strata/src/lib.rs"))
        .is_ok_and(|meta| meta.file_type().is_symlink());
    let target = std::fs::read_to_string(home.join("strata/src/target.rs")).ok();
    std::fs::remove_dir_all(&dir).ok();
    let said = [wrote.err(), edited.err(), edited_after_read.err()]
        .map(|error| error.map(|error| error.to_string()));
    assert!(link && shown.is_ok(), "the link was replaced: {said:?}");
    assert_eq!(target.as_deref(), Some("fn old() {}\n"));
    let refused = format!(
        "{file}: it is a link there to `target.rs`, which a write there does not follow; \
         write that file instead"
    );
    assert_eq!(
        said,
        [Some(refused.clone()), Some(refused.clone()), Some(refused)]
    );
}

/// A listing there in a git work tree holds only regular files there, as
/// one here does: not a file git still lists that was deleted, nor a
/// link, nor a scratch file of its own when the temporary directory there
/// is in the tree; and a listing git fails to give is an error, not an
/// empty one.
#[cfg(unix)]
#[test]
fn a_git_listing_there_holds_only_files_there() {
    use crate::workspace::Listing;
    let dir = scratch("git");
    let root = dir.join("home/strata");
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .output()
            .is_ok_and(|out| out.status.success())
    };
    for name in ["kept.rs", "gone.rs"] {
        std::fs::write(root.join(name), "fn f() {}\n").ok();
    }
    std::os::unix::fs::symlink("kept.rs", root.join("link.rs")).ok();
    let indexed = git(&["init", "-q"]) && git(&["add", "."]);
    // A command the repository's config names does not run.
    let ran = dir.join("ran");
    let monitor = format!("touch '{}'; false", ran.display());
    let monitored = git(&["config", "core.fsmonitor", &monitor]);
    std::fs::remove_file(root.join("gone.rs")).ok();
    let mut inside = transport(&dir.join("home"));
    if let Some(script) = inside.get_mut(2) {
        *script = format!("export TMPDIR=\"$0/strata\"; {script}");
    }
    let there = || {
        Remote::new("bench", inside.clone(), Launcher::default)
            .and_then(|bench| bench.files(&root, None, Listing::Visible))
    };
    let listed = there().map(|listed| listed.files);
    std::fs::write(root.join(".git/index"), b"broken").ok();
    let broken = there();
    let ran = ran.exists();
    std::fs::remove_dir_all(&dir).ok();
    assert!(indexed && monitored && !ran);
    assert_eq!(listed.ok(), Some(vec![root.join("kept.rs")]));
    assert!(broken.is_err(), "{broken:?}");
}

/// A name git gives that is not below the listed directory is not listed: a
/// tool may write the index it comes from.
#[test]
fn a_listing_there_holds_no_name_outside_the_directory() {
    use crate::workspace::Listing;

    let names = "printf '../secret\\0/etc/passwd\\0a/../../b\\0./../c\\0./d.rs\\0e.rs\\0'";
    let there = Remote::new("made", ["sh", "-c", names], Launcher::default);
    assert!(there.is_ok());
    let Ok(there) = there else {
        return;
    };
    for listing in [Listing::Visible, Listing::Hidden, Listing::All] {
        let listed = there.files(Path::new("~/base"), None, listing);
        let names = ["d.rs", "e.rs"].map(|name| Path::new("~/base").join(name));
        assert_eq!(listed.map(|it| it.files).ok(), Some(names.to_vec()));
    }
}

/// A batch read whose answer ends inside a file fails that file and every
/// one after it: the bytes that came are the file's, so a line of them
/// that reads as `m` does not say the next file is missing.
#[test]
fn a_batch_read_cut_inside_a_file_takes_no_bytes_for_the_next_files_line() {
    let cut = Remote::new("cut", ["sh", "-c", "printf '9\\nm\\n'"], Launcher::default);
    assert!(cut.is_ok());
    let Ok(cut) = cut else {
        return;
    };
    let read = cut.read_files(&[PathBuf::from("/a"), PathBuf::from("/b")], 1024);
    let failed = |file: &crate::workspace::Observation<Vec<u8>>| {
        matches!(file, crate::workspace::Observation::Failed(_))
    };
    assert_eq!(read.iter().map(failed).collect::<Vec<_>>(), [true, true]);
}

/// A remote host with neither `sha256sum` nor `shasum` refuses a guarded
/// `write_if` with `ErrorKind::Unsupported` instead of returning equal bytes
/// or writing unguarded.
#[cfg(unix)]
#[test]
fn a_remote_without_hash_tools_refuses_guarded_write_as_unsupported() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("rig-tools-nohash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let bin = dir.join("bin");
    let _ = std::fs::create_dir_all(&bin);
    for tool in ["sha256sum", "shasum"] {
        let stub = bin.join(tool);
        let _ = std::fs::write(&stub, "#!/bin/sh\nexit 127\n");
        let _ = std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755));
    }
    let path = dir.join("file.txt");
    let _ = std::fs::write(&path, "original\n");
    let wrap = format!("PATH='{}':\"$PATH\" eval \"$1\"", bin.display());
    let remote = Remote::new("nohash", ["sh", "-c", &wrap, "--"], Launcher::default);
    assert!(remote.is_ok());
    let Ok(remote) = remote else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let held = rig_core::tool::content_hash(b"original\n");
    let res = remote.write_if(&path, b"updated\n", Some(&held));
    let on_disk = std::fs::read_to_string(&path).ok();
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".rig-write."))
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        res.as_ref()
            .is_err_and(|err| err.kind() == std::io::ErrorKind::Unsupported),
        "{res:?}"
    );
    assert_eq!(on_disk.as_deref(), Some("original\n"));
    assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");
}

/// If the target file disappears after staging the temp file and before the
/// second hash check, `write_if` removes the `.rig-write.*` temp file and
/// reports `NotFound` rather than leaking it or reporting `Unsupported`.
#[cfg(unix)]
#[test]
fn a_remote_write_cleans_up_temp_file_when_target_vanishes_before_recheck() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("rig-tools-vanish-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let bin = dir.join("bin");
    let _ = std::fs::create_dir_all(&bin);
    let path = dir.join("file.txt");
    let _ = std::fs::write(&path, "original\n");
    let orig_path = std::env::var("PATH").unwrap_or_default();
    let cp_stub = bin.join("cp");
    let _ = std::fs::write(
        &cp_stub,
        format!(
            "#!/bin/sh\nPATH='{}' cp \"$@\" && rm -f '{}'\n",
            orig_path.replace('\'', "'\\''"),
            path.display().to_string().replace('\'', "'\\''"),
        ),
    );
    let _ = std::fs::set_permissions(&cp_stub, std::fs::Permissions::from_mode(0o755));
    let wrap = format!("PATH='{}':\"$PATH\" eval \"$1\"", bin.display());
    let remote = Remote::new("vanish", ["sh", "-c", &wrap, "--"], Launcher::default);
    assert!(remote.is_ok());
    let Ok(remote) = remote else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let held = rig_core::tool::content_hash(b"original\n");
    let res = remote.write_if(&path, b"updated\n", Some(&held));
    let target_exists = path.exists();
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".rig-write."))
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        res.as_ref()
            .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound),
        "{res:?}"
    );
    assert!(!target_exists);
    assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");
}

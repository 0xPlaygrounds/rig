//! A session process that is killed, and a power cut, while a tool writes.

use super::*;
use std::process::{Command, Stdio};

/// The directory of the session, in the process that is to be killed.
const HOME: &str = "NODES_KILLED_SESSION";
/// Set where that process ends by itself once the tool wrote.
const TRACED: &str = "NODES_TRACED_SESSION";

fn open(dir: &Path, model: &Model<MockScript, MockRuntime>, runs: &Runs) -> (Running, DirStore) {
    open_with(dir, model, runs, &["laptop", "tablet", "phone"])
}

/// The same, where only the machines `known` are still let in.
fn open_with(
    dir: &Path,
    model: &Model<MockScript, MockRuntime>,
    runs: &Runs,
    known: &[&str],
) -> (Running, DirStore) {
    let store = need(DirStore::open(dir.join("session")).ok(), "no store");
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(SessionStore::new(store.clone()))
        .insert_resource(Ledger(dir.join("ledger")));
    (Running::boot_with((app, wakes), model, runs, known), store)
}

fn ledger(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("ledger")).unwrap_or_default()
}

/// Opens it again: the write is uncertain to all, is not done again, and the
/// agent goes on.
fn goes_on(dir: &Path) {
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here again")]);
    let (mut running, _) = open(dir, &model, &Runs::default());
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain], "{rows:#?}");
    assert_eq!(requests(&model), 0, "the restart asked the model");
    running.take(submit("1", "go"));
    running.take(submit("2", "are you there"));
    running.says("here again");
    assert!(told(&model).contains(UNCERTAIN), "{}", told(&model));
    assert_eq!(ledger(dir), "X");
    assert_eq!(requests(&model), 1);
}

/// Does nothing but in the child of the test below, which never ends.
#[test]
fn child() {
    let Some(dir) = std::env::var_os(HOME) else {
        return;
    };
    let (mut running, _) = open(Path::new(&dir), &calling("write"), &Runs::default());
    running.take(submit("1", "go"));
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(120) {
        running.app.update();
        if std::env::var_os(TRACED).is_some() && !ledger(Path::new(&dir)).is_empty() {
            std::process::exit(0);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test kills this process itself, which no session owns"
)]
fn a_killed_process_leaves_an_uncertain_write_and_repeats_nothing() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let program = need(std::env::current_exe().ok(), "no program");
    let child = Command::new(program)
        .args(["--exact", "tests::killed::child", "--nocapture"])
        .env(HOME, dir.path())
        .stdout(Stdio::null())
        .spawn();
    let mut child = need(child.ok(), "the session did not start");
    let began = Instant::now();
    while ledger(dir.path()).is_empty() && began.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // SIGKILL: nothing in it runs again.
    let killed = child.kill();
    let status = child.wait();
    assert_eq!(ledger(dir.path()), "X", "it did not write");
    assert!(killed.is_ok());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.ok().and_then(|status| status.signal()), Some(9));
    }
    goes_on(dir.path());
}

#[test]
fn a_power_cut_loses_neither_the_command_nor_the_start_of_the_write() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (mut running, store) = open(dir.path(), &calling("write"), &Runs::default());
    running.take(submit("1", "go"));
    let began = Instant::now();
    while ledger(dir.path()).is_empty() && began.elapsed() < Duration::from_secs(20) {
        running.app.update();
    }
    drop(running);
    cut_power(&store);
    goes_on(dir.path());
}

/// Three machines write while a server of tools is still coming, so no agent took
/// that in yet. One is taken out right before the power is cut, and one after. What
/// the third was told is accepted is there once, and nothing of the others.
#[test]
fn a_power_cut_keeps_what_was_confirmed_while_the_tools_come() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let model = calling("work");
    let (mut running, store) = open(dir.path(), &model, &Runs::default());
    wait_for_tools(&mut running.app);
    let server = (Name::new("mcp:files"), Starting);
    running.app.world_mut().spawn(server);
    let from = |peer: &str| submit("1", &format!("from the {peer}"));
    for peer in ["laptop", "tablet", "phone"] {
        let taken = running.ask_as(peer, from(peer));
        assert!(matches!(taken, Reply::Accepted { .. }), "{peer}: {taken:?}");
    }
    let mut gone = running.client().remove("phone");
    running.app.update();
    assert_eq!(gone.try_recv(), Ok(()));
    assert_eq!(requests(&model), 0, "it did not wait");
    drop(running);
    cut_power(&store);

    // The phone is known still: what it sent is gone from the disk.
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here again")]);
    let known = ["laptop", "phone"];
    let (mut running, _) = open_with(dir.path(), &model, &Runs::default(), &known);
    let all = ["laptop", "tablet", "phone"].map(|peer| format!("from the {peer}"));
    let has = |rows: &[Row], text: &str| rows.iter().filter(|row| row.text == text).count();
    let there = |rows: &[Row]| all.each_ref().map(|text| has(rows, text));
    let rows = running.rows();
    assert_eq!(there(&rows), [1, 0, 0], "{rows:#?}");
    // Sent again it is known, and is not there twice.
    running.take(from("laptop"));
    assert_eq!(there(&running.rows()), [1, 0, 0]);
    assert_eq!(requests(&model), 0, "the restart asked the model");
    running.take(submit("3", "go on"));
    let rows = running.says("here again");
    assert_eq!(there(&rows), [1, 0, 0], "{rows:#?}");
    let told = told(&model);
    let told = all.each_ref().map(|text| told.contains(text.as_str()));
    assert_eq!(told, [true, false, false]);
}

/// Holds each call of the agent `second` until the first has the command `2`.
fn hold_second(
    new: Query<(Entity, &ForAgent), Added<ToolRequest>>,
    agents: Query<&AgentId>,
    mut commands: Commands,
) {
    for (call, of) in &new {
        if agents.get(of.0).is_ok_and(|id| id.0 == "second") {
            commands.spawn(HoldOf(call));
        }
    }
}

fn let_second_go(
    agents: Query<&Conversation>,
    holds: Query<Entity, With<HoldOf>>,
    mut commands: Commands,
) {
    if agents.iter().any(|it| taken(it, "laptop", "2").is_some()) {
        for hold in &holds {
            commands.entity(hold).despawn();
        }
    }
}

/// A busy agent is sent a message in the very frame in which a tool of another
/// agent starts, which saves the receipt before the words are.
#[test]
fn a_power_cut_keeps_the_words_when_another_tool_started_between() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (mut running, store) = open(dir.path(), &calling("hang"), &Runs::default());
    let first = running.agent.clone();
    let connection = need(connect(&calling("write")), "no model");
    let second = (AgentId("second".into()), connection);
    spawn_root(running.app.world_mut(), second);
    running
        .app
        .add_systems(AgentPass, hold_second.in_set(Stage::Gate))
        .add_systems(PreUpdate, let_second_go.after(answer));
    for agent in [first.as_str(), "second"] {
        running.agent = agent.to_owned();
        running.take(submit("1", "go"));
    }
    running.until("held call", |rows| statuses(rows) == [CallStatus::Waiting]);
    running.agent.clone_from(&first);
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    assert_eq!(ledger(dir.path()), "");
    let waits = Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: "2".into(),
        text: "for later".into(),
        from: Origin::Person,
        queue: true,
    };
    running.take(waits.clone());
    assert_eq!(ledger(dir.path()), "X", "the other tool did not start");
    drop(running);
    cut_power(&store);

    let model = calling("work");
    let (mut running, _) = open(dir.path(), &model, &Runs::default());
    running.agent = first;
    let has = |rows: &[Row]| rows.iter().filter(|row| row.text == "for later").count();
    let rows = running.rows();
    assert_eq!(has(&rows), 1, "{rows:#?}");
    running.take(waits);
    assert_eq!(has(&running.rows()), 1);
}

/// A stop that was accepted is there after the power was cut, and so is not
/// done to a later turn.
#[test]
fn a_power_cut_loses_no_accepted_stop() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (mut running, store) = open(dir.path(), &calling("hang"), &Runs::default());
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let mut reader = running.reader();
    running.follow(&mut reader);
    let stop = Op::Cancel {
        id: "2".into(),
        turn: reader.turn().unwrap_or(u64::MAX),
    };
    running.take(stop.clone());
    drop(running);
    cut_power(&store);

    let model = calling("hang");
    let (mut running, _) = open(dir.path(), &model, &Runs::default());
    let rows = running.rows();
    assert!(
        rows.iter().any(|row| row.text.contains("the user stopped")),
        "{rows:#?}"
    );
    running.take(submit("3", "again"));
    running.until("another call", |rows| {
        statuses(rows) == [CallStatus::Uncertain, CallStatus::Running]
    });
    running.take(stop);
    running.app.update();
    assert_eq!(
        statuses(&running.rows()),
        [CallStatus::Uncertain, CallStatus::Running]
    );
}

/// Leaves on the disk only what the store says is synced.
fn cut_power(store: &DirStore) {
    for (path, kept) in store.unsynced() {
        let cut = match kept {
            0 => std::fs::remove_file(&path),
            kept => std::fs::File::options()
                .write(true)
                .open(&path)
                .and_then(|file| file.set_len(kept)),
        };
        println!("cut {} to {kept}: {cut:?}", path.display());
    }
}

/// What the kernel was asked to do with the files, by `strace`, and so what was
/// on the disk as the tool wrote. Nothing of it is the store's own word.
#[derive(Default)]
struct Disk {
    /// How long each file is, and how much of it was synced.
    files: BTreeMap<String, (u64, u64)>,
    /// The names that are there, and those that outlive a power cut.
    names: std::collections::BTreeSet<String>,
    kept: std::collections::BTreeSet<String>,
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

impl Disk {
    /// Plays the trace up to the first write of the tool.
    fn of(trace: &str) -> Self {
        let mut disk = Self::default();
        let mut unfinished = BTreeMap::new();
        for line in trace.lines() {
            let Some((thread, call)) = line.trim_start().split_once(' ') else {
                continue;
            };
            let call = call.trim_start();
            if let Some((start, _)) = call.split_once("<unfinished") {
                unfinished.insert(thread, start.to_owned());
                continue;
            }
            let call = match call.split_once("resumed>") {
                Some((_, end)) => unfinished.remove(thread).unwrap_or_default() + end,
                None => call.to_owned(),
            };
            if disk.does(&call) {
                break;
            }
        }
        disk
    }

    /// Whether this was the write of the tool.
    fn does(&mut self, call: &str) -> bool {
        let Some((what, done)) = call.rsplit_once(" = ") else {
            return false;
        };
        let done = done.split(['<', ' ']).next().unwrap_or_default();
        let Ok(done) = done.parse::<u64>() else {
            return false;
        };
        let name = what.split('(').next().unwrap_or_default();
        let quoted: Vec<_> = what.split('"').skip(1).step_by(2).collect();
        let open = what
            .split_once('<')
            .and_then(|(_, rest)| rest.split_once('>'));
        let open = open.map_or("", |(path, _)| path).to_owned();
        match (name, quoted.as_slice()) {
            ("write" | "writev" | "pwrite64", _) if open.ends_with("/ledger") => return true,
            ("write" | "writev" | "pwrite64", _) => {
                if let Some((len, _)) = self.files.get_mut(&open) {
                    *len += done;
                }
            }
            ("fsync" | "fdatasync", _) => {
                if let Some((len, synced)) = self.files.get_mut(&open) {
                    *synced = *len;
                }
                let names = self.names.iter().filter(|name| parent(name) == open);
                self.kept.extend(names.cloned());
            }
            ("openat", [path, ..]) if what.contains("O_CREAT") => {
                self.names.insert((*path).to_owned());
                self.files.entry((*path).to_owned()).or_default();
            }
            ("mkdir" | "mkdirat", [path, ..]) => {
                self.names.insert((*path).to_owned());
            }
            ("rename" | "renameat" | "renameat2", [from, to]) => {
                if let Some(file) = self.files.remove(*from) {
                    self.files.insert((*to).to_owned(), file);
                }
                self.names.remove(*from);
                self.names.insert((*to).to_owned());
            }
            _ => {}
        }
        false
    }

    /// Leaves in `dir` what was on the disk. How many files are left.
    fn cut(&self, dir: &Path) -> usize {
        let root = dir.to_string_lossy();
        let mut left = 0;
        for (path, (len, synced)) in &self.files {
            if !path.starts_with(&*root) || path.ends_with("/ledger") {
                continue;
            }
            let above = std::iter::successors(Some(path.as_str()), |path| Some(parent(path)));
            let mut above = above.take_while(|path| path.len() > root.len());
            let named = above.all(|name| self.kept.contains(name));
            println!("{path}: {synced} of {len} bytes synced, its name: {named}");
            if named {
                left += 1;
                let file = std::fs::File::options().write(true).open(path);
                assert!(file.and_then(|file| file.set_len(*synced)).is_ok());
            } else if Path::new(path).exists() {
                assert!(std::fs::remove_file(path).is_ok());
            }
        }
        left
    }
}

/// The same as the power cut above, by what the kernel saw.
#[test]
#[ignore = "needs strace"]
#[allow(
    clippy::disallowed_methods,
    reason = "a test traces this process itself, which no session owns"
)]
fn what_the_kernel_was_told_to_sync_is_enough_after_a_power_cut() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let traced = need(tempfile::tempdir().ok(), "no directory");
    let traced = traced.path().join("trace");
    let program = need(std::env::current_exe().ok(), "no program");
    let calls = "trace=write,writev,pwrite64,fsync,fdatasync,openat,mkdir,mkdirat,rename,\
                 renameat,renameat2";
    let ran = Command::new("strace")
        .args(["-f", "-y", "-qq", "-s", "4096", "-e", calls, "-o"])
        .arg(&traced)
        .arg(program)
        .args(["--exact", "tests::killed::child", "--nocapture"])
        .env(HOME, dir.path())
        .env(TRACED, "1")
        .stdout(Stdio::null())
        .status();
    assert!(ran.is_ok_and(|status| status.success()));
    assert_eq!(ledger(dir.path()), "X", "it did not write");
    let trace = std::fs::read_to_string(&traced).unwrap_or_default();

    // Had nothing been synced, nothing would be left, so this can fail.
    let calls = trace.lines().filter(|line| !line.contains("sync"));
    let none = Disk::of(&calls.collect::<Vec<_>>().join("\n"));
    assert!(none.kept.is_empty() && !none.files.is_empty());

    assert!(Disk::of(&trace).cut(dir.path()) > 0);
    goes_on(dir.path());
}

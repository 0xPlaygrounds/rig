//! A session that goes on without the links, as another Rig has them, or who is
//! paired cannot be read.

use super::*;
use rig_harness::harness_protocol::Home;
use rig_harness::host::launcher::Refused;
use rig_harness_test_support::app_in;

/// As `RigNodePlugin` is without the links.
struct Ordinary(std::path::PathBuf);

impl Plugin for Ordinary {
    fn build(&self, app: &mut App) {
        systems(app);
    }

    fn finish(&self, app: &mut App) {
        go_on_apart(app, self.0.clone());
    }
}

/// Goes on at the machine with the session of `app`, where the person says something
/// once `meanwhile` was done. How often the model is told what the laptop sent, and
/// the tablet. None if it does not open.
fn goes_on(app: (App, Wakes<()>), node: &Path, meanwhile: impl FnOnce()) -> Option<[usize; 2]> {
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here again")]);
    let plugin = Ordinary(node.to_owned());
    let mut running = Running::boot_as(app, &model, &Runs::default(), plugin);
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(&model), 0, "the restart asked the model");
    meanwhile();
    let agent = running.entity();
    let message = Deliver::new(agent, "go on", DeliveryMode::Steer);
    running.app.world_mut().trigger(message);
    if let Some(Refused(why)) = running.app.world().get_resource() {
        for part in ["self/peers", "Nothing is lost", "Repair", "move"] {
            assert!(why.contains(part), "{part}: {why}");
        }
        for _ in 0..50 {
            running.app.update();
        }
        assert_eq!(requests(&model), 0, "it went on");
        return None;
    }
    let began = Instant::now();
    while requests(&model) == 0 {
        running.app.update();
        assert!(began.elapsed() < Duration::from_secs(20), "no request");
        std::thread::sleep(Duration::from_millis(1));
    }
    let told = told(&model);
    let count = |peer| told.matches(&format!("from the {peer}")).count();
    Some(["laptop", "tablet"].map(count))
}

/// Has the session of `app` end with a message of the laptop and one of the tablet
/// waiting.
fn ends(app: (App, Wakes<()>)) {
    let known = ["laptop", "tablet"];
    let mut running = Running::boot_with(app, &calling("hang"), &Runs::default(), &known);
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for peer in known {
        let waits = Op::Submit {
            id: "2".into(),
            text: format!("from the {peer}"),
            from: Origin::Person,
            queue: true,
        };
        let taken = running.ask_as(peer, waits);
        assert!(matches!(taken, Reply::Accepted { .. }));
    }
}

pub(super) fn ended() -> MemoryStore {
    let store = MemoryStore::default();
    ends(app_on(&store));
    store
}

/// A machine that is paired with both, in `home` of this folder, and nobody has
/// the links. Each pairing is named as its machine.
struct Paired {
    dir: tempfile::TempDir,
    runtime: Runtime,
    /// The file that says who is paired.
    file: String,
}

impl Paired {
    fn new() -> Self {
        let dir = need(tempfile::tempdir().ok(), "no directory");
        let runtime = need(Runtime::new().ok(), "no runtime");
        let mut this = Self {
            dir,
            runtime,
            file: String::new(),
        };
        let pins = ["laptop", "tablet"].map(|name| {
            let id = this.ended(name);
            json!([name, {"id": id, "pairing": name, "added": "2027-01-01", "complete": true}])
        });
        this.ended("home");
        this.file = json!(pins).to_string();
        this.readable(true);
        this
    }

    fn home(&self) -> std::path::PathBuf {
        self.dir.path().join("home")
    }

    fn readable(&self, readable: bool) {
        let text: &str = if readable { &self.file } else { "broken" };
        assert!(std::fs::write(self.home().join("self/peers"), text).is_ok());
    }

    /// Takes the links, as another Rig does.
    fn open(&self, name: &str) -> PairedNode {
        let dir = self.dir.path().join(name);
        let opened = self.runtime.block_on(PairedNode::open(&dir, name));
        need(opened.ok(), "no node")
    }

    /// The same, and gives them back. Its id.
    fn ended(&self, name: &str) -> String {
        let node = self.open(name);
        self.runtime.block_on(node.close());
        node.id()
    }
}

/// Another Rig has the links and takes the tablet out, while the session is closed
/// or while it is open: only the laptop's message is brought to the model.
#[test]
fn a_session_without_the_links_drops_what_a_removed_machine_sent() {
    for open in [false, true] {
        let (store, paired) = (ended(), Paired::new());
        let other = paired.open("home");
        let remove = || {
            let gone = other.unpair("tablet");
            assert_eq!(gone.ok().as_deref(), Some("tablet"));
        };
        let told = if open {
            goes_on(app_on(&store), &paired.home(), remove)
        } else {
            remove();
            goes_on(app_on(&store), &paired.home(), || {})
        };
        assert_eq!(told, Some([1, 0]), "while it is open: {open}");
    }
}

/// Every file below `dir`, with what is in it.
fn files(dir: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            all.extend(files(&path));
        } else {
            all.insert(path.clone(), std::fs::read(path).unwrap_or_default());
        }
    }
    all
}

/// The session does not open while who is paired cannot be read, and nothing of it
/// changes. Once the file is repaired it has both messages, once each. With the
/// folder moved away nobody is paired, and they are dropped.
#[test]
fn a_session_opens_only_if_who_is_paired_can_be_read() {
    for repaired in [true, false] {
        let paired = Paired::new();
        let dir = need(tempfile::tempdir().ok(), "no directory");
        // Opened by the harness before the plugins are asked, as in a real start.
        let home = Home::at(dir.path());
        let (id, session) = need(home.new_session().ok(), "no session");
        let app = || app_in(&home, &id);
        ends(app());
        let before = files(session.path());
        assert!(before.len() > 1, "{:?}", before.keys());
        paired.readable(false);
        for _ in 0..2 {
            assert_eq!(goes_on(app(), &paired.home(), || {}), None, "it opened");
            let now = files(session.path());
            let all = before.keys().chain(now.keys());
            let changed: Vec<_> = all.filter(|it| before.get(*it) != now.get(*it)).collect();
            assert!(changed.is_empty(), "it changed {changed:?}");
        }
        if repaired {
            paired.readable(true);
        } else {
            let own = paired.home().join("self");
            assert!(std::fs::rename(own, paired.home().join("away")).is_ok());
        }
        let wanted = if repaired { [1, 1] } else { [0, 0] };
        let told = goes_on(app(), &paired.home(), || {});
        assert_eq!(told, Some(wanted), "repaired: {repaired}");
    }
}

/// A session that cannot be read now is not taken for one without messages.
#[test]
fn a_session_that_cannot_be_read_is_not_an_empty_one() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let store = need(DirStore::open(dir.path()).ok(), "no store");
    let mut world = World::new();
    assert!(matches!(has_others(&world), Ok(false)), "nothing is saved");
    world.insert_resource(SessionStore::new(store));
    assert!(matches!(has_others(&world), Ok(false)), "it is new");
    let logs = dir.path().join("logs");
    assert!(std::fs::create_dir_all(&logs).is_ok());
    assert!(std::fs::write(logs.join("one.jsonl"), "broken\nand more\n").is_ok());
    assert!(has_others(&world).is_err());
}

/// What was read as it started stays valid: a file that breaks is no removal.
#[test]
fn a_file_that_breaks_while_the_session_runs_changes_nothing() {
    let (store, paired) = (ended(), Paired::new());
    let breaks = || paired.readable(false);
    let told = goes_on(app_on(&store), &paired.home(), breaks);
    assert_eq!(told, Some([1, 1]));
}

/// The first message of a session is taken while its tools are still coming. The
/// session is found by then, as by `rig node start -r`, and has it.
#[test]
fn a_session_is_found_once_its_first_message_is_accepted() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let home = Home::at(dir.path());
    let (id, _) = need(home.new_session().ok(), "no session");
    let model = calling("work");
    let known = ["laptop"];
    let mut running = Running::boot_with(app_in(&home, &id), &model, &Runs::default(), &known);
    wait_for_tools(&mut running.app);
    let server = (Name::new("mcp:files"), Starting);
    running.app.world_mut().spawn(server);
    running.app.update();
    assert!(
        home.find(id.as_str()).is_err(),
        "there is nothing in it yet"
    );
    running.take(submit("1", "the first"));
    assert!(home.find(id.as_str()).is_ok(), "it is lost");
    assert_eq!(requests(&model), 0);
    drop(running);

    let mut running = Running::boot_with(app_in(&home, &id), &model, &Runs::default(), &known);
    let rows = running.rows();
    let first = rows.iter().filter(|row| row.text == "the first").count();
    assert_eq!(first, 1, "{rows:#?}");
    assert!(
        home.find(id.as_str()).is_ok(),
        "it is lost after the restart"
    );
}

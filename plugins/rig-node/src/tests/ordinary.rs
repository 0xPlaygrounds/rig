//! A session that goes on without the links, as another Rig has them, or nobody
//! can say who is paired.

use super::*;
use rig_harness::harness_protocol::Home;
use rig_harness_test_support::app_in;

/// As `RigNodePlugin` is without the links.
struct Ordinary(std::path::PathBuf);

impl Plugin for Ordinary {
    fn build(&self, app: &mut App) {
        systems(app);
    }

    fn finish(&self, app: &mut App) {
        without_links(app, self.0.clone());
    }
}

/// Goes on with the session in `store` at the machine, where the person says
/// something once `meanwhile` was done. Whether the model is told what the laptop
/// sent, and what the tablet did.
fn goes_on(store: &MemoryStore, node: &Path, meanwhile: impl FnOnce()) -> [bool; 2] {
    let model: Scripted = Model::from_stream_turns([reply("here again")]);
    let plugin = Ordinary(node.to_owned());
    let mut running = Running::boot_as(app_on(store), &model, &Runs::default(), plugin);
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(&model), 0, "the restart asked the model");
    meanwhile();
    let agent = running.entity();
    let world = running.app.world_mut();
    world.trigger(Deliver::new(agent, "go on", DeliveryMode::Steer));
    let began = Instant::now();
    loop {
        running.app.update();
        let conversation = running.app.world().get::<Conversation>(agent);
        let said = conversation.map(|it| format!("{:?}", it.messages()));
        if said.is_some_and(|said| said.contains("here again")) {
            let told = told(&model);
            return ["laptop", "tablet"].map(|it| told.contains(&format!("from the {it}")));
        }
        assert!(began.elapsed() < Duration::from_secs(20), "no answer");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A session that ended with a message of the laptop and one of the tablet waiting.
fn ended() -> MemoryStore {
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &calling("hang"), &Runs::default());
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for peer in ["laptop", "tablet"] {
        let waits = Op::Submit {
            id: "2".into(),
            text: format!("from the {peer}"),
            from: Origin::Person,
            queue: true,
        };
        let taken = running.ask_as(peer, waits);
        assert!(matches!(taken, Reply::Accepted { .. }));
    }
    store
}

/// A machine that is paired with both, in `home` of this folder, and nobody has
/// the links. Each pairing is named as its machine.
struct Paired {
    dir: tempfile::TempDir,
    runtime: Runtime,
}

impl Paired {
    fn new() -> Self {
        let dir = need(tempfile::tempdir().ok(), "no directory");
        let runtime = need(Runtime::new().ok(), "no runtime");
        let this = Self { dir, runtime };
        let pins = ["laptop", "tablet"].map(|name| {
            let id = this.ended(name);
            json!([name, {"id": id, "pairing": name, "added": "2027-01-01", "complete": true}])
        });
        this.ended("home");
        this.says(&json!(pins).to_string());
        this
    }

    fn home(&self) -> std::path::PathBuf {
        self.dir.path().join("home")
    }

    /// Puts `text` in the file that says who is paired.
    fn says(&self, text: &str) {
        assert!(std::fs::write(self.home().join("self/peers"), text).is_ok());
    }

    /// Takes the links, as another Rig does.
    fn open(&self, name: &str) -> PairedNode {
        let opened = PairedNode::open(&self.dir.path().join(name), name);
        need(self.runtime.block_on(opened).ok(), "no node")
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
            goes_on(&store, &paired.home(), remove)
        } else {
            remove();
            goes_on(&store, &paired.home(), || {})
        };
        assert_eq!(told, [true, false], "while it is open: {open}");
    }
}

/// While nobody can read who is paired, nothing of another machine is asked about,
/// over more than one start, and all of it is kept.
#[test]
fn a_session_holds_back_what_it_cannot_judge() {
    let (store, paired) = (ended(), Paired::new());
    let file = std::fs::read_to_string(paired.home().join("self/peers"));
    paired.says("broken");
    for _ in 0..2 {
        assert_eq!(goes_on(&store, &paired.home(), || {}), [false, false]);
    }
    paired.says(&file.unwrap_or_default());
    assert_eq!(goes_on(&store, &paired.home(), || {}), [true, true]);

    // It becomes unreadable while they wait.
    let store = ended();
    let breaks = || paired.says("broken");
    assert_eq!(goes_on(&store, &paired.home(), breaks), [false, false]);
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

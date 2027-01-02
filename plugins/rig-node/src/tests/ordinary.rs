//! A session that goes on without the links, as another Rig has them, or who is
//! paired cannot be read.

use super::*;
use rig_harness::harness_protocol::Home;
use rig_harness::rig_core::message::UserContent;
use rig_harness_test_support::app_in;
use rig_nodes::PairedNode;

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

/// Opens the session of `app` again at the machine, and asks nothing of the model.
fn opened(app: (App, Wakes<()>), node: &Path, model: &Model<MockScript, MockRuntime>) -> Running {
    let plugin = Ordinary(node.to_owned());
    let mut running = Running::boot_as(app, model, &Runs::default(), plugin);
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(model), 0, "the restart asked the model");
    running
}

/// The person says something at the machine. How often the model is told then what the
/// laptop sent, and the tablet.
fn goes_on(running: &mut Running, model: &Model<MockScript, MockRuntime>) -> [usize; 2] {
    let (agent, before) = (running.entity(), requests(model));
    let message = Deliver::new(agent, "go on", DeliveryMode::Steer);
    running.app.world_mut().trigger(message);
    let began = Instant::now();
    while requests(model) == before || running.app.world().get::<ActiveTurn>(agent).is_some() {
        running.app.update();
        assert!(began.elapsed() < Duration::from_secs(20), "no answer");
        std::thread::sleep(Duration::from_millis(1));
    }
    let told = serde_json::to_string(&model.requests().last()).unwrap_or_default();
    ["laptop", "tablet"].map(|peer| told.matches(&format!("from the {peer}")).count())
}

fn answers() -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns([reply("here again"), reply("and again")])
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
            attached: Vec::new(),
            continues: None,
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
pub(crate) struct Paired {
    dir: tempfile::TempDir,
    runtime: Runtime,
    /// The file that says who is paired.
    file: String,
}

impl Paired {
    pub(crate) fn new() -> Self {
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

    pub(crate) fn home(&self) -> std::path::PathBuf {
        self.dir.path().join("home")
    }

    fn readable(&self, readable: bool) {
        let text: &str = if readable { &self.file } else { "broken" };
        assert!(std::fs::write(self.home().join("self/peers"), text).is_ok());
    }

    /// Takes the links, as another Rig does.
    pub(crate) fn open(&self, name: &str) -> PairedNode {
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
        let model = answers();
        if !open {
            remove();
        }
        let mut running = opened(app_on(&store), &paired.home(), &model);
        if open {
            remove();
        }
        let told = goes_on(&mut running, &model);
        assert_eq!(told, [1, 0], "while it is open: {open}");
    }
}

/// While who is paired cannot be read, as just after another Rig took a machine out,
/// nobody knows whether what waits may still be taken. So it waits on, and is lost no
/// more than it is taken. With the folder moved away nobody is paired.
#[test]
fn what_waits_is_neither_taken_nor_lost_while_who_is_paired_cannot_be_read() {
    for (open, repaired) in [(false, true), (true, true), (false, false)] {
        let (store, paired, model) = (ended(), Paired::new(), answers());
        if !open {
            paired.readable(false);
        }
        let mut running = opened(app_on(&store), &paired.home(), &model);
        paired.readable(false);
        assert_eq!(goes_on(&mut running, &model), [0, 0], "nobody knows");
        // Not by a restart either.
        drop(running);
        let model = answers();
        let mut running = opened(app_on(&store), &paired.home(), &model);
        if repaired {
            paired.readable(true);
        } else {
            let own = paired.home().join("self");
            assert!(std::fs::rename(own, paired.home().join("away")).is_ok());
        }
        let wanted = if repaired { [1, 1] } else { [0, 0] };
        let told = goes_on(&mut running, &model);
        assert_eq!(told, wanted, "open: {open}, repaired: {repaired}");
    }
}

/// The first message of a session is taken while its tools are still coming. The
/// session is found by then, as by `rig -r`, and has it.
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

/// A message that no agent had accepted when the session died waits as any other does.
#[test]
fn a_message_that_was_only_promised_waits_for_who_is_paired() {
    let (store, paired) = (MemoryStore::default(), Paired::new());
    let mut running = Running::start(&store, &calling("work"), &Runs::default());
    wait_for_tools(&mut running.app);
    let server = (Name::new("mcp:files"), Starting);
    running.app.world_mut().spawn(server);
    running.app.update();
    running.take(submit("1", "from the laptop"));
    drop(running);
    paired.readable(false);
    let model = answers();
    let mut running = opened(app_on(&store), &paired.home(), &model);
    assert_eq!(goes_on(&mut running, &model), [0, 0], "nobody knows");
    paired.readable(true);
    assert_eq!(goes_on(&mut running, &model), [1, 0]);
}

/// Until a turn takes it, what a machine sent is in the inbox and nowhere else, also
/// after restarts. So there is only one place where it is asked who may still be heard.
#[test]
fn what_waits_is_nowhere_but_in_the_inbox() {
    let (store, paired) = (ended(), Paired::new());
    let places = |running: &mut Running| {
        let agent = running.entity();
        let conversation = running.app.world().get::<Conversation>(agent);
        let conversation = need(conversation, "no agent");
        let taken = |text: &str| text.starts_with("from the");
        let entries = conversation.entries();
        let taken = entries.filter(|entry| {
            let Message::User { content } = entry.message else {
                return false;
            };
            content
                .iter()
                .any(|part| matches!(part, UserContent::Text(it) if taken(&it.text)))
        });
        let waits = |aside: &Aside| aside.kind.starts_with("rig.inbox");
        let asides = conversation.asides();
        let waiting = asides.filter(|(_, aside)| waits(aside)).count();
        (waiting, taken.count())
    };
    for _ in 0..2 {
        let mut running = opened(app_on(&store), &paired.home(), &answers());
        assert_eq!(places(&mut running), (2, 0));
    }
    let model = answers();
    let mut running = opened(app_on(&store), &paired.home(), &model);
    assert_eq!(goes_on(&mut running, &model), [1, 1]);
    assert_eq!(places(&mut running), (0, 2));
}

/// It is on disk, and still nobody would find the session, so nobody is told that it is
/// safe, nor that nothing was done.
#[test]
fn the_log_alone_does_not_make_the_first_message_resumable() {
    let (mut running, _) = Running::of("work");
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (_, session) = need(Home::at(dir.path()).new_session().ok(), "no session");
    running.app.insert_resource(SessionPaths(session));
    let reply = running.ask(submit("1", "go"));
    assert_eq!(reply, Reply::Rejected(Reject::Uncertain));
}

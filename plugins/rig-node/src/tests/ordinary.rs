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
        app.insert_resource(Apart(self.0.clone()));
    }
}

/// Goes on at the machine with the session of `app`, each agent with `model`. By
/// itself it asks nothing.
fn start(app: (App, Wakes<()>), model: &Scripted, node: &Path) -> Running {
    let plugin = Ordinary(node.to_owned());
    let mut running = Running::boot_as(app, model, &Runs::default(), plugin);
    for (agent, _) in agents(&mut running) {
        let connection = need(connect(model), "no model");
        running.app.world_mut().entity_mut(agent).insert(connection);
    }
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(model), 0, "the restart asked the model");
    running
}

fn agents(running: &mut Running) -> Vec<(Entity, String)> {
    let world = running.app.world_mut();
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let agents = agents.iter(world);
    agents.map(|(agent, id)| (agent, id.0.clone())).collect()
}

/// The person writes to `agent`. What it has then, if it answers soon.
fn says(running: &mut Running, agent: Entity) -> Option<String> {
    let said = |running: &Running| {
        let conversation = running.app.world().get::<Conversation>(agent);
        let said = conversation.map(|it| format!("{:?}", it.messages()));
        said.unwrap_or_default()
    };
    let answers = |said: &str| said.matches("here again").count();
    let before = answers(&said(running));
    let message = Deliver::new(agent, "go on", DeliveryMode::Steer);
    running.app.world_mut().trigger(message);
    for _ in 0..500 {
        running.app.update();
        let now = said(running);
        if answers(&now) > before {
            return Some(now);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    None
}

fn answers() -> Scripted {
    Model::from_stream_turns([reply("here again"), reply("here again")])
}

/// How often the first request has what the laptop sent, and the tablet.
fn asked(model: &Scripted) -> [usize; 2] {
    let first = model.requests().into_iter().next();
    let first = serde_json::to_string(&first).unwrap_or_default();
    ["laptop", "tablet"].map(|it| first.matches(&format!("from the {it}")).count())
}

/// Goes on with the session in `store`, where the person says something once
/// `meanwhile` was done.
fn goes_on(store: &MemoryStore, node: &Path, meanwhile: impl FnOnce()) -> [usize; 2] {
    let model = answers();
    let mut running = start(app_on(store), &model, node);
    meanwhile();
    let agent = running.entity();
    assert!(says(&mut running, agent).is_some(), "no answer");
    asked(&model)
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

fn ended() -> MemoryStore {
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
            goes_on(&store, &paired.home(), remove)
        } else {
            remove();
            goes_on(&store, &paired.home(), || {})
        };
        assert_eq!(told, [1, 0], "while it is open: {open}");
    }
}

/// While nobody can read who is paired, nothing of another machine is asked about.
/// A fork made then has none of it: once it can be read, only the source is asked.
#[test]
fn a_fork_does_not_get_what_waits_for_its_source() {
    let (store, paired) = (ended(), Paired::new());
    paired.readable(false);
    assert_eq!(goes_on(&store, &paired.home(), || {}), [0, 0]);
    let model = answers();
    let mut running = start(app_on(&store), &model, &paired.home());
    let source = running.entity();
    let id = running.agent.clone();
    let world = running.app.world_mut();
    world.spawn(ForkAgent::new(source, None));
    let began = Instant::now();
    while agents(&mut running).len() < 2 {
        running.app.update();
        assert!(began.elapsed() < Duration::from_secs(20), "no fork");
    }
    running.app.update();
    drop(running);

    paired.readable(true);
    let model = answers();
    let mut running = start(app_on(&store), &model, &paired.home());
    let all = agents(&mut running);
    assert_eq!(all.len(), 2);
    for (agent, whose) in all {
        let said = need(says(&mut running, agent), "no answer");
        let wanted = usize::from(whose == id);
        for peer in ["laptop", "tablet"] {
            let count = said.matches(&format!("from the {peer}")).count();
            assert_eq!(count, wanted, "{peer} at {whose}, of {id}: {said}");
        }
    }
}

/// Who is paired can be read or not, from one start to the next, and the person
/// writes or not. Whether each start ends by itself or with a power cut, what waits
/// goes to no model before it can be read, and then once.
#[test]
fn what_waits_is_there_once_however_often_it_is_held() {
    for power in [true, false] {
        let paired = Paired::new();
        let dir = need(tempfile::tempdir().ok(), "no directory");
        let store = need(DirStore::open(dir.path().join("session")).ok(), "no store");
        let app = || {
            let (mut app, wakes) = app_on(&MemoryStore::default());
            app.insert_resource(SessionStore::new(store.clone()));
            (app, wakes)
        };
        let ends_so = || {
            if power {
                killed::cut_power(&store);
            }
        };
        ends(app());
        ends_so();
        // The third start puts it in the conversation, for the next turn.
        for (readable, writes) in [(false, false), (false, true), (true, false), (false, true)] {
            paired.readable(readable);
            let model = answers();
            let mut running = start(app(), &model, &paired.home());
            if writes {
                let agent = running.entity();
                says(&mut running, agent);
                assert_eq!(asked(&model), [0, 0], "power cut: {power}");
            }
            drop(running);
            ends_so();
        }
        paired.readable(true);
        let model = answers();
        let mut running = start(app(), &model, &paired.home());
        let agent = running.entity();
        assert!(says(&mut running, agent).is_some(), "no answer");
        let last = model.requests().into_iter().next_back();
        let last = serde_json::to_string(&last).unwrap_or_default();
        for peer in ["laptop", "tablet"] {
            let count = last.matches(&format!("from the {peer}")).count();
            assert_eq!(count, 1, "{peer}, power cut: {power}: {last}");
        }
    }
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

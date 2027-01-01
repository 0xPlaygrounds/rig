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
        app.insert_resource(Known::read(&self.0));
    }
}

/// Goes on with the session in `store` at the machine, where the person says
/// something. What the model is told.
fn goes_on(store: &MemoryStore, node: &Path) -> String {
    let model: Scripted = Model::from_stream_turns([reply("here again")]);
    let plugin = Ordinary(node.to_owned());
    let mut running = Running::boot_as(app_on(store), &model, &Runs::default(), plugin);
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(&model), 0, "the restart asked the model");
    let agent = running.entity();
    let world = running.app.world_mut();
    world.trigger(Deliver::new(agent, "go on", DeliveryMode::Steer));
    let began = Instant::now();
    loop {
        running.app.update();
        let conversation = running.app.world().get::<Conversation>(agent);
        let said = conversation.map(|it| format!("{:?}", it.messages()));
        if said.is_some_and(|said| said.contains("here again")) {
            return told(&model);
        }
        assert!(began.elapsed() < Duration::from_secs(20), "no answer");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Two machines have a message waiting as the session ends. While nobody can read
/// who is paired neither is asked about, and both are kept. Then another Rig has the
/// links and takes the tablet out: only the laptop's is brought to the model.
#[test]
fn a_session_without_the_links_drops_what_a_removed_machine_sent() {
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
    let runtime = running.runtime.handle().clone();
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let node = |name: &str| dir.path().join(name);
    let open = |name: &str| {
        let opened = runtime.block_on(PairedNode::open(&node(name), name));
        need(opened.ok(), "no node")
    };
    let ids = ["home", "laptop", "tablet"].map(|name| {
        let node = open(name);
        runtime.block_on(node.close());
        node.id()
    });
    let pin = |id: &str, name: &str| json!([name, {"id": id, "pairing": name, "added": "2027-01-01", "complete": true}]);
    let [_, laptop, tablet] = &ids;
    let paired = json!([pin(laptop, "laptop"), pin(tablet, "tablet")]).to_string();
    let file = node("home").join("self/peers");
    let has = |told: &str| ["laptop", "tablet"].map(|it| told.contains(&format!("from the {it}")));

    assert!(std::fs::write(&file, "broken").is_ok());
    drop(running.app);
    assert_eq!(has(&goes_on(&store, &node("home"))), [false, false]);
    // It is held over more than one start.
    assert_eq!(has(&goes_on(&store, &node("home"))), [false, false]);

    assert!(std::fs::write(&file, paired).is_ok());
    let other = open("home");
    assert_eq!(other.unpair("tablet").ok().as_deref(), Some("tablet"));
    assert_eq!(has(&goes_on(&store, &node("home"))), [true, false]);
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

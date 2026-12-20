use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::time::Instant;

use super::*;
use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::services::ServicesPlugin;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, app_on, calls, collect, connect, first_agent,
    hold_turn_calls, log_ended, log_tool_outputs, reply, scratch_dir, start_call,
};
use serde_json::{Value, json};

#[derive(Resource, Default)]
struct MessagesSeen(Vec<(Entity, Incoming)>);

fn record(
    added: On<Add<Incoming>>,
    messages: Query<(&ForAgent, &Incoming)>,
    mut seen: ResMut<MessagesSeen>,
) {
    if let Ok((owner, message)) = messages.get(added.entity) {
        seen.0.push((owner.0, message.clone()));
    }
}

#[derive(Resource)]
struct Pause;

struct Rig {
    app: App,
    agent: Entity,
    dir: PathBuf,
}

impl Rig {
    fn new(dir: PathBuf, model: &Model<MockScript, MockRuntime>) -> Self {
        let (mut app, _) = app_on(&MemoryStore::default());
        app.insert_resource(RigHome(Home::at(dir.clone())))
            .add_plugins((
                AgentPlugin,
                ServicesPlugin,
                SessionLogPlugin,
                RemoteAgentsPlugin,
            ))
            .init_resource::<MessagesSeen>()
            .add_observer(record)
            .init_resource::<Ended>()
            .add_observer(log_ended)
            .add_systems(
                AgentPass,
                hold_turn_calls
                    .in_set(Stage::Gate)
                    .run_if(resource_exists::<Pause>),
            );
        collect::<Notice>(&mut app);
        app.finish();
        app.update();
        let agent = first_agent(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
        if let Some(connection) = connect(model) {
            app.world_mut().entity_mut(agent).insert(connection);
        }
        Self { app, agent, dir }
    }

    fn until<T>(&mut self, mut poll: impl FnMut(&World) -> Option<T>) -> io::Result<T> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            self.app.update();
            if let Some(result) = poll(self.app.world()) {
                return Ok(result);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(io::Error::other(format!(
            "timeout; notices: {:?}",
            self.app.world().resource::<Collected<Notice>>().0
        )))
    }

    fn service(&mut self) -> io::Result<Wire> {
        let path = self.dir.join("link/services/agents.sock");
        let stream = self.until(|_| UnixStream::connect(&path).ok())?;
        Wire::new(stream)
    }

    fn ask(&mut self, text: &str) {
        self.app
            .world_mut()
            .trigger(Deliver::new(self.agent, text, DeliveryMode::Steer));
    }

    fn ended(&mut self, n: usize) -> io::Result<()> {
        self.until(|world| (world.resource::<Ended>().0.len() >= n).then_some(()))
    }

    fn daemon(&self) -> io::Result<UnixListener> {
        let path = self.dir.join("link");
        fs::create_dir_all(&path)?;
        let socket = UnixListener::bind(path.join("control.sock"))?;
        socket.set_nonblocking(true)?;
        Ok(socket)
    }

    fn accept(&mut self, daemon: &UnixListener) -> io::Result<Wire> {
        Wire::new(self.until(|_| daemon.accept().ok())?.0)
    }

    fn open(&mut self, daemon: &UnixListener) -> io::Result<Wire> {
        let mut who = self.accept(daemon)?;
        if who.read(self)? != json!({"whoami":{}}) {
            return Err(io::Error::other("missing whoami"));
        }
        who.write(json!({"alias":"laptop","id":"key"}))?;
        let mut wire = self.accept(daemon)?;
        if wire.read(self)? != json!({"open":{"peer":"box2","service":"agents"}}) {
            return Err(io::Error::other("wrong service"));
        }
        wire.write(json!({"ok":true,"direct":true}))?;
        Ok(wire)
    }
}

struct Wire(BufReader<UnixStream>);
impl Wire {
    fn new(stream: UnixStream) -> io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self(BufReader::new(stream)))
    }
    fn read(&mut self, rig: &mut Rig) -> io::Result<Value> {
        let mut bytes = Vec::new();
        rig.until(|_| match self.0.read_until(b'\n', &mut bytes) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
            other => Some(other),
        })??;
        Ok(serde_json::from_slice(&bytes)?)
    }
    fn write(&mut self, value: Value) -> io::Result<()> {
        writeln!(self.0.get_mut(), "{value}")
    }
    fn list(&mut self, rig: &mut Rig) -> io::Result<Value> {
        self.write(json!({"id":99,"list":{}}))?;
        self.read(rig)
    }
    fn send(&mut self, rig: &mut Rig, id: u64, to: u64, text: &str) -> io::Result<Value> {
        self.write(json!({"id":id,"send":{"to":to,"text":text,"from":"laptop"}}))?;
        self.read(rig)
    }
}

#[track_caller]
fn check(test: impl FnOnce() -> io::Result<()>) {
    let result = test();
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn closing_before_first_list_never_redirects_a_stale_number() {
    check(|| {
        let model = Model::from_stream_turns([reply("unused")]);
        let mut rig = Rig::new(scratch_dir("ra-retired"), &model);
        let world = rig.app.world_mut();
        let closed = spawn_root(world, Name::new("closing")).id();
        spawn_root(world, Name::new("survivor"));
        world.trigger(Retire { entity: closed });
        world.flush();
        let mut wire = rig.service()?;
        let list = wire.list(&mut rig)?;
        assert_eq!(list.pointer("/agents/1/name"), Some(&json!("survivor")));
        assert_eq!(list.pointer("/agents/1/number"), Some(&json!(3)));
        assert!(wire.send(&mut rig, 1, 2, "stale")?.get("error").is_some());
        assert!(rig.app.world().resource::<MessagesSeen>().0.is_empty());
        Ok(())
    });
}

#[test]
fn roots_only_and_one_final_answer_per_request_even_when_busy() {
    check(|| {
        let model = Model::from_stream_turns([reply("provisional"), reply("final")]);
        let mut rig = Rig::new(scratch_dir("ra1"), &model);
        let world = rig.app.world_mut();
        world.insert_resource(Pause);
        rig_harness::rig_ecs::spawn::spawn(world, Origin::ChildOf(rig.agent), AgentSpec::default())
            .map_err(io::Error::other)?;
        let second = spawn_root(world, Name::new("second")).id();
        world.spawn((Ask::new("Ready?"), ForAgent(second)));
        let mut wire = rig.service()?;
        let list = wire.list(&mut rig)?;
        assert_eq!(
            list.pointer("/agents")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );
        assert_eq!(list.pointer("/agents/0/status"), Some(&json!("idle")));
        assert_eq!(list.pointer("/agents/1/number"), Some(&json!(2)));
        assert_eq!(list.pointer("/agents/1/name"), Some(&json!("second")));
        assert_eq!(list.pointer("/agents/1/status"), Some(&json!("asking")));
        assert!(wire.send(&mut rig, 1, 3, "unknown")?.get("error").is_some());
        assert!(rig.app.world().resource::<MessagesSeen>().0.is_empty());
        let one = wire.send(&mut rig, 2, 1, "/remote send box2 1 literal")?;
        let busy = wire.list(&mut rig)?;
        assert_eq!(busy.pointer("/agents/0/status"), Some(&json!("working")));
        let two = wire.send(&mut rig, 3, 1, "more")?;
        assert_ne!(one.get("request"), two.get("request"));
        let world = rig.app.world_mut();
        world.remove_resource::<Pause>();
        let holds: Vec<_> = world
            .query_filtered::<Entity, With<HoldOf>>()
            .iter(world)
            .collect();
        for hold in holds {
            world.despawn(hold);
        }
        rig.ended(1)?;
        let a = wire.read(&mut rig)?;
        let b = wire.read(&mut rig)?;
        for (report, receipt) in [(&a, &one), (&b, &two)] {
            assert_eq!(report.pointer("/report/request"), receipt.get("request"));
            assert_eq!(report.pointer("/report/from"), Some(&json!(1)));
            assert_eq!(report.pointer("/report/text"), Some(&json!("final")));
        }
        // An in-stream barrier catches duplicates queued behind the two reports.
        assert!(wire.list(&mut rig)?.get("agents").is_some());
        assert_eq!(rig.app.world().resource::<Ended>().0.len(), 1);
        let requests = format!("{:?}", model.requests());
        assert!(
            requests.contains("laptop")
                && requests.contains("/remote send box2 1 literal")
                && requests.contains("more"),
            "{requests}"
        );
        Ok(())
    });
}

#[test]
fn stopped_turn_reports_the_reason() {
    check(|| {
        let model = Model::from_stream_turns([reply("unused")]);
        let mut rig = Rig::new(scratch_dir("ra2"), &model);
        rig.app.insert_resource(Pause);
        let mut wire = rig.service()?;
        let receipt = wire.send(&mut rig, 1, 1, "ask")?;
        let pending = wire.send(&mut rig, 2, 1, "more")?;
        rig.app
            .world_mut()
            .trigger(StopTurn::plugin(rig.agent, "test", "changed plans"));
        let reports = [wire.read(&mut rig)?, wire.read(&mut rig)?];
        for receipt in [receipt, pending] {
            assert!(
                reports
                    .iter()
                    .any(
                        |report| report.pointer("/report/request") == receipt.get("request")
                            && report
                                .pointer("/report/text")
                                .and_then(Value::as_str)
                                .is_some_and(|text| text.contains("stopped")
                                    && text.contains("changed plans"))
                    ),
                "{reports:?}"
            );
        }
        Ok(())
    });
}

#[test]
fn failed_turn_reports_the_reason() {
    check(|| {
        let model = Model::from_stream_turns([[rig_core::test_utils::MockStreamEvent::error(
            "test failure",
        )]]);
        let mut rig = Rig::new(scratch_dir("ra6"), &model);
        let connection = connect(&model).ok_or_else(|| io::Error::other("no test model"))?;
        let second = spawn_root(rig.app.world_mut(), (Name::new("second"), connection)).id();
        let mut wire = rig.service()?;
        let receipt = wire.send(&mut rig, 1, 2, "ask")?;
        let report = wire.read(&mut rig)?;
        let seen = &rig.app.world().resource::<MessagesSeen>().0;
        assert!(
            seen.first()
                .is_some_and(|(agent, incoming)| *agent == second
                    && incoming.mode == DeliveryMode::Steer
                    && incoming.author.label().contains("laptop"))
        );
        assert_eq!(report.pointer("/report/from"), Some(&json!(2)));
        assert_eq!(report.pointer("/report/request"), receipt.get("request"));
        assert!(
            report
                .pointer("/report/text")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains("failed") && text.contains("test failure")),
            "{report}"
        );
        Ok(())
    });
}

#[test]
fn commands_list_peers_and_send_literal_text() {
    check(|| {
        let model = Model::from_stream_turns([reply("heard")]);
        let mut rig = Rig::new(scratch_dir("ra7"), &model);
        let daemon = rig.daemon()?;
        rig.ask("/remote");
        let mut peers = rig.accept(&daemon)?;
        assert_eq!(peers.read(&mut rig)?, json!({"peers":{}}));
        peers.write(
            json!({"peers":[{"alias":"box2","id":"peer","connected":true,"direct":true}]}),
        )?;
        let mut wire = rig.open(&daemon)?;
        let list = wire.read(&mut rig)?;
        wire.write(json!({"id":list.get("id"),"agents":[
            {"name":"worker","number":1,"status":"working"},
            {"name":"review parser","number":3,"status":"asking"},
            {"name":"docs\nnew","number":12,"status":"idle"}
        ]}))?;
        let listing = rig.until(|world| {
            world
                .resource::<Collected<Notice>>()
                .0
                .iter()
                .find(|note| note.text.contains("box2") && note.text.contains("worker"))
                .map(|note| note.text.clone())
        })?;
        let rows: Vec<_> = listing
            .lines()
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        let Some((address, rows)) = rows.split_first() else {
            return Err(io::Error::other("empty listing"));
        };
        assert!(
            address
                .strip_prefix("box2/")
                .is_some_and(|suffix| uuid::Uuid::parse_str(suffix).is_ok())
        );
        assert_eq!(
            rows,
            [
                "1 working worker",
                "3 asking review parser",
                r"12 idle docs\nnew"
            ]
        );
        rig.ask(&format!("/remote send {address} 1 /test  spaces"));
        let send = wire.read(&mut rig)?;
        assert_eq!(send.pointer("/send/text"), Some(&json!("/test  spaces")));
        assert_eq!(model.request_count(), 0);
        wire.write(json!({"id":send.get("id"),"sent":true,"request":"r-one"}))?;
        wire.write(
            json!({"report":{"from":1,"name":"worker","request":"r-one","text":"findings"}}),
        )?;
        rig.ended(1)?;
        assert!(format!("{:?}", model.requests()).contains("findings"));

        // Observe stream death before trying the old address. A subsequent
        // bare alias establishes a replacement, not a new route for that address.
        rig.ask(&format!("/remote send {address} 1 pending"));
        let pending = wire.read(&mut rig)?;
        wire.write(json!({"id":pending.get("id"),"sent":true,"request":"r-two"}))?;
        drop(wire);
        rig.until(|world| {
            world
                .resource::<MessagesSeen>()
                .0
                .iter()
                .any(|(_, msg)| msg.mode == DeliveryMode::Inform && msg.text().contains("r-two"))
                .then_some(())
        })?;
        rig.ask("/remote send box2 1 fresh");
        let mut replacement = rig.open(&daemon)?;
        assert_eq!(
            replacement.read(&mut rig)?.pointer("/send/text"),
            Some(&json!("fresh"))
        );
        rig.ask(&format!("/remote send {address} 1 stale"));
        rig.until(|world| {
            world
                .resource::<Collected<Notice>>()
                .0
                .iter()
                .any(|note| note.text.contains("address expired"))
                .then_some(())
        })?;
        rig.ask("/remote send box2 1 barrier");
        assert_eq!(
            replacement.read(&mut rig)?.pointer("/send/text"),
            Some(&json!("barrier"))
        );
        Ok(())
    });
}

fn send_call(id: &str) -> Vec<rig_core::test_utils::MockStreamEvent> {
    calls(
        id,
        "remote_send",
        json!({"peer":"box2","agent":1,"text":"question"}),
    )
}

#[test]
fn a_report_wakes_the_asker_once_and_a_silent_peer_never_holds_a_frame() {
    check(|| {
        let model = Model::from_stream_turns([
            calls("list", "remote_list", json!({"peer":"box2"})),
            send_call("send"),
            reply("sent"),
            reply("heard"),
        ]);
        let mut rig = Rig::new(scratch_dir("ra3"), &model);
        rig.app
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs);
        let daemon = rig.daemon()?;
        rig.ask("go");
        let mut wire = rig.open(&daemon)?;
        let list = wire.read(&mut rig)?;
        assert!(list.get("list").is_some());
        let start = Instant::now();
        for _ in 0..20 {
            rig.app.update();
        }
        assert!(start.elapsed() < Duration::from_secs(1));
        let agents = json!([{"name":"worker","number":1,"status":"idle","extra":"kept"}]);
        wire.write(json!({"id":list.get("id"),"agents":agents}))?;
        let send = wire.read(&mut rig)?;
        assert_eq!(send.pointer("/send/from"), Some(&json!("laptop")));
        wire.write(json!({"id":send.get("id"),"sent":true,"request":"r-one"}))?;
        rig.ended(1)?;
        let requests = format!("{:?}", model.requests());
        assert!(
            requests.contains("worker") && requests.contains("r-one"),
            "{requests}"
        );
        let outputs = &rig.app.world().resource::<ToolOutputs>().0;
        assert_eq!(outputs.get("list"), Some(&format!("box2: {agents}")));
        assert_eq!(
            outputs.get("send").map(String::as_str),
            Some("Sent to box2. Request: r-one")
        );
        for _ in 0..2 {
            wire.write(
                json!({"report":{"from":1,"name":"worker","request":"r-one","text":"findings"}}),
            )?;
        }
        rig.ended(2)?;
        let messages = &rig.app.world().resource::<MessagesSeen>().0;
        assert_eq!(messages.len(), 2);
        assert!(
            messages
                .last()
                .is_some_and(|(agent, msg)| *agent == rig.agent
                    && msg.author.label().contains("box2")
                    && msg.mode == DeliveryMode::Steer
                    && msg.text() == "findings")
        );
        assert_eq!(model.request_count(), 4);
        Ok(())
    });
}

#[test]
fn an_addressed_tool_roster_cannot_send_to_a_replacement_session() {
    check(|| {
        let model = Model::from_stream_turns([reply("unused")]);
        let mut rig = Rig::new(scratch_dir("ra-address"), &model);
        rig.app
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs);
        let daemon = rig.daemon()?;
        let list = |rig: &mut Rig, id, addressed| {
            start_call(
                rig.app.world_mut(),
                rig.agent,
                ("remote_list", id),
                json!({"peer":"box2","addressed":addressed}),
            );
        };
        let send = |rig: &mut Rig, id, peer: &str| {
            start_call(
                rig.app.world_mut(),
                rig.agent,
                ("remote_send", id),
                json!({"peer":peer,"agent":1,"text":id}),
            );
        };
        let output = |rig: &mut Rig, id: &str| {
            rig.until(|world| world.resource::<ToolOutputs>().0.get(id).cloned())
        };

        list(&mut rig, "list", true);
        rig.app.update();
        if let Some(refusal) = rig.app.world().resource::<ToolOutputs>().0.get("list") {
            return Err(io::Error::other(format!(
                "remote_list before dispatch: {refusal}"
            )));
        }
        let mut wire = rig.open(&daemon)?;
        let request = wire.read(&mut rig)?;
        // Output format belongs to the request, not the shared stream.
        list(&mut rig, "plain", false);
        let plain = wire.read(&mut rig)?;
        wire.write(json!({"id":plain.get("id"),"agents":[]}))?;
        assert_eq!(output(&mut rig, "plain")?, "box2: []");
        let agents = json!([{"number":1,"name":"Alice","status":"idle","extra":"kept"}]);
        wire.write(json!({"id":request.get("id"),"agents":agents}))?;
        let listing: Value = serde_json::from_str(&output(&mut rig, "list")?)?;
        assert_eq!(listing.get("agents"), Some(&agents));
        let address = listing
            .get("peer")
            .and_then(Value::as_str)
            .ok_or_else(|| io::Error::other("missing roster address"))?;
        assert!(address.starts_with("box2/"), "{listing}");
        send(&mut rig, "live", address);
        let live = wire.read(&mut rig)?;
        assert_eq!(live.pointer("/send/text"), Some(&json!("live")));
        wire.write(json!({"id":live.get("id"),"sent":true,"request":"r-live"}))?;
        assert!(output(&mut rig, "live")?.contains("r-live"));
        drop(wire);
        rig.until(|world| {
            world
                .resource::<MessagesSeen>()
                .0
                .iter()
                .any(|(_, msg)| msg.mode == DeliveryMode::Inform && msg.text().contains("r-live"))
                .then_some(())
        })?;

        list(&mut rig, "fresh", false);
        let mut replacement = rig.open(&daemon)?;
        let request = replacement.read(&mut rig)?;
        let agents = json!([{"number":1,"name":"Bob","status":"idle"}]);
        replacement.write(json!({"id":request.get("id"),"agents":agents}))?;
        assert_eq!(output(&mut rig, "fresh")?, format!("box2: {agents}"));
        send(&mut rig, "stale", address);
        assert!(output(&mut rig, "stale")?.contains("address expired"));
        send(&mut rig, "barrier", "box2");
        assert_eq!(
            replacement.read(&mut rig)?.pointer("/send/text"),
            Some(&json!("barrier"))
        );
        Ok(())
    });
}

#[test]
fn a_broken_link_leaves_one_note_per_request_and_no_turn() {
    check(|| {
        let model = Model::from_stream_turns([send_call("a"), send_call("b"), reply("sent")]);
        let mut rig = Rig::new(scratch_dir("ra4"), &model);
        let daemon = rig.daemon()?;
        rig.ask("go");
        let mut wire = rig.open(&daemon)?;
        for request in ["r-first", "r-second"] {
            let line = wire.read(&mut rig)?;
            wire.write(json!({"id":line.get("id"),"sent":true,"request":request}))?;
        }
        rig.ended(1)?;
        drop(wire);
        rig.until(|world| (world.resource::<MessagesSeen>().0.len() >= 3).then_some(()))?;
        for _ in 0..8 {
            rig.app.update();
        }
        let seen = &rig.app.world().resource::<MessagesSeen>().0;
        assert_eq!(seen.len(), 3);
        for request in ["r-first", "r-second"] {
            assert!(seen.iter().any(|(agent, msg)| *agent == rig.agent
                && msg.mode == DeliveryMode::Inform
                && msg.text().contains(request)
                && msg.text().contains("lost")));
        }
        assert_eq!(model.request_count(), 3);
        assert!(rig.app.world().get::<ActiveTurn>(rig.agent).is_none());
        Ok(())
    });
}

#[test]
fn a_second_rig_cannot_steal_the_socket() {
    check(|| {
        let model = Model::from_stream_turns([reply("unused")]);
        let dir = scratch_dir("ra5");
        let mut first = Rig::new(dir.clone(), &model);
        let _stream = first.service()?;
        let mut other = Rig::new(dir.clone(), &model);
        other.until(|world| {
            world
                .resource::<Collected<Notice>>()
                .0
                .iter()
                .any(|notice| notice.text.contains("Another Rig"))
                .then_some(())
        })?;
        let services = dir.join("link/services");
        assert_eq!(fs::metadata(&services)?.permissions().mode() & 0o777, 0o700);
        assert_eq!(
            fs::metadata(services.join("agents.sock"))?
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert!(first.service()?.list(&mut first)?.get("agents").is_some());
        Ok(())
    });
}

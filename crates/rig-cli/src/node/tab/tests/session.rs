//! A real plugin session behind the same owner stream as the launcher.
use super::{Router, need};
use rig_harness::rig_core::{
    Model,
    completion::Message,
    conversation::Conversation as Saved,
    test_utils::{MockRuntime, MockScript},
    tool::ToolOutput,
};
use rig_harness::{activity::ActivityPlugin, ask::AskPlugin, prelude::*};
use rig_harness_test_support::{MemoryStore, app_on, connect, first_agent};
use rig_nodes::{Op, PairedNode, Reply, Request, SessionRow, Target};
use std::{path::Path, sync::Arc, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    runtime::Runtime,
};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Args {
    how: String,
}

fn act(call: On<ToolCalled<Args>>, mut decisions: Query<&mut Decision>) {
    if let Ok(mut decision) = decisions.get_mut(call.call) {
        let result = ToolResult::success(ToolOutput::text(format!("{}ed", call.args.how)));
        decision.decide(Decider::plugin("test"), result);
    }
}

pub(super) struct Running {
    pub(super) app: App,
    _wakes: std::sync::mpsc::Receiver<()>,
    pub(super) runtime: Runtime,
    pub(super) agent: String,
    id: String,
}

impl Running {
    pub(super) fn start(
        store: &MemoryStore,
        model: &Model<MockScript, MockRuntime>,
        home: &Path,
    ) -> (Self, PairedNode) {
        let runtime = need(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .ok(),
            "no runtime",
        );
        let node = need(
            runtime.block_on(PairedNode::open(home, "test")).ok(),
            "no node",
        );
        let (mut app, wakes) = app_on(store);
        let plugin = rig_node::NodePlugin::new(node.id(), "session", ["laptop"]);
        app.add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            ActivityPlugin,
            AskPlugin,
            plugin,
        ))
        .add_open_tool("act", "Acts.", ToolOptions::default(), act);
        app.finish();
        app.cleanup();
        app.update();
        let entity = need(first_agent(app.world_mut()), "no agent");
        app.world_mut()
            .entity_mut(entity)
            .insert(need(connect(model), "no model"));
        let agent = need(app.world().get::<AgentId>(entity), "no id").0.clone();
        (
            Self {
                app,
                _wakes: wakes,
                runtime,
                agent,
                id: node.id(),
            },
            node,
        )
    }
    fn client(&self) -> rig_node::Client {
        self.app.world().resource::<rig_node::Node>().client()
    }
    pub(super) fn route(&self, node: &PairedNode, home: &Path) -> Arc<Router> {
        self.route_as(node, home, true)
    }
    /// `knows` is whether the session is of a build that knows [`Op::ListAbout`]. One
    /// that does not hangs up when it is asked.
    pub(super) fn route_as(&self, node: &PairedNode, home: &Path, knows: bool) -> Arc<Router> {
        let root = rig_harness_protocol::Home::at(need(home.parent(), "no parent"));
        let launch = need(
            crate::test_launch(&root, &home.join("rig")).ok(),
            "no launch",
        );
        let desk = need(
            Router::open(node.clone(), home.to_owned(), launch).ok(),
            "no router",
        );
        let _guard = self.runtime.enter();
        let (a, b) = need(UnixStream::pair().ok(), "no stream");
        let client = self.client();
        let endpoint = self.id.clone();
        let agent = self.agent.clone();
        let owner = desk.clone();
        self.runtime.spawn(async move {
            let target = Target {
                node: endpoint.clone(),
                session: "session".into(),
                agent,
            };
            let request = Request {
                target,
                op: Op::List,
            };
            let Reply::Agents { agents, session } = client.request(endpoint, request).await else {
                return;
            };
            let row = SessionRow {
                commands: None,
                first: None,
                folder: None,
                fox: None,
                why: None,
                tree: Default::default(),
                name: None,
                id: session,
                agents,
                pid: std::process::id(),
                incarnation: "first".into(),
                start: "first".into(),
            };
            let mut wire = BufReader::new(a);
            let service = owner.owner(&mut wire, row, knows, false, false, false, 0);
            let serve = async {
                let mut wire = BufReader::new(b);
                loop {
                    let mut line = String::new();
                    if !matches!(wire.read_line(&mut line).await,Ok(n) if n>0) {
                        break;
                    }
                    let Ok((peer, request)) = serde_json::from_str::<(String, Request)>(&line)
                    else {
                        break;
                    };
                    if (!knows && request.op == Op::ListAbout)
                        || matches!(request.op, Op::Settings { .. } | Op::Command { .. })
                    {
                        break;
                    }
                    let reply = client.request(peer, request).await;
                    let Ok(reply) = serde_json::to_string(&reply) else {
                        break;
                    };
                    if wire
                        .get_mut()
                        .write_all(format!("{reply}\n").as_bytes())
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            };
            tokio::select! {_ = service=>{},() = serve=>{}}
        });
        desk
    }
    /// The agents of this machine as `op` lists them, by whether their status line is told.
    pub(super) fn listed(&mut self, desk: &Arc<Router>, op: Op) -> Vec<bool> {
        let target = Target {
            node: "local".into(),
            session: String::new(),
            agent: String::new(),
        };
        let desk = desk.clone();
        let asked = self
            .runtime
            .spawn(async move { desk.ask(Request { target, op }).await });
        let began = std::time::Instant::now();
        while !asked.is_finished() {
            self.app.update();
            assert!(began.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        let Ok(Ok(Reply::Sessions(rows))) = self.runtime.block_on(asked) else {
            return Vec::new();
        };
        assert!(rows.iter().all(|row| row.commands == Some(0)));
        let agents = rows.into_iter().flat_map(|row| row.agents);
        agents.map(|agent| agent.about.is_some()).collect()
    }
    pub(super) fn speak(&mut self) {
        let target = Target {
            node: self.id.clone(),
            session: "session".into(),
            agent: self.agent.clone(),
        };
        let client = self.client();
        let request = Request {
            target,
            op: Op::Submit {
                attached: Vec::new(),
                continues: None,
                id: "one".into(),
                text: "go".into(),
                from: rig_nodes::Origin::Person,
                queue: false,
            },
        };
        let asked = self
            .runtime
            .spawn(async move { client.request("laptop".into(), request).await });
        let began = std::time::Instant::now();
        loop {
            self.app.update();
            let agent = need(first_agent(self.app.world_mut()), "no agent");
            let log = need(self.app.world().get::<Conversation>(agent), "no log");
            if asked.is_finished() && log.messages().len() >= 4 {
                break;
            }
            assert!(began.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    /// Puts a conversation of `steps` answers in place of what the agent has.
    pub(super) fn fill(&mut self, steps: usize) {
        let agent = self.entity();
        let code = "let cursor = session.read(after)?;\n".repeat(8);
        let words = "the owner answers what was granted ".repeat(24);
        // Two of them are too long to be sent whole.
        let long = [steps.saturating_sub(10), steps.saturating_sub(9)];
        let said = (0..steps).flat_map(|at| {
            let words = words.repeat(if long.contains(&at) { 60 } else { 1 });
            let answer =
                format!("mark{at}e says so\n\n- one\n- two\n\n```rust\n{code}```\n\n{words}");
            [
                Message::user(format!("question {at}")),
                Message::assistant(answer),
            ]
        });
        let said = Conversation(Saved::from_messages(said));
        self.app.world_mut().entity_mut(agent).insert(said);
    }

    fn entity(&mut self) -> Entity {
        let id = self.agent.clone();
        let world = self.app.world_mut();
        let mut agents = world.query::<(Entity, &AgentId)>();
        let agent = agents.iter(world).find(|(_, agent)| agent.0 == id);
        agent.map_or(Entity::PLACEHOLDER, |(agent, _)| agent)
    }
}

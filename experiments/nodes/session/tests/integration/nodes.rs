//! The public trial uses a local terminal at the owner, or an authenticated
//! Iroh attachment from the workstation. Cutting the link keeps its owner.

use anyhow::{Context, Result, ensure};
use rig_memory::MemoryStore;
use rig_nodes_conformance::{AgentRef, World};
use rig_nodes_session::{Client, Order, Rights, Session, channel, terminal};
use rig_nodes_transport::{Grant, Link, Node, Op, Reject, Reply, Request, Target};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::Sender;
use std::thread;
use tokio::{runtime::Runtime, task::JoinHandle};

use super::ports::{self, Writes};

const RIGHTS: Rights = Rights {
    submit: true,
    approve: true,
    cancel: false,
};

/// What of a session outlives its process.
struct Home {
    agents: Vec<AgentRef>,
    session: String,
    store: MemoryStore,
    dir: tempfile::TempDir,
}

struct Host {
    endpoint: Node,
    plugins: Vec<String>,
    home: Option<Home>,
    owner: Option<Owner>,
}

struct Owner {
    agents: Vec<AgentRef>,
    /// The session, at its first agent.
    target: Target,
    local: Client,
    orders: Sender<Order>,
    link: Option<Link>,
    writes: Writes,
    serve: Option<JoinHandle<()>>,
    task: thread::JoinHandle<Result<()>>,
}

/// What the turn of a session waits for, as its owner says.
#[derive(PartialEq)]
enum Turn {
    Idle,
    Runs,
    /// For a person's answer, or for the outside to end a write.
    Waits,
}

pub(super) struct Network {
    hosts: BTreeMap<String, Host>,
    /// The nodes the network does not reach.
    cut: BTreeSet<String>,
    /// The tools that run without a question.
    unasked: Vec<String>,
    workstation: Node,
    runtime: Runtime,
}

impl Network {
    pub(super) fn new(unasked: &[&str]) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let workstation = runtime.block_on(Node::loopback())?;
        Ok(Self {
            hosts: BTreeMap::new(),
            cut: BTreeSet::new(),
            unasked: unasked.iter().map(|&tool| tool.to_owned()).collect(),
            workstation,
            runtime,
        })
    }

    pub(super) fn start(&mut self, name: &str, plugins: &[String]) -> Result<()> {
        ensure!(!self.hosts.contains_key(name));
        let endpoint = self.runtime.block_on(Node::loopback())?;
        self.hosts.insert(
            name.to_owned(),
            Host {
                endpoint,
                plugins: plugins.to_vec(),
                home: None,
                owner: None,
            },
        );
        Ok(())
    }

    pub(super) fn add(&mut self, outside: &World, agent: &AgentRef) -> Result<()> {
        let Some(host) = self.hosts.get_mut(&agent.node) else {
            anyhow::bail!("unknown host")
        };
        if host.home.is_none() {
            host.home = Some(Home {
                agents: Vec::new(),
                session: uuid::Uuid::new_v4().to_string(),
                store: MemoryStore::default(),
                dir: tempfile::tempdir()?,
            });
        }
        let home = host.home.as_mut().context("no session")?;
        ensure!(!home.agents.contains(agent), "it is there already");
        home.agents.push(agent.clone());
        let readers = [self.workstation.id(), host.endpoint.id()];
        if let Some(owner) = &mut host.owner {
            // The others go on meanwhile.
            let mind = ports::mind(outside, agent)?;
            let name = agent.name.clone();
            let target = owner.at(agent);
            let order: Order = Box::new(move |session| {
                ports::enter(session.world_mut(), mind);
                for reader in readers {
                    session.grant(reader, name.clone(), Some(RIGHTS));
                }
            });
            ensure!(owner.orders.send(order).is_ok(), "the session ended");
            let wake = Request {
                target,
                op: Op::Submit {
                    id: String::new(),
                    text: String::new(),
                },
            };
            let peer = owner.target.node.clone();
            let reply = self.runtime.block_on(owner.local.request(peer, wake));
            // It refuses the empty message of an agent it knows.
            ensure!(
                reply == Reply::Rejected(Reject::Invalid),
                "the agent did not start: {reply:?}"
            );
            owner.agents.push(agent.clone());
            self.serve(&agent.node)?;
        } else {
            self.boot(outside, &agent.node)?;
        }
        self.connect(&agent.node)?;
        Ok(())
    }

    /// Serves every agent of `node`. The transport takes its grants once, so
    /// each new agent ends the links the node has.
    fn serve(&mut self, node: &str) -> Result<()> {
        let host = self.hosts.get_mut(node).context("unknown host")?;
        let owner = host.owner.as_mut().context("no session")?;
        if let Some(link) = owner.link.take() {
            link.close();
        }
        if let Some(serve) = owner.serve.take() {
            serve.abort();
            let _ = self.runtime.block_on(serve);
        }
        let peer = self.workstation.id();
        let agents = owner.agents.iter();
        let access: Vec<_> = agents
            .map(|agent| Grant {
                target: owner.at(agent),
                peer: peer.clone(),
                write: true,
            })
            .collect();
        let endpoint = host.endpoint.clone();
        let daemon = owner.local.clone();
        owner.serve = Some(self.runtime.spawn(async move {
            endpoint
                .serve(access, move |peer, req| {
                    let daemon = daemon.clone();
                    async move { daemon.request(peer, req).await }
                })
                .await;
        }));
        Ok(())
    }

    /// Ends the session process of `node` as it stands: nothing tells the
    /// app that it ends. The endpoint and the files stay.
    pub(super) fn crash(&mut self, node: &str) -> Option<Vec<Target>> {
        let owner = self.hosts.get_mut(node)?.owner.take()?;
        let targets = owner.targets();
        owner.end(&self.runtime);
        Some(targets)
    }

    /// Starts the session of `node`, from its files if it had one. The link
    /// comes back in [`Self::reconnect`].
    pub(super) fn boot(&mut self, outside: &World, node: &str) -> Result<()> {
        let Some(host) = self.hosts.get_mut(node) else {
            anyhow::bail!("unknown host")
        };
        ensure!(host.owner.is_none(), "it runs already");
        let Some(home) = &host.home else {
            anyhow::bail!("no session")
        };
        let agents = home.agents.clone();
        let first = agents.first().context("no agent")?.name.clone();
        let (client, owner) = channel();
        let peer = self.workstation.id();
        let local = host.endpoint.id();
        let plugins = host.plugins.clone();
        let world = outside.clone();
        let (name, started) = (node.to_owned(), agents.clone());
        let (session_id, path) = (home.session.clone(), home.dir.path().join("receipts"));
        let writes = Writes::default();
        let kept = (self.unasked.clone(), home.store.clone(), writes.clone());
        let (send, ready) = std::sync::mpsc::sync_channel(1);
        let task = thread::spawn(move || {
            let app = ports::app(&world, &name, &plugins, &started, kept)?;
            let target = Target {
                node: local.clone(),
                session: session_id,
                agent: first,
            };
            let mut session =
                Session::open(app, &path, target.node.clone(), target.session.clone())?;
            for reader in [peer, local] {
                for agent in &started {
                    session.grant(reader.clone(), agent.name.clone(), Some(RIGHTS));
                }
            }
            send.send((target, session.orders()))
                .map_err(|_| anyhow::anyhow!("owner left"))?;
            owner.run(session)?;
            Ok(())
        });
        let (target, orders) = ready.recv_timeout(std::time::Duration::from_secs(20))?;
        host.owner = Some(Owner {
            agents,
            target,
            local: client,
            orders,
            link: None,
            writes,
            serve: None,
            task,
        });
        self.serve(node)
    }

    pub(super) fn cut(&mut self, node: &str) -> Option<Vec<Target>> {
        let owner = self.hosts.get_mut(node)?.owner.as_mut()?;
        self.cut.insert(node.to_owned());
        if let Some(link) = owner.link.take() {
            link.close();
        }
        Some(owner.targets())
    }

    /// The network reaches `node` again. [`Self::reconnect`] makes the link.
    pub(super) fn heal(&mut self, node: &str) -> bool {
        self.cut.remove(node)
    }

    /// The nodes that could be linked and are not.
    fn unlinked(&self) -> Vec<String> {
        let hosts = self.hosts.iter().filter(|(name, host)| {
            let owner = host.owner.as_ref();
            !self.cut.contains(*name) && owner.is_some_and(|owner| owner.link.is_none())
        });
        hosts.map(|(name, _)| name.clone()).collect()
    }

    /// Links again what the network reaches. Returns whose link came back.
    pub(super) fn reconnect(&mut self) -> Vec<Target> {
        let mut back = Vec::new();
        for node in self.unlinked() {
            match self.connect(&node) {
                Ok(targets) => back.extend(targets),
                Err(error) => eprintln!("Could not reach {node} again: {error}"),
            }
        }
        back
    }

    fn connect(&mut self, node: &str) -> Result<Vec<Target>> {
        let Some(host) = self.hosts.get_mut(node) else {
            anyhow::bail!("unknown host")
        };
        let Some(owner) = host.owner.as_mut() else {
            anyhow::bail!("no session")
        };
        let link = self
            .runtime
            .block_on(self.workstation.connect(host.endpoint.address()))?;
        let read = Request {
            target: owner.target.clone(),
            op: Op::Read { after: None },
        };
        ensure!(matches!(
            self.runtime.block_on(link.request(read))?,
            Reply::Snapshot { .. }
        ));
        owner.link = Some(link);
        Ok(owner.targets())
    }

    /// Asks the owner itself, so a cut link hides no work. What cannot be
    /// read counts as running: the trial then never looks at rest.
    fn turn(&self, owner: &Owner, agent: &AgentRef) -> Turn {
        let read = Request {
            target: owner.at(agent),
            op: Op::Read { after: None },
        };
        let peer = owner.target.node.clone();
        let reply = self.runtime.block_on(owner.local.request(peer, read));
        let Reply::Snapshot { events, .. } = reply else {
            return Turn::Runs;
        };
        let Ok(transcript) = terminal::Transcript::from_events(&events) else {
            return Turn::Runs;
        };
        let asks = |call: &terminal::Invocation| call.status == terminal::Status::Waiting;
        if !transcript.busy {
            Turn::Idle
        } else if transcript.calls.iter().any(asks) || owner.writes.wait(&agent.name) {
            Turn::Waits
        } else {
            Turn::Runs
        }
    }

    /// Whether the turn of `target` goes on only once something outside does.
    pub(super) fn waits(&self, target: &Target) -> bool {
        let mut agents = self.sessions();
        agents.any(|(owner, agent)| {
            owner.at(agent) == *target && self.turn(owner, agent) == Turn::Waits
        })
    }

    /// Whether a session or a link has more to do by itself.
    pub(super) fn working(&self) -> bool {
        let mut agents = self.sessions();
        !self.unlinked().is_empty()
            || agents.any(|(owner, agent)| self.turn(owner, agent) == Turn::Runs)
    }

    fn sessions(&self) -> impl Iterator<Item = (&Owner, &AgentRef)> {
        let owners = self.hosts.values().filter_map(|host| host.owner.as_ref());
        owners.flat_map(|owner| owner.agents.iter().map(move |agent| (owner, agent)))
    }

    /// Every agent that runs, and how to reach it.
    pub(super) fn agents(&self) -> Vec<(AgentRef, Target)> {
        let agents = self.sessions();
        agents
            .map(|(owner, agent)| (agent.clone(), owner.at(agent)))
            .collect()
    }

    pub(super) fn target(&self, agent: &AgentRef) -> Option<Target> {
        let mut agents = self.sessions();
        agents.find_map(|(owner, known)| (known == agent).then(|| owner.at(agent)))
    }

    pub(super) fn send(&self, from: Option<&str>, request: Request) -> Option<Reply> {
        let mut owners = self.hosts.iter().filter_map(|(name, host)| {
            let owner = host.owner.as_ref()?;
            let (at, to) = (&owner.target, &request.target);
            (at.node == to.node && at.session == to.session).then_some((name, owner))
        });
        let (name, owner) = owners.next()?;
        if from == Some(name.as_str()) {
            return Some(
                self.runtime
                    .block_on(owner.local.request(owner.target.node.clone(), request)),
            );
        }
        // What is at a cut node reaches no other.
        if from.is_some_and(|from| self.cut.contains(from)) {
            return None;
        }
        self.runtime
            .block_on(owner.link.as_ref()?.request(request))
            .ok()
    }
}

impl Owner {
    fn at(&self, agent: &AgentRef) -> Target {
        Target {
            agent: agent.name.clone(),
            ..self.target.clone()
        }
    }

    fn targets(&self) -> Vec<Target> {
        self.agents.iter().map(|agent| self.at(agent)).collect()
    }

    /// Closes its link and joins its thread, with its app.
    fn end(self, runtime: &Runtime) {
        if let Some(link) = self.link {
            link.close();
        }
        if let Some(serve) = self.serve {
            serve.abort();
            let _ = runtime.block_on(serve);
        }
        drop(self.local);
        let result = self.task.join();
        if !thread::panicking() {
            assert!(matches!(result, Ok(Ok(()))), "owner failed: {result:?}");
        }
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        for owner in self.hosts.values_mut().filter_map(|host| host.owner.take()) {
            owner.end(&self.runtime);
        }
    }
}

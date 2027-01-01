//! The public trial uses a local terminal at the owner, or an authenticated
//! Iroh attachment from the workstation. Cutting the link keeps its owner.

use anyhow::{Result, ensure};
use rig_nodes_conformance::{AgentRef, World};
use rig_nodes_session::{Client, Rights, Session, channel, terminal};
use rig_nodes_transport::{Grant, Link, Node, Op, Reply, Request, Target};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use tokio::{runtime::Runtime, task::JoinHandle};

use super::ports;

struct Host {
    endpoint: Node,
    plugins: Vec<String>,
    owner: Option<Owner>,
}

struct Owner {
    agent: AgentRef,
    target: Target,
    local: Client,
    link: Option<Link>,
    /// Writes its tools started and the outside has not ended.
    writes: Arc<AtomicUsize>,
    serve: JoinHandle<()>,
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
    workstation: Node,
    runtime: Runtime,
}

impl Network {
    pub(super) fn new() -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let workstation = runtime.block_on(Node::loopback())?;
        Ok(Self {
            hosts: BTreeMap::new(),
            cut: BTreeSet::new(),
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
                owner: None,
            },
        );
        Ok(())
    }

    pub(super) fn add(&mut self, outside: &World, agent: &AgentRef) -> Result<()> {
        let Some(host) = self.hosts.get_mut(&agent.node) else {
            anyhow::bail!("unknown host")
        };
        ensure!(host.owner.is_none(), "trial supports one agent per host");
        let (client, owner) = channel();
        let peer = self.workstation.id();
        let local = host.endpoint.id();
        let plugins = host.plugins.clone();
        let world = outside.clone();
        let identity = agent.clone();
        let writes = Arc::new(AtomicUsize::new(0));
        let counted = writes.clone();
        let (send, ready) = std::sync::mpsc::sync_channel(1);
        let task = thread::spawn(move || {
            let path = tempfile::tempdir()?;
            let app = ports::app(&world, &identity.node, &plugins, &identity, counted)?;
            let target = Target {
                node: local.clone(),
                session: uuid::Uuid::new_v4().to_string(),
                agent: identity.name,
            };
            let mut session = Session::open(
                app,
                &path.path().join("receipts"),
                target.node.clone(),
                target.session.clone(),
            )?;
            let rights = Rights {
                submit: true,
                approve: true,
                cancel: false,
            };
            for reader in [peer, local] {
                session.grant(reader, target.agent.clone(), Some(rights));
            }
            send.send(target)
                .map_err(|_| anyhow::anyhow!("owner left"))?;
            owner.run(session)?;
            Ok(())
        });
        let target = ready.recv_timeout(std::time::Duration::from_secs(20))?;
        let endpoint = host.endpoint.clone();
        let access = Grant {
            target: target.clone(),
            peer: self.workstation.id(),
            write: true,
        };
        let daemon = client.clone();
        let serve = self.runtime.spawn(async move {
            endpoint
                .serve(vec![access], move |peer, req| {
                    let daemon = daemon.clone();
                    async move { daemon.request(peer, req).await }
                })
                .await;
        });
        host.owner = Some(Owner {
            agent: agent.clone(),
            target,
            local: client,
            link: None,
            writes,
            serve,
            task,
        });
        self.connect(&agent.node)?;
        Ok(())
    }

    pub(super) fn cut(&mut self, node: &str) -> Option<Target> {
        let owner = self.hosts.get_mut(node)?.owner.as_mut()?;
        self.cut.insert(node.to_owned());
        if let Some(link) = owner.link.take() {
            link.close();
        }
        Some(owner.target.clone())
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
                Ok(target) => back.push(target),
                Err(error) => eprintln!("Could not reach {node} again: {error}"),
            }
        }
        back
    }

    fn connect(&mut self, node: &str) -> Result<Target> {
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
        Ok(owner.target.clone())
    }

    /// Asks the owner itself, so a cut link hides no work. What cannot be
    /// read counts as running: the trial then never looks at rest.
    fn turn(&self, owner: &Owner) -> Turn {
        let read = Request {
            target: owner.target.clone(),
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
        } else if transcript.calls.iter().any(asks) || owner.writes.load(Ordering::SeqCst) > 0 {
            Turn::Waits
        } else {
            Turn::Runs
        }
    }

    /// Whether the turn of `target` goes on only once something outside does.
    pub(super) fn waits(&self, target: &Target) -> bool {
        let mut owners = self.hosts.values().filter_map(|host| host.owner.as_ref());
        owners
            .find(|owner| owner.target == *target)
            .is_some_and(|owner| self.turn(owner) == Turn::Waits)
    }

    /// Whether a session or a link has more to do by itself.
    pub(super) fn working(&self) -> bool {
        let mut owners = self.hosts.values().filter_map(|host| host.owner.as_ref());
        !self.unlinked().is_empty() || owners.any(|owner| self.turn(owner) == Turn::Runs)
    }

    pub(super) fn target(&self, agent: &AgentRef) -> Option<Target> {
        let owner = self.hosts.get(&agent.node)?.owner.as_ref()?;
        (owner.agent == *agent).then(|| owner.target.clone())
    }

    pub(super) fn send(&self, from: Option<&str>, request: Request) -> Option<Reply> {
        let owner = self
            .hosts
            .values()
            .filter_map(|h| h.owner.as_ref())
            .find(|o| o.target == request.target)?;
        if from == Some(&owner.agent.node) {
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

impl Drop for Network {
    fn drop(&mut self) {
        for owner in self.hosts.values_mut().filter_map(|host| host.owner.take()) {
            if let Some(link) = owner.link {
                link.close();
            }
            owner.serve.abort();
            let _ = self.runtime.block_on(owner.serve);
            drop(owner.local);
            let result = owner.task.join();
            if !thread::panicking() {
                assert!(matches!(result, Ok(Ok(()))), "owner failed: {result:?}");
            }
        }
    }
}

//! The public trial uses a local terminal at the owner, or an authenticated
//! Iroh attachment from the workstation. Cutting the link keeps its owner.

use anyhow::{Result, ensure};
use rig_nodes_conformance::{AgentRef, World};
use rig_nodes_session::{Client, Rights, Session, channel};
use rig_nodes_transport::{Grant, Link, Node, Op, Reply, Request, Target};
use std::{collections::BTreeMap, thread};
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
    serve: JoinHandle<()>,
    task: thread::JoinHandle<Result<()>>,
}

pub(super) struct Network {
    hosts: BTreeMap<String, Host>,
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
        let (send, ready) = std::sync::mpsc::sync_channel(1);
        let task = thread::spawn(move || {
            let path = tempfile::tempdir()?;
            let app = ports::app(&world, &identity.node, &plugins, &identity)?;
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
            serve,
            task,
        });
        self.heal(&agent.node)?;
        Ok(())
    }

    pub(super) fn cut(&mut self, node: &str) -> Option<Target> {
        let owner = self.hosts.get_mut(node)?.owner.as_mut()?;
        owner.link.take()?.close();
        Some(owner.target.clone())
    }

    pub(super) fn heal(&mut self, node: &str) -> Result<Target> {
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

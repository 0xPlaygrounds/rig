//! Machines with an Iroh endpoint each. One that runs agents has its session
//! in a thread of its own, with the plugin in it and its log on disk.

use anyhow::{Context, Result, ensure};
use rig_harness::prelude::{ActiveTurn, App, Author, Deliver, DeliveryMode, Wake};
use rig_harness::prelude::{Conversation, Entry};
use rig_harness::rig_ecs::prelude::{Agent, AgentId, Entity, ForkAgent, Has, SystemPrompt, With};
use rig_memory::DirStore;
use rig_node::{Client, Node as Session, NodePlugin};
use rig_nodes::{Grant, Grants, Link, Node, Reader, Reply, Request, Target};
use rig_nodes_conformance::{AgentRef, World, separate};
use std::collections::{BTreeMap, BTreeSet};
use std::future::poll_fn;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;
use std::thread;
use std::time::Duration;
use tokio::{runtime::Runtime, task::JoinHandle};

use super::ports::{self, Issued, Names, Writes};

/// What of a session outlives its process.
struct Home {
    agents: Vec<AgentRef>,
    session: String,
    issued: Issued,
    /// The product's ids of agents that are not called by the story's name.
    ids: BTreeMap<String, String>,
    names: Names,
    dir: tempfile::TempDir,
}

impl Home {
    fn id(&self, agent: &AgentRef) -> String {
        let id = self.ids.get(&agent.name);
        id.cloned().unwrap_or_else(|| agent.name.clone())
    }
}

struct Host {
    endpoint: Node,
    /// What its present pairing is called at the others. All it sends goes by it.
    pairing: String,
    plugins: Vec<String>,
    home: Option<Home>,
    owner: Option<Owner>,
}

struct Owner {
    client: Client,
    /// What a test does to the session between two frames.
    orders: Sender<Box<dyn FnOnce(&mut App) + Send>>,
    wake: Wake,
    /// What the other machines may reach. It changes while it serves.
    grants: Grants,
    writes: Writes,
    /// How many requests came over a link and were put in the queue.
    queued: Arc<AtomicUsize>,
    store: DirStore,
    serve: JoinHandle<()>,
    task: thread::JoinHandle<()>,
}

pub(super) struct Network {
    hosts: BTreeMap<String, Host>,
    /// The links, by the machine that made each and the one it is to.
    links: BTreeMap<(String, String), Arc<Link>>,
    /// The machines the network does not reach.
    cut: BTreeSet<String>,
    /// The machines the person took out.
    unpaired: BTreeSet<String>,
    /// The pairing of each machine by its endpoint, as the links go by that.
    pairings: Arc<Mutex<BTreeMap<String, String>>>,
    runtime: Runtime,
}

impl Network {
    pub(super) fn new() -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        Ok(Self {
            hosts: BTreeMap::new(),
            links: BTreeMap::new(),
            cut: BTreeSet::new(),
            unpaired: BTreeSet::new(),
            pairings: Arc::default(),
            runtime,
        })
    }

    pub(super) fn start(&mut self, name: &str, plugins: &[String]) -> Result<()> {
        ensure!(!self.hosts.contains_key(name), "it is there already");
        // Another session of a machine is the same machine to all others.
        let machine = name
            .split_once('/')
            .and_then(|(node, _)| self.hosts.get(node));
        let endpoint = match machine {
            Some(host) => host.endpoint.clone(),
            None => self.runtime.block_on(Node::loopback())?,
        };
        let host = Host {
            endpoint,
            pairing: uuid::Uuid::new_v4().simple().to_string(),
            plugins: plugins.to_vec(),
            home: None,
            owner: None,
        };
        self.hosts.insert(name.to_owned(), host);
        self.names_pairings();
        self.grant();
        Ok(())
    }

    pub(super) fn add(&mut self, outside: &World, agent: &AgentRef) -> Result<()> {
        let host = self.hosts.get_mut(&agent.node).context("unknown host")?;
        let new = Home {
            agents: Vec::new(),
            session: uuid::Uuid::new_v4().to_string(),
            issued: Issued::default(),
            ids: BTreeMap::new(),
            names: Names::default(),
            dir: tempfile::tempdir()?,
        };
        let home = host.home.get_or_insert(new);
        home.agents.push(agent.clone());
        let mind = ports::mind(outside, (agent, &agent.name), &home.issued)?;
        if host.owner.is_some() {
            // The others go on meanwhile.
            self.order(&agent.node, move |app| ports::enter(app.world_mut(), mind))?;
        } else {
            self.boot(outside, &agent.node)?;
        }
        self.grant();
        self.reconnect();
        Ok(())
    }

    /// Has `fork` go on from all that `agent` has, in the same session.
    pub(super) fn fork(
        &mut self,
        outside: &World,
        (agent, before): (&AgentRef, Option<&str>),
        fork: &AgentRef,
    ) -> Result<()> {
        let cut = before.map(str::to_owned);
        // Rig forks no agent that has a call in the background.
        let busy = self
            .owner(&agent.node)
            .is_some_and(|it| it.writes.wait(&agent.name));
        ensure!(!busy, "it has a call in the background");
        let source = self.id(agent).context("no such agent")?;
        let (send, before) = channel();
        self.order(&agent.node, move |app| {
            let world = app.world_mut();
            let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
            let all: Vec<(Entity, String)> = agents
                .iter(world)
                .map(|(entity, id)| (entity, id.0.clone()))
                .collect();
            let source = all.iter().find(|(_, id)| *id == source).map(|(it, _)| *it);
            let conversation = source.and_then(|it| world.get::<Conversation>(it));
            // The last message it keeps, if it is not to have all.
            let through = cut.as_ref().map(|text| {
                let conversation = conversation?;
                let mut messages = conversation.messages().iter();
                let at = messages.position(|message| {
                    let message = serde_json::to_string(message).unwrap_or_default();
                    message.contains(text.as_str())
                })?;
                conversation.id(at.checked_sub(1)?)
            });
            let asked = match (source, through) {
                (Some(source), None) => Some(ForkAgent::new(source, None)),
                (Some(source), Some(Some(through))) => Some(ForkAgent::new(source, Some(through))),
                // It was the first, so there is nothing to go on from.
                _ => None,
            };
            let asks = asked.is_some();
            if let Some(asked) = asked {
                world.spawn(asked);
            }
            let ids = all.into_iter().map(|(_, id)| id);
            let _ = send.send(asks.then(|| ids.collect::<BTreeSet<_>>()));
        })?;
        let before: BTreeSet<String> = before.recv()?.context("nothing is before that")?;
        let began = std::time::Instant::now();
        let id = loop {
            let (send, now) = channel();
            self.order(&agent.node, move |app| {
                let world = app.world_mut();
                let mut agents = world.query_filtered::<&AgentId, With<Agent>>();
                let all: Vec<String> = agents.iter(world).map(|id| id.0.clone()).collect();
                let _ = send.send(all);
            })?;
            let now: Vec<String> = now.recv()?;
            if let Some(new) = now.into_iter().find(|id| !before.contains(id)) {
                break new;
            }
            ensure!(began.elapsed() < Duration::from_secs(10), "no fork came");
            thread::sleep(Duration::from_millis(5));
        };
        let host = self.hosts.get_mut(&agent.node).context("unknown host")?;
        let home = host.home.as_mut().context("no session")?;
        home.agents.push(fork.clone());
        home.ids.insert(fork.name.clone(), id.clone());
        home.names.note(&id, &fork.name);
        home.issued.copy(&agent.name, &fork.name);
        let (_, prompt, connection) = ports::mind(outside, (fork, &id), &home.issued)?;
        self.order(&agent.node, move |app| {
            let world = app.world_mut();
            let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
            let new = agents.iter(world).find(|(_, agent)| agent.0 == id);
            if let Some((entity, _)) = new {
                let mut entity = world.entity_mut(entity);
                entity.insert((connection, SystemPrompt(prompt.0)));
            }
        })?;
        self.grant();
        Ok(())
    }

    /// Takes back what `agent` was told from `text` on.
    pub(super) fn rewind(&self, agent: &AgentRef, text: &str) -> Result<()> {
        let id = self.id(agent).context("no such agent")?;
        let (send, did) = channel();
        let text = serde_json::to_string(text)?;
        self.order(&agent.node, move |app| {
            let world = app.world_mut();
            let mut agents = world
                .query_filtered::<(&AgentId, &mut Conversation, Has<ActiveTurn>), With<Agent>>();
            let found = agents.iter_mut(world).find(|(agent, ..)| agent.0 == id);
            let did = found.is_some_and(|(_, mut conversation, runs)| {
                // Rig changes no conversation under a turn.
                if runs {
                    return false;
                }
                let mut messages = conversation.messages().iter();
                let at = messages.position(|message| {
                    let message = serde_json::to_string(message).unwrap_or_default();
                    message.contains(text.trim_matches('"'))
                });
                let Some(at) = at else { return false };
                conversation.splice(at.., std::iter::empty::<Entry>(), Author::user());
                true
            });
            let _ = send.send(did);
        })?;
        ensure!(did.recv()?, "it is not there");
        Ok(())
    }

    /// The product's id of `agent`.
    pub(super) fn id(&self, agent: &AgentRef) -> Option<String> {
        let home = self.hosts.get(&agent.node)?.home.as_ref()?;
        home.agents.contains(agent).then(|| home.id(agent))
    }

    /// Has the session of `node` do `order`, and waits until it did.
    pub(super) fn order(
        &self,
        node: &str,
        order: impl FnOnce(&mut App) + Send + 'static,
    ) -> Result<()> {
        let owner = self.owner(node).context("no session")?;
        let (done, wait) = channel();
        let order: Box<dyn FnOnce(&mut App) + Send> = Box::new(move |app| {
            order(app);
            let _ = done.send(());
        });
        ensure!(owner.orders.send(order).is_ok(), "the session ended");
        owner.wake.wake();
        Ok(wait.recv_timeout(Duration::from_secs(20))?)
    }

    /// Holds the session of `node` between two frames, until what it returns is
    /// dropped.
    pub(super) fn hold(&self, node: &str) -> Result<Sender<()>> {
        let owner = self.owner(node).context("no session")?;
        let (held, wait) = channel();
        let (release, released) = channel::<()>();
        let order: Box<dyn FnOnce(&mut App) + Send> = Box::new(move |_| {
            let _ = held.send(());
            let _ = released.recv();
        });
        ensure!(owner.orders.send(order).is_ok(), "the session ended");
        owner.wake.wake();
        wait.recv_timeout(Duration::from_secs(20))?;
        Ok(release)
    }

    /// The writes of the session of `node`, and how many requests reached its
    /// queue.
    pub(super) fn watch(&self, node: &str) -> Option<(Writes, Arc<AtomicUsize>)> {
        let owner = self.owner(node)?;
        Some((owner.writes.clone(), owner.queued.clone()))
    }

    /// Sends by the link of the machine `from`, and waits for nothing.
    pub(super) fn send_off(
        &self,
        (from, to): (&str, &str),
        request: Request,
    ) -> Option<JoinHandle<Option<Reply>>> {
        let link = self.links.get(&(from.to_owned(), to.to_owned()))?.clone();
        let asked = async move { link.request(request).await.ok() };
        Some(self.runtime.spawn(asked))
    }

    /// What came of it, if anything does in a while.
    pub(super) fn came(&self, sent: JoinHandle<Option<Reply>>) -> Option<Reply> {
        let wait = async { tokio::time::timeout(Duration::from_secs(15), sent).await };
        self.runtime.block_on(wait).ok()?.ok()?
    }

    fn owner(&self, node: &str) -> Option<&Owner> {
        self.hosts.get(node)?.owner.as_ref()
    }

    /// Lets each machine that is not taken out reach every agent of the others.
    fn grant(&self) {
        for (name, host) in &self.hosts {
            let (Some(home), Some(owner)) = (&host.home, &host.owner) else {
                continue;
            };
            let others = self.hosts.iter();
            let others = others.filter(|(other, _)| *other != name && !separate(other));
            for (other, client) in others {
                for agent in &home.agents {
                    let (peer, target) = (client.endpoint.id(), at(host, home, agent));
                    if self.unpaired.contains(other) {
                        owner.grants.remove(&peer, &target);
                    } else {
                        let write = true;
                        owner.grants.set(Grant {
                            peer,
                            target,
                            write,
                        });
                    }
                }
            }
        }
    }

    fn names_pairings(&self) {
        let hosts = self.hosts.iter().filter(|(name, _)| !separate(name));
        let all = hosts.map(|(_, host)| (host.endpoint.id(), host.pairing.clone()));
        let mut pairings = self.pairings.lock().unwrap_or_else(PoisonError::into_inner);
        *pairings = all.collect();
    }

    /// Takes the machine `node` out, as `rig node unpair` does at each of the others:
    /// what it has waiting first, then its rights, then its links.
    pub(super) fn unpair(&mut self, node: &str) -> Result<()> {
        let gone = self.takes_out(node)?;
        self.is_out(node, gone)
    }

    fn takes_out(&mut self, node: &str) -> Result<Vec<tokio::sync::oneshot::Receiver<()>>> {
        let pairing = self
            .hosts
            .get(node)
            .context("unknown host")?
            .pairing
            .clone();
        let others = self.hosts.iter().filter(|(name, _)| *name != node);
        let owners = others.filter_map(|(_, host)| host.owner.as_ref());
        let gone = owners.map(|owner| owner.client.remove(pairing.clone()));
        let gone = gone.collect();
        self.unpaired.insert(node.to_owned());
        self.grant();
        Ok(gone)
    }

    fn is_out(&mut self, node: &str, gone: Vec<tokio::sync::oneshot::Receiver<()>>) -> Result<()> {
        for gone in gone {
            let wait = async { tokio::time::timeout(Duration::from_secs(20), gone).await };
            self.runtime.block_on(wait)??;
        }
        self.unlink(node);
        Ok(())
    }

    /// The machine `from` sends `request` and is taken out, both while the session
    /// that it goes to stands between two frames. What came of the request.
    pub(super) fn takeout(&mut self, from: &str, request: Request) -> Result<Option<Reply>> {
        let mut hosts = self.hosts.iter().filter(|(name, _)| !separate(name));
        let to = hosts.find(|(_, host)| host.endpoint.id() == request.target.node);
        let to = to.context("unknown host")?.0.clone();
        let held = self.hold(&to)?;
        let sent = self.send_off((from, &to), request).context("no link")?;
        // It is in the queue of the session by then, or comes to it too late.
        thread::sleep(Duration::from_millis(10));
        let gone = self.takes_out(from)?;
        drop(held);
        let came = self.came(sent);
        self.is_out(from, gone)?;
        Ok(came)
    }

    /// The session of `agent`, whose machine is down, goes on in a Rig without the
    /// links. The person says `text`, and it ends once that is answered.
    pub(super) fn apart(
        &mut self,
        outside: &World,
        agent: &AgentRef,
        text: &str,
        readable: bool,
    ) -> Result<()> {
        let node = agent.node.as_str();
        let host = self.hosts.get(node).context("unknown host")?;
        ensure!(host.owner.is_none(), "it runs");
        let home = host.home.as_ref().context("no session")?;
        let folder = tempfile::tempdir()?;
        let machine = Self::folder(folder.path())?;
        let identity = serde_json::json!({"name": "home", "id": host.endpoint.id()});
        Self::private(&machine.join("identity"), &identity.to_string())?;
        let others = self
            .hosts
            .iter()
            .filter(|(name, _)| *name != node && !separate(name) && !self.unpaired.contains(*name));
        let pins = others.map(|(name, host)| {
            let (id, pairing) = (host.endpoint.id(), host.pairing.as_str());
            serde_json::json!([name, {"id": id, "pairing": pairing, "added": "2027-01-01",
                "complete": true}])
        });
        let pins: Vec<serde_json::Value> = pins.collect();
        // Who took this machine out did so at home. Here the others are paired still.
        let pins = match readable {
            true => serde_json::Value::from(pins).to_string(),
            false => "broken".to_owned(),
        };
        Self::private(&machine.join("peers"), &pins)?;
        let store = DirStore::open(home.dir.path())?;
        let agents = home.agents.iter().map(|it| (it.clone(), home.id(it)));
        let agents: Vec<_> = agents.collect();
        let kept = (
            store,
            Writes::default(),
            home.issued.clone(),
            home.names.clone(),
        );
        let (plugins, id) = (host.plugins.clone(), home.id(agent));
        let plugin = Err(folder.path().to_owned());
        let (mut app, _wakes) = ports::app((outside, node), &plugins, &agents, kept, plugin)?;
        let world = app.world_mut();
        let mut all = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let found = all.iter(world).find(|(_, agent)| agent.0 == id);
        let entity = found.context("it has no such agent")?.0;
        let words = Deliver::new(entity, text, DeliveryMode::Steer);
        world.trigger(words);
        let (began, mut ran, mut rests) = (std::time::Instant::now(), false, 0);
        while rests < 30 {
            app.update();
            let works = app.world().get::<ActiveTurn>(entity).is_some();
            // A turn can begin and end in one frame.
            let taken = app.world().get::<Conversation>(entity).is_some_and(|it| {
                let messages = it.messages().iter();
                let mut texts = messages.map(|it| serde_json::to_string(it).unwrap_or_default());
                texts.any(|it| it.contains(text))
            });
            ran |= works || taken;
            rests = if ran && !works { rests + 1 } else { 0 };
            ensure!(began.elapsed() < Duration::from_secs(10), "no answer came");
            thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }

    /// The folder of a machine's identity in the home `root`.
    fn folder(root: &std::path::Path) -> Result<std::path::PathBuf> {
        use std::os::unix::fs::DirBuilderExt;
        let folder = root.join("node/self");
        let mut build = std::fs::DirBuilder::new();
        build.recursive(true).mode(0o700).create(&folder)?;
        Ok(folder)
    }

    fn private(path: &std::path::Path, text: &str) -> Result<()> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = std::fs::File::options();
        let mut file = options.write(true).create(true).mode(0o600).open(path)?;
        Ok(file.write_all(text.as_bytes())?)
    }

    /// Takes it in again, under another name, as each pairing has one of its own.
    pub(super) fn pair(&mut self, node: &str) -> bool {
        let back = self.unpaired.remove(node);
        if let Some(host) = self.hosts.get_mut(node).filter(|_| back) {
            host.pairing = uuid::Uuid::new_v4().simple().to_string();
        }
        self.names_pairings();
        self.grant();
        back
    }

    fn unlink(&mut self, node: &str) {
        self.links.retain(|(from, to), link| {
            let gone = from == node || to == node;
            if gone {
                link.close();
            }
            !gone
        });
    }

    /// Ends the session of `node` as it stands: nothing tells the app that it
    /// ends. With `power`, what was not synced is gone from its disk.
    /// What was not is kept in part, by what `power` says: to where it was synced,
    /// to some end of a record or in one, or all but the last records of one file.
    pub(super) fn crash(&mut self, node: &str, power: Option<u64>) -> Result<()> {
        let host = self.hosts.get_mut(node).context("unknown host")?;
        let owner = host.owner.take().context("no session")?;
        let store = owner.store.clone();
        owner.end(&self.runtime);
        self.unlink(node);
        let (mut dice, unsynced) = (power.unwrap_or(0), store.unsynced());
        let way = dice % 3;
        let last = usize::try_from(dice / 3 % 7).unwrap_or(0) % unsynced.len().max(1);
        for (at, (path, synced)) in unsynced.into_iter().enumerate() {
            if power.is_none() {
                break;
            }
            let bytes = std::fs::read(&path).unwrap_or_default();
            let from = usize::try_from(synced)?;
            let ends = bytes.iter().enumerate().skip(from);
            let mut ends: Vec<usize> = ends
                .filter(|(_, byte)| **byte == b'\n')
                .map(|(at, _)| at + 1)
                .collect();
            ends.insert(0, from);
            dice = dice
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            let roll = usize::try_from((dice >> 33) % 1_000)?;
            let end = match way {
                0 => 0,
                1 => roll % ends.len(),
                _ if at == last => ends.len().saturating_sub(2 + roll % 3),
                _ => ends.len() - 1,
            };
            let mut kept = ends.get(end).copied().unwrap_or(from);
            if way == 1 && roll % 10 == 0 {
                // A record that was written in part.
                kept = (kept + 1 + roll / 10).min(bytes.len().max(from));
            }
            let kept = u64::try_from(kept)?;
            let file = std::fs::File::options().write(true).open(&path);
            println!("power cut: {} keeps {kept} bytes", path.display());
            match file {
                Ok(_) if kept == 0 => std::fs::remove_file(&path)?,
                Ok(file) => file.set_len(kept)?,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    /// Starts the session of `node`, from its disk if it had one.
    pub(super) fn boot(&mut self, outside: &World, node: &str) -> Result<()> {
        let host = self.hosts.get(node).context("unknown host")?;
        ensure!(host.owner.is_none(), "it runs already");
        let home = host.home.as_ref().context("no session")?;
        let store = DirStore::open(home.dir.path())?;
        let writes = Writes::default();
        let (world, name, plugins) = (outside.clone(), node.to_owned(), host.plugins.clone());
        let agents = home.agents.iter().map(|it| (it.clone(), home.id(it)));
        let (agents, id): (Vec<_>, _) = (agents.collect(), home.session.clone());
        let kept = (
            store.clone(),
            writes.clone(),
            home.issued.clone(),
            home.names.clone(),
        );
        let busy = writes.clone();
        let known = self
            .hosts
            .iter()
            .filter(|(other, _)| !self.unpaired.contains(*other) && !separate(other));
        let known: Vec<_> = known.map(|(_, host)| host.pairing.clone()).collect();
        let plugin = NodePlugin::new(host.endpoint.id(), id, known);
        let (orders, todo) = channel::<Box<dyn FnOnce(&mut App) + Send>>();
        let (ready, started) = channel();
        let task = thread::spawn(move || {
            let plugin = Ok(plugin);
            let app = ports::app((&world, name.as_str()), &plugins, &agents, kept, plugin);
            let (mut app, wakes) = match app {
                Ok(app) => app,
                Err(error) => return drop(ready.send(Err(error))),
            };
            let client = app.world().resource::<Session>().client();
            let wake = app.world().resource::<Wake>().clone();
            if ready.send(Ok((client, wake))).is_err() {
                return;
            }
            // The loop of an app without a screen: a frame for each wake. The
            // outside wakes nobody, so while it has a write it is asked often.
            loop {
                match todo.try_recv() {
                    Ok(order) => order(&mut app),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
                app.update();
                let rest = if busy.any() { 5 } else { 500 };
                let _ = wakes.recv_timeout(Duration::from_millis(rest));
                while wakes.try_recv().is_ok() {}
            }
        });
        let (client, wake): (Client, Wake) = started.recv_timeout(Duration::from_secs(20))??;
        let (grants, endpoint) = (Grants::default(), host.endpoint.clone());
        let (served, session) = (grants.clone(), client.clone());
        let pairings = self.pairings.clone();
        let queued = Arc::new(AtomicUsize::new(0));
        let count = queued.clone();
        // One session of a machine has its links.
        let links = !separate(node);
        let serve = self.runtime.spawn(async move {
            if !links {
                return;
            }
            endpoint
                .serve(served, move |pending| {
                    let (session, count) = (session.clone(), count.clone());
                    // The links go by pairings, which these endpoints know nothing of.
                    let all = pairings
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .clone();
                    let read = pending.request().op.reads();
                    // Its right is looked at as the session takes it.
                    async move {
                        let admit = Box::new(move || {
                            let (peer, request) = pending.accept()?;
                            Ok((all.get(&peer).cloned().unwrap_or(peer), request))
                        });
                        let mut asked = pin!(session.ask(read, admit));
                        // It is in the queue once it was polled.
                        let first = poll_fn(|cx| Poll::Ready(asked.as_mut().poll(cx))).await;
                        count.fetch_add(1, Ordering::SeqCst);
                        match first {
                            Poll::Ready(reply) => reply,
                            Poll::Pending => asked.await,
                        }
                    }
                })
                .await;
        });
        let owner = Owner {
            client,
            orders,
            wake,
            grants,
            writes,
            queued,
            store,
            serve,
            task,
        };
        if let Some(host) = self.hosts.get_mut(node) {
            host.owner = Some(owner);
        }
        self.grant();
        Ok(())
    }

    pub(super) fn cut(&mut self, node: &str) -> bool {
        self.unlink(node);
        self.hosts.contains_key(node) && self.cut.insert(node.to_owned())
    }

    /// The network reaches `node` again. [`Self::reconnect`] makes the links.
    pub(super) fn heal(&mut self, node: &str) -> bool {
        self.cut.remove(node)
    }

    /// The links that could be and are not.
    fn unlinked(&self) -> Vec<(String, String)> {
        let reached = |name: &&String| {
            !self.cut.contains(*name) && !self.unpaired.contains(*name) && !separate(name)
        };
        let to = self.hosts.iter().filter(|(_, host)| host.owner.is_some());
        let to: Vec<_> = to.map(|(name, _)| name).filter(reached).collect();
        let from = self.hosts.keys().filter(reached);
        let all = from.flat_map(|from| to.iter().map(move |to| (from.clone(), (*to).clone())));
        all.filter(|ends| ends.0 != ends.1 && !self.links.contains_key(ends))
            .collect()
    }

    /// Links again what the network reaches.
    pub(super) fn reconnect(&mut self) {
        for ends in self.unlinked() {
            let (Some(from), Some(to)) = (self.hosts.get(&ends.0), self.hosts.get(&ends.1)) else {
                continue;
            };
            let link = from.endpoint.connect(to.endpoint.address());
            match self.runtime.block_on(link) {
                Ok(link) => drop(self.links.insert(ends, Arc::new(link))),
                Err(error) => eprintln!("No link for {ends:?}: {error}"),
            }
        }
    }

    /// Whether a session or a link has more to do by itself. The session is
    /// asked, also when no link reaches it. A turn whose write is on its way
    /// waits for the outside.
    pub(super) fn working(&self) -> bool {
        let busy = |(node, agent): (&String, &AgentRef)| {
            let Some(target) = self.target(agent) else {
                return false;
            };
            let mut reader = Reader::new(target);
            let asked = reader.next();
            let reply = self.send(node, asked.clone());
            // One that cannot be read is never taken to be at rest.
            let read = reply.is_some_and(|reply| reader.take(&asked, reply).is_some());
            let waits = self
                .owner(node)
                .is_some_and(|it| it.writes.wait(&agent.name));
            !read || reader.turn().is_some() && !waits
        };
        let running = self.hosts.iter().filter(|(_, host)| host.owner.is_some());
        let mut agents = running.flat_map(|(node, host)| {
            let agents = host.home.iter().flat_map(|home| &home.agents);
            agents.map(move |agent| (node, agent))
        });
        !self.unlinked().is_empty() || agents.any(busy)
    }

    pub(super) fn target(&self, agent: &AgentRef) -> Option<Target> {
        let host = self.hosts.get(&agent.node)?;
        let home = host.home.as_ref()?;
        home.agents.contains(agent).then(|| at(host, home, agent))
    }

    /// Asks for a window at the machine `from`: by its link, or in the
    /// session itself at the machine that runs it. `None` if nothing comes
    /// back.
    pub(super) fn send(&self, from: &str, request: Request) -> Option<Reply> {
        let is = |host: &Host| host.endpoint.id() == request.target.node;
        let own = self.hosts.get_key_value(from).filter(|(_, host)| is(host));
        let mut hosts = self.hosts.iter();
        let (to, host) = own.or_else(|| hosts.find(|(_, host)| is(host)))?;
        if to == from {
            let client = &host.owner.as_ref()?.client;
            let asked = client.request(host.endpoint.id(), request);
            return Some(self.runtime.block_on(asked));
        }
        let link = self.links.get(&(from.to_owned(), to.clone()))?;
        self.runtime.block_on(link.request(request)).ok()
    }
}

fn at(host: &Host, home: &Home, agent: &AgentRef) -> Target {
    Target {
        node: host.endpoint.id(),
        session: home.session.clone(),
        agent: home.id(agent),
    }
}

impl Owner {
    /// Joins its thread, with its app.
    fn end(self, runtime: &Runtime) {
        self.serve.abort();
        let _ = runtime.block_on(self.serve);
        drop(self.orders);
        self.wake.wake();
        let ended = self.task.join();
        assert!(ended.is_ok() || thread::panicking(), "the session failed");
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        for (_, link) in std::mem::take(&mut self.links) {
            link.close();
        }
        for owner in self.hosts.values_mut().filter_map(|host| host.owner.take()) {
            owner.end(&self.runtime);
        }
    }
}

//! Machines with an Iroh endpoint each. One that runs agents has its session
//! in a thread of its own, with the plugin in it and its log on disk.

use anyhow::{Context, Result, ensure};
use rig_harness::prelude::{App, Wake};
use rig_memory::DirStore;
use rig_node::{Client, Node as Session, NodePlugin};
use rig_nodes::{Grant, Grants, Link, Node, Reader, Reply, Request, Target};
use rig_nodes_conformance::{AgentRef, World};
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

use super::ports::{self, Issued, Writes};

/// What of a session outlives its process.
struct Home {
    agents: Vec<AgentRef>,
    session: String,
    issued: Issued,
    dir: tempfile::TempDir,
}

struct Host {
    endpoint: Node,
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
    pairings: Pairings,
    runtime: Runtime,
}

/// How often each machine was taken out, by the id of its endpoint. What was sent names
/// the pairing and not the machine, and one that is paired again has another.
#[derive(Clone, Default)]
struct Pairings(Arc<Mutex<BTreeMap<String, usize>>>);

impl Pairings {
    /// What names the pairing of `peer` now.
    fn of(&self, peer: &str) -> String {
        let times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        format!("{peer}-{}", times.get(peer).copied().unwrap_or_default())
    }

    fn end(&self, peer: String) {
        let mut times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *times.entry(peer).or_default() += 1;
    }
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
            pairings: Pairings::default(),
            runtime,
        })
    }

    pub(super) fn start(&mut self, name: &str, plugins: &[String]) -> Result<()> {
        ensure!(!self.hosts.contains_key(name), "it is there already");
        let host = Host {
            endpoint: self.runtime.block_on(Node::loopback())?,
            plugins: plugins.to_vec(),
            home: None,
            owner: None,
        };
        self.hosts.insert(name.to_owned(), host);
        self.grant();
        Ok(())
    }

    pub(super) fn add(&mut self, outside: &World, agent: &AgentRef) -> Result<()> {
        let host = self.hosts.get_mut(&agent.node).context("unknown host")?;
        let new = Home {
            agents: Vec::new(),
            session: uuid::Uuid::new_v4().to_string(),
            issued: Issued::default(),
            dir: tempfile::tempdir()?,
        };
        let home = host.home.get_or_insert(new);
        home.agents.push(agent.clone());
        let mind = ports::mind(outside, agent, &home.issued)?;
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
            for (other, client) in self.hosts.iter().filter(|(other, _)| *other != name) {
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

    /// Takes the machine `node` out of each other one. First its rights, then what it has
    /// waiting, then its links. It stays itself: what it sent at home is not touched.
    pub(super) fn unpair(&mut self, node: &str) -> Result<()> {
        let peer = self.hosts.get(node).context("unknown host")?.endpoint.id();
        self.unpaired.insert(node.to_owned());
        self.grant();
        for (_, host) in self.hosts.iter().filter(|(other, _)| *other != node) {
            if let Some(owner) = &host.owner {
                owner.client.remove(self.pairings.of(&peer));
            }
        }
        self.pairings.end(peer);
        self.unlink(node);
        Ok(())
    }

    pub(super) fn pair(&mut self, node: &str) -> bool {
        let back = self.unpaired.remove(node);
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
    pub(super) fn crash(&mut self, node: &str, power: bool) -> Result<()> {
        let host = self.hosts.get_mut(node).context("unknown host")?;
        let owner = host.owner.take().context("no session")?;
        let store = owner.store.clone();
        owner.end(&self.runtime);
        self.unlink(node);
        for (path, kept) in store.unsynced().into_iter().filter(|_| power) {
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
        let (agents, id) = (home.agents.clone(), home.session.clone());
        let kept = (store.clone(), writes.clone(), home.issued.clone());
        let busy = writes.clone();
        let known = self
            .hosts
            .iter()
            .filter(|(other, _)| !self.unpaired.contains(*other));
        let known = known.map(|(_, host)| self.pairings.of(&host.endpoint.id()));
        let known: Vec<_> = known.collect();
        let plugin = NodePlugin::new(host.endpoint.id(), id, known);
        let (orders, todo) = channel::<Box<dyn FnOnce(&mut App) + Send>>();
        let (ready, started) = channel();
        let task = thread::spawn(move || {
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
        let serve = self.runtime.spawn(async move {
            endpoint
                .serve(served, move |pending| {
                    let (session, count) = (session.clone(), count.clone());
                    let pairings = pairings.clone();
                    let read = pending.request().op.reads();
                    // Its right is looked at as the session takes it.
                    async move {
                        let admit = Box::new(move || {
                            let (peer, request) = pending.accept()?;
                            Ok((pairings.of(&peer), request))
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
        let reached = |name: &&String| !self.cut.contains(*name) && !self.unpaired.contains(*name);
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
        let mut hosts = self.hosts.iter();
        let (to, host) = hosts.find(|(_, host)| host.endpoint.id() == request.target.node)?;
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
        agent: agent.name.clone(),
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

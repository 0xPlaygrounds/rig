use super::{Connection, DEADLINE, Grant, Grants, Link, Node, Pending};
use crate::{Reply, Target};
use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_URL_SAFE_NO_PAD as BASE64};
use iroh::{
    Endpoint, EndpointId,
    endpoint::{Builder, WeakConnectionHandle, presets},
};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant, SystemTime},
};
use store::{Pin, Store};
use subtle::ConstantTimeEq;
use tokio::sync::oneshot;
use tokio::{sync::Notify, task::JoinSet, time::timeout};
use uuid::Uuid;
use zeroize::Zeroizing;

mod store;
#[cfg(test)]
mod tests;

const PAIR: &[u8] = b"rig/nodes/pair/1";
pub(super) const PAIRED: &[u8] = b"rig/nodes/paired/1";
const LIFETIME: Duration = Duration::from_secs(600);
const MAX_HELLO: usize = 256;

const STOP: &str = "Storage update uncertain. All links stopped. Restart and inspect rig-node status before continuing.";
const USED: &str = "WARNING: invitation already used";
pub(super) const CONFIRM_LIMIT: Duration = Duration::from_secs(180);

fn words(conn: &Connection) -> Result<String> {
    let mut bytes = [0; 4];
    conn.export_keying_material(&mut bytes, b"rig-node-check", PAIR)
        .ok()
        .context("check words unavailable")?;
    let list = bip39::Language::English.word_list();
    let word = |v: u16| {
        list.get(usize::from(v & 2047))
            .copied()
            .context("invalid word index")
    };
    let [a, b, c, d] = bytes;
    Ok(format!(
        "{} {}",
        word(u16::from_be_bytes([a, b]))?,
        word(u16::from_be_bytes([c, d]))?
    ))
}

/// Compare this name and both words with the joining machine before accepting.
pub struct PairCheck {
    pub name: String,
    pub words: String,
    decision: oneshot::Sender<bool>,
    finished: oneshot::Receiver<()>,
}

impl PairCheck {
    /// Return only after both machines have saved the pairing.
    pub async fn confirm(self, yes: bool) -> Result<()> {
        self.decision.send(yes).ok().context("pairing expired")?;
        ensure!(yes, "pairing declined");
        self.finished
            .await
            .context("pairing incomplete; inspect status")
    }
}

#[derive(Clone, Copy)]
struct Expiry {
    started: Instant,
    wall: SystemTime,
}

impl Expiry {
    fn valid(self) -> bool {
        self.started.elapsed() < LIFETIME && self.wall.elapsed().is_ok_and(|age| age < LIFETIME)
    }
}

struct Invitation {
    secret: Zeroizing<[u8; 16]>,
    expires: Expiry,
    check: oneshot::Sender<PairCheck>,
}

struct Used {
    secret: Zeroizing<[u8; 16]>,
    name: String,
    expires: Expiry,
}

struct Book {
    store: Store,
    invite: Option<Invitation>,
    used: Vec<Used>,
    stopped: bool,
    epoch: Uuid,
    targets: HashSet<Target>,
    outgoing: HashMap<EndpointId, Connection>,
    incoming: Vec<WeakConnectionHandle>,
}

pub(super) struct Pairing {
    book: Mutex<Book>,
    grants: Grants,
    changed: Notify,
}

impl Pairing {
    fn lock(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn grant(&self, pairing: &str, target: &Target) {
        self.grants.set(Grant {
            peer: pairing.to_owned(),
            target: target.clone(),
            write: true,
        });
    }

    fn saved<T>(&self, book: &mut Book, result: Result<T>) -> Result<T> {
        if result.is_err() {
            book.stopped = true;
            book.invite = None;
            book.store.peers.clear();
            self.grants.peers().clear();
            for (_, conn) in book.outgoing.drain() {
                conn.close(1u32.into(), b"storage unavailable");
            }
            for conn in book
                .incoming
                .drain(..)
                .filter_map(|handle| handle.upgrade())
            {
                conn.close(1u32.into(), b"storage unavailable");
            }
            eprintln!("{STOP}");
        }
        result.context(STOP)
    }

    fn enroll(&self, name: String, id: EndpointId, epoch: Uuid, complete: bool) -> Result<()> {
        let mut book = self.lock();
        ensure!(!book.stopped, STOP);
        ensure!(book.epoch == epoch, "pairing invalidated");
        book.store.check(&name, id)?;
        let result = book.store.enroll(name, id, complete);
        self.saved(&mut book, result)?;
        if let Some(pairing) = book.store.with(id) {
            for target in &book.targets {
                self.grant(&pairing, target);
            }
            self.changed.notify_one();
        }
        Ok(())
    }

    pub(super) fn stands(&self, pairing: &str) -> bool {
        self.lock().store.active().any(|pin| pin.pairing == pairing)
    }

    async fn redeem(&self, conn: &Connection) -> Result<()> {
        let (mut send, mut recv) = timeout(DEADLINE, conn.accept_bi()).await??;
        let bytes = Zeroizing::new(timeout(DEADLINE, recv.read_to_end(MAX_HELLO)).await??);
        let (raw, name) = bytes.split_at_checked(16).context("invalid invitation")?;
        let name = std::str::from_utf8(name).context("invalid machine name")?;
        let id = conn.remote_id();
        let offer = {
            let mut book = self.lock();
            ensure!(!book.stopped, STOP);
            book.used.retain(|u| u.expires.valid());
            if let Some(used) = book
                .used
                .iter()
                .find(|u| bool::from(u.secret.as_slice().ct_eq(raw)))
            {
                eprintln!("{USED} by {}. Another attempt was refused.", used.name);
                None
            } else {
                let invite = book.invite.as_ref().context("no invitation")?;
                ensure!(
                    bool::from(invite.secret.as_slice().ct_eq(raw)) && invite.expires.valid(),
                    "invalid invitation"
                );
                book.store.check(name, id)?;
                let invite = book.invite.take().context("no invitation")?;
                book.used.push(Used {
                    secret: invite.secret,
                    name: name.into(),
                    expires: invite.expires,
                });
                Some((
                    book.store.name().to_owned(),
                    invite.expires,
                    book.epoch,
                    invite.check,
                ))
            }
        };
        let Some((local, expires, epoch, check)) = offer else {
            send.write_all(b"!used").await?;
            send.finish()?;
            send.stopped().await?;
            return Ok(());
        };
        send.write_all(local.as_bytes()).await?;
        send.finish()?;
        let (mut ack, mut ready) = conn.accept_bi().await?;
        ensure!(ready.read_to_end(8).await? == b"ready", "pairing refused");
        let (decision, answer) = oneshot::channel();
        let (done, finished) = oneshot::channel();
        check
            .send(PairCheck {
                name: name.into(),
                words: words(conn)?,
                decision,
                finished,
            })
            .ok()
            .context("inviter gone")?;
        ensure!(
            answer.await? && expires.valid(),
            "invitation declined or expired"
        );
        // A pending record is never enough to serve requests, even after a restart.
        self.enroll(name.into(), id, epoch, false)?;
        ack.write_all(b"saved").await?;
        ack.finish()?;
        let (mut reply, mut receipt) = conn.accept_bi().await?;
        ensure!(
            receipt.read_to_end(8).await? == b"saved",
            "pairing incomplete"
        );
        self.enroll(name.into(), id, epoch, true)?;
        reply.write_all(b"paired").await?;
        reply.finish()?;
        let (mut finish, mut accepted) = conn.accept_bi().await?;
        ensure!(
            accepted.read_to_end(8).await? == b"paired",
            "pairing incomplete"
        );
        let _ = done.send(());
        finish.write_all(b"done").await?;
        finish.finish()?;
        finish.stopped().await?;
        Ok(())
    }

    /// The pairing that `conn` asks under. None for one that pairs.
    pub(super) async fn admit(&self, conn: &Connection) -> Result<Option<String>> {
        if conn.alpn() == PAIR {
            self.redeem(conn).await?;
            return Ok(None);
        }
        ensure!(conn.alpn() == PAIRED, "wrong protocol");
        let (mut send, mut recv) = conn.accept_bi().await?;
        ensure!(recv.read_to_end(8).await? == b"open", "invalid greeting");
        let pairing = {
            let mut book = self.lock();
            let pairing = book.store.with(conn.remote_id()).context("unpaired")?;
            book.incoming
                .retain(|handle| handle.upgrade().is_some_and(|c| c.close_reason().is_none()));
            book.incoming.push(conn.weak_handle());
            pairing
        };
        send.write_all(b"ready").await?;
        send.finish()?;
        Ok(Some(pairing))
    }
}

/// A persistent Unix node. Its private directory must have a trusted parent.
#[derive(Clone)]
pub struct PairedNode {
    node: Node,
    pairing: Arc<Pairing>,
}

impl PairedNode {
    /// Opens the identity in `dir`, or makes one called `name` if there never was
    /// one. It is the same one after a restart, paired or not. Uses Iroh
    /// discovery and relays. A damaged one is refused.
    pub async fn open(dir: &Path, name: &str) -> Result<Self> {
        Self::bind(dir, Some(name), Endpoint::builder(presets::N0)).await
    }

    /// The crossing runs two separate processes with only loopback discovery.
    #[cfg(feature = "test-utils")]
    pub async fn isolated(
        dir: &Path,
        name: &str,
        port: u16,
        lookup: iroh::address_lookup::memory::MemoryLookup,
    ) -> Result<(Self, iroh::EndpointAddr)> {
        let builder = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr((std::net::Ipv4Addr::LOCALHOST, port))?
            .relay_mode(iroh::RelayMode::Disabled)
            .address_lookup(lookup);
        let node = Self::bind(dir, Some(name), builder).await?;
        let address = node.node.address();
        Ok((node, address))
    }

    async fn bind(dir: &Path, name: Option<&str>, builder: Builder) -> Result<Self> {
        let (store, key) = Store::open(dir, name)?;
        let endpoint = builder
            .secret_key(key)
            .transport_config(super::transport())
            .alpns(vec![PAIR.to_vec(), PAIRED.to_vec()])
            .bind()
            .await?;
        let pairing = Arc::new(Pairing {
            book: Mutex::new(Book {
                store,
                invite: None,
                used: Vec::new(),
                stopped: false,
                epoch: Uuid::new_v4(),
                targets: HashSet::new(),
                outgoing: HashMap::new(),
                incoming: Vec::new(),
            }),
            grants: Grants::default(),
            changed: Notify::new(),
        });
        let mut node = Node::new(endpoint);
        node.pairing = Some(pairing.clone());
        Ok(Self { node, pairing })
    }

    pub fn id(&self) -> String {
        self.node.id()
    }

    /// The machines it is paired with: what names the pairing, and the name of
    /// each. One that is paired again has another pairing.
    pub fn peers(&self) -> Vec<(String, String)> {
        let book = self.pairing.lock();
        let peers = book.store.peers.iter().filter(|(_, pin)| pin.complete);
        peers
            .map(|(name, pin)| (pin.pairing.clone(), name.clone()))
            .collect()
    }

    /// Outgoing links shown as connected in [`Self::status`], with the paired names.
    pub fn connected(&self) -> Vec<(String, Link)> {
        let book = self.pairing.lock();
        book.store
            .peers
            .iter()
            .filter_map(|(name, pin)| {
                let link = book.outgoing.get(&pin.id)?;
                (pin.complete && link.close_reason().is_none())
                    .then(|| (name.clone(), Link(link.clone())))
            })
            .collect()
    }

    /// The link to the machine of `pairing`, if there is one now.
    pub fn link_to(&self, pairing: &str) -> Option<Link> {
        let book = self.pairing.lock();
        let pin = book.store.active().find(|pin| pin.pairing == pairing)?;
        // A restarted peer can reach us even if its old address is stale here.
        book.outgoing
            .get(&pin.id)
            .filter(|c| c.close_reason().is_none())
            .cloned()
            .or_else(|| {
                book.incoming
                    .iter()
                    .rev()
                    .filter_map(WeakConnectionHandle::upgrade)
                    .find(|c| c.remote_id() == pin.id && c.close_reason().is_none())
            })
            .map(Link)
    }

    pub fn name(&self) -> String {
        self.pairing.lock().store.name().to_owned()
    }

    /// Wait until Iroh has established relay connectivity.
    pub async fn online(&self) -> Result<()> {
        timeout(DEADLINE * 3, self.node.endpoint.online()).await?;
        Ok(())
    }

    /// Replace any previous invitation. Convey the code privately, never in logs.
    pub fn invite(&self) -> Result<(Zeroizing<String>, oneshot::Receiver<PairCheck>)> {
        let (check, receiver) = oneshot::channel();
        let mut raw = Zeroizing::new([0u8; 48]);
        let (id, secret) = raw.split_at_mut(32);
        id.copy_from_slice(self.node.endpoint.id().as_bytes());
        getrandom::fill(secret)?;
        let mut book = self.pairing.lock();
        ensure!(!book.stopped, STOP);
        book.epoch = Uuid::new_v4();
        book.invite = Some(Invitation {
            secret: Zeroizing::new(secret.try_into()?),
            expires: Expiry {
                started: Instant::now(),
                wall: SystemTime::now(),
            },
            check,
        });
        Ok((Zeroizing::new(BASE64.encode(raw.as_slice())), receiver))
    }

    /// Pin the inviter's authenticated identity. Errors never quote the code.
    pub async fn pair(
        &self,
        code: &str,
        display: impl AsyncFnOnce(String) -> Result<()>,
    ) -> Result<String> {
        self.healthy()?;
        ensure!(code.len() == 64, "invalid invitation");
        let epoch = self.pairing.lock().epoch;
        let bytes = Zeroizing::new(BASE64.decode(code).ok().context("invalid invitation")?);
        let (public, secret) = bytes.split_at_checked(32).context("invalid invitation")?;
        let id = EndpointId::from_bytes(public.try_into()?)
            .ok()
            .context("invalid invitation")?;
        ensure!(
            id != self.node.endpoint.id(),
            "cannot pair with this identity"
        );
        timeout(CONFIRM_LIMIT, async {
            let conn = self.node.endpoint.connect(id, PAIR).await?;
            let (mut send, mut recv) = conn.open_bi().await?;
            send.write_all(secret).await?;
            send.write_all(self.name().as_bytes()).await?;
            send.finish()?;
            let alias = String::from_utf8(recv.read_to_end(48).await?)
                .ok()
                .context("invalid machine name")?;
            ensure!(alias != "!used", USED);
            self.pairing.lock().store.check(&alias, id)?;
            display(format!("{}: {}", self.name(), words(&conn)?)).await?;
            let (mut ready, mut ack) = conn.open_bi().await?;
            ready.write_all(b"ready").await?;
            ready.finish()?;
            ensure!(ack.read_to_end(8).await? == b"saved", "pairing failed");
            self.pairing.enroll(alias.clone(), id, epoch, false)?;
            let (mut receipt, mut reply) = conn.open_bi().await?;
            receipt.write_all(b"saved").await?;
            receipt.finish()?;
            ensure!(
                reply.read_to_end(8).await? == b"paired",
                "pairing incomplete"
            );
            self.pairing.enroll(alias.clone(), id, epoch, true)?;
            let (mut accepted, mut finish) = conn.open_bi().await?;
            accepted.write_all(b"paired").await?;
            accepted.finish()?;
            ensure!(
                finish.read_to_end(8).await? == b"done",
                "check status on both machines"
            );
            Ok(alias)
        })
        .await?
    }

    /// Publish an owner target to current and future paired machines.
    pub fn publish(&self, target: Target) -> Result<()> {
        ensure!(target.node == self.id(), "wrong node");
        let mut book = self.pairing.lock();
        ensure!(!book.stopped, STOP);
        for pin in book.store.active() {
            self.pairing.grant(&pin.pairing, &target);
        }
        book.targets.insert(target);
        Ok(())
    }

    /// Revoke the local pin, queued requests and all live links in both directions.
    /// Returns the pairing that is over.
    pub fn unpair(&self, name: &str) -> Result<String> {
        let mut book = self.pairing.lock();
        ensure!(!book.stopped, STOP);
        // Nobody waits for the disk before it asks nothing more.
        let pin = book.store.peers.get(name).context("unknown peer")?;
        self.pairing.grants.peers().remove(&pin.pairing);
        let result = book.store.remove(name);
        let Pin { id, pairing, .. } = self.pairing.saved(&mut book, result)?;
        // A confirmation or invitation from before this removal cannot restore the pin.
        book.epoch = Uuid::new_v4();
        book.invite = None;
        if let Some(conn) = book.outgoing.remove(&id) {
            conn.close(1u32.into(), b"unpaired");
        }
        for conn in book
            .incoming
            .iter()
            .filter_map(WeakConnectionHandle::upgrade)
        {
            if conn.remote_id() == id {
                conn.close(1u32.into(), b"unpaired");
            }
        }
        Ok(pairing)
    }

    /// Who may still ask something by what is saved in `dir`, whoever has the links:
    /// this machine by its id, and the others by their pairings. None if this machine
    /// has no identity, so that it is paired with nobody. Changes nothing.
    ///
    /// # Errors
    ///
    /// When a file there cannot be read, which it names.
    pub fn known(dir: &Path) -> Result<Option<Vec<String>>> {
        Store::known(dir)
    }

    /// Remove a pin while the service is stopped. Never starts networking.
    pub fn unpair_stopped(dir: &Path, name: &str) -> Result<()> {
        let (mut store, _) = Store::open(dir, None)?;
        ensure!(store.peers.contains_key(name), "unknown peer");
        store.remove(name).context(STOP)?;
        Ok(())
    }

    /// A failed registry update requires a fresh open before any more work.
    pub fn healthy(&self) -> Result<()> {
        ensure!(!self.pairing.lock().stopped, STOP);
        Ok(())
    }

    /// List local names, UTC addition dates and connectivity, including incomplete pairings.
    pub fn status(&self) -> Result<String> {
        let book = self.pairing.lock();
        ensure!(!book.stopped, STOP);
        Ok(Self::list(&book.store, &book.outgoing))
    }

    /// Read the stored pairing dates without connecting to any peers.
    pub fn status_stopped(dir: &Path) -> Result<String> {
        let (store, _) = Store::open(dir, None)?;
        Ok(Self::list(&store, &HashMap::new()))
    }

    fn list(store: &Store, outgoing: &HashMap<EndpointId, Connection>) -> String {
        let mut out = store.name().to_owned();
        for (name, pin) in &store.peers {
            let state = if !pin.complete {
                "incomplete"
            } else if outgoing
                .get(&pin.id)
                .is_some_and(|c| c.close_reason().is_none())
            {
                "connected"
            } else {
                "disconnected"
            };
            out.push_str(&format!("\n{name}: {state}, added {} UTC", pin.added));
        }
        out
    }

    async fn dial(&self, id: EndpointId) -> Result<(Connection, String)> {
        let with = || self.pairing.lock().store.with(id).context("unpaired");
        let pairing = with()?;
        let conn = self.node.endpoint.connect(id, PAIRED).await?;
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(b"open").await?;
        send.finish()?;
        ensure!(recv.read_to_end(8).await? == b"ready", "not admitted");
        let mut book = self.pairing.lock();
        ensure!(book.store.with(id).as_ref() == Some(&pairing), "unpaired");
        book.outgoing.insert(id, conn.clone());
        Ok((conn, pairing))
    }

    async fn reconnect<H, F>(&self, handler: Arc<H>)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        let mut attempts = JoinSet::new();
        let mut dialing = HashSet::new();
        loop {
            let missing = {
                let mut book = self.pairing.lock();
                book.outgoing.retain(|_, c| c.close_reason().is_none());
                book.store
                    .active()
                    .map(|pin| pin.id)
                    .filter(|id| !book.outgoing.contains_key(id))
                    .collect::<Vec<_>>()
            };
            for id in missing {
                if dialing.insert(id) {
                    let this = self.clone();
                    let handler = handler.clone();
                    attempts.spawn(async move {
                        // Redial a lost link at once, but pace failed attempts.
                        if let Ok(Ok((conn, peer))) = timeout(DEADLINE, this.dial(id)).await {
                            this.node
                                .serve_link(conn, peer, this.pairing.grants.clone(), handler)
                                .await;
                        } else {
                            tokio::time::sleep(Duration::from_secs(3)).await;
                        }
                        id
                    });
                }
            }
            tokio::select! {
                () = self.pairing.changed.notified() => {},
                Some(Ok(id)) = attempts.join_next(), if !attempts.is_empty() => {
                    dialing.remove(&id);
                }
            }
        }
    }

    /// Serve paired peers while independently reconnecting outgoing links.
    /// Only published targets can be reached. The owner still authorizes each action.
    pub async fn serve<H, F>(&self, handler: H)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        let handler = Arc::new(handler);
        tokio::select! {
            () = self.reconnect(handler.clone()) => {},
            () = self.node.serve(self.pairing.grants.clone(), move |p| handler(p)) => {},
        }
    }

    /// Stop this endpoint and flush pending disconnects.
    pub async fn close(&self) {
        self.node.endpoint.close().await;
    }
}

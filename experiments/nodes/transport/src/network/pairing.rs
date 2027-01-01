use super::{Connection, DEADLINE, Grant, Grants, Link, Node, Pending, PendingStatus};
use crate::{Reject, Reply, StatusRow, Target};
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
    time::{Duration, Instant},
};
use store::Store;
use subtle::ConstantTimeEq;
use tokio::{sync::Notify, task::JoinSet, time::timeout};
use uuid::Uuid;
use zeroize::Zeroizing;

mod store;
#[cfg(test)]
mod tests;

const PAIR: &[u8] = b"rig/nodes/pair/1";
pub(super) const PAIRED: &[u8] = b"rig/nodes/paired/2";
const LIFETIME: Duration = Duration::from_secs(600);
const MAX_HELLO: usize = 256;

/// The fixed rights of a paired machine on sessions published to it.
pub const PAIRING_DEFAULT: &str = "Each machine may read conversations, send messages, stop turns and start agents on the other. No desktop control or pairing administration.";

struct Invitation {
    secret: Zeroizing<[u8; 16]>,
    expires: Instant,
}

struct Book {
    store: Store,
    invite: Option<Invitation>,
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

    fn grant(&self, id: EndpointId, target: &Target) {
        self.grants.set(Grant {
            peer: id.to_string(),
            target: target.clone(),
            write: true,
        });
    }

    fn enroll(&self, name: String, id: EndpointId, epoch: Uuid) -> Result<()> {
        let mut book = self.lock();
        ensure!(book.epoch == epoch, "pairing invalidated");
        book.store.enroll(name, id)?;
        for target in &book.targets {
            self.grant(id, target);
        }
        self.changed.notify_one();
        Ok(())
    }

    pub(super) fn pinned(&self, id: EndpointId) -> bool {
        self.lock().store.peers.values().any(|peer| *peer == id)
    }

    // A second round lets both sides check the names before either persists a pin.
    async fn redeem(&self, conn: &Connection) -> Result<()> {
        let (mut send, mut recv) = conn.accept_bi().await?;
        let bytes = Zeroizing::new(recv.read_to_end(MAX_HELLO).await?);
        let (raw, name) = bytes.split_at_checked(16).context("invalid invitation")?;
        let name = std::str::from_utf8(name).context("invalid machine name")?;
        let id = conn.remote_id();
        let (local, expires, epoch) = {
            let mut book = self.lock();
            let invite = book.invite.as_ref().context("no invitation")?;
            ensure!(
                bool::from(invite.secret.as_slice().ct_eq(raw)) && Instant::now() < invite.expires,
                "invalid invitation"
            );
            book.store.check(name, id)?;
            let expires = invite.expires;
            book.invite = None;
            (book.store.name().to_owned(), expires, book.epoch)
        };
        send.write_all(local.as_bytes()).await?;
        send.finish()?;
        let (mut ack, mut confirm) = conn.accept_bi().await?;
        ensure!(
            confirm.read_to_end(8).await? == b"accept",
            "pairing refused"
        );
        ensure!(Instant::now() < expires, "invitation expired");
        self.enroll(name.to_owned(), id, epoch)?;
        ack.write_all(b"pinned").await?;
        ack.finish()?;
        ack.stopped().await?;
        Ok(())
    }

    pub(super) async fn admit(&self, conn: &Connection) -> Result<bool> {
        if conn.alpn() == PAIR {
            self.redeem(conn).await?;
            return Ok(false);
        }
        ensure!(conn.alpn() == PAIRED, "wrong protocol");
        let (mut send, mut recv) = conn.accept_bi().await?;
        ensure!(recv.read_to_end(8).await? == b"open", "invalid greeting");
        {
            let mut book = self.lock();
            ensure!(
                book.store.peers.values().any(|id| *id == conn.remote_id()),
                "unpaired"
            );
            book.incoming
                .retain(|handle| handle.upgrade().is_some_and(|c| c.close_reason().is_none()));
            book.incoming.push(conn.weak_handle());
        }
        send.write_all(b"ready").await?;
        send.finish()?;
        Ok(true)
    }
}

/// A persistent Unix node. Its private directory must have a trusted parent.
#[derive(Clone)]
pub struct PairedNode {
    node: Node,
    pairing: Arc<Pairing>,
}

impl PairedNode {
    /// Create a named identity once or reopen it with the same name or None.
    /// Uses Iroh discovery and relays. Never replaces broken identity files.
    pub async fn open(dir: &Path, name: Option<&str>) -> Result<Self> {
        Self::bind(dir, name, Endpoint::builder(presets::N0)).await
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

    pub fn name(&self) -> String {
        self.pairing.lock().store.name().to_owned()
    }

    /// Wait until Iroh has established relay connectivity.
    pub async fn online(&self) -> Result<()> {
        timeout(DEADLINE * 3, self.node.endpoint.online()).await?;
        Ok(())
    }

    /// Replace any previous invitation. Convey the code privately, never in logs.
    pub fn invite(&self) -> Result<String> {
        let mut raw = Zeroizing::new([0u8; 48]);
        let (id, secret) = raw.split_at_mut(32);
        id.copy_from_slice(self.node.endpoint.id().as_bytes());
        getrandom::fill(secret)?;
        let mut book = self.pairing.lock();
        book.epoch = Uuid::new_v4();
        book.invite = Some(Invitation {
            secret: Zeroizing::new(secret.try_into()?),
            expires: Instant::now() + LIFETIME,
        });
        Ok(BASE64.encode(raw.as_slice()))
    }

    /// Pin the inviter's authenticated identity. Errors never quote the code.
    pub async fn pair(&self, code: &str) -> Result<String> {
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
        timeout(DEADLINE * 3, async {
            let conn = self.node.endpoint.connect(id, PAIR).await?;
            let (mut send, mut recv) = conn.open_bi().await?;
            send.write_all(secret).await?;
            send.write_all(self.name().as_bytes()).await?;
            send.finish()?;
            let alias = String::from_utf8(recv.read_to_end(48).await?)
                .ok()
                .context("invalid machine name")?;
            self.pairing.lock().store.check(&alias, id)?;
            let (mut confirm, mut ack) = conn.open_bi().await?;
            confirm.write_all(b"accept").await?;
            confirm.finish()?;
            ensure!(ack.read_to_end(8).await? == b"pinned", "pairing failed");
            self.pairing.enroll(alias.clone(), id, epoch)?;
            Ok(alias)
        })
        .await?
    }

    /// Publish an owner target to current and future paired machines.
    pub fn publish(&self, target: Target) -> Result<()> {
        ensure!(target.node == self.id(), "wrong node");
        let mut book = self.pairing.lock();
        for id in book.store.peers.values() {
            self.pairing.grant(*id, &target);
        }
        book.targets.insert(target);
        Ok(())
    }

    /// Revoke the local pin, queued requests and all live links in both directions.
    pub fn unpair(&self, name: &str) -> Result<()> {
        let mut book = self.pairing.lock();
        let id = book.store.remove(name)?;
        // A confirmation or invitation from before this removal cannot restore the pin.
        book.epoch = Uuid::new_v4();
        book.invite = None;
        self.pairing.grants.peers().remove(&id.to_string());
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
        Ok(())
    }

    /// Remove a pin while the service is stopped. Never starts networking.
    pub fn unpair_stopped(dir: &Path, name: &str) -> Result<()> {
        let (mut store, _) = Store::open(dir, None)?;
        store.remove(name)?;
        Ok(())
    }

    /// Return pinned names with current outbound connectivity, without credentials.
    pub fn peers(&self) -> Vec<(String, bool)> {
        let book = self.pairing.lock();
        book.store
            .peers
            .iter()
            .map(|(name, id)| {
                let live = book
                    .outgoing
                    .get(id)
                    .is_some_and(|c| c.close_reason().is_none());
                (name.clone(), live)
            })
            .collect()
    }

    /// Current link to the named pinned peer, if both nodes have admitted it.
    pub fn link(&self, name: &str) -> Option<Link> {
        let book = self.pairing.lock();
        let id = book.store.peers.get(name)?;
        let conn = book.outgoing.get(id)?;
        conn.close_reason().is_none().then(|| Link(conn.clone()))
    }

    async fn dial(&self, id: EndpointId) -> Result<()> {
        let conn = self.node.endpoint.connect(id, PAIRED).await?;
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(b"open").await?;
        send.finish()?;
        ensure!(recv.read_to_end(8).await? == b"ready", "not admitted");
        let mut book = self.pairing.lock();
        ensure!(
            book.store.peers.values().any(|peer| *peer == id),
            "unpaired"
        );
        book.outgoing.insert(id, conn);
        Ok(())
    }

    async fn reconnect(&self) {
        let mut attempts = JoinSet::new();
        let mut dialing = HashSet::new();
        loop {
            while let Some(result) = attempts.try_join_next() {
                if let Ok(id) = result {
                    dialing.remove(&id);
                }
            }
            let missing = {
                let mut book = self.pairing.lock();
                book.outgoing.retain(|_, c| c.close_reason().is_none());
                book.store
                    .peers
                    .values()
                    .filter(|id| !book.outgoing.contains_key(*id))
                    .copied()
                    .collect::<Vec<_>>()
            };
            for id in missing {
                if dialing.insert(id) {
                    let this = self.clone();
                    attempts.spawn(async move {
                        let _ = timeout(DEADLINE, this.dial(id)).await;
                        id
                    });
                }
            }
            tokio::select! {
                () = self.pairing.changed.notified() => {},
                () = tokio::time::sleep(Duration::from_secs(3)) => {},
            }
        }
    }

    /// Serve paired peers while independently reconnecting outgoing links.
    /// Only published targets can be reached. The owner still authorizes each action.
    pub async fn serve<H, F, S, R>(&self, handler: H, status: S)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
        S: Fn(PendingStatus) -> R + Send + Sync + 'static,
        R: Future<Output = Result<Vec<StatusRow>, Reject>> + Send + 'static,
    {
        tokio::select! {
            () = self.reconnect() => {},
            () = self.node.serve_with_status(self.pairing.grants.clone(), handler, status) => {},
        }
    }

    /// Stop this endpoint and flush pending disconnects.
    pub async fn close(&self) {
        self.node.endpoint.close().await;
    }
}

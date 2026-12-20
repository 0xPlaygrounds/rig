//! Admission, pairing and bidirectional stream routing for one home.

use crate::{
    Relay,
    access::{self, Registry},
    wire::{self, Control, Pair, Request, Target, Ticket},
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_URL_SAFE_NO_PAD as BASE64};
use iroh::{
    Endpoint, EndpointAddr, RelayMode,
    endpoint::{Connection, RecvStream, SendStream, presets},
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    os::unix::fs::{FileTypeExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, copy},
    net::{UnixListener, UnixStream},
    sync::Mutex,
    time::timeout,
};

#[cfg(test)]
mod tests;

const LINK: &[u8] = b"rig/link/1";
const PAIR: &[u8] = b"rig/link-pair/1";
const HANDSHAKE: Duration = Duration::from_secs(30);

struct Daemon {
    dir: PathBuf,
    name: String,
    endpoint: Endpoint,
    relay: Relay,
    registry: Mutex<Registry>,
}

pub async fn serve(dir: PathBuf, name: Option<String>, relay: Relay) -> Result<()> {
    let name = match name {
        Some(name) => name,
        None => String::from_utf8(
            std::process::Command::new("uname")
                .arg("-n")
                .output()?
                .stdout,
        )?
        .trim()
        .to_owned(),
    };
    access::check_alias(&name)?;
    let key = access::key(&dir)?;
    let lock = fs::File::open(dir.join("key"))?;
    lock.try_lock()
        .context("rig-link already serving this home")?;
    let registry = Mutex::new(Registry::load(&dir)?);
    access::private_dir(&dir.join("services"))?;
    let mut builder = match relay {
        Relay::Default => Endpoint::builder(presets::N0),
        Relay::None => Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled),
    };
    let binds = dir.join("bind.json");
    if binds.try_exists()? {
        for addr in serde_json::from_slice::<Vec<SocketAddr>>(&fs::read(binds)?)? {
            builder = builder.bind_addr(addr)?;
        }
    }
    let endpoint = builder
        .secret_key(key)
        .alpns(vec![LINK.to_vec(), PAIR.to_vec()])
        .bind()
        .await?;
    access::save(
        &dir,
        "bind.json",
        &serde_json::to_vec(&endpoint.bound_sockets())?,
    )?;
    let path = dir.join("control.sock");
    if path.try_exists()? {
        ensure!(
            path.symlink_metadata()?.file_type().is_socket(),
            "control.sock is not a socket"
        );
        fs::remove_file(&path)?;
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    println!("{}", endpoint.id());
    io::stdout().flush()?;
    let daemon = Arc::new(Daemon {
        dir,
        name,
        endpoint,
        relay,
        registry,
    });
    loop {
        tokio::select! {
            local = listener.accept() => {
                let (socket, _) = local?;
                let daemon = daemon.clone();
                tokio::spawn(async move { daemon.control(socket).await });
            }
            incoming = daemon.endpoint.accept() => {
                let Some(incoming) = incoming else { return Ok(()) };
                let daemon = daemon.clone();
                tokio::spawn(async move {
                    if let Ok(conn) = incoming.await {
                        if conn.alpn() == LINK {
                            let _ = daemon.admit(conn, None).await;
                        } else if conn.alpn() == PAIR {
                            let _ = timeout(HANDSHAKE, daemon.pair(conn)).await;
                        }
                    }
                });
            }
        }
    }
}

// A connection just made may have selected no path yet: it is then direct
// when every path it has is an address and none a relay.
fn direct(conn: &Connection) -> bool {
    let paths = conn.paths();
    if paths.iter().any(|p| p.is_selected()) {
        paths.iter().any(|p| p.is_selected() && p.is_ip())
    } else {
        !paths.is_empty() && paths.iter().all(|p| p.is_ip())
    }
}

fn observed(conn: &Connection) -> EndpointAddr {
    EndpointAddr::from_parts(
        conn.remote_id(),
        conn.paths().iter().map(|p| p.remote_addr().clone()),
    )
}

pub fn valid_service(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn services(dir: &Path) -> Result<Vec<String>> {
    let mut names = vec![];
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(name) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.strip_suffix(".sock"))
            && valid_service(name)
            && entry.file_type()?.is_socket()
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    Ok(names)
}

impl Daemon {
    async fn invite(&self) -> Result<String> {
        if matches!(self.relay, Relay::Default) {
            let _ = timeout(Duration::from_secs(5), self.endpoint.online()).await;
        }
        let mut addr = self.endpoint.addr();
        // Loopback also makes the ticket usable by another home on this machine.
        for mut bind in self.endpoint.bound_sockets() {
            if bind.ip().is_unspecified() {
                bind.set_ip(if bind.is_ipv4() {
                    Ipv4Addr::LOCALHOST.into()
                } else {
                    Ipv6Addr::LOCALHOST.into()
                });
            }
            addr = addr.with_ip_addr(bind);
        }
        let secret = self.registry.lock().await.invites.mint(Instant::now())?;
        Ok(BASE64.encode(serde_json::to_vec(&Ticket { addr, secret })?))
    }

    async fn join(&self, ticket: &str, alias: String) -> Result<Value> {
        access::check_alias(&alias)?;
        // A deserialization error can quote private invitation contents.
        let Ticket { addr, secret } = BASE64
            .decode(ticket)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .context("invalid invitation")?;
        let conn = self.endpoint.connect(addr.clone(), PAIR).await?;
        let (mut send, recv) = conn.open_bi().await?;
        wire::write(&mut send, &Pair { alias, secret }).await?;
        send.finish()?;
        let response = wire::reply(&mut BufReader::new(recv)).await?;
        ensure!(
            response.get("ok") == Some(&Value::Bool(true)),
            "pairing refused"
        );
        let host = response
            .get("alias")
            .and_then(Value::as_str)
            .context("missing host alias")?;
        self.registry.lock().await.enroll(
            &self.dir,
            host,
            addr.with_addrs(observed(&conn).addrs),
        )?;
        Ok(json!({"ok":true,"alias":host}))
    }

    async fn pair(&self, conn: Connection) -> Result<()> {
        let (mut send, recv) = conn.accept_bi().await?;
        let result: Result<()> = async {
            let pair: Pair = wire::read(&mut BufReader::new(recv)).await?;
            let mut registry = self.registry.lock().await;
            registry.invites.consume(&pair.secret, Instant::now())?;
            registry.enroll(&self.dir, &pair.alias, observed(&conn))
        }
        .await;
        let reply = match result {
            Ok(()) => json!({"ok":true, "alias":self.name}),
            Err(e) => json!({"error": e.to_string()}),
        };
        wire::write(&mut send, &reply).await?;
        send.finish()?;
        send.stopped().await?;
        Ok(())
    }

    // A dial releases the lock. Recheck the alias at admission: this key may
    // have been revoked and enrolled under a different name in the meantime.
    async fn admit(self: &Arc<Self>, conn: Connection, dialed: Option<&str>) -> Result<()> {
        let mut registry = self.registry.lock().await;
        let id = conn.remote_id();
        let peer = match dialed {
            Some(alias) => registry.peers.get_mut(alias).filter(|p| p.addr.id == id),
            None => registry.by_id(id),
        };
        let Some(peer) = peer else {
            conn.close(1u32.into(), b"unauthorized");
            anyhow::bail!("unauthorized");
        };
        let addr = peer.addr.clone().with_addrs(observed(&conn).addrs);
        peer.remember(&self.dir, addr)?;
        peer.live.push(conn.clone());
        let daemon = self.clone();
        tokio::spawn(async move {
            while let Ok((send, recv)) = conn.accept_bi().await {
                let dir = daemon.dir.join("services");
                let connection = conn.clone();
                tokio::spawn(async move {
                    tokio::select! {
                        _ = connection.closed() => {},
                        _ = remote(dir, send, recv) => {},
                    }
                });
            }
            if let Some(peer) = daemon.registry.lock().await.by_id(conn.remote_id()) {
                peer.live.retain(|c| c.stable_id() != conn.stable_id());
            }
        });
        Ok(())
    }

    async fn connection(self: &Arc<Self>, target: Target) -> Result<Connection> {
        let (alias, pin) = match target {
            Target::Alias(alias) => (alias, None),
            Target::Pinned { alias, id } => (alias, Some(id)),
        };
        let addr = {
            let registry = self.registry.lock().await;
            let peer = registry.peers.get(&alias).context("unknown peer")?;
            if let Some(id) = pin {
                ensure!(id == peer.addr.id.to_string(), "peer identity mismatch");
            }
            if let Some(conn) = peer.connection() {
                ensure!(conn.remote_id() == peer.addr.id, "peer identity mismatch");
                return Ok(conn.clone());
            }
            peer.addr.clone()
        };
        let id = addr.id;
        let conn = self.endpoint.connect(addr, LINK).await?;
        ensure!(conn.remote_id() == id, "peer identity mismatch");
        self.admit(conn.clone(), Some(&alias)).await?;
        Ok(conn)
    }

    async fn request(
        self: &Arc<Self>,
        command: Control,
    ) -> Result<(
        Value,
        Option<(Connection, SendStream, BufReader<RecvStream>)>,
    )> {
        let reply = match command {
            Control::Whoami {} => json!({"alias": self.name, "id": self.endpoint.id().to_string()}),
            Control::Invite {} => json!({"ticket":self.invite().await?}),
            Control::Join { ticket, name } => {
                self.join(&ticket, name.unwrap_or_else(|| self.name.clone()))
                    .await?
            }
            Control::Revoke { alias } => {
                self.registry.lock().await.revoke(&self.dir, &alias)?;
                json!({"ok":true})
            }
            Control::Peers {} => {
                let registry = self.registry.lock().await;
                let peers: Vec<_> = registry.peers.iter().map(|(alias,peer)| {
                    let conn = peer.connection();
                    json!({"alias":alias,"id":peer.addr.id.to_string(),"connected":conn.is_some(),"direct":conn.is_some_and(direct)})
                }).collect();
                json!({"peers":peers})
            }
            Control::Open { peer, service } => {
                ensure!(valid_service(&service), "invalid service name");
                let conn = self.connection(peer).await?;
                let (mut send, recv) = conn.open_bi().await?;
                wire::write(&mut send, &Request::Service(service)).await?;
                let mut recv = BufReader::new(recv);
                let response = wire::reply(&mut recv).await?;
                ensure!(
                    response.get("ok") == Some(&Value::Bool(true)),
                    "service refused"
                );
                return Ok((
                    json!({"ok":true,"direct":direct(&conn),"id":conn.remote_id()}),
                    Some((conn, send, recv)),
                ));
            }
            Control::Services { peer } => {
                let conn = self.connection(peer).await?;
                let (mut send, recv) = conn.open_bi().await?;
                wire::write(&mut send, &Request::List {}).await?;
                send.finish()?;
                let response = wire::reply(&mut BufReader::new(recv)).await?;
                let services = response
                    .get("services")
                    .and_then(Value::as_array)
                    .context("invalid service list")?;
                json!({"services":services,"direct":direct(&conn),"id":conn.remote_id()})
            }
        };
        Ok((reply, None))
    }

    async fn control(self: Arc<Self>, socket: UnixStream) -> Result<()> {
        let (read, mut write) = socket.into_split();
        let mut read = BufReader::new(read);
        let response = timeout(HANDSHAKE, async {
            self.request(wire::read(&mut read).await?).await
        })
        .await
        .map_err(anyhow::Error::from)
        .and_then(|r| r);
        match response {
            Err(e) => wire::write(&mut write, &json!({"error":e.to_string()})).await?,
            Ok((reply, stream)) => {
                wire::write(&mut write, &reply).await?;
                if let Some((conn, send, recv)) = stream {
                    tokio::select! {
                        _ = conn.closed() => {},
                        result = bridge(read, send, recv, write) => result?,
                    }
                }
            }
        }
        Ok(())
    }
}

async fn remote(dir: PathBuf, mut send: SendStream, recv: RecvStream) -> Result<()> {
    let mut recv = BufReader::new(recv);
    let result: Result<(Value, Option<UnixStream>)> = async {
        match timeout(HANDSHAKE, wire::read(&mut recv)).await?? {
            Request::List {} => Ok((json!({"services":services(&dir)?}), None)),
            Request::Service(name) => {
                ensure!(valid_service(&name), "invalid service name");
                let path = dir.join(format!("{name}.sock"));
                ensure!(
                    path.symlink_metadata()?.file_type().is_socket(),
                    "not a socket"
                );
                Ok((json!({"ok":true}), Some(UnixStream::connect(path).await?)))
            }
        }
    }
    .await;
    let (reply, socket) = result.unwrap_or_else(|e| (json!({"error":e.to_string()}), None));
    wire::write(&mut send, &reply).await?;
    if let Some(socket) = socket {
        let (read, write) = socket.into_split();
        bridge(recv, write, read, send).await?;
    }
    Ok(())
}

// Propagate client EOF so a service can reply after reading all its input.
// Service EOF ends the stream even when the client is still writing.
pub async fn bridge(
    mut input: impl AsyncRead + Unpin,
    mut up: impl AsyncWrite + Unpin,
    mut output: impl AsyncRead + Unpin,
    mut down: impl AsyncWrite + Unpin,
) -> Result<()> {
    let upload = async {
        copy(&mut input, &mut up).await?;
        up.shutdown().await
    };
    let download = async {
        copy(&mut output, &mut down).await?;
        down.shutdown().await
    };
    tokio::pin!(download);
    tokio::select! {
        done = upload => { done?; download.await?; },
        done = &mut download => { done?; },
    }
    Ok(())
}

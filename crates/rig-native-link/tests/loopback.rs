//! Real iroh endpoints over loopback UDP, real Unix sockets standing in for owners.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use rig_native_link::{
    AccessList, Gateway, GatewayConfig, LinkClient, LinkError, PeerKey, RefusalCode, SecretKey,
    SessionId, SessionLauncher, load_or_generate_secret,
};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::mpsc;

const WAIT: Duration = Duration::from_secs(10);

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("nl-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fake owner: reports each connection's first line, then echoes the rest.
fn spawn_owner(path: &Path) -> mpsc::UnboundedReceiver<String> {
    let listener = UnixListener::bind(path).unwrap();
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let tx = tx.clone();
            tokio::spawn(async move {
                let (read, mut write) = stream.into_split();
                let mut read = BufReader::new(read);
                let mut first = String::new();
                if read.read_line(&mut first).await.unwrap_or(0) == 0 {
                    return; // liveness probe
                }
                let _ = tx.send(first.clone());
                write.write_all(b"welcome\n").await.unwrap();
                let _ = tokio::io::copy(&mut read, &mut write).await;
            });
        }
    });
    rx
}

fn spawn_desktop(path: &Path) {
    let listener = UnixListener::bind(path).unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.write_all(b"frame-1\n").await;
        }
    });
}

struct Host {
    gateway: Gateway,
    sessions: PathBuf,
    link: PathBuf,
    project: PathBuf,
}

struct Launcher {
    sessions: PathBuf,
}

impl SessionLauncher for Launcher {
    fn launch<'a>(
        &'a self,
        project: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<SessionId, String>> + Send + 'a>> {
        Box::pin(async move {
            assert!(project.ends_with("project"));
            let id = SessionId::new("launched").unwrap();
            drop(spawn_owner(&self.sessions.join("launched.sock")));
            Ok(id)
        })
    }
}

async fn host(name: &str) -> Host {
    let root = scratch(name);
    let sessions = root.join("sessions");
    let link = root.join("link");
    let project = root.join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut config = GatewayConfig::new(&link, &sessions);
    config.bind = Some("127.0.0.1:0".parse().unwrap());
    config.allowed_projects = vec![project.clone()];
    config.launcher = Some(Arc::new(Launcher {
        sessions: sessions.clone(),
    }));
    let gateway = Gateway::start(config).await.unwrap();
    Host {
        gateway,
        sessions,
        link,
        project,
    }
}

async fn client(host: &Host, secret: SecretKey) -> LinkClient {
    LinkClient::new(secret, host.gateway.local_addr(), false)
        .await
        .unwrap()
}

fn refusal<T: std::fmt::Debug>(result: Result<T, LinkError>) -> RefusalCode {
    match result {
        Err(e) => e
            .refusal()
            .unwrap_or_else(|| panic!("expected a refusal, got {e}")),
        Ok(v) => panic!("expected a refusal, got {v:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admitted_peer_lists_attaches_launches_and_is_namespaced() {
    let host = host("session").await;
    let mut owner = spawn_owner(&host.sessions.join("alpha.sock"));
    spawn_desktop(&host.sessions.join("alpha.sock.desktop"));
    // A stale socket file with no listener is not listed.
    drop(std::os::unix::net::UnixListener::bind(host.sessions.join("stale.sock")).unwrap());

    let secret = SecretKey::generate();
    let me = PeerKey(secret.public());
    host.gateway
        .access()
        .allow(me, Some("laptop".into()))
        .unwrap();
    let laptop = client(&host, secret).await;

    let sessions = laptop.list().await.unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id.as_str(), "alpha");
    assert!(sessions[0].desktop);
    assert_eq!(
        laptop.is_relayed().await,
        Some(false),
        "loopback path is direct"
    );

    // Attach: the hello's client is prefixed with the authenticated key, whatever it claims.
    let alpha = SessionId::new("alpha").unwrap();
    let mut stream = laptop.attach(&alpha).await.unwrap();
    stream
        .write_all(b"{\"v\":1,\"type\":\"hello\",\"client\":\"other-peer:ui\"}\nping\n")
        .await
        .unwrap();
    let hello: Value = serde_json::from_str(
        &tokio::time::timeout(WAIT, owner.recv())
            .await
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(hello["client"], format!("{me}:other-peer:ui"));
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["v"], 1);
    let mut buf = [0u8; 13];
    tokio::time::timeout(WAIT, stream.read_exact(&mut buf))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&buf, b"welcome\nping\n");

    // A first line that is not a hello never reaches the owner.
    let mut bad = laptop.attach(&alpha).await.unwrap();
    bad.write_all(b"{\"type\":\"say\",\"client\":\"x\"}\n")
        .await
        .unwrap();
    let mut sink = Vec::new();
    let _ = tokio::time::timeout(WAIT, bad.read_to_end(&mut sink))
        .await
        .unwrap();
    assert!(sink.is_empty());
    assert!(owner.try_recv().is_err());

    let mut desktop = laptop.desktop(&alpha).await.unwrap();
    let mut frame = String::new();
    tokio::time::timeout(WAIT, desktop.read_to_string(&mut frame))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(frame, "frame-1\n");

    let missing = SessionId::new("missing").unwrap();
    assert_eq!(
        refusal(laptop.attach(&missing).await),
        RefusalCode::UnknownSession
    );
    assert_eq!(
        refusal(laptop.launch(&host.link).await),
        RefusalCode::ProjectNotAllowed
    );
    let launched = laptop.launch(&host.project).await.unwrap();
    assert_eq!(launched.id.as_str(), "launched");
    let ids: Vec<_> = laptop
        .list()
        .await
        .unwrap()
        .into_iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(ids.len(), 2);

    // An unlisted peer is refused before it can list anything.
    let stranger = client(&host, SecretKey::generate()).await;
    assert_eq!(refusal(stranger.list().await), RefusalCode::Unauthorized);
    assert_eq!(host.gateway.live_connections(&stranger.id()), 0);

    host.gateway.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn revocation_closes_live_streams_and_reconnect_follows_the_list() {
    let host = host("revoke").await;
    let _owner = spawn_owner(&host.sessions.join("alpha.sock"));
    let secret = SecretKey::generate();
    let me = PeerKey(secret.public());
    host.gateway.access().allow(me, None).unwrap();
    let laptop = client(&host, secret).await;
    let alpha = SessionId::new("alpha").unwrap();

    // Revocation through the gateway closes an attached stream at once.
    let mut stream = laptop.attach(&alpha).await.unwrap();
    stream
        .write_all(b"{\"v\":1,\"type\":\"hello\",\"client\":\"ui\"}\n")
        .await
        .unwrap();
    let mut buf = [0u8; 8];
    stream.read_exact(&mut buf).await.unwrap();
    assert!(host.gateway.revoke(&me).unwrap());
    let mut rest = Vec::new();
    let ended = tokio::time::timeout(WAIT, stream.read_to_end(&mut rest))
        .await
        .unwrap();
    assert!(ended.is_err(), "revoked stream must fail, not end cleanly");
    assert!(!host.gateway.access().is_allowed(&me));
    // The same client reconnects on its next call and is refused at admission.
    assert_eq!(refusal(laptop.list().await), RefusalCode::Unauthorized);

    // Re-allowing lets the same client reconnect.
    host.gateway.access().allow(me, None).unwrap();
    assert_eq!(laptop.list().await.unwrap().len(), 1);
    assert!(laptop.is_connected().await);

    // Revocation by another process (the CLI) is noticed and enforced live.
    let mut stream = laptop.attach(&alpha).await.unwrap();
    stream
        .write_all(b"{\"v\":1,\"type\":\"hello\",\"client\":\"ui\"}\n")
        .await
        .unwrap();
    stream.read_exact(&mut buf).await.unwrap();
    let out = rig_native_link::cli(vec![
        "--sessions".into(),
        host.sessions.display().to_string(),
        "--link".into(),
        host.link.display().to_string(),
        "revoke".into(),
        me.to_string(),
    ])
    .await
    .unwrap();
    assert_eq!(out, format!("revoked {me}"));
    let ended = tokio::time::timeout(WAIT, stream.read_to_end(&mut rest))
        .await
        .unwrap();
    assert!(ended.is_err());
    assert_eq!(host.gateway.live_connections(&me), 0);

    host.gateway.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keys_and_allow_list_persist() {
    let root = scratch("persist");
    let key_path = root.join("link/gateway.key");
    let first = load_or_generate_secret(&key_path).unwrap();
    let again = load_or_generate_secret(&key_path).unwrap();
    assert_eq!(first.public(), again.public());
    let mode = std::os::unix::fs::PermissionsExt::mode(
        &std::fs::metadata(&key_path).unwrap().permissions(),
    );
    assert_eq!(mode & 0o777, 0o600);

    // Concurrent first creators all end up with one complete key.
    let raced = root.join("race/gateway.key");
    let keys: Vec<_> = (0..8)
        .map(|_| {
            let raced = raced.clone();
            std::thread::spawn(move || load_or_generate_secret(&raced).unwrap().public())
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    assert!(keys.iter().all(|k| *k == keys[0]));
    assert_eq!(
        std::fs::read_dir(root.join("race")).unwrap().count(),
        1,
        "no temp files left"
    );

    let peer = PeerKey(SecretKey::generate().public());
    let other = PeerKey(SecretKey::generate().public());
    let list_path = root.join("link/allowed_peers");
    let a = AccessList::load(&list_path).unwrap();
    a.allow(peer, Some("my laptop".into())).unwrap();
    // A second handle (another process) adds without losing the first entry.
    AccessList::load(&list_path)
        .unwrap()
        .allow(other, None)
        .unwrap();
    let reloaded = AccessList::load(&list_path).unwrap();
    assert_eq!(reloaded.peers().len(), 2);
    assert!(reloaded.peers().contains(&(peer, Some("my laptop".into()))));
    assert!(a.reload_if_changed().unwrap());
    assert!(a.is_allowed(&other));
    assert!(reloaded.revoke(&peer).unwrap());
    assert!(!reloaded.revoke(&peer).unwrap());
    assert!(a.reload_if_changed().unwrap());
    assert!(!a.is_allowed(&peer));

    // CLI init/id agree, and list shows aliases.
    let dirs = vec![
        "--sessions".to_string(),
        root.join("sessions").display().to_string(),
        "--link".to_string(),
        root.join("link").display().to_string(),
    ];
    let with = |cmd: &[&str]| {
        let mut v = dirs.clone();
        v.extend(cmd.iter().map(|s| s.to_string()));
        v
    };
    let id = rig_native_link::cli(with(&["init"])).await.unwrap();
    assert_eq!(id, PeerKey(first.public()).to_string());
    assert_eq!(rig_native_link::cli(with(&["id"])).await.unwrap(), id);
    rig_native_link::cli(with(&["allow", &peer.to_string(), "desk", "top"]))
        .await
        .unwrap();
    let listed = rig_native_link::cli(with(&["list"])).await.unwrap();
    assert!(listed.contains(&format!("{peer} desk top")));
    assert!(
        rig_native_link::cli(with(&["allow", "not-a-key"]))
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn launch_allows_subdirectories_and_rejects_empty_allowlist_clearly() {
    let host = host("subdir").await;
    let sub = host.project.join("nested");
    std::fs::create_dir_all(&sub).unwrap();
    let secret = SecretKey::generate();
    host.gateway
        .access()
        .allow(PeerKey(secret.public()), None)
        .unwrap();
    let laptop = client(&host, secret).await;

    // Sibling is still refused, subdirectory under allowed root is allowed.
    assert_eq!(
        refusal(laptop.launch(&host.link).await),
        RefusalCode::ProjectNotAllowed
    );
    // Custom launcher in `host()` asserts `project.ends_with("project")`, so check
    // subdirectory with a gateway whose launcher accepts any path.
    host.gateway.shutdown().await;

    struct AnyLauncher {
        sessions: PathBuf,
    }
    impl SessionLauncher for AnyLauncher {
        fn launch<'a>(
            &'a self,
            _project: &'a Path,
        ) -> Pin<Box<dyn Future<Output = Result<SessionId, String>> + Send + 'a>> {
            Box::pin(async move {
                let id = SessionId::new("subok").unwrap();
                drop(spawn_owner(&self.sessions.join("subok.sock")));
                Ok(id)
            })
        }
    }

    let root = scratch("subdir-ok");
    let sessions = root.join("sessions");
    let link = root.join("link");
    let workspace = root.join("workspace");
    let repo = workspace.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    let mut cfg = GatewayConfig::new(&link, &sessions);
    cfg.bind = Some("127.0.0.1:0".parse().unwrap());
    cfg.allowed_projects = vec![workspace.clone()];
    cfg.launcher = Some(Arc::new(AnyLauncher {
        sessions: sessions.clone(),
    }));
    let gw = Gateway::start(cfg).await.unwrap();
    let secret = SecretKey::generate();
    gw.access().allow(PeerKey(secret.public()), None).unwrap();
    let cli = LinkClient::new(secret, gw.local_addr(), false)
        .await
        .unwrap();
    let launched = cli.launch(&repo).await.unwrap();
    assert_eq!(launched.id.as_str(), "subok");
    gw.shutdown().await;

    // Empty allowed_projects explains how to enable remote launch.
    let root2 = scratch("empty-projects");
    let mut cfg2 = GatewayConfig::new(root2.join("link"), root2.join("sessions"));
    cfg2.bind = Some("127.0.0.1:0".parse().unwrap());
    let gw2 = Gateway::start(cfg2).await.unwrap();
    let secret2 = SecretKey::generate();
    gw2.access().allow(PeerKey(secret2.public()), None).unwrap();
    let cli2 = LinkClient::new(secret2, gw2.local_addr(), false)
        .await
        .unwrap();
    let err = cli2.launch(&repo).await.unwrap_err();
    assert_eq!(err.refusal(), Some(RefusalCode::ProjectNotAllowed));
    assert!(err.to_string().contains("--project DIR"), "{err}");
    gw2.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn protocol_version_mismatch_is_refused_with_version_code() {
    let host = host("version").await;
    let secret = SecretKey::generate();
    host.gateway
        .access()
        .allow(PeerKey(secret.public()), None)
        .unwrap();

    // Send a request carrying an unsupported envelope version over real iroh.
    let ep = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .relay_mode(iroh::RelayMode::Disabled)
        .secret_key(secret)
        .bind()
        .await
        .unwrap();
    let conn = ep
        .connect(host.gateway.local_addr(), rig_native_link::ALPN)
        .await
        .unwrap();
    let (mut send, recv) = conn.open_bi().await.unwrap();
    send.write_all(b"{\"v\":999,\"op\":\"list\"}\n")
        .await
        .unwrap();
    send.finish().unwrap();
    let mut line = String::new();
    let mut reader = BufReader::new(recv);
    tokio::time::timeout(WAIT, reader.read_line(&mut line))
        .await
        .unwrap()
        .unwrap();
    let parsed: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(parsed["err"]["code"], "version", "{parsed}");
    assert!(
        parsed["err"]["message"]
            .as_str()
            .unwrap()
            .contains("gateway speaks v1"),
        "{parsed}"
    );
    ep.close().await;
    host.gateway.shutdown().await;
}

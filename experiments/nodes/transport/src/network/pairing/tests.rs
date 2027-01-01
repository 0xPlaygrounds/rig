use super::*;
use crate::{Op, Request};
use iroh::{
    RelayMap, RelayMode, address_lookup::memory::MemoryLookup, test_utils::run_relay_server,
};
use iroh_relay::tls::CaTlsConfig;
use std::{
    fs,
    net::Ipv4Addr,
    os::unix::fs::{MetadataExt, PermissionsExt},
};
use tokio::task::JoinHandle;

fn loopback(lookup: &MemoryLookup) -> Result<Builder> {
    Ok(Endpoint::builder(presets::Minimal)
        .clear_ip_transports()
        .bind_addr((Ipv4Addr::LOCALHOST, 0))?
        .relay_mode(RelayMode::Disabled)
        .address_lookup(lookup.clone()))
}

fn relay(lookup: &MemoryLookup, map: RelayMap) -> Builder {
    Endpoint::builder(presets::Minimal)
        .clear_ip_transports()
        .relay_mode(RelayMode::Custom(map))
        .ca_tls_config(CaTlsConfig::insecure_skip_verify())
        .address_lookup(lookup.clone())
}

fn serve(node: &PairedNode, lookup: &MemoryLookup) -> JoinHandle<()> {
    lookup.add_endpoint_info(node.node.address());
    let node = node.clone();
    tokio::spawn(async move {
        node.serve(
            |request| async move {
                match request.accept() {
                    Ok(_) => Reply::Accepted { through: 1 },
                    Err(reason) => Reply::Rejected(reason),
                }
            },
            |_| async { Err(Reject::Missing) },
        )
        .await;
    })
}

async fn linked(node: &PairedNode, name: &str) -> Result<Link> {
    Ok(timeout(DEADLINE * 3, async {
        loop {
            if let Some(link) = node.link(name) {
                return link;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await?)
}

fn read(node: &PairedNode) -> Request {
    Request {
        target: Target {
            node: node.id(),
            session: "s".into(),
            agent: "a".into(),
        },
        op: Op::Read { after: None },
    }
}

#[tokio::test]
async fn both_restart_and_reconnect_on_a_new_private_relay_then_unpair() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let studio = temp.path().join("a");
    let laptop = temp.path().join("b");
    let ids = {
        let lookup = MemoryLookup::new();
        let a = PairedNode::bind(&studio, Some("studio"), loopback(&lookup)?).await?;
        let b = PairedNode::bind(&laptop, Some("laptop"), loopback(&lookup)?).await?;
        let server = serve(&a, &lookup);
        let client = serve(&b, &lookup);
        let code = a.invite()?;
        ensure!(code.len() == 64);
        ensure!(b.pair(&code).await? == "studio");
        a.publish(read(&a).target)?;
        let link = linked(&b, "studio").await?;
        ensure!(link.request(read(&a)).await? == Reply::Accepted { through: 1 });
        ensure!(link.0.paths().iter().any(|p| p.is_ip()));
        linked(&a, "laptop").await?;
        let ids = (a.id(), b.id());
        tokio::join!(a.close(), b.close());
        server.await?;
        client.await?;
        ids
    };
    tokio::task::yield_now().await;
    let lookup = MemoryLookup::new();
    let (map, _, _relay) = run_relay_server().await?;
    let a = PairedNode::bind(&studio, None, relay(&lookup, map.clone())).await?;
    let b = PairedNode::bind(&laptop, None, relay(&lookup, map)).await?;
    ensure!((a.id(), b.id()) == ids);
    a.online().await?;
    b.online().await?;
    let server = serve(&a, &lookup);
    let client = serve(&b, &lookup);
    let ab = linked(&a, "laptop").await?;
    let ba = linked(&b, "studio").await?;
    ensure!(ba.0.paths().iter().any(|p| p.is_relay()));
    ensure!(ba.request(read(&a)).await? == Reply::Rejected(Reject::Denied));
    a.publish(read(&a).target)?;
    ensure!(ba.request(read(&a)).await? == Reply::Accepted { through: 1 });
    let stale = a.invite()?;
    let epoch = a.pairing.lock().epoch;
    a.unpair("laptop")?;
    ensure!(
        a.pairing
            .enroll("laptop".into(), b.node.endpoint.id(), epoch)
            .is_err()
    );
    ensure!(b.pair(&stale).await.is_err());
    timeout(DEADLINE, ab.0.closed()).await?;
    timeout(DEADLINE, ba.0.closed()).await?;
    ensure!(a.peers().is_empty());
    ensure!(ba.request(read(&a)).await.is_err());
    ensure!(
        timeout(DEADLINE, b.dial(a.node.endpoint.id()))
            .await?
            .is_err()
    );
    tokio::join!(a.close(), b.close());
    server.await?;
    client.await?;
    drop((a, b));
    tokio::task::yield_now().await;
    let (store, _) = Store::open(&studio, None)?;
    ensure!(store.peers.is_empty());
    Ok(())
}

#[tokio::test]
async fn invitations_are_single_use_expiring_and_names_cannot_be_rebound() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let a = PairedNode::bind(&temp.path().join("a"), Some("host"), loopback(&lookup)?).await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("peer"), loopback(&lookup)?).await?;
    let c = PairedNode::bind(&temp.path().join("c"), Some("peer"), loopback(&lookup)?).await?;
    let server = serve(&a, &lookup);
    let expired = a.invite()?;
    if let Some(invite) = &mut a.pairing.lock().invite {
        invite.expires = Instant::now();
    }
    ensure!(b.pair(&expired).await.is_err());
    let code = a.invite()?;
    let mut wrong = BASE64.decode(&code)?;
    if let Some(last) = wrong.last_mut() {
        *last ^= 1;
    }
    ensure!(b.pair(&BASE64.encode(wrong)).await.is_err());
    ensure!(a.peers().is_empty() && b.peers().is_empty());
    ensure!(b.pair(&code).await? == "host");
    ensure!(b.pair(&code).await.is_err());
    ensure!(c.pair(&a.invite()?).await.is_err());
    ensure!(c.peers().is_empty());
    ensure!(a.pairing.pinned(b.node.endpoint.id()));
    ensure!(!a.pairing.pinned(c.node.endpoint.id()));
    a.close().await;
    server.await?;
    Ok(())
}

#[test]
fn reject_copied_corrupt_missing_or_exposed_keys() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let a = temp.path().join("a");
    let b = temp.path().join("b");
    let (store, _) = Store::open(&a, Some("host"))?;
    ensure!(Store::open(&a, None).is_err());
    drop(store);
    let _ = Store::open(&b, Some("peer"))?;
    let key = a.join("key");
    ensure!(fs::metadata(&a)?.mode() & 0o777 == 0o700);
    ensure!(fs::metadata(&key)?.mode() & 0o777 == 0o600);
    fs::set_permissions(&key, fs::Permissions::from_mode(0o644))?;
    ensure!(Store::open(&a, None).is_err());
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600))?;
    fs::copy(b.join("key"), &key)?;
    ensure!(Store::open(&a, Some("host")).is_err());
    fs::write(&key, b"corrupt")?;
    ensure!(Store::open(&a, None).is_err());
    fs::remove_file(&key)?;
    ensure!(Store::open(&a, Some("host")).is_err());
    std::os::unix::fs::symlink(b.join("key"), &key)?;
    ensure!(Store::open(&a, None).is_err());
    Ok(())
}

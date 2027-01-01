use super::store::SELF;
use super::*;
use crate::{Cursor, Op, Reject, Request};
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

fn accepted() -> Reply {
    let run = "run".into();
    Reply::Accepted {
        through: Cursor { run, at: 1 },
    }
}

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
        node.serve(|request| async move {
            match request.accept() {
                Ok(_) => accepted(),
                Err(reason) => Reply::Rejected(reason),
            }
        })
        .await;
    })
}

/// The pairing with the only other machine, also one that is not complete.
fn paired(node: &PairedNode) -> Result<String> {
    let book = node.pairing.lock();
    let pin = book.store.peers.values().next().context("not paired")?;
    Ok(pin.pairing.clone())
}

async fn linked(node: &PairedNode, name: &str) -> Result<Link> {
    Ok(timeout(DEADLINE * 3, async {
        loop {
            let id = node.peers().into_iter().find(|(_, it)| it == name);
            if let Some(link) = id.and_then(|(id, _)| node.link_to(&id)) {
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

async fn confirm(
    a: &PairedNode,
    b: &PairedNode,
    code: &str,
    check: oneshot::Receiver<PairCheck>,
    yes: bool,
) -> Result<()> {
    let (shown, label) = oneshot::channel();
    let joining = b.pair(code, async move |text| {
        shown.send(text).ok().context("no display")
    });
    let inviting = async {
        let check = timeout(DEADLINE, check).await??;
        ensure!(check.name == b.name());
        ensure!(check.words.split_whitespace().count() == 2);
        ensure!(label.await? == format!("{}: {}", check.name, check.words));
        ensure!(a.status()? == a.name() && b.status()? == b.name());
        ensure!(a.pairing.lock().store.peers.is_empty());
        ensure!(check.confirm(yes).await.is_ok() == yes);
        Ok::<_, anyhow::Error>(())
    };
    let (joined, checked) = tokio::join!(joining, inviting);
    checked?;
    if yes {
        ensure!(joined? == a.name());
    } else {
        ensure!(joined.is_err());
        ensure!(a.status()? == a.name() && b.status()? == b.name());
    }
    Ok(())
}

async fn ignore(_: String) -> Result<()> {
    Ok(())
}

#[tokio::test]
async fn a_read_detects_the_loss_of_the_only_relay() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let (map, _, relay_server) = run_relay_server().await?;
    let a = PairedNode::bind(
        &temp.path().join("a"),
        Some("a"),
        relay(&lookup, map.clone()),
    )
    .await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("b"), relay(&lookup, map)).await?;
    a.online().await?;
    b.online().await?;
    let server = serve(&a, &lookup);
    let client = serve(&b, &lookup);
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    let ab = linked(&a, "b").await?;
    let ba = linked(&b, "a").await?;
    b.publish(read(&b).target)?;
    ensure!(ab.request(read(&b)).await? == accepted());
    relay_server.shutdown().await?;
    tokio::time::sleep(Duration::from_secs(6)).await;
    ensure!(ab.0.close_reason().is_none() && ba.0.close_reason().is_none());
    ensure!(
        timeout(Duration::from_secs(5), ab.request(read(&b)))
            .await?
            .is_err()
    );
    ensure!(ab.0.close_reason().is_some() && ba.0.close_reason().is_none());
    ensure!(a.status()?.contains("b: disconnected,"));
    ensure!(b.status()?.contains("a: connected,"));
    tokio::join!(a.close(), b.close());
    server.await?;
    client.await?;
    Ok(())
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
        let (code, check) = a.invite()?;
        ensure!(code.len() == 64);
        confirm(&a, &b, &code, check, true).await?;
        a.publish(read(&a).target)?;
        let link = linked(&b, "studio").await?;
        ensure!(link.request(read(&a)).await? == accepted());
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
    ensure!(ba.request(read(&a)).await? == accepted());
    let (stale, _check) = a.invite()?;
    let epoch = a.pairing.lock().epoch;
    a.unpair("laptop")?;
    ensure!(
        a.pairing
            .enroll("laptop".into(), b.node.endpoint.id(), epoch, true)
            .is_err()
    );
    ensure!(b.pair(&stale, ignore).await.is_err());
    timeout(DEADLINE, ab.0.closed()).await?;
    timeout(DEADLINE, ba.0.closed()).await?;
    ensure!(a.status()? == a.name());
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

/// The same two machines are paired again. To each the other is a new one: what
/// was asked or granted before, and was not sent or answered yet, goes nowhere.
#[tokio::test]
async fn a_pairing_that_is_over_does_not_come_back_with_the_machine() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let a = PairedNode::bind(&temp.path().join("a"), Some("host"), loopback(&lookup)?).await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("peer"), loopback(&lookup)?).await?;
    let server = serve(&a, &lookup);
    let client = serve(&b, &lookup);
    a.publish(read(&a).target)?;
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    linked(&b, "host").await?;
    let before = (paired(&a)?, paired(&b)?);
    let queued = a.pairing.grants.pending(before.0.clone(), read(&a));
    let queued = queued.context("missing grant")?;

    ensure!(a.unpair("peer")? == before.0 && b.unpair("host")? == before.1);
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    // Another pairing, of the same identity.
    let link = linked(&b, "host").await?;
    ensure!(link.peer() == a.id() && link.request(read(&a)).await? == accepted());
    ensure!(paired(&a)? != before.0 && paired(&b)? != before.1);
    ensure!(b.link_to(&before.1).is_none(), "the old one finds the link");
    ensure!(queued.accept() == Err(Reject::Denied));
    ensure!(a.pairing.grants.pending(before.0, read(&a)).is_none());
    tokio::join!(a.close(), b.close());
    server.await?;
    client.await?;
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
    let (expired, _check) = a.invite()?;
    if let Some(invite) = &mut a.pairing.lock().invite {
        // Simulate sleep with an unchanged monotonic clock.
        invite.expires.wall = SystemTime::now() - LIFETIME;
    }
    ensure!(b.pair(&expired, ignore).await.is_err());
    let (declined, check) = a.invite()?;
    confirm(&a, &b, &declined, check, false).await?;
    ensure!(a.peers().is_empty() && b.peers().is_empty());
    let (code, check) = a.invite()?;
    let mut wrong = BASE64.decode(code.as_bytes())?;
    if let Some(last) = wrong.last_mut() {
        *last ^= 1;
    }
    ensure!(b.pair(&BASE64.encode(wrong), ignore).await.is_err());
    ensure!(a.status()? == a.name() && b.status()? == b.name());
    confirm(&a, &b, &code, check, true).await?;
    ensure!(
        b.pair(&code, ignore)
            .await
            .is_err_and(|err| err.to_string() == USED)
    );
    ensure!(
        a.pairing
            .lock()
            .used
            .last()
            .is_some_and(|used| used.name == "peer")
    );
    let (new, _check) = a.invite()?;
    ensure!(c.pair(&new, ignore).await.is_err());
    ensure!(c.status()? == c.name());
    let with = |node: &PairedNode| a.pairing.lock().store.with(node.node.endpoint.id());
    ensure!(with(&b).is_some_and(|pairing| a.pairing.stands(&pairing)));
    ensure!(with(&c).is_none());
    a.close().await;
    server.await?;
    Ok(())
}

#[tokio::test]
async fn interrupted_pairing_stays_incomplete_across_restart() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("host");
    let lookup = MemoryLookup::new();
    let a = PairedNode::bind(&dir, Some("host"), loopback(&lookup)?).await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("peer"), loopback(&lookup)?).await?;
    let server = serve(&a, &lookup);
    a.publish(read(&a).target)?;
    let (code, check) = a.invite()?;
    let raw = BASE64.decode(code.as_bytes())?;
    let conn = b.node.endpoint.connect(a.node.endpoint.id(), PAIR).await?;
    let (mut send, mut recv) = conn.open_bi().await?;
    send.write_all(raw.get(32..).context("missing secret")?)
        .await?;
    send.write_all(b"peer").await?;
    send.finish()?;
    ensure!(recv.read_to_end(48).await? == b"host");
    let (mut ready, mut ack) = conn.open_bi().await?;
    ready.write_all(b"ready").await?;
    ready.finish()?;
    let check = check.await?;
    let interrupt = async {
        ensure!(ack.read_to_end(8).await? == b"saved");
        conn.close(1u32.into(), b"interrupt");
        Ok::<_, anyhow::Error>(())
    };
    let (confirmed, interrupted) = tokio::join!(check.confirm(true), interrupt);
    interrupted?;
    ensure!(confirmed.is_err());
    ensure!(a.status()?.contains("peer: incomplete"));
    ensure!(a.pairing.grants.pending(paired(&a)?, read(&a)).is_none());
    ensure!(b.dial(a.node.endpoint.id()).await.is_err());
    a.close().await;
    server.await?;
    drop(a);
    tokio::task::yield_now().await;
    let reopened = PairedNode::bind(&dir, None, loopback(&lookup)?).await?;
    reopened.publish(read(&reopened).target)?;
    ensure!(reopened.status()?.contains("peer: incomplete"));
    ensure!(!reopened.pairing.stands(&paired(&reopened)?));
    ensure!(
        reopened
            .pairing
            .grants
            .pending(paired(&reopened)?, read(&reopened))
            .is_none()
    );
    Ok(())
}

#[tokio::test]
async fn uncertain_save_closes_links_and_revokes_until_reopen() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let dir = temp.path().join("host");
    let a = PairedNode::bind(&dir, Some("host"), loopback(&lookup)?).await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("peer"), loopback(&lookup)?).await?;
    let server = serve(&a, &lookup);
    let client = serve(&b, &lookup);
    a.publish(read(&a).target)?;
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    let ab = linked(&a, "peer").await?;
    let ba = linked(&b, "host").await?;
    ensure!(a.status()?.contains("added "));
    let queued = a
        .pairing
        .grants
        .pending(paired(&a)?, read(&a))
        .context("missing grant")?;
    a.pairing.lock().store.fail_after_save = true;
    ensure!(a.unpair("peer").is_err_and(|err| err.to_string() == STOP));
    ensure!(queued.accept() == Err(Reject::Denied));
    ensure!(a.status().is_err() && a.invite().is_err() && a.publish(read(&a).target).is_err());
    timeout(DEADLINE, ab.0.closed()).await?;
    timeout(DEADLINE, ba.0.closed()).await?;
    ensure!(b.dial(a.node.endpoint.id()).await.is_err());
    tokio::join!(a.close(), b.close());
    server.await?;
    client.await?;
    drop((a, b));
    tokio::task::yield_now().await;
    let reopened = PairedNode::bind(&dir, None, loopback(&lookup)?).await?;
    ensure!(reopened.status()? == "host");
    Ok(())
}

#[test]
fn reject_copied_corrupt_missing_or_exposed_keys() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let a = temp.path().join("a");
    let b = temp.path().join("b");
    let (mut store, first) = Store::open(&a, Some("host"))?;
    let (mut other, second) = Store::open(&b, Some("peer"))?;
    store.enroll("peer".into(), second.public(), true)?;
    other.enroll("host".into(), first.public(), true)?;
    drop(other);
    ensure!(Store::open(&a, None).is_err());
    drop(store);

    let status = PairedNode::status_stopped(&a)?;
    ensure!(status.contains("peer: disconnected, added ") && status.ends_with(" UTC"));
    let (a_dir, a, b) = (a.clone(), a.join(SELF), b.join(SELF));
    let key = a.join("key");
    ensure!(fs::metadata(&a)?.mode() & 0o777 == 0o700);
    ensure!(fs::metadata(&key)?.mode() & 0o777 == 0o600);
    fs::set_permissions(&key, fs::Permissions::from_mode(0o644))?;
    ensure!(Store::open(&a_dir, None).is_err());
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600))?;
    fs::copy(b.join("key"), &key)?;
    ensure!(Store::open(&a_dir, Some("host")).is_err());
    fs::write(&key, b"corrupt")?;
    ensure!(Store::open(&a_dir, None).is_err());
    fs::remove_file(&key)?;
    ensure!(Store::open(&a_dir, Some("host")).is_err());
    std::os::unix::fs::symlink(b.join("key"), &key)?;
    ensure!(Store::open(&a_dir, None).is_err());
    Ok(())
}

/// A machine that is paired with none is the same one after a restart, whatever
/// else is in its folder, and can be paired then.
#[tokio::test]
async fn an_identity_is_kept_before_anything_is_paired() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("a");
    let lookup = MemoryLookup::new();
    let id = {
        let a = PairedNode::bind(&dir, Some("host"), loopback(&lookup)?).await?;
        fs::write(dir.join("tab"), b"{}")?;
        fs::create_dir(dir.join("page-used"))?;
        let id = a.id();
        a.close().await;
        id
    };
    let a = PairedNode::bind(&dir, None, loopback(&lookup)?).await?;
    ensure!(a.id() == id && a.name() == "host");
    let b = PairedNode::bind(&temp.path().join("b"), Some("peer"), loopback(&lookup)?).await?;
    let server = serve(&a, &lookup);
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    a.close().await;
    server.await?;

    Ok(())
}

/// Only a folder that never had an identity gets one. With any file of it gone
/// it is refused, and left as it is. What a first start left half done is no
/// identity.
#[test]
fn a_damaged_identity_is_refused_and_a_half_made_one_is_made_again() -> Result<()> {
    for lost in ["peers", "identity", "key"] {
        let temp = tempfile::tempdir()?;
        let dir = temp.path().join("a");
        drop(Store::open(&dir, Some("host"))?);
        let files = dir.join(SELF);
        fs::remove_file(files.join(lost))?;
        let held = |name: &str| fs::read(files.join(name)).ok();
        let before = ["key", "identity", "peers"].map(held);
        let why = Store::open(&dir, Some("host")).err().context(lost)?;
        ensure!(
            why.to_string().contains("pair every machine again"),
            "{why}"
        );
        ensure!(["key", "identity", "peers"].map(held) == before, "{lost}");
    }
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("b");
    drop(Store::open(&dir, Some("host"))?);
    let half = dir.join("self.new");
    fs::rename(dir.join(SELF), &half)?;
    fs::remove_file(half.join("peers"))?;
    drop(Store::open(&dir, Some("host"))?);
    ensure!(!half.exists() && Store::open(&dir, None).is_ok());
    Ok(())
}

// Keep handles to the original connections. A fast reconnection must not hide
// a false disconnect from this measurement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "scripts/nodes-e2e/traffic.py controls the isolated network"]
async fn paired_idle_cost_and_loss() -> Result<()> {
    use std::io::Write;
    use tokio::time::{Instant, sleep};

    let temp = tempfile::tempdir()?;
    let mut pairs = Vec::new();
    let mut links = Vec::new();
    for i in 0..8 {
        let lookup = MemoryLookup::new();
        let left = temp.path().join(format!("a{i}"));
        let right = temp.path().join(format!("b{i}"));
        let a = PairedNode::bind(&left, Some("a"), loopback(&lookup)?).await?;
        let b = PairedNode::bind(&right, Some("b"), loopback(&lookup)?).await?;
        let server = serve(&a, &lookup);
        let client = serve(&b, &lookup);
        let (code, check) = a.invite()?;
        confirm(&a, &b, &code, check, true).await?;
        a.publish(read(&a).target)?;
        b.publish(read(&b).target)?;
        links.push((linked(&a, "b").await?, read(&b)));
        links.push((linked(&b, "a").await?, read(&a)));
        pairs.push((a, b, server, client));
    }
    sleep(Duration::from_secs(5)).await;
    let traffic = || {
        let mut traffic = (0u64, 0u64);
        for (link, _) in &links {
            let stats = link.0.stats();
            traffic.0 += stats.udp_tx.datagrams + stats.udp_rx.datagrams;
            traffic.1 += stats.udp_tx.bytes + stats.udp_rx.bytes;
        }
        traffic
    };
    let before = traffic();
    let start = Instant::now();
    sleep(Duration::from_secs(90)).await;
    let after = traffic();
    let elapsed = start.elapsed().as_secs_f64();
    let packets = after.0 - before.0;
    let bytes = after.1 - before.1;
    let hourly = 3600.0 / elapsed / links.len() as f64;
    println!(
        "idle links={} elapsed={elapsed:.3}s packets={packets} bytes={bytes} packets_per_hour_per_link={:.1} bytes_per_hour_per_link={:.1}",
        links.len(),
        packets as f64 * hourly,
        bytes as f64 * hourly
    );
    ensure!(
        links
            .iter()
            .all(|(link, _)| link.0.close_reason().is_none())
    );
    println!("apply netem");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    ensure!(line.trim() == "ready", "netem was not installed");
    let mut reads = JoinSet::new();
    for (link, request) in links {
        reads.spawn(async move {
            sleep(Duration::from_secs(90)).await;
            let idle_drop = link.0.close_reason().is_some();
            let mut answered = 0;
            for _ in 0..8 {
                if link.0.close_reason().is_some() {
                    break;
                }
                if link
                    .request(request.clone())
                    .await
                    .is_ok_and(|r| r == accepted())
                {
                    answered += 1;
                }
            }
            (idle_drop, link.0.close_reason().is_some(), answered)
        });
    }
    let (mut idle, mut closed, mut answers) = (0, 0, 0);
    while let Some(outcome) = reads.join_next().await {
        let (lost, gone, count) = outcome?;
        idle += usize::from(lost);
        closed += usize::from(gone);
        answers += count;
    }
    println!(
        "netem idle_disconnects={idle}/16 total_disconnects={closed}/16 answered={answers}/128"
    );
    for (a, b, server, client) in pairs {
        tokio::join!(a.close(), b.close());
        server.await?;
        client.await?;
    }
    ensure!(closed == 0, "an original link dropped");
    Ok(())
}

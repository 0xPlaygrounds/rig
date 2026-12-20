use crate::{
    access::{self, Invites, Registry},
    daemon::valid_service,
};
use anyhow::{Result, ensure};
use iroh::{EndpointAddr, SecretKey};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    time::{Duration, Instant},
};

#[test]
fn private_identity_and_allow_list_survive_restarts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let key = access::key(dir)?.public();
    ensure!(access::key(dir)?.public() == key);
    let addr =
        EndpointAddr::new(SecretKey::generate().public()).with_ip_addr("127.0.0.1:1234".parse()?);
    let mut registry = Registry::load(dir)?;
    registry.enroll(dir, "other", addr.clone())?;
    ensure!(registry.enroll(dir, "bad\nentry", addr.clone()).is_err());
    ensure!(
        registry
            .enroll(dir, "other", EndpointAddr::new(key))
            .is_err()
    );
    ensure!(registry.enroll(dir, "new", addr.clone()).is_err());
    let mut registry = Registry::load(dir)?;
    ensure!(registry.peers.get("other").is_some_and(|p| p.addr == addr));
    for file in ["key", "peers"] {
        ensure!(fs::metadata(dir.join(file))?.permissions().mode() & 0o777 == 0o600);
    }
    registry.revoke(dir, "other")?;
    ensure!(Registry::load(dir)?.peers.is_empty());
    for bad in [
        format!("{key}"),
        format!("{key} a b"),
        format!("{key} a\n{key} b"),
        format!("{key} a\n{} a", addr.id),
        "notakey alias".to_owned(),
    ] {
        fs::write(dir.join("peers"), bad)?;
        ensure!(Registry::load(dir).is_err());
    }
    Ok(())
}

#[test]
fn invite_checks_every_byte_and_expires_at_ten_minutes() -> Result<()> {
    let now = Instant::now();
    let mut invites = Invites::default();
    let secret = invites.mint(now)?;
    let other = invites.mint(now)?;
    ensure!(secret.len() == 64 && secret != other);
    for index in 0..32 {
        let mut wrong = hex::decode(&secret)?;
        if let Some(byte) = wrong.get_mut(index) {
            *byte ^= 1;
        }
        ensure!(invites.consume(&hex::encode(wrong), now).is_err());
    }
    ensure!(invites.consume("not hex", now).is_err());
    let before = now + Duration::from_secs(599);
    invites.consume(&secret, before)?;
    ensure!(invites.consume(&secret, before).is_err());
    ensure!(
        invites
            .consume(&other, now + Duration::from_secs(600))
            .is_err()
    );
    Ok(())
}

#[test]
fn service_names_are_bounded_ascii_segments() {
    for good in ["a", "-", "agents", "term-main-32", &"a".repeat(64)] {
        assert!(valid_service(good));
    }
    for bad in [
        "",
        ".",
        "../key",
        "a/b",
        "A",
        "a.b",
        "a_",
        "a\n",
        "ø",
        "a\0",
        &"a".repeat(65),
    ] {
        assert!(!valid_service(bad));
    }
}

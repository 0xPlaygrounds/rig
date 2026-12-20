//! Private identity, allow list and single-use invitations.

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use iroh::{EndpointAddr, EndpointId, SecretKey, endpoint::Connection};
use subtle::ConstantTimeEq;
use tempfile::NamedTempFile;

pub fn private_dir(dir: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

pub fn key(dir: &Path) -> Result<SecretKey> {
    private_dir(dir)?;
    let path = dir.join("key");
    if !path.try_exists()? {
        let mut tmp = NamedTempFile::new_in(dir)?;
        tmp.write_all(&SecretKey::generate().to_bytes())?;
        tmp.as_file().sync_all()?;
        if let Err(e) = tmp.persist_noclobber(&path)
            && e.error.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(e.into());
        }
    }
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let bytes = fs::read(path)?;
    Ok(SecretKey::from_bytes(
        bytes
            .as_slice()
            .try_into()
            .context("expected 32-byte link key")?,
    ))
}

pub fn save(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dir.join(name))?;
    Ok(())
}

pub fn check_alias(alias: &str) -> Result<()> {
    ensure!(
        (1..=128).contains(&alias.len())
            && alias
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        "invalid peer alias"
    );
    Ok(())
}

#[derive(Default)]
pub struct Invites(Vec<([u8; 32], Instant)>);

impl Invites {
    pub fn mint(&mut self, now: Instant) -> Result<String> {
        self.0.retain(|(_, until)| *until > now);
        let mut secret = [0; 32];
        getrandom::fill(&mut secret)?;
        self.0.push((secret, now + Duration::from_secs(600)));
        Ok(hex::encode(secret))
    }

    pub fn consume(&mut self, secret: &str, now: Instant) -> Result<()> {
        let mut candidate = [0; 32];
        hex::decode_to_slice(secret, &mut candidate).context("invalid invite")?;
        let mut matched = false;
        self.0.retain(|(key, until)| {
            let equal = bool::from(key.ct_eq(&candidate));
            matched |= equal & (*until > now);
            !equal && *until > now
        });
        ensure!(matched, "invalid or expired invite");
        Ok(())
    }
}

pub struct Peer {
    pub addr: EndpointAddr,
    pub live: Vec<Connection>,
}

impl Peer {
    pub fn connection(&self) -> Option<&Connection> {
        self.live.iter().find(|c| c.close_reason().is_none())
    }

    pub fn remember(&mut self, dir: &Path, addr: EndpointAddr) -> Result<()> {
        if self.addr != addr {
            save(
                dir,
                &format!("{}.json", addr.id),
                &serde_json::to_vec(&addr)?,
            )?;
            self.addr = addr;
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Registry {
    pub peers: BTreeMap<String, Peer>,
    pub invites: Invites,
}

impl Registry {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("peers");
        if !path.try_exists()? {
            save(dir, "peers", b"")?;
        }
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        let mut registry = Self::default();
        for line in fs::read_to_string(path)?
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            let mut fields = line.split_whitespace();
            let id: EndpointId = fields.next().context("missing key")?.parse()?;
            let alias = fields.next().context("missing alias")?;
            ensure!(fields.next().is_none(), "extra fields in peers");
            check_alias(alias)?;
            ensure!(
                !registry.peers.contains_key(alias) && registry.by_id(id).is_none(),
                "duplicate alias or id in peers"
            );
            let addr = match fs::read(dir.join(format!("{id}.json"))) {
                Ok(bytes) => serde_json::from_slice(&bytes)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => EndpointAddr::new(id),
                Err(e) => return Err(e.into()),
            };
            ensure!(addr.id == id, "address cache key mismatch");
            registry
                .peers
                .insert(alias.to_owned(), Peer { addr, live: vec![] });
        }
        Ok(registry)
    }

    pub fn by_id(&mut self, id: EndpointId) -> Option<&mut Peer> {
        self.peers.values_mut().find(|p| p.addr.id == id)
    }

    fn persist(&self, dir: &Path) -> Result<()> {
        let lines: String = self
            .peers
            .iter()
            .map(|(alias, peer)| format!("{} {alias}\n", peer.addr.id))
            .collect();
        save(dir, "peers", lines.as_bytes())
    }

    pub fn enroll(&mut self, dir: &Path, alias: &str, addr: EndpointAddr) -> Result<()> {
        check_alias(alias)?;
        if let Some(peer) = self.peers.get_mut(alias) {
            ensure!(peer.addr.id == addr.id, "alias {alias} already in use");
            return peer.remember(dir, addr);
        }
        ensure!(
            self.by_id(addr.id).is_none(),
            "key already enrolled under another name"
        );
        let mut peer = Peer {
            addr: EndpointAddr::new(addr.id),
            live: vec![],
        };
        peer.remember(dir, addr)?;
        self.peers.insert(alias.to_owned(), peer);
        if let Err(e) = self.persist(dir) {
            self.peers.remove(alias);
            return Err(e);
        }
        Ok(())
    }

    pub fn revoke(&mut self, dir: &Path, alias: &str) -> Result<()> {
        let peer = self.peers.remove(alias).context("unknown peer")?;
        if let Err(e) = self.persist(dir) {
            self.peers.insert(alias.to_owned(), peer);
            return Err(e);
        }
        for conn in peer.live {
            conn.close(1u32.into(), b"revoked");
        }
        let _ = fs::remove_file(dir.join(format!("{}.json", peer.addr.id)));
        Ok(())
    }
}

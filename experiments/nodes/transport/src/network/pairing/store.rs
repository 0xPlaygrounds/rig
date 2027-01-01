use anyhow::{Context, Result, ensure};
use iroh::{EndpointId, SecretKey};
use rustix::{fs::OFlags, process::geteuid};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
use zeroize::Zeroizing;

const MAX_PEERS: usize = 16;

pub(super) fn check_name(name: &str) -> Result<()> {
    ensure!(
        (1..=48).contains(&name.len())
            && name
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        "use a short machine name starting with a letter or digit"
    );
    Ok(())
}

fn private(path: &Path, directory: bool) -> Result<File> {
    let flags = OFlags::NOFOLLOW | OFlags::NONBLOCK;
    let file = File::options()
        .read(true)
        .custom_flags(flags.bits() as i32)
        .open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.uid() == geteuid().as_raw()
            && if directory {
                meta.is_dir() && meta.mode() & 0o777 == 0o700
            } else {
                meta.is_file() && meta.nlink() == 1 && meta.mode() & 0o777 == 0o600
            },
        "node storage must be private (0700 directory, 0600 regular files)"
    );
    Ok(file)
}

fn save(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dir.join(name))?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    name: String,
    id: EndpointId,
}

pub(super) struct Store {
    _lock: File,
    dir: PathBuf,
    identity: Identity,
    pub(super) peers: BTreeMap<String, EndpointId>,
}

impl Store {
    pub(super) fn open(dir: &Path, name: Option<&str>) -> Result<(Self, SecretKey)> {
        if let Some(name) = name {
            check_name(name)?;
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
        }
        let lock = private(dir, true)?;
        lock.try_lock().context("node directory in use")?;
        let key_path = dir.join("key");
        let identity_path = dir.join("identity");
        let peers_path = dir.join("peers");
        // Never turn a missing or copied key into a new trusted identity.
        if fs::read_dir(dir)?.next().is_none() {
            let name = name.context("initialize with invite or pair")?.to_owned();
            let key = SecretKey::generate();
            let identity = Identity {
                name,
                id: key.public(),
            };
            save(dir, "key", &*Zeroizing::new(key.to_bytes()))?;
            save(dir, "identity", &serde_json::to_vec(&identity)?)?;
            save(dir, "peers", b"[]")?;
        }
        let mut file = private(&key_path, false)?;
        ensure!(file.metadata()?.len() == 32, "invalid node key");
        let mut bytes = Zeroizing::new([0; 32]);
        file.read_exact(&mut *bytes)?;
        let key = SecretKey::from_bytes(&bytes);
        let identity: Identity =
            serde_json::from_reader(private(&identity_path, false)?.take(1024))
                .ok()
                .context("invalid node identity")?;
        check_name(&identity.name)?;
        ensure!(
            identity.id == key.public(),
            "node key and identity disagree"
        );
        ensure!(
            name.is_none_or(|n| n == identity.name),
            "different local machine name"
        );
        let entries: Vec<(String, EndpointId)> =
            serde_json::from_reader(private(&peers_path, false)?.take(8192))
                .ok()
                .context("invalid peer registry")?;
        let mut store = Self {
            _lock: lock,
            dir: dir.into(),
            identity,
            peers: BTreeMap::new(),
        };
        for (name, id) in entries {
            store.check(&name, id)?;
            ensure!(store.peers.insert(name, id).is_none(), "duplicate peer");
        }
        Ok((store, key))
    }

    pub(super) fn name(&self) -> &str {
        &self.identity.name
    }

    pub(super) fn check(&self, name: &str, id: EndpointId) -> Result<()> {
        check_name(name)?;
        ensure!(
            self.identity.id != id && self.name() != name,
            "local identity conflict"
        );
        if let Some(pinned) = self.peers.get(name) {
            ensure!(*pinned == id, "peer name already pinned");
        } else {
            ensure!(self.peers.len() < MAX_PEERS, "peer limit reached");
            ensure!(
                !self.peers.values().any(|other| *other == id),
                "peer ID already pinned"
            );
        }
        Ok(())
    }

    pub(super) fn enroll(&mut self, name: String, id: EndpointId) -> Result<()> {
        self.check(&name, id)?;
        let mut next = self.peers.clone();
        next.insert(name, id);
        self.commit(next)
    }

    pub(super) fn remove(&mut self, name: &str) -> Result<EndpointId> {
        let mut next = self.peers.clone();
        let id = next.remove(name).context("unknown peer")?;
        self.commit(next)?;
        Ok(id)
    }

    fn commit(&mut self, peers: BTreeMap<String, EndpointId>) -> Result<()> {
        let bytes = serde_json::to_vec(&peers.iter().collect::<Vec<_>>())?;
        save(&self.dir, "peers", &bytes)?;
        self.peers = peers;
        Ok(())
    }
}

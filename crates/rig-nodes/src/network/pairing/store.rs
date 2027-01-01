use anyhow::{Context, Result, ensure};
use iroh::{EndpointId, SecretKey};
use rustix::{fs::OFlags, process::geteuid};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{ErrorKind, Read, Write},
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

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pin {
    pub id: EndpointId,
    pub added: String,
    pub complete: bool,
}

pub(super) struct Store {
    #[cfg(test)]
    pub fail_after_save: bool,
    fresh: Option<SecretKey>,
    _lock: File,
    dir: PathBuf,
    identity: Identity,
    pub(super) peers: BTreeMap<String, Pin>,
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
        // Never turn a missing or copied key into a new trusted identity. The
        // peers are written last, so without them nobody was ever paired.
        let absent = |path: &Path| {
            let found = path.symlink_metadata();
            matches!(found, Err(error) if error.kind() == ErrorKind::NotFound)
        };
        if absent(&peers_path) {
            let name = name.context("initialize with invite or pair")?.to_owned();
            let key = SecretKey::generate();
            let identity = Identity {
                name,
                id: key.public(),
            };
            return Ok((
                Self {
                    #[cfg(test)]
                    fail_after_save: false,
                    fresh: Some(key.clone()),
                    _lock: lock,
                    dir: dir.into(),
                    identity,
                    peers: BTreeMap::new(),
                },
                key,
            ));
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
        let entries: Vec<(String, Pin)> =
            serde_json::from_reader(private(&peers_path, false)?.take(8192))
                .ok()
                .context("invalid peer registry")?;
        let mut store = Self {
            #[cfg(test)]
            fail_after_save: false,
            fresh: None,
            _lock: lock,
            dir: dir.into(),
            identity,
            peers: BTreeMap::new(),
        };
        for (name, pin) in entries {
            store.check(&name, pin.id)?;
            ensure!(
                pin.added.len() == 10 && pin.added.bytes().all(|b| b.is_ascii_digit() || b == b'-'),
                "invalid date"
            );
            ensure!(store.peers.insert(name, pin).is_none(), "duplicate peer");
        }
        Ok((store, key))
    }

    /// Whether `dir` has an identity that was saved whole.
    pub(super) fn is_saved(dir: &Path) -> bool {
        dir.join("peers").symlink_metadata().is_ok()
    }

    /// Saves a new identity before anything relies on it.
    pub(super) fn keep(&mut self) -> Result<()> {
        match self.fresh.is_some() {
            true => self.commit(self.peers.clone()),
            false => Ok(()),
        }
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
            ensure!(pinned.id == id, "peer name already pinned");
            ensure!(!pinned.complete, "already paired");
        } else {
            ensure!(self.peers.len() < MAX_PEERS, "peer limit reached");
            ensure!(
                !self.peers.values().any(|other| other.id == id),
                "peer ID already pinned"
            );
        }
        Ok(())
    }

    pub(super) fn active(&self) -> impl Iterator<Item = EndpointId> + '_ {
        self.peers.values().filter(|p| p.complete).map(|p| p.id)
    }

    pub(super) fn enroll(&mut self, name: String, id: EndpointId, complete: bool) -> Result<()> {
        self.check(&name, id)?;
        let mut next = self.peers.clone();
        next.insert(
            name,
            Pin {
                id,
                added: time::OffsetDateTime::now_utc().date().to_string(),
                complete,
            },
        );
        self.commit(next)
    }

    pub(super) fn remove(&mut self, name: &str) -> Result<EndpointId> {
        let mut next = self.peers.clone();
        let id = next.remove(name).context("unknown peer")?;
        self.commit(next)?;
        Ok(id.id)
    }

    fn commit(&mut self, peers: BTreeMap<String, Pin>) -> Result<()> {
        let bytes = serde_json::to_vec(&peers.iter().collect::<Vec<_>>())?;
        if let Some(key) = self.fresh.take() {
            save(&self.dir, "key", &*Zeroizing::new(key.to_bytes()))?;
            save(&self.dir, "identity", &serde_json::to_vec(&self.identity)?)?;
        }
        save(&self.dir, "peers", &bytes)?;
        #[cfg(test)]
        ensure!(!self.fail_after_save, "simulated directory sync failure");
        self.peers = peers;
        Ok(())
    }
}

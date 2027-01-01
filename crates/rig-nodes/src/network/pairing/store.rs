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
use uuid::Uuid;
use zeroize::Zeroizing;

const MAX_PEERS: usize = 16;
/// The folder of the identity, beside what else the node keeps.
pub(super) const SELF: &str = "self";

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

/// Makes an identity beside `dir` and puts it there once it is whole. So `dir`
/// without one of its files was damaged later.
fn create(dir: &Path, name: &str) -> Result<()> {
    let beside = dir.with_extension("new");
    if beside.symlink_metadata().is_ok() {
        fs::remove_dir_all(&beside)?;
    }
    fs::DirBuilder::new().mode(0o700).create(&beside)?;
    let key = SecretKey::generate();
    let identity = Identity {
        name: name.to_owned(),
        id: key.public(),
    };
    save(&beside, "key", &*Zeroizing::new(key.to_bytes()))?;
    save(&beside, "identity", &serde_json::to_vec(&identity)?)?;
    save(&beside, "peers", b"[]")?;
    fs::rename(&beside, dir)?;
    File::open(dir.parent().context("no folder")?)?.sync_all()?;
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
    /// Names this pairing, and is another one when the machine is paired again.
    /// All that is granted to, sent by or asked of the machine goes by it.
    pub pairing: String,
    pub added: String,
    pub complete: bool,
}

pub(super) struct Store {
    #[cfg(test)]
    pub fail_after_save: bool,
    _lock: File,
    dir: PathBuf,
    identity: Identity,
    pub(super) peers: BTreeMap<String, Pin>,
}

impl Store {
    /// Opens the identity in `dir`. Where there is none yet it makes one called
    /// `name`, whole or not at all.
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
        let dir = &dir.join(SELF);
        if let Some(name) = name
            && matches!(dir.symlink_metadata(), Err(it) if it.kind() == ErrorKind::NotFound)
        {
            create(dir, name)?;
        }
        Self::read(dir, lock).with_context(|| {
            format!(
                "the identity of this machine in {} is damaged, and nothing was changed. Put \
                 the folder back from a backup, or move it away and pair every machine again",
                dir.display()
            )
        })
    }

    fn identity(dir: &Path) -> Result<Identity> {
        let path = dir.join("identity");
        let file = private(&path, false).with_context(|| path.display().to_string())?;
        let identity = serde_json::from_reader(file.take(1024)).ok();
        identity.with_context(|| format!("{}: invalid node identity", path.display()))
    }

    fn entries(dir: &Path) -> Result<Vec<(String, Pin)>> {
        let path = dir.join("peers");
        let file = private(&path, false).with_context(|| path.display().to_string())?;
        let entries = serde_json::from_reader(file.take(8192)).ok();
        entries.with_context(|| format!("{}: invalid peer registry", path.display()))
    }

    /// Who is let in by what is in `dir` now: this machine, and each pairing. None
    /// if there never was an identity. It needs no lock, as each file is replaced
    /// whole.
    pub(super) fn known(dir: &Path) -> Result<Option<Vec<String>>> {
        let dir = &dir.join(SELF);
        if matches!(dir.symlink_metadata(), Err(it) if it.kind() == ErrorKind::NotFound) {
            return Ok(None);
        }
        let pins = Self::entries(dir)?.into_iter().map(|(_, pin)| pin);
        let paired = pins.filter(|pin| pin.complete).map(|pin| pin.pairing);
        let own = Self::identity(dir)?.id.to_string();
        Ok(Some([own].into_iter().chain(paired).collect()))
    }

    fn read(dir: &Path, lock: File) -> Result<(Self, SecretKey)> {
        drop(private(dir, true)?);
        let key_path = dir.join("key");
        let mut file = private(&key_path, false)?;
        ensure!(file.metadata()?.len() == 32, "invalid node key");
        let mut bytes = Zeroizing::new([0; 32]);
        file.read_exact(&mut *bytes)?;
        let key = SecretKey::from_bytes(&bytes);
        let identity = Self::identity(dir)?;
        check_name(&identity.name)?;
        ensure!(
            identity.id == key.public(),
            "node key and identity disagree"
        );
        let entries = Self::entries(dir)?;
        let mut store = Self {
            #[cfg(test)]
            fail_after_save: false,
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

    pub(super) fn active(&self) -> impl Iterator<Item = &Pin> + '_ {
        self.peers.values().filter(|pin| pin.complete)
    }

    /// The pairing with the machine `id`.
    pub(super) fn with(&self, id: EndpointId) -> Option<String> {
        let pin = self.active().find(|pin| pin.id == id)?;
        Some(pin.pairing.clone())
    }

    pub(super) fn enroll(&mut self, name: String, id: EndpointId, complete: bool) -> Result<()> {
        self.check(&name, id)?;
        let mut next = self.peers.clone();
        next.insert(
            name,
            Pin {
                id,
                pairing: Uuid::new_v4().simple().to_string(),
                added: time::OffsetDateTime::now_utc().date().to_string(),
                complete,
            },
        );
        self.commit(next)
    }

    pub(super) fn remove(&mut self, name: &str) -> Result<Pin> {
        let mut next = self.peers.clone();
        let pin = next.remove(name).context("unknown peer")?;
        self.commit(next)?;
        Ok(pin)
    }

    fn commit(&mut self, peers: BTreeMap<String, Pin>) -> Result<()> {
        let bytes = serde_json::to_vec(&peers.iter().collect::<Vec<_>>())?;
        save(&self.dir, "peers", &bytes)?;
        #[cfg(test)]
        ensure!(!self.fail_after_save, "simulated directory sync failure");
        self.peers = peers;
        Ok(())
    }
}

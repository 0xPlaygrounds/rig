//! The host's persistent allow list and endpoint key.
//!
//! `allowed_peers` holds one `<z32 key> [alias]` per line; `#` starts a comment.
//! Every change rereads the file and rewrites it atomically, so the CLI and a
//! running gateway may both edit it; the gateway notices external edits by
//! polling and closes connections of peers no longer listed.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::SystemTime;

use iroh::SecretKey;

use crate::PeerKey;

#[derive(Clone, Debug)]
pub struct AccessList {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    path: PathBuf,
    state: RwLock<State>,
}

#[derive(Debug, Default)]
struct State {
    peers: HashMap<PeerKey, Option<String>>,
    stamp: Option<(SystemTime, u64)>,
}

impl AccessList {
    /// Loads the list at `path`; a missing file is an empty list.
    pub fn load(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let state = read_state(&path)?;
        Ok(Self {
            inner: Arc::new(Inner {
                path,
                state: RwLock::new(state),
            }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    pub fn is_allowed(&self, peer: &PeerKey) -> bool {
        self.read().peers.contains_key(peer)
    }

    /// Allowed peers sorted by key.
    pub fn peers(&self) -> Vec<(PeerKey, Option<String>)> {
        let mut peers: Vec<_> = self
            .read()
            .peers
            .iter()
            .map(|(k, a)| (*k, a.clone()))
            .collect();
        peers.sort_by_key(|(k, _)| k.to_string());
        peers
    }

    /// Adds or re-aliases `peer`, persisting before returning.
    pub fn allow(&self, peer: PeerKey, alias: Option<String>) -> io::Result<()> {
        let alias = match alias.map(|a| a.trim().to_owned()) {
            Some(a) if a.contains(['\n', '\r', '#']) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "alias may not contain newlines or '#'",
                ));
            }
            Some(a) if a.is_empty() => None,
            other => other,
        };
        self.update(|peers| {
            peers.insert(peer, alias);
            true
        })
        .map(|_| ())
    }

    /// Removes `peer`, persisting before returning. Returns whether it was listed.
    /// A running [`crate::Gateway`] closes the peer's live connections when it
    /// notices; [`crate::Gateway::revoke`] does so immediately.
    pub fn revoke(&self, peer: &PeerKey) -> io::Result<bool> {
        self.update(|peers| peers.remove(peer).is_some())
    }

    /// Rereads the file if its modification stamp changed. Returns whether it reloaded.
    pub fn reload_if_changed(&self) -> io::Result<bool> {
        let stamp = stamp(&self.inner.path)?;
        if self.read().stamp == stamp {
            return Ok(false);
        }
        let state = read_state(&self.inner.path)?;
        *self.write() = state;
        Ok(true)
    }

    fn update(
        &self,
        change: impl FnOnce(&mut HashMap<PeerKey, Option<String>>) -> bool,
    ) -> io::Result<bool> {
        let mut guard = self.write();
        let mut state = read_state(&self.inner.path)?;
        let changed = change(&mut state.peers);
        if changed {
            persist(&self.inner.path, &state.peers)?;
            state.stamp = stamp(&self.inner.path)?;
        }
        *guard = state;
        Ok(changed)
    }

    fn read(&self) -> RwLockReadGuard<'_, State> {
        self.inner.state.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, State> {
        self.inner.state.write().unwrap_or_else(|e| e.into_inner())
    }
}

fn stamp(path: &Path) -> io::Result<Option<(SystemTime, u64)>> {
    match fs::metadata(path) {
        Ok(m) => Ok(Some((m.modified()?, m.len()))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn read_state(path: &Path) -> io::Result<State> {
    let stamp = stamp(path)?;
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let mut peers = HashMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let mut words = line.splitn(2, char::is_whitespace);
        let Some(key) = words.next().filter(|k| !k.is_empty()) else {
            continue;
        };
        let key: PeerKey = key.parse().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}:{}: {e}", path.display(), n + 1),
            )
        })?;
        let alias = words
            .next()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(str::to_owned);
        peers.insert(key, alias);
    }
    Ok(State { peers, stamp })
}

fn persist(path: &Path, peers: &HashMap<PeerKey, Option<String>>) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        create_private_dir(dir)?;
    }
    let mut lines: Vec<String> = peers
        .iter()
        .map(|(k, a)| match a {
            Some(a) => format!("{k} {a}\n"),
            None => format!("{k}\n"),
        })
        .collect();
    lines.sort();
    let tmp = path.with_extension("tmp");
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        file.write_all(b"# rig-native-link allowed peers: <z32 key> [alias]\n")?;
        for line in &lines {
            file.write_all(line.as_bytes())?;
        }
        file.sync_all()?;
    }
    fs::rename(&tmp, path)
}

pub(crate) fn create_private_dir(dir: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
}

/// Loads a 32-byte iroh secret key.
pub fn load_secret(path: &Path) -> io::Result<SecretKey> {
    let bytes = fs::read(path)?;
    let bytes: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a 32-byte key", path.display()),
        )
    })?;
    Ok(SecretKey::from_bytes(&bytes))
}

/// Loads the key at `path`, or creates it with mode 0600 (never overwriting).
///
/// The key is written and synced to a private temporary file first, then
/// hard-linked into place, which fails if `path` exists: a concurrent creator
/// either wins or reads the winner's complete key, never a partial file.
pub fn load_or_generate_secret(path: &Path) -> io::Result<SecretKey> {
    match load_secret(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        other => return other,
    }
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    create_private_dir(dir)?;
    let key = SecretKey::generate();
    // The key's own public half makes the temporary name unique across racers.
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("key"),
        key.public().fmt_short()
    ));
    let linked = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        file.write_all(&key.to_bytes())?;
        file.sync_all()?;
        fs::hard_link(&tmp, path)
    })();
    let _ = fs::remove_file(&tmp);
    match linked {
        Ok(()) => Ok(key),
        // Lost the race: the winner's key is complete, use it.
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => load_secret(path),
        Err(e) => Err(e),
    }
}

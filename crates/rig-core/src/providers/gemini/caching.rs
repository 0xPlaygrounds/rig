//! Automatic explicit caching for long Gemini runs.
//!
//! [`Caching`](super::Caching) is a transport that wraps another. Every `generateContent`
//! and `streamGenerateContent` request passes through it with its encoded
//! body, and a shared [`CacheBook`] decides what the request reads from a
//! cache and when a new cache is worth creating:
//!
//! ```no_run
//! use rig_core::providers::gemini::{AutoCache, CacheBook, Gemini};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let gemini = Gemini::from_env()?;
//! let book = CacheBook::new(AutoCache::default());
//! let model = gemini.completion("gemini-3.8-flash").caching(&book);
//! // ... run an agent or a chat on `model` ...
//! book.close(&gemini.cached_contents()).await;
//! println!("{:?}", book.report());
//! # Ok(())
//! # }
//! ```
//!
//! An explicit cache (`cachedContents`) holds the conversation so far, and a
//! request that reads it sends only what came after. Caches cannot be
//! extended or chained, so a growing conversation needs a new cache from
//! time to time, billed again at the input price. The `Auto` policy creates
//! one once the input premium the conversation paid for tokens a cache could
//! have held covers the new cache's creation and storage, and stays inline
//! above `implicit_ceiling` tokens until Gemini's implicit caching is seen
//! failing. Only the Gemini Developer API is covered: not Interactions,
//! which has no explicit caching, Vertex AI, `rig-gemini-grpc` or
//! hosted-tool parts.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

use super::completion::{CACHED_CONTENT, SYSTEM_INSTRUCTION, TOOL_CONFIG};

/// Unix seconds.
#[cfg(not(target_family = "wasm"))]
pub type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;
/// Unix seconds (browser wasm: no `Send + Sync`, no threads).
#[cfg(target_family = "wasm")]
pub type Clock = Arc<dyn Fn() -> u64>;

/// Seconds since the Unix epoch, also on the web.
fn system_now() -> u64 {
    crate::now_ms() / 1000
}

/// The longest TTL the book gives a cache: past about 81 minutes between
/// reads, storage costs more than a cached read saves at the default prices.
const MAX_TTL_SECS: u64 = 81 * 60;

/// How long a cache delete may go unanswered. A cache whose delete runs out
/// of time stays in the book.
pub(crate) const DELETE_TIMEOUT: Duration =
    Duration::from_millis(if cfg!(test) { 500 } else { 10_000 });

/// A cache is used only with more than this many seconds left.
const EXPIRY_MARGIN_SECS: u64 = 5;

/// A conversation cache unread for this long, or three times its line's
/// longest gap if longer, belongs to a conversation that moved on.
const MIN_IDLE_SECS: u64 = 60;

/// The `Auto` policy's parameters. The price ratios default to
/// gemini-3.8-flash standard prices relative to its input price (cached read
/// $0.075 and storage $0.50 per 1M tokens per hour, against $0.75 input);
/// [`AutoCache::for_spec`] reads the cached-read ratio of another model
/// from its catalog spec. The catalog holds no storage price.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoCache {
    /// The shortest TTL a new cache gets. A cache that would come within 5
    /// seconds of expiry before its next expected call is not created.
    pub ttl: Duration,
    /// Smallest request implicit caching serves (4,096 tokens on Gemini 3).
    pub implicit_floor: u64,
    /// Above this many cacheable tokens the book sends requests inline and
    /// lets implicit caching serve them, until implicit caching is seen
    /// failing.
    pub implicit_ceiling: u64,
    /// Gemini's minimum cache size.
    pub min_tokens: u64,
    /// The fewest tokens a new cache must add over the one it replaces.
    pub min_gain: u64,
    /// Cached-read price over input price.
    pub cached_ratio: f64,
    /// Storage price per hour over input price.
    pub storage_ratio_per_hour: f64,
}

impl Default for AutoCache {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(60 * 60),
            implicit_floor: 4_096,
            implicit_ceiling: 16_000,
            min_tokens: 1_024,
            min_gain: 256,
            cached_ratio: 0.1,
            storage_ratio_per_hour: 0.5 / 0.75,
        }
    }
}

impl AutoCache {
    /// The default policy with the cached-read ratio of `spec`'s pricing,
    /// such as the spec a model carries ([`DynModel::spec`]). A spec with no
    /// usable price keeps the default ratio.
    ///
    /// [`DynModel::spec`]: crate::DynModel::spec
    pub fn for_spec(spec: &crate::catalog::ModelSpec) -> Self {
        Self::priced(spec.pricing.as_ref())
    }

    /// The default policy with the cached-read ratio of `pricing`. Without
    /// a cached-read price, with a negative one, or with no positive input
    /// price to divide by, the default ratio stays.
    fn priced(pricing: Option<&crate::catalog::Pricing>) -> Self {
        let ratio = pricing
            .and_then(|pricing| Some((pricing.cache_read?, pricing.input)))
            .filter(|(read, input)| *read >= 0.0 && *input > 0.0)
            .map(|(read, input)| read / input);
        let default = Self::default();
        Self {
            cached_ratio: ratio.unwrap_or(default.cached_ratio),
            ..default
        }
    }
}

/// One cache the book holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    /// `cachedContents/<id>`.
    pub name: String,
    /// Hex SHA-256 of the prefix the cache holds. Its first 40 characters
    /// end the cache's display name, which is how [`CacheBook::prove`]
    /// recognizes it.
    pub digest: String,
    /// How many contents the cache holds.
    pub covers: usize,
    /// Its size, as Gemini counted it when it was created.
    pub tokens: u64,
    /// Unix seconds.
    pub expires_at: u64,
    /// The model the cache belongs to.
    pub model: String,
}

impl Lease {
    /// Whether a request sent at `now` can still read the cache.
    pub(crate) fn live_at(&self, now: u64) -> bool {
        self.expires_at.saturating_sub(now) > EXPIRY_MARGIN_SECS
    }
}

/// When a cache given `ttl_secs` at `now` expires, or `None` past the last
/// second a clock can read.
pub(crate) fn deadline(now: u64, ttl_secs: u64) -> Option<u64> {
    now.checked_add(ttl_secs)
}

/// Something that happened to a cache.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CacheEvent {
    /// A cache was created.
    Created {
        /// `cachedContents/<id>`.
        name: String,
        /// Its size, as Gemini counted it.
        tokens: u64,
        /// The book's estimate of its size before creating it.
        estimated: u64,
        /// How many contents it holds.
        covers: usize,
        /// Its TTL.
        ttl_secs: u64,
        /// Unix seconds.
        at: u64,
    },
    /// The book deleted a cache it no longer needs.
    Retired {
        /// `cachedContents/<id>`.
        name: String,
        /// Unix seconds.
        at: u64,
    },
    /// A cache answered 403 when a request named it, and was forgotten.
    Lost {
        /// `cachedContents/<id>`.
        name: String,
        /// Unix seconds.
        at: u64,
    },
    /// A cache's expiry was pushed back.
    Extended {
        /// `cachedContents/<id>`.
        name: String,
        /// The new expiry, Unix seconds.
        expires_at: u64,
        /// Unix seconds.
        at: u64,
    },
    /// Gemini refused to create a cache; the request went out without it.
    CreateFailed {
        /// The HTTP status, when there was one.
        status: Option<u16>,
        /// Gemini's message.
        message: String,
        /// Unix seconds.
        at: u64,
    },
}

/// One cache the book created.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreatedCache {
    /// `cachedContents/<id>`.
    pub name: String,
    /// Its size.
    pub tokens: u64,
    /// Unix seconds.
    pub at: u64,
}

/// What the book's caches did and cost, for pricing a run. Creation is
/// billed like input (`tokens` × input price); storage is `token_hours` ×
/// the storage price.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CacheReport {
    /// Every cache created, in order.
    pub created: Vec<CreatedCache>,
    /// How many requests read each cache, by name.
    pub reads: BTreeMap<String, u64>,
    /// Caches the book deleted because a roll replaced them, their
    /// conversation moved on, or [`CacheBook::close`] ran.
    pub retired: Vec<String>,
    /// Caches that answered 403 and were forgotten.
    pub lost: Vec<String>,
    /// Σ tokens × hours each cache lived, until it was deleted, lost or
    /// expired, or until now for a live one.
    pub token_hours: f64,
    /// The caches requests read.
    pub live: Vec<Lease>,
}

#[derive(Clone, Debug, Default)]
struct Line {
    /// Premium tokens: cacheable input paid at full price, weighted by
    /// `1 - cached_ratio`, since the line last rolled.
    premium: f64,
    /// EWMA of implicit coverage on inline calls big enough for it.
    implicit: Option<f64>,
    rolled_at: u64,
    last_call: Option<u64>,
    longest_gap: u64,
    /// Coverable size at the last refused creation: no retry until the line
    /// grows past it.
    failed_at: Option<u64>,
}

#[derive(Clone, Debug)]
struct Life {
    tokens: u64,
    created: u64,
    expires_at: u64,
    ended: Option<u64>,
    last_read: u64,
    /// Requests that read it, the one that created it among them.
    reads: u64,
    line_gap: u64,
}

/// The calls seen on one prefix.
#[derive(Default)]
struct Lineage {
    /// The conversations on it, by their first content.
    firsts: HashSet<String>,
    /// When the current run of calls began: the calls one cache made then
    /// would have served.
    run_start: Option<u64>,
    /// The calls in the run after its first, which that cache would have
    /// read.
    run_reads: u64,
    /// The reads a run must show before an unproven cache is created. It
    /// doubles with each cache that expired with no reader but its creator.
    owed: u64,
}

#[derive(Default)]
pub(crate) struct Book {
    pub(crate) leases: HashMap<String, Lease>,
    lives: BTreeMap<String, Life>,
    lineages: HashMap<String, Lineage>,
    /// Caches a replacement took the digest of, by name. They may still be
    /// alive on the server, so they stay the book's until they are deleted.
    displaced: HashMap<String, Lease>,
    /// How many times [`CacheBook::close`] ran, so that a create it did not
    /// see knows to delete its cache.
    pub(crate) closes: u64,
    lines: HashMap<String, Line>,
    events: Vec<CacheEvent>,
    report: CacheReport,
    /// Gemini's tokens over this book's estimate, learned from each cache it
    /// creates.
    calibration: Option<f64>,
}

/// The shared, content-addressed record of the caches a set of models
/// reads. Clone it into every model that should share caches: sub-agents on
/// one prefix, a resumed run and its successor.
///
/// The book never sends a cache it knows has expired. A new cache's TTL is at
/// least twice the longest gap seen between calls, never less than
/// [`AutoCache::ttl`] and never more than 81 minutes, and a cache read close
/// to expiry is extended. An expired shared-prefix cache that only its
/// creator read is replaced after a run of calls one cache could have
/// served, twice as long each time. A cache that answers 403 is forgotten and the
/// request is sent again inline, once. A replaced cache stays in
/// [`Self::leases`] until the roll deletes it, a conversation cache nobody
/// has read for a while is deleted, and [`Self::close`] deletes everything
/// still live. To resume, store [`Self::leases`] with the checkpoint, then
/// call [`Self::restore`] and [`Self::prove`] on a new book.
#[derive(Clone)]
pub struct CacheBook {
    inner: Arc<Mutex<Book>>,
    /// Serializes cache creation, so a prefix is created once.
    pub(crate) create: Arc<futures::lock::Mutex<()>>,
    policy: AutoCache,
    clock: Clock,
    pub(crate) display_prefix: Arc<str>,
}

impl std::fmt::Debug for CacheBook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheBook")
            .field("policy", &self.policy)
            .field("display_prefix", &self.display_prefix)
            .finish_non_exhaustive()
    }
}

impl CacheBook {
    /// A book with `policy`, on the system clock.
    pub fn new(policy: AutoCache) -> Self {
        Self {
            inner: Arc::default(),
            create: Arc::default(),
            policy,
            clock: Arc::new(system_now),
            display_prefix: Arc::from("rig-cache-"),
        }
    }

    /// The same book reading time from `clock` (Unix seconds).
    pub fn with_clock(
        mut self,
        clock: impl Fn() -> u64
        + crate::wasm_compat::WasmCompatSend
        + crate::wasm_compat::WasmCompatSync
        + 'static,
    ) -> Self {
        self.clock = Arc::new(clock);
        self
    }

    /// The same book naming its caches `<prefix><digest>`, so they can be
    /// listed and swept. Defaults to `rig-cache-`.
    pub fn with_display_prefix(mut self, prefix: &str) -> Self {
        self.display_prefix = Arc::from(prefix);
        self
    }

    /// The book's policy.
    pub fn policy(&self) -> AutoCache {
        self.policy
    }

    pub(crate) fn book(&self) -> std::sync::MutexGuard<'_, Book> {
        crate::lock(&self.inner)
    }

    pub(crate) fn now(&self) -> u64 {
        (self.clock)()
    }

    /// Everything that happened to the book's caches, in order.
    pub fn events(&self) -> Vec<CacheEvent> {
        self.book().events.clone()
    }

    /// Every cache the book has not seen deleted, for a checkpoint: those it
    /// reads and those a replacement displaced.
    pub fn leases(&self) -> Vec<Lease> {
        let book = self.book();
        let held = book.leases.values().chain(book.displaced.values());
        let mut leases: Vec<Lease> = held.cloned().collect();
        leases.sort_by(|a, b| a.name.cmp(&b.name));
        leases
    }

    /// Put checkpointed leases back. Call [`Self::prove`] next. A lease
    /// whose name is not `cachedContents/<id>` is reported lost, since the
    /// requests that delete or extend it would put its name in their path.
    pub fn restore(&self, leases: Vec<Lease>) {
        let now = self.now();
        let mut book = self.book();
        let mut bad = Vec::new();
        for lease in leases {
            if !lease
                .name
                .strip_prefix("cachedContents/")
                .is_some_and(super::cached_content::is_resource_id)
            {
                bad.push(lease);
                continue;
            }
            book.lives.entry(lease.name.clone()).or_insert(Life {
                tokens: lease.tokens,
                created: now,
                expires_at: lease.expires_at,
                ended: None,
                last_read: now,
                // Whoever created it read it once.
                reads: 1,
                line_gap: 0,
            });
            book.hold(lease);
        }
        drop(book);
        for lease in &bad {
            self.lost(lease);
        }
    }

    /// What the caches did and cost so far.
    pub fn report(&self) -> CacheReport {
        let now = self.now();
        let book = self.book();
        let mut report = book.report.clone();
        report.token_hours = book
            .lives
            .values()
            .map(|life| {
                let end = life.ended.unwrap_or(now).min(life.expires_at);
                life.tokens as f64 * end.saturating_sub(life.created) as f64 / 3600.0
            })
            .sum();
        report.live = book.leases.values().cloned().collect();
        report.live.sort_by(|a, b| a.name.cmp(&b.name));
        report
    }

    pub(crate) fn retired(&self, lease: &Lease) {
        let now = self.now();
        let mut book = self.book();
        book.forget(lease, now);
        book.events.push(CacheEvent::Retired {
            name: lease.name.clone(),
            at: now,
        });
        book.report.retired.push(lease.name.clone());
        tracing::info!(target: "gemini.cache.retired", name = %lease.name);
    }

    pub(crate) fn lost(&self, lease: &Lease) {
        let now = self.now();
        let mut book = self.book();
        book.forget(lease, now);
        book.events.push(CacheEvent::Lost {
            name: lease.name.clone(),
            at: now,
        });
        book.report.lost.push(lease.name.clone());
        tracing::info!(target: "gemini.cache.lost", name = %lease.name);
    }
}

impl Book {
    /// Whether `lease` is the cache requests on its digest read.
    fn holds(&self, lease: &Lease) -> bool {
        self.leases
            .get(&lease.digest)
            .is_some_and(|held| held.name == lease.name)
    }

    /// Whether `lease` is not yet deleted, as far as the book knows.
    fn owns(&self, lease: &Lease) -> bool {
        self.holds(lease) || self.displaced.contains_key(&lease.name)
    }

    /// Take `lease` in. The later expiry holds its digest, so a restore needs
    /// no order, and the other cache is displaced, never dropped.
    fn hold(&mut self, lease: Lease) {
        let (held, other) = match self.leases.remove(&lease.digest) {
            Some(old) if old.expires_at > lease.expires_at => (old, Some(lease)),
            old => (lease, old),
        };
        // A cache a restore brings back to its digest is displaced no longer.
        self.displaced.remove(&held.name);
        if let Some(other) = other.filter(|other| other.name != held.name) {
            self.displaced.insert(other.name.clone(), other);
        }
        self.leases.insert(held.digest.clone(), held);
    }

    /// Stop holding `lease`, now it is gone, and end its life. A live cache
    /// displaced from its digest takes over.
    fn forget(&mut self, lease: &Lease, now: u64) {
        self.displaced.remove(&lease.name);
        if self.holds(lease) {
            self.leases.remove(&lease.digest);
            let next = self
                .displaced
                .values()
                .filter(|other| other.digest == lease.digest && other.live_at(now))
                .max_by_key(|other| other.expires_at)
                .map(|other| other.name.clone());
            if let Some(next) = next.and_then(|name| self.displaced.remove(&name)) {
                self.hold(next);
            }
        }
        if let Some(life) = self.lives.get_mut(&lease.name)
            && life.ended.is_none()
        {
            life.ended = Some(now);
        }
    }
}

pub(crate) fn short_digest(digest: &str) -> &str {
    digest.get(..40).unwrap_or(digest)
}

// ---------------------------------------------------------------------------
// Request bodies: parsing, digests, stripping and cache bodies.

/// The prefix fields, each by its spellings: the camelCase one, which a
/// cache is created with, first.
const PREFIX_KEYS: [&[&str]; 3] = [&SYSTEM_INSTRUCTION, &["tools"], &TOOL_CONFIG];

/// A `generateContent` body, its contents kept as their exact bytes.
pub(crate) struct Parsed {
    /// Every other top-level field, in order, as exact bytes.
    pub(crate) rest: Vec<(String, Box<RawValue>)>,
    /// `systemInstruction`, `tools` and `toolConfig`, when present and not
    /// null, in either spelling.
    pub(crate) prefix: [Option<Box<RawValue>>; 3],
    pub(crate) contents: Vec<Box<RawValue>>,
    pub(crate) has_cached_content: bool,
}

/// Read a `generateContent` body. `None` is a body automatic caching leaves
/// as it is: one that is no JSON object of the expected shape, or one that
/// sets a prefix field in both of its spellings, which only the provider
/// can choose between.
pub(crate) fn parse(bytes: &[u8]) -> Option<Parsed> {
    use serde::de::{Deserializer, MapAccess, Visitor};

    struct BodyVisitor;

    impl<'de> Visitor<'de> for BodyVisitor {
        type Value = Option<Parsed>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a generateContent JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut rest_idx: HashMap<String, usize> = HashMap::new();
            let mut rest: Vec<(String, Box<RawValue>)> = Vec::new();
            let mut prefix: [Option<Box<RawValue>>; 3] = [None, None, None];
            let mut prefix_key: [Option<String>; 3] = [None, None, None];
            let mut contents: Vec<Box<RawValue>> = Vec::new();
            let mut has_cached_content = false;
            let mut invalid = false;

            while let Some(key) = map.next_key::<String>()? {
                if key == "contents" {
                    let parsed_contents: Vec<Box<RawValue>> = map.next_value()?;
                    contents = parsed_contents;
                } else if let Some(slot) = PREFIX_KEYS
                    .iter()
                    .position(|spellings| spellings.contains(&key.as_str()))
                {
                    let value: Box<RawValue> = map.next_value()?;
                    if value.get() != "null" {
                        if let Some(prev_key) = prefix_key.get(slot).and_then(Option::as_deref) {
                            if prev_key != key.as_str() {
                                invalid = true;
                            }
                        } else if let Some(slot_key) = prefix_key.get_mut(slot) {
                            *slot_key = Some(key);
                        }
                        if let Some(field) = prefix.get_mut(slot) {
                            *field = Some(value);
                        }
                    } else if prefix_key
                        .get(slot)
                        .and_then(Option::as_deref)
                        .is_some_and(|prev| prev == key.as_str())
                    {
                        if let Some(field) = prefix.get_mut(slot) {
                            *field = None;
                        }
                        if let Some(slot_key) = prefix_key.get_mut(slot) {
                            *slot_key = None;
                        }
                    }
                } else {
                    let value: Box<RawValue> = map.next_value()?;
                    if let Some(&at) = rest_idx.get(key.as_str()) {
                        if let Some((_, existing)) = rest.get_mut(at) {
                            *existing = value;
                        }
                    } else {
                        let at = rest.len();
                        rest_idx.insert(key.clone(), at);
                        rest.push((key, value));
                    }
                }
            }
            if invalid {
                return Ok(None);
            }
            for (key, value) in &rest {
                if CACHED_CONTENT.contains(&key.as_str()) && value.get() != "null" {
                    has_cached_content = true;
                }
            }
            Ok(Some(Parsed {
                rest,
                prefix,
                contents,
                has_cached_content,
            }))
        }
    }

    let mut de = serde_json::Deserializer::from_slice(bytes);
    let parsed = de.deserialize_map(BodyVisitor).ok()??;
    de.end().ok()?;
    Some(parsed)
}

fn hex_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(hi) = out.get_mut(i * 2) {
            *hi = *LUT.get(usize::from(b >> 4)).unwrap_or(&b'0');
        }
        if let Some(lo) = out.get_mut(i * 2 + 1) {
            *lo = *LUT.get(usize::from(b & 0x0f)).unwrap_or(&b'0');
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// What the book reads off a body, before it takes its lock.
pub(crate) struct Digested {
    /// `d[k]`: the digest of the model, the prefix and `contents[..k]`.
    pub(crate) d: Vec<String>,
    /// The token estimate of the prefix.
    pub(crate) prefix: u64,
    /// The token estimate of each content.
    pub(crate) contents: Vec<u64>,
}

pub(crate) fn digests(model: &str, parsed: &Parsed) -> Digested {
    let mut hasher = Sha256::new();
    hasher.update(model.as_bytes());
    let mut prefix = 0;
    for field in &parsed.prefix {
        hasher.update([0u8]);
        if let Some(raw) = field {
            prefix += digest(&mut hasher, raw.get());
        }
    }
    let mut state: [u8; 32] = hasher.finalize().into();
    let mut d = Vec::with_capacity(parsed.contents.len() + 1);
    d.push(hex_32(&state));
    let mut contents = Vec::with_capacity(parsed.contents.len());
    for content in &parsed.contents {
        let mut hasher = Sha256::new();
        hasher.update(state);
        contents.push(digest(&mut hasher, content.get()));
        state = hasher.finalize().into();
        d.push(hex_32(&state));
    }
    Digested {
        d,
        prefix,
        contents,
    }
}

/// `io::Write` sink that feeds bytes straight into a [`Sha256`] hasher while
/// counting how many bytes were written.
struct HashCounter<'a> {
    hasher: &'a mut Sha256,
    len: usize,
}

impl std::io::Write for HashCounter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.hasher.update(buf);
        self.len += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Write `value` in canonical sorted-key compact JSON directly into `hasher`
/// and return the compact JSON byte length of `value` with all
/// `"thoughtSignature"` object entries removed.
fn hash_canonical_and_count_scrubbed(hasher: &mut Sha256, value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Object(map) => {
            hasher.update(b"{");
            let mut scrubbed_len = 2usize; // `{` + `}`
            let mut scrubbed_entries = 0usize;
            if map.len() <= 8 {
                let mut stack: [(&str, &serde_json::Value); 8] =
                    [("", &serde_json::Value::Null); 8];
                let mut count = 0usize;
                for (k, v) in map {
                    if let Some(slot) = stack.get_mut(count) {
                        *slot = (k.as_str(), v);
                        count += 1;
                    }
                }
                if let Some(entries) = stack.get_mut(..count) {
                    if count > 1 {
                        entries.sort_unstable_by_key(|(a, _)| *a);
                    }
                    for (idx, (key, val)) in entries.iter().enumerate() {
                        if idx > 0 {
                            hasher.update(b",");
                        }
                        let mut kc = HashCounter { hasher, len: 0 };
                        let _ = serde_json::to_writer(&mut kc, key);
                        let key_len = kc.len;
                        hasher.update(b":");
                        let val_scrubbed_len = hash_canonical_and_count_scrubbed(hasher, val);
                        if *key != "thoughtSignature" {
                            if scrubbed_entries > 0 {
                                scrubbed_len += 1;
                            }
                            scrubbed_len += key_len + 1 + val_scrubbed_len;
                            scrubbed_entries += 1;
                        }
                    }
                }
            } else {
                let mut entries: Vec<(&str, &serde_json::Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(a, _)| *a);
                for (idx, (key, val)) in entries.iter().enumerate() {
                    if idx > 0 {
                        hasher.update(b",");
                    }
                    let mut kc = HashCounter { hasher, len: 0 };
                    let _ = serde_json::to_writer(&mut kc, key);
                    let key_len = kc.len;
                    hasher.update(b":");
                    let val_scrubbed_len = hash_canonical_and_count_scrubbed(hasher, val);
                    if *key != "thoughtSignature" {
                        if scrubbed_entries > 0 {
                            scrubbed_len += 1; // `,`
                        }
                        scrubbed_len += key_len + 1 + val_scrubbed_len;
                        scrubbed_entries += 1;
                    }
                }
            }
            hasher.update(b"}");
            scrubbed_len
        }
        serde_json::Value::Array(items) => {
            hasher.update(b"[");
            let mut scrubbed_len = 2usize; // `[` + `]`
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    hasher.update(b",");
                    scrubbed_len += 1;
                }
                scrubbed_len += hash_canonical_and_count_scrubbed(hasher, item);
            }
            hasher.update(b"]");
            scrubbed_len
        }
        serde_json::Value::Null => {
            hasher.update(b"null");
            4
        }
        serde_json::Value::Bool(true) => {
            hasher.update(b"true");
            4
        }
        serde_json::Value::Bool(false) => {
            hasher.update(b"false");
            5
        }
        serde_json::Value::Number(num) => {
            let mut hc = HashCounter { hasher, len: 0 };
            let _ = serde_json::to_writer(&mut hc, num);
            hc.len
        }
        serde_json::Value::String(text) => {
            let mut hc = HashCounter { hasher, len: 0 };
            let _ = serde_json::to_writer(&mut hc, text);
            hc.len
        }
    }
}

/// Hash `fragment` with its keys sorted (a history replays a provider part
/// with the key order it arrived in, which a recording does not keep, so
/// the digests read the content, not its spelling), and return a rough
/// token count of it: its bytes over four, without thought signatures,
/// which Gemini expands into restored thoughts that no explicit cache holds.
fn digest(hasher: &mut Sha256, fragment: &str) -> u64 {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(fragment) else {
        hasher.update(fragment.as_bytes());
        return (fragment.len() / 4) as u64;
    };
    let scrubbed_len = hash_canonical_and_count_scrubbed(hasher, &value);
    (scrubbed_len / 4) as u64
}

/// Whether a content is the user's text: a new user turn, not a tool result.
pub(crate) fn is_user_text(raw: &RawValue) -> bool {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

    struct PartFlags {
        has_text: bool,
        has_function_response: bool,
    }

    struct PartVisitor;
    impl<'de> Visitor<'de> for PartVisitor {
        type Value = PartFlags;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a Gemini part object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut flags = PartFlags {
                has_text: false,
                has_function_response: false,
            };
            while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                let _ = map.next_value::<IgnoredAny>()?;
                if key == "text" {
                    flags.has_text = true;
                } else if key == "functionResponse" {
                    flags.has_function_response = true;
                }
            }
            Ok(flags)
        }
    }

    impl<'de> Deserialize<'de> for PartFlags {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_map(PartVisitor)
        }
    }

    struct PartsFlags {
        has_text: bool,
        has_function_response: bool,
    }

    struct PartsVisitor;
    impl<'de> Visitor<'de> for PartsVisitor {
        type Value = PartsFlags;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a list of Gemini parts")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut flags = PartsFlags {
                has_text: false,
                has_function_response: false,
            };
            while let Some(part) = seq.next_element::<PartFlags>()? {
                flags.has_text |= part.has_text;
                flags.has_function_response |= part.has_function_response;
            }
            Ok(flags)
        }
    }

    impl<'de> Deserialize<'de> for PartsFlags {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_seq(PartsVisitor)
        }
    }

    #[derive(Deserialize)]
    struct Content<'a> {
        #[serde(borrow)]
        role: Option<Cow<'a, str>>,
        #[serde(default)]
        parts: Option<PartsFlags>,
    }

    serde_json::from_str::<Content<'_>>(raw.get()).is_ok_and(|content| {
        content.role.as_deref() == Some("user")
            && content
                .parts
                .is_some_and(|parts| parts.has_text && !parts.has_function_response)
    })
}

/// The body that reads `lease` instead of what it holds.
pub(crate) fn stripped(parsed: &Parsed, lease: &Lease) -> Option<Vec<u8>> {
    let name = serde_json::value::to_raw_value(&lease.name).ok()?;
    let contents = serde_json::value::to_raw_value(&parsed.contents.get(lease.covers..)?).ok()?;
    let mut out: IndexMap<&str, &RawValue> = IndexMap::new();
    out.insert("cachedContent", &name);
    out.insert("contents", &contents);
    out.extend(
        parsed
            .rest
            .iter()
            .filter(|(key, _)| !CACHED_CONTENT.contains(&key.as_str()))
            .map(|(key, value)| (key.as_str(), &**value)),
    );
    serde_json::to_vec(&out).ok()
}

/// The `cachedContents` create body for the first `covers` contents, from
/// the request's own bytes.
pub(crate) fn cache_body(
    model: &str,
    parsed: &Parsed,
    covers: usize,
    display_name: &str,
    ttl_secs: u64,
) -> Option<Vec<u8>> {
    let mut bytes = b"{".to_vec();
    let mut field = |key: &str, value: &str| {
        if bytes.len() > 1 {
            bytes.push(b',');
        }
        bytes.extend(format!("\"{key}\":").as_bytes());
        bytes.extend(value.as_bytes());
    };
    field(
        "model",
        &serde_json::to_string(&format!("models/{model}")).ok()?,
    );
    field("displayName", &serde_json::to_string(display_name).ok()?);
    field("ttl", &format!("\"{ttl_secs}s\""));
    for (spellings, value) in PREFIX_KEYS.iter().zip(&parsed.prefix) {
        if let (Some(key), Some(value)) = (spellings.first(), value) {
            field(key, value.get());
        }
    }
    if covers > 0 {
        let contents = serde_json::value::to_raw_value(&parsed.contents.get(..covers)?).ok()?;
        field("contents", contents.get());
    }
    bytes.push(b'}');
    Some(bytes)
}

// ---------------------------------------------------------------------------
// The plan.

/// What one request reads, creates, retires and extends.
pub(crate) struct Plan {
    pub(crate) read: Option<Lease>,
    pub(crate) create: Option<Create>,
    pub(crate) retire: Vec<Lease>,
    pub(crate) extend: Option<(Lease, u64)>,
    pub(crate) line: String,
    pub(crate) coverable: u64,
    pub(crate) closes: u64,
}

pub(crate) struct Create {
    pub(crate) covers: usize,
    pub(crate) digest: String,
    pub(crate) ttl_secs: u64,
    /// Uncalibrated bytes/4 estimate of what the cache holds.
    estimate: u64,
    /// The calibrated estimate the plan used.
    expected: u64,
    pub(crate) replaces: Option<Lease>,
}

impl CacheBook {
    pub(crate) fn plan(&self, model: &str, digested: &Digested, roll_allowed: bool) -> Plan {
        let p = self.policy;
        let now = self.now();
        let n = digested.contents.len();
        // `d` holds one digest per content boundary, `0..=n`.
        let at = |k: usize| digested.d.get(k).map_or("", String::as_str);
        let (prefix_estimate, content_estimates) = (digested.prefix, &digested.contents);
        let mut guard = self.book();
        let book = &mut *guard;
        let calibration = book.calibration.unwrap_or(1.0);

        // Who shares this prefix: a second conversation on it (sub-agents,
        // concurrent users, or the conversation a compaction started).
        let lineage = book.lineages.entry(at(0).to_owned()).or_default();
        if n >= 1 {
            lineage.firsts.insert(at(1).to_owned());
        }
        let shared = lineage.firsts.len() >= 2;

        // Retire conversation caches nobody reads any more.
        let idle: Vec<Lease> = book
            .leases
            .values()
            .filter(|lease| lease.covers > 0 && lease.model == model)
            .filter(|lease| {
                book.lives.get(&lease.name).is_some_and(|life| {
                    now.saturating_sub(life.last_read)
                        > MIN_IDLE_SECS.max(life.line_gap.saturating_mul(3))
                })
            })
            .cloned()
            .collect();

        // The longest live cache this request starts with that is not being
        // retired; never the newest content.
        let read = (0..n.max(1)).rev().find_map(|k| {
            book.leases
                .get(at(k))
                .filter(|lease| lease.model == model)
                .filter(|lease| lease.live_at(now))
                .filter(|lease| !idle.iter().any(|gone| gone.name == lease.name))
                .cloned()
        });
        let covered = read.as_ref().map_or(0, |lease| lease.covers);
        let tail: u64 = content_estimates
            .get(covered..n.saturating_sub(1).max(covered))
            .unwrap_or_default()
            .iter()
            .sum();
        let coverable = match &read {
            Some(lease) => lease
                .tokens
                .saturating_add((tail as f64 * calibration) as u64),
            None => ((prefix_estimate + tail) as f64 * calibration) as u64,
        };

        // The conversation's line: its cache, or its first content when inline.
        let line_key = read
            .as_ref()
            .filter(|lease| lease.covers > 0)
            .map_or_else(|| at(1.min(n)).to_owned(), |lease| lease.digest.clone());
        let held_prefix = book.leases.get(at(0));
        let prefix_leased = held_prefix.is_some_and(|lease| lease.live_at(now));
        let prefix_proven = held_prefix
            .and_then(|lease| book.lives.get(&lease.name))
            .is_some_and(|life| life.reads > 1);
        let prefix_unread = held_prefix.is_some() && !prefix_proven;
        let line = book.lines.entry(line_key.clone()).or_insert_with(|| Line {
            rolled_at: now,
            ..Line::default()
        });
        if let Some(last) = line.last_call {
            line.longest_gap = line.longest_gap.max(now.saturating_sub(last));
        }
        line.last_call = Some(now);
        let longest_gap = line.longest_gap;
        let ttl_secs = p
            .ttl
            .as_secs()
            .max(longest_gap.saturating_mul(2).min(MAX_TTL_SECS))
            .max(1);

        // A proven cache earns its replacement. Without one, a cache must look
        // likely to be read: this run of calls has to have shown enough reads.
        let lineage = book.lineages.entry(at(0).to_owned()).or_default();
        let in_run =
            |start: &u64| ttl_secs.saturating_sub(EXPIRY_MARGIN_SECS) > now.saturating_sub(*start);
        if lineage.run_start.as_ref().is_some_and(in_run) {
            lineage.run_reads += 1;
        } else {
            lineage.run_start = Some(now);
            lineage.run_reads = 0;
        }
        if prefix_proven {
            lineage.owed = 0;
        }
        let owed = lineage
            .owed
            .max(1)
            .saturating_mul(1 + u64::from(prefix_unread));

        let mut plan = Plan {
            read: read.clone(),
            create: None,
            retire: idle,
            extend: None,
            line: line_key,
            coverable,
            closes: book.closes,
        };

        // Past the ceiling, implicit caching serves: go inline until it fails.
        let implicit_serving = line.implicit.is_none_or(|ratio| ratio >= 0.5);
        if coverable >= p.implicit_ceiling && implicit_serving {
            plan.read = None;
            return plan;
        }

        // Create only what lives to the line's next call, or every call would
        // create one. A gap past what the longest TTL spans is an idle spell,
        // which must not stop a later cache. Nor is one asked for, or extended,
        // whose expiry no clock can read.
        let next_call = longest_gap.min(MAX_TTL_SECS / 2);
        let expires = deadline(now, ttl_secs).is_some();
        let may_create = expires
            && ttl_secs > next_call + EXPIRY_MARGIN_SECS
            && !line
                .failed_at
                .is_some_and(|at| coverable < at.saturating_add(p.min_gain));
        if read.is_none()
            && shared
            && !prefix_leased
            && (prefix_estimate as f64 * calibration) as u64 >= p.min_tokens
            && may_create
            && (prefix_proven || lineage.run_reads >= owed)
        {
            lineage.owed = owed;
            plan.create = Some(Create {
                covers: 0,
                digest: at(0).to_owned(),
                ttl_secs,
                estimate: prefix_estimate,
                expected: (prefix_estimate as f64 * calibration) as u64,
                replaces: None,
            });
        } else if n >= 2 && roll_allowed && may_create {
            let cached = read.as_ref().map_or(0, |lease| lease.tokens);
            let gain = coverable.saturating_sub(cached);
            let held_hours = now.saturating_sub(line.rolled_at).max(60) as f64 / 3600.0;
            let cost = coverable as f64 * (1.0 + p.storage_ratio_per_hour * held_hours);
            if gain >= p.min_gain && coverable >= p.min_tokens && line.premium >= cost {
                plan.create = Some(Create {
                    covers: n - 1,
                    digest: at(n - 1).to_owned(),
                    ttl_secs,
                    estimate: prefix_estimate
                        + content_estimates
                            .get(..n - 1)
                            .unwrap_or_default()
                            .iter()
                            .sum::<u64>(),
                    expected: coverable,
                    replaces: read.clone().filter(|lease| lease.covers > 0),
                });
            }
        }

        // Extend a cache that would expire before its line's next call.
        if plan.create.is_none()
            && expires
            && let Some(lease) = &read
            && longest_gap > 0
            && lease.expires_at.saturating_sub(now) < longest_gap.saturating_mul(3) / 2
        {
            plan.extend = Some((lease.clone(), ttl_secs));
        }
        plan
    }

    /// Account for one reply's usage on `line`.
    pub(crate) fn observe(&self, line: &str, read: Option<&str>, coverable: u64, cached: u64) {
        let p = self.policy;
        let mut book = self.book();
        if let Some(name) = read {
            *book.report.reads.entry(name.to_owned()).or_default() += 1;
        }
        let entry = book.lines.entry(line.to_owned()).or_default();
        let mut missed = coverable.saturating_sub(cached) as f64;
        if read.is_none() && coverable >= p.implicit_floor {
            let ratio = cached as f64 / coverable.max(1) as f64;
            let implicit = entry
                .implicit
                .map_or(ratio, |ewma| 0.5 * ewma + 0.5 * ratio);
            entry.implicit = Some(implicit);
            if implicit >= 0.5 {
                missed = 0.0;
            }
        }
        entry.premium += missed * (1.0 - p.cached_ratio);
    }

    pub(crate) fn created(
        &self,
        from_line: &str,
        create: &Create,
        name: String,
        tokens: u64,
        model: &str,
    ) -> Lease {
        let now = self.now();
        let lease = Lease {
            name: name.clone(),
            digest: create.digest.clone(),
            covers: create.covers,
            tokens,
            expires_at: deadline(now, create.ttl_secs).unwrap_or(u64::MAX),
            model: model.to_owned(),
        };
        let mut book = self.book();
        if create.estimate > 0 && tokens > 0 {
            let ratio = tokens as f64 / create.estimate as f64;
            book.calibration = Some(book.calibration.map_or(ratio, |c| 0.5 * c + 0.5 * ratio));
        }
        let previous = book.lines.get(from_line).cloned().unwrap_or_default();
        if create.covers > 0 {
            book.lines.insert(
                lease.digest.clone(),
                Line {
                    premium: 0.0,
                    implicit: previous.implicit,
                    rolled_at: now,
                    last_call: previous.last_call,
                    longest_gap: previous.longest_gap,
                    failed_at: None,
                },
            );
        }
        book.lives.insert(
            name.clone(),
            Life {
                tokens,
                created: now,
                expires_at: lease.expires_at,
                ended: None,
                last_read: now,
                reads: 0,
                line_gap: previous.longest_gap,
            },
        );
        book.events.push(CacheEvent::Created {
            name: name.clone(),
            tokens,
            estimated: create.expected,
            covers: create.covers,
            ttl_secs: create.ttl_secs,
            at: now,
        });
        book.report.created.push(CreatedCache {
            name,
            tokens,
            at: now,
        });
        book.hold(lease.clone());
        tracing::info!(target: "gemini.cache.created", name = %lease.name, tokens, covers = create.covers);
        lease
    }

    pub(crate) fn create_failed(
        &self,
        line: &str,
        coverable: u64,
        status: Option<u16>,
        message: String,
    ) {
        let now = self.now();
        let mut book = self.book();
        if let Some(entry) = book.lines.get_mut(line) {
            entry.failed_at = Some(coverable);
        }
        book.events.push(CacheEvent::CreateFailed {
            status,
            message,
            at: now,
        });
    }

    /// Whether the book still owns `lease`.
    pub(crate) fn owns(&self, lease: &Lease) -> bool {
        self.book().owns(lease)
    }

    /// Record a successful extend. Returns whether the book still owns the
    /// cache; if not, the extend kept a retired cache alive.
    pub(crate) fn extended(&self, lease: &Lease, ttl_secs: u64) -> bool {
        let now = self.now();
        let expires_at = deadline(now, ttl_secs).unwrap_or(u64::MAX);
        let mut guard = self.book();
        let book = &mut *guard;
        let owned = book.owns(lease);
        let held = book.leases.get_mut(&lease.digest);
        let held = held.filter(|held| held.name == lease.name);
        if let Some(owned) = held.or(book.displaced.get_mut(&lease.name)) {
            owned.expires_at = expires_at;
        }
        if let Some(life) = book.lives.get_mut(&lease.name) {
            life.expires_at = expires_at;
        }
        book.events.push(CacheEvent::Extended {
            name: lease.name.clone(),
            expires_at,
            at: now,
        });
        tracing::info!(target: "gemini.cache.extended", name = %lease.name, expires_at);
        owned
    }

    pub(crate) fn touched(&self, lease: &Lease) {
        let now = self.now();
        let mut book = self.book();
        let gap = book
            .lines
            .get(&lease.digest)
            .map_or(0, |line| line.longest_gap);
        if let Some(life) = book.lives.get_mut(&lease.name) {
            life.last_read = now;
            life.reads += 1;
            life.line_gap = life.line_gap.max(gap);
        }
    }
}

#[cfg(test)]
mod tests;

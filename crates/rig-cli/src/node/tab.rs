//! The page in a tab of the person's own browser, served to this machine alone.
//!
//! A tab gets a key of its own for a one-time code, which `rig node open` puts
//! in a private file. Each time it comes back, both sides prove that they have
//! the key, for this address and for two random words, before anything else is
//! said. Another program can hold the address while Rig is down. A tab that is
//! loaded anew then runs that program's code, which can read the key: `rig node
//! open` ends it and makes another.
//!
//! An agent can edit the page. What is tried before a change catches accidents,
//! and not a page that means harm: one that is in use can send messages to every
//! agent as the person.

use std::collections::{BTreeMap, VecDeque};
use std::fs::DirBuilder;
use std::net::{Ipv4Addr, TcpListener};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::future::{BoxFuture, FutureExt, Shared};
use futures::stream;
use hmac::{Hmac, KeyInit, Mac};
use rig_harness_protocol::fs::{self, replace};
use rig_nodes::{Action, Desk, Lost, Op, Page, PairedNode, Reject, Reply, Tell, Unsent};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::runtime::Handle;
use tokio::sync::{Notify, mpsc};

mod desktop;
mod notify;
use super::daemon::Desk as Router;

/// How long the code of `rig node open` can be used.
const CODE: Duration = Duration::from_secs(60);
/// How long a tab has to prove itself.
const CHALLENGE: Duration = Duration::from_secs(10);
/// How often the agents are asked for what is new.
const ROUND: Duration = Duration::from_secs(1);
/// The most that a tab says at once.
const LARGEST: usize = 4 * 1024 * 1024;

/// A version of the page.
struct Version {
    digest: String,
    files: BTreeMap<String, Vec<u8>>,
}

/// The folders of the page that is in use, and of the one before it. Without the
/// first it is the one that is built in.
const USED: [&str; 2] = ["page-used", "page-before"];

macro_rules! web {
    ($path:literal) => {
        include_str!(concat!("../../web/", $path))
    };
}

/// What only the tab itself gets. No agent edits it.
const OURS: [(&str, &str, &str); 9] = [
    ("/", "text/html", web!("tab/index.html")),
    ("/tab.js", "text/javascript", web!("tab/tab.js")),
    ("/stream.js", "text/javascript", web!("tab/stream.js")),
    ("/tab.css", "text/css", web!("tab/tab.css")),
    ("/play.js", "text/javascript", web!("seam/play.js")),
    ("/page.js", "text/javascript", web!("tab/page.js")),
    ("/title.js", "text/javascript", web!("tab/title.js")),
    ("/desktop.js", "text/javascript", web!("tab/desktop.js")),
    ("/trial.js", "text/javascript", web!("traces/trial.js")),
];
/// Shiki and its languages, as web/shiki/pack.sh packs them: a line of JSON with the name
/// and the length of each file, and then the files, each compressed with gzip.
static SHIKI: &[u8] = include_bytes!("../../web/shiki.pack");

/// A file of [`SHIKI`], compressed.
fn packed(name: &str) -> Option<&'static [u8]> {
    static FILES: LazyLock<BTreeMap<String, &'static [u8]>> = LazyLock::new(|| {
        let end = SHIKI.iter().position(|it| *it == b'\n').unwrap_or_default();
        let (list, rest) = SHIKI.split_at(end);
        let list: Vec<(String, usize)> = serde_json::from_slice(list).unwrap_or_default();
        let mut rest = rest.get(1..).unwrap_or_default();
        let files = list.into_iter().map_while(|(name, length)| {
            let (file, after) = rest.split_at_checked(length)?;
            rest = after;
            Some((name, file))
        });
        files.collect()
    });
    FILES.get(name).copied()
}
/// The letters of the tab and of every version of the page.
const FONTS: [(&str, &[u8]); 2] = [
    (
        "JetBrainsMono-Regular.woff2",
        include_bytes!("../../web/fonts/JetBrainsMono-Regular.woff2"),
    ),
    (
        "JetBrainsMono-Bold.woff2",
        include_bytes!("../../web/fonts/JetBrainsMono-Bold.woff2"),
    ),
];
/// What goes into each version of the page.
const FRAME: &str = web!("tab/frame.js");
/// The files of `web/ui`, as build.rs lists them.
const PAGE: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/page.rs"));

/// 32 random bytes, as letters.
fn random() -> std::io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(std::io::Error::other)?;
    Ok(hex(&bytes))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn same(one: &str, other: &str) -> bool {
    one.as_bytes().ct_eq(other.as_bytes()).into()
}

/// What is kept from one start to the next.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Kept {
    port: u16,
    key: Option<String>,
    desk: Desk,
}

/// A code that was given out, in its file.
struct Code {
    secret: String,
    until: Instant,
    file: PathBuf,
}

impl Drop for Code {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.file);
    }
}

struct Inner {
    node: PairedNode,
    /// `127.0.0.1` and the port.
    host: String,
    home: PathBuf,
    kept: Kept,
    code: Option<Code>,
    /// The random words of both sides, until the tab proves itself.
    asked: Vec<(String, String, Instant)>,
    token: Option<String>,
    news: Option<mpsc::UnboundedSender<String>>,
    /// By the host name that each is served under.
    versions: BTreeMap<String, Arc<Version>>,
    /// The last one of the person's folder that the tab was told of: its digest,
    /// and its host name.
    offered: Option<(String, String)>,
    /// The one that is there now, which is offered once it stays as it is.
    seen: Option<String>,
    /// One that did not pass, or failed in use. It is not offered again.
    refused: Option<String>,
    peers: Option<Vec<(String, String)>>,
    page: Page,
    /// The last things asked of sessions, by the id of the call.
    asks: VecDeque<Asked>,
    choice: Arc<Router>,
    /// What the person is told of this start, each time a page is loaded.
    notice: Option<String>,
}

/// The server of the tab. Clones are one.
#[derive(Clone)]
pub(crate) struct Tab {
    inner: Arc<Mutex<Inner>>,
    /// There is something to send or to tell.
    stirred: Arc<Notify>,
}

/// What the person did in the page `stream`. Each thing has a number, and they have
/// those from `first` on. Until it is answered a tab says it again.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Did {
    stream: String,
    first: u64,
    did: Vec<Value>,
}

/// One thing a tab says besides.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Said {
    /// It wants everything, for a page that is new.
    All,
    /// The person changed to this version, or no later one works.
    Use(String),
    /// What came of trying a version that was offered at `src`, or without one,
    /// why a version in use failed.
    Tried {
        digest: String,
        why: Option<String>,
        src: Option<String>,
    },
}

#[derive(Deserialize)]
struct Enter {
    code: String,
}

#[derive(Deserialize)]
struct Hello {
    word: String,
}

#[derive(Deserialize)]
struct Prove {
    word: String,
    other: String,
    proof: String,
}

fn prefix(tell: &str, messages: &[Tell]) -> String {
    json!({"t": tell, "messages": messages}).to_string()
}

impl Inner {
    fn save(&self) -> std::io::Result<()> {
        let bytes = serde_json::to_vec(&self.kept)?;
        replace(&self.home.join("tab"), &bytes)
    }

    /// Keeps what the person wrote for the next start. Whether the disk has it. If
    /// not, the next call tries it again.
    fn keep(&mut self) -> bool {
        if *self.page.desk() == self.kept.desk {
            return true;
        }
        let desk = self.page.desk().clone();
        let before = std::mem::replace(&mut self.kept.desk, desk);
        let kept = self.save().is_ok();
        if !kept {
            self.kept.desk = before;
        }
        kept
    }

    /// The proof that `who` has the key, for this address and both words.
    fn mac(&self, who: &str, word: &str, other: &str) -> Option<Hmac<Sha256>> {
        let key = self.kept.key.as_ref()?;
        let mut mac = Hmac::<Sha256>::new_from_slice(key.as_bytes()).ok()?;
        for part in [who, &self.host, word, other] {
            mac.update(part.as_bytes());
            mac.update(&[0]);
        }
        Some(mac)
    }

    fn say(&mut self, line: String) {
        if let Some(news) = &self.news
            && news.send(line + "\n").is_err()
        {
            self.news = None;
        }
    }

    /// Ends the tab that is in use, which then says so.
    fn moved(&mut self) {
        self.say(json!({"t": "moved"}).to_string());
        (self.news, self.token) = (None, None);
    }

    /// Serves `files` under a name that only this tab is told.
    fn add(&mut self, files: BTreeMap<String, Vec<u8>>) -> std::io::Result<(String, Value)> {
        let digest = digest(&files);
        let port = self.kept.port;
        let host = format!("v{}.localhost:{port}", &random()?[..32]);
        let src = format!("http://{host}/index.html");
        let told = json!({"digest": &digest, "src": src});
        let version = Arc::new(Version { digest, files });
        self.versions.insert(host.clone(), version);
        Ok((host, told))
    }

    /// Tells a new tab what it can open, the best first.
    fn pages(&mut self) -> std::io::Result<()> {
        self.versions.clear();
        self.offered = None;
        let mut list = Vec::new();
        let [used, before] = USED.map(|name| read(&self.home.join(name)));
        let used = used.unwrap_or_else(shipped);
        for files in [Some(used), before, Some(shipped())].into_iter().flatten() {
            list.push(self.add(files)?.1);
        }
        self.say(json!({"t": "pages", "list": list}).to_string());
        Ok(())
    }

    /// Tells the tab of the page in the person's own folder when it is another.
    fn offer(&mut self) -> std::io::Result<()> {
        let Some(own) = read(&self.home.join("page")) else {
            return Ok(());
        };
        let mut files = shipped();
        files.extend(own);
        let digest = digest(&files);
        // An agent can be in the middle of writing it.
        let rests = self.seen.as_ref() == Some(&digest);
        self.seen = Some(digest.clone());
        let offered = self.offered.as_ref().map(|(digest, _)| digest);
        let done = [offered, self.refused.as_ref()];
        if rests && !done.contains(&Some(&digest)) {
            let why = "Not checked yet. For that the tab of Rig has to be open and visible.";
            self.verdict(&digest, why);
            // Nobody can change to the one before it any more.
            if let Some((_, host)) = self.offered.take() {
                self.versions.remove(&host);
            }
            let (host, mut told) = self.add(files)?;
            self.offered = Some((digest, host));
            if let Some(told) = told.as_object_mut() {
                told.insert("t".to_owned(), "offer".into());
            }
            self.say(told.to_string());
        }
        Ok(())
    }

    /// Whether the version `digest` is offered at `src` now.
    fn offers(&self, digest: &str, src: &str) -> bool {
        let mut offered = self.offered.iter();
        offered.any(|(it, host)| it == digest && src == format!("http://{host}/index.html"))
    }

    /// Does not offer this version again. The one that is in the person's folder
    /// stays refused when one that is not there any more is.
    fn refuse(&mut self, digest: String) {
        if self.refused.is_none() || self.refused != self.seen {
            self.refused = Some(digest);
        }
    }

    /// Says what came of the version, for the agent that edits the page.
    fn verdict(&self, digest: &str, said: &str) {
        let file = self.home.join("page-verdict.txt");
        let _ = replace(&file, format!("{digest}\n{said}\n").as_bytes());
    }

    /// Keeps the version `wanted` for every tab from now on.
    fn adopt(&self, wanted: &str) -> std::io::Result<()> {
        let mut versions = self.versions.values();
        let Some(version) = versions.find(|version| version.digest == wanted) else {
            return Err(std::io::Error::other("that version is not there any more"));
        };
        let [used, before] = USED.map(|name| self.home.join(name));
        let now = read(&used).unwrap_or_else(shipped);
        if digest(&now) == wanted {
            return Ok(());
        }
        // All of the new one is there before the one in use goes.
        let new = wanted != digest(&shipped());
        let new = new.then(|| prepare(&used, &version.files)).transpose()?;
        let _ = fs::remove_dir_all(&before);
        match used.exists() {
            true => fs::rename(&used, &before)?,
            false => fs::rename(prepare(&before, &now)?, &before)?,
        }
        new.map_or(Ok(()), |new| fs::rename(new, &used))
    }

    /// Says what time it is and which machines there are now. What was read of any
    /// other goes.
    fn now(&mut self) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.map_or(0, |now| now.as_millis());
        self.page.at(u64::try_from(now).unwrap_or(u64::MAX));
        let mut machines = vec![(self.node.id(), self.node.name())];
        let peers = self.node.peers();
        if self.news.is_some() && self.peers.as_ref() != Some(&peers) {
            self.say(json!({"t":"machines", "peers":peers}).to_string());
            self.peers = Some(peers.clone());
        }
        machines.extend(peers);
        self.page.machines(machines);
    }
}

fn shipped() -> BTreeMap<String, Vec<u8>> {
    let files = PAGE.iter();
    files
        .map(|(name, text)| ((*name).to_owned(), text.as_bytes().to_vec()))
        .collect()
}

fn digest(files: &BTreeMap<String, Vec<u8>>) -> String {
    let mut digest = Sha256::new();
    for (name, bytes) in files {
        digest.update(Sha256::digest(name.as_bytes()));
        digest.update(Sha256::digest(bytes));
    }
    hex(&digest.finalize())
}

/// The files in `dir`, if there are any.
fn read(dir: &Path) -> Option<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().into_string().ok()?;
        let plain = entry.file_type().is_ok_and(|kind| kind.is_file());
        if plain && files.len() < 64 && entry.metadata().is_ok_and(|it| it.len() < 1 << 20) {
            files.insert(name, fs::read(entry.path()).ok()?);
        }
    }
    (!files.is_empty()).then_some(files)
}

/// Puts `files` in a folder beside `dir`, which can take its place.
fn prepare(dir: &Path, files: &BTreeMap<String, Vec<u8>>) -> std::io::Result<PathBuf> {
    let beside = dir.with_extension("new");
    let _ = fs::remove_dir_all(&beside);
    fs::create_dir(DirBuilder::new().mode(0o700), &beside)?;
    for (name, bytes) in files {
        fs::write(beside.join(name), bytes)?;
    }
    Ok(beside)
}

/// Where the file with the code goes: the user's own runtime directory, and on
/// macOS the temporary one, which is each user's own there.
fn runtime(home: &Path) -> std::io::Result<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
    let mac = || cfg!(target_os = "macos").then(std::env::temp_dir);
    let dir = dir.filter(|dir| dir.is_absolute()).or_else(mac);
    let dir = dir.map_or_else(|| home.join("open"), |dir| dir.join("rig"));
    fs::create_dir(DirBuilder::new().recursive(true).mode(0o700), &dir)?;
    let mode = fs::symlink_metadata(&dir)?;
    if !mode.is_dir() || mode.permissions().mode() & 0o077 != 0 {
        let why = format!("{} is not private", dir.display());
        return Err(std::io::Error::other(why));
    }
    Ok(dir)
}

impl Tab {
    /// Serves the tab for the agents that `reach` asks. `home` is the private
    /// folder of the `node`.
    pub(crate) fn open(
        home: PathBuf,
        node: PairedNode,
        reach: Arc<Router>,
        runtime: &Handle,
    ) -> std::io::Result<Self> {
        let file = home.join("tab");
        let mut notice = None;
        let mut kept = match fs::read(&file) {
            Ok(bytes) => match serde_json::from_slice::<Kept>(&bytes) {
                Ok(kept) => kept,
                // It can have words of the person.
                Err(why) => {
                    let aside = home.join("tab.damaged");
                    fs::rename(&file, &aside)?;
                    notice = Some(format!(
                        "What was typed before this start could not be read ({why}). The file is \
                         kept as {}.",
                        aside.display()
                    ));
                    Kept::default()
                }
            },
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => Kept::default(),
            Err(why) => return Err(why),
        };
        // The same address as before, so that the tab finds it again.
        let bind = |port| TcpListener::bind((Ipv4Addr::LOCALHOST, port));
        let listener = bind(kept.port).or_else(|_| bind(0))?;
        listener.set_nonblocking(true)?;
        kept.port = listener.local_addr()?.port();
        let page = Page::with(kept.desk.clone());
        let inner = Inner {
            node,
            host: format!("127.0.0.1:{}", kept.port),
            home,
            kept,
            code: None,
            asked: Vec::new(),
            token: None,
            news: None,
            versions: BTreeMap::new(),
            offered: None,
            seen: None,
            refused: None,
            peers: None,
            page,
            asks: VecDeque::new(),
            choice: reach.clone(),
            notice,
        };
        inner.save()?;
        let tab = Self {
            inner: Arc::new(Mutex::new(inner)),
            stirred: Arc::default(),
        };
        let router = axum::Router::new().fallback(answer).with_state(tab.clone());
        runtime.spawn(async move {
            if let Ok(listener) = tokio::net::TcpListener::from_std(listener) {
                let _ = axum::serve(listener, router).await;
            }
        });
        let watch = tab.clone();
        let router = reach.clone();
        runtime.spawn(async move {
            loop {
                tokio::time::sleep(ROUND).await;
                let visible = {
                    let inner = watch.lock();
                    inner
                        .news
                        .as_ref()
                        .filter(|n| !n.is_closed())
                        .and_then(|_| inner.page.in_sight())
                };
                router.settle(visible).await;
                watch.stirred.notify_one();
            }
        });
        runtime.spawn(tab.clone().run(reach));
        Ok(tab)
    }

    /// Keeps what the person wrote for the next start.
    pub(crate) fn keep(&self) {
        let _ = self.lock().keep();
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Has every tab open the page that is built in from now on, for when the one
    /// in use leaves nothing to click on.
    pub(crate) fn built_in(&self) -> std::io::Result<()> {
        let mut inner = self.lock();
        // It is in the person's folder still.
        if let Some(files) = read(&inner.home.join(USED[0])) {
            inner.refuse(digest(&files));
        }
        inner.add(shipped())?;
        inner.adopt(&digest(&shipped()))
    }

    /// Makes a file that opens the tab once, in the next minute.
    pub(crate) fn invite(&self) -> std::io::Result<PathBuf> {
        let mut inner = self.lock();
        let secret = random()?;
        let file = runtime(&inner.home)?.join(format!("open-{}.html", &random()?[..32]));
        let page = format!(
            "<!doctype html><meta charset=\"utf-8\"><title>Rig</title>\
             <meta name=\"referrer\" content=\"no-referrer\">\
             <meta http-equiv=\"refresh\" content=\"0;url=http://{}/#code={secret}\">",
            inner.host
        );
        replace(&file, page.as_bytes())?;
        inner.code = Some(Code {
            secret,
            until: Instant::now() + CODE,
            file: file.clone(),
        });
        drop(inner);
        self.stirred.notify_one();
        Ok(file)
    }

    /// Asks for what is new while a tab listens, and tells it.
    async fn run(self, reach: Arc<Router>) {
        let mut notifications = notify::Notifications::default();
        let mut round = tokio::time::interval(ROUND);
        round.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = round.tick() => {
                    self.round();
                }
                () = self.stirred.notified() => {}
            }
            let asks = {
                let mut inner = self.lock();
                inner.now();
                let mut asks = match inner.news.is_some() || inner.page.is_busy() {
                    true => inner.page.asks(),
                    false => Vec::new(),
                };
                // What the tab is told next is on the disk, and so is a message that may
                // have arrived by the time Rig falls.
                let is_kept = inner.keep();
                asks.retain(|asked| {
                    let goes = is_kept || !matches!(asked.op, Op::Submit { .. });
                    if !goes {
                        inner.page.take(asked, Err(Lost::Unsent));
                    }
                    goes
                });
                if let Some((target, name)) = inner.page.picked() {
                    inner.choice.pick(target, name);
                }
                reach.tell_page(&mut inner.page);
                let tells = inner.page.tells();
                notifications.tell(&self, &inner, &tells);
                if !tells.is_empty() {
                    inner.say(prefix("tell", &tells));
                }
                asks
            };
            for asked in asks {
                let (tab, reach) = (self.clone(), reach.clone());
                tokio::spawn(async move {
                    let reply = reach.ask(asked.clone()).await;
                    tab.take(&asked, reply);
                });
            }
        }
    }

    fn take(&self, asked: &rig_nodes::Request, reply: Result<Reply, Lost>) {
        self.lock().page.take(asked, reply);
        self.stirred.notify_one();
    }

    fn round(&self) {
        self.keep();
        let mut inner = self.lock();
        if inner
            .code
            .as_ref()
            .is_some_and(|code| code.until <= Instant::now())
        {
            inner.code = None;
        }
        if inner
            .news
            .as_ref()
            .is_none_or(mpsc::UnboundedSender::is_closed)
        {
            inner.news = None;
            // What was sent just before the tab was closed still goes.
            if !inner.page.is_busy() {
                return;
            }
        }
        inner.now();
        inner.page.round();
        let _ = inner.offer();
    }
}

fn no(status: StatusCode, why: &'static str) -> Response {
    (status, why).into_response()
}

fn reply(kind: &str, policy: &str, body: impl Into<Body>) -> Response {
    let kind = format!("{kind}; charset=utf-8");
    let headers = [
        (header::CONTENT_TYPE, kind.as_str()),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::CONTENT_SECURITY_POLICY, policy),
    ];
    (headers, body.into()).into_response()
}

/// Answers all that reaches the port. Who may speak with Rig is a page of our
/// own address that has the token. Who may read a version has to know its name,
/// which is as secret.
async fn answer(State(tab): State<Tab>, request: Request) -> Response {
    let (head, body) = request.into_parts();
    let text = |name| head.headers.get(name).and_then(|it| it.to_str().ok());
    let host = text(header::HOST).unwrap_or_default().to_owned();
    let path = head.uri.path().to_owned();
    let (own, version) = {
        let inner = tab.lock();
        (inner.host.clone(), inner.versions.get(&host).cloned())
    };
    if let Some(version) = version {
        return frame(&head.method, &own, &host, &path, &version.files);
    }
    // A name that somebody pointed at this machine is not ours.
    if host != own {
        return no(
            StatusCode::MISDIRECTED_REQUEST,
            "This address is not served here",
        );
    }
    let ours = OURS.iter().find(|(it, ..)| *it == path);
    if let (&Method::GET, Some((_, kind, text))) = (&head.method, ours) {
        let port = own.rsplit(':').next().unwrap_or_default();
        let policy = format!(
            "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; connect-src 'self'; \
             frame-src http://*.localhost:{port}; base-uri 'none'; form-action 'none'; \
             frame-ancestors 'none'"
        );
        return alone(reply(kind, &policy, *text));
    }
    let file = path.strip_prefix('/').and_then(packed);
    if let (&Method::GET, Some(file)) = (&head.method, file) {
        // A worker has the policy that it comes with.
        let policy = "default-src 'none'; script-src 'self'";
        let mut response = reply("text/javascript", policy, file);
        let zipped = header::HeaderValue::from_static("gzip");
        response
            .headers_mut()
            .insert(header::CONTENT_ENCODING, zipped);
        return alone(response);
    }
    let font = FONTS
        .iter()
        .find(|(it, _)| path.strip_prefix('/') == Some(*it));
    if let (&Method::GET, Some((_, bytes))) = (&head.method, font) {
        return alone(reply("font/woff2", "default-src 'none'", *bytes));
    }
    if !from_ours(&head.headers, &own) {
        return no(StatusCode::FORBIDDEN, "Not from there");
    }
    if (&head.method, path.as_str()) == (&Method::GET, "/news") {
        return news(&tab, &head.headers);
    }
    if head.method != Method::POST {
        return no(StatusCode::NOT_FOUND, "There is no such file");
    }
    let Ok(body) = to_bytes(body, LARGEST).await else {
        return no(StatusCode::PAYLOAD_TOO_LARGE, "Too long");
    };
    if path == "/desktop" {
        return desktop::picture(&tab, &head.headers, &body).await;
    }
    let answer = match path.as_str() {
        "/call" => match call(&tab, &head.headers, &body).await {
            Ok(answer) => Some(answer),
            Err(status) => return no(status, "Not taken"),
        },
        "/enter" => enter(&tab, &body),
        "/hello" => hello(&tab, &body),
        "/prove" => prove(&tab, &body),
        "/say" => say(&tab, &head.headers, &body),
        "/did" => match did(&tab, &head.headers, &body) {
            Ok(answer) => Some(answer),
            Err(status) => return no(status, "Not taken"),
        },
        _ => return no(StatusCode::NOT_FOUND, "There is no such file"),
    };
    answer.map_or_else(
        || no(StatusCode::FORBIDDEN, "Not allowed"),
        |answer| {
            alone(reply(
                "application/json",
                "default-src 'none'",
                answer.to_string(),
            ))
        },
    )
}

/// What comes of a call, for each who waits for it.
struct Asked {
    id: String,
    answer: Shared<BoxFuture<'static, Result<Value, StatusCode>>>,
}

/// What a page asks the node for: `request` for the agent `target`, or for this machine.
/// The same `id` is the same call, and `page` is the version that asks.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Called {
    id: String,
    page: String,
    target: Option<String>,
    request: Value,
}

/// How long a call can be.
const CALL: usize = 64 * 1024;

/// How many answers are kept for a tab that did not get them.
const ASKS: usize = 16;

/// Counts only. A question or a draft can contain private words.
fn describe(draft: &Unsent) -> String {
    let mut parts = Vec::new();
    if !draft.draft.trim().is_empty() {
        parts.push(format!(
            "message ({} characters)",
            draft.draft.chars().count()
        ));
    }
    if let Some(answer) = &draft.answer {
        parts.push(format!(
            "answer ({} characters, {} choice{})",
            answer.text.chars().count(),
            answer.choices.len(),
            if answer.choices.len() == 1 { "" } else { "s" }
        ));
    }
    if draft.files > 0 {
        parts.push(format!(
            "{} file{}",
            draft.files,
            if draft.files == 1 { "" } else { "s" }
        ));
    }
    format!("{}: {}", draft.name, parts.join(", "))
}

/// The answer to a call: `ok`, or `error` with a sentence for the person. Who may do what is
/// decided where it is done.
async fn call(tab: &Tab, headers: &HeaderMap, body: &[u8]) -> Result<Value, StatusCode> {
    if body.len() > CALL {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let called: Called = serde_json::from_slice(body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if called.request.get("op").and_then(Value::as_str) != Some("session") {
        return once(tab, headers, called).await;
    }
    // Starting, closing and ending go on though the tab is cut off. One that asks again
    // under the same id gets what came of it, as the session can be gone by then.
    let id = called.id.clone();
    let asked = {
        let mut inner = tab.lock();
        if !allowed(&inner, headers) {
            return Err(StatusCode::FORBIDDEN);
        }
        if let Some(before) = inner.asks.iter().find(|asked| asked.id == id) {
            before.answer.clone()
        } else {
            let (tab, headers) = (tab.clone(), headers.clone());
            let done = tokio::spawn(async move { once(&tab, &headers, called).await });
            let done = done.map(|it| it.unwrap_or(Err(StatusCode::INTERNAL_SERVER_ERROR)));
            let done = done.boxed().shared();
            inner.asks.push_back(Asked {
                id: id.clone(),
                answer: done.clone(),
            });
            if inner.asks.len() > ASKS {
                inner.asks.pop_front();
            }
            done
        }
    };
    let said = asked.await;
    if said.is_err() {
        // Nothing was done, and the tab tries it again.
        tab.lock().asks.retain(|asked| asked.id != id);
    }
    said
}

/// What comes of a call, each time it is made.
async fn once(tab: &Tab, headers: &HeaderMap, called: Called) -> Result<Value, StatusCode> {
    let Called {
        id,
        page,
        target,
        mut request,
    } = called;
    // Words that no model got are their agent's draft before the page knows, as it can be
    // gone by then, or with another agent.
    let takes_back = request.get("op").and_then(Value::as_str) == Some("unsent");
    let back = target.as_ref().filter(|_| takes_back);
    let mut drafts = Vec::new();
    let (router, listing) = {
        let inner = tab.lock();
        if !allowed(&inner, headers) {
            return Err(StatusCode::FORBIDDEN);
        }
        if request.get("op").and_then(Value::as_str) == Some("session")
            && let Some(key) = &target
        {
            let action = request.get("action").and_then(Value::as_str);
            if matches!(action, Some("end" | "close")) {
                drafts = inner.page.unsent(key, action == Some("end"));
                if action == Some("close")
                    && let Some(draft) = drafts.first()
                {
                    return Ok(
                        json!({"ok":{"failed": format!("Something was not sent. {}. Send or clear it first.", describe(draft))}}),
                    );
                }
            }
        }
        let target = match &target {
            Some(key) => match inner.page.listing(key) {
                Some(target) => Some(target),
                None => {
                    let gone = "That agent is not there any more.";
                    return Ok(json!({"error": {"text": gone, "why": "gone"}}));
                }
            },
            None => None,
        };
        (inner.choice.clone(), target)
    };
    let answer = match back {
        None if !drafts.is_empty() => {
            let revision = hex(&Sha256::digest(
                serde_json::to_vec(&drafts).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
            ));
            let confirmed = request.get("sure").and_then(Value::as_bool) == Some(true)
                && request.get("revision").and_then(Value::as_str) == Some(&revision);
            request = json!({"op":"session", "action":"end", "sure":confirmed});
            if confirmed {
                let words: Vec<_> = drafts
                    .iter()
                    .flat_map(|draft| {
                        std::iter::once(&draft.draft)
                            .chain(draft.answer.as_ref().map(|answer| &answer.text))
                    })
                    .filter(|text| !text.trim().is_empty())
                    .map(|text| json!({"op":"keep", "text":text}))
                    .collect();
                for (i, keep) in words.into_iter().enumerate() {
                    let result = router
                        .invoke(listing.clone(), format!("{id}:{i}"), page.clone(), keep)
                        .await;
                    if !matches!(result, Ok(ref data) if data.get("ok").is_some()) {
                        return Ok(
                            json!({"ok":{"failed":"Could not save the unsent words in project history. Send or clear them first."}}),
                        );
                    }
                }
                let inner = tab.lock();
                if !allowed(&inner, headers)
                    || target
                        .as_ref()
                        .is_none_or(|key| inner.page.unsent(key, true) != drafts)
                {
                    return Ok(
                        json!({"ok":{"failed":"The drafts changed. Check them and try again."}}),
                    );
                }
            }
            let mut answer = router.invoke(listing, id, page, request).await;
            if let Ok(data) = &mut answer {
                if let Some(asks) = data.pointer_mut("/ok/asks") {
                    asks["revision"] = json!(revision);
                    asks["show"] = json!(drafts.first().map(|draft| &draft.key));
                    asks["unsent"] =
                        json!(drafts.iter().map(describe).collect::<Vec<_>>().join("; "));
                } else if data.pointer("/ok/taken") == Some(&Value::Bool(true)) {
                    let mut inner = tab.lock();
                    inner.page.forget(&drafts);
                    inner.keep();
                }
            }
            answer
        }
        None => router.invoke(listing, id, page, request).await,
        Some(key) => {
            let mut tries = 0..4;
            loop {
                let (target, id, page) = (listing.clone(), id.clone(), page.clone());
                let answer = router.invoke(target, id, page, request.clone()).await;
                // The owner has no more of them, and says again what the same call gave.
                let why = answer.as_ref().ok().and_then(|it| it.pointer("/error/why"));
                if why.and_then(Value::as_str) == Some("uncertain") && tries.next().is_some() {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    continue;
                }
                let texts = answer.as_ref().ok().and_then(|it| it.pointer("/ok/texts"));
                let texts = texts.and_then(Value::as_array).into_iter().flatten();
                let texts: Vec<_> = texts.filter_map(Value::as_str).collect();
                let mut inner = tab.lock();
                inner.page.takes_back(key, &texts);
                inner.keep();
                break answer;
            }
        }
    };
    tab.stirred.notify_one();
    match answer {
        Ok(answer) => Ok(answer),
        Err(Lost::Unsent) => Err(StatusCode::SERVICE_UNAVAILABLE),
        Err(Lost::Unknown) => {
            let text = "It is not known whether that was done.";
            Ok(json!({"error": {"text": text, "why": "uncertain"}}))
        }
    }
}

/// Keeps it from pages of other addresses.
fn alone(mut response: Response) -> Response {
    let same = header::HeaderValue::from_static("same-origin");
    let headers = response.headers_mut();
    headers.insert("cross-origin-resource-policy", same.clone());
    headers.insert("cross-origin-opener-policy", same);
    response
}

/// A browser says where a request comes from, unless it is a GET of the same
/// address.
fn from_ours(headers: &HeaderMap, own: &str) -> bool {
    match headers.get(header::ORIGIN) {
        Some(from) => from.to_str().ok() == Some(&format!("http://{own}")),
        None => headers
            .get("sec-fetch-site")
            .is_some_and(|it| it == "same-origin"),
    }
}

/// Whether this is the tab in use. Another can take its place at any time, so
/// it is asked under the lock that does what the tab wants.
fn allowed(inner: &Inner, headers: &HeaderMap) -> bool {
    let said = headers.get("x-rig-token").and_then(|it| it.to_str().ok());
    said.zip(inner.token.as_ref())
        .is_some_and(|(said, token)| same(said, token))
}

/// A file of one version of the page.
fn frame(
    method: &Method,
    own: &str,
    host: &str,
    path: &str,
    files: &BTreeMap<String, Vec<u8>>,
) -> Response {
    let name = path.trim_start_matches('/');
    let kind = match name.rsplit('.').next() {
        Some("html") => "text/html",
        Some("js") => "text/javascript",
        Some("css") => "text/css",
        Some("svg") => "image/svg+xml",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    };
    let font = FONTS.iter().find(|(it, _)| *it == name);
    // A version can have letters of its own by the same name.
    let own_file = (files.get(name).cloned()).or_else(|| font.map(|(_, bytes)| bytes.to_vec()));
    let body = match (method, name, own_file) {
        (&Method::GET, "frame.js", _) => FRAME.as_bytes().to_vec(),
        (&Method::GET, "index.html", Some(page)) => [
            b"<!doctype html><script src=\"frame.js\"></script>",
            page.as_slice(),
        ]
        .concat(),
        (&Method::GET, _, Some(body)) => body,
        _ => return no(StatusCode::NOT_FOUND, "There is no such file"),
    };
    // No 'self', as in a sandbox that is nobody.
    let at = format!("http://{host}");
    let policy = format!(
        "sandbox allow-scripts; default-src 'none'; script-src {at}; style-src {at} \
         'unsafe-inline'; img-src {at} data:; font-src {at}; base-uri 'none'; form-action \
         'none'; webrtc 'block'; frame-ancestors http://{own}"
    );
    let mut response = reply(kind, &policy, body);
    let headers = response.headers_mut();
    // Modules are asked for by a page without an address.
    let any = header::HeaderValue::from_static("*");
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, any);
    let cross = header::HeaderValue::from_static("cross-origin");
    headers.insert("cross-origin-resource-policy", cross);
    response
}

/// A key for the code, which then is of no more use. It ends the tab before.
fn enter(tab: &Tab, body: &[u8]) -> Option<Value> {
    let asked: Enter = serde_json::from_slice(body).ok()?;
    let mut inner = tab.lock();
    let code = inner.code.as_ref()?;
    if code.until <= Instant::now() || !same(&code.secret, &asked.code) {
        return None;
    }
    inner.code = None;
    inner.moved();
    inner.asked.clear();
    let key = random().ok()?;
    inner.kept.key = Some(key.clone());
    inner.save().ok()?;
    Some(json!({"key": key}))
}

/// Proves to a tab that this is Rig.
fn hello(tab: &Tab, body: &[u8]) -> Option<Value> {
    let Hello { word } = serde_json::from_slice(body).ok()?;
    if !(32..=128).contains(&word.len()) {
        return None;
    }
    let mut inner = tab.lock();
    let other = random().ok()?;
    let proof = inner.mac("rig", &word, &other)?;
    let proof = hex(&proof.finalize().into_bytes());
    let now = Instant::now();
    inner.asked.retain(|(.., until)| *until > now);
    if inner.asked.len() >= 16 {
        inner.asked.remove(0);
    }
    let answer = json!({"other": &other, "proof": proof});
    inner.asked.push((word, other, now + CHALLENGE));
    Some(answer)
}

/// Lets a tab in that proves itself. The one before is told that it is not in
/// use any more.
fn prove(tab: &Tab, body: &[u8]) -> Option<Value> {
    let Prove { word, other, proof } = serde_json::from_slice(body).ok()?;
    let mut inner = tab.lock();
    let asked = inner
        .asked
        .iter()
        .position(|(a, b, until)| *until > Instant::now() && same(a, &word) && same(b, &other));
    let (word, other, _) = inner.asked.remove(asked?);
    let wanted = inner.mac("tab", &word, &other)?.finalize().into_bytes();
    if !same(&hex(&wanted), &proof) {
        return None;
    }
    inner.moved();
    let token = random().ok()?;
    inner.token = Some(token.clone());
    let mut build = Sha256::new();
    for (.., text) in OURS {
        build.update(Sha256::digest(text));
    }
    Some(json!({"token": token, "build": hex(&build.finalize())}))
}

/// What is new, a line of JSON each, until the tab is gone or another is in use.
fn news(tab: &Tab, headers: &HeaderMap) -> Response {
    let (send, lines) = mpsc::unbounded_channel();
    let mut inner = tab.lock();
    if !allowed(&inner, headers) {
        return no(StatusCode::FORBIDDEN, "Not allowed");
    }
    inner.news = Some(send);
    inner.peers = None;
    let _ = inner.pages();
    // A machine can have been taken out while no tab was open.
    inner.now();
    // Who is in sight can be Rig's own choice, and has to be the same after a fall.
    inner.keep();
    let mut all = inner.page.all();
    all.extend(inner.notice.clone().map(|text| Tell::Notice {
        level: "error",
        text,
    }));
    inner.say(prefix("all", &all));
    let _ = inner.offer();
    drop(inner);
    tab.stirred.notify_one();
    let lines = stream::unfold(lines, |mut lines| async move {
        let line: String = lines.recv().await?;
        Some((Ok::<_, std::convert::Infallible>(line), lines))
    });
    let body = Body::from_stream(lines);
    alone(reply("application/x-ndjson", "default-src 'none'", body))
}

/// Takes what the person did, and says up to which number once the disk has it. A
/// tab without the token is told so, and not that its words cannot be read.
fn did(tab: &Tab, headers: &HeaderMap, body: &[u8]) -> Result<Value, StatusCode> {
    let mut inner = tab.lock();
    if !allowed(&inner, headers) {
        return Err(StatusCode::FORBIDDEN);
    }
    let did: Did = serde_json::from_slice(body).map_err(|_| StatusCode::BAD_REQUEST)?;
    inner.now();
    let mut number = did.first;
    for action in did.did {
        // A page that was edited can ask for what there is not.
        let action = serde_json::from_value::<Action>(action).ok();
        inner.page.did(&did.stream, number, action);
        number = number.saturating_add(1);
    }
    let kept = inner.keep();
    drop(inner);
    tab.stirred.notify_one();
    match kept {
        true => Ok(json!({"taken": number.saturating_sub(1)})),
        false => Err(StatusCode::INSUFFICIENT_STORAGE),
    }
}

fn say(tab: &Tab, headers: &HeaderMap, body: &[u8]) -> Option<Value> {
    let said: Vec<Said> = serde_json::from_slice(body).ok()?;
    let mut inner = tab.lock();
    if !allowed(&inner, headers) {
        return None;
    }
    let mut failed = None;
    for said in said {
        match said {
            Said::All => {
                let all = inner.page.all();
                inner.say(prefix("all", &all));
            }
            Said::Use(digest) => {
                failed = inner.adopt(&digest).err().map(|why| why.to_string());
            }
            // An offer from before a restart was not tried to its end.
            Said::Tried {
                digest,
                src: Some(src),
                ..
            } if !inner.offers(&digest, &src) => {}
            Said::Tried { digest, why, .. } => {
                if why.is_some() {
                    inner.refuse(digest.clone());
                }
                let why = why.as_deref();
                inner.verdict(&digest, why.unwrap_or("It works, and waits for a click."));
            }
        }
    }
    drop(inner);
    tab.stirred.notify_one();
    Some(json!({"failed": failed}))
}

#[cfg(test)]
pub(crate) mod tests;

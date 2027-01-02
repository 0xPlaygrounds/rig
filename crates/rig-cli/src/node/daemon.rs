//! One identity and page per private Rig home. Owners connect back after a restart.
mod desktop;
mod settings;
use super::{foxes::Foxes, tab::Tab};
use anyhow::{Context, Result, ensure};
use rig_harness_protocol::{
    SessionDir,
    config::SettingsFile,
    fs,
    launch::{Launch, Purpose},
};
use rig_nodes::{Op, PairedNode, Reject, Reply, Request, SessionCommand, SessionRow, Target};
use rig_workspaces::hold::HoldLayout;
use serde_json::{Value, json};
#[cfg(test)]
pub(super) use settings::is_answered;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{OpenOptions, Permissions},
    io::Write,
    os::unix::fs::{FileTypeExt, PermissionsExt},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant, SystemTime},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
    sync::{Mutex, mpsc, oneshot},
    time::timeout,
};
use uuid::Uuid;

const ROSTER_AGE: Duration = Duration::from_secs(4);

struct Owner {
    row: SessionRow,
    answered: (Instant, SystemTime),
    tree_known: bool,
    continues: bool,
    about: bool,
    /// Whether it knows [`Op::CloseAgent`].
    closes: bool,
    /// The bits of the [`rig_nodes::SessionCommand`]s that it knows.
    commands: u64,
    queue: mpsc::Sender<(String, Request, oneshot::Sender<Reply>)>,
}
impl Owner {
    fn old(&self) -> bool {
        self.answered.0.elapsed() > ROSTER_AGE
    }

    fn listing(&self) -> SessionRow {
        let mut row = self.row.clone();
        row.why = self.old().then(|| {
            let then = self
                .answered
                .1
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            format!(
                "not answering since {:02}:{:02}:{:02} UTC",
                then / 3600 % 24,
                then / 60 % 60,
                then % 60
            )
        });
        row
    }
}

/// Whom the companion of this desktop is for. Written by this process alone.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct Pick {
    revision: u64,
    target: Option<Target>,
    /// Nobody picked it: it is only the first agent there was.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    automatic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip)]
    misses: u8,
    #[serde(skip)]
    next: Option<(Target, String)>,
}

impl Pick {
    fn ended(&self) -> Option<String> {
        let target = self.target.as_ref()?;
        (self.misses >= 3).then(|| self.name.clone().unwrap_or_else(|| target.agent.clone()))
    }
}
/// What the companion and the session that has the computer are told of each other.
#[derive(Default)]
struct Show {
    companion: Option<Uuid>,
    computer: Option<(Uuid, Value)>,
    /// That one's own fox is gone, or it never had one.
    bare: bool,
}
pub(super) struct Desk {
    launcher: Launch,
    pick: std::sync::Mutex<Pick>,
    /// The fox of each session.
    pub(super) foxes: Foxes,
    /// The machines whose build does not know [`Op::ListAbout`], and when that showed.
    plain: Mutex<BTreeMap<String, std::time::Instant>>,
    show: Mutex<Show>,
    news: tokio::sync::watch::Sender<u64>,
    node: PairedNode,
    dir: PathBuf,
    owners: Mutex<BTreeMap<String, Owner>>,
    start: Mutex<()>,
    shutdown: tokio::sync::Notify,
}
async fn read(w: &mut BufReader<UnixStream>) -> Result<Value> {
    let mut s = String::new();
    w.take(544 * 1024).read_line(&mut s).await?;
    ensure!(s.ends_with('\n'), "short frame");
    Ok(serde_json::from_str(&s)?)
}
async fn write(w: &mut BufReader<UnixStream>, v: Value) -> Result<()> {
    w.get_mut().write_all(format!("{v}\n").as_bytes()).await?;
    Ok(())
}
/// What a session's listing says, as `rig_memory::SessionMeta` keeps it.
#[derive(Default, serde::Deserialize)]
#[serde(default)]
struct Meta {
    title: Option<String>,
    model: String,
    updated: u64,
}
fn meta(session: &SessionDir) -> Meta {
    let file = session.path().join("files/meta.json");
    let bytes = fs::read(file).unwrap_or_default();
    serde_json::from_slice(&bytes).unwrap_or_default()
}
fn safe(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
impl Desk {
    pub(super) fn open(node: PairedNode, dir: PathBuf, launcher: Launch) -> Result<Arc<Self>> {
        let pick = match fs::read(dir.join("pick")) {
            Ok(bytes) => {
                let mut pick: Pick = serde_json::from_slice(&bytes)?;
                // In a file that does not say so the first one of this node was. An
                // "orchestrator" was never taken by itself then.
                let first = |it: &Target| it.node == "local" && it.agent != "orchestrator";
                pick.automatic |= pick.revision == 1 && pick.target.as_ref().is_some_and(first);
                pick
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Pick::default(),
            Err(e) => return Err(e.into()),
        };
        Ok(Arc::new(Self {
            launcher,
            pick: std::sync::Mutex::new(pick),
            foxes: Foxes::open(dir.join("foxes")),
            plain: Mutex::default(),
            show: Mutex::default(),
            news: tokio::sync::watch::channel(0).0,
            node,
            dir,
            owners: Mutex::default(),
            start: Mutex::new(()),
            shutdown: tokio::sync::Notify::new(),
        }))
    }

    fn publish(&self, session: &str, agent: &str) -> Result<()> {
        self.node.publish(Target {
            node: self.node.id(),
            session: session.into(),
            agent: agent.into(),
        })
    }
    /// The folder that the person calls `asked`, or why there is none.
    fn folder(&self, asked: &str) -> Result<PathBuf> {
        let here = self.launcher.here.as_deref();
        let own = asked.strip_prefix('~');
        let own = own.filter(|rest| rest.is_empty() || rest.starts_with('/'));
        let path = match own {
            Some(rest) => std::env::home_dir()
                .context("This user has no home folder.")?
                .join(rest.trim_start_matches('/')),
            None => here.context("no working directory")?.join(asked),
        };
        let shown = path.display();
        ensure!(!asked.is_empty(), "Say which folder.");
        ensure!(path.try_exists()?, "There is no folder {shown}.");
        ensure!(path.is_dir(), "{shown} is a file, not a folder.");
        Ok(path)
    }
    /// The file that says why a start ended, which [`super::ended`] writes.
    fn ended(&self, run: &str) -> PathBuf {
        self.dir.join(format!("ended-{run}"))
    }
    async fn started(&self, peer: &str, id: &str) -> Result<Reply> {
        ensure!(safe(peer) && safe(id), "bad name");
        let key = match fs::read(self.dir.join(format!("start-{peer}-{id}"))) {
            Ok(key) => key,
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Reply::Rejected(Reject::Missing));
            }
            Err(why) => return Err(why.into()),
        };
        let key: Value = serde_json::from_slice(&key)?;
        let run = key.get("run").and_then(Value::as_str).context("run")?;
        let owners = self.owners.lock().await;
        let row = owners.values().find(|it| it.row.incarnation == run);
        if let Some(owner) = row {
            return Ok(Reply::Started(self.known(owner.listing())));
        }
        drop(owners);
        Ok(match fs::optional(fs::read_to_string(self.ended(run)))? {
            Some(why) => Reply::Failed(why),
            None => Reply::Starting,
        })
    }
    /// `row` with what this home knows of the session by now.
    fn known(&self, mut row: SessionRow) -> SessionRow {
        if let Ok(id) = row.id.parse() {
            let session = self.launcher.home().session(&id);
            row.name = session.name().ok().flatten();
            row.first = meta(&session).title;
            row.fox = self.foxes.of(&row.id);
        }
        row
    }
    /// Read the catalogue where the plugins and credentials live. Never block a
    /// new session on an unresponsive owner or send a new request to an old one.
    async fn available_models(&self, peer: &str) -> Vec<String> {
        let command = SessionCommand::ModelOptions;
        let (tx, rx) = oneshot::channel();
        {
            let owners = self.owners.lock().await;
            let Some((owner, first)) = owners.values().rev().find_map(|owner| {
                if owner.commands & command.capability() == 0 || owner.queue.capacity() <= 1 {
                    return None;
                }
                Some((owner, owner.row.agents.first()?))
            }) else {
                return Vec::new();
            };
            let request = Request {
                target: Target {
                    node: self.node.id(),
                    session: owner.row.id.clone(),
                    agent: first.agent.clone(),
                },
                op: Op::Command {
                    incarnation: owner.row.incarnation.clone(),
                    id: Uuid::new_v4().to_string(),
                    command,
                },
            };
            if owner
                .queue
                .try_send((peer.to_owned(), request, tx))
                .is_err()
            {
                return Vec::new();
            }
        }
        let Ok(Ok(Reply::Command(reply))) = timeout(Duration::from_millis(500), rx).await else {
            return Vec::new();
        };
        reply
            .pointer("/ok/models")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    }
    async fn choices(&self, peer: &str) -> Result<Reply> {
        let available = self.available_models(peer).await;
        let home = self.launcher.home();
        let settings = SettingsFile::read(&home.settings())?;
        let usual = settings.document.get("model");
        let usual = usual.and_then(|table| table.get("default")?.as_str());
        let saved = home.saved_sessions();
        let mut used: Vec<_> = saved.iter().map(|(_, session)| meta(session)).collect();
        used.sort_by_key(|it| std::cmp::Reverse(it.updated));
        let mut models: Vec<String> = Vec::new();
        for model in used.into_iter().map(|it| it.model) {
            if !model.is_empty() && Some(model.as_str()) != usual && !models.contains(&model) {
                models.push(model);
            }
        }
        models.truncate(30);
        let mut seen: BTreeSet<_> = models.iter().cloned().collect();
        models.extend(
            available
                .into_iter()
                .filter(|name| Some(name.as_str()) != usual && seen.insert(name.clone())),
        );
        let here = self.launcher.here.as_deref();
        Ok(Reply::Choices {
            model: usual.map(str::to_owned),
            models,
            folder: here.context("no working directory")?.display().to_string(),
        })
    }
    async fn launch(&self, peer: &str, op: &Op) -> Result<Reply> {
        let Op::Start {
            id,
            folder,
            resume,
            model,
        } = op
        else {
            anyhow::bail!("not start")
        };
        let fits = |model: &String| {
            (1..=256).contains(&model.len())
                && !model.starts_with('-')
                && !model.contains(|it: char| it.is_control() || it.is_whitespace())
        };
        ensure!(
            safe(id)
                && safe(peer)
                && resume.as_deref().is_none_or(safe)
                && model.as_ref().is_none_or(fits),
            "bad name"
        );
        let _guard = self.start.lock().await;
        if !PairedNode::known(&self.dir)?.is_some_and(|ids| ids.iter().any(|id| id == peer)) {
            return Ok(Reply::Rejected(Reject::Denied));
        }
        let key = self.dir.join(format!("start-{peer}-{id}"));
        if key.try_exists()? {
            let previous: Value = serde_json::from_slice(&fs::read(key)?)?;
            return Ok(if previous.get("op") == Some(&json!(op)) {
                Reply::Starting
            } else {
                Reply::Rejected(Reject::Conflict)
            });
        }
        match super::enabled(&self.launcher.home()) {
            Ok(true) => {}
            Ok(false) => {
                let why = "First turn on the plugin rig_node::RigNodePlugin on that machine.";
                return Ok(Reply::Failed(why.to_owned()));
            }
            Err(why) => return Ok(Reply::Failed(why.to_string())),
        }
        let work = match self.folder(folder) {
            Ok(work) => work,
            Err(why) => return Ok(Reply::Failed(why.to_string())),
        };
        let run = Uuid::new_v4().to_string();
        let mut cmd = self.launcher.build_child(Purpose::Node);
        cmd.current_dir(work)
            .env("RIG_NODE_START", id)
            .env_remove(rig_workspaces::hold::holder::DESKTOP);
        let mut args = vec!["--node-owner".into()];
        if let Some(saved) = resume {
            args.extend(["-r".into(), saved.into()]);
        }
        if let Some(model) = model {
            args.extend(["--model".into(), model.into()]);
        }
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        writeln!(tmp, "{}", json!({"op":op,"run":run}))?;
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(key)?;
        fs::open(OpenOptions::new().read(true), &self.dir)?.sync_all()?;
        let ended = self.ended(&run);
        let held = super::held::start(&self.launcher.home(), &run, cmd, false, args);
        let (mut child, _, _) = match held {
            Ok(held) => held,
            Err(why) => {
                let why = why.to_string();
                fs::replace(&ended, why.as_bytes())?;
                return Ok(Reply::Failed(why));
            }
        };
        std::thread::spawn(move || {
            let status = child.wait();
            eprintln!("launcher {} exit {status:?}", child.id());
            // It says why itself, unless it was killed.
            if !ended.exists() {
                let _ = fs::replace(&ended, b"It was ended before it was ready.");
            }
        });
        Ok(Reply::Starting)
    }
    /// Refresh live agent lists concurrently. A stalled session must not hide
    /// the others or make the page throw away its drafts.
    async fn sessions(&self, peer: &str, about: bool) -> Vec<SessionRow> {
        let owners: Vec<_> = self
            .owners
            .lock()
            .await
            .values()
            .map(|owner| {
                let knows = (owner.about, owner.commands, owner.tree_known);
                (owner.row.clone(), knows, owner.queue.clone())
            })
            .collect();
        futures::future::join_all(owners.into_iter().map(
            |(row, (knows, commands, tree_known), queue)| async move {
                let target = Target {
                    node: self.node.id(),
                    session: row.id.clone(),
                    agent: String::new(),
                };
                let (tx, rx) = oneshot::channel();
                let fresh = async {
                    if queue.capacity() <= 1 {
                        return None;
                    }
                    let op = if about && knows {
                        Op::ListAbout
                    } else {
                        Op::List
                    };
                    queue
                        .try_send((peer.to_owned(), Request { target, op }, tx))
                        .ok()?;
                    let Reply::Agents { session, agents } =
                        timeout(Duration::from_millis(500), rx).await.ok()?.ok()?
                    else {
                        return None;
                    };
                    if session != row.id {
                        return None;
                    }
                    let same = row
                        .agents
                        .iter()
                        .map(|it| &it.agent)
                        .eq(agents.iter().map(|it| &it.agent));
                    let tree =
                        if agents.len() < 2 || commands & SessionCommand::Tree.capability() == 0 {
                            BTreeMap::new()
                        } else if tree_known && same {
                            row.tree.clone()
                        } else {
                            self.tree(peer, &row, &agents, &queue).await?
                        };
                    Some((agents, tree))
                }
                .await;
                // Keep parentage and agents from one complete answer, never a replaced owner.
                let mut row = {
                    let mut owners = self.owners.lock().await;
                    let owner = owners.get_mut(&row.id)?;
                    if owner.queue.same_channel(&queue)
                        && let Some((agents, tree)) = fresh
                    {
                        owner.row.agents = agents;
                        owner.row.tree = tree;
                        owner.tree_known = true;
                        owner.answered = (Instant::now(), SystemTime::now());
                    }
                    owner.listing()
                };
                if !about {
                    for agent in &mut row.agents {
                        agent.about = None;
                    }
                }
                Some(self.known(row))
            },
        ))
        .await
        .into_iter()
        .flatten()
        .collect()
    }

    /// Whose each helper of a session is. None if it did not say.
    async fn tree(
        &self,
        peer: &str,
        row: &SessionRow,
        agents: &[rig_nodes::AgentRow],
        queue: &mpsc::Sender<(String, Request, oneshot::Sender<Reply>)>,
    ) -> Option<BTreeMap<String, String>> {
        let command = rig_nodes::SessionCommand::Tree;
        let target = Target {
            node: self.node.id(),
            session: row.id.clone(),
            agent: agents.first()?.agent.clone(),
        };
        let op = Op::Command {
            incarnation: row.incarnation.clone(),
            id: String::new(),
            command,
        };
        let (tx, rx) = oneshot::channel();
        let asked = (peer.to_owned(), Request { target, op }, tx);
        queue.try_send(asked).ok()?;
        let said = timeout(Duration::from_millis(500), rx).await.ok()?.ok()?;
        let Reply::Command(said) = said else {
            return None;
        };
        let agents = said.pointer("/ok/agents")?.as_array()?.iter();
        let pair = |it: &Value| {
            let name = |of: &str| Some(it.get(of)?.as_str()?.to_owned());
            Some((name("agent")?, name("of")?))
        };
        Some(agents.filter_map(pair).collect())
    }

    async fn dispatch(&self, peer: String, mut req: Request) -> Result<Reply> {
        ensure!(req.target.node == self.node.id(), "wrong node");
        if req.op == Op::ListAbout && !req.target.session.is_empty() && req.target.agent.is_empty()
        {
            return self.list_one(&req.target.session).await;
        }
        if matches!(
            req.op,
            Op::Start { .. }
                | Op::Started { .. }
                | Op::Choices
                | Op::Sessions
                | Op::ListAbout
                | Op::Version
        ) && (!req.target.session.is_empty() || !req.target.agent.is_empty())
            || matches!(req.op, Op::Stop { .. }) && !req.target.agent.is_empty()
        {
            return Ok(Reply::Rejected(Reject::Invalid));
        }
        match &req.op {
            Op::Desktop { incarnation, after } => {
                return Ok(self.picture(&req.target, incarnation, *after).await);
            }
            Op::Version => return Ok(Reply::Version(crate::LONG_VERSION.into())),
            Op::Sessions => return Ok(Reply::Sessions(self.sessions(&peer, false).await)),
            Op::ListAbout => return Ok(Reply::Sessions(self.sessions(&peer, true).await)),
            Op::Start { .. } => return self.launch(&peer, &req.op).await,
            Op::Started { id } => return self.started(&peer, id).await,
            Op::Choices => return self.choices(&peer).await,
            _ => {}
        }
        let queue = self.owners.lock().await.get(&req.target.session).map(|o| {
            let knows = (o.continues, o.closes);
            (o.row.incarnation.clone(), o.queue.clone(), knows)
        });
        let Some((current, queue, (continues, closes))) = queue else {
            return Ok(Reply::Rejected(Reject::Missing));
        };
        if let Op::Attached { incarnation, op } = req.op {
            if incarnation != current {
                return Ok(Reply::Rejected(Reject::Stale));
            }
            if !matches!(
                *op,
                Op::Read { .. }
                    | Op::Older { .. }
                    | Op::Whole { .. }
                    | Op::Submit { .. }
                    | Op::Cancel { .. }
                    | Op::CloseAgent { .. }
            ) {
                return Ok(Reply::Rejected(Reject::Invalid));
            }
            req.op = *op;
        }
        // An old session cannot parse the extra field. Never turn a continuation
        // silently into an ordinary send, which would also change its receipt.
        if !closes && matches!(req.op, Op::CloseAgent { .. }) {
            let why = "This session runs an older Rig, which cannot close one from here. Its terminal can.";
            return Ok(Reply::Failed(why.to_owned()));
        }
        if !continues
            && matches!(
                &req.op,
                Op::Submit {
                    continues: Some(_),
                    ..
                }
            )
        {
            return Ok(Reply::Rejected(Reject::Invalid));
        }
        // Attribute scripted input at the receiver using the authenticated pairing.
        if let Op::Submit {
            from: rig_nodes::Origin::Program { name },
            ..
        } = &mut req.op
            && name == "rig node json"
        {
            let source = if peer == self.node.id() {
                self.node.name()
            } else {
                let Some((_, source)) = self.node.peers().into_iter().find(|(id, _)| *id == peer)
                else {
                    return Ok(Reply::Rejected(Reject::Denied));
                };
                source
            };
            *name = format!("rig node json from {source}");
        }
        let (tx, rx) = oneshot::channel();
        let spoke = matches!(
            req.op,
            Op::Submit {
                from: rig_nodes::Origin::Person,
                ..
            }
        );
        let session = req.target.session.clone();
        if queue.try_send((peer, req, tx)).is_err() {
            return Ok(Reply::Rejected(Reject::Busy));
        }
        if spoke {
            self.foxes.like(&session, 1);
        }
        Ok(timeout(Duration::from_secs(8), rx).await??)
    }
    async fn call(&self, mut value: Value) -> Result<Value> {
        let session = value.get_mut("session").context("session")?.take();
        let agent = value.get_mut("agent").context("agent")?.take();
        let node = value.get_mut("node").context("node")?.take();
        let op = value.get_mut("op").context("op")?.take();
        let request: Request = serde_json::from_value(
            json!({"target":{"node":node,"session":session,"agent":agent},"op":op}),
        )?;
        Ok(json!(
            self.ask(request)
                .await
                .map_err(|why| anyhow::anyhow!("{why:?}"))?
        ))
    }

    pub(super) async fn ask(&self, mut request: Request) -> Result<Reply, rig_nodes::Lost> {
        use rig_nodes::Lost;
        if request.op == Op::List && request.target.session.is_empty() {
            request.op = Op::Sessions;
        }
        if request.target.node == "local" || request.target.node == self.node.id() {
            request.target.node = self.node.id();
            self.dispatch(self.node.id(), request)
                .await
                .map_err(|_| Lost::Unknown)
        } else {
            let link = self
                .node
                .link_to(&request.target.node)
                .ok_or(Lost::Unsent)?;
            request.target.node = link.peer();
            if request.op == Op::ListAbout {
                let peer = request.target.node.clone();
                let plain = {
                    let mut plain = self.plain.lock().await;
                    // It may have been updated since.
                    plain.retain(|_, since| since.elapsed() < Duration::from_secs(300));
                    plain.contains_key(&peer)
                };
                if !plain && let Ok(reply) = link.request(request.clone()).await {
                    return Ok(reply);
                }
                // The old listing cannot confirm that a particular session ended.
                if !request.target.session.is_empty() {
                    return Err(Lost::Unknown);
                }
                request.op = Op::Sessions;
                let reply = link.request(request).await.map_err(|_| Lost::Unknown)?;
                // The link is there, so it was the question that it did not know.
                if !plain {
                    let now = std::time::Instant::now();
                    self.plain.lock().await.insert(peer, now);
                }
                return Ok(reply);
            }
            link.request(request).await.map_err(|_| Lost::Unknown)
        }
    }

    pub(super) fn pick(&self, mut target: Target, name: String) {
        if target.node == self.node.id() {
            target.node = "local".into();
        }
        let revision = self.picked().revision;
        let _ = self.turn(revision, Some(target), false, Some(name));
    }

    /// A scoped listing is empty only when this machine can vouch for the absence.
    async fn list_one(&self, session: &str) -> Result<Reply> {
        let Ok(id) = session.parse() else {
            return Ok(Reply::Rejected(Reject::Invalid));
        };
        let Ok(_guard) = self.start.try_lock() else {
            return Ok(Reply::Rejected(Reject::Busy));
        };
        let owners = self.owners.lock().await;
        if let Some(owner) = owners.get(session) {
            return Ok(Reply::Sessions(vec![owner.listing()]));
        }
        let known: BTreeSet<_> = owners.values().map(|o| o.row.incarnation.clone()).collect();
        drop(owners);
        let home = self.launcher.home();
        // During reload the session lock can be free. Even an unresponsive holder
        // keeps its own lock while waiting for the launcher to return.
        let free = tokio::task::spawn_blocking(move || -> std::io::Result<bool> {
            let layout = HoldLayout::new(home.root()).launcher();
            if let Some(entries) = fs::optional(fs::read_dir(layout.hold_dir()))? {
                for entry in entries {
                    let path = entry?.path();
                    if path.extension().is_some_and(|ext| ext == "lock")
                        && !path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .is_some_and(|key| known.contains(key))
                        && !rig_harness_protocol::is_free(&path)
                    {
                        return Ok(false);
                    }
                }
            }
            Ok(!home.session(&id).runs_elsewhere())
        })
        .await??;
        Ok(if free && !self.owners.lock().await.contains_key(session) {
            Reply::Sessions(Vec::new())
        } else {
            Reply::Rejected(Reject::Busy)
        })
    }

    fn picked(&self) -> Pick {
        self.pick
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Three successive confirmations of absence. A failure to answer is never one.
    pub(super) async fn settle(&self, shown: Option<(Target, String)>) {
        let pick = self.picked();
        let Some(mut target) = pick.target.clone() else {
            return;
        };
        target.agent.clear();
        let query = self.ask(Request {
            target,
            op: Op::ListAbout,
        });
        // Let the link observe its own no-traffic deadline and reconnect a sleeping peer.
        let ended = matches!(query.await, Ok(Reply::Sessions(rows)) if rows.is_empty());
        let misses = if ended { (pick.misses + 1).min(3) } else { 0 };
        let mut next = None;
        if misses == 3 {
            // A companion without a page does not otherwise refresh local rosters.
            if self.owners.lock().await.values().any(Owner::old) {
                self.sessions(&self.node.id(), false).await;
            }
            let first = self.owners.lock().await.values().find_map(|owner| {
                let row = &owner.row;
                if owner.old() {
                    return None;
                }
                let agent = row
                    .agents
                    .iter()
                    .find(|a| !row.tree.contains_key(&a.agent) && a.agent != "orchestrator")?;
                let target = Target {
                    node: "local".into(),
                    session: row.id.clone(),
                    agent: agent.agent.clone(),
                };
                Some((target, agent.title.clone()))
            });
            if pick.automatic
                && let Some((target, name)) = first
            {
                let _ = self.turn(pick.revision, Some(target), true, Some(name));
                return;
            }
            next = shown
                .filter(|(it, _)| {
                    pick.target.as_ref().is_some_and(|prev| {
                        let node = if prev.node == "local" {
                            self.node.id()
                        } else {
                            prev.node.clone()
                        };
                        it.node != node || it.session != prev.session
                    })
                })
                .or(first);
        }
        let mut current = self
            .pick
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if current.revision == pick.revision {
            let changed = (current.misses == 3) != (misses == 3) || current.next != next;
            current.misses = misses;
            current.next = next;
            if changed {
                self.news.send_modify(|at| *at += 1);
            }
        }
    }

    pub(super) fn tell_page(&self, page: &mut rig_nodes::Page) {
        let pick = self.picked();
        let local = |mut target: Target| {
            if target.node == "local" {
                target.node = self.node.id();
            }
            target
        };
        page.ended(pick.ended(), pick.next.map(|(t, n)| (local(t), n)));
        page.companion(pick.target.map(local));
    }

    /// Turns the companion to `target`, if nobody did since `revision`.
    fn turn(
        &self,
        revision: u64,
        target: Option<Target>,
        automatic: bool,
        name: Option<String>,
    ) -> Result<Value> {
        let mut pick = self
            .pick
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ensure!(pick.revision == revision, "changed");
        let name = name.or_else(|| {
            let (suggested, name) = pick.next.as_ref()?;
            (target.as_ref() == Some(suggested)).then(|| name.clone())
        });
        let next = Pick {
            revision: revision.checked_add(1).context("revision exhausted")?,
            target,
            automatic,
            name,
            ..Pick::default()
        };
        fs::replace(&self.dir.join("pick"), &serde_json::to_vec(&next)?)?;
        *pick = next;
        self.news.send_modify(|at| *at += 1);
        Ok(json!({"revision":pick.revision}))
    }
    /// The companion, for as long as it is connected: each line is all it has to know.
    async fn companion(&self, w: &mut BufReader<UnixStream>) -> Result<()> {
        let me = Uuid::new_v4();
        let mut news = self.news.subscribe();
        self.show.lock().await.companion = Some(me);
        self.news.send_modify(|at| *at += 1);
        // A session that shows a fox of its own takes it away first.
        let bare = async {
            loop {
                {
                    let show = self.show.lock().await;
                    if show.computer.is_none() || show.bare {
                        break;
                    }
                }
                if news.changed().await.is_err() {
                    break;
                }
            }
        };
        let _ = timeout(Duration::from_secs(2), bare).await;
        let result = async {
            loop {
                news.mark_unchanged();
                let pick = self.picked();
                let mood = self
                    .show
                    .lock()
                    .await
                    .computer
                    .as_ref()
                    .map(|it| it.1.clone());
                let mut line = json!({"pick":pick,"computer":mood});
                if let Some(name) = pick.ended() {
                    let fields = line.as_object_mut().context("companion line")?;
                    fields.insert("ended".into(), json!({"name":name}));
                    if let Some((target, name)) = pick.next {
                        fields.insert("next".into(), json!({"target":target,"name":name}));
                    }
                }
                write(w, line).await?;
                tokio::select! {
                    _ = w.fill_buf() => break,
                    _ = news.changed() => {}
                }
            }
            Ok(())
        }
        .await;
        let mut show = self.show.lock().await;
        if show.companion == Some(me) {
            show.companion = None;
        }
        drop(show);
        self.news.send_modify(|at| *at += 1);
        result
    }
    /// A session that has the computer, until it hangs up. It is told whether the
    /// companion shows that, and says its mood, and once its own fox is gone.
    async fn computer(&self, w: &mut BufReader<UnixStream>) -> Result<()> {
        let me = Uuid::new_v4();
        let mut news = self.news.subscribe();
        {
            let mut show = self.show.lock().await;
            show.bare = show.companion.is_some();
            show.computer = Some((me, json!("looking")));
        }
        self.news.send_modify(|at| *at += 1);
        let result = async {
            let mut told = None;
            loop {
                let shown = self.show.lock().await.companion.is_some();
                if told != Some(shown) {
                    if !shown {
                        self.show.lock().await.bare = false;
                    }
                    write(w, json!({"shown":shown})).await?;
                    told = Some(shown);
                }
                tokio::select! {
                    line = read(w) => {
                        let line = line?;
                        let mut show = self.show.lock().await;
                        if line == json!("bare") {
                            show.bare = true;
                        } else if let Some((it, mood)) = &mut show.computer && *it == me {
                            *mood = line;
                        }
                        drop(show);
                        self.news.send_modify(|at| *at += 1);
                    }
                    _ = news.changed() => {}
                }
            }
        }
        .await;
        let mut show = self.show.lock().await;
        if show.computer.as_ref().is_some_and(|it| it.0 == me) {
            show.computer = None;
        }
        drop(show);
        self.news.send_modify(|at| *at += 1);
        result
    }
    pub(super) async fn owner(
        &self,
        w: &mut BufReader<UnixStream>,
        row: SessionRow,
        about: bool,
        continues: bool,
        closes: bool,
        settings: bool,
        commands: u64,
    ) -> Result<()> {
        let id = row.id.clone();
        if let Some(first) = row.agents.first() {
            let target = Target {
                node: "local".into(),
                session: id.clone(),
                agent: first.agent.clone(),
            };
            let _ = self.turn(0, Some(target), true, Some(first.title.clone()));
        }
        self.publish(&id, "")?;
        for a in &row.agents {
            self.publish(&id, &a.agent)?;
        }
        let (queue, mut rx) = mpsc::channel(8);
        let handle = queue.clone();
        self.owners.lock().await.insert(
            id.clone(),
            Owner {
                row,
                answered: (Instant::now(), SystemTime::now()),
                tree_known: false,
                queue,
                about,
                commands,
                continues,
                closes,
            },
        );
        let result = async {
            loop {
                tokio::select! {
                    _=w.fill_buf()=>break,
                    job=rx.recv()=>{
                        let Some((peer,req,answer))=job else {break};
                        if answer.is_closed() { continue; }
                        // Older owners hang up on an operation they cannot decode.
                        if !settings && matches!(req.op, Op::Settings { .. })
                            || commands & 128 == 0 && matches!(&req.op, Op::NewAgent { birth: Some(_), .. })
                            || matches!(&req.op, Op::Submit { attached, .. } if !attached.is_empty() && commands & 512 == 0)
                            || commands & rig_nodes::SETTINGS_EDIT == 0 && matches!(req.op, Op::EditSettings { .. })
                            || matches!(&req.op, Op::Command {command,..} if command.capability() & commands == 0) {
                            let _ = answer.send(Reply::Rejected(Reject::Denied));
                            continue;
                        }
                        write(w,json!([peer,req])).await?;
                        let reply=serde_json::from_value(read(w).await?)?;
                        if let Reply::Agents{agents,..} = &reply {
                            if let Some(owner) = self.owners.lock().await.get_mut(&id)
                                && owner.queue.same_channel(&handle) {
                                for agent in agents.iter().filter(|agent|!owner.row.agents.iter().any(|a| a.agent==agent.agent)) {
                                    self.publish(&id,&agent.agent)?;
                                }
                            }
                        } else if let Reply::Agent(made) = &reply {
                            self.publish(&id, &made.agent)?;
                            if let Some(owner) = self.owners.lock().await.get_mut(&id)
                                && owner.queue.same_channel(&handle)
                                && !owner.row.agents.iter().any(|it| it.agent == made.agent)
                            {
                                owner.tree_known = false;
                                owner.row.agents.push(made.clone());
                            }
                        }
                        let _=answer.send(reply);
                    }
                }
            }
            Ok(())
        }
        .await;
        let mut owners = self.owners.lock().await;
        if owners
            .get(&id)
            .is_some_and(|o| o.queue.same_channel(&handle))
        {
            owners.remove(&id);
        }
        result
    }
    /// Only a person asking for status waits for a peer, never a startup probe.
    async fn versions(&self) -> String {
        let connected = self
            .node
            .connected()
            .into_iter()
            .map(|(name, link)| async move {
                let target = Target {
                    node: link.peer(),
                    session: String::new(),
                    agent: String::new(),
                };
                let ask = link.request(Request {
                    target,
                    op: Op::Version,
                });
                let got = timeout(Duration::from_secs(2), ask).await;
                let version = match got {
                    Ok(Ok(Reply::Version(v)))
                        if v.len() <= 80
                            && v.chars().all(|c| c.is_ascii_graphic() || c == ' ')
                            && !v.is_empty() =>
                    {
                        Some(v)
                    }
                    _ => None,
                };
                super::version_notice(&name, crate::LONG_VERSION, version.as_deref())
            });
        futures::future::join_all(connected)
            .await
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n")
    }

    async fn client(&self, w: &mut BufReader<UnixStream>, tab: &Tab) -> Result<()> {
        let v = read(w).await?;
        let response = if let Some(row) = v.get("owner") {
            ensure!(super::compatible(&v), "incompatible owner protocol");
            let about = v.get("about") == Some(&Value::Bool(true));
            let continues = v.get("continues") == Some(&Value::Bool(true));
            let closes = v.get("closes") == Some(&Value::Bool(true));
            let settings = v.get("settings") == Some(&Value::Bool(true));
            return self
                .owner(
                    w,
                    serde_json::from_value(row.clone())?,
                    about,
                    continues,
                    closes,
                    settings,
                    v.get("commands")
                        .and_then(Value::as_u64)
                        .unwrap_or_default(),
                )
                .await;
        } else if v.get("companion").is_some() {
            return self.companion(w).await;
        } else if v.get("computer").is_some() {
            return self.computer(w).await;
        } else if v.get("pick").is_some() {
            json!(self.picked())
        } else if let Some(set) = v.get("set_pick") {
            let revision = set.get("revision").and_then(Value::as_u64);
            let target = serde_json::from_value(set.get("target").context("target")?.clone())?;
            self.turn(
                revision.context("revision")?,
                target,
                false,
                set.get("name").and_then(Value::as_str).map(str::to_owned),
            )?
        } else if let Some(said) = self.foxes.answer(&v) {
            said?
        } else if let Some(call) = v.get("invoke") {
            let (target, id, request) = serde_json::from_value(call.clone())?;
            let response = self
                .invoke(Some(target), id, "script".into(), request)
                .await
                .map_err(|_| anyhow::anyhow!("node unavailable"))?;
            json!({"response":response})
        } else if let Some(call) = v.get("call") {
            self.call(call.clone()).await?
        } else if let Some(open) = v.get("open") {
            if open == "built-in" {
                tab.built_in()?;
            }
            json!(tab.invite()?)
        } else if v.get("shutdown") == Some(&Value::Bool(true)) {
            write(w, json!(true)).await?;
            self.shutdown.notify_one();
            return Ok(());
        } else if v.get("status").is_some() {
            let mut status = self.node.status()?;
            if v.get("versions") == Some(&Value::Bool(true)) {
                let notes = self.versions().await;
                if !notes.is_empty() {
                    status.push('\n');
                    status.push_str(&notes);
                }
            }
            json!({"id":self.node.id(),"peers":self.node.peers(),"pid":std::process::id(),"protocol":1,"status":status,"version":crate::LONG_VERSION})
        } else if let Some(name) = v.get("unpair").and_then(Value::as_str) {
            json!({"removed":self.node.unpair(name)?})
        } else if v.get("invite").is_some() {
            let (code, check) = self.node.invite()?;
            write(w, json!(code.as_str())).await?;
            let check = check.await?;
            write(w, json!(format!("{}: {}", check.name, check.words))).await?;
            check.confirm(read(w).await? == json!(true)).await?;
            json!(true)
        } else if let Some(code) = v.get("pair").and_then(Value::as_str) {
            self.node
                .pair(code, async |label| write(w, json!(label)).await)
                .await?;
            json!(true)
        } else {
            anyhow::bail!("unknown request")
        };
        write(w, response).await
    }
}
fn machine() -> String {
    let name = rustix::system::uname();
    let name = name.nodename().to_string_lossy();
    let name = name.split('.').next().unwrap_or_default();
    let fits = |letter: &char| letter.is_ascii_alphanumeric() || "-_".contains(*letter);
    let name: String = name.chars().filter(fits).take(32).collect();
    let name = name.trim_start_matches(['-', '_']);
    if name.is_empty() { "rig" } else { name }.to_owned()
}

#[cfg(feature = "isolated-node")]
async fn isolated(dir: &std::path::Path) -> Result<PairedNode> {
    use iroh::address_lookup::memory::MemoryLookup;
    use std::env;
    ensure!(
        env::var("GITHUB_ACTIONS").as_deref() == Ok("true"),
        "CI only"
    );
    let name = env::var("CROSS_NAME")?;
    let lookup = MemoryLookup::new();
    let port = env::var("CROSS_PORT")?.parse()?;
    let (node, address) = PairedNode::isolated(dir, &name, port, lookup.clone()).await?;
    eprintln!("{name}: {address:?}");
    let discovery = PathBuf::from(env::var_os("CROSS_LOOKUP").context("lookup")?);
    let publish = env::var_os("CROSS_PRIVATE")
        .map(PathBuf::from)
        .unwrap_or_else(|| discovery.clone());
    fs::write(publish.join(name), serde_json::to_vec(&address)?)?;
    tokio::spawn(async move {
        loop {
            for item in fs::read_dir(&discovery).into_iter().flatten().flatten() {
                if let Ok(bytes) = fs::read(item.path())
                    && let Ok(addr) = serde_json::from_slice::<iroh::EndpointAddr>(&bytes)
                {
                    let _ = lookup.set_endpoint_info(addr);
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });
    Ok(node)
}

async fn open_node(dir: &std::path::Path) -> Result<PairedNode> {
    #[cfg(feature = "isolated-node")]
    if std::env::var_os("CROSS_LOOKUP").is_some() {
        return isolated(dir).await;
    }
    PairedNode::open(dir, &machine()).await
}

pub(super) async fn serve(launch: &Launch) -> Result<()> {
    let home = launch.home();
    let dir = home.node();
    let node = open_node(&dir).await?;
    let socket = dir.join("control.sock");
    if socket.try_exists()? {
        ensure!(
            fs::symlink_metadata(&socket)?.file_type().is_socket(),
            "not a node socket: {}",
            socket.display()
        );
        fs::remove_file(&socket)?;
    }
    let listener = UnixListener::bind(&socket)?;
    fs::set_permissions(socket, Permissions::from_mode(0o600))?;
    let desk = Desk::open(node.clone(), dir, launch.clone())?;
    desk.publish("", "")?;
    let service = desk.clone();
    tokio::spawn(async move {
        node.serve(move |p| {
            let d = service.clone();
            async move {
                match p.accept() {
                    Ok((peer, req)) => d
                        .dispatch(peer, req)
                        .await
                        .unwrap_or(Reply::Rejected(Reject::Uncertain)),
                    Err(r) => Reply::Rejected(r),
                }
            }
        })
        .await;
    });
    let tab = Tab::open(
        home.node(),
        desk.node.clone(),
        desk.clone(),
        &tokio::runtime::Handle::current(),
    )?;
    loop {
        let (stream, _) = tokio::select! {
            incoming = listener.accept()=>incoming?,
            () = desk.shutdown.notified()=>{
                tab.keep();
                desk.node.close().await;
                return Ok(());
            }
        };
        if !stream
            .peer_cred()
            .is_ok_and(|cred| cred.uid() == rustix::process::geteuid().as_raw())
        {
            continue;
        }
        let d = desk.clone();
        let tab = tab.clone();
        tokio::spawn(async move {
            let mut w = BufReader::new(stream);
            if let Err(e) = d.client(&mut w, &tab).await {
                let _ = write(&mut w, json!({"error":e.to_string()})).await;
            }
        });
    }
}

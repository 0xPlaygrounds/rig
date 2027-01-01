//! CI crossing: one router per disposable home, isolated Iroh discovery.
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    response::Html,
    routing::{get, post},
};
use iroh::address_lookup::memory::MemoryLookup;
use rig_nodes::{Op, PairedNode, Reject, Reply, Request, SessionRow, Target};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::PathBuf,
    process::{Command, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
    sync::{Mutex, mpsc, oneshot},
    time::timeout,
};
use uuid::Uuid;

type Wire = BufReader<UnixStream>;
type Work = (String, Request, oneshot::Sender<Reply>);
struct Owner {
    row: SessionRow,
    queue: mpsc::Sender<Work>,
}
/// Whom the companion of this desktop is for. Written by this process alone.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct Pick {
    revision: u64,
    target: Option<Value>,
}
/// What the companion and the session that has the computer are told of each other.
#[derive(Default)]
struct Show {
    companion: Option<Uuid>,
    computer: Option<(Uuid, Value)>,
    /// That one's own fox is gone, or it never had one.
    bare: bool,
}
struct Desk {
    pick: Mutex<Pick>,
    show: Mutex<Show>,
    news: tokio::sync::watch::Sender<u64>,
    node: PairedNode,
    dir: PathBuf,
    owners: Mutex<BTreeMap<String, Owner>>,
    start: Mutex<()>,
}
async fn read(w: &mut Wire) -> Result<Value> {
    let mut s = String::new();
    w.take(544 * 1024).read_line(&mut s).await?;
    ensure!(s.ends_with('\n'), "short frame");
    Ok(serde_json::from_str(&s)?)
}
async fn write(w: &mut Wire, v: Value) -> Result<()> {
    w.get_mut().write_all(format!("{v}\n").as_bytes()).await?;
    Ok(())
}
fn safe(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
impl Desk {
    fn publish(&self, session: &str, agent: &str) -> Result<()> {
        self.node.publish(Target {
            node: self.node.id(),
            session: session.into(),
            agent: agent.into(),
        })
    }
    async fn launch(&self, peer: &str, op: &Op) -> Result<Reply> {
        let Op::Start { id, folder, resume } = op else {
            anyhow::bail!("not start")
        };
        ensure!(
            safe(id) && safe(folder) && safe(peer) && resume.as_deref().is_none_or(safe),
            "bad name"
        );
        let _guard = self.start.lock().await;
        let key = self.dir.join(format!("start-{peer}-{id}"));
        if key.try_exists()? {
            let previous: Value = serde_json::from_slice(&fs::read(key)?)?;
            return Ok(if previous.get("op") == Some(&json!(op)) {
                Reply::Starting
            } else {
                Reply::Rejected(Reject::Conflict)
            });
        }
        let work = PathBuf::from(env::var_os("CROSS_WORK").context("work")?).join(folder);
        fs::create_dir_all(&work)?;
        ensure!(work.symlink_metadata()?.is_dir(), "not directory");
        let run = Uuid::new_v4().to_string();
        let mut cmd = Command::new(env::var_os("CROSS_RIG").context("launcher")?);
        cmd.current_dir(work)
            .process_group(0)
            .stdin(Stdio::null())
            .env("CROSS_START", id)
            .env("CROSS_RUN", &run)
            .env("CROSS_NODE", self.node.id())
            .arg("--node-owner");
        if let Some(saved) = resume {
            cmd.arg("-r").arg(saved);
        }
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        writeln!(tmp, "{}", json!({"op":op,"run":run}))?;
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(key)?;
        fs::File::open(&self.dir)?.sync_all()?;
        let mut child = cmd.spawn()?;
        std::thread::spawn(move || {
            eprintln!("launcher {} exit {:?}", child.id(), child.wait());
        });
        Ok(Reply::Starting)
    }
    async fn dispatch(&self, peer: String, req: Request) -> Result<Reply> {
        ensure!(req.target.node == self.node.id(), "wrong node");
        match &req.op {
            Op::Sessions => {
                return Ok(Reply::Sessions(
                    self.owners
                        .lock()
                        .await
                        .values()
                        .map(|o| o.row.clone())
                        .collect(),
                ));
            }
            Op::Start { .. } => return self.launch(&peer, &req.op).await,
            _ => {}
        }
        let queue = self
            .owners
            .lock()
            .await
            .get(&req.target.session)
            .map(|o| o.queue.clone());
        let Some(queue) = queue else {
            return Ok(Reply::Rejected(Reject::Missing));
        };
        let (tx, rx) = oneshot::channel();
        if queue.try_send((peer, req, tx)).is_err() {
            return Ok(Reply::Rejected(Reject::Busy));
        }
        Ok(timeout(Duration::from_secs(8), rx).await??)
    }
    async fn call(&self, mut value: Value) -> Result<Value> {
        let session = value.get_mut("session").context("session")?.take();
        let agent = value.get_mut("agent").context("agent")?.take();
        let node = value.get_mut("node").context("node")?.take();
        let op = value.get_mut("op").context("op")?.take();
        let mut request: Request = serde_json::from_value(
            json!({"target":{"node":node,"session":session,"agent":agent},"op":op}),
        )?;
        let answer = if request.target.node == "local" {
            request.target.node = self.node.id();
            self.dispatch(self.node.id(), request).await?
        } else {
            let link = self
                .node
                .link_to(&request.target.node)
                .context("not connected")?;
            request.target.node = link.peer();
            link.request(request).await?
        };
        Ok(json!(answer))
    }
    /// Turns the companion to `target`, if nobody did since `revision`.
    async fn turn(&self, revision: u64, target: Option<Value>) -> Result<Value> {
        let mut pick = self.pick.lock().await;
        ensure!(pick.revision == revision, "changed");
        let next = Pick {
            revision: revision + 1,
            target,
        };
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        write!(tmp, "{}", json!(next))?;
        tmp.as_file().sync_all()?;
        tmp.persist(self.dir.join("pick"))?;
        *pick = next;
        self.news.send_modify(|at| *at += 1);
        Ok(json!({"revision":pick.revision}))
    }
    /// The companion, for as long as it is connected: each line is all it has to know.
    async fn companion(&self, w: &mut Wire) -> Result<()> {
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
                let pick = self.pick.lock().await.clone();
                let mood = self
                    .show
                    .lock()
                    .await
                    .computer
                    .as_ref()
                    .map(|it| it.1.clone());
                write(w, json!({"pick":pick,"computer":mood})).await?;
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
    async fn computer(&self, w: &mut Wire) -> Result<()> {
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
    async fn owner(&self, w: &mut Wire, row: SessionRow) -> Result<()> {
        let id = row.id.clone();
        let first = row.agents.iter().find(|it| it.agent != "orchestrator");
        // The first ordinary agent, where nobody ever picked one.
        if let Some(first) = first {
            let target = json!({"node":"local","session":id,"agent":first.agent});
            let _ = self.turn(0, Some(target)).await;
        }
        self.publish(&id, "")?;
        for a in &row.agents {
            self.publish(&id, &a.agent)?;
        }
        let (queue, mut rx) = mpsc::channel(8);
        let handle = queue.clone();
        self.owners
            .lock()
            .await
            .insert(id.clone(), Owner { row, queue });
        let result = async {
            loop {
                tokio::select! {
                    _=w.fill_buf()=>break,
                    job=rx.recv()=>{
                        let Some((peer,req,answer))=job else {break};
                        write(w,json!([peer,req])).await?;
                        let reply=serde_json::from_value(read(w).await?)?;
                        if let Reply::Agent(made) = &reply {
                            self.publish(&id, &made.agent)?;
                            if let Some(owner) = self.owners.lock().await.get_mut(&id)
                                && !owner.row.agents.iter().any(|it| it.agent == made.agent)
                            {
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
    async fn client(&self, w: &mut Wire) -> Result<()> {
        let v = read(w).await?;
        let response = if let Some(row) = v.get("owner") {
            return self.owner(w, serde_json::from_value(row.clone())?).await;
        } else if v.get("companion").is_some() {
            return self.companion(w).await;
        } else if v.get("computer").is_some() {
            return self.computer(w).await;
        } else if v.get("pick").is_some() {
            json!(*self.pick.lock().await)
        } else if let Some(set) = v.get("set_pick") {
            let revision = set.get("revision").and_then(Value::as_u64);
            let target = set.get("target").filter(|it| !it.is_null()).cloned();
            self.turn(revision.context("revision")?, target).await?
        } else if let Some(call) = v.get("call") {
            self.call(call.clone()).await?
        } else if v.get("status").is_some() {
            json!({"id":self.node.id(),"peers":self.node.peers(),"pid":std::process::id()})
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
async fn page(d: Arc<Desk>) -> Result<()> {
    let key = Uuid::new_v4().to_string();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/{}", listener.local_addr()?, key);
    let endpoint = format!("/{key}");
    let entry = d.dir.join("page");
    let app = Router::new()
        .route(
            &endpoint,
            get(|| async { Html(include_str!("../../../scripts/daemon/page.html")) }),
        )
        .route(
            &format!("/{key}/call"),
            post(move |Json(q): Json<Value>| {
                let d = d.clone();
                async move {
                    Json(
                        d.call(q)
                            .await
                            .unwrap_or_else(|e| json!({"error":e.to_string()})),
                    )
                }
            }),
        );
    fs::write(entry, url)?;
    axum::serve(listener, app).await?;
    Ok(())
}
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    ensure!(env::var_os("GITHUB_ACTIONS").is_some(), "CI only");
    let dir = PathBuf::from(env::var_os("RIG_HOME").context("home")?).join("node");
    let name = env::var("CROSS_NAME")?;
    let lookup = MemoryLookup::new();
    // Hold the loopback address constant across restart. No public discovery
    // or relay is available to repair a cached path in the isolated lab.
    let port = env::var("CROSS_PORT")?.parse()?;
    let (node, address) = PairedNode::isolated(&dir, &name, port, lookup.clone()).await?;
    eprintln!("{name}: {address:?}");
    let discovery = PathBuf::from(env::var_os("CROSS_LOOKUP").context("lookup")?);
    fs::write(discovery.join(name), serde_json::to_vec(&address)?)?;
    tokio::spawn(async move {
        loop {
            for item in fs::read_dir(&discovery).into_iter().flatten().flatten() {
                if let Ok(bytes) = fs::read(item.path())
                    && let Ok(addr) = serde_json::from_slice::<iroh::EndpointAddr>(&bytes)
                {
                    lookup.add_endpoint_info(addr);
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });
    let socket = dir.join("control.sock");
    if socket.try_exists()? {
        fs::remove_file(&socket)?;
    }
    let listener = UnixListener::bind(&socket)?;
    fs::set_permissions(socket, fs::Permissions::from_mode(0o600))?;
    let pick = match fs::read(dir.join("pick")) {
        Ok(bytes) => serde_json::from_slice(&bytes)?,
        Err(_) => Pick::default(),
    };
    let desk = Arc::new(Desk {
        pick: Mutex::new(pick),
        show: Mutex::default(),
        news: tokio::sync::watch::channel(0).0,
        node: node.clone(),
        dir,
        owners: Mutex::default(),
        start: Mutex::new(()),
    });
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
    tokio::spawn(page(desk.clone()));
    loop {
        let (stream, _) = listener.accept().await?;
        let d = desk.clone();
        tokio::spawn(async move {
            let mut w = BufReader::new(stream);
            if let Err(e) = d.client(&mut w).await {
                let _ = write(&mut w, json!({"error":e.to_string()})).await;
            }
        });
    }
}

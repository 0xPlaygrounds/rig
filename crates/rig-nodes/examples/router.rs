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
struct Desk {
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
    async fn owner(&self, w: &mut Wire, row: SessionRow) -> Result<()> {
        let id = row.id.clone();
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
        } else if let Some(call) = v.get("call") {
            self.call(call.clone()).await?
        } else if v.get("status").is_some() {
            json!({"id":self.node.id(),"peers":self.node.peers(),"pid":std::process::id(),"outgoing":self.node.status()?})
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
    if let Some(path) = env::var_os("CROSS_TRACE") {
        tracing_subscriber::fmt()
            .with_env_filter("iroh::socket::remote_map::remote_state=trace,iroh::_events=debug")
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(fs::File::create(path)?))
            .init();
    }
    let lookup = MemoryLookup::new();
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
                    let _ = lookup.set_endpoint_info(addr);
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
    let desk = Arc::new(Desk {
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

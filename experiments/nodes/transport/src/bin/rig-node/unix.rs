use anyhow::{Context, Result, bail, ensure};
use console::Term;
use rig_nodes_transport::{PAIRING_DEFAULT, PairedNode, Reject, Reply};
use rustix::process::geteuid;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::ErrorKind,
    os::unix::fs::FileTypeExt,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
    time::timeout,
};

const LIMIT: Duration = Duration::from_secs(40);

#[derive(Serialize, Deserialize)]
enum Command {
    Run,
    Invite(String),
    Pair(String, String),
    Unpair(String),
    Peers,
}

impl Command {
    fn parse() -> Result<Self> {
        let args: Vec<_> = env::args().skip(1).collect();
        Ok(match args.as_slice() {
            [op] if op == "run" => Self::Run,
            [op] if op == "peers" => Self::Peers,
            [op, name] if op == "unpair" => Self::Unpair(name.clone()),
            [op, flag, name] if flag == "--name" && (op == "invite" || op == "pair") => {
                let term = Term::stderr();
                ensure!(term.is_term(), "pair at a private terminal");
                term.write_line(PAIRING_DEFAULT)?;
                if op == "invite" {
                    Self::Invite(name.clone())
                } else {
                    term.write_str("Paste the code: ")?;
                    Self::Pair(name.clone(), term.read_secure_line()?.trim().to_owned())
                }
            }
            _ => bail!(
                "usage: rig-node invite --name NAME | pair --name NAME | run | peers | unpair NAME"
            ),
        })
    }

    fn name(&self) -> Option<&str> {
        match self {
            Self::Invite(name) | Self::Pair(name, _) => Some(name),
            _ => None,
        }
    }

    async fn apply(self, node: &PairedNode) -> Result<String> {
        ensure!(
            self.name().is_none_or(|name| name == node.name()),
            "local name mismatch"
        );
        match self {
            Self::Run => Ok(format!("Serving {}", node.name())),
            Self::Invite(_) => {
                node.online().await?;
                Ok(format!(
                    "One use, expires in ten minutes:\n{}",
                    node.invite()?
                ))
            }
            Self::Pair(_, code) => {
                let name = node
                    .pair(&code)
                    .await
                    .ok()
                    .context("pairing failed; check peers on both machines before retrying")?;
                Ok(format!("Paired with {name}"))
            }
            Self::Unpair(name) => {
                node.unpair(&name)?;
                Ok("Local pin removed and links closed".into())
            }
            Self::Peers => {
                let mut out = node.name();
                for (name, live) in node.peers() {
                    let state = if live { "connected" } else { "disconnected" };
                    out.push_str(&format!("\n{name}: {state}"));
                }
                Ok(out)
            }
        }
    }
}

fn same_user(socket: &UnixStream) -> Result<()> {
    ensure!(
        socket.peer_cred()?.uid() == geteuid().as_raw(),
        "wrong user"
    );
    Ok(())
}

async fn control(mut socket: UnixStream, node: &PairedNode) -> Result<()> {
    same_user(&socket)?;
    let mut bytes = Vec::new();
    (&mut socket).take(513).read_to_end(&mut bytes).await?;
    ensure!(bytes.len() <= 512, "oversized control request");
    let command: Command = serde_json::from_slice(&bytes)
        .ok()
        .context("invalid command")?;
    let result = command.apply(node).await.ok();
    socket.write_all(&serde_json::to_vec(&result)?).await?;
    socket.shutdown().await?;
    Ok(())
}

async fn send(mut socket: UnixStream, command: Command) -> Result<()> {
    same_user(&socket)?;
    socket.write_all(&serde_json::to_vec(&command)?).await?;
    socket.shutdown().await?;
    let mut bytes = Vec::new();
    socket.take(4096).read_to_end(&mut bytes).await?;
    let reply: Option<String> = serde_json::from_slice(&bytes)
        .ok()
        .context("invalid reply")?;
    Term::stderr()
        .write_line(&reply.context("command refused; check the machine names and pins")?)?;
    Ok(())
}

async fn serve(dir: &Path, path: &Path, command: Command) -> Result<()> {
    let node = PairedNode::open(dir, command.name()).await?;
    if let Ok(meta) = path.symlink_metadata() {
        ensure!(meta.file_type().is_socket(), "control path in use");
        fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path)?;
    let endpoint = node.clone();
    let task = tokio::spawn(async move {
        endpoint
            .serve(
                |_| async { Reply::Rejected(Reject::Missing) },
                |_| async { Err(Reject::Missing) },
            )
            .await;
    });
    Term::stderr().write_line(&command.apply(&node).await?)?;
    eprintln!("Node running in the foreground. Ctrl-C stops this process.");
    loop {
        tokio::select! {
            interrupted = tokio::signal::ctrl_c() => {
                interrupted?;
                break;
            }
            accepted = listener.accept() => {
                let (socket, _) = accepted?;
                let _ = timeout(LIMIT, control(socket, &node)).await;
            }
        }
    }
    node.close().await;
    task.await?;
    fs::remove_file(path)?;
    Ok(())
}

pub(super) async fn run() -> Result<()> {
    let command = Command::parse()?;
    let dir = env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| {
            env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
                .map(|home| home.join(".local/state"))
        })
        .context("missing user state directory")?
        .join("rig-node");
    let path = dir.join("control.sock");
    match UnixStream::connect(&path).await {
        Ok(socket) => {
            ensure!(!matches!(command, Command::Run), "node already running");
            timeout(LIMIT, send(socket, command)).await?
        }
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            match command {
                Command::Unpair(name) => PairedNode::unpair_stopped(&dir, &name),
                Command::Peers => bail!("node is not running"),
                _ => serve(&dir, &path, command).await,
            }
        }
        Err(err) => Err(err.into()),
    }
}

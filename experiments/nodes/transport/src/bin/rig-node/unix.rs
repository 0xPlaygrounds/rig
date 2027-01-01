use anyhow::{Context, Result, bail, ensure};
use console::Term;
use rig_nodes_transport::{PAIRING_DEFAULT, PairedNode, Reject, Reply};
use rustix::process::geteuid;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{ErrorKind, IsTerminal},
    os::unix::fs::FileTypeExt,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
    time::timeout,
};
use zeroize::Zeroizing;

const LIMIT: Duration = Duration::from_secs(840);

#[derive(Serialize, Deserialize)]
enum Command {
    Run,
    Invite(String),
    Pair(String),
    Unpair(String),
    Status,
}

impl Command {
    fn parse() -> Result<Self> {
        let args: Vec<_> = env::args().skip(1).collect();
        Ok(match args.as_slice() {
            [op] if op == "run" => Self::Run,
            [op] if op == "status" => Self::Status,
            [op, name] if op == "unpair" => Self::Unpair(name.clone()),
            [op, flag, name] if flag == "--name" && (op == "invite" || op == "pair") => {
                let term = Term::stderr();
                ensure!(
                    term.is_term() && std::io::stdin().is_terminal(),
                    "pair at a private terminal"
                );
                term.write_line(PAIRING_DEFAULT)?;
                if op == "invite" {
                    Self::Invite(name.clone())
                } else {
                    Self::Pair(name.clone())
                }
            }
            _ => bail!(
                "usage: rig-node invite --name NAME | pair --name NAME | run | status | unpair NAME"
            ),
        })
    }

    fn name(&self) -> Option<&str> {
        match self {
            Self::Invite(name) | Self::Pair(name) => Some(name),
            _ => None,
        }
    }

    async fn apply(self, node: &PairedNode, socket: &mut UnixStream) -> Result<String> {
        node.healthy()?;
        ensure!(
            self.name().is_none_or(|name| name == node.name()),
            "local name mismatch"
        );
        match self {
            Self::Run => Ok(format!("Serving {}", node.name())),
            Self::Invite(_) => {
                node.online().await?;
                let (code, check) = node.invite()?;
                write(socket, &code).await?;
                drop(code);
                let check = timeout(Duration::from_secs(600), check)
                    .await
                    .context("invitation expired")??;
                let peer = check.name.clone();
                write(socket, &format!("{peer}: {}", check.words)).await?;
                let yes = socket.read_u8().await? == 1;
                check.confirm(yes).await?;
                Ok(format!("Paired with {peer}"))
            }
            Self::Pair(_) => {
                let code = read(socket).await?;
                let peer = node
                    .pair(code.trim(), async |label: String| {
                        write(socket, &label).await
                    })
                    .await?;
                Ok(format!("Paired with {peer}"))
            }
            Self::Unpair(name) => {
                node.unpair(&name)?;
                Ok("Local pin removed and links closed".into())
            }
            Self::Status => node.status(),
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

async fn write(socket: &mut UnixStream, text: &str) -> Result<()> {
    socket.write_u16(text.len().try_into()?).await?;
    socket.write_all(text.as_bytes()).await?;
    Ok(())
}

async fn read(socket: &mut UnixStream) -> Result<Zeroizing<String>> {
    let size = usize::from(socket.read_u16().await?);
    ensure!(size <= 4096, "oversized control message");
    let mut bytes = Zeroizing::new(vec![0; size]);
    socket.read_exact(&mut bytes).await?;
    let text = std::str::from_utf8(&bytes)
        .ok()
        .context("invalid control message")?;
    Ok(Zeroizing::new(text.to_owned()))
}

async fn reply(socket: &mut UnixStream) -> Result<Zeroizing<String>> {
    let text = read(socket).await?;
    if let Some(error) = text.strip_prefix('!') {
        bail!("{error}");
    }
    Ok(text)
}

async fn control(mut socket: UnixStream, node: &PairedNode) -> Result<()> {
    same_user(&socket)?;
    let message = read(&mut socket).await?;
    let command: Command = serde_json::from_str(&message)
        .ok()
        .context("invalid command")?;
    let result = command.apply(node, &mut socket).await;
    let reply = match node.healthy().and(result) {
        Ok(reply) => reply,
        Err(error) => format!("!{error}"),
    };
    write(&mut socket, &reply).await
}

async fn send(mut socket: UnixStream, command: Command) -> Result<()> {
    same_user(&socket)?;
    let term = Term::stderr();
    write(&mut socket, &serde_json::to_string(&command)?).await?;
    match command {
        Command::Invite(_) => {
            term.write_line("One use, expires in ten minutes:")?;
            term.write_line(reply(&mut socket).await?.as_str())?;
            term.write_line(reply(&mut socket).await?.as_str())?;
            term.write_str("Same name and both words on the other machine? [y/N] ")?;
            let yes = term.read_line()?.trim() == "y";
            socket.write_u8(u8::from(yes)).await?;
        }
        Command::Pair(_) => {
            term.write_str("Paste the code: ")?;
            let code = Zeroizing::new(term.read_secure_line()?);
            write(&mut socket, code.trim()).await?;
            drop(code);
            term.write_line(reply(&mut socket).await?.as_str())?;
        }
        _ => {}
    }
    term.write_line(reply(&mut socket).await?.as_str())?;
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
    let (client, server) = UnixStream::pair()?;
    let mut initial = tokio::spawn(async move { timeout(LIMIT, send(client, command)).await? });
    let mut running = false;
    let mut controls = tokio::task::JoinSet::new();
    let start = |socket| {
        let node = node.clone();
        async move {
            let _ = timeout(LIMIT, control(socket, &node)).await;
        }
    };
    controls.spawn(start(server));
    loop {
        tokio::select! {
            interrupted = tokio::signal::ctrl_c() => {
                interrupted?;
                break;
            }
            result = &mut initial, if !running => {
                result??;
                running = true;
                eprintln!("Node running in the foreground. Ctrl-C stops this process.");
            }
            Some(_) = controls.join_next(), if !controls.is_empty() => {}
            accepted = listener.accept(), if controls.len() < 16 => {
                let (socket, _) = accepted?;
                controls.spawn(start(socket));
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
                Command::Status => {
                    eprintln!("{}", PairedNode::status_stopped(&dir)?);
                    Ok(())
                }
                _ => serve(&dir, &path, command).await,
            }
        }
        Err(err) => Err(err.into()),
    }
}

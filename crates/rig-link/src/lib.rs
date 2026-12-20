#![cfg(unix)]

//! An iroh daemon for forwarding opaque streams to local Unix sockets.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! rig_link::run()
//! # }
//! ```

mod access;
mod daemon;
mod wire;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    env,
    io::{BufRead, IsTerminal},
    path::PathBuf,
};
use tokio::{
    io::{self, BufReader},
    net::UnixStream,
};
use wire::Control;

#[derive(Clone, Copy)]
enum Relay {
    Default,
    None,
}

const USAGE: &str = "Usage: rig-link serve [--name ALIAS] [--relay default|none]
       rig-link id | invite | peers | services PEER | revoke ALIAS
       rig-link join TICKET|- [--name ALIAS]  (- reads one line from a pipe or file)
       rig-link connect PEER SERVICE";

/// Runs `rig-link` with the process arguments and `RIG_HOME`.
/// Returns command, transport or configuration errors. Call outside a Tokio runtime.
pub fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let dir = env::var_os("RIG_HOME")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|p| p.join(".rig")))
        .context("cannot determine RIG_HOME")?
        .join("link");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let result = runtime.block_on(execute(dir, &args));
    // A blocking stdin read may still be pending when the remote closes.
    runtime.shutdown_background();
    result
}

fn read_invitation(input: impl BufRead) -> Result<String> {
    let line = input
        .take(wire::MAX_LINE)
        .lines()
        .next()
        .context("missing invitation")??;
    ensure!((line.len() as u64) < wire::MAX_LINE, "oversized invitation");
    ensure!(
        !line.is_empty()
            && line
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid invitation"
    );
    Ok(line)
}

async fn execute(dir: PathBuf, args: &[String]) -> Result<()> {
    let mut args = args.iter().map(String::as_str);
    let command = args.next().context(USAGE)?;
    let mut value = || args.next().context(USAGE).map(str::to_owned);
    let mut request = match command {
        "--help" | "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        "serve" => {
            let mut name = None;
            let mut relay = Relay::Default;
            while let Some(flag) = args.next() {
                match (flag, args.next()) {
                    ("--name", Some(s)) => name = Some(s.to_owned()),
                    ("--relay", Some("none")) => relay = Relay::None,
                    ("--relay", Some("default")) => relay = Relay::Default,
                    _ => anyhow::bail!(USAGE),
                }
            }
            return daemon::serve(dir, name, relay).await;
        }
        "id" => {
            ensure!(args.next().is_none(), USAGE);
            println!("{}", access::key(&dir)?.public());
            return Ok(());
        }
        "invite" => Control::Invite {},
        "join" => {
            let ticket = value()?;
            let name = match args.next() {
                None => None,
                Some("--name") => Some(args.next().context(USAGE)?.to_owned()),
                _ => anyhow::bail!(USAGE),
            };
            Control::Join { ticket, name }
        }
        "peers" => Control::Peers {},
        "services" => Control::Services {
            peer: wire::Target::Alias(value()?),
        },
        "revoke" => Control::Revoke { alias: value()? },
        "connect" => Control::Open {
            peer: wire::Target::Alias(value()?),
            service: value()?,
        },
        _ => anyhow::bail!(USAGE),
    };
    ensure!(args.next().is_none(), USAGE);
    if let Control::Join { ticket, .. } = &mut request
        && ticket == "-"
    {
        let stdin = std::io::stdin();
        ensure!(
            !stdin.is_terminal(),
            "pipe an invitation to rig-link join -"
        );
        *ticket = read_invitation(stdin.lock())?;
    }
    let socket = UnixStream::connect(dir.join("control.sock"))
        .await
        .context("cannot reach rig-link; start rig-link serve")?;
    let (read, mut write) = socket.into_split();
    let mut read = BufReader::new(read);
    wire::write(&mut write, &request).await?;
    let reply = wire::reply(&mut read).await?;
    match request {
        Control::Open { .. } => {
            ensure!(
                reply.get("ok") == Some(&Value::Bool(true)),
                "invalid open reply"
            );
            daemon::bridge(io::stdin(), write, read, io::stdout()).await?;
        }
        Control::Invite {} => println!(
            "{}",
            reply
                .get("ticket")
                .and_then(Value::as_str)
                .context("missing ticket")?
        ),
        _ => println!("{reply}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests;

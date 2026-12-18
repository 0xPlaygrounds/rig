//! `rig-link`: host-side key and access management, and `serve`.

use std::io::Write;
use std::net::SocketAddr;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::access::{AccessList, create_private_dir, load_or_generate_secret, load_secret};
use crate::gateway::list_sessions;
use crate::{Gateway, GatewayConfig, LinkError, PeerKey, SessionLauncher};

const USAGE: &str = "\
usage: rig-link [--sessions DIR] [--link DIR] COMMAND
  init                      create the host key if missing; print its public key
  id                        print the host's public key
  list                      list allowed peers
  allow KEY [ALIAS...]      allow a peer (z-base-32 public key)
  revoke KEY                revoke a peer; a running gateway closes its connections
  sessions                  list live local sessions
  serve [--bind ADDR] [--relay] [--project DIR]... [--pidfile PATH]
                            run the gateway until interrupted
Defaults: $RIG_HOME/native/sessions and $RIG_HOME/native/link ($RIG_HOME defaults to ~/.rig).";

/// `($RIG_HOME or ~/.rig)/native/{sessions,link}`.
pub fn default_dirs() -> Result<(PathBuf, PathBuf), LinkError> {
    let home = match std::env::var_os("RIG_HOME") {
        Some(h) => PathBuf::from(h),
        None => std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".rig"))
            .ok_or_else(|| LinkError::Usage("neither RIG_HOME nor HOME is set".into()))?,
    };
    let native = home.join("native");
    Ok((native.join("sessions"), native.join("link")))
}

/// Runs a `rig-link` command (arguments without the program name) and returns its output.
pub async fn cli(args: Vec<String>) -> Result<String, LinkError> {
    cli_with_launcher(args, None).await
}

/// Like [`cli`], with a launcher for `serve`.
pub async fn cli_with_launcher(
    args: Vec<String>,
    launcher: Option<Arc<dyn SessionLauncher>>,
) -> Result<String, LinkError> {
    cli_with_shutdown(args, launcher, std::future::pending()).await
}

/// Like [`cli_with_launcher`]; `serve` also stops, closing every connection,
/// when `shutdown` resolves. Other commands ignore it.
pub async fn cli_with_shutdown(
    args: Vec<String>,
    launcher: Option<Arc<dyn SessionLauncher>>,
    shutdown: impl std::future::Future<Output = ()>,
) -> Result<String, LinkError> {
    let mut sessions = None;
    let mut link = None;
    let mut args = args.into_iter();
    let mut rest = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sessions" => sessions = Some(PathBuf::from(value(&mut args, "--sessions")?)),
            "--link" => link = Some(PathBuf::from(value(&mut args, "--link")?)),
            "-h" | "--help" | "help" => return Ok(USAGE.into()),
            _ => {
                rest.push(arg);
                rest.extend(args.by_ref());
            }
        }
    }
    let (default_sessions, default_link) = match (&sessions, &link) {
        (Some(_), Some(_)) => (PathBuf::new(), PathBuf::new()),
        _ => default_dirs()?,
    };
    let sessions = sessions.unwrap_or(default_sessions);
    let link = link.unwrap_or(default_link);
    let key_path = link.join("gateway.key");
    let access = || AccessList::load(link.join("allowed_peers"));

    let mut rest = rest.into_iter();
    let command = rest.next().unwrap_or_default();
    let args: Vec<String> = rest.collect();
    match (command.as_str(), args.as_slice()) {
        ("init", []) => Ok(PeerKey(load_or_generate_secret(&key_path)?.public()).to_string()),
        ("id", []) => Ok(PeerKey(load_secret(&key_path)?.public()).to_string()),
        ("list", []) => Ok(access()?
            .peers()
            .into_iter()
            .map(|(k, a)| match a {
                Some(a) => format!("{k} {a}"),
                None => k.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n")),
        ("allow", [key, alias @ ..]) => {
            let key: PeerKey = key.parse()?;
            let alias = (!alias.is_empty()).then(|| alias.join(" "));
            access()?.allow(key, alias)?;
            Ok(format!("allowed {key}"))
        }
        ("revoke", [key]) => {
            let key: PeerKey = key.parse()?;
            Ok(if access()?.revoke(&key)? {
                format!("revoked {key}")
            } else {
                format!("{key} was not allowed")
            })
        }
        ("sessions", []) => Ok(list_sessions(&sessions)
            .await?
            .into_iter()
            .map(|s| s.id.to_string())
            .collect::<Vec<_>>()
            .join("\n")),
        ("serve", flags) => {
            let mut config = GatewayConfig::new(link, sessions);
            config.launcher = launcher;
            let mut pidfile: Option<PathBuf> = None;
            let mut flags = flags.iter().cloned();
            while let Some(flag) = flags.next() {
                match flag.as_str() {
                    "--relay" => config.relay = true,
                    "--bind" => {
                        let addr = value(&mut flags, "--bind")?;
                        config.bind = Some(
                            addr.parse::<SocketAddr>()
                                .map_err(|e| LinkError::Usage(format!("--bind {addr}: {e}")))?,
                        );
                    }
                    "--project" => config
                        .allowed_projects
                        .push(PathBuf::from(value(&mut flags, "--project")?)),
                    "--pidfile" => pidfile = Some(PathBuf::from(value(&mut flags, "--pidfile")?)),
                    other => {
                        return Err(LinkError::Usage(format!("unknown flag {other}\n{USAGE}")));
                    }
                }
            }
            let gateway = Gateway::start(config).await?;
            let _pid_guard = match pidfile {
                Some(path) => Some(PidFileGuard::write(path)?),
                None => None,
            };
            let addrs: Vec<String> = gateway
                .local_addr()
                .ip_addrs()
                .map(ToString::to_string)
                .collect();
            println!("rig-link serving {} on {}", gateway.id(), addrs.join(" "));
            let _ = std::io::stdout().flush();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = terminate_signal() => {}
                () = gateway.closed() => {}
                () = shutdown => {}
            }
            gateway.shutdown().await;
            Ok("stopped".into())
        }
        _ => Err(LinkError::Usage(USAGE.into())),
    }
}

fn value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, LinkError> {
    args.next()
        .ok_or_else(|| LinkError::Usage(format!("{flag} needs a value")))
}

async fn terminate_signal() {
    #[cfg(unix)]
    {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sig.recv().await;
            return;
        }
    }
    std::future::pending::<()>().await;
}

struct PidFileGuard {
    path: PathBuf,
    pid: u32,
}

impl PidFileGuard {
    fn write(path: PathBuf) -> Result<Self, LinkError> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            create_private_dir(parent)?;
        }
        let pid = std::process::id();
        let tmp = path.with_extension(format!("pid.{pid}.tmp"));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        writeln!(file, "{pid}")?;
        file.sync_all()?;
        std::fs::rename(&tmp, &path)?;
        Ok(Self { path, pid })
    }
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        remove_pidfile_if_owned(&self.path, self.pid);
    }
}

fn remove_pidfile_if_owned(path: &Path, pid: u32) {
    if let Ok(text) = std::fs::read_to_string(path)
        && text.trim().parse::<u32>().ok() == Some(pid)
    {
        let _ = std::fs::remove_file(path);
    }
}

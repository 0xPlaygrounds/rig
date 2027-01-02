//! Local clients of the per-user node. Only `serve` owns the links.
mod daemon;
mod foxes;
mod held;
mod remote;
mod script;
pub(crate) use held::{UNATTENDED, channel, enable_input, launch, view_control};
mod tab;
#[cfg(test)]
mod tests;

use crate::run::{ask_secret, refused};
use rig_harness_protocol::{
    DescribedSecret, Home, config, fs,
    launch::{Launch, Purpose},
};
use rig_nodes::{PairedNode, SessionRow};
use serde_json::{Value, json};
use std::{
    error::Error,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::{net::UnixStream, process::CommandExt},
    process::{Command, ExitCode, Stdio},
    time::{Duration, Instant},
};

pub(crate) const USAGE: &str =
    "Usage: rig node serve | shutdown | status | attach [ID|NAME] | stop ID|NAME [--yes] | open [--built-in] | invite | pair | unpair <name>
  serve     Run this user's node in the foreground. Sessions reconnect on restart.
  attach    Return to a local session by id, name or numbered list.
  attach --node MACHINE [SESSION [AGENT]]  Open a paired conversation here.
  json [--node MACHINE] list | start FOLDER [--model VENDOR/MODEL]
                        | send SESSION TEXT [AGENT]
                        | wait SESSION MESSAGE_ID [AGENT] | stop SESSION --yes
                        | call SESSION [AGENT] (JSON request on stdin)
  status    Show the node, sessions and pairings.
  stop      Stop just that session after confirmation.
  shutdown  Disconnect the node without stopping its sessions.
  open      Open the session page in your browser. This also starts the node.
  invite    Show a one-time code for another machine.
  pair      Enter a code from the other machine.
  unpair    Remove the named machine and fence its waiting messages.
";

pub(super) fn enabled(home: &Home) -> Result<bool, Box<dyn Error>> {
    Ok(config::chosen(home)?
        .on
        .iter()
        .any(|name| name == "rig_node::RigNodePlugin"))
}

/// Move a detached child out of the terminal's systemd unit before it starts work.
#[cfg(target_os = "linux")]
pub(crate) fn scope(launch: &Launch, kind: &str) {
    if let Err(why) = enter_scope(launch, kind) {
        eprintln!("warning: running the {kind} without a separate systemd scope: {why}");
    }
}

/// Linux reports PID zero when the peer belongs to an outer PID namespace.
/// Never pass an inner PID to that manager: it could name an unrelated process.
#[cfg(target_os = "linux")]
fn visible_peer(bus: &UnixStream) -> io::Result<bool> {
    use std::os::fd::AsRawFd;
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut size = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: both outputs are valid for the lengths supplied, and bus owns the fd.
    let result = unsafe {
        libc::getsockopt(
            bus.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &raw mut size,
        )
    };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(cred.pid > 0)
}

#[cfg(target_os = "linux")]
fn enter_scope(launch: &Launch, kind: &str) -> io::Result<()> {
    let uid = rustix::process::geteuid().as_raw();
    let group = || fs::read_to_string("/proc/self/cgroup");
    let manager = format!("/user@{uid}.service/");
    if !group().is_ok_and(|path| path.contains(&manager)) {
        return Ok(());
    }
    let bus = format!("/run/user/{uid}/bus");
    if !visible_peer(&UnixStream::connect(&bus)?)? {
        return Err(io::Error::other(
            "the user bus is outside this PID namespace",
        ));
    }
    let unit = format!("rig-{kind}-{}.scope", uuid::Uuid::new_v4());
    // Keep the original PID, environment and holder handshake descriptors. Only
    // the PID goes to the user manager, not the launcher's environment.
    let result = launch
        .build_child(Purpose::Busctl)
        .env_clear()
        .args([
            &format!("--address=unix:path={bus}"),
            "--timeout=4s",
            "call",
            "org.freedesktop.systemd1",
            "/org/freedesktop/systemd1",
            "org.freedesktop.systemd1.Manager",
            "StartTransientUnit",
            "ssa(sv)a(sa(sv))",
            &unit,
            "fail",
            "1",
            "PIDs",
            "au",
            "1",
            &std::process::id().to_string(),
            "0",
        ])
        .stdin(Stdio::null())
        .output()?;
    if !result.status.success() {
        return Err(io::Error::other(
            String::from_utf8_lossy(&result.stderr).into_owned(),
        ));
    }
    // StartTransientUnit returns a job path, not confirmation of the move.
    let began = Instant::now();
    while !group()?.contains(&unit) {
        if began.elapsed() >= Duration::from_secs(4) {
            return Err(io::Error::other(
                "systemd did not move Rig into its own scope",
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

fn detach(cmd: &mut Command) {
    cmd.stdin(Stdio::null()).stdout(Stdio::null());
    // SAFETY: setsid is async-signal-safe and this closure takes no locks.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
}

fn send(w: &mut BufReader<UnixStream>, value: Value) -> io::Result<()> {
    writeln!(w.get_mut(), "{value}")
}
fn read(w: &mut BufReader<UnixStream>) -> io::Result<Value> {
    let mut line = String::new();
    w.take(544 * 1024).read_line(&mut line)?;
    if !line.ends_with('\n') {
        return Err(io::Error::other("node closed the connection"));
    }
    let v: Value = serde_json::from_str(&line)?;
    if let Some(error) = v.get("error").and_then(Value::as_str) {
        return Err(io::Error::other(error.to_owned()));
    }
    Ok(v)
}
fn request(home: &Home, v: Value) -> io::Result<(BufReader<UnixStream>, Value)> {
    let mut w = BufReader::new(UnixStream::connect(home.node_socket())?);
    w.get_ref()
        .set_read_timeout(Some(Duration::from_secs(15)))?;
    send(&mut w, v)?;
    let reply = read(&mut w)?;
    Ok((w, reply))
}
fn absent(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
    )
}

fn compatible(message: &Value) -> bool {
    message.get("protocol").and_then(Value::as_u64) == Some(1)
}

pub(super) fn ensure(launch: &Launch) -> io::Result<()> {
    let home = &launch.home();
    let mut child: Option<(std::process::Child, std::fs::File)> = None;
    let began = Instant::now();
    loop {
        match request(home, json!({"status":true})) {
            Ok((_, v)) if compatible(&v) => {
                if let Some((_, file)) = &child {
                    let warning = diagnostic(file);
                    if warning.starts_with("warning:") {
                        eprintln!("{warning}");
                    }
                }
                return Ok(());
            }
            Ok(_) => return Err(io::Error::other("incompatible node protocol")),
            Err(e) if absent(&e) && began.elapsed() < Duration::from_secs(10) => {}
            Err(e) => return Err(e),
        }
        if let Some((process, file)) = &mut child {
            // A concurrent launch can lose the lock just before the winner binds.
            if let Some(status) = process.try_wait()?
                && began.elapsed() >= Duration::from_millis(500)
            {
                return Err(io::Error::other(format!(
                    "node exited ({status}): {}",
                    diagnostic(file)
                )));
            }
        } else {
            let mut cmd = launch.build_child(Purpose::Node);
            detach(&mut cmd);
            // Do not keep the caller's terminal open or leave the daemon writing to a dead pipe.
            let file = tempfile::tempfile()?;
            cmd.stderr(file.try_clone()?);
            child = Some((cmd.args(["node", "--detached"]).spawn()?, file));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn diagnostic(file: &std::fs::File) -> String {
    use std::os::unix::fs::FileExt;
    let mut text = [0; 4096];
    let n = file.read_at(&mut text, 0).unwrap_or_default();
    String::from_utf8_lossy(text.get(..n).unwrap_or_default())
        .trim()
        .to_owned()
}

fn version_notice(machine: &str, here: &str, there: Option<&str>) -> Option<String> {
    match there {
        Some(version) if version == here => None,
        Some(version) => Some(format!(
            "{machine} runs Rig {version}, this node runs {here}. Some commands may need both machines updated."
        )),
        None => Some(format!(
            "{machine} did not report its Rig version. It may be older or unreachable."
        )),
    }
}

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    match words {
        ["json", args @ ..] => println!("{}", script::run(launch, args)?),
        ["attach", "--node", machine, rest @ ..] if rest.len() <= 2 => {
            return remote::attach(launch, machine, rest);
        }
        ["attach"] | ["attach", _] => return held::choose(launch, words.get(1).copied()),
        ["serve" | "--detached"] => {
            #[cfg(target_os = "linux")]
            if words == ["--detached"] {
                scope(launch, "node");
            }
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(daemon::serve(launch))
                .map_err(|why| format!("{why:#}"))?;
        }
        ["status"] => match request(&home, json!({"status":true,"versions":true})) {
            Ok((_, v)) => {
                println!(
                    "Node {}: {}",
                    v.get("pid")
                        .and_then(Value::as_u64)
                        .ok_or("missing daemon PID")?,
                    v.get("status")
                        .and_then(Value::as_str)
                        .ok_or("missing node status")?
                );
                if v.get("version").and_then(Value::as_str) != Some(crate::LONG_VERSION) {
                    println!(
                        "The local node may be from an older build. Restart it to use this launcher’s version."
                    );
                }
                let rows = sessions(&home)?;
                for (row, name) in rows.iter().zip(SessionRow::names(&rows)) {
                    let why = row
                        .why
                        .as_ref()
                        .map(|why| format!(", {why}"))
                        .unwrap_or_default();
                    println!("{name}: {} agents{why}", row.agents.len());
                }
            }
            Err(e) if absent(&e) => println!(
                "Stopped. {}",
                PairedNode::status_stopped(&home.node()).map_err(|e| e.to_string())?
            ),
            Err(e) => return Err(e.into()),
        },
        ["shutdown"] => {
            request(&home, json!({"shutdown":true}))?;
        }
        ["stop", id] | ["stop", id, "--yes"] => {
            let rows = sessions(&home)?;
            let row = find(&rows, id).ok_or("no such session")?;
            if words.len() == 2 {
                if !launch.terminal {
                    return Ok(refused("use --yes to stop without a terminal"));
                }
                eprint!("Stop {id} and any work in progress? [y/N] ");
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                if !answer.trim().eq_ignore_ascii_case("y") {
                    return Ok(refused("not stopped"));
                }
            }
            let op = rig_nodes::Op::Stop {
                id: uuid::Uuid::new_v4().to_string(),
                incarnation: row.incarnation.clone(),
            };
            if local(&home, &row.id, op)? != rig_nodes::Reply::Stopping {
                return Err("not stopped".into());
            }
            println!("Stopping {id}.");
        }
        ["unpair", name] => match request(&home, json!({"unpair":name})) {
            Ok(_) => println!("{name} removed. Waiting messages are fenced."),
            Err(e) if absent(&e) => {
                PairedNode::unpair_stopped(&home.node(), name).map_err(|e| e.to_string())?
            }
            Err(e) => return Err(e.into()),
        },
        ["open"] | ["open", "--built-in"] => {
            ensure(launch)?;
            let (_, v) = request(
                &home,
                json!({"open":if words.len()==2 {"built-in"}else{"current"}}),
            )?;
            let file = v.as_str().ok_or("missing page file")?;
            if !launch
                .build_child(Purpose::Browser)
                .arg(file)
                .spawn()
                .and_then(|mut p| p.wait())
                .is_ok_and(|s| s.success())
            {
                println!("Open this file in your browser within a minute:\n{file}");
            }
        }
        ["invite" | "pair"] if !launch.terminal => return Ok(refused("pair at a terminal")),
        ["invite"] => {
            ensure(launch)?;
            let (mut w, code) = request(&home, json!({"invite":true}))?;
            println!(
                "Enter on the other machine with rig node pair:\n{}",
                code.as_str().ok_or("no code")?
            );
            w.get_ref()
                .set_read_timeout(Some(Duration::from_secs(600)))?;
            let label = read(&mut w)?;
            print!(
                "{}\nSame name and words? [y/N] ",
                label.as_str().ok_or("no label")?
            );
            io::stdout().flush()?;
            let mut answer = String::new();
            io::stdin().read_line(&mut answer)?;
            send(&mut w, json!(answer.trim().eq_ignore_ascii_case("y")))?;
            read(&mut w)?;
        }
        ["pair"] => {
            ensure(launch)?;
            let secret = DescribedSecret {
                name: "not shown as you type".into(),
                help: "The other machine's code".into(),
            };
            let code = ask_secret(launch, &secret)?.ok_or("stopped")?;
            let (mut w, label) = request(&home, json!({"pair":code.trim()}))?;
            println!(
                "Compare on the other machine: {}",
                label.as_str().ok_or("no label")?
            );
            w.get_ref()
                .set_read_timeout(Some(Duration::from_secs(180)))?;
            read(&mut w)?;
        }
        _ => return Ok(refused(USAGE)),
    }
    Ok(ExitCode::SUCCESS)
}

fn local(home: &Home, session: &str, op: rig_nodes::Op) -> io::Result<rig_nodes::Reply> {
    let (_, v) = request(
        home,
        json!({"call":{"node":"local","session":session,"agent":"","op":op}}),
    )?;
    Ok(serde_json::from_value(v)?)
}

/// The one of `rows` with this id, or that is shown by this name.
fn find<'a>(rows: &'a [SessionRow], wanted: &str) -> Option<&'a SessionRow> {
    if let Some(row) = rows.iter().find(|row| row.id == wanted) {
        return Some(row);
    }
    let mut matches = rows
        .iter()
        .zip(SessionRow::names(rows))
        .filter(|(_, name)| name == wanted);
    let (row, _) = matches.next()?;
    matches.next().is_none().then_some(row)
}

/// Keeps why a session that the node started ended, for whoever asked for it.
pub(crate) fn ended(
    home: &Home,
    result: Result<ExitCode, Box<dyn Error>>,
) -> Result<ExitCode, Box<dyn Error>> {
    if std::env::var_os("RIG_NODE_START").is_some()
        && let Ok(run) = std::env::var("RIG_NODE_RUN")
    {
        let why = match &result {
            Ok(_) => {
                "It ended before it was ready. Start rig in that folder to see why.".to_owned()
            }
            Err(why) => why.to_string().chars().take(2000).collect(),
        };
        let _ = fs::replace(&home.node().join(format!("ended-{run}")), why.as_bytes());
    }
    result
}

fn sessions(home: &Home) -> io::Result<Vec<SessionRow>> {
    let rig_nodes::Reply::Sessions(rows) = local(home, "", rig_nodes::Op::Sessions)? else {
        return Err(io::Error::other("could not list sessions"));
    };
    Ok(rows)
}

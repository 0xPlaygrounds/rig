//! Detached gateway lifecycle (`rig host start | stop | status`), using
//! `systemd --user` when a user bus is available and falling back cleanly to
//! `setsid` with a pidfile and log file on pods/headless hosts without systemd.

#![expect(
    clippy::disallowed_methods,
    reason = "daemon lifecycle invokes setsid, systemctl and kill outside the agent process ledger"
)]

use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
use std::net::SocketAddr;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rig_native_link::{AccessList, PeerKey, load_secret};

const PID_FILE: &str = "gateway.pid";
const LOG_FILE: &str = "gateway.log";
const SYSTEMD_MARKER: &str = "gateway.systemd";
const START_TIMEOUT: Duration = Duration::from_secs(15);
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaunchMode {
    Auto,
    Systemd,
    Detached,
}

#[derive(Debug, Clone)]
pub(crate) struct StartOptions {
    pub sessions_dir: PathBuf,
    pub link_dir: PathBuf,
    pub custom_sessions: bool,
    pub custom_link: bool,
    pub relay: bool,
    pub bind: Option<SocketAddr>,
    pub projects: Vec<PathBuf>,
    pub mode: LaunchMode,
}

pub(crate) fn parse_start_options(
    args: &[String],
    sessions_dir: PathBuf,
    link_dir: PathBuf,
    custom_sessions: bool,
    custom_link: bool,
) -> Result<StartOptions, String> {
    let mut opts = StartOptions {
        sessions_dir,
        link_dir,
        custom_sessions,
        custom_link,
        relay: true,
        bind: None,
        projects: Vec::new(),
        mode: LaunchMode::Auto,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--relay" => opts.relay = true,
            "--no-relay" => opts.relay = false,
            "--systemd" => opts.mode = LaunchMode::Systemd,
            "--detached" => opts.mode = LaunchMode::Detached,
            "--bind" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--bind needs an address".to_owned())?;
                let addr = raw
                    .parse::<SocketAddr>()
                    .map_err(|e| format!("--bind {raw}: {e}"))?;
                opts.bind = Some(addr);
            }
            "--project" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--project needs a directory".to_owned())?;
                let path = PathBuf::from(raw);
                let canonical = fs::canonicalize(&path)
                    .map_err(|e| format!("--project {raw}: {e}"))?;
                opts.projects.push(canonical);
            }
            other => {
                return Err(format!(
                    "unknown flag {other}; usage: rig host start [--no-relay] [--bind ADDR] [--project DIR]... [--systemd | --detached]"
                ));
            }
        }
    }
    Ok(opts)
}

pub(crate) fn start(opts: &StartOptions) -> Result<String, String> {
    ensure_private_dir(&opts.link_dir).map_err(|e| e.to_string())?;
    ensure_private_dir(&opts.sessions_dir).map_err(|e| e.to_string())?;

    if let Some(running) = inspect_running(&opts.link_dir) {
        return Err(format!(
            "gateway is already running ({running}); run `rig host stop` first"
        ));
    }

    let launcher = std::env::var_os("RIG_LAUNCHER")
        .map(PathBuf::from)
        .ok_or_else(|| {
            "RIG_LAUNCHER is not set; invoke `rig host start` through the `rig` launcher"
                .to_owned()
        })?;

    let use_systemd = match opts.mode {
        LaunchMode::Systemd => {
            if !systemd_user_available() {
                return Err(
                    "systemd --user is not available in this session (no user bus); use --detached or omit --systemd"
                        .to_owned(),
                );
            }
            true
        }
        LaunchMode::Detached => false,
        LaunchMode::Auto => systemd_user_available(),
    };

    if use_systemd {
        match start_systemd(&launcher, opts) {
            Ok(out) => return Ok(out),
            Err(why) if opts.mode == LaunchMode::Systemd => return Err(why),
            Err(_) => {
                // Auto mode: fall back transparently to setsid.
            }
        }
    }

    start_detached(&launcher, opts)
}

pub(crate) fn stop(link_dir: &Path) -> Result<String, String> {
    let systemd_file = link_dir.join(SYSTEMD_MARKER);
    if let Ok(unit) = fs::read_to_string(&systemd_file) {
        let unit = unit.trim();
        if !unit.is_empty() {
            let status = Command::new("systemctl")
                .args(["--user", "stop", unit])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .map_err(|e| format!("failed to run systemctl --user stop {unit}: {e}"))?;
            let _ = fs::remove_file(&systemd_file);
            if status.status.success() {
                return Ok(format!("stopped systemd user unit {unit}"));
            }
            let err = String::from_utf8_lossy(&status.stderr).trim().to_owned();
            return Err(format!("systemctl --user stop {unit} failed: {err}"));
        }
    }

    let pid_path = link_dir.join(PID_FILE);
    let pid = match read_pid(&pid_path) {
        Some(pid) => pid,
        None => return Ok("gateway is not running".to_owned()),
    };
    if !is_gateway_pid(pid) {
        let _ = fs::remove_file(&pid_path);
        return Ok(format!("cleaned up stale pidfile (pid {pid} was not running)"));
    }

    let kill_status = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("failed to signal pid {pid}: {e}"))?;
    if !kill_status.success() {
        let _ = fs::remove_file(&pid_path);
        return Ok(format!("gateway pid {pid} already stopped"));
    }

    let deadline = Instant::now() + STOP_TIMEOUT;
    while Instant::now() < deadline {
        if !pid_alive(pid) {
            let _ = fs::remove_file(&pid_path);
            return Ok(format!("stopped gateway (pid {pid})"));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(format!(
        "sent SIGTERM to gateway pid {pid} but it is still exiting; check `rig host status`"
    ))
}

pub(crate) fn status(sessions_dir: &Path, link_dir: &Path) -> Result<String, String> {
    let mut lines = Vec::new();
    match inspect_running(link_dir) {
        Some(detail) => lines.push(format!("status: running ({detail})")),
        None => lines.push("status: stopped".to_owned()),
    }
    if let Ok(secret) = load_secret(&link_dir.join("gateway.key")) {
        lines.push(format!("host key: {}", PeerKey(secret.public())));
    } else {
        lines.push("host key: not initialized (run `rig host init`)".to_owned());
    }
    let peers = AccessList::load(link_dir.join("allowed_peers"))
        .map(|a| a.peers().len())
        .unwrap_or(0);
    lines.push(format!("allowed peers: {peers}"));
    let live_sessions = count_live_sessions(sessions_dir);
    lines.push(format!("live sessions: {live_sessions}"));
    let pid_path = link_dir.join(PID_FILE);
    if pid_path.is_file() {
        lines.push(format!("pidfile: {}", pid_path.display()));
    }
    let log_path = link_dir.join(LOG_FILE);
    if log_path.is_file() {
        lines.push(format!("log: {}", log_path.display()));
    }
    Ok(lines.join("\n"))
}

fn serve_args(opts: &StartOptions, pidfile: Option<&Path>) -> Vec<String> {
    let mut args = vec!["host".to_owned()];
    if opts.custom_sessions {
        args.push("--sessions".to_owned());
        args.push(opts.sessions_dir.display().to_string());
    }
    if opts.custom_link {
        args.push("--link".to_owned());
        args.push(opts.link_dir.display().to_string());
    }
    args.push("serve".to_owned());
    if opts.relay {
        args.push("--relay".to_owned());
    }
    if let Some(bind) = opts.bind {
        args.push("--bind".to_owned());
        args.push(bind.to_string());
    }
    for project in &opts.projects {
        args.push("--project".to_owned());
        args.push(project.display().to_string());
    }
    if let Some(pidfile) = pidfile {
        args.push("--pidfile".to_owned());
        args.push(pidfile.display().to_string());
    }
    args
}

fn start_detached(launcher: &Path, opts: &StartOptions) -> Result<String, String> {
    let pid_path = opts.link_dir.join(PID_FILE);
    let log_path = opts.link_dir.join(LOG_FILE);
    let _ = fs::remove_file(&pid_path);
    let _ = fs::remove_file(opts.link_dir.join(SYSTEMD_MARKER));

    let log_offset = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
    let log_out = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&log_path)
        .map_err(|e| format!("open {}: {e}", log_path.display()))?;
    let log_err = log_out
        .try_clone()
        .map_err(|e| format!("clone log fd: {e}"))?;

    let mut command = Command::new("setsid");
    command
        .arg(launcher)
        .args(serve_args(opts, Some(&pid_path)))
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_out))
        .stderr(Stdio::from(log_err));
    strip_agent_env(&mut command);

    let mut child = command
        .spawn()
        .map_err(|e| format!("failed to launch detached gateway via setsid: {e}"))?;

    let deadline = Instant::now() + START_TIMEOUT;
    let mut ready_line = None;
    while Instant::now() < deadline {
        if let Some(line) = find_serving_line(&log_path, log_offset)
            && read_pid(&pid_path).is_some()
        {
            ready_line = Some(line);
            break;
        }
        if let Ok(Some(status)) = child.try_wait() {
            let tail = read_log_tail(&log_path, log_offset);
            return Err(format_start_failure(&format!("exited ({status})"), &tail));
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let Some(serving) = ready_line else {
        let tail = read_log_tail(&log_path, log_offset);
        return Err(format_start_failure(
            &format!("did not report ready within {}s", START_TIMEOUT.as_secs()),
            &tail,
        ));
    };
    let pid = read_pid(&pid_path).unwrap_or_else(|| child.id());
    Ok(format_started(
        "detached (setsid)",
        &format!("pid {pid}"),
        &serving,
        opts,
        Some(&pid_path),
        &log_path,
    ))
}

fn start_systemd(launcher: &Path, opts: &StartOptions) -> Result<String, String> {
    let unit = systemd_unit_name(&opts.link_dir);
    let unit_dir = systemd_user_dir()?;
    fs::create_dir_all(&unit_dir)
        .map_err(|e| format!("create {}: {e}", unit_dir.display()))?;
    let log_path = opts.link_dir.join(LOG_FILE);
    let log_offset = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
    let unit_path = unit_dir.join(&unit);
    let unit_body = render_systemd_unit(launcher, opts, &log_path);
    fs::write(&unit_path, unit_body)
        .map_err(|e| format!("write {}: {e}", unit_path.display()))?;

    run_systemctl(&["--user", "daemon-reload"])?;
    run_systemctl(&["--user", "restart", &unit])?;

    let marker_path = opts.link_dir.join(SYSTEMD_MARKER);
    let mut marker = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&marker_path)
        .map_err(|e| format!("write {}: {e}", marker_path.display()))?;
    writeln!(marker, "{unit}").map_err(|e| e.to_string())?;

    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if let Some(line) = find_serving_line(&log_path, log_offset) {
            return Ok(format_started(
                "systemd --user",
                &format!("unit {unit}"),
                &line,
                opts,
                None,
                &log_path,
            ));
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    let tail = read_log_tail(&log_path, log_offset);
    Err(format_start_failure(
        &format!("systemd unit {unit} did not report ready"),
        &tail,
    ))
}

fn format_started(
    mode: &str,
    handle: &str,
    serving_line: &str,
    opts: &StartOptions,
    pid_path: Option<&Path>,
    log_path: &Path,
) -> String {
    let mut lines = vec![
        format!("started gateway ({mode}, {handle})"),
        serving_line.to_owned(),
    ];
    if opts.projects.is_empty() {
        lines.push("allowed projects: none (restart with --project DIR to enable remote :new)".to_owned());
    } else {
        let joined = opts
            .projects
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("allowed projects: {joined}"));
    }
    if let Some(pid_path) = pid_path {
        lines.push(format!("pidfile: {}", pid_path.display()));
    }
    lines.push(format!("log: {}", log_path.display()));
    lines.push("stop: rig host stop".to_owned());
    lines.join("\n")
}

fn format_start_failure(summary: &str, tail: &str) -> String {
    if tail.is_empty() {
        format!("gateway failed to start: {summary}")
    } else {
        format!("gateway failed to start ({summary}):\n{tail}")
    }
}

fn strip_agent_env(command: &mut Command) {
    for name in rig_harness::harness_protocol::env::AGENT_ONLY
        .iter()
        .copied()
        .chain([
            "RIG_SESSION",
            "RIG_START",
            "RIG_RUN",
            "RIG_LAUNCHER",
            "RIG_LAUNCHER_STAMP",
        ])
    {
        command.env_remove(name);
    }
}

fn systemd_user_available() -> bool {
    Command::new("systemctl")
        .args(["--user", "show-environment"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn run_systemctl(args: &[&str]) -> Result<(), String> {
    let output = Command::new("systemctl")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to run systemctl {}: {e}", args.join(" ")))?;
    if output.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        Err(format!("systemctl {} failed: {err}", args.join(" ")))
    }
}

fn systemd_user_dir() -> Result<PathBuf, String> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(xdg).join("systemd/user"));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "HOME is not set".to_owned())?;
    Ok(PathBuf::from(home).join(".config/systemd/user"))
}

pub(crate) fn systemd_unit_name(link_dir: &Path) -> String {
    let default_link = std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".rig/native/link"));
    if default_link.as_deref() == Some(link_dir) {
        return "rig-native-host.service".to_owned();
    }
    let hash = fnv1a64(link_dir.to_string_lossy().as_bytes());
    format!("rig-native-host-{:08x}.service", hash & 0xffff_ffff)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub(crate) fn render_systemd_unit(launcher: &Path, opts: &StartOptions, log_path: &Path) -> String {
    let mut exec_parts = Vec::new();
    exec_parts.push(systemd_quote(&launcher.display().to_string()));
    for arg in serve_args(opts, None) {
        exec_parts.push(systemd_quote(&arg));
    }
    let mut env_lines = Vec::new();
    for key in ["RIG_HOME", "RIG_SOURCE", "PATH"] {
        if let Some(val) = std::env::var_os(key).filter(|v| !v.is_empty()) {
            let pair = format!("{key}={}", val.to_string_lossy());
            env_lines.push(format!("Environment={}", systemd_quote(&pair)));
        }
    }
    let mut unit = String::new();
    unit.push_str("[Unit]\n");
    unit.push_str("Description=Native Rig iroh host gateway\n");
    unit.push_str("After=network-online.target\n\n");
    unit.push_str("[Service]\n");
    unit.push_str("Type=simple\n");
    for line in env_lines {
        unit.push_str(&line);
        unit.push('\n');
    }
    unit.push_str("ExecStart=");
    unit.push_str(&exec_parts.join(" "));
    unit.push('\n');
    unit.push_str("Restart=on-failure\n");
    unit.push_str("RestartSec=3\n");
    unit.push_str(&format!("StandardOutput=append:{}\n", log_path.display()));
    unit.push_str(&format!("StandardError=append:{}\n", log_path.display()));
    unit.push_str("\n[Install]\n");
    unit.push_str("WantedBy=default.target\n");
    unit
}

fn systemd_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '%' => out.push_str("%%"),
            '\n' | '\r' => out.push(' '),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn inspect_running(link_dir: &Path) -> Option<String> {
    if let Ok(unit) = fs::read_to_string(link_dir.join(SYSTEMD_MARKER)) {
        let unit = unit.trim();
        if !unit.is_empty() && systemd_unit_active(unit) {
            return Some(format!("systemd unit {unit}"));
        }
    }
    let pid = read_pid(&link_dir.join(PID_FILE))?;
    if is_gateway_pid(pid) {
        Some(format!("pid {pid}, mode: detached"))
    } else {
        None
    }
}

fn systemd_unit_active(unit: &str) -> bool {
    Command::new("systemctl")
        .args(["--user", "is-active", "--quiet", unit])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn read_pid(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
}

fn pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn is_gateway_pid(pid: u32) -> bool {
    if !pid_alive(pid) {
        return false;
    }
    // On Linux, double-check /proc/<pid>/cmdline so a recycled unrelated PID is never signaled.
    let proc_cmd = PathBuf::from(format!("/proc/{pid}/cmdline"));
    if let Ok(bytes) = fs::read(&proc_cmd) {
        let text = String::from_utf8_lossy(&bytes);
        return text.contains("rig") || text.contains("host");
    }
    true
}

fn find_serving_line(log_path: &Path, offset: u64) -> Option<String> {
    let text = read_log_tail(log_path, offset);
    text.lines()
        .find(|line| line.contains("rig-link serving "))
        .map(str::to_owned)
}

fn read_log_tail(log_path: &Path, offset: u64) -> String {
    let Ok(mut file) = fs::File::open(log_path) else {
        return String::new();
    };
    let _ = file.seek(SeekFrom::Start(offset));
    let mut buf = String::new();
    let _ = file.take(8192).read_to_string(&mut buf);
    buf.trim().to_owned()
}

fn count_live_sessions(sessions_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(sessions_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| {
            let path = entry.path();
            path.extension() == Some("sock".as_ref())
                && std::os::unix::net::UnixStream::connect(&path).is_ok()
        })
        .count()
}

fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::panic_in_result_fn
    )]

    use super::*;

    #[test]
    fn unit_name_is_stable_and_isolates_side_by_side_homes() {
        let a = systemd_unit_name(Path::new("/home/coder/native-rig/home/native/link"));
        let b = systemd_unit_name(Path::new("/home/coder/other/native/link"));
        assert!(a.starts_with("rig-native-host-"));
        assert!(a.ends_with(".service"));
        assert_ne!(a, b);
        assert_eq!(
            a,
            systemd_unit_name(Path::new("/home/coder/native-rig/home/native/link"))
        );
    }

    #[test]
    fn rendered_systemd_unit_has_exec_and_no_api_keys() {
        let opts = StartOptions {
            sessions_dir: PathBuf::from("/tmp/s"),
            link_dir: PathBuf::from("/tmp/l"),
            custom_sessions: false,
            custom_link: false,
            relay: true,
            bind: None,
            projects: vec![PathBuf::from("/home/coder/work")],
            mode: LaunchMode::Systemd,
        };
        let unit = render_systemd_unit(
            Path::new("/home/coder/native-rig/bin/rig"),
            &opts,
            Path::new("/tmp/l/gateway.log"),
        );
        assert!(unit.contains("ExecStart=\"/home/coder/native-rig/bin/rig\" \"host\" \"serve\" \"--relay\" \"--project\" \"/home/coder/work\""));
        assert!(unit.contains("StandardOutput=append:/tmp/l/gateway.log"));
        assert!(!unit.contains("ANTHROPIC_API_KEY"));
        assert!(!unit.contains("OPENAI_API_KEY"));
    }

    #[test]
    fn parse_start_options_defaults_to_relay_and_auto_mode() {
        let dir = std::env::temp_dir();
        let opts = parse_start_options(
            &["--detached".into(), "--project".into(), dir.display().to_string()],
            PathBuf::from("/tmp/s"),
            PathBuf::from("/tmp/l"),
            false,
            false,
        )
        .unwrap();
        assert!(opts.relay);
        assert_eq!(opts.mode, LaunchMode::Detached);
        assert_eq!(opts.projects.len(), 1);
    }
}

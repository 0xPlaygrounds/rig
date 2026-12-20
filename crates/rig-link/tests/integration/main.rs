#![cfg(unix)]

use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_URL_SAFE_NO_PAD as BASE64};
use iroh::{Endpoint, EndpointAddr, RelayMode, endpoint::presets};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader as StdReader, Read, Write},
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Child, Command, Stdio},
    time::Duration,
};
use tokio::{
    io::{self, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
    time::timeout,
};

const BIN: &str = env!("CARGO_BIN_EXE_rig-link");
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start(home: &Path, name: &str) -> Result<(Server, String)> {
    let mut server = Server(
        Command::new(BIN)
            .env("RIG_HOME", home)
            .args(["serve", "--name", name, "--relay", "none"])
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let stdout = server.0.stdout.take().context("missing stdout")?;
    let id = StdReader::new(stdout)
        .lines()
        .next()
        .context("daemon did not start")??;
    ensure!(
        home.join("link/control.sock")
            .metadata()?
            .permissions()
            .mode()
            & 0o777
            == 0o600
    );
    ensure!(home.join("link/services").metadata()?.permissions().mode() & 0o777 == 0o700);
    Ok((server, id))
}

fn cli(home: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new(BIN)
        .env("RIG_HOME", home)
        .args(args)
        .output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

async fn join(home: &Path, ticket: &str, options: &[&str]) -> Result<bool> {
    let (mut reader, writer) = std::io::pipe()?;
    let mut child = Server(
        Command::new(BIN)
            .env("RIG_HOME", home)
            .args(["join", "-"])
            .args(options)
            .stdin(Stdio::piped())
            .stdout(writer.try_clone()?)
            .stderr(writer)
            .spawn()?,
    );
    // Keep the pipe open: the CLI must act on the first line, not wait for EOF.
    writeln!(child.0.stdin.as_mut().context("missing stdin")?, "{ticket}")?;
    loop {
        if let Some(status) = child.0.try_wait()? {
            let mut output = String::new();
            reader.read_to_string(&mut output)?;
            ensure!(!output.contains(ticket), "join exposed the invitation");
            return Ok(status.success());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn control(home: &Path, request: Value) -> Result<(Value, BufReader<UnixStream>)> {
    let mut stream = BufReader::new(UnixStream::connect(home.join("link/control.sock")).await?);
    stream.write_all(format!("{request}\n").as_bytes()).await?;
    let mut reply = String::new();
    stream.read_line(&mut reply).await?;
    Ok((serde_json::from_str(&reply)?, stream))
}

fn loopback_invite(host: &Path) -> Result<(String, EndpointAddr)> {
    let ticket = cli(host, &["invite"])?;
    // Restrict the real ticket to IPv4 loopback even on a multi-homed build host.
    let mut ticket: Value = serde_json::from_slice(&BASE64.decode(ticket)?)?;
    let address = ticket.get_mut("addr").context("missing endpoint address")?;
    let mut addr: EndpointAddr = serde_json::from_value(address.clone())?;
    ensure!(addr.relay_urls().next().is_none());
    addr = EndpointAddr::from_parts(
        addr.id,
        addr.ip_addrs()
            .filter(|ip| ip.is_ipv4() && ip.ip().is_loopback())
            .copied()
            .map(iroh::TransportAddr::Ip),
    );
    ensure!(!addr.is_empty());
    *address = serde_json::to_value(&addr)?;
    Ok((BASE64.encode(serde_json::to_vec(&ticket)?), addr))
}

#[tokio::test]
async fn pinned_services_and_open_report_the_authenticated_peer() -> Result<()> {
    let host = tempfile::tempdir()?;
    let client = tempfile::tempdir()?;
    let (_host, id) = start(host.path(), "host")?;
    let (_client, _) = start(client.path(), "client")?;
    let (ticket, _) = loopback_invite(host.path())?;
    ensure!(join(client.path(), &ticket, &[]).await?);
    let listener = UnixListener::bind(host.path().join("link/services/echo.sock"))?;
    let peer = json!({"alias":"host","id":id});
    let (list, _) = control(client.path(), json!({"services":{"peer":peer}})).await?;
    ensure!(
        list == json!({"services":["echo"],"id":id,"direct":true}),
        "{list}"
    );
    let listed: Value = serde_json::from_str(&cli(client.path(), &["services", "host"])?)?;
    ensure!(listed == list);
    pinned_echo(client.path(), &id, listener).await
}

async fn pinned_echo(client: &Path, id: &str, listener: UnixListener) -> Result<()> {
    let peer = json!({"alias":"host","id":id});
    let (reply, mut stream) =
        control(client, json!({"open":{"peer":peer,"service":"echo"}})).await?;
    ensure!(reply == json!({"ok":true,"id":id,"direct":true}), "{reply}");
    stream.write_all(b"hello").await?;
    let (mut service, _) = timeout(Duration::from_secs(3), listener.accept()).await??;
    let mut bytes = [0; 5];
    timeout(Duration::from_secs(3), service.read_exact(&mut bytes)).await??;
    ensure!(&bytes == b"hello");
    Ok(())
}

#[tokio::test]
async fn stale_pin_cannot_follow_a_reassigned_alias_on_dial_or_reuse() -> Result<()> {
    let old = tempfile::tempdir()?;
    let new = tempfile::tempdir()?;
    let client = tempfile::tempdir()?;
    let client = client.path();
    let (_old, id) = start(old.path(), "host")?;
    let (_new, replacement) = start(new.path(), "host")?;
    let (_client, _) = start(client, "client")?;
    let (ticket, _) = loopback_invite(old.path())?;
    ensure!(join(client, &ticket, &[]).await?);
    let peer = json!({"alias":"host","id":id});
    let list = json!({"services":{"peer":peer}});
    let (before, _) = control(client, list.clone()).await?;
    ensure!(before.get("id") == Some(&json!(id)));
    cli(client, &["revoke", "host"])?;
    let (revoked, _) = control(client, list.clone()).await?;
    ensure!(revoked.get("error").is_some());
    let (ticket, _) = loopback_invite(new.path())?;
    ensure!(join(client, &ticket, &[]).await?);
    let listener = UnixListener::bind(new.path().join("link/services/echo.sock"))?;
    for connected in [false, true] {
        for request in [list.clone(), json!({"open":{"peer":peer,"service":"echo"}})] {
            let (reply, _) = control(client, request).await?;
            ensure!(reply.get("error").is_some(), "stale pin accepted: {reply}");
        }
        let (peers, _) = control(client, json!({"peers":{}})).await?;
        ensure!(
            peers.pointer("/peers/0/connected") == Some(&json!(connected)),
            "{peers}"
        );
        let (reply, _) = control(client, json!({"services":{"peer":"host"}})).await?;
        ensure!(reply.get("id") == Some(&json!(replacement)), "{reply}");
    }
    // The replacement's first accepted stream must be the one with the new pin.
    pinned_echo(client, &replacement, listener).await
}

#[test]
fn malformed_positional_ticket_is_not_echoed() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (_server, _) = start(tmp.path(), "host")?;
    // A synthetic JSON string, never an invitation. Serde diagnostics can quote it.
    let invalid = BASE64.encode(br#""private-marker""#);
    let output = Command::new(BIN)
        .env("RIG_HOME", tmp.path())
        .args(["join", &invalid])
        .output()?;
    ensure!(!output.status.success() && output.stdout.is_empty());
    let error = String::from_utf8(output.stderr)?;
    ensure!(error.contains("invalid invitation"));
    ensure!(!error.contains(&invalid) && !error.contains("private-marker"));
    Ok(())
}

#[tokio::test]
async fn direct_pair_restart_echo_and_revoke() -> Result<()> {
    timeout(Duration::from_secs(30), exercise()).await?
}

async fn exercise() -> Result<()> {
    let a = tempfile::tempdir()?;
    let b = tempfile::tempdir()?;
    let (host, client) = (a.path(), b.path());
    let (first, host_id) = start(host, "host")?;
    let (second, client_id) = start(client, "client")?;
    ensure!(control(host, json!({"whoami":{}})).await?.0 == json!({"alias":"host","id":host_id}));
    let (ticket, addr) = loopback_invite(host)?;
    ensure!(
        join(client, &ticket, &["--name", "client"]).await?,
        "piped join failed"
    );
    ensure!(!join(client, &ticket, &[]).await?, "ticket replay accepted");
    drop((first, second));
    let (_host, id) = start(host, "host")?;
    let (_client, other) = start(client, "client")?;
    ensure!(id == host_id && other == client_id);
    let listener = UnixListener::bind(host.join("link/services/echo.sock"))?;
    let echo = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await?;
        let (mut r, mut w) = socket.split();
        io::copy(&mut r, &mut w).await
    });
    ensure!(
        control(host, json!({"services":{"peer":"client"}}))
            .await?
            .0
            == json!({"services":[],"id":client_id,"direct":true})
    );
    ensure!(
        control(client, json!({"services":{"peer":"host"}}))
            .await?
            .0
            == json!({"services":["echo"],"id":host_id,"direct":true})
    );
    let (reply, mut socket) =
        control(client, json!({"open":{"peer":"host","service":"echo"}})).await?;
    ensure!(
        reply == json!({"ok":true,"direct":true,"id":host_id}),
        "{reply}"
    );
    let payload = b"opaque\x00\xff\n";
    socket.write_all(payload).await?;
    let mut response = vec![0; payload.len()];
    socket.read_exact(&mut response).await?;
    ensure!(response == payload);
    ensure!(
        control(host, json!({"peers":{}})).await?.0
            == json!({"peers":[{"alias":"client","id":client_id,"connected":true,"direct":true}]})
    );
    let outsider = Endpoint::builder(presets::Minimal)
        .relay_mode(RelayMode::Disabled)
        .bind()
        .await?;
    let unauthorized = outsider.connect(addr, b"rig/link/1").await?;
    // Send no stream or header: the key alone must be enough for rejection.
    let reason = timeout(Duration::from_secs(3), unauthorized.closed()).await?;
    ensure!(reason.to_string().contains("unauthorized"), "{reason}");
    outsider.close().await;
    cli(host, &["revoke", "client"])?;
    ensure!(timeout(Duration::from_secs(3), socket.read(&mut response)).await?? == 0);
    timeout(Duration::from_secs(3), echo).await???;
    ensure!(control(host, json!({"peers":{}})).await?.0 == json!({"peers":[]}));
    Ok(())
}

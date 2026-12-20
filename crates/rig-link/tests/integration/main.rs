use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_URL_SAFE_NO_PAD as BASE64};
use iroh::{Endpoint, EndpointAddr, RelayMode, endpoint::presets};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader as StdReader},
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

async fn control(home: &Path, request: Value) -> Result<(Value, BufReader<UnixStream>)> {
    let mut stream = BufReader::new(UnixStream::connect(home.join("link/control.sock")).await?);
    stream.write_all(format!("{request}\n").as_bytes()).await?;
    let mut reply = String::new();
    stream.read_line(&mut reply).await?;
    Ok((serde_json::from_str(&reply)?, stream))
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
    let ticket = BASE64.encode(serde_json::to_vec(&ticket)?);
    cli(client, &["join", &ticket, "--name", "client"])?;
    ensure!(cli(client, &["join", &ticket]).is_err());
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
            == json!({"services":[]})
    );
    ensure!(
        control(client, json!({"services":{"peer":"host"}}))
            .await?
            .0
            == json!({"services":["echo"]})
    );
    let (reply, mut socket) =
        control(client, json!({"open":{"peer":"host","service":"echo"}})).await?;
    ensure!(reply == json!({"ok":true,"direct":true}), "{reply}");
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

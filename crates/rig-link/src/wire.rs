//! One bounded JSON line before any opaque payload.

use anyhow::{Result, bail, ensure};
use iroh::EndpointAddr;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const MAX_LINE: u64 = 65_536;

// Pin inside `peer` so daemons expecting a string reject the whole request.
#[derive(Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Target {
    Alias(String),
    Pinned { alias: String, id: String },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Control {
    Open {
        peer: Target,
        service: String,
    },
    Peers {},
    Whoami {},
    Services {
        peer: Target,
    },
    Invite {},
    Join {
        ticket: String,
        name: Option<String>,
    },
    Revoke {
        alias: String,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Request {
    List {},
    Service(String),
}

#[derive(Serialize, Deserialize)]
pub struct Ticket {
    pub addr: EndpointAddr,
    pub secret: String,
}

#[derive(Serialize, Deserialize)]
pub struct Pair {
    pub secret: String,
    pub alias: String,
}

pub async fn read<T: DeserializeOwned>(reader: &mut (impl AsyncBufRead + Unpin)) -> Result<T> {
    let mut line = Vec::new();
    reader.take(MAX_LINE).read_until(b'\n', &mut line).await?;
    ensure!(line.pop() == Some(b'\n'), "truncated or oversized header");
    Ok(serde_json::from_slice(&line)?)
}

pub async fn reply(reader: &mut (impl AsyncBufRead + Unpin)) -> Result<Value> {
    let value: Value = read(reader).await?;
    if let Some(message) = value.get("error").and_then(Value::as_str) {
        bail!("{message}");
    }
    Ok(value)
}

pub async fn write(writer: &mut (impl AsyncWrite + Unpin), value: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    ensure!(bytes.len() as u64 <= MAX_LINE, "oversized header");
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    Ok(())
}

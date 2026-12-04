//! The sockets: one listener that serves WebSocket upgrades and plain HTTP/1.1.

use std::io;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::{SinkExt, StreamExt};
use serde_json::map::Entry;
use serde_json::{Map, Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{
        Message,
        handshake::derive_accept_key,
        protocol::{Role, WebSocketConfig},
    },
};

use crate::engine::{HttpPart, Shared, Tx};
use crate::protocol::binary;

const MAX_HEAD: u64 = 16 * 1024;
const MAX_BODY: usize = 16 << 20;
/// Connections served at once; the listener closes any beyond it.
const MAX_CONNS: usize = 64;

/// The limits of every WebSocket a fake runs.
pub(crate) fn config() -> WebSocketConfig {
    WebSocketConfig::default()
        .max_message_size(Some(MAX_BODY))
        .max_frame_size(Some(MAX_BODY))
}

/// Serves connections until aborted. Aborting drops the set, which aborts them all.
pub(crate) async fn accept(listener: TcpListener, shared: Arc<Shared>) {
    let mut conns = JoinSet::new();
    while let Ok((tcp, _)) = listener.accept().await {
        while conns.try_join_next().is_some() {}
        if conns.len() < MAX_CONNS {
            conns.spawn(connection(tcp, shared.clone()));
        }
    }
}

async fn connection(tcp: TcpStream, shared: Arc<Shared>) {
    let mut stream = BufReader::new(tcp);
    let Ok(head) = read_head(&mut stream).await else {
        return;
    };
    let conn = shared.conn();
    let upgrade = head
        .header("upgrade")
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"));
    // A failed write only means the client went away.
    let _ = if upgrade {
        upgrade_socket(stream, head, conn, shared).await
    } else {
        http(stream, head, conn, shared).await
    };
}

struct Head {
    method: String,
    target: String,
    version: String,
    headers: Vec<(String, String)>,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn frame(&self, last: (&str, Value)) -> Value {
        let (path, query) = self.target.split_once('?').unwrap_or((&self.target, ""));
        let query = multimap(
            query
                .split('&')
                .filter(|pair| !pair.is_empty())
                .map(|pair| {
                    let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
                    (key.to_owned(), value.to_owned())
                }),
        );
        let headers = multimap(self.headers.iter().cloned());
        let mut frame = json!({
            "method": self.method,
            "path": path,
            "query": query,
            "headers": headers,
        });
        if let Value::Object(fields) = &mut frame {
            fields.insert(last.0.to_owned(), last.1);
        }
        frame
    }

    /// The `Sec-WebSocket-Key` of a valid RFC 6455 opening handshake.
    fn websocket_key(&self) -> Result<&str, &'static str> {
        let has_token = |name: &str, token: &str| {
            self.header(name).is_some_and(|value| {
                value
                    .split(',')
                    .any(|item| item.trim().eq_ignore_ascii_case(token))
            })
        };
        if self.method != "GET" || self.version != "HTTP/1.1" {
            return Err("a WebSocket opening must be an HTTP/1.1 GET");
        }
        if !has_token("connection", "upgrade") {
            return Err("Connection must include Upgrade");
        }
        if self.header("sec-websocket-version") != Some("13") {
            return Err("Sec-WebSocket-Version must be 13");
        }
        let key = self
            .header("sec-websocket-key")
            .ok_or("Sec-WebSocket-Key is missing")?;
        match STANDARD.decode(key) {
            Ok(nonce) if nonce.len() == 16 => Ok(key),
            _ => Err("Sec-WebSocket-Key must be 16 bytes in base64"),
        }
    }
}

/// Pairs as a JSON object; a repeated key gets an array of its values in order.
fn multimap(pairs: impl Iterator<Item = (String, String)>) -> Map<String, Value> {
    let mut map = Map::new();
    for (key, value) in pairs {
        match map.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(Value::String(value));
            }
            Entry::Occupied(mut entry) => match entry.get_mut() {
                Value::Array(values) => values.push(Value::String(value)),
                first => *first = json!([first.take(), value]),
            },
        }
    }
    map
}

async fn read_head<R: AsyncBufRead + Unpin>(stream: &mut R) -> io::Result<Head> {
    let mut limited = stream.take(MAX_HEAD);
    let mut line = String::new();
    limited.read_line(&mut line).await?;
    let mut request = line.split_whitespace();
    let (Some(method), Some(target), Some(version)) =
        (request.next(), request.next(), request.next())
    else {
        return Err(io::ErrorKind::InvalidData.into());
    };
    let (method, target, version) = (method.to_owned(), target.to_owned(), version.to_owned());
    let mut headers = Vec::new();
    loop {
        line.clear();
        if limited.read_line(&mut line).await? == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let line = line.trim_end();
        if line.is_empty() {
            return Ok(Head {
                method,
                target,
                version,
                headers,
            });
        }
        if let Some((key, value)) = line.split_once(':') {
            headers.push((key.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }
}

async fn upgrade_socket(
    mut stream: BufReader<TcpStream>,
    head: Head,
    conn: usize,
    shared: Arc<Shared>,
) -> io::Result<()> {
    let key = match head.websocket_key() {
        Ok(key) => key,
        Err(reason) => {
            let frame = head.frame(("upgrade", json!({ "rejected": reason })));
            shared.push(conn, frame, 0, false).await;
            return write_unary(stream.get_mut(), 400, &json!(reason)).await;
        }
    };
    let mut answer = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n",
        derive_accept_key(key.as_bytes())
    );
    let supported = shared.protocol.subprotocols();
    if let Some(chosen) = head.header("sec-websocket-protocol").and_then(|offered| {
        offered
            .split(',')
            .map(str::trim)
            .find(|offer| supported.contains(offer))
    }) {
        answer.push_str(&format!("Sec-WebSocket-Protocol: {chosen}\r\n"));
    }
    answer.push_str("\r\n");
    // The opening is taken in before the client can see the answer and send.
    let (tx, rx) = mpsc::channel(256);
    shared.open(conn, Tx::Ws(tx)).await;
    shared
        .push(conn, head.frame(("upgrade", json!("websocket"))), 0, false)
        .await;
    let answered = async {
        stream.write_all(answer.as_bytes()).await?;
        stream.flush().await
    }
    .await;
    if let Err(error) = answered {
        shared.push(conn, json!({ "close": null }), 0, true).await;
        return Err(error);
    }
    let ws = WebSocketStream::from_raw_socket(stream, Role::Server, Some(config())).await;
    run_socket(ws, conn, shared, rx).await;
    Ok(())
}

/// Hands the engine what the peer sends on `ws` and writes what the engine queues on
/// `rx`, until the peer's side ends. Its ending is always handed over, once.
pub(crate) async fn run_socket<S>(
    ws: WebSocketStream<S>,
    conn: usize,
    shared: Arc<Shared>,
    mut rx: mpsc::Receiver<Message>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (mut sink, mut stream) = ws.split();
    let close = {
        let read = async {
            while let Some(message) = stream.next().await {
                match message {
                    Ok(Message::Close(frame)) => {
                        return frame.map_or(Value::Null, |frame| {
                            json!({"code": u16::from(frame.code), "reason": frame.reason.as_str()})
                        });
                    }
                    Ok(message @ (Message::Text(_) | Message::Binary(_))) => {
                        let size = message.len();
                        let value = shared.protocol.decode(&message);
                        shared.push(conn, value, size, false).await;
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            Value::Null
        };
        // The engine dropping `rx`'s sender ends the writes; reading goes on until the
        // peer answers the close.
        let write = async {
            while let Some(message) = rx.recv().await {
                if sink.send(message).await.is_err() {
                    break;
                }
            }
            let _ = sink.close().await;
        };
        tokio::pin!(read, write);
        tokio::select! {
            close = &mut read => close,
            () = &mut write => read.await,
        }
    };
    shared.push(conn, json!({ "close": close }), 0, true).await;
    // Sends the reply to the peer's close.
    let _ = sink.close().await;
}

async fn http(
    mut stream: BufReader<TcpStream>,
    head: Head,
    conn: usize,
    shared: Arc<Shared>,
) -> io::Result<()> {
    let body = read_body(&mut stream, &head).await?;
    let size = body.len();
    let body = if body.is_empty() {
        Value::Null
    } else if let Ok(json) = serde_json::from_slice(&body) {
        json
    } else {
        String::from_utf8(body).map_or_else(|e| binary(e.as_bytes()), Value::String)
    };
    let (tx, mut rx) = mpsc::channel(256);
    shared.open(conn, Tx::Http(tx)).await;
    shared
        .push(conn, head.frame(("body", body)), size, false)
        .await;
    let stream = stream.get_mut();
    let mut part = match rx.recv().await {
        None => return write_unary(stream, 501, &json!("the script sent no response")).await,
        Some(HttpPart::Respond(status, body)) => return write_unary(stream, status, &body).await,
        Some(HttpPart::Abort) => return Ok(()),
        Some(event) => Some(event),
    };
    stream
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
        .await?;
    loop {
        match part {
            Some(HttpPart::Event(event)) => {
                let chunk = sse(&event);
                stream
                    .write_all(format!("{:x}\r\n{chunk}\r\n", chunk.len()).as_bytes())
                    .await?;
                stream.flush().await?;
            }
            Some(HttpPart::Respond(..)) => {}
            Some(HttpPart::Abort) => return Ok(()),
            None => {
                stream.write_all(b"0\r\n\r\n").await?;
                return stream.flush().await;
            }
        }
        part = rx.recv().await;
    }
}

/// One server-sent event: an `event:` line for objects with a string `type`, and the
/// JSON (or a string as is) on `data:` lines.
fn sse(event: &Value) -> String {
    let mut out = String::new();
    if let Some(kind) = event.get("type").and_then(Value::as_str) {
        out.push_str(&format!("event: {kind}\n"));
    }
    let data = match event {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    for line in data.split('\n') {
        out.push_str(&format!("data: {line}\n"));
    }
    out.push('\n');
    out
}

async fn read_body<R: AsyncBufRead + Unpin>(stream: &mut R, head: &Head) -> io::Result<Vec<u8>> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    if head
        .header("transfer-encoding")
        .is_some_and(|value| value.eq_ignore_ascii_case("chunked"))
    {
        let mut body = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            (&mut *stream).take(MAX_HEAD).read_line(&mut line).await?;
            let size = line.strip_suffix("\r\n").ok_or_else(invalid)?;
            let size = size.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size, 16).map_err(|_| invalid())?;
            if size == 0 {
                // The trailer section, bounded as a whole, ends at an empty line.
                let mut trailers = (&mut *stream).take(MAX_HEAD);
                loop {
                    line.clear();
                    if trailers.read_line(&mut line).await? == 0 {
                        return Err(io::ErrorKind::UnexpectedEof.into());
                    }
                    if line == "\r\n" {
                        return Ok(body);
                    }
                    if !line.ends_with("\r\n") {
                        return Err(invalid());
                    }
                }
            }
            if size > MAX_BODY.saturating_sub(body.len()) {
                return Err(invalid());
            }
            let start = body.len();
            body.resize(start.saturating_add(size), 0);
            stream
                .read_exact(body.get_mut(start..).unwrap_or_default())
                .await?;
            let mut end = [0; 2];
            stream.read_exact(&mut end).await?;
            if &end != b"\r\n" {
                return Err(invalid());
            }
        }
    }
    let length = head
        .header("content-length")
        .map_or(Ok(0), str::parse::<usize>)
        .map_err(|_| invalid())?;
    if length > MAX_BODY {
        return Err(invalid());
    }
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await?;
    Ok(body)
}

async fn write_unary(stream: &mut TcpStream, status: u16, body: &Value) -> io::Result<()> {
    let (kind, body) = match body {
        Value::String(text) => ("text/plain; charset=utf-8", text.clone()),
        other => ("application/json", other.to_string()),
    };
    let head = format!(
        "HTTP/1.1 {status} \r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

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
        Error, Message,
        error::ProtocolError,
        handshake::derive_accept_key,
        protocol::{Role, WebSocketConfig},
    },
};

use crate::engine::{FrameKind, HttpPart, Shared, Tx};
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
    let head = match read_head(&mut stream).await {
        Ok(Some(head)) => head,
        // The client closed without sending a byte.
        Ok(None) => return,
        Err(error) => {
            let reason = format!("invalid request head: {error}");
            let frame = json!({ "request": null });
            shared
                .reject(shared.conn(), FrameKind::Open, frame, 0, reason)
                .await;
            let _ = write_unary(stream.get_mut(), "", 400, &json!("invalid request")).await;
            return;
        }
    };
    let conn = shared.conn();
    // A failed write only means the client went away.
    let _ = if head.has_token("upgrade", "websocket") {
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
    /// Every value of the header `name`, in order.
    fn values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.headers
            .iter()
            .filter(move |(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// The value of a header that may appear at most once: `Ok(None)` when it is
    /// absent, `Err` when it is repeated.
    fn single<'a>(&'a self, name: &'a str) -> Result<Option<&'a str>, ()> {
        let mut values = self.values(name);
        match (values.next(), values.next()) {
            (value, None) => Ok(value),
            _ => Err(()),
        }
    }

    /// The comma-separated items of every value of a list-valued header.
    fn items<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.values(name)
            .flat_map(|value| value.split(','))
            .map(str::trim)
    }

    fn has_token(&self, name: &str, token: &str) -> bool {
        self.items(name)
            .any(|item| item.eq_ignore_ascii_case(token))
    }

    /// The target's path and query.
    fn path_query(&self) -> (&str, &str) {
        self.target.split_once('?').unwrap_or((&self.target, ""))
    }

    fn frame(&self, last: (&str, Value)) -> Value {
        let (path, query) = self.path_query();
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
        if self.method != "GET" || self.version != "HTTP/1.1" {
            return Err("a WebSocket opening must be an HTTP/1.1 GET");
        }
        if !matches!(self.single("host"), Ok(Some(_))) {
            return Err("Host must appear once");
        }
        if !self.has_token("upgrade", "websocket") {
            return Err("Upgrade must include websocket");
        }
        if !self.has_token("connection", "upgrade") {
            return Err("Connection must include Upgrade");
        }
        if self.single("sec-websocket-version") != Ok(Some("13")) {
            return Err("Sec-WebSocket-Version must be 13, once");
        }
        let Ok(Some(key)) = self.single("sec-websocket-key") else {
            return Err("Sec-WebSocket-Key must appear once");
        };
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

/// The request head, or `None` when the stream ends before its first byte.
async fn read_head<R: AsyncBufRead + Unpin>(stream: &mut R) -> io::Result<Option<Head>> {
    let mut limited = stream.take(MAX_HEAD);
    let mut line = String::new();
    if limited.read_line(&mut line).await? == 0 {
        return Ok(None);
    }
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
            return Ok(Some(Head {
                method,
                target,
                version,
                headers,
            }));
        }
        let (key, value) = line.split_once(':').ok_or(io::ErrorKind::InvalidData)?;
        headers.push((key.trim().to_ascii_lowercase(), value.trim().to_owned()));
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
            let frame = head.frame(("upgrade", json!("rejected")));
            let owned = reason.to_owned();
            shared.reject(conn, FrameKind::Open, frame, 0, owned).await;
            return write_unary(stream.get_mut(), &head.method, 400, &json!(reason)).await;
        }
    };
    let mut answer = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n",
        derive_accept_key(key.as_bytes())
    );
    let supported = shared.protocol.subprotocols();
    if let Some(chosen) = head
        .items("sec-websocket-protocol")
        .find(|offer| supported.contains(offer))
    {
        answer.push_str(&format!("Sec-WebSocket-Protocol: {chosen}\r\n"));
    }
    answer.push_str("\r\n");
    // The opening is taken in before the client can see the answer and send.
    let (tx, rx) = mpsc::channel(256);
    let path = head.path_query().0.to_owned();
    shared.open(conn, Tx::Ws(tx), path).await;
    let opening = head.frame(("upgrade", json!("websocket")));
    shared.push(conn, FrameKind::Open, opening, 0).await;
    let answered = async {
        stream.write_all(answer.as_bytes()).await?;
        stream.flush().await
    }
    .await;
    if let Err(error) = answered {
        let ending = json!({ "close": null });
        shared.push(conn, FrameKind::Close, ending, 0).await;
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
                    // An empty Close frame has no status, unlike an ending without one.
                    Ok(Message::Close(frame)) => {
                        return frame.map_or(json!({}), |frame| {
                            json!({"code": u16::from(frame.code), "reason": frame.reason.as_str()})
                        });
                    }
                    Ok(message @ (Message::Text(_) | Message::Binary(_))) => {
                        let size = message.len();
                        match shared.protocol.decode(&message) {
                            Ok(value) => shared.push(conn, FrameKind::Sent, value, size).await,
                            Err((value, reason)) => {
                                let reason = reason.to_owned();
                                shared
                                    .reject(conn, FrameKind::Sent, value, size, reason)
                                    .await;
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(
                        Error::ConnectionClosed
                        | Error::AlreadyClosed
                        | Error::Io(_)
                        | Error::Protocol(ProtocolError::ResetWithoutClosingHandshake),
                    ) => break,
                    Err(error) => {
                        let reason = format!("invalid WebSocket frame: {error}");
                        shared
                            .reject(conn, FrameKind::Sent, Value::Null, 0, reason)
                            .await;
                        break;
                    }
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
    shared
        .push(conn, FrameKind::Close, json!({ "close": close }), 0)
        .await;
    // Sends the reply to the peer's close.
    let _ = sink.close().await;
}

async fn http(
    mut stream: BufReader<TcpStream>,
    head: Head,
    conn: usize,
    shared: Arc<Shared>,
) -> io::Result<()> {
    let body = match read_body(&mut stream, &head).await {
        Ok(body) => body,
        Err(error) => {
            let frame = head.frame(("body", Value::Null));
            let reason = format!("invalid request body: {error}");
            shared.reject(conn, FrameKind::Open, frame, 0, reason).await;
            return write_unary(stream.get_mut(), &head.method, 400, &json!("invalid body")).await;
        }
    };
    let size = body.len();
    let body = if body.is_empty() {
        Value::Null
    } else if let Ok(json) = serde_json::from_slice(&body) {
        json
    } else {
        String::from_utf8(body).map_or_else(|e| binary(e.as_bytes()), Value::String)
    };
    let (tx, mut rx) = mpsc::channel(256);
    shared.open(conn, Tx::Http(tx), String::new()).await;
    let request = head.frame(("body", body));
    shared.push(conn, FrameKind::Open, request, size).await;
    let stream = stream.get_mut();
    let method = head.method.as_str();
    let mut part = match rx.recv().await {
        None => {
            let body = json!("the script sent no response");
            return write_unary(stream, method, 501, &body).await;
        }
        Some(HttpPart::Respond(status, body)) => {
            return write_unary(stream, method, status, &body).await;
        }
        Some(HttpPart::Abort) => return Ok(()),
        Some(event) => Some(event),
    };
    stream
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
        .await?;
    // A HEAD response is its head alone.
    let bodyless = method == "HEAD";
    loop {
        match part {
            Some(HttpPart::Event(_)) if bodyless => {}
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
                if !bodyless {
                    stream.write_all(b"0\r\n\r\n").await?;
                }
                return stream.flush().await;
            }
        }
        part = rx.recv().await;
    }
}

/// One server-sent event: an `event:` line for objects with a string `type`, and the
/// JSON (or a string as is) on `data:` lines, split at CRLF, CR or LF as a reader
/// splits them. The engine refuses a `type` with a line break.
fn sse(event: &Value) -> String {
    let mut out = String::new();
    if let Some(kind) = event.get("type").and_then(Value::as_str) {
        out.push_str(&format!("event: {kind}\n"));
    }
    let data = match event {
        Value::String(text) => text.replace("\r\n", "\n").replace('\r', "\n"),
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
    if head.has_token("transfer-encoding", "chunked") {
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
        .single("content-length")
        .map_err(|()| invalid())?
        .map_or(Ok(0), str::parse::<usize>)
        .map_err(|_| invalid())?;
    if length > MAX_BODY {
        return Err(invalid());
    }
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await?;
    Ok(body)
}

/// Writes a whole response to a `method` request. A 1xx, 204 or 304 response has
/// no body and no content headers; a 205 has zero content length. A HEAD response
/// has the representation headers without the body.
async fn write_unary(
    stream: &mut TcpStream,
    method: &str,
    status: u16,
    body: &Value,
) -> io::Result<()> {
    let (kind, body) = match body {
        Value::String(text) => ("text/plain; charset=utf-8", text.clone()),
        other => ("application/json", other.to_string()),
    };
    let content = !matches!(status, 100..=199 | 204 | 205 | 304);
    let mut head = format!("HTTP/1.1 {status} \r\nConnection: close\r\n");
    if status == 205 {
        head.push_str("Content-Length: 0\r\n");
    } else if content {
        let length = body.len();
        head.push_str(&format!(
            "Content-Type: {kind}\r\nContent-Length: {length}\r\n"
        ));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    if content && method != "HEAD" {
        stream.write_all(body.as_bytes()).await?;
    }
    stream.flush().await
}

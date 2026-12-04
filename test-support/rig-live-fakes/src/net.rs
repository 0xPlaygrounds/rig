//! The sockets: one listener that serves WebSocket upgrades and plain HTTP/1.1.

use std::io;
use std::sync::Arc;

use futures::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{Message, handshake::derive_accept_key, protocol::Role},
};

use crate::engine::{HttpPart, Out, Shared};
use crate::protocol::Protocol;

const MAX_HEAD: u64 = 16 * 1024;
const MAX_BODY: usize = 16 * 1024 * 1024;

pub(crate) async fn accept(listener: TcpListener, shared: Arc<Shared>) {
    while let Ok((tcp, _)) = listener.accept().await {
        tokio::spawn(connection(tcp, shared.clone()));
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
        let query: Map<String, Value> = query
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| {
                let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
                (key.to_owned(), Value::String(value.to_owned()))
            })
            .collect();
        let headers: Map<String, Value> = self
            .headers
            .iter()
            .map(|(key, value)| (key.clone(), Value::String(value.clone())))
            .collect();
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
}

async fn read_head<R: AsyncBufRead + Unpin>(stream: &mut R) -> io::Result<Head> {
    let mut limited = stream.take(MAX_HEAD);
    let mut line = String::new();
    limited.read_line(&mut line).await?;
    let mut request = line.split_whitespace();
    let (Some(method), Some(target)) = (request.next(), request.next()) else {
        return Err(io::ErrorKind::InvalidData.into());
    };
    let (method, target) = (method.to_owned(), target.to_owned());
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
    let Some(key) = head.header("sec-websocket-key") else {
        return write_unary(stream.get_mut(), 400, &json!("missing sec-websocket-key")).await;
    };
    let mut answer = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n",
        derive_accept_key(key.as_bytes())
    );
    if let Some(protocol) = head
        .header("sec-websocket-protocol")
        .and_then(|offered| offered.split(',').next())
    {
        answer.push_str(&format!("Sec-WebSocket-Protocol: {}\r\n", protocol.trim()));
    }
    answer.push_str("\r\n");
    stream.write_all(answer.as_bytes()).await?;
    stream.flush().await?;
    let ws = WebSocketStream::from_raw_socket(stream, Role::Server, None).await;
    let (tx, rx) = mpsc::channel(256);
    shared.open(conn, Out::Ws(tx, 0)).await;
    shared
        .push(conn, head.frame(("upgrade", json!("websocket"))))
        .await;
    run_socket(ws, conn, shared, rx).await;
    Ok(())
}

/// Records what the peer sends on `ws` and writes what the engine queues on `rx`,
/// until the peer closes or the engine drops `rx`'s sender.
pub(crate) async fn run_socket<S>(
    ws: WebSocketStream<S>,
    conn: usize,
    shared: Arc<Shared>,
    mut rx: mpsc::Receiver<Message>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (mut sink, mut stream) = ws.split();
    let read = async {
        let mut close = Value::Null;
        while let Some(message) = stream.next().await {
            match message {
                Ok(Message::Close(frame)) => {
                    if let Some(frame) = frame {
                        close =
                            json!({"code": u16::from(frame.code), "reason": frame.reason.as_str()});
                    }
                    break;
                }
                Ok(message @ (Message::Text(_) | Message::Binary(_))) => {
                    shared.push(conn, Protocol::decode(&message)).await;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        shared.push(conn, json!({ "close": close })).await;
    };
    let write = async {
        while let Some(message) = rx.recv().await {
            if sink.send(message).await.is_err() {
                break;
            }
        }
    };
    tokio::select! {
        () = read => {}
        () = write => {}
    }
    // Sends the reply to the peer's close, or our own close when the fake drops.
    let _ = sink.close().await;
}

async fn http(
    mut stream: BufReader<TcpStream>,
    head: Head,
    conn: usize,
    shared: Arc<Shared>,
) -> io::Result<()> {
    let body = read_body(&mut stream, &head).await?;
    let body = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).to_string()))
    };
    let (tx, mut rx) = mpsc::channel(256);
    shared.open(conn, Out::Http(tx)).await;
    shared.push(conn, head.frame(("body", body))).await;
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
    let too_large = || io::Error::from(io::ErrorKind::InvalidData);
    if head
        .header("transfer-encoding")
        .is_some_and(|value| value.eq_ignore_ascii_case("chunked"))
    {
        let mut body = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            (&mut *stream).take(MAX_HEAD).read_line(&mut line).await?;
            let size = line.trim().split(';').next().unwrap_or("");
            let size = usize::from_str_radix(size, 16).map_err(|_| too_large())?;
            if size == 0 {
                // The trailer section ends at an empty line.
                loop {
                    line.clear();
                    if (&mut *stream).take(MAX_HEAD).read_line(&mut line).await? == 0
                        || line.trim().is_empty()
                    {
                        return Ok(body);
                    }
                }
            }
            if body.len() + size > MAX_BODY {
                return Err(too_large());
            }
            let start = body.len();
            body.resize(start + size + 2, 0);
            stream
                .read_exact(body.get_mut(start..).unwrap_or_default())
                .await?;
            body.truncate(start + size);
        }
    }
    let length = head
        .header("content-length")
        .map_or(Ok(0), str::parse::<usize>)
        .map_err(|_| too_large())?;
    if length > MAX_BODY {
        return Err(too_large());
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

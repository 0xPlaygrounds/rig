use super::*;
use crate::ws_client::Frame;
use bytes::Bytes;
use futures::{FutureExt as _, SinkExt as _, StreamExt as _};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::{Role, WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, accept_async_with_config, connect_async};

fn unbuffered() -> Option<WebSocketConfig> {
    Some(WebSocketConfig::default().write_buffer_size(0))
}

async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), future)
        .await
        .expect("in time")
}

async fn pair() -> (WebSocket, WebSocketStream<MaybeTlsStream<TcpStream>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("ws://{}/socket", listener.local_addr().expect("address"));
    let server = async {
        let (stream, _) = listener.accept().await.expect("accept");
        tune(&stream).expect("the options are set");
        let socket = accept_async_with_config(stream, unbuffered()).await;
        accepted(socket.expect("upgrade")).expect("unbuffered")
    };
    let (server, client) = tokio::join!(server, connect_async(url));
    (server, client.expect("connect").0)
}

#[tokio::test]
async fn text_and_binary_cross_both_ways() {
    let (mut server, mut client) = pair().await;
    assert_eq!(server.status, http::StatusCode::SWITCHING_PROTOCOLS);
    assert!(server.headers.is_empty());
    let bytes = Bytes::from_static(b"\x00\xff");

    let text = Frame::Text("down".to_owned());
    server.sink.send(text).await.expect("text");
    let binary = Frame::Binary(bytes.clone());
    server.sink.send(binary).await.expect("binary");
    for sent in [Message::text("down"), Message::binary(bytes.clone())] {
        let read = within(client.next()).await.expect("a frame");
        assert_eq!(read.expect("read"), sent);
    }

    client.send(Message::text("up")).await.expect("text");
    let binary = Message::binary(bytes.clone());
    client.send(binary).await.expect("binary");
    for sent in [Frame::Text("up".to_owned()), Frame::Binary(bytes)] {
        let read = within(server.stream.next()).await.expect("a frame");
        assert_eq!(read.expect("read"), sent);
    }
}

#[tokio::test]
async fn a_ping_is_answered_and_reaches_the_stream() {
    let (mut server, mut client) = pair().await;
    client.send(Message::Ping("p".into())).await.expect("ping");
    let ping = within(server.stream.next()).await.expect("a frame");
    assert_eq!(ping.expect("read"), Frame::Ping("p".into()));
    // The server keeps reading, which is what sends the queued pong.
    let answered = within(async {
        tokio::select! {
            frame = server.stream.next() => Err(frame),
            pong = client.next() => Ok(pong),
        }
    });
    let pong = answered.await.expect("no further frame");
    let pong = pong.expect("a frame").expect("read");
    assert_eq!(pong, Message::Pong("p".into()));
}

#[tokio::test]
async fn the_reply_to_a_peers_close_has_left_when_the_stream_yields_that_close() {
    let (mut server, mut client) = pair().await;
    client.close(None).await.expect("close");
    let close = within(server.stream.next()).await.expect("a frame");
    assert_eq!(close.expect("read"), Frame::Close(None));
    // The server is not polled again before the peer reads the reply.
    let reply = within(client.next()).await.expect("a frame");
    assert_eq!(reply.expect("read"), Message::Close(None));
    server.sink.close().await.expect("the sink's close flushes");
    assert!(within(server.stream.next()).await.is_none());
}

/// A server over an I/O that is not TCP and holds bytes until it is flushed,
/// as TLS does, and its peer. `capacity` bytes fit in each direction.
async fn buffering(capacity: usize) -> (WebSocket, WebSocketStream<tokio::io::DuplexStream>) {
    let (ours, theirs) = tokio::io::duplex(capacity);
    let ours = tokio::io::BufStream::new(ours);
    let socket = WebSocketStream::from_raw_socket(ours, Role::Server, unbuffered()).await;
    let client = WebSocketStream::from_raw_socket(theirs, Role::Client, unbuffered()).await;
    (accepted(socket).expect("unbuffered"), client)
}

#[tokio::test]
async fn a_buffering_io_sends_frames_and_the_close_reply() {
    let (mut server, mut client) = buffering(1024).await;
    let text = Frame::Text("down".to_owned());
    server.sink.send(text).await.expect("text");
    let read = within(client.next()).await.expect("a frame");
    assert_eq!(read.expect("read"), Message::text("down"));

    client.close(None).await.expect("close");
    let close = within(server.stream.next()).await.expect("a frame");
    assert_eq!(close.expect("read"), Frame::Close(None));
    let reply = within(client.next()).await.expect("the reply was flushed");
    assert_eq!(reply.expect("read"), Message::Close(None));
}

/// A server that has read its peer's close and whose reply waits in the I/O.
async fn waiting_reply() -> (WebSocket, WebSocketStream<tokio::io::DuplexStream>) {
    let (mut server, mut client) = buffering(8).await;
    // This frame is 8 bytes, so the reply waits until the peer reads it.
    let text = Frame::Text("filled".to_owned());
    server.sink.send(text).await.expect("text");
    client.close(None).await.expect("close");
    let cancelled = server.stream.next().now_or_never();
    assert!(cancelled.is_none(), "the reply waits: {cancelled:?}");
    (server, client)
}

#[tokio::test]
async fn a_peer_that_drops_after_its_close_still_reports_that_close() {
    let (mut server, client) = waiting_reply().await;
    drop(client);
    server.sink.flush().await.expect("the peer has closed");
    let close = within(server.stream.next()).await.expect("a frame");
    assert_eq!(close.expect("read"), Frame::Close(None));
    assert!(within(server.stream.next()).await.is_none());
    server.sink.close().await.expect("the peer has closed");
}

#[tokio::test]
async fn a_close_is_read_when_an_unbuffered_io_refuses_the_reply() {
    let (ours, theirs) = tokio::io::duplex(1024);
    let socket = WebSocketStream::from_raw_socket(ours, Role::Server, unbuffered()).await;
    let mut server = accepted(socket).expect("unbuffered");
    let mut client = WebSocketStream::from_raw_socket(theirs, Role::Client, None).await;
    client.close(None).await.expect("close");
    drop(client);
    let close = within(server.stream.next()).await.expect("a frame");
    assert_eq!(close.expect("read"), Frame::Close(None));
    assert!(within(server.stream.next()).await.is_none());
}

#[tokio::test]
async fn closing_the_sink_sends_the_close_reply_a_cancelled_read_left() {
    let (mut server, mut client) = waiting_reply().await;
    let closed = async {
        server.sink.close().await.expect("the sink's close flushes");
        drop(server);
    };
    let read = async { [client.next().await, client.next().await] };
    let ((), read) = within(async { tokio::join!(closed, read) }).await;
    let read = read.map(|frame| frame.expect("a frame").expect("read"));
    assert_eq!(read, [Message::text("filled"), Message::Close(None)]);
}

#[tokio::test]
async fn a_dropped_peer_ends_the_stream_with_no_close_frame() {
    let (mut server, client) = pair().await;
    drop(client);
    let end = within(server.stream.next()).await;
    assert!(end.is_none(), "no close frame and no error: {end:?}");
}

#[tokio::test]
async fn a_socket_with_a_write_buffer_is_refused() {
    let (ours, _theirs) = tokio::io::duplex(1024);
    let socket = WebSocketStream::from_raw_socket(ours, Role::Server, None).await;
    let error = accepted(socket).err().expect("refused");
    assert!(matches!(error, Error::Permanent(_)), "{error:?}");
    assert!(error.to_string().contains("131072 bytes"), "{error}");
}

#[tokio::test]
async fn tune_sets_the_options_of_a_folded_link() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("address");
    let (accepted, _client) = tokio::join!(listener.accept(), TcpStream::connect(address));
    let (stream, _) = accepted.expect("accept");
    assert!(!stream.nodelay().expect("the option reads"));
    tune(&stream).expect("the options are set");
    assert!(stream.nodelay().expect("the option reads"));
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let unsent = socket2::SockRef::from(&stream).tcp_notsent_lowat();
        assert_eq!(unsent.ok(), Some(4 * 1024));
    }
}

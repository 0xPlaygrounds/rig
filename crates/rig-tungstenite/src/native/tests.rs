use super::*;
use rig_http::http_client::StatusCode;

/// The live shape of a rejected upgrade, recorded against the real
/// endpoint: status, request id, and the provider's error envelope.
const REJECTION_BODY: &str = r#"{"error":{"message":"Incorrect API key provided: sk-inval***-key.","type":"invalid_request_error","code":"invalid_api_key","param":null},"status":401}"#;

fn handshake_rejection(
    status: u16,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> tungstenite::Error {
    let mut response = http::Response::builder().status(status);
    for (name, value) in headers {
        response = response.header(*name, *value);
    }
    tungstenite::Error::Http(Box::new(
        response
            .body(body.map(|body| body.as_bytes().to_vec()))
            .expect("response should build"),
    ))
}

#[test]
fn a_rejected_upgrade_keeps_its_status_headers_and_body() {
    let error = from_tungstenite(handshake_rejection(
        401,
        &[("x-request-id", "req_websocket_1")],
        Some(REJECTION_BODY),
    ));

    assert!(
        matches!(&error, Error::InvalidStatusCodeWithDetails { status, body, headers }
            if *status == StatusCode::UNAUTHORIZED
                && body == REJECTION_BODY
                && headers.get("x-request-id").and_then(|v| v.to_str().ok())
                    == Some("req_websocket_1")),
        "the rejection must survive whole, got {error:?}"
    );
}

/// A `429` upgrade carries rate-limit metadata its caller needs (rig#2210).
#[test]
fn a_rejection_keeps_rate_limit_headers() {
    let error = from_tungstenite(handshake_rejection(
        429,
        &[("retry-after", "20"), ("x-ratelimit-remaining", "0")],
        Some("{}"),
    ));

    let headers = error
        .non_success_headers()
        .expect("headers should be preserved");
    assert_eq!(
        headers.get("retry-after").and_then(|v| v.to_str().ok()),
        Some("20")
    );
    assert_eq!(
        headers
            .get("x-ratelimit-remaining")
            .and_then(|v| v.to_str().ok()),
        Some("0")
    );
}

/// An upgrade refused without a body still carries its status, which is
/// more than the display string preserved.
#[test]
fn a_rejection_without_a_body_keeps_the_status() {
    let error = from_tungstenite(handshake_rejection(503, &[], None));

    assert_eq!(
        error.non_success_status(),
        Some(StatusCode::SERVICE_UNAVAILABLE)
    );
}

#[test]
fn every_rejection_status_survives() {
    for status in [400u16, 401, 403, 404, 429, 500, 503] {
        let error = from_tungstenite(handshake_rejection(status, &[], Some("{}")));
        assert_eq!(
            error.non_success_status(),
            Some(StatusCode::from_u16(status).expect("status should be valid")),
            "status {status} should survive"
        );
    }
}

/// A failure that never reached the provider has no response to preserve —
/// for **every** non-`Http` variant, not just the one that is easy to
/// construct. `Http` is the only variant carrying a provider response, so
/// this enumeration is what pins that boundary; a new variant mapped to a
/// non-success status by accident would invent a provider answer that
/// never existed.
///
/// Each also says whether a second send may pass: only a connection that
/// dropped or could not be made may, and a TLS failure.
///
/// `Tls` is absent because its variants depend on the TLS backend.
#[test]
fn every_transport_failure_keeps_no_response_and_says_its_retry_class() {
    let header = http::header::HeaderName::from_bytes(b"not a header")
        .expect_err("an invalid header name should not parse");
    let cases: Vec<(tungstenite::Error, bool)> = vec![
        (tungstenite::Error::ConnectionClosed, true),
        (tungstenite::Error::AlreadyClosed, false),
        (
            tungstenite::Error::Io(std::io::Error::from(std::io::ErrorKind::ConnectionReset)),
            true,
        ),
        (
            tungstenite::Error::Io(std::io::Error::from(std::io::ErrorKind::InvalidData)),
            false,
        ),
        (
            tungstenite::Error::Capacity(tungstenite::error::CapacityError::TooManyHeaders),
            false,
        ),
        (
            tungstenite::Error::Protocol(tungstenite::error::ProtocolError::HandshakeIncomplete),
            true,
        ),
        (
            tungstenite::Error::Protocol(
                tungstenite::error::ProtocolError::ResetWithoutClosingHandshake,
            ),
            true,
        ),
        (
            tungstenite::Error::Protocol(tungstenite::error::ProtocolError::SendAfterClosing),
            false,
        ),
        (
            tungstenite::Error::WriteBufferFull(Box::new(tungstenite::Message::Text(
                "queued".into(),
            ))),
            true,
        ),
        (tungstenite::Error::AttackAttempt, false),
        (
            tungstenite::Error::Url(tungstenite::error::UrlError::UnableToConnect(
                "refused".into(),
            )),
            true,
        ),
        (
            tungstenite::Error::Url(tungstenite::error::UrlError::NoPathOrQuery),
            false,
        ),
        (tungstenite::Error::HttpFormat(header.into()), false),
    ];

    for (error, transient) in cases {
        let expected = error.to_string();
        let mapped = from_tungstenite(error);

        assert_eq!(
            matches!(mapped, Error::Transient(_)),
            transient,
            "a dropped or unmade connection is transient, anything else permanent: {mapped:?}"
        );
        assert!(
            matches!(mapped, Error::Transient(_) | Error::Permanent(_)),
            "a failure with no provider response has no status: {mapped:?}"
        );
        assert_eq!(mapped.non_success_status(), None);
        assert_eq!(mapped.non_success_body(), None);
        assert!(
            mapped.to_string().contains(&expected),
            "the transport's own message must survive: {mapped}"
        );
    }
}

/// The connect timeout's message is part of the caller-visible surface: it
/// is what a host sees on a hung handshake, and it changed when the
/// timeout moved from the session to the backend (rig#2426, recorded in
/// MIGRATING.md). Pin it so a further change is deliberate.
#[test]
fn the_connect_timeout_names_itself_and_its_duration() {
    let error = Error::transient(ConnectTimeout(Duration::from_secs(30)));

    assert!(
        error
            .to_string()
            .contains("timed out connecting the websocket after 30s"),
        "the timeout should name itself and its duration, got {error}"
    );
    // A timeout never reached the provider, so it carries no response.
    assert_eq!(error.non_success_status(), None);
}

/// The handshake request must carry the caller's auth headers onto the
/// websocket scheme.
#[test]
fn the_client_request_keeps_the_callers_headers() {
    let request = Request::builder()
        .method(http::Method::GET)
        .uri("wss://api.openai.com/v1/responses")
        .header(http::header::AUTHORIZATION, "Bearer test-key")
        .body(NoBody)
        .expect("request should build");

    let request = client_request(request).expect("client request should build");

    assert_eq!(
        request
            .headers()
            .get(http::header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok()),
        Some("Bearer test-key")
    );
    // `into_client_request` supplied the handshake headers.
    assert!(request.headers().contains_key("sec-websocket-key"));
}

/// A loopback server that runs `serve` on the one socket it accepts.
pub(super) async fn serve<F, Fut>(serve: F) -> (String, tokio::task::JoinHandle<Fut::Output>)
where
    F: FnOnce(tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>) -> Fut + Send + 'static,
    Fut: Future + Send,
    Fut::Output: Send + 'static,
{
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("ws://{}/socket", listener.local_addr().expect("address"));
    let accepted = async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let socket = tokio_tungstenite::accept_async(stream)
            .await
            .expect("upgrade");
        serve(socket).await
    };
    (url, tokio::spawn(accepted))
}

async fn connect(url: &str) -> rig_http::ws_client::WebSocket {
    let request = Request::builder().uri(url).body(NoBody).expect("request");
    TungsteniteClient::new()
        .connect(request, ConnectOptions::new())
        .await
        .expect("the upgrade is accepted")
}

/// What a flush means on this edge: nothing waits in user space or for an
/// acknowledgement, and on Linux the kernel holds 4 KiB unsent at most.
#[tokio::test]
async fn an_opened_socket_has_the_settings_of_a_folded_link() {
    let (url, _served) = serve(|socket| async move { drop(socket) }).await;
    let request = url.into_client_request().expect("request");
    let (socket, _) = handshake(request, None).await.expect("the upgrade");
    let tcp = socket.get_ref().get_ref();
    let no_delay = tcp.nodelay().expect("the option reads");
    assert_eq!((socket.get_config().write_buffer_size, no_delay), (0, true));
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let unsent = socket2::SockRef::from(tcp).tcp_notsent_lowat();
        assert_eq!(unsent.ok(), Some(4 * 1024));
    }
}

#[tokio::test]
async fn the_reply_to_a_peers_close_has_left_when_the_stream_yields_that_close() {
    use futures::{SinkExt as _, StreamExt as _};
    use rig_http::ws_client::Frame;
    use tungstenite::Message;

    let (replied_tx, replied) = tokio::sync::oneshot::channel();
    let (url, served) = serve(|mut socket| async move {
        socket.send(Message::text("one")).await.expect("text");
        socket.send(Message::Ping("p".into())).await.expect("ping");
        socket.close(None).await.expect("close");
        let mut read = Vec::new();
        while let Some(Ok(message)) = socket.next().await {
            if message.is_close() {
                replied_tx.send(()).expect("the test waits");
                break;
            }
            read.push(message);
        }
        read
    })
    .await;

    let mut socket = connect(&url).await;
    assert_eq!(socket.status, http::StatusCode::SWITCHING_PROTOCOLS);
    assert!(socket.headers.contains_key("sec-websocket-accept"));
    let text = socket.stream.next().await.expect("a frame").expect("read");
    assert_eq!(text, Frame::Text("one".to_owned()));
    let ping = socket.stream.next().await.expect("a frame").expect("read");
    assert_eq!(ping, Frame::Ping("p".into()));
    let close = socket.stream.next().await.expect("a frame").expect("read");
    assert_eq!(close, Frame::Close(None));
    // Nothing is polled between the close being yielded and the peer reading the reply.
    tokio::time::timeout(std::time::Duration::from_secs(5), replied)
        .await
        .expect("the reply was flushed before the close was yielded")
        .expect("the server reads the reply");
    // Closing the sink sends no second close, and the stream ends after the close.
    socket.sink.close().await.expect("the sink's close flushes");
    assert!(socket.stream.next().await.is_none());
    let read = served.await.expect("server");
    assert_eq!(
        read,
        vec![Message::Pong("p".into())],
        "the ping was answered"
    );
}

#[tokio::test]
async fn a_close_is_a_frame_this_side_sends_and_the_sinks_close_sends_none() {
    use futures::{SinkExt as _, StreamExt as _};
    use rig_http::ws_client::{CloseFrame, Frame};
    use tungstenite::Message;

    let (url, served) = serve(|mut socket| async move {
        let mut read = Vec::new();
        while let Some(Ok(message)) = socket.next().await {
            read.push(message);
        }
        read
    })
    .await;

    let mut socket = connect(&url).await;
    let status = CloseFrame {
        code: 1000,
        reason: "done".to_owned(),
    };
    socket
        .sink
        .send(Frame::Text("last".to_owned()))
        .await
        .expect("text");
    socket
        .sink
        .send(Frame::Close(Some(status.clone())))
        .await
        .expect("close");
    socket.sink.close().await.expect("the sink's close flushes");
    let echoed = socket
        .stream
        .next()
        .await
        .expect("the peer's close")
        .expect("read");
    assert_eq!(echoed, Frame::Close(Some(status)));
    assert!(socket.stream.next().await.is_none());
    drop(socket);
    let read = served.await.expect("server");
    let closes = read.iter().filter(|message| message.is_close()).count();
    assert_eq!(
        (read.len(), closes),
        (2, 1),
        "one text and one close: {read:?}"
    );
    assert_eq!(read.first(), Some(&Message::text("last")));
}

#[tokio::test]
async fn closing_the_sink_flushes_what_was_sent_and_starts_no_close() {
    use futures::{SinkExt as _, StreamExt as _};
    use rig_http::ws_client::Frame;

    let (url, served) = serve(|mut socket| async move {
        let mut read = Vec::new();
        while let Some(Ok(message)) = socket.next().await {
            read.push(message);
        }
        read
    })
    .await;
    let mut socket = connect(&url).await;
    let last = Frame::Text("last".to_owned());
    socket.sink.send(last).await.expect("text");
    socket.sink.close().await.expect("the sink's close flushes");
    drop(socket);
    let read = served.await.expect("server");
    assert_eq!(read, vec![tungstenite::Message::text("last")]);
}

#[tokio::test]
async fn a_peer_that_drops_the_transport_ends_the_stream_with_no_close_frame() {
    use futures::StreamExt as _;

    let (url, served) = serve(|socket| async move { drop(socket) }).await;
    let mut socket = connect(&url).await;
    served.await.expect("server");
    let end = socket.stream.next().await;
    assert!(end.is_none(), "no close frame and no error: {end:?}");
}

/// The sender waits on a write, then the reader flushes the reply to a close
/// from another task: room to write wakes both.
#[tokio::test]
async fn a_reader_flushing_its_reply_keeps_the_senders_wake() {
    use futures::{SinkExt as _, StreamExt as _};
    use rig_http::ws_client::Frame;
    use std::task::{Context, Wake, Waker};

    struct Woken(tokio::sync::Notify);
    impl Wake for Woken {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.notify_one();
        }
    }

    let (read_tx, read) = tokio::sync::oneshot::channel::<()>();
    let (url, served) = serve(|mut socket| async move {
        socket.send(tungstenite::Message::Close(None)).await.ok();
        read.await.ok();
        while let Some(Ok(_)) = socket.next().await {}
    })
    .await;
    let mut socket = connect(&url).await;
    let sender = std::sync::Arc::new(Woken(tokio::sync::Notify::new()));
    let waker = Waker::from(sender.clone());
    let mut cx = Context::from_waker(&waker);
    // The peer reads nothing, so the socket fills and a flush waits.
    while socket.sink.as_mut().poll_flush(&mut cx).is_ready() {
        let megabyte = Frame::Text("x".repeat(1 << 20));
        socket.sink.as_mut().start_send(megabyte).expect("queued");
    }
    // The reader, on this task, reads the close and waits to flush its reply.
    assert!(futures::poll!(socket.stream.next()).is_pending());
    read_tx.send(()).expect("the server waits");
    let woken = tokio::time::timeout(std::time::Duration::from_secs(5), sender.0.notified());
    woken
        .await
        .expect("the sender is woken when the socket has room");
    served.abort();
}

use super::*;
use bytes::Bytes;

/// Every frame the protocol carries must survive a round trip through
/// tungstenite's own representation, or a session sees the wrong event.
#[test]
fn frames_round_trip_through_tungstenite() {
    let cases = [
        Frame::Text("{\"type\":\"response.create\"}".to_string()),
        Frame::Binary(Bytes::from_static(b"\x00\x01")),
        Frame::Ping(Bytes::from_static(b"ping")),
        Frame::Pong(Bytes::new()),
        Frame::Close(Some(CloseFrame {
            code: 1000,
            reason: "done".to_string(),
        })),
        Frame::Close(None),
    ];

    for frame in cases {
        assert_eq!(
            from_message(into_message(frame.clone())),
            Some(frame.clone()),
            "frame should round-trip"
        );
    }
}

/// A raw frame is not protocol payload: it must be skipped, not handed on
/// as bytes a session would try to parse.
#[test]
fn a_raw_frame_carries_no_protocol_payload() {
    let raw = Message::Frame(tungstenite::protocol::frame::Frame::message(
        Bytes::from_static(b"raw"),
        tungstenite::protocol::frame::coding::OpCode::Data(
            tungstenite::protocol::frame::coding::Data::Binary,
        ),
        true,
    ));

    assert_eq!(from_message(raw), None);
}

/// The reader notes its wait, the sender's flush waits, and then the reader's
/// flush waits on the waker it was given first: room to write wakes the sender.
#[tokio::test]
async fn a_write_waker_made_before_the_other_half_waited_wakes_it_too() {
    use crate::tungstenite::tests::serve;
    use futures::StreamExt as _;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest as _;

    struct Woken(tokio::sync::Notify);
    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.notify_one();
        }
    }

    let (read_tx, read) = tokio::sync::oneshot::channel::<()>();
    let (url, served) = serve(|mut socket| async move {
        read.await.ok();
        while let Some(Ok(_)) = socket.next().await {}
    })
    .await;
    let request = url.into_client_request().expect("request");
    let (socket, _) = crate::tungstenite::handshake(request, None)
        .await
        .expect("the upgrade");
    let (mut up, down) = split(socket, Handle::current());
    let sender = Arc::new(Woken(tokio::sync::Notify::new()));
    let (sender_waker, reader_waker) = (Waker::from(sender.clone()), Waker::noop());
    let earlier = down.shared.register(1, &Context::from_waker(reader_waker));
    // The peer reads nothing, so the socket fills and the sender's flush waits.
    let mut cx = Context::from_waker(&sender_waker);
    while Pin::new(&mut up).poll_flush(&mut cx).is_ready() {
        let megabyte = Frame::Text("x".repeat(1 << 20));
        Pin::new(&mut up).start_send(megabyte).expect("queued");
    }
    let flushed = down
        .shared
        .poll(|socket| socket.poll_flush(&mut Context::from_waker(earlier)));
    assert!(flushed.is_pending());
    read_tx.send(()).expect("the server waits");
    let woken = tokio::time::timeout(std::time::Duration::from_secs(5), sender.0.notified());
    woken
        .await
        .expect("the sender is woken when the socket has room");
    served.abort();
}

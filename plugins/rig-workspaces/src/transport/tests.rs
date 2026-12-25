#[cfg(unix)]
mod unix_tests {
    use std::io::{self, Read, Write};
    use std::net::Shutdown;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    use rig_harness::rig_ecs::tasks::Wake;
    use rig_hold::ClientFrame;
    use serde_json::json;

    use crate::protocol::{
        MAX_JSON_LINE, TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget, control_socket_path,
        services_dir,
    };
    use crate::tests::socket::{TIMEOUT, TempHome, accept, need_ok, request};
    use crate::transport::{
        CHANNEL_CAPACITY, DiscoveryUpdate, INPUT_BYTES, SessionEvent, WorkspaceSession, discover,
        list_local_workspaces,
    };

    #[test]
    fn first_frame_is_resize_and_chunked_output_and_exit_decode() {
        let home = TempHome::new("tr1");
        let listener = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-demo.sock")
        ));
        let session = WorkspaceSession::connect(
            home.path().to_owned(),
            WorkspaceTarget::local("demo"),
            90,
            30,
            Wake::default(),
            Arc::default(),
        );
        let mut stream = need_ok!(accept(thread::yield_now, &listener));
        let mut first = [0; 5];
        need_ok!(stream.read_exact(&mut first));
        assert_eq!(first, [TAG_RESIZE, 90, 0, 30, 0]);

        for byte in [TAG_DATA, 5, 0, 0, 0]
            .into_iter()
            .chain(*b"hello")
            .chain([TAG_EXIT, 42, 0, 0, 0])
        {
            need_ok!(stream.write_all(&[byte]));
        }
        assert_eq!(
            collect(&session, 3),
            [
                SessionEvent::Connected { direct: true },
                SessionEvent::Output(b"hello".to_vec()),
                SessionEvent::Exited(42),
            ]
        );
    }

    #[test]
    fn remote_open_error_and_discovery_work_over_control_sock() {
        let home = TempHome::new("tr2");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let dir = services_dir(home.path());
        let local_sock = dir.join("term-alpha.sock");
        let _local = need_ok!(UnixListener::bind(&local_sock));
        need_ok!(std::fs::write(dir.join("term-file.sock"), []));
        need_ok!(std::os::unix::fs::symlink(
            &local_sock,
            dir.join("term-link.sock")
        ));
        assert_eq!(list_local_workspaces(home.path()), ["alpha"]);

        let rx = discover(home.path().to_owned(), Wake::default());
        let reply = |expected, bytes: &[u8]| {
            request(thread::yield_now, &listener, expected)?.write_all(bytes)
        };
        need_ok!(reply(json!({"peers":{}}), b"{\"peers\":[{\"alias\":\"box2\",\"id\":\"p1\",\"connected\":false,\"direct\":false}]}\n"));
        need_ok!(reply(
            json!({"services":{"peer":{"alias":"box2","id":"p1"}}}),
            b"{\"services\":[\"term-main\",\"agents\",\"term-alpha\",\"term-main\"],\"id\":\"p1\",\"direct\":true}\n"
        ));
        wait_until(|| rx.is_closed());
        let update = need_ok!(rx.try_recv());
        assert!(matches!(&update, DiscoveryUpdate::Peer(_)));
        if let DiscoveryUpdate::Peer(peer) = update {
            assert_eq!(peer.peer.alias, "box2");
            assert_eq!(peer.peer.id, "p1");
            assert!(peer.peer.connected && peer.peer.direct);
            assert_eq!(peer.error, None);
            assert_eq!(peer.names, ["alpha", "main"]);
        }
        assert!(matches!(rx.try_recv(), Ok(DiscoveryUpdate::Done(None))));
        assert!(rx.is_empty());

        let session = WorkspaceSession::connect(
            home.path().to_owned(),
            WorkspaceTarget::remote("box2", "missing"),
            80,
            24,
            Wake::default(),
            Arc::default(),
        );
        need_ok!(reply(
            json!({"open":{"peer":"box2", "service":"term-missing"}}),
            b"{\"error\":\"peer box2 refused\"}\n"
        ));
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::OpenError("peer box2 refused".to_owned())]
        );
    }

    fn pair(remote: bool) -> io::Result<(WorkspaceSession, UnixStream)> {
        let home = TempHome::new("pressure");
        let target = if remote {
            WorkspaceTarget::remote("peer", "demo")
        } else {
            WorkspaceTarget::local("demo")
        };
        let path = target
            .local_socket_path(home.path())
            .unwrap_or_else(|| control_socket_path(home.path()));
        let listener = UnixListener::bind(path)?;
        let session = WorkspaceSession::connect(
            home.path().to_owned(),
            target,
            80,
            24,
            Wake::default(),
            Arc::default(),
        );
        let stream = if remote {
            request(
                thread::yield_now,
                &listener,
                json!({"open":{"peer":"peer", "service":"term-demo"}}),
            )?
        } else {
            let mut stream = accept(thread::yield_now, &listener)?;
            stream.read_exact(&mut [0; 5])?;
            stream
        };
        Ok((session, stream))
    }

    #[track_caller]
    fn wait_until(mut ready: impl FnMut() -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !ready() {
            assert!(Instant::now() < deadline, "timed out waiting for transport");
            thread::yield_now();
        }
    }

    fn collect(session: &WorkspaceSession, count: usize) -> Vec<SessionEvent> {
        let mut got = Vec::new();
        wait_until(|| {
            got.extend(session.drain_events());
            got.len() >= count
        });
        got
    }

    #[test]
    fn constructed_targets_are_checked_before_connecting() {
        let home = TempHome::new("targets");
        for target in [
            WorkspaceTarget::local("a/b"),
            WorkspaceTarget::remote("peer", "A"),
            WorkspaceTarget::remote("a:b", "demo"),
        ] {
            assert!(target.local_socket_path(home.path()).is_none());
            let session = WorkspaceSession::connect(
                home.path().to_owned(),
                target,
                80,
                24,
                Wake::default(),
                Arc::default(),
            );
            assert!(matches!(
                collect(&session, 1).as_slice(),
                [SessionEvent::OpenError(_)]
            ));
        }
    }

    #[test]
    fn successful_open_without_identity_sends_neither_resize_nor_queued_input() {
        let (session, mut stream) = need_ok!(pair(true));
        assert!(session.send_input(b"pending\n".to_vec()));
        need_ok!(stream.write_all(b"{\"ok\":true,\"direct\":true}\n"));
        assert!(matches!(
            collect(&session, 1).as_slice(),
            [SessionEvent::OpenError(message)] if message.contains("missing peer ID")
        ));
        assert_eq!(need_ok!(stream.read(&mut [0])), 0);
    }

    #[test]
    fn open_reply_limit_counts_newline_but_not_the_binary_stream() {
        for len in [MAX_JSON_LINE - 1, MAX_JSON_LINE, MAX_JSON_LINE + 1] {
            let (session, mut stream) = need_ok!(pair(true));
            let mut line = b"{\"ok\":true,\"direct\":true,\"id\":\"p1\"}".to_vec();
            line.resize(len.min(MAX_JSON_LINE), b' ');
            if len > MAX_JSON_LINE {
                line.push(b'\n');
            }
            assert!(stream.write_all(&line).is_ok());
            if len >= MAX_JSON_LINE {
                // No newline can fit. Reject even without EOF or a newline.
                assert!(matches!(
                    collect(&session, 1).as_slice(),
                    [SessionEvent::Disconnected(_)]
                ));
                continue;
            }
            let mut tail = vec![b'\n'];
            // A maximum binary frame immediately after the last legal newline
            // is distinct from the bounded JSON line. Drain it before Exit.
            let bytes: Vec<_> = (0..=250u8).cycle().take(rig_hold::MAX_FRAME_LEN).collect();
            rig_hold::encode_data_frame(&bytes, &mut tail);
            tail.extend([TAG_EXIT, 0, 0, 0, 0]);
            need_ok!(stream.write_all(&tail));
            let mut events = collect(
                &session,
                2 + bytes.len().div_ceil(crate::transport::READ_CHUNK),
            );
            assert_eq!(events.pop(), Some(SessionEvent::Exited(0)));
            assert_eq!(
                events.first(),
                Some(&SessionEvent::Connected { direct: true })
            );
            let mut got = Vec::new();
            for event in events.into_iter().skip(1) {
                assert!(
                    matches!(&event, SessionEvent::Output(part) if part.len() <= crate::transport::READ_CHUNK)
                );
                if let SessionEvent::Output(part) = event {
                    got.extend(part);
                }
            }
            assert!(got == bytes);
        }
    }

    #[test]
    fn disconnect_follows_full_output_queue() {
        let (session, mut stream) = need_ok!(pair(false));
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::Connected { direct: true }]
        );
        let frames = [0, 1, 0, 0, 0, b'a'].repeat(CHANNEL_CAPACITY);
        assert!(stream.write_all(&frames).is_ok());
        assert!(stream.shutdown(Shutdown::Write).is_ok());
        // EOF proves the session observed closure before we free any queue slots.
        assert!(matches!(stream.read(&mut [0]), Ok(0)));
        wait_until(|| session.size.is_closed());
        assert!(session.in_rx.is_full());
        let mut got = collect(&session, CHANNEL_CAPACITY + 1);
        assert!(matches!(got.pop(), Some(SessionEvent::Disconnected(_))));
        assert_eq!(
            got,
            vec![SessionEvent::Output(vec![b'a']); CHANNEL_CAPACITY]
        );
        assert!(session.drain_events().is_empty());
    }

    #[test]
    fn a_short_input_does_not_pin_an_oversized_allocation() {
        let (session, _stream) = need_ok!(pair(true));
        let mut short = Vec::with_capacity(INPUT_BYTES + 1);
        short.push(b'x');
        assert!(session.send_input(short));
        let queued = session.input.take();
        assert_eq!(queued, b"x");
        assert!(queued.capacity() <= INPUT_BYTES);
    }

    #[test]
    fn six_hundred_keys_during_handshake_arrive_in_order() {
        let (session, mut stream) = need_ok!(pair(true));
        // Withhold the open reply until the entire burst is queued.
        let expected: Vec<_> = (0..=255u8).cycle().take(600).collect();
        for (index, &byte) in expected.iter().enumerate() {
            assert!(session.send_input(vec![byte]), "rejected key {index}");
        }
        assert!(stream.write_all(b"{\"ok\":true,\"id\":\"p1\"}\n").is_ok());
        let mut resize = [0; 5];
        assert!(stream.read_exact(&mut resize).is_ok());
        assert_eq!(resize, [TAG_RESIZE, 80, 0, 24, 0]);

        // Compare the byte stream, not the writer's choice of frame boundaries.
        let mut decoder = rig_hold::FrameDecoder::new();
        let mut got = Vec::new();
        let mut buf = [0; 4096];
        let deadline = Instant::now() + TIMEOUT;
        while got.len() < expected.len() && Instant::now() < deadline {
            let Ok(n @ 1..) = stream.read(&mut buf) else {
                break;
            };
            decoder.push(buf.split_at(n).0);
            while let Ok(Some(ClientFrame::Input(bytes))) = decoder.next_client_frame() {
                got.extend(bytes);
            }
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn buffered_exit_survives_writer_failure_under_output_pressure() {
        let (session, mut stream) = need_ok!(pair(false));
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::Connected { direct: true }]
        );
        // A single short write leaves the last output and exit behind a full queue.
        let count = CHANNEL_CAPACITY + 1;
        let mut frames = [TAG_DATA, 1, 0, 0, 0, b'x'].repeat(count);
        frames.extend([TAG_EXIT, 42, 0, 0, 0]);
        assert!(stream.write_all(&frames).is_ok());
        wait_until(|| session.in_rx.is_full());
        assert!(stream.shutdown(Shutdown::Read).is_ok());
        assert!(session.send_input(vec![1]));
        // The writer owns the resize receiver. Wait for it to die before
        // freeing output slots, so write failure races a blocked reader.
        wait_until(|| session.size.is_closed());
        let mut got = collect(&session, count + 1);
        assert_eq!(got.pop(), Some(SessionEvent::Exited(42)));
        assert_eq!(got, vec![SessionEvent::Output(vec![b'x']); count]);
        assert!(session.drain_events().is_empty());
    }

    #[test]
    fn sustained_output_cannot_hide_a_failed_writer() {
        let (session, mut stream) = need_ok!(pair(false));
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::Connected { direct: true }]
        );
        // Start with a full read: a short read can clear Tokio's readiness
        // even if the peer writes again before we release the blocked post.
        let burst = [TAG_DATA, 3, 0, 0, 0, b'x', b'x', b'x'].repeat(4 * CHANNEL_CAPACITY);
        need_ok!(stream.write_all(&burst));
        wait_until(|| session.in_rx.is_full());
        need_ok!(stream.shutdown(Shutdown::Read));
        assert!(session.send_input(vec![1]));
        wait_until(|| session.size.is_closed());

        // Feed another full read while the first is still being posted. Each
        // read spans several UI drains, so the task yields between reads.
        let deadline = Instant::now() + TIMEOUT;
        let disconnected = (0..16).any(|round| {
            while !session.in_rx.is_full() && !session.in_rx.is_closed() {
                assert!(Instant::now() < deadline, "reader stopped making progress");
                thread::yield_now();
            }
            if round % 4 == 0 {
                // The session may already be posting its final event.
                let _ = stream.write_all(&burst);
            }
            session
                .drain_events()
                .iter()
                .any(|event| matches!(event, SessionEvent::Disconnected(_)))
        });
        assert!(
            disconnected,
            "reader kept accepting output after writer failure"
        );
    }

    #[test]
    fn input_burst_during_handshake_survives_and_binary_read_ahead_is_kept() {
        let (session, mut stream) = need_ok!(pair(true));
        let mut expected = vec![1, 80, 0, 24, 0];
        let burst: Vec<_> = (0..=255u8).collect();
        for &byte in &burst {
            assert!(session.send_input(vec![byte]));
        }
        rig_hold::encode_data_frame(&burst, &mut expected);
        assert!(!session.send_input(vec![0xff; INPUT_BYTES - burst.len() + 1]));
        assert!(!session.send_input(vec![b'\n']));
        assert!(
            stream
                .write_all(b"{\"ok\":true,\"id\":\"p1\"}\n\x00\x01\x00\x00\x00\xff")
                .is_ok()
        );
        assert_eq!(
            collect(&session, 2),
            [
                SessionEvent::Connected { direct: false },
                SessionEvent::Output(vec![255])
            ]
        );
        let mut got = vec![0; expected.len()];
        let read = stream.read_exact(&mut got);
        assert!(read.is_ok(), "{read:?}");
        assert_eq!(got, expected);
        // Queue space returning must not silently re-enable input.
        assert!(!session.send_input(vec![b'\n']));
        session.send_resize(91, 32);
        let mut next = [0; 5];
        assert!(stream.read_exact(&mut next).is_ok());
        assert_eq!(next, [TAG_RESIZE, 91, 0, 32, 0]);
    }

    #[test]
    fn dropping_session_closes_silent_handshake_blocked_writer_and_backpressured_reader() {
        let (opening, mut waiting) = need_ok!(pair(true));
        drop(opening);
        assert!(matches!(waiting.read(&mut [0]), Ok(0)));

        let (session, mut stream) = need_ok!(pair(false));
        assert!(session.send_input(vec![7; INPUT_BYTES]));
        let mut header = [0; 5];
        assert!(stream.read_exact(&mut header).is_ok());
        // The server hasn't consumed the paste. The reader must still progress.
        assert!(stream.write_all(&[0, 1, 0, 0, 0, b'x']).is_ok());
        assert_eq!(
            collect(&session, 2),
            [
                SessionEvent::Connected { direct: true },
                SessionEvent::Output(vec![b'x'])
            ]
        );
        drop(session);
        let received = io::copy(&mut stream, &mut io::sink());
        assert!(received.is_ok_and(|n| n < INPUT_BYTES as u64));

        let (session, mut stream) = need_ok!(pair(false));
        assert!(
            stream
                .write_all(&[0, 1, 0, 0, 0, b'a'].repeat(CHANNEL_CAPACITY + 1))
                .is_ok()
        );
        wait_until(|| session.in_rx.is_full());
        drop(session);
        assert!(matches!(stream.read(&mut [0]), Ok(0)));
    }

    #[test]
    fn paste_split_at_holder_limit_and_resize_survives_full_byte_budget() {
        let (session, mut stream) = need_ok!(pair(true));
        let bytes = vec![9; rig_hold::MAX_FRAME_LEN + 1];
        assert!(session.send_input(bytes.clone()));
        assert!(!session.send_input(vec![7; INPUT_BYTES]));
        session.send_resize(90, 25);
        session.send_resize(110, 35);
        assert!(stream.write_all(b"{\"ok\":true,\"id\":\"p1\"}\n").is_ok());
        let mut wire = vec![0; bytes.len() + 20];
        assert!(stream.read_exact(&mut wire).is_ok());
        let mut decoder = rig_hold::FrameDecoder::new();
        decoder.push(&wire);
        assert_eq!(
            decoder.next_client_frame(),
            Ok(Some(ClientFrame::Resize { cols: 80, rows: 24 }))
        );
        let mut payload = Vec::new();
        let mut sizes = Vec::new();
        while let Ok(Some(frame)) = decoder.next_client_frame() {
            match frame {
                ClientFrame::Input(part) => payload.extend(part),
                ClientFrame::Resize { cols, rows } => sizes.push((cols, rows)),
            }
        }
        assert_eq!(sizes, [(110, 35)]);
        assert!(payload == bytes);
        assert!(!decoder.has_buffered_bytes());
    }
}

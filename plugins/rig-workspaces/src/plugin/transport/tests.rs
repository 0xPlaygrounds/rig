#[cfg(unix)]
mod unix_tests {
    use std::io::{self, Read, Write};
    use std::net::Shutdown;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::thread;
    use std::time::Instant;

    use crate::hold::ClientFrame;
    use rig_harness::rig_ecs::tasks::Wake;

    use crate::plugin::protocol::{TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget};
    use crate::plugin::tests::socket::{TIMEOUT, TempHome, accept, need_ok};
    use crate::plugin::transport::{
        CHANNEL_CAPACITY, INPUT_BYTES, Input, SessionEvent, WorkspaceSession, list_local_workspaces,
    };

    #[test]
    fn first_frame_is_resize_and_chunked_output_and_exit_decode() {
        let home = TempHome::new("tr1");
        let listener = need_ok!(UnixListener::bind(home.hold_dir().join("term-demo.sock")));
        let session = WorkspaceSession::connect(
            home.path().to_owned(),
            WorkspaceTarget::local("demo"),
            90,
            30,
            Wake::default(),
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
                SessionEvent::Connected,
                SessionEvent::Output(b"hello".to_vec()),
                SessionEvent::Exited(42),
            ]
        );
    }

    #[test]
    fn listing_skips_regular_files_and_symlinks() {
        let home = TempHome::new("tr2");
        let dir = home.hold_dir();
        let local_sock = dir.join("term-alpha.sock");
        let _local = need_ok!(UnixListener::bind(&local_sock));
        need_ok!(std::fs::write(dir.join("term-file.sock"), []));
        need_ok!(std::os::unix::fs::symlink(
            &local_sock,
            dir.join("term-link.sock")
        ));
        assert_eq!(list_local_workspaces(home.path()), ["alpha"]);
    }

    fn pair() -> io::Result<(WorkspaceSession, UnixStream)> {
        let home = TempHome::new("pressure");
        let target = WorkspaceTarget::local("demo");
        let path = target
            .local_socket_path(home.path())
            .ok_or(io::ErrorKind::InvalidInput)?;
        let listener = UnixListener::bind(path)?;
        let session =
            WorkspaceSession::connect(home.path().to_owned(), target, 80, 24, Wake::default());
        let mut stream = accept(thread::yield_now, &listener)?;
        stream.read_exact(&mut [0; 5])?;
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
            WorkspaceTarget::local("A"),
            WorkspaceTarget::local("a:b"),
        ] {
            assert!(target.local_socket_path(home.path()).is_none());
            let session =
                WorkspaceSession::connect(home.path().to_owned(), target, 80, 24, Wake::default());
            assert!(matches!(
                collect(&session, 1).as_slice(),
                [SessionEvent::OpenError(_)]
            ));
        }
    }

    #[test]
    fn maximum_output_frame_drains_before_exit() {
        let (session, mut stream) = need_ok!(pair());
        let mut tail = Vec::new();
        let bytes: Vec<_> = (0..=250u8)
            .cycle()
            .take(crate::hold::MAX_FRAME_LEN)
            .collect();
        crate::hold::encode_data_frame(&bytes, &mut tail);
        tail.extend([TAG_EXIT, 0, 0, 0, 0]);
        need_ok!(stream.write_all(&tail));
        let mut events = collect(
            &session,
            2 + bytes.len().div_ceil(crate::plugin::transport::READ_CHUNK),
        );
        assert_eq!(events.pop(), Some(SessionEvent::Exited(0)));
        assert_eq!(events.first(), Some(&SessionEvent::Connected));
        let mut got = Vec::new();
        for event in events.into_iter().skip(1) {
            assert!(
                matches!(&event, SessionEvent::Output(part) if part.len() <= crate::plugin::transport::READ_CHUNK)
            );
            if let SessionEvent::Output(part) = event {
                got.extend(part);
            }
        }
        assert!(got == bytes);
    }

    #[test]
    fn disconnect_follows_full_output_queue() {
        let (session, mut stream) = need_ok!(pair());
        assert_eq!(collect(&session, 1), [SessionEvent::Connected]);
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
        let input = Input::default();
        let mut short = Vec::with_capacity(INPUT_BYTES + 1);
        short.push(b'x');
        assert!(input.push(short));
        let queued = input.take();
        assert_eq!(queued, b"x");
        assert!(queued.capacity() <= INPUT_BYTES);
    }

    #[test]
    fn six_hundred_keys_arrive_in_order() {
        let (session, mut stream) = need_ok!(pair());
        let expected: Vec<_> = (0..=255u8).cycle().take(600).collect();
        for (index, &byte) in expected.iter().enumerate() {
            assert!(session.send_input(vec![byte]), "rejected key {index}");
        }

        // Compare the byte stream, not the writer's choice of frame boundaries.
        let mut decoder = crate::hold::FrameDecoder::new();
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
        let (session, mut stream) = need_ok!(pair());
        assert_eq!(collect(&session, 1), [SessionEvent::Connected]);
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
        let (session, mut stream) = need_ok!(pair());
        assert_eq!(collect(&session, 1), [SessionEvent::Connected]);
        // Start with a full read: a short read can clear Tokio's readiness
        // even if the holder writes again before we release the blocked post.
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
    fn overflow_preserves_queued_input_and_rejects_following_keys() {
        let input = Input::default();
        let burst: Vec<_> = (0..=255u8).collect();
        for &byte in &burst {
            assert!(input.push(vec![byte]));
        }
        assert!(!input.push(vec![0xff; INPUT_BYTES - burst.len() + 1]));
        assert!(!input.push(vec![b'\n']));
        assert_eq!(input.take(), burst);
        // Queue space returning must not silently re-enable input.
        assert!(!input.push(vec![b'\n']));
    }

    #[test]
    fn dropping_session_closes_blocked_writer_and_backpressured_reader() {
        let (session, mut stream) = need_ok!(pair());
        assert!(session.send_input(vec![7; INPUT_BYTES]));
        let mut header = [0; 5];
        assert!(stream.read_exact(&mut header).is_ok());
        // The server hasn't consumed the paste. The reader must still progress.
        assert!(stream.write_all(&[0, 1, 0, 0, 0, b'x']).is_ok());
        assert_eq!(
            collect(&session, 2),
            [SessionEvent::Connected, SessionEvent::Output(vec![b'x'])]
        );
        drop(session);
        let received = io::copy(&mut stream, &mut io::sink());
        assert!(received.is_ok_and(|n| n < INPUT_BYTES as u64));

        let (session, mut stream) = need_ok!(pair());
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
        let (session, mut stream) = need_ok!(pair());
        let bytes = vec![9; INPUT_BYTES];
        assert!(session.send_input(bytes.clone()));
        // A paste larger than the socket buffer keeps the writer occupied
        // until we drain it, so only the latest resize should follow it.
        let frames = bytes.len().div_ceil(crate::hold::MAX_FRAME_LEN);
        let mut wire = vec![0; bytes.len() + 5 * (frames + 1)];
        let (header, rest) = wire.split_at_mut(5);
        need_ok!(stream.read_exact(header));
        assert!(!session.send_input(vec![7]));
        session.send_resize(90, 25);
        session.send_resize(110, 35);
        need_ok!(stream.read_exact(rest));
        let mut decoder = crate::hold::FrameDecoder::new();
        decoder.push(&wire);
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

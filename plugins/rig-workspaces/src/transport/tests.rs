#[cfg(unix)]
mod unix_tests {
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::net::Shutdown;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use rig_harness::rig_ecs::tasks::Wake;
    use rig_hold::ClientFrame;

    use crate::protocol::{
        MAX_JSON_LINE, TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget, control_socket_path,
        services_dir,
    };
    use crate::transport::{
        CHANNEL_CAPACITY, INPUT_BYTES, SessionEvent, WorkspaceSession, discover_remote_async,
        list_local_workspaces,
    };

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempHome {
        root: PathBuf,
    }

    impl TempHome {
        fn new(tag: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let root = std::env::temp_dir().join(format!("rw-{tag}-{pid}-{n}"));
            let _ = std::fs::remove_dir_all(&root);
            let _ = std::fs::create_dir_all(services_dir(&root));
            Self { root }
        }

        fn path(&self) -> &Path {
            &self.root
        }
    }

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn first_frame_is_resize_and_chunked_output_and_exit_decode() {
        let home = TempHome::new("tr1");
        let sock_path = services_dir(home.path()).join("term-demo.sock");
        let bound = UnixListener::bind(&sock_path);
        assert!(
            bound.is_ok(),
            "failed to bind {}: {bound:?}",
            sock_path.display()
        );
        let Ok(listener) = bound else {
            return;
        };

        let server = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return Vec::new();
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut first_five = [0u8; 5];
            if stream.read_exact(&mut first_five).is_err() {
                return Vec::new();
            }
            // Send output frame 1 byte at a time, then an exit frame.
            let mut payload = Vec::new();
            payload.push(TAG_DATA);
            payload.extend_from_slice(&5u32.to_le_bytes());
            payload.extend_from_slice(b"hello");
            payload.push(TAG_EXIT);
            payload.extend_from_slice(&42i32.to_le_bytes());
            for b in &payload {
                let _ = stream.write_all(&[*b]);
                let _ = stream.flush();
            }
            first_five.to_vec()
        });

        let session = WorkspaceSession::connect(
            home.path().to_path_buf(),
            WorkspaceTarget::local("demo"),
            90,
            30,
            Wake::default(),
        );

        let got = collect(&session, 3);

        let first = server.join().unwrap_or_default();
        assert_eq!(first, vec![TAG_RESIZE, 90, 0, 30, 0]);
        assert!(got.contains(&SessionEvent::Connected { direct: true }));
        assert!(got.contains(&SessionEvent::Output(b"hello".to_vec())));
        assert!(got.contains(&SessionEvent::Exited(42)));
    }

    #[test]
    fn remote_open_error_and_discovery_work_over_control_sock() {
        let home = TempHome::new("tr2");
        let control = control_socket_path(home.path());
        let bound = UnixListener::bind(&control);
        assert!(
            bound.is_ok(),
            "failed to bind {}: {bound:?}",
            control.display()
        );
        let Ok(listener) = bound else {
            return;
        };

        // Also create a local socket file so local listing picks it up.
        let local_sock = services_dir(home.path()).join("term-alpha.sock");
        let _local_listener = UnixListener::bind(&local_sock);
        let dir = services_dir(home.path());
        assert!(std::fs::write(dir.join("term-file.sock"), []).is_ok());
        assert!(std::os::unix::fs::symlink(&local_sock, dir.join("term-link.sock")).is_ok());

        let server = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut line = String::new();
                let mut byte = [0u8; 1];
                while stream.read_exact(&mut byte).is_ok() {
                    let [b] = byte;
                    if b == b'\n' {
                        break;
                    }
                    line.push(char::from(b));
                }
                let reply = if line.contains("\"peers\"") {
                    "{\"peers\":[{\"alias\":\"box2\",\"id\":\"p1\",\"connected\":true,\"direct\":true}]}\n"
                } else if line.contains("\"services\"") {
                    "{\"services\":[\"term-main\",\"agents\"]}\n"
                } else if line.contains("\"open\"") {
                    "{\"error\":\"peer box2 refused\"}\n"
                } else {
                    "{\"error\":\"unexpected\"}\n"
                };
                let _ = stream.write_all(reply.as_bytes());
                let _ = stream.flush();
            }
        });

        assert_eq!(list_local_workspaces(home.path()), vec!["alpha".to_owned()]);

        let rx = discover_remote_async(home.path().to_path_buf(), Wake::default());
        let deadline = Instant::now() + Duration::from_secs(2);
        let discovery = loop {
            match rx.try_recv() {
                Err(async_channel::TryRecvError::Empty) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(1))
                }
                result => break result,
            }
        };
        assert!(discovery.is_ok(), "{discovery:?}");
        if let Ok(discovery) = discovery {
            assert_eq!(discovery.error, None);
            assert_eq!(discovery.peers.len(), 1);
            if let Some(peer) = discovery.peers.first() {
                assert_eq!(peer.peer.alias, "box2");
                assert!(peer.peer.connected);
                assert!(peer.peer.direct);
                assert_eq!(peer.names, vec!["main".to_owned()]);
            }
        }

        let session = WorkspaceSession::connect(
            home.path().to_path_buf(),
            WorkspaceTarget::remote("box2", "missing"),
            80,
            24,
            Wake::default(),
        );
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::OpenError("peer box2 refused".to_owned())]
        );
        let _ = server.join();
    }

    const LIMIT: Duration = Duration::from_secs(3);

    fn accepted(home: &Path, remote: bool) -> io::Result<(WorkspaceSession, UnixStream)> {
        let target = if remote {
            WorkspaceTarget::remote("peer", "demo")
        } else {
            WorkspaceTarget::local("demo")
        };
        let path = target
            .local_socket_path(home)
            .unwrap_or_else(|| control_socket_path(home));
        let listener = UnixListener::bind(path)?;
        listener.set_nonblocking(true)?;
        let session = WorkspaceSession::connect(home.to_owned(), target, 80, 24, Wake::default());
        let deadline = Instant::now() + LIMIT;
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(err)
                    if err.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(1))
                }
                Err(err) => return Err(err),
            }
        };
        stream.set_read_timeout(Some(LIMIT))?;
        stream.set_write_timeout(Some(LIMIT))?;
        if remote {
            BufReader::new(&stream).read_line(&mut String::new())?;
        } else {
            stream.read_exact(&mut [0; 5])?;
        }
        Ok((session, stream))
    }

    fn pair(remote: bool) -> Option<(WorkspaceSession, UnixStream)> {
        let home = TempHome::new("pressure");
        let result = accepted(home.path(), remote);
        assert!(result.is_ok(), "{:?}", result.as_ref().err());
        result.ok()
    }

    fn collect(session: &WorkspaceSession, count: usize) -> Vec<SessionEvent> {
        let mut got = Vec::new();
        let deadline = Instant::now() + LIMIT;
        while got.len() < count && Instant::now() < deadline {
            got.extend(session.drain_events());
            thread::sleep(Duration::from_millis(1));
        }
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
            let session =
                WorkspaceSession::connect(home.path().to_owned(), target, 80, 24, Wake::default());
            assert!(matches!(
                collect(&session, 1).as_slice(),
                [SessionEvent::OpenError(_)]
            ));
        }
    }

    #[test]
    fn open_reply_limit_counts_newline_but_not_the_binary_stream() {
        for len in [MAX_JSON_LINE - 1, MAX_JSON_LINE, MAX_JSON_LINE + 1] {
            let Some((session, mut stream)) = pair(true) else {
                return;
            };
            let mut line = b"{\"ok\":true,\"direct\":true}".to_vec();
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
            let bytes = vec![0xff; MAX_JSON_LINE + 1];
            rig_hold::encode_data_frame(&bytes, &mut tail);
            assert!(stream.write_all(&tail).is_ok());
            assert_eq!(
                collect(&session, 2),
                [
                    SessionEvent::Connected { direct: true },
                    SessionEvent::Output(bytes)
                ]
            );
        }
    }

    #[test]
    fn disconnect_follows_full_output_queue() {
        let Some((session, mut stream)) = pair(false) else {
            return;
        };
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::Connected { direct: true }]
        );
        let frames = [0, 1, 0, 0, 0, b'a'].repeat(CHANNEL_CAPACITY);
        assert!(stream.write_all(&frames).is_ok());
        assert!(stream.shutdown(Shutdown::Write).is_ok());
        // EOF proves the session observed closure before we free any queue slots.
        assert!(matches!(stream.read(&mut [0]), Ok(0)));
        // Allow any delayed writer teardown to run before freeing a slot.
        thread::sleep(Duration::from_millis(200));
        let mut got = collect(&session, CHANNEL_CAPACITY + 1);
        assert!(matches!(got.pop(), Some(SessionEvent::Disconnected(_))));
        assert_eq!(
            got,
            vec![SessionEvent::Output(vec![b'a']); CHANNEL_CAPACITY]
        );
        assert!(session.drain_events().is_empty());
    }

    #[test]
    fn six_hundred_keys_during_handshake_arrive_in_order() {
        let Some((session, mut stream)) = pair(true) else {
            return;
        };
        // Withhold the open reply until the entire burst is queued.
        let expected: Vec<_> = (0..=255u8).cycle().take(600).collect();
        for (index, &byte) in expected.iter().enumerate() {
            assert!(session.send_input(vec![byte]), "rejected key {index}");
        }
        assert!(stream.write_all(b"{\"ok\":true}\n").is_ok());
        let mut resize = [0; 5];
        assert!(stream.read_exact(&mut resize).is_ok());
        assert_eq!(resize, [TAG_RESIZE, 80, 0, 24, 0]);

        // Compare the byte stream, not the writer's choice of frame boundaries.
        let mut decoder = rig_hold::FrameDecoder::new();
        let mut got = Vec::new();
        let mut buf = [0; 4096];
        let deadline = Instant::now() + LIMIT;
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
        let Some((session, mut stream)) = pair(false) else {
            return;
        };
        assert_eq!(
            collect(&session, 1),
            [SessionEvent::Connected { direct: true }]
        );
        // A single short write leaves the last output and exit behind a full queue.
        let count = CHANNEL_CAPACITY + 1;
        let mut frames = [TAG_DATA, 1, 0, 0, 0, b'x'].repeat(count);
        frames.extend([TAG_EXIT, 42, 0, 0, 0]);
        assert!(stream.write_all(&frames).is_ok());
        let deadline = Instant::now() + LIMIT;
        while !session.in_rx.is_full() && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(session.in_rx.is_full());
        assert!(stream.shutdown(Shutdown::Read).is_ok());
        assert!(session.send_input(vec![1]));
        // The writer owns the resize receiver. Wait for it to die before
        // freeing output slots, so write failure races a blocked reader.
        while !session.size.is_closed() && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(session.size.is_closed());
        let mut got = collect(&session, count + 1);
        assert_eq!(got.pop(), Some(SessionEvent::Exited(42)));
        assert_eq!(got, vec![SessionEvent::Output(vec![b'x']); count]);
        assert!(session.drain_events().is_empty());
    }

    #[test]
    fn input_burst_during_handshake_survives_and_binary_read_ahead_is_kept() {
        let Some((session, mut stream)) = pair(true) else {
            return;
        };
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
                .write_all(b"{\"ok\":true}\n\x00\x01\x00\x00\x00\xff")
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
        let Some((opening, mut waiting)) = pair(true) else {
            return;
        };
        drop(opening);
        assert!(matches!(waiting.read(&mut [0]), Ok(0)));

        let Some((session, mut stream)) = pair(false) else {
            return;
        };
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

        let Some((session, mut stream)) = pair(false) else {
            return;
        };
        assert!(
            stream
                .write_all(&[0, 1, 0, 0, 0, b'a'].repeat(CHANNEL_CAPACITY + 1))
                .is_ok()
        );
        let deadline = Instant::now() + LIMIT;
        while !session.in_rx.is_full() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(session.in_rx.is_full());
        drop(session);
        assert!(matches!(stream.read(&mut [0]), Ok(0)));
    }

    #[test]
    fn paste_split_at_holder_limit_and_resize_survives_full_byte_budget() {
        let Some((session, mut stream)) = pair(true) else {
            return;
        };
        let bytes = vec![9; rig_hold::MAX_FRAME_LEN + 1];
        assert!(session.send_input(bytes.clone()));
        assert!(!session.send_input(vec![7; INPUT_BYTES]));
        session.send_resize(90, 25);
        session.send_resize(110, 35);
        assert!(stream.write_all(b"{\"ok\":true}\n").is_ok());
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

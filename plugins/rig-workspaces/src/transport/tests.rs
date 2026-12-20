#[cfg(unix)]
mod unix_tests {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use rig_harness::rig_ecs::tasks::Wake;

    use crate::protocol::{
        TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget, control_socket_path, services_dir,
    };
    use crate::transport::{
        SessionEvent, WorkspaceSession, discover_remote_async, list_local_workspaces,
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

    fn wait_for_event(session: &WorkspaceSession, timeout: Duration) -> Option<SessionEvent> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let events = session.drain_events();
            if let Some(first) = events.into_iter().next() {
                return Some(first);
            }
            thread::sleep(Duration::from_millis(5));
        }
        None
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

        let mut got = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !got.iter().any(|e| matches!(e, SessionEvent::Exited(_)))
        {
            got.extend(session.drain_events());
            thread::sleep(Duration::from_millis(5));
        }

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
        let discovery = rx.recv_timeout(Duration::from_secs(2));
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
        let event = wait_for_event(&session, Duration::from_secs(2));
        assert_eq!(
            event,
            Some(SessionEvent::OpenError("peer box2 refused".to_owned()))
        );
        let _ = server.join();
    }
}

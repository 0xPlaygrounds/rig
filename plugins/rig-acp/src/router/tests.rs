#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use agent_client_protocol::schema::ProtocolVersion;
use futures::SinkExt;

use super::*;

fn duplex_lines() -> (
    Lines<
        impl futures::Sink<String, Error = std::io::Error> + Send + 'static,
        impl futures::Stream<Item = std::io::Result<String>> + Send + 'static,
    >,
    Lines<
        impl futures::Sink<String, Error = std::io::Error> + Send + 'static,
        impl futures::Stream<Item = std::io::Result<String>> + Send + 'static,
    >,
) {
    let (a_tx, a_rx) = futures::channel::mpsc::unbounded::<String>();
    let (b_tx, b_rx) = futures::channel::mpsc::unbounded::<String>();
    let to_io = |_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "closed");
    let left = Lines::new(a_tx.sink_map_err(to_io), b_rx.map(Ok));
    let right = Lines::new(b_tx.sink_map_err(to_io), a_rx.map(Ok));
    (left, right)
}

fn test_router(name: &str, program: PathBuf) -> Option<(PathBuf, Arc<Router>)> {
    let exe = std::env::current_exe().unwrap_or_default();
    let root = exe.with_file_name(format!("rig-acp-router-{}-{name}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let home_dir = root.join("home");
    let runs = root.join("runs");
    std::fs::create_dir_all(&home_dir).ok()?;
    std::fs::create_dir_all(&runs).ok()?;
    let home = Home::at(&home_dir);
    let envs = [(
        std::ffi::OsStr::new(rig_harness::harness_protocol::env::HOME),
        Some(home.root().as_os_str()),
    )];
    let launch = Launch::from_parts(Path::new("/nonexistent/rig"), false, envs, None, []).ok()?;
    let router = Arc::new(Router {
        home,
        stores: StoreOpener::default(),
        command: SessionCommand {
            program,
            args: Vec::new(),
        },
        runs,
        next: AtomicU64::new(1),
        client: Mutex::new(Some(acp::InitializeRequest::new(ProtocolVersion::V1))),
        sessions: Mutex::new(HashMap::new()),
        opening: Mutex::new(HashMap::new()),
        tasks: Pending::new(),
        stopping: AtomicBool::new(false),
        writer: Writer::inline(std::io::sink(), std::io::sink()),
        limit: crate::LINE_LIMIT,
        grace: Duration::from_millis(200),
        launch,
        warnings: Mutex::new(Vec::new()),
    });
    Some((root, router))
}

#[test]
fn failed_open_on_new_session_removes_unsaved_session_dir() {
    let setup = test_router("failed-open", PathBuf::from("/nonexistent/rig-acp-session"));
    assert!(setup.is_some());
    let Some((root, router)) = setup else { return };
    let cwd = root.join("project");
    std::fs::create_dir_all(&cwd).ok();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let failed = runtime.ok().map(|runtime| {
        runtime.block_on(async {
            let (client_transport, agent_transport) = duplex_lines();
            let agent_router = router.clone();
            let server = tokio::spawn(async move {
                let init = agent_router.clone();
                let new = agent_router.clone();
                Agent
                    .builder()
                    .name("rig-acp-router-test")
                    .on_receive_request(
                        async move |request: acp::InitializeRequest, responder, _| {
                            *locked(&init.client) = Some(request);
                            responder.respond(crate::initialized())
                        },
                        agent_client_protocol::on_receive_request!(),
                    )
                    .on_receive_request(
                        async move |request: acp::NewSessionRequest, responder, cx| {
                            let at = (request.cwd.clone(), request.additional_directories.clone());
                            let found = |router: &Router, cwd: &Path| router.new_session(cwd);
                            opening(new.clone(), cx, request, responder, at, None, found)
                        },
                        agent_client_protocol::on_receive_request!(),
                    )
                    .connect_with(agent_transport, async |cx| {
                        cx.incoming_closed().await;
                        Ok(())
                    })
                    .await
                    .ok();
            });
            let mut failed = false;
            Client
                .builder()
                .name("rig-acp-client-test")
                .connect_with(client_transport, async |cx| {
                    let init = acp::InitializeRequest::new(ProtocolVersion::V1);
                    cx.send_request(init).block_task().await?;
                    let new = acp::NewSessionRequest::new(&cwd);
                    failed = cx.send_request(new).block_task().await.is_err();
                    Ok(())
                })
                .await
                .ok();
            let _ = server.await;
            router.tasks.none().await;
            failed
        })
    });
    let remaining: Vec<_> = std::fs::read_dir(router.home.sessions())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    std::fs::remove_dir_all(&root).ok();
    assert_eq!(failed, Some(true), "spawn of missing binary must fail");
    assert!(
        remaining.is_empty(),
        "failed open on a new session must remove empty unsaved session directory: {remaining:?}"
    );
}

#[test]
fn child_exiting_before_publish_never_leaves_dead_entry_in_sessions() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let result = runtime.ok().map(|runtime| {
        runtime.block_on(async {
            let (client_transport, _other) = duplex_lines();
            let sessions: Mutex<HashMap<String, SessionSlot>> = Mutex::new(HashMap::new());
            let mut published = true;
            let mut empty_after = false;
            Client
                .builder()
                .name("rig-acp-slot-test")
                .connect_with(client_transport, async |cx| {
                    let key = "1700000000-99".to_owned();
                    reserve_session(&sessions, key.clone(), 7);
                    // Supervisor exits and removes generation 7 before publish runs.
                    remove_session(&sessions, &key, 7);
                    let (stop, _) = watch::channel(false);
                    let child = Arc::new(Child {
                        cx,
                        run: 7,
                        stop,
                        gone: futures::future::ready(()).boxed().shared(),
                        pending: Pending::new(),
                    });
                    published = publish_session(&sessions, &key, 7, child);
                    empty_after = locked(&sessions).is_empty();
                    Ok(())
                })
                .await
                .ok();
            (published, empty_after)
        })
    });
    assert_eq!(
        result,
        Some((false, true)),
        "child exiting before publish must not be inserted into sessions"
    );
}

#[cfg(unix)]
#[test]
fn child_process_exiting_immediately_leaves_no_entry_in_sessions() {
    let setup = test_router("immediate-exit", PathBuf::from("/bin/true"));
    assert!(setup.is_some());
    let Some((root, router)) = setup else { return };
    let cwd = root.join("project");
    std::fs::create_dir_all(&cwd).ok();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let outcome = runtime.ok().map(|runtime| {
        runtime.block_on(async {
            let (agent_transport, _other) = duplex_lines();
            let outcome = Arc::new(Mutex::new((false, false)));
            let recorded = outcome.clone();
            let router_ref = router.clone();
            let cwd_ref = cwd.clone();
            Agent
                .builder()
                .name("rig-acp-router-exit-test")
                .connect_with(agent_transport, async move |cx| {
                    let (id, lock) = router_ref.new_session(&cwd_ref)?;
                    let _guard = UnsavedSessionGuard::new(
                        router_ref.home.clone(),
                        id.clone(),
                        router_ref.writer.clone(),
                    );
                    let res = router_ref
                        .start(&id, &cwd_ref, StartReason::New, lock, cx, Vec::new())
                        .await;
                    let exited_cleanly = match res {
                        Ok(child) => {
                            child.gone.clone().await;
                            true
                        }
                        Err(_) => true,
                    };
                    let empty = locked(&router_ref.sessions).is_empty();
                    *locked(&recorded) = (exited_cleanly, empty);
                    Ok(())
                })
                .await
                .ok();
            *locked(&outcome)
        })
    });
    let remaining: Vec<_> = std::fs::read_dir(router.home.sessions())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    std::fs::remove_dir_all(&root).ok();
    assert_eq!(outcome, Some((true, true)));
    assert!(
        remaining.is_empty(),
        "session dir must be cleaned up after immediate child exit: {remaining:?}"
    );
}

#[test]
fn dropping_unsaved_guard_while_locked_leaves_directory_intact() {
    let setup = test_router("guard-locked", PathBuf::from("/bin/true"));
    assert!(setup.is_some());
    let Some((root, router)) = setup else { return };
    let created = router.home.new_session();
    assert!(created.is_ok(), "{created:?}");
    let Ok((id, dir)) = created else {
        std::fs::remove_dir_all(&root).ok();
        return;
    };
    let held = dir.hold_existing();
    assert!(matches!(held, Ok(Some(_))), "{held:?}");
    let Ok(Some(lock)) = held else {
        std::fs::remove_dir_all(&root).ok();
        return;
    };
    {
        let _guard =
            UnsavedSessionGuard::new(router.home.clone(), id.clone(), router.writer.clone());
    }
    assert!(
        dir.path().is_dir(),
        "dropping UnsavedSessionGuard while another holder owns launcher.lock must leave dir intact"
    );
    drop(lock);
    {
        let _guard =
            UnsavedSessionGuard::new(router.home.clone(), id.clone(), router.writer.clone());
    }
    assert!(
        !dir.path().exists(),
        "dropping UnsavedSessionGuard once unlocked removes the unsaved session dir"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn resuming_a_vanished_session_does_not_recreate_its_directory() {
    let setup = test_router("vanished-saved", PathBuf::from("/bin/true"));
    assert!(setup.is_some());
    let Some((root, router)) = setup else { return };
    let cwd = root.join("project");
    std::fs::create_dir_all(&cwd).ok();
    let created = router.home.new_session();
    assert!(created.is_ok(), "{created:?}");
    let Ok((id, dir)) = created else {
        std::fs::remove_dir_all(&root).ok();
        return;
    };
    assert!(dir.mark_saved().is_ok());
    assert!(std::fs::remove_dir_all(dir.path()).is_ok());

    let res = router.saved(&acp::SessionId::new(id.as_str().to_owned()), &cwd);
    assert!(res.is_err(), "resuming a vanished session must fail");
    assert!(
        !dir.path().exists(),
        "resuming a vanished session must not recreate its directory"
    );
    std::fs::remove_dir_all(&root).ok();
}

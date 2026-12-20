#[cfg(unix)]
mod integration {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use rig_harness::ask::AskPlugin;
    use rig_harness::harness_protocol::Home;
    use rig_harness::pick::PickPlugin;
    use rig_harness::prelude::*;
    use rig_harness::rig_ecs::commands::run_chosen;
    use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
    use rig_tui::ratatui::layout::{Constraint, Position};
    use rig_tui::ratatui::style::{Color, Modifier};
    use rig_tui::ratatui::text::Line;
    use rig_tui::{
        AppKeyBindingsExt, Editor, KeyBinding, KeyInput, KeyPress, KeyPressed, MainEditor,
        PanelCanvas, PendingInput, Placement, TuiPanel, TuiPlugin, TuiSystems, TuiTestScreen,
        add_view,
    };

    use crate::protocol::{
        TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget, control_socket_path, services_dir,
    };
    use crate::{ActiveWorkspace, WorkspacePane, WorkspacesPlugin, is_workspace_shown};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempHome {
        root: PathBuf,
    }

    impl TempHome {
        fn new(tag: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let root = std::env::temp_dir().join(format!("rw-it-{tag}-{pid}-{n}"));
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

    #[derive(Component)]
    struct FakeBar;

    fn draw_fake_bar(mut panels: Query<&mut PanelCanvas, With<FakeBar>>) {
        for mut canvas in &mut panels {
            let area = canvas.area();
            if area.height > 0 {
                canvas
                    .buffer_mut()
                    .set_line(area.x, area.y, &Line::from("BAR:1:main"), area.width);
            }
        }
    }

    #[derive(Resource, Default)]
    struct RecordedNotices(Vec<(NoticeLevel, String)>);

    fn record_notices(mut reader: MessageReader<Notice>, mut log: ResMut<RecordedNotices>) {
        for notice in reader.read() {
            log.0.push((notice.level, notice.text.clone()));
        }
    }

    fn test_app(home: &Path, settings_toml: &str, width: u16, height: u16) -> (App, Entity) {
        let mut app = App::new();
        app.set_error_handler(rig_harness::error::panic)
            .insert_resource(Invoked::default())
            .insert_resource(RigHome(Home::at(home)))
            .insert_resource(Settings::from_toml(settings_toml))
            .insert_resource(RecordedNotices::default())
            .add_plugins((
                AgentPlugin,
                AskPlugin,
                PickPlugin,
                TuiPlugin,
                WorkspacesPlugin,
            ));
        app.finish();
        add_view(&mut app);
        app.add_systems(PostUpdate, draw_fake_bar.in_set(TuiSystems::Draw));
        app.add_systems(Last, record_notices);
        app.insert_resource(TuiTestScreen::new(width, height));
        app.world_mut().spawn((
            FakeBar,
            TuiPanel::new(Placement::BelowInput(Constraint::Length(1))),
        ));
        app.update();
        let world = app.world_mut();
        let agent = world
            .query_filtered::<Entity, With<Agent>>()
            .single(world)
            .unwrap_or(Entity::PLACEHOLDER);
        (app, agent)
    }

    fn run_command(app: &mut App, agent: Entity, line: &str) {
        run_chosen(agent, line).apply(app.world_mut());
        app.update();
    }

    fn push_event(app: &mut App, event: Event) {
        app.world_mut()
            .resource_mut::<PendingInput>()
            .0
            .push(KeyInput::Event(event));
    }

    fn send_key(app: &mut App, code: KeyCode, modifiers: KeyModifiers) {
        push_event(app, Event::Key(KeyEvent::new(code, modifiers)));
        app.update();
    }

    fn pump_until(app: &mut App, timeout: Duration, mut pred: impl FnMut(&App) -> bool) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            app.update();
            if pred(app) {
                return true;
            }
            thread::sleep(Duration::from_millis(5));
        }
        false
    }

    fn write_output_frame(stream: &mut impl Write, data: &[u8]) {
        let mut buf = Vec::with_capacity(5 + data.len());
        buf.push(TAG_DATA);
        let len = u32::try_from(data.len()).unwrap_or(0);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(data);
        let _ = stream.write_all(&buf);
        let _ = stream.flush();
    }

    fn write_exit_frame(stream: &mut impl Write, code: i32) {
        let [b0, b1, b2, b3] = code.to_le_bytes();
        let buf = [TAG_EXIT, b0, b1, b2, b3];
        let _ = stream.write_all(&buf);
        let _ = stream.flush();
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum ClientFrame {
        Input(Vec<u8>),
        Resize(u16, u16),
    }

    fn read_client_frame(stream: &mut impl Read) -> Option<ClientFrame> {
        let mut tag = [0u8; 1];
        stream.read_exact(&mut tag).ok()?;
        let [tag] = tag;
        match tag {
            TAG_DATA => {
                let mut len_bytes = [0u8; 4];
                stream.read_exact(&mut len_bytes).ok()?;
                let len = u32::from_le_bytes(len_bytes) as usize;
                let mut data = vec![0u8; len];
                stream.read_exact(&mut data).ok()?;
                Some(ClientFrame::Input(data))
            }
            TAG_RESIZE => {
                let mut dims = [0u8; 4];
                stream.read_exact(&mut dims).ok()?;
                let [c0, c1, r0, r1] = dims;
                let cols = u16::from_le_bytes([c0, c1]);
                let rows = u16::from_le_bytes([r0, r1]);
                Some(ClientFrame::Resize(cols, rows))
            }
            _ => None,
        }
    }

    fn read_line(stream: &mut impl Read) -> String {
        let mut line = String::new();
        let mut byte = [0u8; 1];
        while stream.read_exact(&mut byte).is_ok() {
            let [b] = byte;
            if b == b'\n' {
                break;
            }
            line.push(char::from(b));
        }
        line
    }

    fn bind_listener(path: &Path) -> Option<UnixListener> {
        let bound = UnixListener::bind(path);
        assert!(
            bound.is_ok(),
            "failed to bind {}: {bound:?}",
            path.display()
        );
        bound.ok()
    }

    #[test]
    fn renders_scripted_output_preserves_bar_and_resizes_on_screen_change() {
        let home = TempHome::new("render");
        let sock = services_dir(home.path()).join("term-dev.sock");
        let Some(listener) = bind_listener(&sock) else {
            return;
        };

        let received = Arc::new(Mutex::new(Vec::<ClientFrame>::new()));
        let rec_clone = Arc::clone(&received);
        let server = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            if let Some(first) = read_client_frame(&mut stream)
                && let Ok(mut guard) = rec_clone.lock()
            {
                guard.push(first);
            }
            // Print styled content at known row/col coordinates and move cursor.
            write_output_frame(
                &mut stream,
                b"\x1b[2J\x1b[1;1H\x1b[1;38;2;10;200;30mREMOTE-RIG\x1b[0m\x1b[3;5HReady>\x1b[3;11H",
            );
            // Wait for resize frame after test resizes the screen.
            if let Some(second) = read_client_frame(&mut stream)
                && let Ok(mut guard) = rec_clone.lock()
            {
                guard.push(second);
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        assert!(!is_workspace_shown(app.world()));

        run_command(&mut app, agent, "workspace show dev");
        assert!(is_workspace_shown(app.world()));

        let rendered = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains("REMOTE-RIG"))
        });
        assert!(rendered, "expected REMOTE-RIG on row 0");

        let screen = app.world().resource::<TuiTestScreen>();
        let buf = screen.buffer();
        // Assert exact cell text, truecolor, bold, and cursor highlight.
        let r_cell = buf.cell(Position::new(0, 0));
        assert_eq!(
            r_cell.map(rig_tui::ratatui::buffer::Cell::symbol),
            Some("R")
        );
        let style = r_cell
            .map(rig_tui::ratatui::buffer::Cell::style)
            .unwrap_or_default();
        assert_eq!(style.fg, Some(Color::Rgb(10, 200, 30)));
        assert!(style.add_modifier.contains(Modifier::BOLD));

        // Row 2 (0-based), col 4..10 is "Ready>".
        let ready: String = (4..10)
            .filter_map(|x| buf.cell(Position::new(x, 2)))
            .map(rig_tui::ratatui::buffer::Cell::symbol)
            .collect();
        assert_eq!(ready, "Ready>");

        // Cursor at 1-based (3, 11) -> 0-based (col=10, row=2) has REVERSED modifier.
        let cursor_cell = buf.cell(Position::new(10, 2));
        assert!(
            cursor_cell
                .map(|c| c.style().add_modifier.contains(Modifier::REVERSED))
                .unwrap_or(false),
            "cursor cell should be reversed"
        );

        // Last row (row 23) must still show the BelowInput multiplexer bar.
        let last_row = screen.rows().get(23).cloned().unwrap_or_default();
        assert!(
            last_row.contains("BAR:1:main"),
            "bar row was overwritten: {last_row:?}"
        );

        // Resize screen to 100x30 -> Cover panel becomes 100x29 and sends resize frame.
        app.world_mut()
            .resource_mut::<TuiTestScreen>()
            .resize(100, 30);
        app.update();

        let resized = pump_until(&mut app, Duration::from_secs(2), |_| {
            received.lock().is_ok_and(|frames| frames.len() >= 2)
        });
        assert!(resized, "expected resize frame after screen resize");

        let _ = server.join();
        let frames = received.lock().map(|g| g.clone()).unwrap_or_default();
        assert_eq!(
            frames,
            vec![ClientFrame::Resize(80, 23), ClientFrame::Resize(100, 29)]
        );
    }

    #[test]
    fn forwards_keys_and_paste_reserves_prefix_and_double_prefix_sends_one() {
        let home = TempHome::new("keys");
        let sock = services_dir(home.path()).join("term-k.sock");
        let Some(listener) = bind_listener(&sock) else {
            return;
        };

        let received = Arc::new(Mutex::new(Vec::<ClientFrame>::new()));
        let rec_clone = Arc::clone(&received);
        let server = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            // Enable bracketed paste and application cursor mode on the remote.
            write_output_frame(&mut stream, b"\x1b[?2004h\x1b[?1hready");
            while let Some(frame) = read_client_frame(&mut stream) {
                let done = matches!(&frame, ClientFrame::Input(b) if b == b"\x02");
                if let Ok(mut guard) = rec_clone.lock() {
                    guard.push(frame);
                }
                if done {
                    break;
                }
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        // Install a local binding on Ctrl+B to prove single prefix still reaches local Rig.
        #[derive(Resource, Default)]
        struct PrefixHits(usize);
        app.insert_resource(PrefixHits::default());
        app.add_key_binding(
            KeyBinding::new(KeyPress::ctrl('b'), "Local prefix"),
            |_: On<KeyPressed>, mut hits: ResMut<PrefixHits>| {
                hits.0 += 1;
            },
        );

        run_command(&mut app, agent, "workspace show k");
        let ready = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|r| r.contains("ready"))
        });
        assert!(ready);

        // Send normal text, arrow in application cursor mode, bracketed paste.
        send_key(&mut app, KeyCode::Char('h'), KeyModifiers::NONE);
        send_key(&mut app, KeyCode::Up, KeyModifiers::NONE);
        push_event(&mut app, Event::Paste("clip".to_owned()));
        app.update();

        // Single prefix (Ctrl+B): reaches local binding, NOT forwarded to remote.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert_eq!(app.world().resource::<PrefixHits>().0, 1);

        // Second prefix (Ctrl+B): forwarded ONCE to remote, NOT delivered to local binding.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert_eq!(app.world().resource::<PrefixHits>().0, 1);

        // Local main editor must have received NONE of the forwarded keys.
        let editor_text = app
            .world_mut()
            .query_filtered::<&Editor, With<MainEditor>>()
            .single(app.world())
            .map(|e| e.text().to_owned())
            .unwrap_or_default();
        assert_eq!(editor_text, "");

        let _ = server.join();
        let frames = received.lock().map(|g| g.clone()).unwrap_or_default();
        assert_eq!(
            frames,
            vec![
                ClientFrame::Resize(80, 23),
                ClientFrame::Input(b"h".to_vec()),
                ClientFrame::Input(b"\x1bOA".to_vec()),
                ClientFrame::Input(b"\x1b[200~clip\x1b[201~".to_vec()),
                ClientFrame::Input(vec![0x02]),
            ]
        );
    }

    #[test]
    fn custom_prefix_setting_is_honored() {
        let home = TempHome::new("pref");
        let sock = services_dir(home.path()).join("term-p.sock");
        let Some(listener) = bind_listener(&sock) else {
            return;
        };

        let received = Arc::new(Mutex::new(Vec::<ClientFrame>::new()));
        let rec_clone = Arc::clone(&received);
        let server = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            for _ in 0..3 {
                if let Some(frame) = read_client_frame(&mut stream)
                    && let Ok(mut guard) = rec_clone.lock()
                {
                    guard.push(frame);
                }
            }
        });

        let (mut app, agent) = test_app(home.path(), "[workspaces]\nprefix = \"ctrl+a\"\n", 80, 24);
        run_command(&mut app, agent, "workspace show p");
        let connected = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });
        assert!(connected);

        // Ctrl+B is now forwarded immediately (not reserved), while Ctrl+A Ctrl+A sends one 0x01.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);

        let _ = server.join();
        let frames = received.lock().map(|g| g.clone()).unwrap_or_default();
        assert_eq!(
            frames,
            vec![
                ClientFrame::Resize(80, 23),
                ClientFrame::Input(vec![0x02]),
                ClientFrame::Input(vec![0x01]),
            ]
        );
    }

    #[test]
    fn exit_frame_reports_message_and_returns_to_local() {
        let home = TempHome::new("exit");
        let sock = services_dir(home.path()).join("term-bye.sock");
        let Some(listener) = bind_listener(&sock) else {
            return;
        };

        let server = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = read_client_frame(&mut stream);
            write_exit_frame(&mut stream, 0);
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        run_command(&mut app, agent, "workspace show bye");
        assert!(is_workspace_shown(app.world()));

        let returned = pump_until(&mut app, Duration::from_secs(2), |app| {
            !is_workspace_shown(app.world())
        });
        assert!(returned, "expected exit frame to return to local");
        let _ = server.join();

        let panes = app
            .world_mut()
            .query_filtered::<Entity, With<WorkspacePane>>()
            .iter(app.world())
            .count();
        assert_eq!(panes, 0);

        let notices = &app.world().resource::<RecordedNotices>().0;
        assert!(
            notices
                .iter()
                .any(|(level, text)| *level == NoticeLevel::Info
                    && text.contains("bye")
                    && text.contains('0')),
            "expected exit notice, got {notices:?}"
        );
    }

    #[test]
    fn control_sock_open_error_is_reported_and_returns_to_local() {
        let home = TempHome::new("openerr");
        let control = control_socket_path(home.path());
        let Some(listener) = bind_listener(&control) else {
            return;
        };

        let server = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            let _ = listener.set_nonblocking(true);
            while Instant::now() < deadline {
                if let Ok((mut stream, _)) = listener.accept() {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let line = read_line(&mut stream);
                    let reply = if line.contains("\"open\"") {
                        "{\"error\":\"peer box2 is offline\"}\n"
                    } else if line.contains("\"peers\"") {
                        "{\"peers\":[]}\n"
                    } else {
                        "{\"error\":\"unexpected\"}\n"
                    };
                    let _ = stream.write_all(reply.as_bytes());
                    let _ = stream.flush();
                    if line.contains("\"open\"") {
                        break;
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        run_command(&mut app, agent, "workspace show box2:main");

        let returned = pump_until(&mut app, Duration::from_secs(2), |app| {
            !is_workspace_shown(app.world())
        });
        assert!(returned, "expected open error to return to local");
        let _ = server.join();

        let notices = &app.world().resource::<RecordedNotices>().0;
        assert!(
            notices.iter().any(|(level, text)| {
                *level == NoticeLevel::Error
                    && text.contains("box2:main")
                    && text.contains("peer box2 is offline")
            }),
            "expected error notice, got {notices:?}"
        );
    }

    #[test]
    fn silent_and_missing_servers_never_block_app_update_and_missing_retries() {
        let home = TempHome::new("nonblock");
        let silent_sock = services_dir(home.path()).join("term-silent.sock");
        let Some(silent_listener) = bind_listener(&silent_sock) else {
            return;
        };
        let keep_open = Arc::new(Mutex::new(Vec::new()));
        let keep_clone = Arc::clone(&keep_open);
        let _silent_thread = thread::spawn(move || {
            if let Ok((stream, _)) = silent_listener.accept()
                && let Ok(mut guard) = keep_clone.lock()
            {
                guard.push(stream);
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        run_command(&mut app, agent, "workspace show silent");

        let start = Instant::now();
        for _ in 0..5 {
            app.update();
        }
        assert!(
            start.elapsed() < Duration::from_millis(200),
            "app.update() blocked on silent server: {:?}",
            start.elapsed()
        );

        // Switching back to local must also be immediate.
        let t0 = Instant::now();
        run_command(&mut app, agent, "workspace local");
        assert!(t0.elapsed() < Duration::from_millis(200));
        assert!(!is_workspace_shown(app.world()));

        // Missing server: never blocks, displays a plain disconnect message, and reconnects when it appears.
        let t1 = Instant::now();
        run_command(&mut app, agent, "workspace show later");
        assert!(t1.elapsed() < Duration::from_millis(200));

        let saw_disconnect = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains("Disconnected") && row.contains("later"))
        });
        assert!(saw_disconnect, "expected disconnect banner in pane");

        // Now start the server and verify automatic backoff reconnect succeeds.
        let later_sock = services_dir(home.path()).join("term-later.sock");
        let Some(later_listener) = bind_listener(&later_sock) else {
            return;
        };
        let later_server = thread::spawn(move || {
            let Ok((mut stream, _)) = later_listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = read_client_frame(&mut stream);
            write_output_frame(&mut stream, b"BACK-ONLINE");
            thread::sleep(Duration::from_millis(100));
        });

        let reconnected = pump_until(&mut app, Duration::from_secs(3), |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains("BACK-ONLINE"))
        });
        assert!(reconnected, "expected reconnect backoff to pick up server");
        let _ = later_server.join();
    }

    #[test]
    fn listing_cycling_and_invalid_command_errors() {
        let home = TempHome::new("list");
        let _l1 = UnixListener::bind(services_dir(home.path()).join("term-alpha.sock"));
        let _l2 = UnixListener::bind(services_dir(home.path()).join("term-beta.sock"));

        let control = control_socket_path(home.path());
        let Some(control_listener) = bind_listener(&control) else {
            return;
        };
        let _ctrl = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            let _ = control_listener.set_nonblocking(true);
            while Instant::now() < deadline {
                if let Ok((mut stream, _)) = control_listener.accept() {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                    let line = read_line(&mut stream);
                    let reply = if line.contains("\"peers\"") {
                        "{\"peers\":[{\"alias\":\"box2\",\"id\":\"p1\",\"connected\":true,\"direct\":true}]}\n"
                    } else if line.contains("\"services\"") {
                        "{\"services\":[\"term-main\",\"agents\"]}\n"
                    } else {
                        "{\"error\":\"unexpected\"}\n"
                    };
                    let _ = stream.write_all(reply.as_bytes());
                    let _ = stream.flush();
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        run_command(&mut app, agent, "workspace");

        let listed = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world()
                .resource::<RecordedNotices>()
                .0
                .iter()
                .any(|(level, text)| {
                    *level == NoticeLevel::Info
                        && text.contains("alpha")
                        && text.contains("beta")
                        && text.contains("box2:main")
                        && text.contains("connected")
                        && text.contains("direct")
                })
        });
        assert!(
            listed,
            "expected listing notice, got {:?}",
            app.world().resource::<RecordedNotices>().0
        );

        // Cycle forward: local -> alpha -> beta -> box2:main -> local.
        run_command(&mut app, agent, "workspace next");
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::local("alpha"))
        );
        run_command(&mut app, agent, "workspace next");
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::local("beta"))
        );
        run_command(&mut app, agent, "workspace next");
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::remote("box2", "main"))
        );
        run_command(&mut app, agent, "workspace next");
        assert_eq!(app.world().resource::<ActiveWorkspace>().target(), None);

        // Cycle backward: local -> box2:main.
        run_command(&mut app, agent, "workspace prev");
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::remote("box2", "main"))
        );

        // Invalid subcommand and invalid target emit Notice::error naming the offending value.
        run_command(&mut app, agent, "workspace bogus");
        run_command(&mut app, agent, "workspace show :bad");
        let notices = &app.world().resource::<RecordedNotices>().0;
        assert!(
            notices
                .iter()
                .any(|(l, t)| *l == NoticeLevel::Error && t.contains("bogus")),
            "{notices:?}"
        );
        assert!(
            notices
                .iter()
                .any(|(l, t)| *l == NoticeLevel::Error && t.contains(":bad")),
            "{notices:?}"
        );
    }

    #[test]
    fn remote_open_switches_from_json_line_to_binary_frames() {
        let home = TempHome::new("remoteok");
        let control = control_socket_path(home.path());
        let Some(listener) = bind_listener(&control) else {
            return;
        };

        let first_frame = Arc::new(Mutex::new(None::<ClientFrame>));
        let first_clone = Arc::clone(&first_frame);
        let server = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            let _ = listener.set_nonblocking(true);
            while Instant::now() < deadline {
                if let Ok((mut stream, _)) = listener.accept() {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let line = read_line(&mut stream);
                    if line.contains("\"peers\"") {
                        let _ = stream.write_all(b"{\"peers\":[]}\n");
                        let _ = stream.flush();
                        continue;
                    }
                    if line.contains("\"open\"") && line.contains("\"term-work\"") {
                        // Send JSON ok line AND an initial output frame in one coalesced write.
                        let mut combined = b"{\"ok\":true,\"direct\":true}\n".to_vec();
                        combined.push(TAG_DATA);
                        combined.extend_from_slice(&10u32.to_le_bytes());
                        combined.extend_from_slice(b"BOX2-HELLO");
                        let _ = stream.write_all(&combined);
                        let _ = stream.flush();
                        if let Some(frame) = read_client_frame(&mut stream)
                            && let Ok(mut guard) = first_clone.lock()
                        {
                            *guard = Some(frame);
                        }
                        thread::sleep(Duration::from_millis(50));
                        break;
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        });

        let (mut app, agent) = test_app(home.path(), "", 80, 24);
        run_command(&mut app, agent, "workspace show box2:work");

        let rendered = pump_until(&mut app, Duration::from_secs(2), |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains("BOX2-HELLO"))
        });
        assert!(
            rendered,
            "expected BOX2-HELLO from remote control.sock open"
        );
        let _ = server.join();

        let got = first_frame.lock().ok().and_then(|g| g.clone());
        assert_eq!(got, Some(ClientFrame::Resize(80, 23)));
    }
}

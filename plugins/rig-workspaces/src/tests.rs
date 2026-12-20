#[cfg(unix)]
pub(crate) mod socket;

#[cfg(unix)]
mod integration {
    use std::io::{self, Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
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
    use serde_json::json;

    use super::socket::{TIMEOUT, TempHome, accept, need_ok, request};
    use crate::protocol::{
        TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget, control_socket_path, services_dir,
    };
    use crate::{
        ActiveWorkspace, DiscoveryState, WorkspacePane, WorkspacesPlugin, is_workspace_shown,
    };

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

    fn test_app(home: &Path, settings_toml: &str) -> (App, Entity) {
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
        app.insert_resource(TuiTestScreen::new(80, 24));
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

    #[track_caller]
    fn pump_until(app: &mut App, done: impl Fn(&App) -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !done(app) {
            assert!(
                Instant::now() < deadline,
                "timed out, notices: {:?}",
                app.world().resource::<RecordedNotices>().0
            );
            app.update();
        }
    }

    #[track_caller]
    fn wait_for_row(app: &mut App, text: &str) {
        pump_until(app, |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains(text))
        });
    }

    fn open(app: &mut App, listener: &UnixListener, name: &str) -> io::Result<UnixStream> {
        request(
            || app.update(),
            listener,
            json!({"open":{"peer":"box2", "service":format!("term-{name}")}}),
        )
    }

    fn pinned_open(app: &mut App, listener: &UnixListener, name: &str) -> io::Result<UnixStream> {
        request(
            || app.update(),
            listener,
            json!({"open":{"peer":{"alias":"box2","id":"p1"},"service":format!("term-{name}")}}),
        )
    }

    fn write_output_frame(stream: &mut impl Write, data: &[u8]) -> io::Result<()> {
        let mut frame = Vec::new();
        rig_hold::protocol::encode_data_frame(data, &mut frame);
        stream.write_all(&frame)
    }

    fn expect_resize(stream: &mut UnixStream, cols: u8, rows: u8) {
        let mut frame = [0; 5];
        need_ok!(stream.read_exact(&mut frame));
        assert_eq!(frame, [TAG_RESIZE, cols, 0, rows, 0]);
    }

    // Adjacent input events may share a frame. Compare the byte stream, not
    // the transport task's scheduling relative to app updates.
    fn expect_input(stream: &mut UnixStream, expected: &[u8]) {
        let mut keys = Vec::new();
        while keys.len() < expected.len() {
            let mut header = [0; 5];
            need_ok!(stream.read_exact(&mut header));
            let [tag, a, b, c, d] = header;
            assert_eq!(tag, TAG_DATA);
            let len = u32::from_le_bytes([a, b, c, d]) as usize;
            assert!((1..=expected.len() - keys.len()).contains(&len));
            let start = keys.len();
            keys.resize(start + len, 0);
            need_ok!(stream.read_exact(keys.split_at_mut(start).1));
        }
        assert_eq!(keys, expected);
    }

    #[test]
    fn renders_scripted_output_preserves_bar_and_resizes_on_screen_change() {
        let home = TempHome::new("render");
        let sock = services_dir(home.path()).join("term-dev.sock");
        let listener = need_ok!(UnixListener::bind(sock));
        let (mut app, agent) = test_app(home.path(), "");
        assert!(!is_workspace_shown(app.world()));
        run_command(&mut app, agent, "workspace show dev");
        assert!(is_workspace_shown(app.world()));
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        need_ok!(write_output_frame(
            &mut stream,
            b"\x1b[2J\x1b[1;1H\x1b[1;38;2;10;200;30mREMOTE-RIG\x1b[0m\x1b[3;5HReady>\x1b[3;11H",
        ));
        wait_for_row(&mut app, "REMOTE-RIG");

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

        expect_resize(&mut stream, 100, 29)
    }

    #[test]
    fn forwards_keys_and_paste_reserves_prefix_and_double_prefix_sends_one() {
        let home = TempHome::new("keys");
        let sock = services_dir(home.path()).join("term-k.sock");
        let listener = need_ok!(UnixListener::bind(sock));
        let (mut app, agent) = test_app(home.path(), "");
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
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        need_ok!(write_output_frame(&mut stream, b"\x1b[?2004h\x1b[?1hready"));
        wait_for_row(&mut app, "ready");

        // A local filter can expand one physical key into several events.
        let expand = |mut events: ResMut<PendingInput>| {
            if matches!(events.0.first(), Some(KeyInput::Event(Event::Key(k))) if k.code == KeyCode::F(5))
            {
                events.0 = "xy"
                    .chars()
                    .map(|c| KeyInput::Event(Event::Key(KeyCode::Char(c).into())))
                    .collect();
            }
        };
        app.add_systems(
            rig_tui::TuiKeys,
            expand.in_set(rig_tui::InputSystems::Filter),
        );
        send_key(&mut app, KeyCode::F(5), KeyModifiers::NONE);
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

        expect_input(&mut stream, b"xyh\x1bOA\x1b[200~clip\x1b[201~\x02")
    }

    #[test]
    fn custom_prefix_setting_is_honored() {
        let home = TempHome::new("pref");
        let sock = services_dir(home.path()).join("term-p.sock");
        let listener = need_ok!(UnixListener::bind(sock));
        let (mut app, agent) = test_app(home.path(), "[workspaces]\nprefix = \"ctrl+a\"\n");
        run_command(&mut app, agent, "workspace show p");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });

        // Ctrl+B is now forwarded immediately (not reserved), while Ctrl+A Ctrl+A sends one 0x01.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);

        expect_input(&mut stream, b"\x02\x01")
    }

    #[test]
    fn exit_frame_reports_message_and_returns_to_local() {
        let home = TempHome::new("exit");
        let sock = services_dir(home.path()).join("term-bye.sock");
        let listener = need_ok!(UnixListener::bind(sock));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show bye");
        assert!(is_workspace_shown(app.world()));

        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        need_ok!(stream.write_all(&[TAG_EXIT, 0, 0, 0, 0]));
        pump_until(&mut app, |app| !is_workspace_shown(app.world()));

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
        let (mut app, agent) = test_app(home.path(), "");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        run_command(&mut app, agent, "workspace show box2:main");
        let mut stream = need_ok!(open(&mut app, &listener, "main"));
        need_ok!(stream.write_all(b"{\"error\":\"peer box2 is offline\"}\n"));
        pump_until(&mut app, |app| !is_workspace_shown(app.world()));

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
        let silent_listener = need_ok!(UnixListener::bind(silent_sock));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show silent");
        let _silent = need_ok!(accept(|| app.update(), &silent_listener));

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

        pump_until(&mut app, |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .first()
                .is_some_and(|row| row.contains("Disconnected") && row.contains("later"))
        });

        // Now start the server and verify automatic backoff reconnect succeeds.
        let later_sock = services_dir(home.path()).join("term-later.sock");
        let later_listener = need_ok!(UnixListener::bind(later_sock));
        let mut stream = need_ok!(accept(|| app.update(), &later_listener));
        expect_resize(&mut stream, 80, 23);
        need_ok!(write_output_frame(&mut stream, b"BACK-ONLINE"));
        wait_for_row(&mut app, "BACK-ONLINE");
    }

    #[test]
    fn listing_cycling_and_invalid_command_errors() {
        let home = TempHome::new("list");
        let _l1 = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-alpha.sock")
        ));
        let _l2 = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-beta.sock")
        ));
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace");
        let mut peers = need_ok!(request(|| app.update(), &listener, json!({"peers":{}})));
        need_ok!(peers.write_all(ONLINE));
        let mut services = need_ok!(request(
            || app.update(),
            &listener,
            json!({"services":{"peer":{"alias":"box2","id":"p1"}}})
        ));
        need_ok!(services.write_all(
            b"{\"services\":[\"term-main\",\"agents\"],\"id\":\"p1\",\"direct\":true}\n"
        ));
        pump_until(&mut app, |app| {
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
        let (mut app, agent) = test_app(home.path(), "");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        run_command(&mut app, agent, "workspace show box2:work");
        let mut stream = need_ok!(open(&mut app, &listener, "work"));
        // The JSON reader may buffer part of the first binary frame.
        let mut combined = OPEN_OK.to_vec();
        rig_hold::protocol::encode_data_frame(b"BOX2-HELLO", &mut combined);
        need_ok!(stream.write_all(&combined));
        expect_resize(&mut stream, 80, 23);
        wait_for_row(&mut app, "BOX2-HELLO");
    }

    fn refusals(app: &App) -> usize {
        app.world()
            .resource::<RecordedNotices>()
            .0
            .iter()
            .filter(|(level, text)| *level == NoticeLevel::Error && text == crate::NOT_SENT)
            .count()
    }

    #[test]
    fn paste_limit_counts_utf8_and_both_bracket_markers() {
        for bracketed in [false, true] {
            let bytes = crate::keys::encode_paste("é", bracketed);
            let limit = bytes.len();
            assert_eq!(crate::bounded_paste("é", bracketed, limit), Some(bytes));
            assert_eq!(crate::bounded_paste("é", bracketed, limit - 1), None);
        }
    }

    #[test]
    fn busy_workspace_refuses_a_whole_paste_without_blocking_local_control() {
        let home = TempHome::new("busy");
        let (mut app, agent) = test_app(home.path(), "");
        // Delay open so the transport cannot dequeue any input.
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        run_command(&mut app, agent, "workspace show box2:busy");
        let mut first = need_ok!(open(&mut app, &listener, "busy"));
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::NONE);
        push_event(
            &mut app,
            Event::Paste("x".repeat(crate::transport::INPUT_BYTES)),
        );
        app.update();
        let refused = |app: &App| {
            let screen = app.world().resource::<TuiTestScreen>().rows();
            assert!(screen.first().is_some_and(|s| s.contains("input not sent")));
            assert_eq!(
                app.world().resource::<ActiveWorkspace>().status(),
                Some(crate::NOT_SENT)
            );
        };
        assert_eq!(refusals(&app), 1);
        // A late handshake must drain admitted input without erasing the warning.
        let connected = |app: &App| app.world().resource::<ActiveWorkspace>().is_connected();
        need_ok!(first.write_all(OPEN_OK));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        expect_input(&mut first, b"a");
        refused(&app);
        drop(first);
        app.world_mut()
            .resource_mut::<TuiTestScreen>()
            .resize(96, 32);
        let mut retry = need_ok!(pinned_open(&mut app, &listener, "busy"));
        need_ok!(retry.write_all(OPEN_OK));
        pump_until(&mut app, connected);
        expect_resize(&mut retry, 96, 31);
        refused(&app);
        // A burst after reconnect must neither flood the transcript nor submit
        // the partial command. Reopening below closes this stream at EOF.
        for _ in 0..599 {
            push_event(&mut app, Event::Key(KeyCode::Char('b').into()));
        }
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(refusals(&app), 1);
        refused(&app);
        run_command(&mut app, agent, "workspace show box2:busy");
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
        let mut fresh = need_ok!(pinned_open(&mut app, &listener, "busy"));
        need_ok!(fresh.write_all(OPEN_OK));
        pump_until(&mut app, connected);
        assert_eq!(app.world().resource::<ActiveWorkspace>().status(), None);
        expect_resize(&mut fresh, 96, 31);
        send_key(&mut app, KeyCode::Char('c'), KeyModifiers::NONE);
        expect_input(&mut fresh, b"c");
        run_command(&mut app, agent, "workspace local");
        assert!(!is_workspace_shown(app.world()));
    }

    #[test]
    fn saturated_workspace_reconnects_resize_first_without_replaying_keys() {
        let home = TempHome::new("retry");
        let listener = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-retry.sock")
        ));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show retry");
        let connected = |app: &App| app.world().resource::<ActiveWorkspace>().is_connected();
        let mut first = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::NONE);
        expect_input(&mut first, b"a");
        // Stop pumping frames until the reader observes EOF behind a full queue.
        need_ok!(
            first.write_all(
                &[TAG_DATA, 1, 0, 0, 0, b'x'].repeat(crate::transport::CHANNEL_CAPACITY)
            )
        );
        need_ok!(first.shutdown(std::net::Shutdown::Write));
        assert_eq!(need_ok!(first.read(&mut [0])), 0);
        pump_until(&mut app, |app| !connected(app));
        let mut second = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        send_key(&mut app, KeyCode::Char('c'), KeyModifiers::NONE);
        expect_resize(&mut second, 80, 23);
        expect_input(&mut second, b"c");
    }

    #[test]
    fn a_peer_without_terminals_is_still_a_cold_cycle() {
        let home = TempHome::new("empty");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace");
        let mut reply = need_ok!(cold_refresh(&mut app, &listener));
        need_ok!(reply.write_all(b"{\"services\":[],\"id\":\"p1\",\"direct\":true}\n"));
        pump_until(&mut app, |app| {
            app.world().resource::<DiscoveryState>().in_flight.is_none()
        });
        let refresh = need_ok!(defer_cold_cycle(
            &mut app,
            agent,
            &listener,
            "workspace next"
        ));
        finish_discovery(&mut app, refresh);
        let _next = need_ok!(pinned_open(&mut app, &listener, "alpha"));
    }

    #[test]
    fn cycling_from_an_explicit_remote_waits_for_its_neighbors() {
        let home = TempHome::new("neighbors");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show box2:alpha");
        let mut first = need_ok!(open(&mut app, &listener, "alpha"));
        need_ok!(first.write_all(OPEN_OK));
        pump_until(&mut app, |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });
        run_command(&mut app, agent, "workspace next");
        let reply = need_ok!(cold_refresh(&mut app, &listener));
        assert!(is_workspace_shown(app.world()));
        finish_discovery(&mut app, reply);
        let _next = need_ok!(pinned_open(&mut app, &listener, "beta"));
    }

    #[test]
    fn discovery_does_not_label_a_replacement_peer_as_the_current_terminal() {
        let home = TempHome::new("replaced");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show box2:alpha");
        let mut first = need_ok!(open(&mut app, &listener, "alpha"));
        need_ok!(first.write_all(b"{\"ok\":true,\"id\":\"previous\"}\n"));
        pump_until(&mut app, |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });
        run_command(&mut app, agent, "workspace");
        let reply = need_ok!(cold_refresh(&mut app, &listener));
        finish_discovery(&mut app, reply);
        let world = app.world_mut();
        let picker = need_ok!(world.query::<&Picker>().single(world));
        assert!(picker.body.contains("identity changed"));
        assert!(picker.items.iter().all(|row| !row.label.contains("box2")));
        run_command(&mut app, agent, "workspace local");
        // A failed relist is not authorization to forget a previous identity.
        run_command(&mut app, agent, "workspace");
        let mut peers = need_ok!(request(|| app.update(), &listener, json!({"peers":{}})));
        need_ok!(peers.write_all(b"{\"error\":\"unavailable\"}\n"));
        pump_until(&mut app, |app| {
            app.world().resource::<DiscoveryState>().in_flight.is_none()
        });
        run_command(&mut app, agent, "workspace show box2:alpha");
        let _retry = need_ok!(request(
            || app.update(),
            &listener,
            json!({"open":{"peer":{"alias":"box2","id":"previous"},"service":"term-alpha"}})
        ));
    }

    #[test]
    fn reconnect_never_sends_input_to_a_reassigned_alias() {
        let home = TempHome::new("repin");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show box2:old");
        let mut first = need_ok!(open(&mut app, &listener, "old"));
        need_ok!(first.write_all(b"{\"ok\":true,\"id\":\"p1\"}\n"));
        pump_until(&mut app, |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });
        expect_resize(&mut first, 80, 23);
        drop(first);
        let mut retry = need_ok!(request(
            || app.update(),
            &listener,
            json!({"open":{"peer":{"alias":"box2","id":"p1"},"service":"term-old"}})
        ));
        // Even a reply claiming success must confirm the selected identity.
        push_event(&mut app, Event::Paste("not for the replacement".into()));
        app.update();
        need_ok!(retry.write_all(b"{\"ok\":true,\"id\":\"p2\"}\n"));
        pump_until(&mut app, |app| !is_workspace_shown(app.world()));
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
    }

    #[test]
    fn paste_lost_during_open_blocks_enter_after_reconnect() {
        let home = TempHome::new("lost");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show box2:lost");
        let first = need_ok!(open(&mut app, &listener, "lost"));
        // The paste is admitted but cannot be written before the open reply.
        push_event(&mut app, Event::Paste("missing text".into()));
        app.update();
        assert_ne!(
            app.world().resource::<ActiveWorkspace>().status(),
            Some(crate::NOT_SENT)
        );
        drop(first);

        let mut retry = need_ok!(open(&mut app, &listener, "lost"));
        need_ok!(retry.write_all(OPEN_OK));
        pump_until(&mut app, |app| {
            app.world().resource::<ActiveWorkspace>().is_connected()
        });
        expect_resize(&mut retry, 80, 23);
        assert_eq!(refusals(&app), 1);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(refusals(&app), 1);
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().status(),
            Some(crate::NOT_SENT)
        );
        run_command(&mut app, agent, "workspace local");
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
    }

    #[test]
    fn a_refused_paste_during_backoff_blocks_enter_after_reconnect() {
        let home = TempHome::new("refusal");
        let listener = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-test.sock")
        ));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show test");
        let connected = |app: &App| app.world().resource::<ActiveWorkspace>().is_connected();
        let mut first = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        drop(first);
        pump_until(&mut app, |app| !connected(app));
        push_event(&mut app, Event::Paste("missing text".into()));
        app.update();
        let mut second = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut second, 80, 23);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().status(),
            Some(crate::NOT_SENT)
        );
        run_command(&mut app, agent, "workspace local");
        assert_eq!(need_ok!(second.read(&mut [0])), 0);
    }

    const ONLINE: &[u8] =
        b"{\"peers\":[{\"alias\":\"box2\",\"id\":\"p1\",\"connected\":true,\"direct\":true}]}\n";
    const OPEN_OK: &[u8] = b"{\"ok\":true,\"direct\":true,\"id\":\"p1\"}\n";

    // Hold the services reply so the test decides when discovery finishes.
    fn defer_cold_cycle(
        app: &mut App,
        agent: Entity,
        listener: &UnixListener,
        command: &str,
    ) -> io::Result<UnixStream> {
        run_command(app, agent, command);
        if app
            .world()
            .resource::<DiscoveryState>()
            .pending_cycle
            .is_none()
            || is_workspace_shown(app.world())
        {
            return Err(io::Error::other("expected a deferred workspace cycle"));
        }
        cold_refresh(app, listener)
    }

    fn cold_refresh(app: &mut App, listener: &UnixListener) -> io::Result<UnixStream> {
        request(|| app.update(), listener, json!({"peers":{}}))?
            .write_all(b"{\"peers\":[{\"alias\":\"box2\",\"id\":\"p1\",\"connected\":false}]}\n")?;
        request(
            || app.update(),
            listener,
            json!({"services":{"peer":{"alias":"box2","id":"p1"}}}),
        )
    }

    fn finish_discovery(app: &mut App, mut refresh: UnixStream) {
        need_ok!(refresh.write_all(
            b"{\"services\":[\"term-beta\",\"term-alpha\"],\"id\":\"p1\",\"direct\":true}\n"
        ));
        pump_until(app, |app| {
            app.world().resource::<DiscoveryState>().in_flight.is_none()
        });
        let state = app.world().resource::<DiscoveryState>();
        assert!(state.pending_cycle.is_none() && state.remote.len() == 1);
    }

    fn cold_picker(home: &Path) -> io::Result<(App, UnixStream, UnixListener, UnixStream)> {
        let local = UnixListener::bind(services_dir(home).join("term-build.sock"))?;
        let control = UnixListener::bind(control_socket_path(home))?;
        let (mut app, agent) = test_app(home, "");
        run_command(&mut app, agent, "workspace show build");
        let mut shell = accept(|| app.update(), &local)?;
        write_output_frame(&mut shell, b"BUILD-OK")?;
        wait_for_row(&mut app, "BUILD-OK");
        run_command(&mut app, agent, "workspace");
        let refresh = cold_refresh(&mut app, &control)?;
        if app
            .world()
            .resource::<rig_tui::InputContext>()
            .picking()
            .is_none()
        {
            return Err(io::Error::other("workspace picker did not take input"));
        }
        Ok((app, shell, control, refresh))
    }

    #[test]
    fn cold_picker_keeps_its_filter_and_opens_the_matching_remote() {
        let home = TempHome::new("picker");
        let (mut app, _shell, control, refresh) = need_ok!(cold_picker(home.path()));
        push_event(&mut app, Event::Paste("bet".into()));
        app.update();
        finish_discovery(&mut app, refresh);
        pump_until(&mut app, |app| {
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .iter()
                .any(|row| row.contains("box2:beta"))
        });
        let screen = app.world().resource::<TuiTestScreen>().rows().join("\n");
        assert!(screen.contains("BUILD-OK"), "{screen}");
        assert!(!screen.contains("box2:alpha"), "{screen}");
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        let _remote = need_ok!(pinned_open(&mut app, &control, "beta"));
    }

    #[test]
    fn discovery_cannot_replace_a_selected_local_terminal_that_disappeared() {
        let home = TempHome::new("missing");
        let socket = services_dir(home.path()).join("term-alpha.sock");
        let local = need_ok!(UnixListener::bind(&socket));
        let (mut app, _shell, _control, refresh) = need_ok!(cold_picker(home.path()));
        send_key(&mut app, KeyCode::Down, KeyModifiers::NONE);
        drop(local);
        need_ok!(std::fs::remove_file(socket));
        finish_discovery(&mut app, refresh);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::local("alpha"))
        );
        assert!(
            app.world()
                .resource::<rig_tui::InputContext>()
                .picking()
                .is_none()
        );
    }

    #[test]
    fn explicit_workspace_change_closes_the_picker_before_discovery_finishes() {
        for command in ["workspace show other", "workspace local", "workspace next"] {
            let home = TempHome::new("explicit");
            let (mut app, _shell, _control, refresh) = need_ok!(cold_picker(home.path()));
            let world = app.world_mut();
            let agent = need_ok!(world.query_filtered::<Entity, With<Agent>>().single(world));
            run_chosen(agent, command).apply(world);
            assert!(
                world
                    .resource::<rig_tui::InputContext>()
                    .picking()
                    .is_none(),
                "{command}"
            );
            finish_discovery(&mut app, refresh);
            app.update();
            assert!(
                app.world()
                    .resource::<rig_tui::InputContext>()
                    .picking()
                    .is_none()
            );
            let target =
                (command == "workspace show other").then(|| WorkspaceTarget::local("other"));
            assert_eq!(
                app.world().resource::<ActiveWorkspace>().target(),
                target.as_ref()
            );
        }
    }

    #[test]
    fn late_discovery_does_not_reopen_a_dismissed_or_switched_picker() {
        for switch in [false, true] {
            let home = TempHome::new("dismiss");
            let (mut app, _shell, _control, refresh) = need_ok!(cold_picker(home.path()));
            if switch {
                let entity = spawn_root(app.world_mut(), ()).id();
                app.world_mut().trigger(rig_tui::ShowAgent { entity });
                app.update();
            } else {
                send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
            }
            finish_discovery(&mut app, refresh);
            app.update();
            assert!(
                app.world()
                    .resource::<rig_tui::InputContext>()
                    .picking()
                    .is_none()
            );
            assert_eq!(is_workspace_shown(app.world()), !switch);
        }
    }

    #[test]
    fn cold_next_and_prev_render_first_and_last_remote() {
        for (command, name) in [("workspace next", "alpha"), ("workspace prev", "beta")] {
            let home = TempHome::new("coldcycle");
            let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
            let (mut app, agent) = test_app(home.path(), "");
            let refresh = need_ok!(defer_cold_cycle(&mut app, agent, &listener, command));
            finish_discovery(&mut app, refresh);
            assert_eq!(
                app.world().resource::<ActiveWorkspace>().target(),
                Some(&WorkspaceTarget::remote("box2", name))
            );

            let mut stream = need_ok!(pinned_open(&mut app, &listener, name));
            need_ok!(stream.write_all(OPEN_OK));
            expect_resize(&mut stream, 80, 23);
            need_ok!(write_output_frame(&mut stream, b"COLD-OK"));
            wait_for_row(&mut app, "COLD-OK");
        }
    }

    #[test]
    fn explicit_show_cancels_pending_cold_cycle() {
        let home = TempHome::new("cancelcycle");
        let listener = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let (mut app, agent) = test_app(home.path(), "");
        let refresh = need_ok!(defer_cold_cycle(
            &mut app,
            agent,
            &listener,
            "workspace next"
        ));
        run_command(&mut app, agent, "workspace show box2:explicit");
        finish_discovery(&mut app, refresh);
        assert_eq!(
            app.world().resource::<ActiveWorkspace>().target(),
            Some(&WorkspaceTarget::remote("box2", "explicit"))
        );
    }

    #[test]
    fn a_local_answer_must_be_visible_when_it_takes_the_keys() {
        let home = TempHome::new("ask");
        let (mut app, agent) = test_app(home.path(), "");
        app.world_mut()
            .trigger(rig_tui::ShowAgent { entity: agent });
        run_command(&mut app, agent, "workspace show build");
        assert!(is_workspace_shown(app.world()));
        let question = app
            .world_mut()
            .spawn((Ask::new("Title?").initial("proposed"), ForAgent(agent)))
            .id();
        app.update();
        assert_eq!(
            app.world().resource::<rig_tui::InputContext>().answering(),
            Some(question)
        );
        let screen = app.world().resource::<TuiTestScreen>().rows().join("\n");
        assert!(screen.contains("proposed"), "hidden answer: {screen}");
        assert!(!is_workspace_shown(app.world()));
        push_event(&mut app, Event::Paste(" answer".into()));
        app.update();
        let screen = app.world().resource::<TuiTestScreen>().rows().join("\n");
        assert!(screen.contains("proposed answer"), "lost answer: {screen}");
    }

    #[track_caller]
    fn interrupt_cycle(tag: &str, interrupt: impl FnOnce(&mut App)) -> App {
        let home = TempHome::new(tag);
        let (mut app, agent) = test_app(home.path(), "");
        app.world_mut()
            .trigger(rig_tui::ShowAgent { entity: agent });
        let result = (|| {
            let listener = UnixListener::bind(control_socket_path(home.path()))?;
            let refresh = defer_cold_cycle(&mut app, agent, &listener, "workspace next")?;
            interrupt(&mut app);
            app.update();
            finish_discovery(&mut app, refresh);
            Ok::<_, io::Error>(())
        })();
        assert!(result.is_ok(), "{result:?}");
        assert!(!is_workspace_shown(app.world()));
        app
    }

    #[test]
    fn a_local_draft_cancels_a_cold_cycle() {
        let mut app = interrupt_cycle("draft", |app| {
            push_event(app, Event::Paste("my draft".into()));
        });
        push_event(&mut app, Event::Paste(" continues".into()));
        app.update();
        let screen = app.world().resource::<TuiTestScreen>().rows().join("\n");
        assert!(screen.contains("my draft continues"), "{screen}");
    }

    #[test]
    fn switching_agents_cancels_a_cold_cycle() {
        let _ = interrupt_cycle("switch", |app| {
            let entity = spawn_root(app.world_mut(), ()).id();
            app.world_mut().trigger(rig_tui::ShowAgent { entity });
            assert_eq!(app.world().resource::<ShownAgent>().0, Some(entity));
        });
    }

    #[test]
    fn selecting_an_agent_releases_the_workspace_before_the_next_paste() {
        let home = TempHome::new("show-agent");
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show build");
        let world = app.world_mut();
        let entity = spawn_root(world, ()).id();
        world.trigger(rig_tui::ShowAgent { entity });
        let paste = rig_tui::InputBatch::Paste {
            text: "local draft".into(),
            submit: false,
        };
        need_ok!(rig_tui::dispatch_input(world, paste));
        app.update();
        assert!(!is_workspace_shown(app.world()));
        assert!(
            app.world()
                .resource::<TuiTestScreen>()
                .rows()
                .join("\n")
                .contains("local draft")
        );
    }
}

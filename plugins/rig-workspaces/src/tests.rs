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
    use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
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
    use crate::transport::{DISCOVERY_TIMEOUT, DiscoveryUpdate, discover};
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
        test_app_order(home, settings_toml, false)
    }

    fn test_app_order(home: &Path, settings_toml: &str, workspace_first: bool) -> (App, Entity) {
        let mut app = App::new();
        app.set_error_handler(rig_harness::error::panic)
            .insert_resource(Invoked::default())
            .insert_resource(RigHome(Home::at(home)))
            .insert_resource(Settings::from_toml(settings_toml))
            .insert_resource(RecordedNotices::default())
            .add_plugins((AgentPlugin, AskPlugin, PickPlugin));
        if workspace_first {
            app.add_plugins((WorkspacesPlugin, TuiPlugin));
        } else {
            app.add_plugins((TuiPlugin, WorkspacesPlugin));
        }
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

    fn remote(tag: &str) -> io::Result<(TempHome, UnixListener, App, Entity)> {
        let home = TempHome::new(tag);
        let (app, agent) = test_app(home.path(), "");
        let listener = UnixListener::bind(control_socket_path(home.path()))?;
        Ok((home, listener, app, agent))
    }

    fn local(
        tag: &str,
        name: &str,
        settings: &str,
    ) -> io::Result<(TempHome, UnixListener, App, Entity)> {
        let home = TempHome::new(tag);
        let listener =
            UnixListener::bind(services_dir(home.path()).join(format!("term-{name}.sock")))?;
        let (app, agent) = test_app(home.path(), settings);
        Ok((home, listener, app, agent))
    }

    fn active(app: &App) -> &ActiveWorkspace {
        app.world().resource()
    }
    fn connected(app: &App) -> bool {
        active(app).is_connected()
    }
    fn context(app: &App) -> &rig_tui::InputContext {
        app.world().resource()
    }
    fn discovery(app: &App) -> &DiscoveryState {
        app.world().resource()
    }
    fn discovery_done(app: &App) -> bool {
        discovery(app).in_flight.is_none()
    }
    fn screen(app: &App) -> &TuiTestScreen {
        app.world().resource()
    }
    fn screen_text(app: &App) -> String {
        screen(app).rows().join("\n")
    }
    fn paste(app: &mut App, text: String) {
        push_event(app, Event::Paste(text));
        app.update();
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
            screen(app)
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
    fn a_drag_cannot_follow_a_reopened_terminal_even_under_the_same_name() {
        use rig_tui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        let (_home, listener, mut app, agent) = need_ok!(local("drag", "dev", ""));
        let open = |app: &mut App, label: &str| -> io::Result<UnixStream> {
            run_command(app, agent, "workspace show dev");
            let mut stream = accept(|| app.update(), &listener)?;
            expect_resize(&mut stream, 80, 23);
            write_output_frame(&mut stream, label.as_bytes())?;
            wait_for_row(app, label);
            Ok(stream)
        };
        let mouse = |app: &mut App, kind, column| {
            push_event(
                app,
                Event::Mouse(MouseEvent {
                    kind,
                    column,
                    row: 0,
                    modifiers: KeyModifiers::NONE,
                }),
            );
            app.update();
        };
        let first = need_ok!(open(&mut app, "first"));
        let left = MouseButton::Left;
        mouse(&mut app, MouseEventKind::Down(left), 0);
        let _second = need_ok!(open(&mut app, "second"));
        drop(first);
        mouse(&mut app, MouseEventKind::Up(left), 3);
        let copies = |app: &App| {
            app.world()
                .resource::<Messages<rig_tui::CopyToClipboard>>()
                .len()
        };
        assert_eq!(copies(&app), 0);
        mouse(&mut app, MouseEventKind::Down(left), 0);
        mouse(&mut app, MouseEventKind::Up(left), 3);
        assert_eq!(copies(&app), 1);
    }

    #[test]
    fn renders_scripted_output_preserves_bar_and_resizes_on_screen_change() {
        let (_home, listener, mut app, agent) = need_ok!(local("render", "dev", ""));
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

        let screen = screen(&app);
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
        let (_home, listener, mut app, agent) = need_ok!(local("keys", "k", ""));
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
        paste(&mut app, "clip".to_owned());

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
    fn standalone_prefix_can_open_the_picker_and_return_without_leaking_input() {
        let (_home, listener, mut app, agent) = need_ok!(local("solo", "test", ""));
        run_command(&mut app, agent, "workspace show test");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        let prefix = KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL);
        push_event(&mut app, Event::Key(prefix));
        send_key(&mut app, KeyCode::Char('w'), KeyModifiers::NONE);
        assert!(context(&app).picking().is_some());
        send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
        assert!(active(&app).is_connected());
        push_event(&mut app, Event::Key(prefix));
        push_event(&mut app, Event::Key(KeyCode::Char('W').into()));
        paste(&mut app, "local draft".into());
        assert!(!is_workspace_shown(app.world()));
        assert!(screen_text(&app).contains("local draft"));
        assert_eq!(need_ok!(stream.read(&mut [0])), 0);
    }

    #[track_caller]
    fn assert_main_editor(app: &mut App, expected: &str) {
        let world = app.world_mut();
        let editor = need_ok!(
            world
                .query_filtered::<&Editor, With<MainEditor>>()
                .single(world)
        );
        assert_eq!(editor.text(), expected);
    }

    #[test]
    fn standalone_detach_routes_the_rest_of_a_filter_expansion_locally() {
        let (_home, listener, mut app, agent) = need_ok!(local("expand", "test", ""));
        run_command(&mut app, agent, "workspace show test");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        let expand = |mut events: ResMut<PendingInput>| {
            if matches!(events.0.first(), Some(KeyInput::Event(Event::Key(k))) if k.code == KeyCode::F(5))
            {
                let prefix = KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL);
                events.0 = vec![
                    KeyInput::Event(Event::Key(prefix)),
                    KeyInput::Event(Event::Key(KeyCode::Char('W').into())),
                    KeyInput::Event(Event::Paste("local".into())),
                ];
            }
        };
        app.add_systems(
            rig_tui::TuiKeys,
            expand.in_set(rig_tui::InputSystems::Filter),
        );
        send_key(&mut app, KeyCode::F(5), KeyModifiers::NONE);
        assert!(!active(&app).is_shown());
        assert_main_editor(&mut app, "local");
        assert_eq!(need_ok!(stream.read(&mut [0])), 0);
    }

    #[test]
    fn picker_owns_paste_after_a_window_key_burst() {
        let (_home, listener, mut app, agent) = need_ok!(local("burst", "test", ""));
        run_command(&mut app, agent, "workspace show test");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);

        // Winit can deliver both chords, their releases and a paste in one frame.
        for (ch, mods) in [('b', KeyModifiers::CONTROL), ('w', KeyModifiers::NONE)] {
            let mut key = KeyEvent::new(KeyCode::Char(ch), mods);
            push_event(&mut app, Event::Key(key));
            key.kind = KeyEventKind::Release;
            push_event(&mut app, Event::Key(key));
        }
        paste(&mut app, "burst-filter".into());
        assert!(context(&app).picking().is_some());
        let text = screen_text(&app);
        assert!(text.contains("burst-filter"), "{text}");
        assert_main_editor(&mut app, "");
    }

    #[test]
    fn standalone_prefix_binding_receives_its_release() {
        let (_home, _listener, mut app, agent) = need_ok!(local("release", "test", ""));
        #[derive(Resource, Default)]
        struct Heard(Vec<bool>);
        app.init_resource::<Heard>().add_key_binding(
            KeyBinding::new(KeyPress::ctrl('b'), "Hold").with_releases(),
            |event: On<KeyPressed>, mut heard: ResMut<Heard>| heard.0.push(event.released),
        );
        run_command(&mut app, agent, "workspace show test");
        let mut prefix = KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL);
        push_event(&mut app, Event::Key(prefix));
        prefix.kind = rig_tui::crossterm::event::KeyEventKind::Release;
        push_event(&mut app, Event::Key(prefix));
        app.update();
        assert_eq!(app.world().resource::<Heard>().0, [false, true]);
    }

    #[test]
    fn standalone_prefix_repeat_does_not_disarm_detach_or_send_a_literal() {
        let (_home, listener, mut app, agent) = need_ok!(local("repeat", "test", ""));
        run_command(&mut app, agent, "workspace show test");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        let mut prefix = KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL);
        push_event(&mut app, Event::Key(prefix));
        prefix.kind = KeyEventKind::Repeat;
        push_event(&mut app, Event::Key(prefix));
        prefix.kind = KeyEventKind::Release;
        push_event(&mut app, Event::Key(prefix));
        send_key(&mut app, KeyCode::Char('W'), KeyModifiers::NONE);
        assert!(!active(&app).is_shown());
        assert_eq!(need_ok!(stream.read(&mut [0])), 0);
    }

    #[test]
    fn standalone_double_prefix_releases_only_the_local_press() {
        let (_home, listener, mut app, agent) = need_ok!(local("double", "test", ""));
        #[derive(Resource, Default)]
        struct Heard(Vec<bool>);
        app.init_resource::<Heard>().add_key_binding(
            KeyBinding::new(KeyPress::ctrl('b'), "Hold").with_releases(),
            |event: On<KeyPressed>, mut heard: ResMut<Heard>| heard.0.push(event.released),
        );
        run_command(&mut app, agent, "workspace show test");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        for _ in 0..2 {
            let mut prefix = KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL);
            push_event(&mut app, Event::Key(prefix));
            prefix.kind = KeyEventKind::Release;
            push_event(&mut app, Event::Key(prefix));
            app.update();
        }
        assert_eq!(app.world().resource::<Heard>().0, [false, true]);
        send_key(&mut app, KeyCode::Char('!'), KeyModifiers::NONE);
        expect_input(&mut stream, b"\x02!");
    }

    #[test]
    fn standalone_detach_does_not_leave_a_local_key_sequence_armed() {
        let (_home, _listener, mut app, agent) = need_ok!(local("armed", "test", ""));
        let keys = [KeyPress::ctrl('b'), KeyPress::key(KeyCode::Char('x'))];
        app.add_key_binding(KeyBinding::new(keys, "Local chord"), |_: On<KeyPressed>| {});
        run_command(&mut app, agent, "workspace show test");
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('W'), KeyModifiers::NONE);
        assert!(!active(&app).is_shown());
        send_key(&mut app, KeyCode::Char('x'), KeyModifiers::NONE);
        assert_main_editor(&mut app, "x");
    }

    #[test]
    fn standalone_command_keys_as_prefix_fall_back_to_ctrl_b() {
        for raw in ["w", "shift+w"] {
            let settings = format!("[workspaces]\nprefix = \"{raw}\"\n");
            let (_home, _listener, mut app, agent) =
                need_ok!(local("collision", "test", &settings));
            let notices = &app.world().resource::<RecordedNotices>().0;
            assert!(
                notices
                    .iter()
                    .any(|(level, text)| *level == NoticeLevel::Error
                        && text.contains("workspaces.prefix")
                        && text.contains(raw)),
                "expected a diagnostic for {raw}: {notices:?}"
            );
            run_command(&mut app, agent, "workspace show test");
            send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
            send_key(&mut app, KeyCode::Char('w'), KeyModifiers::NONE);
            assert!(context(&app).picking().is_some(), "prefix {raw}");
            send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
            send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
            send_key(&mut app, KeyCode::Char('W'), KeyModifiers::NONE);
            assert!(!active(&app).is_shown(), "prefix {raw}");
        }
    }

    #[test]
    fn custom_prefix_setting_is_honored() {
        let (_home, listener, mut app, agent) =
            need_ok!(local("pref", "p", "[workspaces]\nprefix = \"ctrl+a\"\n"));
        run_command(&mut app, agent, "workspace show p");
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);

        // Ctrl+B is now forwarded immediately (not reserved), while Ctrl+A Ctrl+A sends one 0x01.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);

        expect_input(&mut stream, b"\x02\x01")
    }

    #[test]
    fn exit_frame_reports_message_and_returns_to_local() {
        let (_home, listener, mut app, agent) = need_ok!(local("exit", "bye", ""));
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
        let (_home, listener, mut app, agent) = need_ok!(remote("openerr"));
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
            screen(app)
                .rows()
                .first()
                .is_some_and(|row| row.contains("Disconnected") && row.contains("later"))
        });

        // Now start the server and verify automatic backoff reconnect succeeds.
        let later_sock = services_dir(home.path()).join("term-later.sock");
        let later_listener = need_ok!(UnixListener::bind(later_sock));
        let mut stream = need_ok!(accept(|| app.update(), &later_listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        assert!(screen_text(&app).contains("Attached to later"));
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

        let main = WorkspaceTarget::remote("box2", "main");
        for (command, expected) in [
            ("workspace next", Some(&WorkspaceTarget::local("alpha"))),
            ("workspace next", Some(&WorkspaceTarget::local("beta"))),
            ("workspace next", Some(&main)),
            ("workspace next", None),
            ("workspace prev", Some(&main)),
        ] {
            run_command(&mut app, agent, command);
            assert_eq!(active(&app).target(), expected, "{command}");
        }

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
        let (_home, listener, mut app, agent) = need_ok!(remote("remoteok"));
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
        paste(&mut app, "x".repeat(crate::transport::INPUT_BYTES));
        let refused = |app: &App| {
            let screen = screen(app).rows();
            assert!(screen.first().is_some_and(|s| s.contains("input not sent")));
            assert_eq!(active(app).status(), Some(crate::NOT_SENT));
        };
        assert_eq!(refusals(&app), 1);
        // A late handshake must drain admitted input without erasing the warning.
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
        assert_eq!(active(&app).status(), None);
        expect_resize(&mut fresh, 96, 31);
        send_key(&mut app, KeyCode::Char('c'), KeyModifiers::NONE);
        expect_input(&mut fresh, b"c");
        run_command(&mut app, agent, "workspace local");
        assert!(!is_workspace_shown(app.world()));
    }

    #[test]
    fn saturated_workspace_reconnects_resize_first_without_replaying_keys() {
        let (_home, listener, mut app, agent) = need_ok!(local("retry", "retry", ""));
        run_command(&mut app, agent, "workspace show retry");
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
        let screen = screen_text(&app);
        assert!(
            screen.contains("Reconnected") && screen.contains("output may be missing"),
            "{screen}"
        );
        need_ok!(write_output_frame(&mut second, b"RESUMED"));
        wait_for_row(&mut app, "RESUMED");
        assert!(!screen_text(&app).contains("Reconnected"));
        send_key(&mut app, KeyCode::Char('c'), KeyModifiers::NONE);
        expect_resize(&mut second, 80, 23);
        expect_input(&mut second, b"c");
        drop(second);
        pump_until(&mut app, |app| !connected(app));
        let notices = &app.world().resource::<RecordedNotices>().0;
        assert_eq!(
            notices
                .iter()
                .filter(|(_, text)| text.contains("output may be missing"))
                .count(),
            1
        );
    }

    #[test]
    fn a_peer_without_terminals_is_still_a_cold_cycle() {
        let (_home, listener, mut app, agent) = need_ok!(remote("empty"));
        run_command(&mut app, agent, "workspace");
        let mut reply = need_ok!(cold_refresh(&mut app, &listener));
        need_ok!(reply.write_all(b"{\"services\":[],\"id\":\"p1\",\"direct\":true}\n"));
        pump_until(&mut app, discovery_done);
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
        let (_home, listener, mut app, agent) = need_ok!(remote("neighbors"));
        run_command(&mut app, agent, "workspace show box2:alpha");
        let mut first = need_ok!(open(&mut app, &listener, "alpha"));
        need_ok!(first.write_all(OPEN_OK));
        pump_until(&mut app, connected);
        run_command(&mut app, agent, "workspace next");
        let reply = need_ok!(cold_refresh(&mut app, &listener));
        assert!(is_workspace_shown(app.world()));
        finish_discovery(&mut app, reply);
        let _next = need_ok!(pinned_open(&mut app, &listener, "beta"));
    }

    #[test]
    fn discovery_does_not_label_a_replacement_peer_as_the_current_terminal() {
        let (_home, listener, mut app, agent) = need_ok!(remote("replaced"));
        run_command(&mut app, agent, "workspace show box2:alpha");
        let mut first = need_ok!(open(&mut app, &listener, "alpha"));
        need_ok!(first.write_all(b"{\"ok\":true,\"id\":\"previous\"}\n"));
        pump_until(&mut app, connected);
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
        pump_until(&mut app, discovery_done);
        run_command(&mut app, agent, "workspace show box2:alpha");
        let _retry = need_ok!(request(
            || app.update(),
            &listener,
            json!({"open":{"peer":{"alias":"box2","id":"previous"},"service":"term-alpha"}})
        ));
    }

    #[test]
    fn reconnect_never_sends_input_to_a_reassigned_alias() {
        let (_home, listener, mut app, agent) = need_ok!(remote("repin"));
        run_command(&mut app, agent, "workspace show box2:old");
        let mut first = need_ok!(open(&mut app, &listener, "old"));
        need_ok!(first.write_all(b"{\"ok\":true,\"id\":\"p1\"}\n"));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        drop(first);
        let mut retry = need_ok!(request(
            || app.update(),
            &listener,
            json!({"open":{"peer":{"alias":"box2","id":"p1"},"service":"term-old"}})
        ));
        // Even a reply claiming success must confirm the selected identity.
        paste(&mut app, "not for the replacement".into());
        need_ok!(retry.write_all(b"{\"ok\":true,\"id\":\"p2\"}\n"));
        pump_until(&mut app, |app| !is_workspace_shown(app.world()));
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
    }

    #[test]
    fn paste_lost_during_open_blocks_enter_after_reconnect() {
        let (_home, listener, mut app, agent) = need_ok!(remote("lost"));
        run_command(&mut app, agent, "workspace show box2:lost");
        let first = need_ok!(open(&mut app, &listener, "lost"));
        // The paste is admitted but cannot be written before the open reply.
        paste(&mut app, "missing text".into());
        assert_ne!(active(&app).status(), Some(crate::NOT_SENT));
        drop(first);

        let mut retry = need_ok!(open(&mut app, &listener, "lost"));
        need_ok!(retry.write_all(OPEN_OK));
        pump_until(&mut app, connected);
        expect_resize(&mut retry, 80, 23);
        assert_eq!(refusals(&app), 1);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(refusals(&app), 1);
        assert_eq!(active(&app).status(), Some(crate::NOT_SENT));
        run_command(&mut app, agent, "workspace local");
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
    }

    #[test]
    fn a_refused_paste_during_backoff_blocks_enter_after_reconnect() {
        let (_home, listener, mut app, agent) = need_ok!(local("refusal", "test", ""));
        run_command(&mut app, agent, "workspace show test");
        let mut first = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        drop(first);
        pump_until(&mut app, |app| !connected(app));
        paste(&mut app, "missing text".into());
        let mut second = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut second, 80, 23);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(active(&app).status(), Some(crate::NOT_SENT));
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
        if active(app).pending_cycle.is_none() || is_workspace_shown(app.world()) {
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
        pump_until(app, discovery_done);
        let state = discovery(app);
        assert!(active(app).pending_cycle.is_none() && state.remote.len() == 1);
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
        if context(&app).picking().is_none() {
            return Err(io::Error::other("workspace picker did not take input"));
        }
        Ok((app, shell, control, refresh))
    }

    #[test]
    fn local_picker_waits_for_fresh_peers_without_consuming_the_draft() {
        let (_home, control, mut app, agent) = need_ok!(remote("pick-local"));
        paste(&mut app, "draft".into());
        run_command(&mut app, agent, "workspace pick");
        assert!(context(&app).picking().is_some());
        let refresh = need_ok!(cold_refresh(&mut app, &control));
        paste(&mut app, "bet".into());
        assert!(screen_text(&app).contains("Looking for remote terminals"));
        finish_discovery(&mut app, refresh);
        assert!(screen_text(&app).contains("box2:beta"));
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        let _remote = need_ok!(pinned_open(&mut app, &control, "beta"));
        run_command(&mut app, agent, "workspace local");
        assert_main_editor(&mut app, "draft");

        run_command(&mut app, agent, "workspace pick");
        let refresh = need_ok!(cold_refresh(&mut app, &control));
        assert!(!screen_text(&app).contains("box2:beta"));
        send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
        finish_discovery(&mut app, refresh);
        assert!(context(&app).picking().is_none());
        assert_main_editor(&mut app, "draft");
    }

    // Let box2 reply first while the alphabetically earlier peer stays silent.
    fn partial_scan(control: &UnixListener) -> io::Result<UnixStream> {
        use std::io::{BufRead, BufReader};
        let mut peers = request(std::thread::yield_now, control, json!({"peers":{}}))?;
        writeln!(
            peers,
            "{}",
            json!({"peers":[
                {"alias":"aaa","id":"p0","connected":false},
                {"alias":"box2","id":"p1","connected":true}
            ]})
        )?;
        let mut slow = None;
        for _ in 0..2 {
            let mut stream = accept(std::thread::yield_now, control)?;
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line)?;
            let req: serde_json::Value = serde_json::from_str(&line)?;
            match req.pointer("/services/peer/id").and_then(|v| v.as_str()) {
                Some("p0") => slow = Some(stream),
                Some("p1") => stream
                    .write_all(b"{\"services\":[\"term-beta\"],\"id\":\"p1\",\"direct\":true}\n")?,
                _ => return Err(io::Error::other("missing pin")),
            }
        }
        slow.ok_or_else(|| io::Error::other("missing slow peer"))
    }

    #[test]
    fn discovery_streams_each_peer_as_it_answers_and_stops_when_dropped() {
        let home = TempHome::new("stream");
        let control = need_ok!(UnixListener::bind(control_socket_path(home.path())));
        let rx = discover(home.path().into(), Wake::default());
        let mut slow = need_ok!(partial_scan(&control));
        let wait_until = |ready: &dyn Fn() -> bool| {
            let deadline = Instant::now() + TIMEOUT;
            while !ready() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
        };
        let next_alias = || match rx.try_recv() {
            Ok(DiscoveryUpdate::Peer(entry)) => Some(entry.peer.alias),
            _ => None,
        };
        wait_until(&|| !rx.is_empty());
        assert_eq!(next_alias().as_deref(), Some("box2"));
        assert!(rx.is_empty() && !rx.is_closed());
        need_ok!(slow.write_all(b"{\"services\":[],\"id\":\"p0\",\"direct\":false}\n"));
        wait_until(&|| rx.is_closed());
        assert_eq!(next_alias().as_deref(), Some("aaa"));
        assert!(matches!(rx.try_recv(), Ok(DiscoveryUpdate::Done(None))));
        assert!(rx.is_empty());

        let rx = discover(home.path().into(), Wake::default());
        let mut pending = need_ok!(partial_scan(&control));
        // With the fast peer taken, only the drop can end the scan early: no
        // update is left to fail to send.
        wait_until(&|| !rx.is_empty());
        assert!(matches!(rx.try_recv(), Ok(DiscoveryUpdate::Peer(_))));
        drop(rx);
        let dropped = Instant::now();
        assert_eq!(need_ok!(pending.read(&mut [0])), 0);
        assert!(dropped.elapsed() < DISCOVERY_TIMEOUT / 2);
    }

    #[test]
    fn reopening_a_picker_checks_partial_rows_against_the_newly_visible_terminal() {
        let (_home, control, mut app, agent) = need_ok!(remote("repick"));
        run_command(&mut app, agent, "workspace pick");
        let _slow = need_ok!(partial_scan(&control));
        pump_until(&mut app, |app| screen_text(app).contains("box2:beta"));
        send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
        let mut old = need_ok!(
            discovery(&app)
                .arrivals()
                .first()
                .cloned()
                .ok_or("missing fast peer")
        );
        old.peer.id = "previous".into();
        old.names = vec!["alpha".into()];
        app.world_mut()
            .resource_mut::<DiscoveryState>()
            .remote
            .push(old);
        run_command(&mut app, agent, "workspace next");
        let _opened = need_ok!(request(
            || app.update(),
            &control,
            json!({"open":{"peer":{"alias":"box2","id":"previous"},"service":"term-alpha"}})
        ));
        run_command(&mut app, agent, "workspace pick");
        assert!(!screen_text(&app).contains("box2:beta"));
    }

    #[test]
    fn a_ready_terminal_is_selectable_before_a_slow_peer_and_stays_selected() {
        for (wait_for_both, interrupt) in [(false, false), (true, false), (false, true)] {
            let (_home, control, mut app, agent) = need_ok!(remote("partial"));
            run_command(&mut app, agent, "workspace pick");
            paste(&mut app, "beta".into());
            let mut slow = need_ok!(partial_scan(&control));
            pump_until(&mut app, |app| screen_text(app).contains("box2:beta"));
            assert!(
                !discovery_done(&app),
                "fast terminal waited for slow discovery"
            );
            let finish =
                |app: &mut App, slow: &mut UnixStream| {
                    need_ok!(slow.write_all(
                        b"{\"services\":[\"term-beta\"],\"id\":\"p0\",\"direct\":true}\n"
                    ));
                    pump_until(app, discovery_done);
                    assert!(
                        discovery(app)
                            .remote
                            .first()
                            .is_some_and(|entry| entry.peer.alias == "aaa")
                    );
                };
            let mut old = need_ok!(
                discovery(&app)
                    .arrivals()
                    .first()
                    .cloned()
                    .ok_or("missing result")
            );
            old.peer.id = "previous".into();
            old.names.push("omega".into());
            app.world_mut()
                .resource_mut::<DiscoveryState>()
                .remote
                .push(old);
            if interrupt {
                let scan = need_ok!(discovery(&app).in_flight.as_ref().ok_or("no active scan"));
                scan.updates.close();
                pump_until(&mut app, discovery_done);
            }
            if wait_for_both {
                finish(&mut app, &mut slow);
                assert!(screen_text(&app).contains("aaa:beta"));
            }
            send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
            let _opened = need_ok!(pinned_open(&mut app, &control, "beta"));
            if !wait_for_both && !interrupt {
                // Never use the previous peer's next terminal under the fresh pin.
                run_command(&mut app, agent, "workspace next");
                assert!(active(&app).pending_cycle.is_some());
                finish(&mut app, &mut slow);
                assert!(!active(&app).is_shown());
            }
            assert!(context(&app).picking().is_none());
        }
    }

    #[test]
    fn empty_local_picker_explains_what_is_missing() {
        let home = TempHome::new("pick-empty");
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace pick");
        let screen = screen_text(&app);
        assert!(screen.contains("No held terminals"));
        assert!(screen.contains("rig-hold start"), "{screen}");
        send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
        assert!(context(&app).picking().is_none());
        run_command(&mut app, agent, "workspace");
        assert!(
            app.world()
                .resource::<RecordedNotices>()
                .0
                .iter()
                .any(|(_, text)| text.contains("rig-hold start"))
        );
    }

    #[test]
    fn filtering_and_opening_a_quiet_terminal_explain_the_next_action() {
        let (_home, listener, mut app, agent) =
            need_ok!(local("quiet", "demo", "[workspaces]\nprefix='ctrl+a'"));
        run_command(&mut app, agent, "workspace pick");
        paste(&mut app, "x".into());
        let empty = screen_text(&app);
        assert!(empty.contains("No matches"), "{empty}");
        assert!(!empty.contains("Enter picks"));
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert!(context(&app).picking().is_some());
        send_key(&mut app, KeyCode::Backspace, KeyModifiers::NONE);
        paste(&mut app, "demo".into());
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        let mut stream = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut stream, 80, 23);
        pump_until(&mut app, connected);
        let ready = screen_text(&app);
        assert!(
            ready.contains("demo") && ready.contains("ctrl+a W"),
            "{ready}"
        );
        need_ok!(write_output_frame(&mut stream, b"ready"));
        wait_for_row(&mut app, "ready");
        assert!(!screen_text(&app).contains("ctrl+a W"));
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::CONTROL);
        send_key(&mut app, KeyCode::Char('W'), KeyModifiers::NONE);
        assert_eq!(need_ok!(stream.read(&mut [0])), 0);
    }

    #[test]
    fn cold_picker_keeps_its_filter_and_opens_the_matching_remote() {
        let home = TempHome::new("picker");
        let (mut app, _shell, control, refresh) = need_ok!(cold_picker(home.path()));
        paste(&mut app, "bet".into());
        finish_discovery(&mut app, refresh);
        pump_until(&mut app, |app| {
            screen(app)
                .rows()
                .iter()
                .any(|row| row.contains("box2:beta"))
        });
        let text = screen_text(&app);
        assert!(text.contains("BUILD-OK"), "{text}");
        assert!(!text.contains("box2:alpha"), "{text}");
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
            active(&app).target(),
            Some(&WorkspaceTarget::local("alpha"))
        );
        assert!(context(&app).picking().is_none());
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
            assert!(context(&app).picking().is_none());
            let target =
                (command == "workspace show other").then(|| WorkspaceTarget::local("other"));
            assert_eq!(active(&app).target(), target.as_ref());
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
            assert!(context(&app).picking().is_none());
            assert_eq!(is_workspace_shown(app.world()), !switch);
        }
    }

    #[test]
    fn cold_next_and_prev_render_first_and_last_remote() {
        for (command, name) in [("workspace next", "alpha"), ("workspace prev", "beta")] {
            let (_home, listener, mut app, agent) = need_ok!(remote("coldcycle"));
            let refresh = need_ok!(defer_cold_cycle(&mut app, agent, &listener, command));
            finish_discovery(&mut app, refresh);
            assert_eq!(
                active(&app).target(),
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
        let (_home, listener, mut app, agent) = need_ok!(remote("cancelcycle"));
        let refresh = need_ok!(defer_cold_cycle(
            &mut app,
            agent,
            &listener,
            "workspace next"
        ));
        run_command(&mut app, agent, "workspace show box2:explicit");
        finish_discovery(&mut app, refresh);
        assert_eq!(
            active(&app).target(),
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
        assert_eq!(context(&app).answering(), Some(question));
        let text = screen_text(&app);
        assert!(text.contains("proposed"), "hidden answer: {text}");
        assert!(!is_workspace_shown(app.world()));
        paste(&mut app, " answer".into());
        let text = screen_text(&app);
        assert!(text.contains("proposed answer"), "lost answer: {text}");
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
        paste(&mut app, " continues".into());
        let text = screen_text(&app);
        assert!(text.contains("my draft continues"), "{text}");
    }

    #[test]
    fn an_inline_question_cancels_a_cold_cycle_even_if_it_disappears() {
        let _ = interrupt_cycle("askcycle", |app| {
            let Some(agent) = app.world().resource::<ShownAgent>().0 else {
                return;
            };
            let question = app
                .world_mut()
                .spawn((Ask::new("Title?").initial("draft"), ForAgent(agent)))
                .id();
            app.update();
            assert_eq!(context(app).answering(), Some(question));
            app.world_mut().despawn(question);
        });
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
        assert!(screen_text(&app).contains("local draft"));
    }

    #[test]
    fn public_show_supersedes_deferred_navigation() {
        let (home, listener, mut app, agent) = need_ok!(remote("late-show"));
        let refresh = need_ok!(defer_cold_cycle(
            &mut app,
            agent,
            &listener,
            "workspace next"
        ));
        let target = WorkspaceTarget::local("later");
        let _local = need_ok!(UnixListener::bind(
            services_dir(home.path()).join("term-later.sock")
        ));
        app.world_mut()
            .resource_mut::<ActiveWorkspace>()
            .show(target.clone());
        app.update();
        assert_eq!(active(&app).target(), Some(&target));
        finish_discovery(&mut app, refresh);
        assert_eq!(active(&app).target(), Some(&target));
    }

    #[test]
    fn status_banner_clears_underlying_terminal_text() {
        let (_home, listener, mut app, agent) = need_ok!(local("banner", "t", ""));
        run_command(&mut app, agent, "workspace show t");
        let mut first = need_ok!(accept(|| app.update(), &listener));
        expect_resize(&mut first, 80, 23);
        need_ok!(write_output_frame(&mut first, b"hello\x1b[1;74HOLDROW"));
        wait_for_row(&mut app, "OLDROW");
        drop(first);
        wait_for_row(&mut app, "Disconnected");
        assert!(!screen_text(&app).contains("OLDROW"));
    }

    #[test]
    fn a_covered_editor_does_not_keep_input_on_workspace_entry() {
        let side = Placement::Bottom(Constraint::Length(3));
        for (before_draw, placement) in [(true, side), (false, side), (false, Placement::Cover)] {
            let (_home, listener, mut app, agent) = need_ok!(local("bottom", "t", ""));
            let panel = app
                .world_mut()
                .spawn((Editor::default(), TuiPanel::new(placement)))
                .id();
            app.world_mut().resource_mut::<rig_tui::KeyFocus>().0 = Some(panel);
            paste(&mut app, "local".into());
            run_chosen(agent, "workspace show t").apply(app.world_mut());
            if before_draw {
                paste(&mut app, "too early".into());
                assert_eq!(refusals(&app), 1);
            } else {
                let mut stream = need_ok!(accept(|| app.update(), &listener));
                expect_resize(&mut stream, 80, 23);
                pump_until(&mut app, connected);
                paste(&mut app, "remote".into());
                assert_eq!(
                    app.world().get::<Editor>(panel).map(Editor::text),
                    Some("local")
                );
                expect_input(&mut stream, b"remote");
            }
            assert!(active(&app).is_shown());
            assert_eq!(
                app.world().get::<Editor>(panel).map(Editor::text),
                Some("local")
            );
            // A later local focus request must reveal the editor it activates.
            app.world_mut().resource_mut::<rig_tui::KeyFocus>().0 = Some(panel);
            if !before_draw {
                // A retry coming due in this frame is not an explicit selection.
                let mut active = app.world_mut().resource_mut::<ActiveWorkspace>();
                let pane = need_ok!(active.pane.as_mut().ok_or("missing pane"));
                pane.link =
                    crate::Link::Backoff(crate::WakeAt(std::time::UNIX_EPOCH), String::new());
                app.update();
                assert_eq!(app.world().resource::<rig_tui::KeyFocus>().0, Some(panel));
            }
            paste(&mut app, " again".into());
            assert!(!active(&app).is_shown());
            assert_eq!(
                app.world().get::<Editor>(panel).map(Editor::text),
                Some("local again")
            );
            assert!(screen_text(&app).contains("local again"));
        }
    }

    #[test]
    fn filter_sees_workspace_focus_on_the_next_key_after_public_show() {
        use rig_tui::{InputContext, InputSystems, KeyFocus, KeyScope, TuiKeys};

        #[derive(Resource, Default, Debug)]
        struct Seen(Vec<(Option<Entity>, KeyScope, Option<Entity>)>);

        for workspace_first in [false, true] {
            for same_batch in [false, true] {
                let home = TempHome::new("scope");
                let _listener = need_ok!(UnixListener::bind(
                    services_dir(home.path()).join("term-t.sock")
                ));
                let (mut app, _) = test_app_order(home.path(), "", workspace_first);
                let side = app
                    .world_mut()
                    .spawn((
                        Editor::default(),
                        TuiPanel::new(Placement::Bottom(Constraint::Length(3))),
                    ))
                    .id();
                app.world_mut().resource_mut::<KeyFocus>().0 = Some(side);
                paste(&mut app, "side".into());
                assert_eq!(context(&app).scope(), KeyScope::Panel(side));
                let record = |events: Res<PendingInput>,
                              focus: Res<KeyFocus>,
                              context: Res<InputContext>,
                              mut seen: ResMut<Seen>| {
                    if matches!(events.0.first(), Some(KeyInput::Event(Event::Key(key))) if key.code == KeyCode::Char('x'))
                    {
                        seen.0.push((focus.0, context.scope(), context.editor()));
                    }
                };
                app.init_resource::<Seen>()
                    .add_systems(TuiKeys, record.in_set(InputSystems::Filter))
                    .add_key_binding(
                        KeyBinding::new(KeyPress::key(KeyCode::F(5)), "Show workspace"),
                        |_: On<KeyPressed>, mut active: ResMut<ActiveWorkspace>| {
                            active.show(WorkspaceTarget::local("t"))
                        },
                    );
                if same_batch {
                    push_event(&mut app, Event::Key(KeyCode::F(5).into()));
                } else {
                    app.world_mut()
                        .resource_mut::<ActiveWorkspace>()
                        .show(WorkspaceTarget::local("t"));
                }
                send_key(&mut app, KeyCode::Char('x'), KeyModifiers::NONE);
                assert_eq!(refusals(&app), 1);
                assert_main_editor(&mut app, "");
                assert_eq!(
                    app.world().get::<Editor>(side).map(Editor::text),
                    Some("side")
                );
                let world = app.world_mut();
                let pane = need_ok!(
                    world
                        .query_filtered::<Entity, With<WorkspacePane>>()
                        .single(world)
                );
                let main = need_ok!(
                    world
                        .query_filtered::<Entity, With<MainEditor>>()
                        .single(world)
                );
                assert_eq!(
                    world.resource::<Seen>().0,
                    [(Some(pane), KeyScope::Panel(pane), Some(main))]
                );
                world
                    .resource_mut::<ActiveWorkspace>()
                    .show(WorkspaceTarget::local("other"));
                send_key(&mut app, KeyCode::Char('x'), KeyModifiers::NONE);
                let world = app.world_mut();
                let other = need_ok!(
                    world
                        .query_filtered::<Entity, With<WorkspacePane>>()
                        .single(world)
                );
                assert_ne!(pane, other);
                assert_eq!(
                    world.resource::<Seen>().0.last(),
                    Some(&(Some(other), KeyScope::Panel(other), Some(main)))
                );
                world.resource_mut::<ActiveWorkspace>().show_local();
                send_key(&mut app, KeyCode::Char('x'), KeyModifiers::NONE);
                assert_eq!(
                    app.world().resource::<Seen>().0.last(),
                    Some(&(None, KeyScope::Input, Some(main)))
                );
                assert_main_editor(&mut app, "x");
            }
        }
    }

    #[test]
    fn pre_layout_input_does_not_edit_a_hidden_draft() {
        let (_home, _listener, mut app, agent) = need_ok!(local("predraw", "t", ""));
        run_chosen(agent, "workspace show t").apply(app.world_mut());
        // Exercise initial focus and reclaim it after an unbound panel Esc,
        // all before the first draw. Neither local key may reach the draft.
        for key in [KeyCode::Char('q'), KeyCode::Esc, KeyCode::Char('z')] {
            push_event(
                &mut app,
                Event::Key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL)),
            );
            push_event(&mut app, Event::Key(key.into()));
        }
        paste(&mut app, "not yet".into());
        assert_eq!(refusals(&app), 1);
        assert!(screen_text(&app).contains("Workspace input not sent"));
        let world = app.world_mut();
        let editor = need_ok!(
            world
                .query_filtered::<&Editor, With<MainEditor>>()
                .single(world)
        );
        assert_eq!(editor.text(), "");
    }
}

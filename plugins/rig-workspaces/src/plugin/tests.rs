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

    use super::socket::{TIMEOUT, TempHome, accept, need_ok};
    use crate::WorkspacesPlugin;
    use crate::plugin::protocol::{TAG_DATA, TAG_EXIT, TAG_RESIZE, WorkspaceTarget};
    use crate::plugin::{ActiveWorkspace, WorkspacePane, is_workspace_shown};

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

    fn local(
        tag: &str,
        name: &str,
        settings: &str,
    ) -> io::Result<(TempHome, UnixListener, App, Entity)> {
        let home = TempHome::new(tag);
        let listener = UnixListener::bind(home.hold_dir().join(format!("term-{name}.sock")))?;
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

    fn write_output_frame(stream: &mut impl Write, data: &[u8]) -> io::Result<()> {
        let mut frame = Vec::new();
        crate::hold::protocol::encode_data_frame(data, &mut frame);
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
            b"\x1b[2J\x1b[1;1H\x1b[1;38;2;10;200;30mRIG-HELD\x1b[0m\x1b[3;5HReady>\x1b[3;11H",
        ));
        wait_for_row(&mut app, "RIG-HELD");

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

        // Single prefix (Ctrl+B): reaches local binding, NOT forwarded to the holder.
        send_key(&mut app, KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert_eq!(app.world().resource::<PrefixHits>().0, 1);

        // Second prefix (Ctrl+B): forwarded ONCE to the holder, NOT delivered to local binding.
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
    fn silent_and_missing_servers_never_block_app_update_and_missing_retries() {
        let home = TempHome::new("nonblock");
        let silent_sock = home.hold_dir().join("term-silent.sock");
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
        let later_sock = home.hold_dir().join("term-later.sock");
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
        let _l1 = need_ok!(UnixListener::bind(home.hold_dir().join("term-alpha.sock")));
        let _l2 = need_ok!(UnixListener::bind(home.hold_dir().join("term-beta.sock")));
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace");
        pump_until(&mut app, |app| {
            app.world()
                .resource::<RecordedNotices>()
                .0
                .iter()
                .any(|(level, text)| {
                    *level == NoticeLevel::Info
                        && text == "local Rig (shown)\nLocal workspaces:\n  alpha\n  beta"
                })
        });

        for (command, expected) in [
            ("workspace next", Some(&WorkspaceTarget::local("alpha"))),
            ("workspace next", Some(&WorkspaceTarget::local("beta"))),
            ("workspace next", None),
            ("workspace prev", Some(&WorkspaceTarget::local("beta"))),
            ("workspace prev", Some(&WorkspaceTarget::local("alpha"))),
            ("workspace prev", None),
        ] {
            run_command(&mut app, agent, command);
            assert_eq!(active(&app).target(), expected, "{command}");
        }

        // Invalid subcommand and invalid target emit Notice::error naming the offending value.
        run_command(&mut app, agent, "workspace bogus");
        run_command(&mut app, agent, "workspace show box:bad");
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
                .any(|(l, t)| *l == NoticeLevel::Error && t.contains("box:bad")),
            "{notices:?}"
        );
    }

    fn refusals(app: &App) -> usize {
        app.world()
            .resource::<RecordedNotices>()
            .0
            .iter()
            .filter(|(level, text)| *level == NoticeLevel::Error && text == crate::plugin::NOT_SENT)
            .count()
    }

    #[test]
    fn paste_limit_counts_utf8_and_both_bracket_markers() {
        for bracketed in [false, true] {
            let bytes = crate::plugin::keys::encode_paste("é", bracketed);
            let limit = bytes.len();
            assert_eq!(
                crate::plugin::bounded_paste("é", bracketed, limit),
                Some(bytes)
            );
            assert_eq!(
                crate::plugin::bounded_paste("é", bracketed, limit - 1),
                None
            );
        }
    }

    #[test]
    fn oversized_paste_refusal_survives_reconnect_without_blocking_local_control() {
        let (_home, listener, mut app, agent) = need_ok!(local("busy", "busy", ""));
        run_command(&mut app, agent, "workspace show busy");
        let mut first = need_ok!(accept(|| app.update(), &listener));
        send_key(&mut app, KeyCode::Char('a'), KeyModifiers::NONE);
        paste(
            &mut app,
            "x".repeat(crate::plugin::transport::INPUT_BYTES + 1),
        );
        let refused = |app: &App| {
            let screen = screen(app).rows();
            assert!(screen.first().is_some_and(|s| s.contains("input not sent")));
            assert_eq!(active(app).status(), Some(crate::plugin::NOT_SENT));
        };
        assert_eq!(refusals(&app), 1);
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        expect_input(&mut first, b"a");
        refused(&app);
        drop(first);
        app.world_mut()
            .resource_mut::<TuiTestScreen>()
            .resize(96, 32);
        let mut retry = need_ok!(accept(|| app.update(), &listener));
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
        run_command(&mut app, agent, "workspace show busy");
        assert_eq!(need_ok!(retry.read(&mut [0])), 0);
        let mut fresh = need_ok!(accept(|| app.update(), &listener));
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
        need_ok!(first.write_all(
            &[TAG_DATA, 1, 0, 0, 0, b'x'].repeat(crate::plugin::transport::CHANNEL_CAPACITY)
        ));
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
    fn unfinished_paste_blocks_enter_after_reconnect() {
        let (_home, listener, mut app, agent) = need_ok!(local("lost", "lost", ""));
        run_command(&mut app, agent, "workspace show lost");
        let mut first = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut first, 80, 23);
        // Disconnect while a paste larger than the socket buffer is in flight.
        paste(&mut app, "x".repeat(crate::plugin::transport::INPUT_BYTES));
        need_ok!(first.read_exact(&mut [0; 5]));
        assert_ne!(active(&app).status(), Some(crate::plugin::NOT_SENT));
        drop(first);

        let mut retry = need_ok!(accept(|| app.update(), &listener));
        pump_until(&mut app, connected);
        expect_resize(&mut retry, 80, 23);
        assert_eq!(refusals(&app), 1);
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(refusals(&app), 1);
        assert_eq!(active(&app).status(), Some(crate::plugin::NOT_SENT));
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
        assert_eq!(active(&app).status(), Some(crate::plugin::NOT_SENT));
        run_command(&mut app, agent, "workspace local");
        assert_eq!(need_ok!(second.read(&mut [0])), 0);
    }

    fn covered_picker(home: &TempHome) -> io::Result<(App, UnixStream)> {
        let local = UnixListener::bind(home.hold_dir().join("term-build.sock"))?;
        let (mut app, agent) = test_app(home.path(), "");
        run_command(&mut app, agent, "workspace show build");
        let mut shell = accept(|| app.update(), &local)?;
        write_output_frame(&mut shell, b"BUILD-OK")?;
        wait_for_row(&mut app, "BUILD-OK");
        run_command(&mut app, agent, "workspace");
        if context(&app).picking().is_none() {
            return Err(io::Error::other("workspace picker did not take input"));
        }
        Ok((app, shell))
    }

    #[test]
    fn local_picker_preserves_the_draft_on_selection_and_cancel() {
        let (_home, listener, mut app, agent) = need_ok!(local("pick-local", "beta", ""));
        paste(&mut app, "draft".into());
        run_command(&mut app, agent, "workspace pick");
        assert!(context(&app).picking().is_some());
        paste(&mut app, "bet".into());
        assert!(screen_text(&app).contains("beta"));
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        let _shell = need_ok!(accept(|| app.update(), &listener));
        run_command(&mut app, agent, "workspace local");
        assert_main_editor(&mut app, "draft");

        run_command(&mut app, agent, "workspace pick");
        send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
        assert!(context(&app).picking().is_none());
        assert_main_editor(&mut app, "draft");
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
    fn covered_picker_filters_and_opens_another_terminal() {
        let home = TempHome::new("picker");
        let listener = need_ok!(UnixListener::bind(home.hold_dir().join("term-beta.sock")));
        let (mut app, _shell) = need_ok!(covered_picker(&home));
        paste(&mut app, "bet".into());
        let text = screen_text(&app);
        assert!(text.contains("BUILD-OK"), "{text}");
        assert!(text.contains("beta"), "{text}");
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        let _next = need_ok!(accept(|| app.update(), &listener));
    }

    #[test]
    fn picker_keeps_a_selected_terminal_that_disappeared() {
        let home = TempHome::new("missing");
        let socket = home.hold_dir().join("term-alpha.sock");
        let local = need_ok!(UnixListener::bind(&socket));
        let (mut app, _shell) = need_ok!(covered_picker(&home));
        send_key(&mut app, KeyCode::Down, KeyModifiers::NONE);
        drop(local);
        need_ok!(std::fs::remove_file(socket));
        send_key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(
            active(&app).target(),
            Some(&WorkspaceTarget::local("alpha"))
        );
        assert!(context(&app).picking().is_none());
    }

    #[test]
    fn explicit_workspace_change_closes_the_picker() {
        for command in ["workspace show other", "workspace local", "workspace next"] {
            let home = TempHome::new("explicit");
            let (mut app, _shell) = need_ok!(covered_picker(&home));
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
            app.update();
            assert!(context(&app).picking().is_none());
            let target =
                (command == "workspace show other").then(|| WorkspaceTarget::local("other"));
            assert_eq!(active(&app).target(), target.as_ref());
        }
    }

    #[test]
    fn escape_and_switching_agents_dismiss_the_picker() {
        for switch in [false, true] {
            let home = TempHome::new("dismiss");
            let (mut app, _shell) = need_ok!(covered_picker(&home));
            if switch {
                let entity = spawn_root(app.world_mut(), ()).id();
                app.world_mut().trigger(rig_tui::ShowAgent { entity });
                app.update();
            } else {
                send_key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
            }
            app.update();
            assert!(context(&app).picking().is_none());
            assert_eq!(is_workspace_shown(app.world()), !switch);
        }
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
                paste(&mut app, "held".into());
                assert_eq!(
                    app.world().get::<Editor>(panel).map(Editor::text),
                    Some("local")
                );
                expect_input(&mut stream, b"held");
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
                pane.connection = crate::plugin::Connection::Backoff(
                    crate::plugin::WakeAt(std::time::UNIX_EPOCH),
                    String::new(),
                );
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
                let _listener = need_ok!(UnixListener::bind(home.hold_dir().join("term-t.sock")));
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

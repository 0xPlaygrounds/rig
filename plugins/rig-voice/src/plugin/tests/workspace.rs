use super::*;
use crate::{MultiplexerPlugin, menu::Menu, multiplexer};
use rig_harness::{harness_protocol::Home, rig_ecs::commands::run_chosen};
use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use rig_tui::ratatui::layout::Constraint;
use rig_tui::{
    Editor, KeyFocus, KeyInput, MainEditor, PendingInput, Placement, TuiPanel, TuiPlugin,
    TuiTestScreen,
};
use rig_workspaces::{
    ActiveWorkspace, WorkspacesPlugin,
    protocol::{TAG_DATA, TAG_RESIZE, control_socket_path, services_dir},
};
use std::io::{self, Read};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Resource)]
struct TestHome(std::path::PathBuf);

impl Drop for TestHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn configured(
    workspace_first: bool,
    settings: &str,
    keyboard: bool,
) -> io::Result<(App, Entity, UnixListener)> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let home = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("mux-{}-{id}", std::process::id()));
        match std::fs::create_dir(&path) {
            Ok(()) => break path,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let home = TestHome(home);
    let dir = services_dir(&home.0);
    std::fs::create_dir_all(&dir)?;
    let listener = UnixListener::bind(dir.join("term-shell.sock"))?;
    let (mut app, _) = app_on(&MemoryStore::default());
    app.insert_resource(Invoked::default())
        .insert_resource(Settings::from_toml(settings))
        .insert_resource(RigHome(Home::at(&home.0)))
        .insert_resource(home)
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            rig_harness::pick::PickPlugin,
            TuiPlugin,
        ));
    // As in navigate::screen, install the terminal-only pieces on a test screen.
    // Vary both plugin and filter registration order.
    if workspace_first {
        app.add_plugins(WorkspacesPlugin);
    }
    app.add_plugins(MultiplexerPlugin);
    if keyboard {
        multiplexer::install_bar(&mut app);
    }
    if !workspace_first {
        app.add_plugins(WorkspacesPlugin);
    }
    let agent = spawn_root(app.world_mut(), Name::new("main")).id();
    app.finish();
    if keyboard {
        rig_tui::add_view(&mut app);
        app.insert_resource(TuiTestScreen::new(100, 40));
    }
    app.update();
    Ok((app, agent, listener))
}

#[test]
fn workspace_listing_without_a_menu_does_not_require_a_picker() {
    let setup = configured(false, "", false);
    assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
    let Ok((mut app, agent, _listener)) = setup else {
        return;
    };
    for select in [false, true] {
        if select {
            run_chosen(agent, "workspace show shell").apply(app.world_mut());
            app.update();
        }
        let world = app.world_mut();
        let mut notes = world.resource::<Messages<Notice>>().get_cursor_current();
        run_chosen(agent, "agent ws-list").apply(world);
        let mut notices = notes.read(world.resource::<Messages<Notice>>());
        assert!(
            notices
                .any(|n| n.level == NoticeLevel::Info
                    && n.text.contains("Local workspaces:\n  shell")),
            "select={select}"
        );
        assert_eq!(world.query::<&Picker>().iter(world).count(), 0);
    }
}

fn connected(workspace_first: bool, settings: &str) -> io::Result<(App, Entity, UnixStream)> {
    let (mut app, agent, listener) = configured(workspace_first, settings, true)?;
    run_chosen(agent, "workspace show shell").apply(app.world_mut());
    let limit = Duration::from_secs(2);
    let deadline = Instant::now() + limit;
    while !app.world().resource::<ActiveWorkspace>().is_connected() {
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        app.update();
    }
    listener.set_nonblocking(true)?;
    let (stream, _) = listener.accept()?;
    stream.set_read_timeout(Some(limit))?;
    Ok((app, agent, stream))
}

// The marker after the menu closes is a barrier for all previous input.
fn through_marker(mut stream: UnixStream) -> io::Result<Vec<u8>> {
    let mut got = Vec::new();
    for _ in 0..16 {
        let mut header = [0; 5];
        stream.read_exact(&mut header)?;
        let [tag, a, b, c, d] = header;
        if tag == TAG_RESIZE {
            continue;
        }
        let len = u32::from_le_bytes([a, b, c, d]) as usize;
        if tag != TAG_DATA || len > 128 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut data = vec![0; len];
        stream.read_exact(&mut data)?;
        got.extend(data);
        if got.contains(&b'!') {
            return Ok(got);
        }
    }
    Err(io::ErrorKind::InvalidData.into())
}

fn send(app: &mut App, events: impl IntoIterator<Item = Event>) {
    app.world_mut()
        .resource_mut::<PendingInput>()
        .0
        .extend(events.into_iter().map(KeyInput::Event));
    app.update();
}

fn key(c: char) -> Event {
    Event::Key(KeyCode::Char(c).into())
}

fn ctrl(c: char) -> Event {
    Event::Key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL))
}

#[test]
fn shifted_prefix_opens_the_menu_then_sends_one_literal() {
    let setup = connected(false, "[multiplexer]\nprefix='shift+tab'");
    assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
    let Ok((mut app, _, stream)) = setup else {
        return;
    };
    let prefix = Event::Key(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT));
    let repeat =
        KeyEvent::new_with_kind(KeyCode::BackTab, KeyModifiers::SHIFT, KeyEventKind::Repeat);
    send(&mut app, [prefix.clone(), Event::Key(repeat)]);
    assert!(app.world().resource::<Menu>().0.is_some());
    send(&mut app, [prefix, key('!')]);
    assert_eq!(through_marker(stream).ok(), Some(b"\x1b[Z!".to_vec()));
}

#[test]
fn a_menu_prefix_that_shadows_return_offers_navigation_instead() {
    let setup = connected(
        false,
        "[multiplexer]\nprefix='W'\n[workspaces]\nprefix='ctrl+x'",
    );
    assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
    let Ok((mut app, _, stream)) = setup else {
        return;
    };
    send(&mut app, [ctrl('x')]);
    let rows = app.world().resource::<TuiTestScreen>().rows();
    assert!(
        rows.iter()
            .any(|row| row.contains("w list") && !row.contains("W return")),
        "{rows:?}"
    );
    send(&mut app, [key('W')]);
    let rows = app.world().resource::<TuiTestScreen>().rows();
    assert!(
        rows.iter()
            .any(|row| row.contains("↑↓ ↵  back to this rig")),
        "{rows:?}"
    );
    send(&mut app, [key('W'), key('!')]);
    assert_eq!(through_marker(stream).ok(), Some(b"W!".to_vec()));
}

#[test]
fn a_printable_prefix_still_repeats_inside_a_menu_prompt() {
    let setup = connected(false, "[multiplexer]\nprefix='q'");
    assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
    let Ok((mut app, agent, _stream)) = setup else {
        return;
    };
    let repeat =
        KeyEvent::new_with_kind(KeyCode::Char('q'), KeyModifiers::NONE, KeyEventKind::Repeat);
    send(
        &mut app,
        [
            key('q'),
            key('r'),
            key('q'),
            Event::Key(repeat),
            Event::Key(KeyCode::Enter.into()),
        ],
    );
    assert_eq!(app.world().get::<Name>(agent).map(Name::as_str), Some("qq"));
}

#[test]
fn workspace_menu_routes_each_event_before_the_next_draw() {
    for workspace_first in [false, true] {
        for batched in [false, true] {
            for (settings, prefix, extra, expected) in [
                ("", 'b', "", b"\x02!".as_slice()),
                ("[multiplexer]\nprefix='ctrl+a'", 'a', "b", b"\x01\x02!"),
                (
                    "[multiplexer]\nprefix='ctrl+a'\n[workspaces]\nprefix='ctrl+x'",
                    'a',
                    "bxx",
                    b"\x01\x02\x18!",
                ),
                ("[workspaces]\nprefix='ctrl+b'", 'b', "", b"\x02!"),
            ] {
                let setup = connected(workspace_first, settings);
                assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
                let Ok((mut app, agent, stream)) = setup else {
                    return;
                };
                let mut keys = vec![
                    ctrl(prefix),
                    ctrl(prefix),
                    ctrl(prefix),
                    key('r'),
                    Event::Paste("local".into()),
                    Event::Key(KeyCode::Enter.into()),
                ];
                keys.extend(extra.chars().map(ctrl));
                keys.push(key('!'));
                if batched {
                    send(&mut app, keys);
                } else {
                    for event in keys {
                        send(&mut app, [event]);
                    }
                }
                assert_eq!(
                    through_marker(stream).ok().as_deref(),
                    Some(expected),
                    "workspace_first={workspace_first} batched={batched} {settings}"
                );
                assert!(app.world().resource::<Menu>().0.is_none());
                assert_eq!(
                    app.world().get::<Name>(agent).map(Name::as_str),
                    Some("local")
                );
                send(&mut app, [ctrl(prefix), key('W'), key('z')]);
                assert!(!app.world().resource::<ActiveWorkspace>().is_shown());
                let world = app.world_mut();
                let editor = world
                    .query_filtered::<&Editor, With<MainEditor>>()
                    .single(world)
                    .ok();
                assert_eq!(editor.map(Editor::text), Some("z"));
            }
        }
    }
}

#[test]
fn workspace_picker_owns_the_batch_even_while_discovery_waits() -> io::Result<()> {
    for workspace_first in [false, true] {
        let (mut app, _, mut stream) = connected(workspace_first, "")?;
        // Leave the daemon silent: the picker must not wait for a reply.
        let home = &app.world().resource::<TestHome>().0;
        let _control = UnixListener::bind(control_socket_path(home))?;
        let search = |text: &str| {
            [
                ctrl('b'),
                key('w'),
                Event::Paste(text.into()),
                Event::Key(KeyCode::Enter.into()),
            ]
        };
        send(&mut app, search("nomatch"));
        let rows = app.world().resource::<TuiTestScreen>().rows();
        assert!(rows.iter().any(|row| row.contains("nomatch")), "{rows:?}");
        assert!(app.world().resource::<ActiveWorkspace>().is_connected());
        send(&mut app, [Event::Key(KeyCode::Esc.into()), key('!')]);
        assert_eq!(through_marker(stream.try_clone()?)?, b"!");

        send(&mut app, search("local Rig").into_iter().chain([key('z')]));
        assert!(!app.world().resource::<ActiveWorkspace>().is_shown());
        let world = app.world_mut();
        let editor = world
            .query_filtered::<&Editor, With<MainEditor>>()
            .single(world)
            .ok();
        assert_eq!(editor.map(Editor::text), Some("z"));
        assert_eq!(stream.read(&mut [0])?, 0, "input leaked before disconnect");

        // The same chord must also own search text from a local draft.
        send(&mut app, [ctrl('b'), key('w'), Event::Paste("shel".into())]);
        assert!(
            app.world()
                .resource::<rig_tui::InputContext>()
                .picking()
                .is_some()
        );
        send(&mut app, [Event::Key(KeyCode::Esc.into()), key('!')]);
        // Select and detach before the next draw. The final key still belongs to the draft.
        send(
            &mut app,
            search("shell")
                .into_iter()
                .chain([ctrl('b'), key('W'), key('?')]),
        );
        assert!(!app.world().resource::<ActiveWorkspace>().is_shown());
        let world = app.world_mut();
        let editor = world
            .query_filtered::<&Editor, With<MainEditor>>()
            .single(world)
            .ok();
        assert_eq!(editor.map(Editor::text), Some("z!?"));
    }
    Ok(())
}

#[test]
fn workspace_yields_to_a_focused_local_editor() {
    let setup = connected(false, "[multiplexer]\nprefix=''");
    assert!(setup.is_ok(), "{:?}", setup.as_ref().err());
    let Ok((mut app, _, stream)) = setup else {
        return;
    };
    let panel = app
        .world_mut()
        .spawn((
            Editor::default(),
            TuiPanel::new(Placement::Over {
                width: Constraint::Length(40),
                height: Constraint::Length(5),
            }),
        ))
        .id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    app.update();
    send(&mut app, [Event::Paste("only here".into())]);
    let rows = app.world().resource::<TuiTestScreen>().rows();
    assert!(rows.iter().any(|row| row.contains("only here")), "{rows:?}");
    assert_eq!(app.world().resource::<KeyFocus>().0, Some(panel));
    assert_eq!(
        app.world().get::<Editor>(panel).map(Editor::text),
        Some("only here")
    );
    app.world_mut().despawn(panel);
    send(&mut app, [ctrl('b'), key('!')]);
    assert_eq!(through_marker(stream).ok(), Some(vec![2, b'!']));
}

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::Event;
use rig_harness::prelude::*;
use rig_harness::watch::{FileChanges, WatchEvent};

use super::super::view::TuiView;
use super::{FileIndex, WalkedPaths};
use crate::KeyInput;
use crate::tests::{
    Delivered, press, push, scratch, screen_rows, type_text, typed as typed_text, view_app,
    view_app_with, view_screen,
};
use crate::{CompletionKind, CompletionSource, InputContext};

fn wait_until(app: &mut App, mut done: impl FnMut(&App) -> bool) {
    let started = Instant::now();
    while !done(app) && started.elapsed() < Duration::from_secs(10) {
        app.update();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run_for(app: &mut App, wait: Duration) {
    let started = Instant::now();
    while started.elapsed() < wait {
        app.update();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn has_path(app: &App, path: &str) -> bool {
    app.world()
        .resource::<FileIndex>()
        .paths()
        .iter()
        .any(|listed| listed == path)
}

fn paste(app: &mut App, text: impl Into<String>) {
    push(app, KeyInput::Event(Event::Paste(text.into())));
    app.update();
}

fn notify_changed(app: &mut App, watch: Entity, path: PathBuf) {
    let event = WatchEvent::Changed(vec![path]);
    app.world_mut().write_message(FileChanges { watch, event });
}

/// Whether a completion list is open.
fn open(app: &App) -> bool {
    let view = app.world().resource::<TuiView>();
    view.completion.open().is_some()
}

/// The texts of the open completion list's items.
fn items(app: &App) -> Vec<String> {
    let open = app.world().resource::<TuiView>().completion.open();
    open.into_iter()
        .flat_map(|c| &c.items)
        .map(|i| i.text.clone())
        .collect()
}

#[derive(Resource, Default)]
struct CommandTrace {
    ran: Vec<Entity>,
    requests: usize,
}

fn record_command(In(args): In<CommandArgs>, mut trace: ResMut<CommandTrace>) {
    trace.ran.push(args.agent);
}

fn count_request(_: On<Add<ModelRequest>>, mut trace: ResMut<CommandTrace>) {
    trace.requests += 1;
}

fn command_screen(width: u16, height: u16) -> (App, Entity) {
    let (mut app, agent) = view_screen(width, height);
    app.init_resource::<CommandTrace>()
        .add_observer(count_request)
        .add_command("lantern", "Inspect the lighthouse log", record_command);
    (app, agent)
}

#[test]
fn help_shows_what_tab_inserts_and_only_enter_runs_it() {
    let (mut app, agent) = command_screen(80, 20);
    type_text(&mut app, "/lighthouse");
    let rows = screen_rows(&app);
    let shown = rows.windows(3).any(|rows| {
        matches!(rows, [title, item, keys] if title.contains("Help")
            && item.contains("/lantern") && item.contains("Inspect the lighthouse log")
            && keys.contains("Tab") && !keys.contains("or Enter completes"))
    });
    assert!(shown, "{rows:#?}");
    press(&mut app, "tab");
    assert_eq!(typed_text(&app), "/lantern ");
    assert!(app.world().resource::<CommandTrace>().ran.is_empty());
    let history = app.world().resource::<crate::PromptHistory>();
    assert!(history.entries.is_empty());
    press(&mut app, "enter");
    let trace = app.world().resource::<CommandTrace>();
    assert_eq!(trace.ran, [agent]);
    assert_eq!(trace.requests, 0);
    assert!(app.world().resource::<Delivered>().0.is_empty());
}

#[test]
fn enter_on_help_refuses_the_typed_word_then_sends_it_literally() {
    for keys in ["enter", "/ r e a s o n i n g enter"] {
        let (mut app, _) = command_screen(80, 20);
        app.add_command("effort", "Pick the reasoning setting", record_command);
        if keys == "enter" {
            type_text(&mut app, "/reasoning");
            assert_eq!(items(&app), ["effort"]);
        }
        press(&mut app, keys);
        assert_eq!(typed_text(&app), "/reasoning");
        assert!(!open(&app));
        let screen = screen_rows(&app).join("\n");
        assert!(screen.contains("Unknown command /reasoning."), "{screen}");
        assert!(app.world().resource::<Delivered>().0.is_empty());
        let trace = app.world().resource::<CommandTrace>();
        assert!(trace.ran.is_empty());
        assert_eq!(trace.requests, 0);
        press(&mut app, "enter");
        assert_eq!(app.world().resource::<Delivered>().0, ["/reasoning"]);
    }
}

#[test]
fn names_win_and_moving_in_help_does_not_change_what_enter_sends() {
    let (mut app, _) = command_screen(80, 20);
    app.add_command("watch", "Inspect the lighthouse log", record_command)
        .add_command("daylight", "Another name", record_command);
    type_text(&mut app, "/light");
    assert_eq!(items(&app), ["daylight"]);
    type_text(&mut app, "house");
    assert_eq!(items(&app), ["lantern", "watch"]);
    press(&mut app, "down enter");
    assert_eq!(typed_text(&app), "/lighthouse");
    assert!(!open(&app));
    press(&mut app, "ctrl+c / l i g h t h o u s e down tab");
    assert_eq!(typed_text(&app), "/watch ");
}

#[test]
fn help_tracks_visible_commands_without_another_key() {
    let (mut app, _) = command_screen(80, 20);
    let world = app.world_mut();
    let mut commands = world.query_filtered::<Entity, With<SlashCommand>>();
    let lantern = crate::tests::need_ok!(commands.single(world));
    type_text(&mut app, "/lighthouse");
    assert_eq!(items(&app), ["lantern"]);
    app.world_mut().entity_mut(lantern).insert(Disabled);
    app.update();
    assert!(!open(&app));
    app.world_mut().entity_mut(lantern).remove::<Disabled>();
    app.update();
    assert_eq!(items(&app), ["lantern"]);
    app.world_mut().despawn(lantern);
    app.add_command("beacon", "Other", record_command);
    app.update();
    assert!(!open(&app));
}

#[test]
fn changing_a_description_keeps_the_selected_command() {
    for search in ["/moon", "/", "/ebb"] {
        let (mut app, _) = view_screen(80, 20);
        app.add_command("ebb", "Moon tide in 9 min", record_command)
            .add_command("ebbing", "Moon tide in 4 min", record_command);
        if search == "/ebb" {
            paste(&mut app, search);
        } else {
            type_text(&mut app, search);
        }
        press(&mut app, "down");
        let world = app.world_mut();
        for (name, mut command) in world.query::<(&Name, &mut SlashCommand)>().iter_mut(world) {
            if name.as_str() == "/ebbing" {
                command.help = "Moon tide in 3 min".into();
            }
        }
        app.update();
        assert!(screen_rows(&app).join("\n").contains("Moon tide in 3 min"));
        press(&mut app, "tab");
        assert_eq!(typed_text(&app), "/ebbing ");
    }
}

#[test]
fn losing_a_command_cannot_redirect_tab_or_an_exact_paste() {
    for (text, pasted, key) in [
        ("/lighthouse", false, "tab"),
        ("/house", false, "tab"),
        ("/lantern", false, "enter"),
        ("/lantern", true, "enter"),
    ] {
        let (mut app, _) = command_screen(80, 20);
        let world = app.world_mut();
        let mut commands = world.query_filtered::<Entity, With<SlashCommand>>();
        let lantern = crate::tests::need_ok!(commands.single(world));
        app.add_command("lanterns", "Other", record_command);
        if pasted {
            paste(&mut app, text);
        } else {
            type_text(&mut app, text);
        }
        app.world_mut().despawn(lantern);
        if text == "/house" {
            app.add_command("lantern", "A different plugin", record_command);
        }
        if key == "enter" {
            app.update();
        }
        press(&mut app, key);
        assert_eq!(typed_text(&app), text);
        assert!(app.world().resource::<CommandTrace>().ran.is_empty());
    }
}

#[test]
fn pasted_words_and_absolute_paths_do_not_offer_help() {
    let (mut app, _) = command_screen(80, 20);
    app.add_command("logs", "Read /var/log and //x", record_command);
    for draft in ["/ lighthouse", "//x", "/logs lighthouse"] {
        crate::tests::edit(&mut app, |editor| editor.set(draft));
        app.update();
        assert!(!open(&app), "{draft}");
    }
    crate::tests::edit(&mut app, |editor| {
        editor.set("/lighthouse\nline");
        editor.set_cursor("/lighthouse".len());
    });
    app.update();
    assert!(!open(&app));
    press(&mut app, "ctrl+c");
    paste(&mut app, "/lighthouse");
    assert!(!open(&app));
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/var/log");
    assert!(!open(&app));
    press(&mut app, "enter");
    assert_eq!(app.world().resource::<Delivered>().0, ["/var/log"]);
}

#[test]
fn help_does_not_take_history_keys_or_follow_another_agents_draft() {
    let (mut app, agent) = command_screen(80, 20);
    app.init_resource::<crate::AgentPositions>();
    let other = spawn_root(app.world_mut(), ()).id();
    app.update();
    app.world_mut()
        .resource_mut::<crate::PromptHistory>()
        .seed(["/lighthouse".to_owned()]);
    type_text(&mut app, "/light");
    assert!(open(&app));
    press(&mut app, "ctrl+p");
    assert_eq!(typed_text(&app), "/lighthouse");
    assert!(!open(&app));
    press(&mut app, "ctrl+n");
    assert_eq!(typed_text(&app), "/light");
    app.world_mut().trigger(crate::ShowAgent { entity: other });
    press(&mut app, "tab");
    assert!(typed_text(&app).is_empty());
    app.world_mut().trigger(crate::ShowAgent { entity: agent });
    app.update();
    assert_eq!(typed_text(&app), "/light");
    assert!(app.world().resource::<CommandTrace>().ran.is_empty());
}

#[test]
fn a_help_list_scrolls_on_a_plain_screen_and_escape_only_dismisses_it() {
    let (mut app, agent) = command_screen(32, 18);
    app.insert_resource(crate::Theme::default().without_color());
    for n in 0..10 {
        let name = format!("tide{n}");
        app.add_command(&name, "Look up the local tide at CAFÉ 🌊", record_command);
    }
    app.world_mut().spawn(TurnOf(agent));
    type_text(&mut app, "/café");
    assert_eq!(items(&app).len(), 10);
    press(&mut app, "down down down down down down down down down");
    let screen = screen_rows(&app).join("\n");
    assert!(screen.contains("/tide9  CAFÉ"), "{screen}");
    press(&mut app, "esc");
    assert!(!open(&app));
    assert_eq!(typed_text(&app), "/café");
    assert!(app.world().get::<ActiveTurn>(agent).is_some());
    press(&mut app, "ctrl+c / c a f é down tab");
    assert_eq!(typed_text(&app), "/tide1 ");
    assert!(app.world().resource::<CommandTrace>().ran.is_empty());
}

#[test]
fn help_on_a_narrow_screen_and_no_invisible_tab_on_a_short_one() {
    let (mut app, _) = command_screen(80, 20);
    type_text(&mut app, "/lighthouse");
    let resize = |app: &mut App, height| {
        app.world_mut()
            .resource_mut::<crate::TuiTestScreen>()
            .resize(24, height);
        app.update();
    };
    resize(&mut app, 12);
    let screen = screen_rows(&app).join("\n");
    assert!(screen.contains("Help"), "{screen}");
    assert!(screen.contains("/lantern  lighthouse"), "{screen}");
    resize(&mut app, 3);
    assert!(!screen_rows(&app).join("\n").contains("/lantern"));
    press(&mut app, "tab");
    assert_eq!(typed_text(&app), "/lighthouse");
    press(&mut app, "enter");
    assert_eq!(typed_text(&app), "/lighthouse");
    assert!(app.world().resource::<Delivered>().0.is_empty());
}

#[test]
fn a_completed_argument_does_not_open_the_list_for_the_next_word() {
    let (mut app, _) = view_app();
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {});
    app.add_command("pair", "Two arguments", |_: In<CommandArgs>| {});
    app.world_mut()
        .spawn(CompletionSource::arg("model").candidate("acme/fast", ""));
    app.world_mut()
        .spawn(CompletionSource::arg("pair").at(1).candidate("second", ""));
    type_text(&mut app, "/model acme");
    assert!(open(&app));
    press(&mut app, "tab");
    assert_eq!(typed_text(&app), "/model acme/fast ");
    assert!(!open(&app));
    type_text(&mut app, " ");
    assert!(!open(&app));
    // A completion of another position opens there only.
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/pair ");
    assert!(!open(&app));
    type_text(&mut app, "first ");
    assert!(open(&app));
}

#[test]
fn a_marker_source_completes_a_word_anywhere_and_follows_its_lookup() {
    let (mut app, _) = view_app();
    let issues = app.world_mut().spawn(CompletionSource::marker('#')).id();
    type_text(&mut app, "fixes #14");
    // Nothing matches yet, but a lookup sees what is typed.
    assert!(!open(&app));
    let typed = app.world().resource::<InputContext>().typed();
    assert_eq!(typed, Some((CompletionKind::Marker('#'), "14")));
    // The lookup's answer opens the list without another key.
    let found = CompletionSource::marker('#')
        .candidate("142", "Crash on empty input")
        .candidate("7", "Unrelated");
    app.world_mut().entity_mut(issues).insert(found);
    app.update();
    assert!(open(&app));
    press(&mut app, "tab");
    assert_eq!(typed_text(&app), "fixes #142 ");
    // `/` and `@` stay the view's own.
    app.world_mut()
        .spawn(CompletionSource::marker('@').candidate("nobody", ""));
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/mod");
    let typed = app.world().resource::<InputContext>().typed();
    assert_eq!(typed, Some((CompletionKind::Command, "mod")));
}

#[test]
fn at_completes_the_paths_of_the_project_root() {
    let root = scratch("complete-root");
    std::fs::create_dir_all(root.join("src")).ok();
    std::fs::write(root.join("src").join("only_in_root.rs"), "").ok();
    let (mut app, _) = view_app();
    app.insert_resource(ProjectRoot(root.clone()));
    type_text(&mut app, "@only_in");
    wait_until(&mut app, |app| !items(app).is_empty());
    assert_eq!(items(&app), ["src/only_in_root.rs"]);
    std::fs::remove_dir_all(&root).ok();
}

/// `@` lists the paths of the shown agent's work directory, where its
/// references resolve, not the project root's.
#[test]
fn at_completes_the_paths_of_the_shown_agents_work_dir() {
    let root = scratch("complete-workdir-root");
    let dir = scratch("complete-workdir-dir");
    std::fs::write(root.join("only_in_root.rs"), "").ok();
    std::fs::write(dir.join("only_in_dir.rs"), "").ok();
    let (mut app, agent) = view_app();
    app.insert_resource(ProjectRoot(root.clone()));
    app.world_mut()
        .entity_mut(agent)
        .insert(WorkDir(dir.clone()));
    type_text(&mut app, "@only_in");
    wait_until(&mut app, open);
    assert_eq!(items(&app), ["only_in_dir.rs"]);
    std::fs::remove_dir_all(&root).ok();
    std::fs::remove_dir_all(&dir).ok();
}

fn watched_app(root: &std::path::Path) -> App {
    let (mut app, _) = view_app_with(|app| {
        app.add_plugins(rig_harness::watch::WatchPlugin);
    });
    app.insert_resource(ProjectRoot(root.to_path_buf()));
    app
}

#[test]
fn a_file_made_while_at_is_typed_is_listed_without_waiting() {
    let root = scratch("complete-watch");
    std::fs::create_dir_all(root.join("src")).ok();
    std::fs::write(root.join("src").join("a.rs"), "").ok();
    let mut app = watched_app(&root);
    type_text(&mut app, "@b_new");
    wait_until(&mut app, |app| has_path(app, "src/a.rs"));
    // The watch's first look, and the walk it asks for, settle.
    run_for(&mut app, Duration::from_millis(300));
    assert!(items(&app).is_empty());
    std::fs::write(root.join("src").join("b_new.rs"), "").ok();
    wait_until(&mut app, |app| !items(app).is_empty());
    assert_eq!(items(&app), ["src/b_new.rs"]);
    std::fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
fn while_unreadable(
    name: &str,
    settle: bool,
    during: impl FnOnce(&mut App, &std::path::Path),
    after_unlock: bool,
) {
    use std::os::unix::fs::PermissionsExt as _;

    let root = scratch(name);
    std::fs::write(root.join("a.rs"), "").ok();
    let mut app = watched_app(&root);
    type_text(&mut app, "@a");
    wait_until(&mut app, |app| has_path(app, "a.rs"));
    if settle {
        run_for(&mut app, Duration::from_millis(300));
    }
    let mode = |m| std::fs::set_permissions(&root, std::fs::Permissions::from_mode(m));
    mode(0o000).ok();
    // Whoever may read it anyway (root) sees no failure.
    let locked = std::fs::read_dir(&root).is_err();
    during(&mut app, &root);
    let kept = if after_unlock {
        mode(0o755).ok();
        run_for(&mut app, Duration::from_millis(1500));
        has_path(&app, "a.rs")
    } else {
        let kept = has_path(&app, "a.rs");
        mode(0o755).ok();
        kept
    };
    std::fs::remove_dir_all(&root).ok();
    assert!(kept || !locked);
}

/// A listing of the project that fails for a while keeps the paths `@`
/// lists: they are what the watch last saw, and a listing that works again
/// with nothing changed tells nothing to walk again for.
#[cfg(unix)]
#[test]
fn at_keeps_its_paths_through_a_failed_listing() {
    while_unreadable(
        "complete-outage",
        true,
        |app, _| run_for(app, Duration::from_millis(1500)),
        true,
    );
}

/// A walk of the project that fails, started by a change told just before
/// the project could not be read, keeps the paths `@` lists.
#[cfg(unix)]
#[test]
fn at_keeps_its_paths_through_a_failed_walk() {
    while_unreadable(
        "complete-failed-walk",
        false,
        |app, root| {
            if let Some(watch) = app
                .world()
                .resource::<FileIndex>()
                .0
                .as_ref()
                .map(|s| s.watch)
            {
                notify_changed(app, watch, root.join("a.rs"));
            }
            run_for(app, Duration::from_millis(500));
        },
        false,
    );
}

/// A picked path that a space would cut is put in quoted, so it attaches
/// that file, not one named by its first word; a directory stays open for
/// the path below it, and Enter closes an open quote before it sends.
#[test]
fn a_picked_path_with_a_space_is_quoted() {
    let root = scratch("complete-space");
    std::fs::create_dir_all(root.join("my dir")).ok();
    std::fs::write(root.join("attach notes.txt"), "").ok();
    std::fs::write(root.join("attach"), "").ok();
    std::fs::write(root.join("my dir").join("inner file.txt"), "").ok();
    std::fs::create_dir_all(root.join("~")).ok();
    std::fs::write(root.join("~").join("tilde note.txt"), "").ok();
    if cfg!(unix) {
        std::fs::write(root.join("back\\slash.txt"), "").ok();
        std::fs::write(root.join("loop:notes.txt"), "").ok();
    }
    let (mut app, _) = view_app();
    app.insert_resource(ProjectRoot(root.clone()));
    let pick = |app: &mut App, clear: bool, typed: &str, keys: &str, expected: &str| {
        if clear {
            press(app, "ctrl+c");
        }
        type_text(app, typed);
        wait_until(app, open);
        press(app, keys);
        assert_eq!(typed_text(app), expected);
    };
    pick(
        &mut app,
        false,
        "@att",
        "down tab",
        "@\"attach notes.txt\" ",
    );
    pick(&mut app, true, "@my", "tab", "@\"my dir/");
    pick(&mut app, false, "inn", "tab", "@\"my dir/inner file.txt\" ");
    // A directory named `~` here is not the home directory.
    pick(&mut app, true, "@tilde", "tab", "@\"./~/tilde note.txt\" ");
    // On Unix a `\` is part of a name, not a directory's end, and `HOST:PATH` stays local.
    if cfg!(unix) {
        pick(&mut app, true, "@back", "tab", "@back\\slash.txt ");
        pick(&mut app, true, "@loop:", "tab", "@./loop:notes.txt ");
    }
    press(&mut app, "ctrl+c");
    paste(&mut app, "@\"my dir/inner file.txt");
    wait_until(&mut app, open);
    press(&mut app, "enter");
    assert_eq!(typed_text(&app), "@\"my dir/inner file.txt\" ");
    std::fs::remove_dir_all(&root).ok();
}

/// A dropped image whose path has a space becomes a quoted reference: a
/// quoted drop is taken as it is, an escaped one unescaped, even when a
/// file is named with the backslash too.
#[test]
fn a_dropped_image_with_a_space_is_typed_quoted() {
    let root = scratch("drop-space");
    let image = root.join("shot (1).png");
    std::fs::write(&image, b"\x89PNG\r\n\x1a\n").ok();
    let shown = image.display().to_string();
    let mut drops = vec![(format!("'{shown}'"), shown.clone())];
    if cfg!(unix) {
        let named = root.join("shot\\ (1).png").display().to_string();
        std::fs::write(&named, b"\x89PNG\r\n\x1a\n").ok();
        let root = root.display().to_string().replace(' ', "\\ ");
        let escaped = format!("{root}/shot\\ \\(1\\).png");
        drops.push((escaped, shown.clone()));
        drops.push((format!("'{named}'"), named));
    }
    let (mut app, _) = view_app();
    for (pasted, path) in drops {
        press(&mut app, "ctrl+c");
        type_text(&mut app, "see");
        paste(&mut app, pasted);
        assert_eq!(typed_text(&app), format!("see @\"{path}\" "));
    }
    std::fs::remove_dir_all(&root).ok();
}

/// A dropped `file://` URL is percent-decoded, with or without the host
/// `localhost`, and a drop of several image files, as terminals paste
/// them, types one reference for each.
#[cfg(unix)]
#[test]
fn dropped_image_urls_and_several_images_are_typed_as_references() {
    let root = scratch("drop-several");
    let (spaced, plain) = (root.join("my shot.png"), root.join("a.jpg"));
    std::fs::write(&spaced, b"\x89PNG\r\n\x1a\n").ok();
    std::fs::write(&plain, b"\xff\xd8\xff").ok();
    let (spaced, plain) = (spaced.display(), plain.display());
    let escaped = spaced.to_string().replace(' ', "\\ ");
    let both = format!("@\"{spaced}\" @{plain} ");
    let drops = [
        (
            format!("file://{root}/my%20shot.png", root = root.display()),
            format!("@\"{spaced}\" "),
        ),
        (format!("file://localhost{plain}"), format!("@{plain} ")),
        (format!("'{spaced}' '{plain}'"), both.clone()),
        (format!("{escaped} {plain} "), both.clone()),
        (format!("{spaced}\n{plain}\n"), both.clone()),
        (
            format!("file://{}/my%20shot.png file://{plain}", root.display()),
            both,
        ),
    ];
    let (mut app, _) = view_app();
    for (pasted, typed) in drops {
        press(&mut app, "ctrl+c");
        paste(&mut app, pasted.clone());
        assert_eq!(typed_text(&app), typed, "{pasted:?}");
    }
    std::fs::remove_dir_all(&root).ok();
}

/// A refused command put back in the input opens no list, so Esc goes to
/// the turn; the list opens again once the text changes.
#[test]
fn a_refused_command_put_back_opens_no_list_until_the_text_changes() {
    let (mut app, _) = view_app();
    app.add_command(
        "new",
        "Start a new session",
        |In(args): In<CommandArgs>, mut notices: MessageWriter<Notice>| {
            notices.write(Notice::error(args.agent, "A turn is running."));
        },
    );
    type_text(&mut app, "/new");
    assert!(open(&app));
    press(&mut app, "enter");
    assert_eq!(typed_text(&app), "/new");
    assert!(!open(&app));
    type_text(&mut app, "x");
    press(&mut app, "backspace");
    assert_eq!(typed_text(&app), "/new");
    assert!(open(&app));
}

/// Creates a scratch dir with `files`, sets `ProjectRoot`, and seeds an in-flight walk.
fn seed_walk(
    app: &mut App,
    tag: &str,
    files: &[&str],
    cached: &[&str],
) -> (std::path::PathBuf, Entity, Entity) {
    let root = scratch(tag);
    for f in files {
        assert!(std::fs::write(root.join(f), "").is_ok());
    }
    app.insert_resource(ProjectRoot(root.clone()));
    let watch = app.world_mut().spawn_empty().id();
    let walk = app.world_mut().spawn_empty().id();
    let paths = std::sync::Arc::new(cached.iter().map(|s| (*s).into()).collect());
    let indexed = super::IndexedRoot {
        root: root.clone(),
        watch,
        paths,
        walk: Some(walk),
        fresh: true,
    };
    app.world_mut().resource_mut::<super::FileIndex>().0 = Some(indexed);
    (root, watch, walk)
}

#[test]
fn at_completion_walks_new_root_after_root_switch_mid_walk() {
    let (mut app, agent) = view_app();
    let (root_a, _, stale_walk) = seed_walk(&mut app, "complete-switch-a", &["a.rs"], &[]);
    let root_b = scratch("complete-switch-b");
    assert!(std::fs::write(root_b.join("b.rs"), "").is_ok());
    app.world_mut()
        .entity_mut(agent)
        .insert(WorkDir(root_b.clone()));
    type_text(&mut app, "@b");
    if let Ok(mut e) = app.world_mut().get_entity_mut(stale_walk) {
        let stale = std::sync::Arc::new(vec!["a.rs".into()]);
        e.insert(WalkedPaths(Some(stale)));
    }
    wait_until(&mut app, |app| !items(app).is_empty());
    let found = items(&app);
    assert!(std::fs::remove_dir_all(&root_a).is_ok());
    assert!(std::fs::remove_dir_all(&root_b).is_ok());
    assert_eq!(found, ["b.rs"]);
}

#[test]
fn at_completion_replaces_stale_items_when_work_dir_switches_while_open() {
    let (mut app, agent) = view_app();
    let root_a = scratch("complete-open-switch-a");
    let root_b = scratch("complete-open-switch-b");
    assert!(std::fs::write(root_a.join("a.rs"), "").is_ok());
    assert!(std::fs::write(root_b.join("b.rs"), "").is_ok());
    app.world_mut()
        .entity_mut(agent)
        .insert(WorkDir(root_a.clone()));
    type_text(&mut app, "@");
    wait_until(&mut app, |app| items(app) == ["a.rs"]);
    assert_eq!(items(&app), ["a.rs"]);

    // Switch WorkDir from root_a to root_b with no keypress while `@` is open.
    app.world_mut()
        .entity_mut(agent)
        .insert(WorkDir(root_b.clone()));
    app.update();
    assert!(
        !items(&app).iter().any(|p| p == "a.rs"),
        "stale root A candidates remained: {:?}",
        items(&app)
    );
    wait_until(&mut app, |app| items(app) == ["b.rs"]);
    let found = items(&app);
    assert!(std::fs::remove_dir_all(&root_a).is_ok());
    assert!(std::fs::remove_dir_all(&root_b).is_ok());
    assert_eq!(found, ["b.rs"]);
}

#[test]
fn at_completion_shows_walked_paths_even_when_file_changes_trigger_rewalk() {
    let (mut app, _) = view_app();
    let (root, watch, walk) =
        seed_walk(&mut app, "complete-busy-repo", &["a.rs", "b.rs"], &["a.rs"]);
    type_text(&mut app, "@");
    notify_changed(&mut app, watch, root.join("b.rs"));
    let paths = std::sync::Arc::new(vec!["a.rs".into(), "b.rs".into()]);
    app.world_mut()
        .entity_mut(walk)
        .insert(WalkedPaths(Some(paths)));
    app.update();
    let found = items(&app);
    assert!(std::fs::remove_dir_all(&root).is_ok());
    assert!(found.iter().any(|p| p == "b.rs"), "{found:?}");
}

/// A walk that failed is not started again by each key typed: only a
/// change its watch sees walks again.
#[test]
fn a_failed_walk_is_not_walked_again_for_each_key() {
    let (mut app, _) = view_app();
    let (root, watch, walk) = seed_walk(&mut app, "complete-failed-walk-once", &["a.rs"], &[]);
    type_text(&mut app, "@");
    app.world_mut().entity_mut(walk).insert(WalkedPaths(None));
    app.update();
    let walking = |app: &App| {
        let index = &app.world().resource::<FileIndex>().0;
        index.as_ref().is_some_and(|state| state.walk.is_some())
    };
    assert!(!walking(&app));
    type_text(&mut app, "a.");
    assert!(!walking(&app), "a key walked again after a failed walk");
    notify_changed(&mut app, watch, root.join("a.rs"));
    app.update();
    assert!(walking(&app), "a change did not walk again");
    assert!(std::fs::remove_dir_all(&root).is_ok());
}

/// A list is for the input it was listed for: the same word after another
/// command lists that command's arguments, and a quote opened before a
/// path typed whole makes Enter close it rather than send.
#[test]
fn a_list_is_listed_again_when_the_text_around_its_word_changes() {
    use crate::PromptHistory;
    use crate::tests::edit;

    let (mut app, _) = view_app();
    app.add_command("foo", "One", |_: In<CommandArgs>| {});
    app.add_command("bar", "Another", |_: In<CommandArgs>| {});
    let world = app.world_mut();
    world.spawn(CompletionSource::arg("foo").candidate("xa", ""));
    world.spawn(CompletionSource::arg("bar").candidate("xb", ""));
    type_text(&mut app, "/foo x");
    assert_eq!(items(&app), ["xa"]);
    edit(&mut app, |input| input.set("/bar x"));
    app.update();
    assert_eq!(items(&app), ["xb"]);

    edit(&mut app, |input| input.clear());
    app.update();
    let (root, ..) = seed_walk(&mut app, "complete-quote-opened", &["file"], &["file"]);
    type_text(&mut app, "@file");
    assert_eq!(items(&app), ["file"]);
    edit(&mut app, |input| input.set("@\"file"));
    app.update();
    press(&mut app, "enter");
    assert_eq!(typed_text(&app), "@file ");
    let sent = &app.world().resource::<PromptHistory>().entries;
    assert!(!sent.iter().any(|sent| sent.contains("file")), "{sent:?}");
    assert!(std::fs::remove_dir_all(&root).is_ok());
}

/// After a walk failed, which leaves no list open, an `@` path still typed
/// walks another root as soon as the root changes, with no key typed.
#[test]
fn another_root_is_walked_after_a_failed_walk_left_no_list() {
    let (mut app, agent) = view_app();
    let (root, _, walk) = seed_walk(&mut app, "complete-failed-root-a", &["a.rs"], &[]);
    type_text(&mut app, "@");
    app.world_mut().entity_mut(walk).insert(WalkedPaths(None));
    app.update();
    assert!(!open(&app));
    let other = scratch("complete-failed-root-b");
    let moved = WorkDir(other.clone());
    app.world_mut().entity_mut(agent).insert(moved);
    app.update();
    let index = &app.world().resource::<FileIndex>().0;
    let walking = index.as_ref().filter(|state| state.walk.is_some());
    assert_eq!(walking.map(|state| state.root.clone()), Some(other.clone()));
    assert!(std::fs::remove_dir_all(&root).is_ok());
    assert!(std::fs::remove_dir_all(&other).is_ok());
}

/// A walk that fails after its watch saw a change is walked again at once,
/// not at the next key.
#[test]
fn a_failed_walk_a_change_overtook_is_walked_again() {
    let (mut app, _) = view_app();
    let (root, watch, walk) = seed_walk(&mut app, "complete-failed-stale", &["a.rs"], &[]);
    type_text(&mut app, "@");
    notify_changed(&mut app, watch, root.join("a.rs"));
    app.update();
    app.world_mut().entity_mut(walk).insert(WalkedPaths(None));
    app.update();
    let index = &app.world().resource::<FileIndex>().0;
    let again = index.as_ref().and_then(|state| state.walk);
    assert!(again.is_some_and(|again| again != walk), "{again:?}");
    assert!(std::fs::remove_dir_all(&root).is_ok());
}

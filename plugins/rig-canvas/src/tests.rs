//! Invariant and contract tests for `rig-canvas`.

#![allow(clippy::panic)]

use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyCode as BevyKeyCode, KeyboardInput};
use bevy::prelude::*;
use bevy_ratatui::windowed::GridSize;
use ratatui::layout::Rect;
use rig_tui::TuiFrame;
use rig_tui::crossterm::event::{Event as TermEvent, KeyCode as TermKeyCode, KeyModifiers};

use crate::input::translate_key_event;
use crate::markdown::{ImageRoots, MdBlock, MdInline, parse_markdown, reconcile_blocks};
use crate::screen::{CanvasFitted, CanvasMode, cell_rect_to_logical_px, compute_native_placement};
use crate::selection::{CanvasSelection, Select, SelectionKey};

#[test]
fn cell_mapping_centers_grid_and_shares_rounded_edges() {
    let grid = GridSize::new(100, 40);
    let cell = Vec2::new(8.5, 17.5);
    let texture = Vec2::new(850.0, 700.0);
    let viewport = Vec2::new(900.0, 760.0); // margins: (25.0, 30.0)

    let top_pane = cell_rect_to_logical_px(Rect::new(0, 0, 100, 37), grid, texture, cell, viewport);
    let bottom_bar =
        cell_rect_to_logical_px(Rect::new(0, 37, 100, 3), grid, texture, cell, viewport);
    let (Some(top), Some(bottom)) = (top_pane, bottom_bar) else {
        panic!("expected valid logical rects");
    };

    assert_eq!(top.left, 25.0);
    assert_eq!(top.top, 30.0);
    // Shared horizontal seam rounds identically with zero 1px gap or overlap.
    assert_eq!(top.top + top.height, bottom.top);
    assert_eq!(top.width, bottom.width);
    assert!(top.contains(Vec2::new(top.left + 1.0, top.top + 1.0)));
    assert!(!top.contains(Vec2::new(bottom.left + 1.0, bottom.top + 1.0)));

    // Empty or invalid inputs yield None.
    assert_eq!(
        cell_rect_to_logical_px(Rect::ZERO, grid, texture, cell, viewport),
        None
    );
    assert_eq!(
        cell_rect_to_logical_px(Rect::new(0, 0, 10, 10), grid, texture, Vec2::ZERO, viewport),
        None
    );
}

#[test]
fn native_placement_defers_when_overlay_intersects_or_grid_stale() {
    let mut world = World::new();
    let pane = world.spawn_empty().id();
    let grid = GridSize::new(80, 24);
    let fitted = CanvasFitted {
        fitted: true,
        grid: Some(grid),
    };
    let frame_clear = TuiFrame {
        screen: Rect::new(0, 0, 80, 24),
        areas: vec![(pane, Rect::new(0, 0, 80, 21))],
        overlays: vec![],
    };

    // Terminal mode always hides native overlay.
    let (rect, deferred) = compute_native_placement(
        CanvasMode::Terminal,
        &frame_clear,
        pane,
        fitted,
        None,
        Vec2::new(800.0, 600.0),
    );
    assert_eq!(rect, None);
    assert!(!deferred);

    // Without measured TerminalGeometry (startup/unfitted), hides cleanly.
    let (rect, deferred) = compute_native_placement(
        CanvasMode::Native,
        &frame_clear,
        pane,
        fitted,
        None,
        Vec2::new(800.0, 600.0),
    );
    assert_eq!(rect, None);
    assert!(!deferred);

    // Overlay intersecting main_pane is detected by TuiFrame::covered.
    let frame_covered = TuiFrame {
        screen: Rect::new(0, 0, 80, 24),
        areas: vec![(pane, Rect::new(0, 0, 80, 21))],
        overlays: vec![Rect::new(10, 5, 40, 10)],
    };
    assert!(frame_covered.covered(Rect::new(0, 0, 80, 21)));
    assert!(!frame_clear.covered(Rect::new(0, 0, 80, 21)));
}

#[test]
fn streaming_markdown_converges_to_whole_parse_and_reconciles_retroactive_changes() {
    let roots = ImageRoots::default();
    let doc = "# Heading\n\n\
        See [the docs][ref] for details.\n\n\
        ```rust\n\
        fn add(a: i32, b: i32) -> i32 { a + b }\n\
        ```\n\n\
        | Col A | Col B |\n\
        | ----- | ----- |\n\
        | 1     | 2     |\n\n\
        - [x] done\n\
        - [ ] next\n\n\
        [ref]: https://example.com/spec\n";

    let whole = parse_markdown(doc, &roots);

    // Stream incrementally in small UTF-8 chunks and verify monotonic reconciliation
    // plus exact convergence to the whole parse.
    let mut prev: Vec<MdBlock> = Vec::new();
    let mut prefix = String::new();
    for ch in doc.chars() {
        prefix.push(ch);
        if prefix.len().is_multiple_of(7) || prefix.len() == doc.len() {
            let next = parse_markdown(&prefix, &roots);
            let diff = reconcile_blocks(&prev, &next);
            assert!(diff.unchanged_prefix <= prev.len());
            assert!(diff.unchanged_prefix <= next.len());
            assert_eq!(
                prev.get(..diff.unchanged_prefix),
                next.get(..diff.unchanged_prefix)
            );
            prev = next;
        }
    }
    assert_eq!(prev, whole);

    // Verify retroactive change: adding `[ref]: ...` at the end mutates block 1
    // (the paragraph containing `[the docs][ref]`), so `reconcile_blocks` keeps
    // block 0 (Heading) and invalidates from block 1 onward!
    let without_ref = doc
        .strip_suffix("[ref]: https://example.com/spec\n")
        .unwrap_or(doc);
    let before = parse_markdown(without_ref, &roots);
    let diff = reconcile_blocks(&before, &whole);
    assert_eq!(diff.unchanged_prefix, 1);
    assert!(diff.remove_tail > 0);
}

#[test]
fn image_vetting_allows_only_local_images_inside_roots_and_blocks_remote_urls() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("tempdir");
    };
    let Ok(outside) = tempfile::tempdir() else {
        panic!("outside tempdir");
    };
    let allowed_img = dir.path().join("shot.png");
    let non_img = dir.path().join("notes.txt");
    let outside_img = outside.path().join("secret.png");
    assert!(std::fs::write(&allowed_img, b"fake").is_ok());
    assert!(std::fs::write(&non_img, b"text").is_ok());
    assert!(std::fs::write(&outside_img, b"secret").is_ok());

    let roots = ImageRoots::new([dir.path().to_path_buf()]);

    // Allowed relative, absolute, and localhost file:// URL.
    assert!(roots.vet_path("shot.png").is_some());
    assert!(roots.vet_path(&allowed_img.to_string_lossy()).is_some());
    assert!(
        roots
            .vet_path(&format!("file://{}", allowed_img.to_string_lossy()))
            .is_some()
    );

    // Rejected: remote URLs, data URIs, non-image extensions, outside roots, traversal.
    assert_eq!(roots.vet_path("https://evil.example/a.png"), None);
    assert_eq!(roots.vet_path("http://127.0.0.1/a.png"), None);
    assert_eq!(roots.vet_path("data:image/png;base64,AAAA"), None);
    assert_eq!(roots.vet_path("notes.txt"), None);
    assert_eq!(roots.vet_path(&outside_img.to_string_lossy()), None);
    assert_eq!(roots.vet_path("../secret.png"), None);

    // Markdown parser emits `MdBlock::Image` only for vetted local image,
    // and degrades remote images to a safe non-fetching link span.
    let md = "Before ![local](shot.png) and ![remote](https://example.com/x.png)";
    let blocks = parse_markdown(md, &roots);
    assert!(
        blocks
            .iter()
            .any(|b| matches!(b, MdBlock::Image { alt, .. } if alt == "local"))
    );
    assert!(blocks.iter().any(|b| matches!(
        b,
        MdBlock::Paragraph { inlines }
            if inlines.iter().any(|i| matches!(
                i,
                MdInline::Link { dest, .. } if dest == "https://example.com/x.png"
            ))
    )));
}

#[test]
fn mapped_text_is_not_a_physical_control_chord() {
    use bevy::input::mouse::{MouseButtonInput, MouseWheel};
    use bevy::window::{FileDragAndDrop, Ime, RequestRedraw, WindowFocused};
    use rig_tui::{KeyInput, PendingInput};
    let mut app = App::new();
    app.init_resource::<ButtonInput<BevyKeyCode>>()
        .insert_resource(bevy_ratatui::MouseCell(None))
        .init_resource::<crate::screen::NativePanePlacement>()
        .init_resource::<crate::input::CanvasInputState>()
        .init_resource::<CanvasMode>()
        .init_resource::<PendingInput>()
        .add_message::<KeyboardInput>()
        .add_message::<Ime>()
        .add_message::<MouseButtonInput>()
        .add_message::<MouseWheel>()
        .add_message::<WindowFocused>()
        .add_message::<FileDragAndDrop>()
        .add_message::<rig_tui::RequestRedraw>()
        .add_message::<RequestRedraw>()
        .add_systems(Update, crate::input::translate_window_input);
    let key = |logical_key, key_code, state| KeyboardInput {
        key_code,
        logical_key,
        state,
        text: None,
        repeat: false,
        window: Entity::PLACEHOLDER,
    };
    let world = app.world_mut();
    world
        .resource_mut::<ButtonInput<BevyKeyCode>>()
        .press(BevyKeyCode::ControlLeft);
    world.write_message(key(
        Key::Character("r".into()),
        BevyKeyCode::ControlLeft,
        ButtonState::Pressed,
    ));
    app.update();
    let events = &app.world().resource::<PendingInput>().0;
    assert!(
        matches!(events.last(), Some(KeyInput::Event(TermEvent::Key(k))) if k.modifiers.is_empty() && k.code == TermKeyCode::Char('r'))
    );
    // Within one frame a genuine Ctrl chord must retain the modifier even
    // when Ctrl has already been released by the end of the frame.
    let world = app.world_mut();
    world
        .resource_mut::<ButtonInput<BevyKeyCode>>()
        .release(BevyKeyCode::ControlLeft);
    world.resource_mut::<PendingInput>().0.clear();
    world.write_message(key(
        Key::Control,
        BevyKeyCode::ControlLeft,
        ButtonState::Pressed,
    ));
    world.write_message(key(
        Key::Character("o".into()),
        BevyKeyCode::KeyO,
        ButtonState::Pressed,
    ));
    world.write_message(key(
        Key::Control,
        BevyKeyCode::ControlLeft,
        ButtonState::Released,
    ));
    app.update();
    let events = &app.world().resource::<PendingInput>().0;
    assert!(events.iter().any(|event| matches!(event, KeyInput::Event(TermEvent::Key(k)) if k.modifiers == KeyModifiers::CONTROL && k.code == TermKeyCode::Char('o'))));
}

#[test]
fn key_translation_handles_unicode_chords_and_suppresses_double_insert_during_ime() {
    let key = |logical: Key, key_code: BevyKeyCode| KeyboardInput {
        key_code,
        logical_key: logical,
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window: Entity::PLACEHOLDER,
    };

    // Plain Unicode character strips SHIFT.
    let ev = translate_key_event(
        &key(Key::Character("É".into()), BevyKeyCode::KeyE),
        KeyModifiers::SHIFT,
        false,
    );
    assert!(matches!(
        ev,
        Some(TermEvent::Key(k)) if k.code == TermKeyCode::Char('É') && k.modifiers == KeyModifiers::NONE
    ));

    // Multi-codepoint emoji becomes Paste.
    let ev = translate_key_event(
        &key(
            Key::Character("🦊✨".into()),
            BevyKeyCode::Unidentified(bevy::input::keyboard::NativeKeyCode::Unidentified),
        ),
        KeyModifiers::NONE,
        false,
    );
    assert_eq!(ev, Some(TermEvent::Paste("🦊✨".to_owned())));

    // During IME composition, character key events are suppressed so Ime::Commit owns text.
    let ev = translate_key_event(
        &key(Key::Character("a".into()), BevyKeyCode::KeyA),
        KeyModifiers::NONE,
        true,
    );
    assert_eq!(ev, None);

    // Ctrl+C normalizes cleanly.
    let ev = translate_key_event(
        &key(Key::Character("c".into()), BevyKeyCode::KeyC),
        KeyModifiers::CONTROL,
        false,
    );
    assert!(matches!(
        ev,
        Some(TermEvent::Key(k)) if k.code == TermKeyCode::Char('c') && k.modifiers == KeyModifiers::CONTROL
    ));

    // Shift+Enter preserves SHIFT for multiline draft input.
    let ev = translate_key_event(
        &key(Key::Enter, BevyKeyCode::Enter),
        KeyModifiers::SHIFT,
        false,
    );
    assert!(matches!(
        ev,
        Some(TermEvent::Key(k)) if k.code == TermKeyCode::Enter && k.modifiers == KeyModifiers::SHIFT
    ));
}

#[test]
fn selection_observer_updates_shared_key_and_hint() {
    let mut app = App::new();
    app.init_resource::<CanvasSelection>()
        .init_resource::<rig_harness::prelude::ShownAgent>()
        .add_observer(crate::selection::apply_select);

    let key = SelectionKey::DesktopAction {
        desktop_gen: 2,
        seq: 7,
        call_id: Some("call_42".to_owned()),
    };
    app.world_mut()
        .trigger(Select::with_hint(key.clone(), "Clicked desktop shot"));

    let sel = app.world().resource::<CanvasSelection>();
    assert_eq!(sel.current, Some(key));
    assert_eq!(sel.hint.as_deref(), Some("Clicked desktop shot"));
}

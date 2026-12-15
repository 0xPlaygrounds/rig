use super::*;
use ratatui::style::Style;

#[test]
fn streak_requires_proximity_and_time_and_clamps_at_four() {
    let now = Instant::now();
    let from = Position::new(5, 2);
    let beside = Position::new(6, 2);
    let surface = Some((SurfaceId::Screen, Rect::new(0, 0, 8, 4)));
    let first = ClickStreak::press(None, from, surface, now);
    let second = ClickStreak::press(Some(first), beside, surface, now + MULTI_CLICK_WINDOW);
    let third = ClickStreak::press(Some(second), from, surface, now + MULTI_CLICK_WINDOW);
    assert_eq!(
        [first.unit(), second.unit(), third.unit()],
        [SelectUnit::Char, SelectUnit::WordOrLink, SelectUnit::Line]
    );
    let four = ClickStreak::press(Some(third), from, surface, now + MULTI_CLICK_WINDOW);
    assert_eq!(four.unit(), SelectUnit::Block);
    assert_eq!(
        ClickStreak::press(Some(four), from, surface, four.when),
        four
    );
    for (at, when) in [
        (from, now + MULTI_CLICK_WINDOW + Duration::from_millis(1)),
        (Position::new(7, 2), now),
        (Position::new(5, 3), now),
    ] {
        assert_eq!(
            ClickStreak::press(Some(first), at, surface, when).unit(),
            SelectUnit::Char
        );
    }
}

#[test]
fn tokens_respect_precedence_and_trim_delimiters() {
    for (text, hit, want) in [
        ("a word b", "or", "word"),
        ("---foo_bar---", "bar", "foo_bar"),
        ("foo-bar", "-", "foo-bar"),
        ("\"src/foo.rs:42:3\",", "42", "src/foo.rs:42:3"),
        ("src/foo.rs:42:", "42", "src/foo.rs:42"),
        ("'../foo'", "foo", "../foo"),
        ("[./bar]", "bar", "./bar"),
        ("<~/notes/a.md>", "notes", "~/notes/a.md"),
        ("/home/gsc/foo!", "home", "/home/gsc/foo"),
        (
            "label (https://en.wikipedia.org/wiki/Rust_(programming_language)).",
            "Rust_",
            "https://en.wikipedia.org/wiki/Rust_(programming_language)",
        ),
        ("http://[::1]/page?!", "page", "http://[::1]/page"),
        ("file:///foo/bar〉", "foo", "file:///foo/bar"),
        (" (!!!) ", "!", "(!!!)"),
        ("界面", "面", "界面"),
        ("👩‍💻 x", "👩", "👩‍💻"),
    ] {
        let token = text
            .find(hit)
            .and_then(|at| token_at(text, at))
            .and_then(|bytes| text.get(bytes));
        assert_eq!(token, Some(want), "{text}");
    }
    assert_eq!(token_at("界 面", 1), Some(0..3));
    assert_eq!(token_at("界 面", 3), None);
    assert_eq!(token_at("界 面", usize::MAX), None);
    assert_eq!(token_at("", 0), None);
    assert_eq!(token_at("https://example.test!", 20), Some(20..21));
}

#[test]
fn a_drag_clamps_to_the_surface_and_never_marks_an_overlay() {
    let mut buf = Buffer::empty(Rect::new(0, 2, 10, 2));
    buf.set_string(0, 2, "abc", Style::default());
    buf.set_string(0, 3, "def", Style::default());
    buf.set_string(5, 2, "other", Style::default());
    let area = Rect::new(0, 2, 5, 2);
    let surfaces = Surfaces(vec![
        (SurfaceId::Screen, buf.area),
        (SurfaceId::Overlay(0), area),
    ]);
    let drag = Gesture {
        from: Position::new(0, 2),
        to: Position::new(20, 10),
        unit: SelectUnit::Char,
    };
    let result = drag.resolve(&buf, &surfaces, None);
    assert_eq!(result.as_ref().map(|r| r.text.as_str()), Some("abc\ndef"));
    assert!(
        Gesture {
            from: Position::new(0, 6),
            ..drag
        }
        .resolve(&buf, &surfaces, None)
        .is_none()
    );
    let covered = Rect::new(1, 2, 2, 1);
    let layers = Surfaces(vec![
        (SurfaceId::Screen, buf.area),
        (SurfaceId::Overlay(0), area),
        (SurfaceId::Overlay(2), covered),
    ]);
    buf.set_string(1, 2, "xy", Style::default());
    if let Some(result) = result {
        result.mark(&mut buf, &layers, None);
    }
    let marked = |x| {
        buf.cell((x, 2))
            .is_some_and(|cell| cell.modifier.contains(Modifier::REVERSED))
    };
    assert!(marked(0) && !marked(1) && !marked(2) && !marked(5));
    let hit = Gesture {
        from: Position::new(1, 2),
        to: Position::new(1, 2),
        unit: SelectUnit::Line,
    };
    assert_eq!(
        hit.resolve(&buf, &layers, None).map(|r| r.text),
        Some("xy".to_owned())
    );
}

#[test]
fn a_character_drag_reaches_visible_and_covered_heads_on_the_anchor_surface() {
    use crate::transcript::Part;
    use bevy_ecs::prelude::World;
    use ratatui::text::Line;
    use ratatui::widgets::Widget;

    let area = Rect::new(0, 0, 8, 2);
    let mut buf = Buffer::empty(area);
    let mut world = World::new();
    let mut transcript = crate::transcript::Transcript::default();
    transcript.commit(vec![Part::rows(
        vec![Line::from("first").into(), Line::from("second").into()],
        vec![],
        8,
    )]);
    let pane = PaneState {
        transcript,
        area,
        on_screen: 0..2,
        ..PaneState::default()
    };
    let rows = pane.transcript.rows_in(0..2);
    for ((row, _), area) in rows.zip(area.rows()) {
        row.clone().render(area, &mut buf);
    }
    let popup = Rect::new(3, 1, 3, 1);
    buf.set_string(3, 1, "POP", Style::default());
    let layers = Surfaces(vec![
        (SurfaceId::Panel(world.spawn_empty().id()), area),
        (SurfaceId::Overlay(2), popup),
    ]);
    let copied = [Some(&pane), None].map(|pane| {
        [2, 4].map(|x| {
            Gesture {
                from: Position::new(1, 0),
                to: Position::new(x, 1),
                unit: SelectUnit::Char,
            }
            .resolve(&buf, &layers, pane)
            .map(|result| result.text)
        })
    });
    assert_eq!(
        copied,
        [["irst\nsec"; 2]; 2].map(|row| row.map(|text| Some(text.to_owned())))
    );
}

#[test]
fn a_logical_line_clips_a_wide_glyph_at_an_overlay_and_rejects_a_repainted_hit_row() {
    use crate::transcript::Part;
    use bevy_ecs::prelude::World;
    use ratatui::text::Line;
    use ratatui::widgets::Widget;

    let area = Rect::new(0, 0, 8, 2);
    let mut buf = Buffer::empty(area);
    let mut world = World::new();
    let pane_id = world.spawn_empty().id();
    let mut transcript = crate::transcript::Transcript::default();
    transcript.commit(vec![Part::rows(
        vec![Line::from("alpha 界a beta").into()],
        vec![],
        8,
    )]);
    let pane = PaneState {
        transcript,
        area,
        on_screen: 0..2,
        ..PaneState::default()
    };
    let rows = pane.transcript.rows_in(pane.on_screen.clone());
    for ((row, _), area) in rows.zip(area.rows()) {
        row.clone().render(area, &mut buf);
    }
    // The overlay replaces only the second cell of 界; neither cell may be selected.
    let popup = Rect::new(1, 1, 1, 1);
    buf.set_string(1, 1, "p", Style::default());
    let layers = Surfaces(vec![
        (SurfaceId::Panel(pane_id), area),
        (SurfaceId::Overlay(2), popup),
    ]);
    let at = Position::new(1, 0);
    let pick = Gesture {
        from: at,
        to: at,
        unit: SelectUnit::Line,
    };
    let selected = pick.resolve(&buf, &layers, Some(&pane));
    assert_eq!(
        selected.as_ref().map(|span| span.text.as_str()),
        Some("alpha   a beta")
    );
    if let Some(selected) = selected {
        selected.mark(&mut buf, &layers, Some(&pane));
    }
    let marked = |x, y| {
        buf.cell((x, y))
            .is_some_and(|cell| cell.modifier.contains(Modifier::REVERSED))
    };
    assert!(marked(1, 0) && marked(2, 1));
    assert!(!marked(0, 1) && !marked(1, 1));

    // A custom paint in padding vetoes transcript interpretation of the whole clicked row.
    buf.set_string(7, 0, "!", Style::default());
    let selected = pick.resolve(&buf, &layers, Some(&pane));
    assert_eq!(
        selected.as_ref().map(|span| span.text.as_str()),
        Some("alpha  !")
    );
}

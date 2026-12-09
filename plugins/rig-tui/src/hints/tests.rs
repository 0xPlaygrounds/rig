use bevy_app::prelude::*;
use rig_ecs::agent::TurnOf;
use rig_harness::prelude::*;
use unicode_width::UnicodeWidthStr;

use super::{Key, SHORTCUTS, fit_keys, shortcuts};
use crate::tests::{Delivered, press, type_text, typed, view_app_with};
use crate::{KeyFocus, Placement, PromptHistory, TuiPanel, TuiPlugins, TuiTestScreen};

/// The input's three rows on the screen, from the top: its keys, its text
/// and its status line.
fn input(app: &App) -> Vec<String> {
    let rows = app.world().resource::<TuiTestScreen>().rows();
    rows.get(rows.len().saturating_sub(3)..)
        .map(<[String]>::to_vec)
        .unwrap_or_default()
}

/// The row above the input's text.
fn key_row(app: &App) -> String {
    input(app).first().cloned().unwrap_or_default()
}

/// The view, with the key hints when `hints`, on a 100 by 24 screen,
/// drawn once.
fn screen(hints: bool) -> (App, Entity) {
    let (mut app, agent) = view_app_with(|app| {
        if hints {
            app.add_plugins(TuiPlugins);
        }
    });
    app.insert_resource(TuiTestScreen::new(100, 24));
    app.update();
    (app, agent)
}

#[test]
fn without_key_hints_the_input_keeps_its_band_and_the_keys_that_lead_out() {
    let (mut app, agent) = screen(false);
    // The band keeps its rows, with nothing over an empty input, idle or
    // with a turn running.
    assert_eq!(input(&app).len(), 3);
    assert_eq!(key_row(&app).trim(), "", "{:?}", input(&app));
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    app.update();
    assert_eq!(key_row(&app).trim(), "", "{:?}", input(&app));
    app.world_mut().despawn(turn);
    app.update();
    // Typing and Enter still send.
    type_text(&mut app, "hello");
    press(&mut app, "enter");
    assert_eq!(app.world().resource::<Delivered>().0, ["hello"]);
    press(&mut app, "ctrl+c");
    // An earlier prompt still says how to get back to the draft.
    app.world_mut().resource_mut::<PromptHistory>().entries = vec!["older".into()];
    type_text(&mut app, "my draft");
    press(&mut app, "ctrl+a up");
    assert_eq!(typed(&app), "older");
    assert!(
        key_row(&app).contains("↓ to return to your draft"),
        "{:?}",
        input(&app)
    );
    press(&mut app, "down");
    assert_eq!(typed(&app), "my draft");
    press(&mut app, "ctrl+c");
    // A question answered in the input still says its keys over an empty
    // answer, and is answered.
    let ask = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((ask, ForAgent(agent))).id();
    app.update();
    press(&mut app, "ctrl+c");
    assert!(
        key_row(&app).contains("enter to answer") && key_row(&app).contains("esc to dismiss"),
        "{:?}",
        input(&app)
    );
    type_text(&mut app, "Fix it");
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
    // A panel with the keys still says how to give them back.
    let panel = TuiPanel::new(Placement::Top(ratatui::layout::Constraint::Length(3)));
    let panel = app.world_mut().spawn(panel).id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    app.update();
    assert!(
        key_row(&app).contains("esc to return to the input"),
        "{:?}",
        input(&app)
    );
}

/// The whole screen as text.
fn text(app: &App) -> String {
    app.world().resource::<TuiTestScreen>().rows().join("\n")
}

#[test]
fn the_hint_follows_the_input_and_the_turn() {
    let (mut app, agent) = screen(true);
    assert_eq!(key_row(&app).trim(), "", "{:?}", input(&app));
    assert!(text(&app).contains("? for shortcuts"), "{}", text(&app));
    // It goes while something is typed, and comes back.
    type_text(&mut app, "hello");
    assert!(!text(&app).contains("? for shortcuts"), "{}", text(&app));
    press(&mut app, "ctrl+c");
    assert!(text(&app).contains("? for shortcuts"), "{}", text(&app));
    // A running turn's shows whatever is typed, as Esc works then too.
    app.world_mut().spawn(TurnOf(agent));
    app.update();
    assert!(text(&app).contains("esc to interrupt"), "{}", text(&app));
    type_text(&mut app, "hello");
    assert!(text(&app).contains("esc to interrupt"), "{}", text(&app));
}

#[test]
fn a_question_mark_on_an_empty_input_shows_the_shortcuts_until_the_next_key() {
    let (mut app, _) = screen(true);
    let shown = |app: &App| text(app).contains("earlier prompts");
    for close in ["?", "esc"] {
        press(&mut app, "?");
        assert!(shown(&app) && typed(&app).is_empty(), "{}", text(&app));
        press(&mut app, close);
        assert!(!shown(&app) && typed(&app).is_empty(), "{}", text(&app));
    }
    // Another key hides them and is typed.
    press(&mut app, "?");
    type_text(&mut app, "why");
    assert!(!shown(&app), "{}", text(&app));
    // After other text it is a character.
    type_text(&mut app, "?");
    assert_eq!(typed(&app), "why?");
    assert!(!shown(&app), "{}", text(&app));
}

#[test]
fn without_key_hints_a_question_mark_is_typed() {
    let (mut app, _) = screen(false);
    type_text(&mut app, "?");
    assert_eq!(typed(&app), "?");
}

#[test]
fn a_binding_of_the_question_mark_keeps_it() {
    use crate::{InputAction, KeyBinding, Keys};

    let (mut app, _) = screen(true);
    let Ok(keys) = "?".parse::<Keys>() else {
        return;
    };
    app.world_mut()
        .spawn((KeyBinding::new(keys, "New line"), InputAction::NewLine));
    press(&mut app, "?");
    assert_eq!(typed(&app), "\n");
}

#[test]
fn while_a_turn_runs_open_shortcuts_say_esc_to_close_and_esc_only_hides_them() {
    let (mut app, agent) = screen(true);
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    app.update();
    assert!(text(&app).contains("esc to interrupt"), "{}", text(&app));
    press(&mut app, "?");
    assert!(text(&app).contains("earlier prompts"), "{}", text(&app));
    assert!(text(&app).contains("esc to close"), "{}", text(&app));
    assert!(!text(&app).contains("esc to interrupt"), "{}", text(&app));
    press(&mut app, "esc");
    assert!(!text(&app).contains("earlier prompts"), "{}", text(&app));
    assert!(text(&app).contains("esc to interrupt"), "{}", text(&app));
    assert!(app.world().get_entity(turn).is_ok());
}

#[test]
fn on_a_short_narrow_screen_a_question_mark_still_shows_the_shortcuts() {
    let (mut app, _) = view_app_with(|app| {
        app.add_plugins(TuiPlugins);
    });
    app.insert_resource(TuiTestScreen::new(45, 12));
    app.update();
    press(&mut app, "?");
    let screen = text(&app);
    assert!(typed(&app).is_empty(), "{screen}");
    for (_, what) in SHORTCUTS {
        assert!(screen.contains(what), "{what}:\n{screen}");
    }
}

#[test]
fn without_room_below_the_input_a_question_mark_is_not_swallowed() {
    let (mut app, _) = view_app_with(|app| {
        app.add_plugins(TuiPlugins);
    });
    app.insert_resource(TuiTestScreen::new(45, 6));
    app.update();
    press(&mut app, "?");
    assert_eq!(typed(&app), "?");
}

#[test]
fn the_shortcuts_fit_the_width_and_all_show() {
    for (width, rows) in [(78, 4), (60, 6), (45, SHORTCUTS.len())] {
        let lines = shortcuts(width, usize::MAX);
        assert_eq!(lines.len(), rows, "{width}");
        let all = lines.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert!(
            all.iter().all(|line| line.width() <= usize::from(width)),
            "{all:#?}"
        );
        let all = all.join("\n");
        for (_, what) in SHORTCUTS {
            assert!(all.contains(what), "{what} at {width}: {all}");
        }
    }
    // Compact layout fits all shortcuts within six rows at 43 columns.
    let compact = shortcuts(43, 6);
    assert!(compact.len() <= 6, "{compact:#?}");
    let all = compact.iter().map(ToString::to_string).collect::<Vec<_>>();
    assert!(all.iter().all(|line| line.width() <= 43), "{all:#?}");
    let joined = all.join("\n");
    for (_, what) in SHORTCUTS {
        assert!(joined.contains(what), "{what} in compact: {joined}");
    }
    // Fewer rows cap with an ellipsis and stay within width.
    let capped = shortcuts(43, 3);
    assert_eq!(capped.len(), 3, "{capped:#?}");
    let capped: Vec<_> = capped.iter().map(ToString::to_string).collect();
    assert!(capped.iter().all(|line| line.width() <= 43), "{capped:#?}");
    assert!(
        capped.last().is_some_and(|line| line.ends_with('…')),
        "{capped:#?}"
    );
}

#[test]
fn a_narrow_key_row_keeps_what_matters_most_and_says_it_dropped_some() {
    let keys: &[Key] = &[
        ("enter to answer", 3),
        ("ctrl+j for a new line", 1),
        ("esc to dismiss", 4),
        ("tab to toggle", 2),
    ];
    let all = fit_keys(keys, 500);
    let names: Vec<&str> = keys.iter().map(|(name, _)| *name).collect();
    assert_eq!(all, format!(" {} ", names.join(" · ")));
    let most = keys.iter().map(|(_, keep)| *keep).max().unwrap_or_default();
    let top = keys.iter().find(|(_, keep)| *keep == most);
    let top = top.map_or("", |(name, _)| *name);
    for width in format!(" {top} · … ").width()..all.width() {
        let row = fit_keys(keys, width);
        assert!(row.width() <= width, "{row}");
        assert!(row.trim_end().ends_with('…'), "{row}");
        // Nothing dropped matters more than something kept, and what is
        // kept keeps its order.
        let kept: Vec<&str> = row
            .trim()
            .split(" · ")
            .filter(|item| *item != "…")
            .collect();
        let rank = |item: &&str| {
            keys.iter()
                .find(|(name, _)| name == item)
                .map(|(_, keep)| *keep)
        };
        let lowest = kept.iter().filter_map(rank).min().unwrap_or_default();
        for (name, keep) in keys {
            assert!(
                *keep < lowest || kept.contains(name),
                "{name} at {width}: {row}"
            );
        }
        let order: Vec<&str> = names
            .iter()
            .copied()
            .filter(|name| kept.contains(name))
            .collect();
        assert_eq!(kept, order, "{width}");
    }
}

#[test]
fn without_the_terminal_view_it_adds_nothing() {
    let mut app = App::new();
    app.add_plugins(super::KeyHintsPlugin);
    app.finish();
    app.update();
    assert!(app.world().get_resource::<crate::AppStatus>().is_none());
}

/// Added before the view it still shows the hint.
#[test]
fn added_before_the_view_it_shows_the_hint() {
    let (mut app, _) = view_app_with(|app| {
        app.add_plugins((super::KeyHintsPlugin, TuiPlugins));
    });
    app.insert_resource(TuiTestScreen::new(100, 24));
    app.update();
    assert!(text(&app).contains("? for shortcuts"), "{}", text(&app));
}

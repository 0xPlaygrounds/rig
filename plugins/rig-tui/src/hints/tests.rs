use bevy_app::prelude::*;
use bevy_ecs::entity_disabling::Disabled;
use rig_ecs::agent::TurnOf;
use rig_harness::prelude::*;
use unicode_width::UnicodeWidthStr;

use super::{AppKeyHintsExt, HintOrder, HintWhen, KeyHint, fit_keys, keys, row};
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

fn assert_keys(app: &App, expected: &str) {
    assert_eq!(key_row(app).trim(), expected, "{:?}", input(app));
}

fn assert_keys_has(app: &App, needle: &str) {
    assert!(key_row(app).contains(needle), "{:?}", input(app));
}

fn draw_screen(app: &mut App) {
    app.insert_resource(TuiTestScreen::new(100, 24));
    app.update();
}

fn despawn(app: &mut App, entity: Entity) {
    app.world_mut().despawn(entity);
    app.update();
}

/// The view, with the key hints when `hints` and the `added` hints, on a
/// 100 by 24 screen, drawn once.
fn screen(hints: bool, added: &[KeyHint]) -> (App, Entity) {
    let (mut app, agent) = view_app_with(|app| {
        if hints {
            app.add_plugins(TuiPlugins);
        }
        for hint in added {
            app.add_key_hint(hint.clone());
        }
    });
    draw_screen(&mut app);
    (app, agent)
}

#[test]
fn without_key_hints_the_input_keeps_its_band_and_the_keys_that_lead_out() {
    let (mut app, agent) = screen(false, &[]);
    // The band keeps its rows, with nothing over an empty input, idle or
    // with a turn running.
    assert_eq!(input(&app).len(), 3);
    assert_keys(&app, "");
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    app.update();
    assert_keys(&app, "");
    despawn(&mut app, turn);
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
    assert_keys_has(&app, "Down back to your draft");
    press(&mut app, "down");
    assert_eq!(typed(&app), "my draft");
    press(&mut app, "ctrl+c");
    // A question answered in the input still says its keys over an empty
    // answer, and is answered.
    let ask = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((ask, ForAgent(agent))).id();
    app.update();
    press(&mut app, "ctrl+c");
    assert_keys_has(&app, "Enter answers");
    assert_keys_has(&app, "Esc refuses");
    type_text(&mut app, "Fix it");
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
    // A panel with the keys still says how to give them back.
    let panel = TuiPanel::new(Placement::Top(ratatui::layout::Constraint::Length(3)));
    let panel = app.world_mut().spawn(panel).id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    app.update();
    assert_keys_has(&app, "Esc gives them back");
}

#[test]
fn with_key_hints_an_empty_input_lists_its_keys() {
    let (mut app, agent) = screen(true, &[]);
    assert_keys_has(&app, "Enter sends");
    assert_keys_has(&app, "/ commands");
    app.world_mut().spawn(TurnOf(agent));
    app.update();
    assert_keys_has(&app, "Enter steers");
    assert_keys_has(&app, "Esc stops");
}

#[test]
fn a_narrow_key_row_keeps_what_matters_most_and_says_it_dropped_some() {
    // Added hints that matter most and least, among the default keys.
    let most_hint = KeyHint::new("Alt+X most", 11);
    let least_hint = KeyHint::new("Alt+Y least", 0);
    let order_0 = HintOrder(0);
    let order_1 = HintOrder(1);
    let mut world = World::new();
    let e1 = world.spawn_empty().id();
    let e2 = world.spawn_empty().id();
    let added = [
        (e1, &most_hint, Some(&order_0)),
        (e2, &least_hint, Some(&order_1)),
    ];
    let rows = [
        row(true, true, added.iter().copied()),
        row(true, false, added.iter().copied()),
    ];
    for keys in rows.iter().map(Vec::as_slice) {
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
    assert!(fit_keys(keys(true), 15).contains("Esc stops"));
}

#[test]
fn an_added_hint_shows_after_the_default_keys() {
    let (app, _) = screen(true, &[KeyHint::new("Ctrl+G desktop", 10)]);
    let row = key_row(&app);
    let quits = row.find("Ctrl+D quits");
    let desktop = row.find("Ctrl+G desktop");
    assert!(quits.is_some() && desktop > quits, "{row:?}");
}

#[test]
fn without_key_hints_only_the_added_hints_show() {
    let (app, _) = screen(false, &[KeyHint::new("Ctrl+G desktop", 5)]);
    assert_keys(&app, "Ctrl+G desktop");
}

#[test]
fn a_hint_for_a_running_or_idle_turn_follows_turn_state() {
    let running = KeyHint::new("Ctrl+G running", 5).when(HintWhen::Running);
    let idle = KeyHint::new("Ctrl+H idle", 5).when(HintWhen::Idle);
    let (mut app, agent) = screen(false, &[running, idle]);
    assert_keys(&app, "Ctrl+H idle");
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    app.update();
    assert_keys(&app, "Ctrl+G running");
    despawn(&mut app, turn);
    assert_keys(&app, "Ctrl+H idle");
}

#[test]
fn a_hint_added_after_an_earlier_one_is_despawned_keeps_insertion_order() {
    let (mut app, _) = view_app_with(|_| {});
    let first = app.add_key_hint(KeyHint::new("Ctrl+M first", 5));
    // Reversed alphabetically ("Z" before "A") so only monotonic order keeps them right.
    let _second = app.add_key_hint(KeyHint::new("Ctrl+Z second", 5));
    app.world_mut().despawn(first);
    let _third = app.add_key_hint(KeyHint::new("Ctrl+A third", 5));
    draw_screen(&mut app);
    assert_keys(&app, "Ctrl+Z second · Ctrl+A third");
}

#[test]
fn direct_spawn_sorts_after_added_hints_and_key_hint_keeps_value_equality() {
    let (mut app, _) = view_app_with(|_| {});
    let first_val = KeyHint::new("Ctrl+Z first", 5);
    let second_val = KeyHint::new("Ctrl+Z first", 5);
    let first = app.add_key_hint(first_val.clone());
    let second = app.add_key_hint(second_val.clone());
    assert_eq!(app.world().get::<KeyHint>(first), Some(&first_val));
    assert_eq!(app.world().get::<KeyHint>(second), Some(&second_val));
    assert_eq!(
        app.world().get::<KeyHint>(first),
        app.world().get::<KeyHint>(second)
    );
    app.world_mut().despawn(second);
    // Spawning directly without `add_key_hint` must not jump ahead of ordered hints.
    app.world_mut().spawn(KeyHint::new("Ctrl+A direct", 5));
    draw_screen(&mut app);
    assert_keys(&app, "Ctrl+Z first · Ctrl+A direct");
}

#[test]
fn blank_key_hints_are_omitted_without_dangling_separators() {
    let (app, _) = screen(
        false,
        &[
            KeyHint::new("", 10),
            KeyHint::new("   ", 10),
            KeyHint::new("Ctrl+G desktop", 5),
        ],
    );
    assert_keys(&app, "Ctrl+G desktop");
    let (blank_only, _) = screen(false, &[KeyHint::new("", 10), KeyHint::new("   ", 10)]);
    assert_keys(&blank_only, "");
}

#[test]
fn runtime_hint_edits_disable_enable_spawn_and_despawn_redraw_immediately() {
    let (mut app, _) = view_app_with(|_| {});
    let first = app.add_key_hint(KeyHint::new("Ctrl+G desktop", 5));
    draw_screen(&mut app);
    assert_keys(&app, "Ctrl+G desktop");

    // Mutate after screen has settled (no resize, no input, no TuiTestScreen change).
    if let Some(mut hint) = app.world_mut().get_mut::<KeyHint>(first) {
        hint.text = "Ctrl+G panel";
    }
    app.update();
    assert_keys(&app, "Ctrl+G panel");

    // Disable at runtime.
    app.world_mut().entity_mut(first).insert(Disabled);
    app.update();
    assert_keys(&app, "");

    // Re-enable at runtime.
    app.world_mut().entity_mut(first).remove::<Disabled>();
    app.update();
    assert_keys(&app, "Ctrl+G panel");

    // Spawn another hint at runtime.
    let second = app.add_key_hint(KeyHint::new("Ctrl+K second", 5));
    app.update();
    assert_keys(&app, "Ctrl+G panel · Ctrl+K second");

    // Despawn at runtime.
    despawn(&mut app, first);
    assert_keys(&app, "Ctrl+K second");
    despawn(&mut app, second);
    assert_keys(&app, "");
}

#[test]
fn without_the_terminal_view_it_adds_nothing() {
    let mut app = App::new();
    app.add_plugins(super::KeyHintsPlugin);
    app.finish();
    assert!(app.world().get_resource::<super::KeyHints>().is_none());
}

/// Added before the view, or before [`TuiPlugins`], it still lists the keys.
#[test]
fn added_before_the_view_it_lists_the_keys() {
    use rig_harness::ask::AskPlugin;
    use rig_harness::pick::PickPlugin;

    let mut app = App::new();
    app.insert_resource(rig_harness::prelude::Invoked::default())
        .add_plugins((
            AgentPlugin,
            AskPlugin,
            PickPlugin,
            super::KeyHintsPlugin,
            TuiPlugins,
        ));
    app.finish();
    assert!(app.world().get_resource::<super::KeyHints>().is_some());
}

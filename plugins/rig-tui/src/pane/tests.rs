use bevy_app::PostUpdate;
use ratatui::layout::Constraint;
use ratatui::text::Line;
use rig_core::completion::Message;
use rig_ecs::agent::{AgentId, CallOf, Conversation, Partial, TurnOf};
use rig_ecs::prelude::{Aside, Author, Entry};
use rig_harness::prelude::*;

use crate::tests::{add_render_system, main_pane, main_view, press, screen_rows, view_app};
use crate::{
    ItemRow, KeyFocus, PaneKeys, Placement, RenderBatch, RenderSystems, ScrollTo, TranscriptItem,
    TranscriptPane, TranscriptSource, TranscriptView, TuiFrame, TuiPanel, TuiSystems,
    TuiTestScreen,
};

fn screen_app(width: u16, height: u16) -> (App, Entity) {
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(width, height));
    (app, agent)
}

fn top_panel(rows: u16) -> TuiPanel {
    TuiPanel::new(Placement::Top(Constraint::Length(rows)))
}

fn has_text(rows: &[String], text: &str) -> bool {
    rows.iter().any(|row| row.contains(text))
}

#[track_caller]
fn assert_pane_has(app: &App, pane: Entity, text: &str) {
    let rows = rows_in(app, pane);
    assert!(has_text(&rows, text), "{rows:#?}");
}

fn splice_first(app: &mut App, agent: Entity, text: &str) {
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.splice(..1, [Entry::new(Message::user(text))], Author::user());
    }
    app.update();
}

fn push_questions(app: &mut App, agent: Entity, count: usize) {
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        for index in 0..count {
            conversation.push(Message::user(format!("question {index}")));
        }
    }
    app.update();
    app.update();
}

fn scroll_to_msg(app: &mut App, agent: Entity, pane: Entity, idx: usize) -> Option<TranscriptItem> {
    let item = app
        .world()
        .get::<Conversation>(agent)?
        .id(idx)
        .map(TranscriptItem::Message);
    app.world_mut().trigger(ScrollTo {
        pane,
        item: item.clone(),
        row: ItemRow::Top(0),
    });
    app.update();
    item
}

fn set_top(app: &mut App, pane: Entity, rows: u16) {
    app.world_mut().entity_mut(pane).insert(top_panel(rows));
    app.update();
}

/// The rows of the screen's last frame within the panel `entity`'s area,
/// a line per row.
fn rows_in(app: &App, entity: Entity) -> Vec<String> {
    let world = app.world();
    let area = world
        .resource::<TuiFrame>()
        .area(entity)
        .unwrap_or_default();
    let screen = screen_rows(app);
    let rows = screen
        .iter()
        .skip(usize::from(area.y))
        .take(usize::from(area.height));
    let column = |row: &String| {
        let cells = row.chars().skip(usize::from(area.x));
        cells.take(usize::from(area.width)).collect::<String>()
    };
    rows.map(column).collect()
}

/// Has `agent` stream a reply that says `text` so far.
fn stream(app: &mut App, agent: Entity, text: &str) {
    let world = app.world_mut();
    let turn = world.spawn(TurnOf(agent)).id();
    let partial = Partial {
        text: text.to_owned(),
        reasoning: String::new(),
        calls: Vec::new(),
    };
    world.spawn((CallOf(turn), partial));
}

#[test]
fn a_pane_over_a_live_subagent_streams_beside_the_main_one() {
    let (mut app, agent) = screen_app(100, 24);
    let helper = (Name::new("helper"), AgentId("helper".to_owned()));
    let helper = app
        .world_mut()
        .spawn((helper, Conversation::default()))
        .id();
    let pane = TranscriptPane::new(TranscriptSource::Agent(helper)).titled("helper");
    let placement = TuiPanel::new(Placement::Right(Constraint::Length(40)));
    let pane = app.world_mut().spawn((pane, placement, PaneKeys)).id();
    stream(&mut app, agent, "the main reply so far");
    stream(&mut app, helper, "the helper's reply so far");
    app.update();
    let main = rows_in(&app, main_pane(app.world()));
    let side = rows_in(&app, pane);
    assert!(has_text(&main, "the main reply so far"), "{main:#?}");
    assert!(!has_text(&main, "the helper's reply"), "{main:#?}");
    assert!(has_text(&side, "the helper's reply so far"), "{side:#?}");
    assert!(has_text(&side, "helper"), "{side:#?}");
}

#[test]
fn a_look_spawned_under_a_pane_applies_in_that_pane_only() {
    let (mut app, agent) = screen_app(100, 24);
    let mark = || Aside::new("test.mark", Author::user(), "marked".into());
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(Message::user("where is the config read?"));
        conversation.add_aside(mark());
    }
    let mut saved = rig_core::conversation::Conversation::default();
    saved.push(Message::user("where is the config read?"));
    saved.add_aside(mark());
    let value = TranscriptPane::new(TranscriptSource::Value(saved)).titled("saved");
    let placement = TuiPanel::new(Placement::Left(Constraint::Length(45)));
    let pane = app.world_mut().spawn((value, placement)).id();
    add_render_system(
        &mut app,
        RenderSystems::Render,
        move |mut batch: ResMut<RenderBatch>| {
            if batch.pane != Some(pane) {
                return;
            }
            for (_, output) in batch.asides_mut("test.mark") {
                output.lines = vec![Line::from("asked here").into()];
            }
        },
    );
    app.update();
    let main = rows_in(&app, main_pane(app.world()));
    let side = rows_in(&app, pane);
    assert!(has_text(&side, "asked here"), "{side:#?}");
    assert!(has_text(&main, "› where is the config read?"), "{main:#?}");
    assert!(!has_text(&main, "asked here"), "{main:#?}");
}

/// Where the main pane's view was, and whether it changed, as a plugin's
/// system in `Draw` read it in the last frame.
#[derive(Resource, Default)]
struct SeenInDraw(Option<(Option<(TranscriptItem, usize)>, Option<u16>, bool)>);

#[test]
fn a_panes_scroll_and_width_are_placed_before_plugins_draw() {
    let (mut app, agent) = screen_app(60, 20);
    app.init_resource::<SeenInDraw>().add_systems(
        PostUpdate,
        (|views: Query<Ref<TranscriptView>, With<crate::MainPane>>,
          mut seen: ResMut<SeenInDraw>| {
            for view in &views {
                let changed = view.is_changed();
                seen.0 = Some((view.top().cloned(), view.width(), changed));
            }
        })
        .in_set(TuiSystems::Draw),
    );
    push_questions(&mut app, agent, 30);
    let seen = |app: &App| app.world().resource::<SeenInDraw>().0.clone();
    assert_eq!(seen(&app).map(|(top, ..)| top), Some(None));
    let pane = main_pane(app.world());
    let item = scroll_to_msg(&mut app, agent, pane, 3);
    // The frame the scroll was asked in places it, changed, before Draw.
    let at = item.map(|item| (item, 0));
    assert_eq!(seen(&app), Some((at.clone(), Some(60), true)));
    // A resized screen lays the pane out at its new width, changed.
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(50, 20);
    app.update();
    assert_eq!(seen(&app), Some((at, Some(50), true)));
    assert_eq!(main_view(&app).width(), Some(50));
    // A frame that moves nothing leaves the view unchanged.
    app.world_mut().write_message(crate::RequestRedraw);
    app.update();
    assert!(seen(&app).is_some_and(|(.., changed)| !changed));
}

/// A header panel shown while the main pane is scrolled up.
#[derive(Component)]
struct Header;

/// Shows the header while the main pane is scrolled up: a row, else none.
fn fit_header(
    views: Query<&TranscriptView, With<crate::MainPane>>,
    mut headers: Query<&mut TuiPanel, With<Header>>,
) {
    let scrolled = views.iter().any(|view| view.top().is_some());
    let rows = u16::from(scrolled);
    for mut panel in &mut headers {
        panel.set_if_neq(TuiPanel::new(Placement::Top(Constraint::Length(rows))));
    }
}

#[test]
fn a_panel_fitted_to_a_panes_scroll_is_laid_out_in_the_same_frame() {
    let (mut app, agent) = screen_app(60, 20);
    app.add_systems(
        PostUpdate,
        (
            fit_header.in_set(TuiSystems::Fit),
            (|mut headers: Query<&mut crate::PanelCanvas, With<Header>>| {
                for mut canvas in &mut headers {
                    canvas.render(Line::raw("HEADER"));
                }
            })
            .in_set(TuiSystems::Draw),
        ),
    );
    let header = app.world_mut().spawn((Header, top_panel(0))).id();
    push_questions(&mut app, agent, 30);
    let pane = main_pane(app.world());
    let area = |app: &App| app.world().resource::<TuiFrame>().area(pane);
    let before = area(&app).map(|area| (area.y, area.height));
    assert_eq!(before.map(|(y, _)| y), Some(0));
    let item = scroll_to_msg(&mut app, agent, pane, 3);
    // The frame the scroll was placed in draws the header, the pane below.
    let rows = rows_in(&app, header);
    assert_eq!(
        rows.iter().map(|row| row.trim_end()).collect::<Vec<_>>(),
        ["HEADER"]
    );
    let shrunk = before.map(|(y, height)| (y.saturating_add(1), height.saturating_sub(1)));
    assert_eq!(area(&app).map(|area| (area.y, area.height)), shrunk);
    assert_eq!(main_view(&app).top().cloned(), item.map(|item| (item, 0)));
}

/// The numbers of the `row-N` lines in `rows`, top to bottom.
fn numbered(rows: &[String]) -> Vec<usize> {
    let number = |row: &String| {
        let (_, rest) = row.split_once("row-")?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    };
    rows.iter().filter_map(number).collect()
}

#[test]
fn a_page_key_scrolls_half_a_page_and_stops_at_the_ends() {
    // 20 rows page by 9 (half of 19 text rows).
    for height in [20, 10, 2, 1] {
        let (mut app, _) = screen_app(60, 30);
        let lines: Vec<String> = (1..=60).map(|n| format!("row-{n}")).collect();
        let mut saved = rig_core::conversation::Conversation::default();
        saved.push(Message::user(lines.join("\n")));
        let pane = TranscriptPane::new(TranscriptSource::Value(saved));
        let pane = app
            .world_mut()
            .spawn((pane, top_panel(height), PaneKeys))
            .id();
        app.world_mut().resource_mut::<KeyFocus>().0 = Some(pane);
        app.update();
        let shown = |app: &App| numbered(&rows_in(app, pane));
        let bottom = shown(&app);
        press(&mut app, "pageup");
        let first = shown(&app);
        if height == 1 {
            // One row keeps its text, with no marker over it.
            let row = rows_in(&app, pane).concat();
            assert!(row.contains("row-") && !row.contains("more below"), "{row}");
        }
        press(&mut app, "pageup");
        let second = shown(&app);
        press(&mut app, "pagedown");
        let back = shown(&app);
        let progress = [&bottom, &first, &second, &back].map(|rows| rows.first().copied());
        if height >= 10 {
            let step = (usize::from(height) - 1) / 2;
            assert_eq!(
                first.first().copied(),
                bottom.first().map(|n| n - step),
                "{progress:?}"
            );
            assert_eq!(
                second.first().copied(),
                first.first().map(|n| n - step),
                "{progress:?}"
            );
            assert_eq!(back, first, "{progress:?}");
        } else {
            let [bottom, first, second, back] = progress;
            let shown = progress.iter().all(Option::is_some);
            assert!(
                shown && first < bottom && second < first && back > second,
                "{progress:?}"
            );
        }
        // A blank row is above the message, so a short pane at the top
        // may show no text: the top stays put.
        for _ in 0..70 {
            press(&mut app, "pageup");
        }
        let top = rows_in(&app, pane);
        press(&mut app, "pageup");
        assert_eq!(rows_in(&app, pane), top, "height {height}");
        if height >= 10 {
            assert_eq!(shown(&app).first(), Some(&1));
        }
        for _ in 0..70 {
            press(&mut app, "pagedown");
        }
        assert_eq!(shown(&app).last(), Some(&60), "height {height}");
    }
}

fn spawn_helper_pane(app: &mut App, id: AgentId) -> (Entity, Entity) {
    let mut conv = Conversation::default();
    conv.push(Message::user("before the change"));
    let helper = app.world_mut().spawn((Name::new("helper"), id, conv)).id();
    let pane = TranscriptPane::new(TranscriptSource::Agent(helper));
    let pane = app.world_mut().spawn((pane, top_panel(6))).id();
    app.update();
    assert_pane_has(app, pane, "before the change");
    (helper, pane)
}

/// A pane with no room while its agent's conversation changed, as many
/// entries as before, draws the change once it has room again.
#[test]
fn a_pane_draws_what_changed_while_it_had_no_room() {
    let (mut app, _) = screen_app(60, 24);
    let (helper, pane) = spawn_helper_pane(&mut app, AgentId("helper".to_owned()));
    set_top(&mut app, pane, 0);
    splice_first(&mut app, helper, "after the change");
    set_top(&mut app, pane, 6);
    assert_pane_has(&app, pane, "after the change");
}

/// A pane of the shown agent with no room draws what changed in that
/// agent while another was shown, once it has room for it again.
#[test]
fn a_pane_draws_what_changed_in_its_agent_while_another_was_shown() {
    use crate::view::ShowAgent;
    use rig_harness::rig_ecs::spawn::spawn_root;

    let (mut app, agent) = screen_app(60, 24);
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(Message::user("before the change"));
    }
    let other = spawn_root(app.world_mut(), Conversation::default()).id();
    let pane = app
        .world_mut()
        .spawn((TranscriptPane::new(TranscriptSource::Shown), top_panel(6)))
        .id();
    app.update();
    assert_pane_has(&app, pane, "before the change");
    set_top(&mut app, pane, 0);
    app.world_mut().trigger(ShowAgent { entity: other });
    app.update();
    splice_first(&mut app, agent, "after the change");
    app.world_mut().trigger(ShowAgent { entity: agent });
    app.update();
    set_top(&mut app, pane, 6);
    assert_pane_has(&app, pane, "after the change");
}

/// A pane whose agent could not be read while its conversation changed, as
/// many entries as before, draws the change once the agent is back.
#[test]
fn a_pane_draws_what_changed_while_its_agent_could_not_be_read() {
    let (mut app, _) = screen_app(60, 24);
    let id = AgentId("helper".to_owned());
    let (helper, pane) = spawn_helper_pane(&mut app, id.clone());
    app.world_mut().entity_mut(helper).remove::<AgentId>();
    splice_first(&mut app, helper, "after the change");
    app.world_mut().entity_mut(helper).insert(id);
    app.world_mut().write_message(crate::RequestRedraw);
    app.update();
    assert_pane_has(&app, pane, "after the change");
}

#[test]
fn workspace_switch_keeps_the_editor_and_held_item_with_their_agent() {
    use crate::tests::{edit, input};
    use crate::{AgentPositions, ShowAgent};
    let (mut app, first) = screen_app(60, 24);
    app.init_resource::<AgentPositions>();
    app.world_mut().insert_resource(ShownAgent(Some(first)));
    let other = rig_harness::rig_ecs::spawn::spawn_root(app.world_mut(), ()).id();
    push_questions(&mut app, first, 40);
    let pane = main_pane(app.world());
    let anchor = scroll_to_msg(&mut app, first, pane, 5).map(|item| (item, 0));
    assert!(anchor.is_some());
    edit(&mut app, |editor| {
        editor.set("αβ");
        editor.set_cursor("α".len());
    });
    app.world_mut().trigger(ShowAgent { entity: other });
    app.update();
    assert!(input(&app).is_empty());
    assert!(main_view(&app).top().is_none());
    edit(&mut app, |editor| editor.set("second"));
    push_questions(&mut app, first, 10);
    app.world_mut().trigger(ShowAgent { entity: first });
    app.update();
    assert_eq!(main_view(&app).top(), anchor.as_ref());
    assert_eq!(input(&app).text(), "αβ");
    assert_eq!(input(&app).cursor(), "α".len());
    app.world_mut().despawn(first);
    app.world_mut().insert_resource(ShownAgent(Some(other)));
    app.update();
    assert_eq!(input(&app).text(), "second");
}

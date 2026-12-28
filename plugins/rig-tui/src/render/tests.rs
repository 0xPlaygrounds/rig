use bevy_ecs::prelude::*;
use ratatui::layout::{Constraint, Position, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::Line;
use rig_core::completion::Message;
use rig_ecs::agent::Conversation;

use super::light;
use crate::pick::{Item, Listing, PickerInput, Row};
use crate::tests::{screen_rows, type_text, view_app, view_app_with, view_screen};
use crate::{
    Editor, Highlight, Placement, StatusLine, Theme, TuiFrame, TuiPanel, TuiPlugins, TuiTestScreen,
};

fn listing<'a>(title: &'a str, body: &'a str, items: Vec<Item<'a>>) -> Listing<'a> {
    Listing {
        title,
        body,
        items,
        free_text: true,
        secret: false,
        ticks: false,
        multiple: false,
        selected: 0,
        open_all: false,
        edit: None,
        keys: &[],
        finds_more: false,
    }
}

fn screen_app(width: u16, height: u16) -> (bevy_app::App, Entity) {
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(width, height));
    (app, agent)
}

/// The screen after drawing `shown` as `choosing` says, 120 columns by
/// 20 rows, a line per row.
fn drawn_choice(
    choosing: &mut super::super::pick::PickerInput,
    shown: &super::super::pick::Listing<'_>,
) -> String {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let Ok(mut terminal) = Terminal::new(TestBackend::new(120, 20));
    let drawn = terminal.draw(|frame| {
        super::draw_choice(frame, &Theme::default(), choosing, shown, None);
    });
    assert!(drawn.is_ok());
    let buffer = terminal.backend().buffer();
    let rows = (0..buffer.area.height).map(|y| {
        let cells = (0..buffer.area.width).filter_map(|x| buffer.cell(Position::new(x, y)));
        cells.map(|cell| cell.symbol()).collect::<String>()
    });
    rows.collect::<Vec<_>>().join("\n")
}

#[test]
fn a_question_shows_its_body_choices_and_typed_answer() {
    let items = ["Deny", "Allow once", "Allow for this session"]
        .map(|label| Item {
            id: label,
            label,
            detail: None,
            checked: false,
            more: None,
            parent: None,
        })
        .into();
    let mut shown = Listing {
        ticks: true,
        ..listing(
            "Allow `rm -rf build`?",
            "It matches `rm -rf`.\nType a reason to deny it with.",
            items,
        )
    };
    let mut choosing = PickerInput {
        filter: "allow".to_owned(),
        ..PickerInput::default()
    };
    // What is typed filters the choices and is an answer of its own.
    assert_eq!(
        shown.rows(&choosing),
        [Row::Item(1), Row::Item(2), Row::Typed]
    );
    let screen = drawn_choice(&mut choosing, &shown);
    for shown in [
        "Allow `rm -rf build`?",
        "It matches `rm -rf`.",
        "› allow",
        "Allow once",
        "Allow for this session",
        "✎ allow",
    ] {
        assert!(screen.contains(shown), "{shown} not in\n{screen}");
    }
    assert!(!screen.contains("Deny"), "{screen}");

    // A body longer than the box scrolls, to its end at most, and leaves
    // the list its rows.
    let body: Vec<String> = (1..=30).map(|n| format!("body line {n}")).collect();
    let body = body.join("\n");
    shown.body = &body;
    let screen = drawn_choice(&mut choosing, &shown);
    assert!(screen.contains("Shift+↑↓ scrolls"), "{screen}");
    assert!(screen.contains("body line 1 "), "{screen}");
    assert!(!screen.contains("body line 30"), "{screen}");
    choosing.scroll = 100;
    let screen = drawn_choice(&mut choosing, &shown);
    assert!(screen.contains("body line 30"), "{screen}");
    assert!(!screen.contains("body line 1 "), "{screen}");
    assert!(screen.contains("Allow for this session"), "{screen}");
    assert_eq!(choosing.scroll, 30 - 8);
}

#[test]
fn a_filter_without_matches_offers_only_available_actions() {
    let mut choosing = PickerInput {
        filter: "absent".into(),
        ..PickerInput::default()
    };
    for multiple in [false, true] {
        let shown = Listing {
            free_text: false,
            multiple,
            ticks: multiple,
            ..listing("Terminals", "Searching", Vec::new())
        };
        let screen = drawn_choice(&mut choosing, &shown);
        assert!(screen.contains("No matches") && screen.contains("Searching"));
        assert!(
            !screen.contains("Enter picks") && !screen.contains("Tab ticks"),
            "{screen}"
        );
    }
}

/// A secret, such as an API key, is drawn as dots wherever it shows.
#[test]
fn a_secret_is_drawn_hidden() {
    let shown = Listing {
        secret: true,
        ..listing("API key for openai", "", Vec::new())
    };
    let mut choosing = PickerInput {
        filter: "sk-secret".to_owned(),
        ..PickerInput::default()
    };
    let screen = drawn_choice(&mut choosing, &shown);
    assert!(!screen.contains("sk-secret"), "{screen}");
    assert!(screen.contains("› •••••••••"), "{screen}");
}

#[test]
fn a_panel_below_the_input_takes_the_rows_under_the_input_box() {
    let (mut app, _) = screen_app(80, 24);
    let world = app.world_mut();
    let suggestions = world
        .spawn(TuiPanel::new(Placement::BelowInput(Constraint::Length(1))))
        .id();
    // Too tall to leave the transcript its rows: skipped.
    let tall = TuiPanel::new(Placement::BelowInput(Constraint::Length(30)));
    let tall = world.spawn(tall).id();
    app.update();
    let world = app.world_mut();
    let input = world.query_filtered::<Entity, With<Editor>>().single(world);
    let status = world
        .query_filtered::<Entity, With<StatusLine>>()
        .single(world);
    let frame = world.resource::<TuiFrame>();
    let area = |entity: Result<Entity, _>| entity.ok().and_then(|entity| frame.area(entity));
    let (input, status) = (area(input), area(status));
    assert_eq!(
        area(Ok(suggestions)),
        Some(Rect::new(0, 23, 80, 1)),
        "{frame:?}"
    );
    assert_eq!(area(Ok(tall)).filter(|area| !area.is_empty()), None);
    assert_eq!(input, Some(Rect::new(0, 20, 80, 3)), "{frame:?}");
    assert_eq!(status, input, "the input draws the status line");
}

#[test]
fn a_corner_box_sits_at_the_bottom_right_of_the_transcript_above_the_input() {
    let (mut app, _) = screen_app(80, 24);
    let world = app.world_mut();
    let corner = |width, height| {
        TuiPanel::new(Placement::Corner {
            width: Constraint::Length(width),
            height: Constraint::Length(height),
        })
    };
    let list = world.spawn(corner(30, 6)).id();
    // Larger than what is left: it gets what is left, not the input's rows.
    let huge = world.spawn(corner(200, 200)).id();
    app.update();
    let world = app.world_mut();
    let input = world.query_filtered::<Entity, With<Editor>>().single(world);
    let frame = world.resource::<TuiFrame>();
    let input = input.ok().and_then(|input| frame.area(input));
    let top = input.map_or(0, |input| input.y);
    assert_eq!(
        frame.area(list),
        Some(Rect::new(50, top - 6, 30, 6)),
        "{frame:?}"
    );
    assert_eq!(
        frame.area(huge),
        Some(Rect::new(0, 0, 80, top)),
        "{frame:?}"
    );
}

#[test]
fn panels_are_laid_out_in_the_order_spawned_whatever_their_entity_index() {
    let (mut app, _) = screen_app(80, 24);
    let world = app.world_mut();
    let gone: Vec<Entity> = (0..200).map(|_| world.spawn_empty().id()).collect();
    let left = || TuiPanel::new(Placement::Left(Constraint::Length(10)));
    let older = world.spawn(left()).id();
    app.update();
    // Bevy hands out the indices of despawned entities again, in batches.
    let world = app.world_mut();
    gone.into_iter().for_each(|entity| {
        world.despawn(entity);
    });
    let newer = world.spawn(left()).id();
    assert!(newer.index() < older.index());
    app.update();
    let frame = app.world().resource::<TuiFrame>();
    let x = |panel| frame.area(panel).map(|area| area.x);
    assert_eq!((x(older), x(newer)), (Some(0), Some(10)), "{frame:?}");
}

#[test]
fn a_highlight_may_match_case_and_the_one_placed_first_wins() {
    let line = Line::from("Error: error at ERROR");
    let (current, rest) = (Style::new().on_red(), Style::new().on_yellow());
    let highlight = |text: &str, style: Style, match_case: bool| Highlight {
        text: text.to_owned(),
        style,
        match_case,
        spans: Vec::new(),
    };
    // The texts lit in `style`.
    let lit = |highlights: &[Highlight], style: Style| -> Vec<String> {
        let lights = crate::render::Lights {
            highlights,
            ..Default::default()
        };
        let lit = light(std::slice::from_ref(&line), &[None], 0, &lights);
        let spans = lit.iter().flat_map(|row| row.spans.iter());
        let spans = spans.filter(|span| span.style.bg == style.bg);
        spans.map(|span| span.content.to_string()).collect()
    };
    let any_case = [highlight("error", rest, false)];
    assert_eq!(lit(&any_case, rest), ["Error", "error", "ERROR"]);
    let exact = [highlight("error", rest, true)];
    assert_eq!(lit(&exact, rest), ["error"]);
    // The current match, placed first, is set apart from the rest.
    let both = [highlight("Error:", current, true), any_case[0].clone()];
    assert_eq!(lit(&both, current), ["Error:"]);
    assert_eq!(lit(&both, rest), ["error", "ERROR"]);
}

#[test]
fn a_test_screen_shows_the_frame_and_where_each_part_and_item_went() {
    use rig_harness::prelude::*;

    use crate::{TerminalWrite, TranscriptItem};

    let (mut app, agent) = screen_app(60, 20);
    crate::tests::keep_drawn(&mut app);
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(rig_core::message::Message::user(
            "where is the config read?",
        ));
    }
    app.world_mut()
        .write_message(TerminalWrite(b"\x1b]9;done\x07".to_vec()));
    app.update();
    let world = app.world();
    let screen = world.resource::<TuiTestScreen>();
    let rows = screen.rows();
    assert_eq!(rows.len(), 20);
    assert!(screen.written().ends_with(b"\x1b]9;done\x07"));
    // The message's rows are on screen, where the frame says the
    // transcript is.
    let frame = world.resource::<TuiFrame>().clone();
    assert_eq!((frame.screen.width, frame.screen.height), (60, 20));
    let transcript = frame
        .area(crate::tests::main_pane(world))
        .unwrap_or_default();
    let input = world.try_query_filtered::<Entity, With<crate::MainEditor>>();
    let input = input.and_then(|mut input| input.single(world).ok());
    let input = input
        .and_then(|input| frame.area(input))
        .unwrap_or_default();
    assert!(transcript.height > 0 && input.y > transcript.y);
    let drawn = crate::tests::drawn(&app);
    let id = world.get::<Conversation>(agent).and_then(|c| c.id(0));
    let message = id.and_then(|id| drawn.rows_of(&TranscriptItem::Message(id)));
    let on_screen = message.into_iter().flatten().filter_map(|row| {
        let at = frame.screen_row(drawn, row)?;
        rows.get(usize::from(at))
    });
    let texts: Vec<&String> = on_screen.collect();
    assert!(
        texts
            .iter()
            .any(|row| row.contains("where is the config read?")),
        "{texts:#?} in {rows:#?}"
    );
    assert!(frame.overlays.is_empty());
    // A completion list covers the transcript.
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {});
    crate::tests::edit(&mut app, |input| input.set(""));
    type_text(&mut app, "/mo");
    let frame = app.world().resource::<TuiFrame>();
    assert_eq!(frame.overlays.len(), 1, "{frame:?}");
    assert!(frame.covered(transcript));
}

/// A repaint asks for a frame and writes its cells again, clipped to the
/// screen, though nothing in them changed.
#[test]
fn a_repaint_writes_its_cells_again_on_the_next_frame() {
    use crate::RedrawArea;

    let (mut app, _) = view_screen(60, 20);
    app.update();
    assert!(
        app.world()
            .resource::<TuiTestScreen>()
            .repainted()
            .is_empty()
    );
    app.world_mut()
        .write_message(RedrawArea(Rect::new(10, 3, 30, 2)));
    app.world_mut()
        .write_message(RedrawArea(Rect::new(50, 19, 30, 4)));
    app.update();
    assert_eq!(
        app.world().resource::<TuiTestScreen>().repainted(),
        [Rect::new(10, 3, 30, 2), Rect::new(50, 19, 10, 1)]
    );
}

#[test]
fn the_input_is_a_flat_band_with_no_box_drawing() {
    let (mut app, _) = view_screen(80, 24);
    let world = app.world_mut();
    let input = world.query_filtered::<Entity, With<Editor>>().single(world);
    let input = input
        .ok()
        .and_then(|input| world.resource::<TuiFrame>().area(input));
    let theme = *world.resource::<Theme>();
    let buffer = world.resource::<TuiTestScreen>().buffer();
    let band = input.into_iter().flat_map(|area| area.positions());
    let cell = |at: Position| buffer.cell(at);
    assert!(input.is_some_and(|area| area.height == 3));
    assert!(band.filter_map(cell).all(|cell| cell.bg == theme.input));
    let boxed = buffer.area.positions().filter_map(cell).find(|cell| {
        cell.symbol()
            .chars()
            .any(|c| ('\u{2500}'..='\u{257f}').contains(&c))
    });
    assert_eq!(boxed, None);
}

#[test]
fn the_input_hides_its_keys_while_typed_and_keeps_the_status_line_under_its_text() {
    use crate::{Side, StatusItem, StatusItems, Tone};

    let (mut app, agent) = view_app_with(|app| {
        app.add_plugins(TuiPlugins);
    });
    app.insert_resource(TuiTestScreen::new(100, 24));
    if let Some(mut items) = app.world_mut().get_mut::<StatusItems>(agent) {
        items.show(StatusItem::new("model", Side::Left, 0, u8::MAX).says("a-model", Tone::Plain));
    }
    app.update();
    // The input's three rows, from the top.
    let input = |app: &bevy_app::App| {
        let rows = screen_rows(app);
        rows.get(rows.len().saturating_sub(3)..)
            .map(<[String]>::to_vec)
            .unwrap_or_default()
    };
    let rows = input(&app);
    assert!(
        rows.first().is_some_and(|r| r.contains("/ commands")),
        "{rows:?}"
    );
    assert!(
        rows.last().is_some_and(|r| r.contains("a-model")),
        "{rows:?}"
    );
    crate::tests::say(&mut app, agent, Message::user("hello"));
    type_text(&mut app, "more");
    app.update();
    let rows = input(&app);
    assert!(
        rows.first().is_some_and(|r| r.trim().is_empty()),
        "{rows:?}"
    );
    assert!(rows.get(1).is_some_and(|r| r.contains("more")), "{rows:?}");
    assert!(
        rows.last().is_some_and(|r| r.contains("a-model")),
        "{rows:?}"
    );
}

#[test]
fn a_replys_table_is_fit_again_when_the_width_changes() {
    let (mut app, agent) = screen_app(100, 30);
    let table = "| Tool | What it did |\n| --- | --- |\n| read | Read the first five lines of \
                 the workspace manifest, which name the package and its edition |\n";
    crate::tests::say(&mut app, agent, Message::assistant(table));
    assert!(
        screen_rows(&app)
            .iter()
            .any(|row| row.contains("read   Read the first five lines of the workspace"))
    );
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(50, 30);
    app.update();
    let rows = screen_rows(&app);
    // Fit to 50 columns, the second column wraps in place, beside the first.
    let wrapped = rows.iter().find(|row| row.contains("manifest"));
    assert!(
        wrapped.is_some_and(|row| row.starts_with("       ")),
        "{rows:#?}"
    );
}

#[test]
fn the_inputs_keys_drop_from_the_end_on_a_narrow_screen() {
    let (mut app, _) = view_app_with(|app| {
        app.add_plugins(TuiPlugins);
    });
    app.insert_resource(TuiTestScreen::new(50, 12));
    app.update();
    let rows = screen_rows(&app);
    let keys = rows
        .get(rows.len().saturating_sub(3))
        .cloned()
        .unwrap_or_default();
    assert!(keys.trim().starts_with("Enter sends"), "{keys:?}");
    assert!(!keys.contains("@ files"), "{keys:?}");
}

#[test]
fn a_plain_theme_draws_no_color_at_all() {
    let (mut app, agent) = screen_app(80, 20);
    app.insert_resource(Theme::default().without_color());
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(Message::user("hello"));
        conversation.push(Message::assistant("# A heading\n\n`code` and **bold**"));
    }
    app.update();
    let screen = app.world().resource::<TuiTestScreen>();
    let colored = screen
        .buffer()
        .content
        .iter()
        .find(|cell| cell.fg != Color::Reset || cell.bg != Color::Reset);
    assert_eq!(colored, None);
    assert!(screen.rows().iter().any(|row| row.contains("A heading")));
}

/// A queued message's tab is spacing, as the transcript draws it.
#[test]
fn a_queued_messages_tab_is_spacing() {
    use rig_ecs::inbox::{DeliveryMode, Incoming, MessagePart};
    let mut message = Incoming::new("a\tb\n\tc", DeliveryMode::Queue);
    message.parts.push(MessagePart::Text("late result".into()));
    let mut lines = Vec::new();
    super::inbox_message(&message, &Theme::default(), &mut lines);
    let rows: Vec<String> = lines
        .iter()
        .flat_map(|line| crate::wrap::wrap(&line.line, 80))
        .map(|(row, _)| row.to_string())
        .collect();
    assert!(
        rows.iter()
            .any(|row| row.contains("after this turn: a    b"))
            && rows.iter().any(|row| row.contains("        c"))
            && rows.iter().any(|row| row.contains("late result")),
        "{rows:#?}"
    );
}

#[derive(Component)]
struct FillText(&'static str);

fn draw_fill_text(mut panels: Query<(&FillText, &mut crate::PanelCanvas)>) {
    for (fill, mut canvas) in &mut panels {
        let area = canvas.area();
        let row = fill.0.repeat(usize::from(area.width));
        let buf = canvas.buffer_mut();
        for y in area.top()..area.bottom() {
            buf.set_line(area.x, y, &Line::from(row.as_str()), area.width);
        }
    }
}

#[test]
fn a_cover_panel_takes_every_row_except_below_input_rows() {
    use bevy_app::PostUpdate;

    for below_height in [1u16, 2u16] {
        let (mut app, _) = screen_app(80, 24);
        app.add_systems(PostUpdate, draw_fill_text.in_set(crate::TuiSystems::Draw));
        let world = app.world_mut();
        let bar = world
            .spawn((
                FillText("B"),
                TuiPanel::new(Placement::BelowInput(Constraint::Length(below_height))),
            ))
            .id();
        let cover = world
            .spawn((FillText("C"), TuiPanel::new(Placement::Cover)))
            .id();
        app.update();

        let frame = app.world().resource::<TuiFrame>();
        assert_eq!(
            frame.area(cover),
            Some(Rect::new(0, 0, 80, 24 - below_height)),
            "cover area with {below_height} below rows: {frame:?}"
        );
        assert_eq!(
            frame.area(bar),
            Some(Rect::new(0, 24 - below_height, 80, below_height)),
            "bar area with {below_height} below rows: {frame:?}"
        );

        let rows = screen_rows(&app);
        for y in 0..usize::from(24 - below_height) {
            assert_eq!(
                rows.get(y).map(String::as_str),
                Some("C".repeat(80).as_str()),
                "row {y} should be covered"
            );
        }
        for y in usize::from(24 - below_height)..24 {
            assert_eq!(
                rows.get(y).map(String::as_str),
                Some("B".repeat(80).as_str()),
                "below-input row {y} must remain visible"
            );
        }
    }
}

#[test]
fn corner_and_over_panels_draw_above_a_cover_panel_whatever_the_spawn_order() {
    use bevy_app::PostUpdate;

    for cover_first in [true, false] {
        let (mut app, _) = screen_app(80, 24);
        app.add_systems(PostUpdate, draw_fill_text.in_set(crate::TuiSystems::Draw));
        let world = app.world_mut();
        let corner_panel = TuiPanel::new(Placement::Corner {
            width: Constraint::Length(12),
            height: Constraint::Length(4),
        });
        let over_panel = TuiPanel::new(Placement::Over {
            width: Constraint::Length(10),
            height: Constraint::Length(3),
        });
        let (corner, over);
        if cover_first {
            world.spawn((FillText("C"), TuiPanel::new(Placement::Cover)));
            corner = world.spawn((FillText("K"), corner_panel)).id();
            over = world.spawn((FillText("O"), over_panel)).id();
        } else {
            corner = world.spawn((FillText("K"), corner_panel)).id();
            over = world.spawn((FillText("O"), over_panel)).id();
            world.spawn((FillText("C"), TuiPanel::new(Placement::Cover)));
        }
        app.update();

        let frame = app.world().resource::<TuiFrame>();
        let corner_area = frame.area(corner).unwrap_or_default();
        let over_area = frame.area(over).unwrap_or_default();
        assert!(!corner_area.is_empty());
        assert!(!over_area.is_empty());

        let buffer = app.world().resource::<TuiTestScreen>().buffer();
        let corner_cell = buffer
            .cell(Position::new(corner_area.x, corner_area.y))
            .map(ratatui::buffer::Cell::symbol);
        let over_cell = buffer
            .cell(Position::new(over_area.x, over_area.y))
            .map(ratatui::buffer::Cell::symbol);
        assert_eq!(
            corner_cell,
            Some("K"),
            "corner must draw above cover (cover_first={cover_first})"
        );
        assert_eq!(
            over_cell,
            Some("O"),
            "over must draw above cover (cover_first={cover_first})"
        );
    }
}

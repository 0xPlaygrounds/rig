use rig_harness::prelude::*;
use rig_harness_test_support::{MemoryStore, app_on, first_agent};

use rig_tui::ratatui::style::Color;

use super::*;

/// The kernel and the welcome on a fresh session, after its first frame,
/// with its agent.
fn start() -> (App, Option<Entity>) {
    let (mut app, _) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, WelcomePlugin));
    app.finish();
    app.update();
    let agent = first_agent(app.world_mut());
    (app, agent)
}

/// The welcome asides of `agent`'s conversation, with their ids.
fn welcomes(app: &App, agent: Option<Entity>) -> Vec<(AsideId, Aside)> {
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    let asides = conversation
        .into_iter()
        .flat_map(|conversation| conversation.asides());
    asides
        .filter(|(_, aside)| aside.kind == WELCOME)
        .map(|(id, aside)| (id, aside.clone()))
        .collect()
}

#[test]
fn the_main_agent_has_one_unsaved_welcome_kept_current() {
    let (mut app, agent) = start();
    let shown = welcomes(&app, agent);
    assert_eq!(shown.len(), 1, "{shown:?}");
    let Some((id, aside)) = shown.first() else {
        return;
    };
    assert!(!aside.saved && aside.after.is_none());
    let says: Option<Welcome> = serde_json::from_value(aside.value.clone()).ok();
    assert_eq!(
        says.as_ref().map(|says| says.version.as_str()),
        Some(env!("CARGO_PKG_VERSION"))
    );

    app.insert_resource(ProjectRoot("/work/parser".into()));
    app.update();
    app.update();
    let shown = welcomes(&app, agent);
    assert_eq!(shown.len(), 1, "{shown:?}");
    let Some((again, aside)) = shown.first() else {
        return;
    };
    // Replaced in its place, not added again.
    assert_eq!(again, id);
    let says: Option<Welcome> = serde_json::from_value(aside.value.clone()).ok();
    assert_eq!(
        says.map(|says| says.directory).as_deref(),
        Some("/work/parser")
    );
}

#[cfg(feature = "tui")]
#[test]
fn the_welcome_is_the_mark_beside_the_version_and_directory() {
    let says = Welcome {
        version: "1.2.3".to_owned(),
        directory: "~/code/rig".to_owned(),
    };
    let aside = Aside::new(
        WELCOME,
        Author::plugin(PLUGIN),
        serde_json::to_value(&says).unwrap_or_default(),
    );
    let (mut app, agent) = start();
    let id = agent
        .and_then(|agent| app.world_mut().get_mut::<Conversation>(agent))
        .map(|mut conversation| conversation.add_aside(aside.clone()));
    let Some(id) = id else {
        return;
    };
    let theme = rig_tui::Theme::on((0x1c, 0x1c, 0x1c), true);
    let rows = |theme| -> Vec<String> {
        let aside = aside.clone();
        let lines = tui::lines(&rig_tui::AsideRender { id, aside, theme });
        lines.iter().map(ToString::to_string).collect()
    };
    assert_eq!(
        rows(theme),
        [
            " ▌▖ ▌▖ ▌▖  ▗▐ ▗▐ ▗▐",
            " ▌█ ▌█ ▌█  █▐ █▐ █▐   rig v1.2.3",
            " ▌█ ▌█ ▌█  █▐ █▐ █▐   ~/code/rig",
            " ▌█ ▌█ ▌█  █▐ █▐ █▐",
            " ▌▘ ▌▘ ▌▘  ▝▐ ▝▐ ▝▐",
            "",
        ]
    );
    // With no colors a half cell would leave a hole in the blade.
    let plain = rows(theme.without_color());
    assert_eq!(
        plain.first().map(String::as_str),
        Some(" █▖ █▖ █▖  ▗█ ▗█ ▗█")
    );
}

/// The blades' bodies are the logo's greens, darker outward, the same on
/// both sides, and other ones on a light terminal.
#[cfg(feature = "tui")]
#[test]
fn the_mark_has_the_logos_colors() {
    let bodies = |background, truecolor| -> Vec<Color> {
        let theme = rig_tui::Theme::on(background, truecolor);
        let spans = tui::mark(1, &theme, None);
        let bodies = spans.iter().filter(|span| span.content == "█");
        bodies.filter_map(|span| span.style.fg).collect()
    };
    let (outer, middle, inner) = (
        Color::Rgb(42, 107, 56),
        Color::Rgb(28, 138, 28),
        Color::Rgb(0, 181, 18),
    );
    assert_eq!(
        bodies((0x1c, 0x1c, 0x1c), true),
        [outer, middle, inner, inner, middle, outer]
    );
    assert_eq!(
        bodies((0xfa, 0xfa, 0xfa), true).first(),
        Some(&Color::Rgb(24, 67, 31))
    );
    assert_eq!(
        bodies((0x1c, 0x1c, 0x1c), false).first(),
        Some(&Color::Indexed(22))
    );
}

/// The welcome on a terminal view's test screen, with activity and, when
/// `animated`, the working animation, after its first frame, with its
/// agent shown.
#[cfg(feature = "tui")]
fn on_screen(width: u16, animated: bool) -> (App, Option<Entity>) {
    let (mut app, _) = app_on(&MemoryStore::default());
    app.insert_resource(rig_tui::TuiTestScreen::new(width, 30));
    rig_harness_test_support::tui_view(&mut app);
    app.insert_resource(ProjectRoot("/work/a project/with a long/path to it".into()))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            WelcomePlugin,
            crate::activity::ActivityPlugin,
        ));
    if animated {
        app.add_plugins(crate::activity::animation::WorkingAnimationPlugin);
        crate::activity::animation::animate(&mut app);
    }
    app.finish();
    app.update();
    let agent = first_agent(app.world_mut());
    app.world_mut()
        .resource_mut::<rig_harness::main_agent::ShownAgent>()
        .0 = agent;
    (app, agent)
}

/// Steps Bevy's real clock by `after`, runs a frame, and returns the
/// colors of the blades in each of the mark's rows on screen.
#[cfg(feature = "tui")]
fn mark_colors(app: &mut App, after: std::time::Duration) -> Vec<Option<Vec<Color>>> {
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .update_with_duration(after);
    app.update();
    let buffer = app.world().resource::<rig_tui::TuiTestScreen>().buffer();
    let area = buffer.area;
    let rows: Vec<Vec<_>> = (area.top()..area.bottom())
        .map(|y| {
            let cells = (area.left()..area.right()).filter_map(|x| buffer.cell((x, y)));
            cells.collect()
        })
        .collect();
    let first = rows.iter().position(|row| {
        let text: String = row.iter().map(|cell| cell.symbol()).collect();
        text.starts_with(" ▌▖ ▌▖ ▌▖")
    });
    // The mark's rows, whatever a wrapped line beside them puts between.
    let blades = rows.iter().skip(first.unwrap_or(rows.len()));
    let blades = blades.filter(|row| row.get(1).is_some_and(|cell| cell.symbol() == "▌"));
    let mark = |row: &Vec<&rig_tui::ratatui::buffer::Cell>| -> Option<Vec<Color>> {
        Some(row.get(1..19)?.iter().map(|cell| cell.fg).collect())
    };
    let mut colors: Vec<_> = blades.map(mark).collect();
    colors.resize(tui::ROWS, None);
    colors
}

#[cfg(feature = "tui")]
#[test]
fn the_mark_pulses_while_the_agent_works_and_rests_when_idle() {
    pulses_while_working(100);
}

#[cfg(feature = "tui")]
#[test]
fn the_whole_mark_pulses_when_the_line_beside_it_wraps() {
    // Too narrow for the directory beside the mark.
    pulses_while_working(40);
}

#[cfg(feature = "tui")]
#[test]
fn without_the_animation_the_mark_stays_still_while_the_agent_works() {
    let (mut app, agent) = on_screen(100, false);
    assert!(agent.is_some(), "the session has its agent");
    let Some(agent) = agent else {
        return;
    };
    let still = mark_colors(&mut app, crate::activity::animation::STEP);
    assert!(still.iter().all(Option::is_some), "{still:?}");
    app.world_mut().spawn(TurnOf(agent));
    for _ in 0..4 {
        assert_eq!(
            mark_colors(&mut app, crate::activity::animation::STEP),
            still
        );
    }
}

/// On a screen `width` columns wide, the whole mark is still while idle,
/// every row of it pulses while the agent works, and it rests again after.
#[cfg(feature = "tui")]
fn pulses_while_working(width: u16) {
    let (mut app, agent) = on_screen(width, true);
    assert!(agent.is_some(), "the session has its agent");
    let Some(agent) = agent else {
        return;
    };
    let still = mark_colors(&mut app, crate::activity::animation::STEP);
    assert!(
        still.iter().all(Option::is_some),
        "the whole mark is on screen: {still:?}"
    );
    assert_eq!(
        mark_colors(&mut app, crate::activity::animation::STEP),
        still
    );

    // A plugin's work for the agent, which runs until it has an outcome.
    let review = EffectRequest {
        kind: rig_harness::rig_core::effect::EffectKind::Custom {
            kind: "review".into(),
            payload: serde_json::Value::Null,
        },
        handler: None,
    };
    let review = app
        .world_mut()
        .spawn((review, ForAgent(agent), Name::new("reviewing")))
        .id();
    let colors: Vec<_> = (0..4)
        .map(|_| mark_colors(&mut app, crate::activity::animation::STEP))
        .collect();
    // Every row of the mark pulses, so the mark never looks split.
    for row in 0..tui::ROWS {
        let shown: Vec<_> = colors
            .iter()
            .map(|colors| colors.get(row).cloned().flatten())
            .collect();
        assert!(
            shown.iter().all(Option::is_some)
                && shown.iter().any(|color| Some(color) != still.get(row)),
            "row {row} of the mark stays on screen and pulses: {shown:?}"
        );
    }

    app.world_mut()
        .entity_mut(review)
        .insert(Outcome::custom("done"));
    mark_colors(&mut app, crate::activity::animation::STEP);
    assert_eq!(
        mark_colors(&mut app, crate::activity::animation::STEP),
        still
    );
}

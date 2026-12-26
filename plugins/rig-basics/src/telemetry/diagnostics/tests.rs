use bevy_app::ValidateParentHasComponentPlugin as ParentHas;
use bevy_log::{LogPlugin, error, info, warn};

use super::*;

/// Logs more warnings than are kept, an error about agent `a1` and an
/// info line, and spawns what makes Bevy warn (B0004): a `Name`d child of
/// an entity without a `Name`.
#[derive(Default)]
struct Noisy;

impl Plugin for Noisy {
    fn build(&self, app: &mut App) {
        app.add_plugins(ParentHas::<Name>::in_schedule(Update))
            .add_systems(Startup, |mut commands: Commands| {
                (0..MAX_DIAGNOSTICS).for_each(|n| warn!("warning {n}"));
                error!(agent = "a1", "about a1");
                info!("not kept");
                let parent = commands.spawn_empty().id();
                commands.spawn((Name::new("child"), ChildOf(parent)));
            });
    }
}

#[test]
fn warnings_and_errors_are_kept_tagged_and_bounded() {
    let mut app = App::new();
    let custom_layer = rig_harness::host::session::log_events;
    let log = LogPlugin {
        custom_layer,
        ..LogPlugin::default()
    };
    app.add_plugins((TaskPoolPlugin::default(), log, DiagnosticsPlugin));
    rig_harness::load::<Noisy>(&mut app, "rig-harness", "");
    app.update();
    let kept = &app.world().resource::<Diagnostics>().0;
    let newest: Vec<_> = kept
        .iter()
        .rev()
        .take(2)
        .map(|l| {
            (
                l.level,
                l.target.as_str(),
                l.message.split(':').next(),
                l.agent.as_deref(),
                l.plugin.as_deref(),
            )
        })
        .collect();
    let noisy = Some(std::any::type_name::<Noisy>());
    let bevy = (
        NoticeLevel::Warn,
        "bevy_app::hierarchy",
        Some("warning[B0004]"),
        None,
        None,
    );
    let own = (
        NoticeLevel::Error,
        module_path!(),
        Some("about a1"),
        Some("a1"),
        noisy,
    );
    assert_eq!(newest, [bevy, own]);
    let oldest = kept.front().map(|logged| logged.message.as_str());
    assert_eq!((kept.len(), oldest), (MAX_DIAGNOSTICS, Some("warning 2")));
}

/// A moved plugin is found by the module it is in now, and shown by its
/// settings name; a plugin at a crate's root holds only what no other does.
#[test]
fn a_warning_names_the_plugin_of_the_innermost_module() {
    let plugins = [
        "rig_basics::BasicCommandsPlugin",
        "rig_traffic::TrafficPlugin",
        "rig_tui::TuiPlugin",
        "rig_tui::WindowPlugin",
        "rig_fold::FoldPlugin",
        "rig_linear::LinearPlugin",
        "mine::MyPlugin",
    ];
    for (target, name) in [
        ("rig_basics::traffic", Some("rig_traffic::TrafficPlugin")),
        ("rig_basics", Some("rig_basics::BasicCommandsPlugin")),
        ("rig_tui::fold", Some("rig_fold::FoldPlugin")),
        ("rig_tui::view", Some("rig_tui::TuiPlugin")),
        ("rig_tui::window", Some("rig_tui::WindowPlugin")),
        (
            "rig_plugins::linear::send",
            Some("rig_linear::LinearPlugin"),
        ),
        ("rig_plugins", None),
        ("mine::inner", Some("mine::MyPlugin")),
        ("mines", None),
        ("bevy_app::hierarchy", None),
    ] {
        let found = owner(target, plugins.into_iter());
        assert_eq!(found.as_deref(), name, "{target}");
    }
}

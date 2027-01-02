//! The rig agent as the launcher builds it, with its default plugins, and
//! both of its windows: `--window`, rig-tui's, and `--servo`, this crate's.
//! The benchmark runs the two from this one program.
//!
//! With `RIG_SERVO_AGENTS=2` in a new session it starts a second agent.

use rig_harness::prelude::*;

fn main() -> AppExit {
    let mut app = App::new();
    app.set_error_handler(rig_harness::error::warn)
        .add_plugins((HeadlessPlugins, RigHarnessPlugins));
    rig_defaults_test_support::add_defaults(&mut app);
    app.add_plugins((rig_tui::WindowPlugin, rig_servo::ServoPlugin));
    if std::env::var("RIG_SERVO_AGENTS").is_ok_and(|agents| agents == "2") {
        app.add_systems(PostStartup, second);
    }
    rig_harness::run(app)
}

fn second(agents: Query<Entity, With<Agent>>, mut spawner: Spawner) {
    if let Ok(first) = agents.single() {
        let spec = AgentSpec {
            name: "reviewer".to_owned(),
            ..AgentSpec::default()
        };
        if let Err(refused) = spawner.spawn(Origin::Like(first), spec) {
            eprintln!("no second agent: {refused}");
        }
    }
}

//! Rig with a scripted agent 33 and its fox, for the tests to use as a person does: `fox --window`, or
//! in a terminal. It keeps what agent 33 was told and did in the file `RIG_FOX_TOLD`, as JSON.

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() -> rig_harness::prelude::AppExit {
    use std::path::PathBuf;

    use rig_computer_use::{COMPUTER_TOOL, ComputerPlugin, FoxPlugin};
    use rig_core::Model;
    use rig_harness::prelude::*;
    use rig_harness::rig_ecs::spawn::spawn;
    use rig_harness::roster::{ORCHESTRATOR_ID, RosterPlugin};
    use rig_harness_test_support::{
        Ended, ToolOutputs, calls, connect, first_agent, log_ended, log_tool_outputs, reply,
    };
    use serde_json::json;

    let answer = "Done, Zoë: you are unsubscribed from this newsletter, and from the two others \
                  they send.\n\nAnything else?";
    let computer = |id: &str, args| calls(id, COMPUTER_TOOL, args);
    let model = Model::from_stream_turns([
        computer("look", json!({"action": "look"})),
        reply(answer),
        computer("again", json!({"action": "look"})),
        computer("long", json!({"action": "type", "text": "x".repeat(4_000)})),
        reply("Never said."),
    ]);
    let mut app = App::new();
    app.add_plugins((
        HeadlessPlugins,
        RigHarnessPlugins,
        RosterPlugin,
        rig_tui::TuiPlugin,
    ));
    #[cfg(target_os = "linux")]
    app.add_plugins(rig_tui::WindowPlugin);
    // Without her, to compare what she costs.
    if std::env::var_os("RIG_NO_FOX").is_none() {
        app.add_plugins(FoxPlugin);
    }
    app.add_plugins(ComputerPlugin)
        .init_resource::<Ended>()
        .init_resource::<ToolOutputs>()
        .add_observer(log_ended)
        .add_observer(log_tool_outputs)
        .add_systems(Update, move |world: &mut World, mut made: Local<bool>| {
            if *made || first_agent(world).is_none() {
                return;
            }
            *made = true;
            let spec = AgentSpec {
                name: "orchestrator".into(),
                id: Some(ORCHESTRATOR_ID.clone()),
                ..Default::default()
            };
            if let (Ok(agent), Some(model)) = (spawn(world, Origin::Root, spec), connect(&model)) {
                world.entity_mut(agent).insert(model);
            }
        })
        .add_systems(
            Last,
            |agents: Query<(&AgentId, &Conversation)>,
             ended: Res<Ended>,
             outputs: Res<ToolOutputs>,
             mut before: Local<String>| {
                let mut agents = agents.iter();
                let agent = agents.find(|(id, _)| **id == *ORCHESTRATOR_ID);
                let said = agent.into_iter().flat_map(|(_, all)| all.entries());
                let said: Vec<String> = said.filter_map(|entry| entry.message.rag_text()).collect();
                let ended: Vec<String> = ended.0.iter().map(|end| format!("{end:?}")).collect();
                let now = json!({"said": said, "ended": ended, "outputs": outputs.0}).to_string();
                let Some(told) = std::env::var_os("RIG_FOX_TOLD").map(PathBuf::from) else {
                    return;
                };
                if *before != now {
                    // Whole at once, for the test never to read half of it.
                    let new = told.with_extension("new");
                    if std::fs::write(&new, &now).is_ok() && std::fs::rename(new, told).is_ok() {
                        *before = now;
                    }
                }
            },
        );
    rig_harness::run(app)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() {}

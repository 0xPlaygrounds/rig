//! Rig with a scripted agent 33 and its fox, for the tests to use as a person does: `fox --window`, or
//! in a terminal. It keeps what agent 33 was told and did, what is in Rig's input and why Rig ends in the
//! file `RIG_FOX_TOLD`, as JSON.

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() -> rig_harness::prelude::AppExit {
    use std::path::PathBuf;
    use std::sync::mpsc::channel;
    use std::time::Instant;

    use rig_computer_use::{COMPUTER_TOOL, ComputerPlugin, FoxPlugin};
    use rig_core::Model;
    use rig_harness::prelude::*;
    use rig_harness::rig_ecs::spawn::spawn;
    use rig_harness::roster::{ORCHESTRATOR_ID, RosterPlugin};
    use rig_harness_test_support::{
        Ended, ToolOutputs, calls, connect, first_agent, hold_turn_calls, log_ended,
        log_tool_outputs, reply,
    };
    use serde_json::json;

    let begun = Instant::now();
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
    app.add_plugins(rig_tui::WindowPlugin);
    // Its first agent never has an answer, and each agent keeps its draft, as with agent 33's voice.
    let holds = std::env::var_os("RIG_FOX_HOLDS").is_some();
    if holds {
        app.init_resource::<rig_tui::AgentPositions>()
            .add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    }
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
            if holds
                && let (Some(agent), Some(model)) =
                    (first_agent(world), connect(&Model::text("Never said.")))
            {
                world.entity_mut(agent).insert(model);
            }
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
            (|agents: Query<(&AgentId, &Conversation)>,
              ended: Res<Ended>,
              outputs: Res<ToolOutputs>,
              input: Query<&rig_tui::Editor, With<rig_tui::MainEditor>>,
              size: Res<rig_tui::TerminalSize>,
              ends: Option<Res<ExitReason>>,
              mut before: Local<String>| {
                let mut agents = agents.iter();
                let agent = agents.find(|(id, _)| **id == *ORCHESTRATOR_ID);
                let said = agent.into_iter().flat_map(|(_, all)| all.entries());
                let said: Vec<String> = said.filter_map(|entry| entry.message.rag_text()).collect();
                let ended: Vec<String> = ended.0.iter().map(|end| format!("{end:?}")).collect();
                let input: String = input.iter().map(|input| input.text()).collect();
                let now = json!({
                    "said": said,
                    "ended": ended,
                    "outputs": outputs.0,
                    "input": input,
                    "columns": size.0.width,
                    "ends": ends.map(|ends| format!("{:?}", *ends)),
                })
                .to_string();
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
            })
            .after(OnAppExitSystems),
        );
    // Fails once she is there and this file is, for what a failure leaves of the terminal.
    if let Some(file) = std::env::var_os("RIG_FOX_FAILS").map(PathBuf::from) {
        app.add_systems(Update, move || {
            assert!(!file.exists(), "a failure that was asked for");
        });
    }
    // How soon Rig has its first frame, and the longest it keeps from another while it starts, which is
    // what the person feels. For ten seconds only: asking for frames keeps it awake.
    if let Some(file) = std::env::var_os("RIG_FOX_STALLS").map(PathBuf::from) {
        let (tell, frames) = channel::<()>();
        let frames = std::sync::Mutex::new(Some(frames));
        app.add_systems(First, move |wake: Res<Wake>| {
            tell.send(()).ok();
            let taken = frames.lock().ok().and_then(|mut frames| frames.take());
            let Some(frames) = taken else {
                return;
            };
            let (first, wake, file) = (begun.elapsed(), wake.clone(), file.clone());
            std::thread::spawn(move || {
                let (since, mut longest) = (Instant::now(), Duration::ZERO);
                let mut stalls = Vec::new();
                while since.elapsed() < Duration::from_secs(10) {
                    frames.try_iter().for_each(drop);
                    let asked = Instant::now();
                    wake.wake();
                    if frames.recv().is_err() {
                        return;
                    }
                    let took = asked.elapsed();
                    longest = longest.max(took);
                    if took > Duration::from_millis(100) {
                        stalls.push(format!("{took:.0?} at {:.0?}", begun.elapsed()));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                let told = format!(
                    "first frame {first:.0?}, longest stall {longest:.0?} of {}",
                    stalls.join(", ")
                );
                std::fs::write(file, told).ok();
            });
        });
    }
    rig_harness::run(app)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() {}

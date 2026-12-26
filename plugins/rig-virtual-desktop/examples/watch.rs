//! Rig's window beside an agent's desktop, with a scripted model: `watch --window`. CI takes
//! pictures of it.

#[cfg(target_os = "linux")]
fn main() -> rig_harness::prelude::AppExit {
    use rig_core::Model;
    use rig_harness::prelude::*;
    use rig_harness_test_support::{calls, connect, first_agent, reply};
    use rig_tui::{TuiPlugin, WindowPlugin};
    use rig_virtual_desktop::{VIRTUAL_DESKTOP_TOOL, VirtualDesktopPlugin};
    use serde_json::json;

    let line = "for c in 1 2 3 4 5 6; do printf \"\\033[4${c}m %60s \\033[0m\\n\" \"line $c\"; sleep .3; done\n";
    let model = Model::from_stream_turns([
        calls(
            "a",
            VIRTUAL_DESKTOP_TOOL,
            json!({"action": "open", "argv": ["foot"]}),
        ),
        calls(
            "b",
            VIRTUAL_DESKTOP_TOOL,
            json!({"action": "type", "text": line, "wait_ms": 2000}),
        ),
        reply("I ran it on my own desktop. *You* can see it **live** beside this text."),
    ]);
    let mut app = App::new();
    app.add_plugins((
        HeadlessPlugins,
        RigHarnessPlugins,
        TuiPlugin,
        WindowPlugin,
        VirtualDesktopPlugin,
    ))
    .add_systems(Update, move |world: &mut World, mut told: Local<bool>| {
        let Some(agent) = first_agent(world).filter(|_| !*told) else {
            return;
        };
        *told = true;
        if let Some(model) = connect(&model) {
            world.entity_mut(agent).insert(model);
        }
        world.trigger(Deliver::new(
            agent,
            "Try your desktop.",
            DeliveryMode::Queue,
        ));
    });
    rig_harness::run(app)
}

#[cfg(not(target_os = "linux"))]
fn main() {}

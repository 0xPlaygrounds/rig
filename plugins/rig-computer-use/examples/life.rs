//! Native window lifetime probe driven by scripts/window-life.py.
use std::{fs, path::PathBuf};

use bevy::window::{PrimaryWindow, RawHandleWrapper, Window, WindowCloseRequested};
use bevy::winit::WINIT_WINDOWS;
use rig_computer_use::FoxPlugin;
use rig_core::Model;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_harness_test_support::{connect, first_agent, reply};
use rig_tui::{Editor, MainEditor, TuiPlugin, WindowPlugin};

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins, TuiPlugin, WindowPlugin));
    if std::env::var_os("FOX").is_some() {
        app.add_plugins(FoxPlugin);
    }
    let root = PathBuf::from(std::env::var_os("RIG_LIFE").unwrap_or_default());
    let model = Model::from_stream_turns((1..=20).map(|i| reply(&format!("answer{i:02}"))));
    let mut worker = None;
    let mut original = None;
    let mut last = String::new();
    let mut old = None;
    let request = root.join("request");
    app.add_systems(Startup, move |wake: Res<Wake>| {
        let wake = (*wake).clone();
        let request = request.clone();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                if request.exists() {
                    wake.wake();
                }
            }
        });
    });
    app.add_systems(Update, move |world: &mut World| {
        if worker.is_none() {
            let Some(id) = first_agent(world) else { return };
            let Some(connection) = connect(&model) else {
                return;
            };
            world.entity_mut(id).insert(connection);
            world.insert_resource(ShownAgent(Some(id)));
            worker = Some(id);
        }
        let Some(agent) = worker else { return };
        let mut windows =
            world.query::<(Entity, &Window, Has<PrimaryWindow>, Has<RawHandleWrapper>)>();
        let mut primary = None;
        let mut fox = false;
        for (entity, window, main, ready) in windows.iter(world) {
            if main && ready {
                primary = Some(entity);
                original.get_or_insert_with(|| window.clone());
            }
            if window.title == "fox" && ready {
                fox = true;
            }
        }
        let removed =
            old.is_some_and(|id| WINIT_WINDOWS.with_borrow(|all| all.get_window(id).is_none()));
        let mut editors = world.query_filtered::<&Editor, With<MainEditor>>();
        let input: String = editors.iter(world).map(|editor| editor.text()).collect();
        let answers = world
            .get::<Conversation>(agent)
            .into_iter()
            .flat_map(|all| all.entries())
            .filter_map(|e| match e.message.as_ref() {
                rig_core::completion::Message::Assistant(reply) => Some(reply.text()),
                _ => None,
            })
            .filter(|s| s.starts_with("answer"))
            .collect::<Vec<_>>();
        let now = serde_json::json!({
           "primary":primary.map(|e|format!("{e:?}")), "fox":fox,
           "removed":removed,"input":input,"answers":answers,"agent":format!("{agent:?}")
        })
        .to_string();
        if last != now {
            let temp = root.join("new");
            if fs::write(&temp, &now).is_ok() && fs::rename(temp, root.join("report")).is_ok() {
                last = now;
            }
        }
        let file = root.join("request");
        let Ok(action) = fs::read_to_string(&file) else {
            return;
        };
        if fs::remove_file(file).is_err() {
            return;
        }
        match action.as_str() {
            "close" => {
                if let Some(window) = primary {
                    old = Some(window);
                    world.write_message(WindowCloseRequested { window });
                }
            }
            "open" => {
                if let Some(window) = original.clone() {
                    world.spawn((window, PrimaryWindow));
                }
            }
            "exit" => {
                world.write_message(AppExit::Success);
            }
            _ => world.trigger(Deliver::new(agent, action, DeliveryMode::Steer)),
        }
    });
    rig_harness::run(app)
}

//! Native window lifetime probe driven by scripts/window-life.py.
use std::{fs, path::PathBuf};

use bevy::prelude::{Assets, Font, Image};
use bevy::render::{Render, RenderApp, renderer::RenderInstance};
use bevy::window::{RawHandleWrapper, Window, WindowCloseRequested};
use bevy::winit::WINIT_WINDOWS;
use rig_computer_use::FoxPlugin;
use rig_core::Model;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_harness_test_support::{connect, first_agent, reply};
use rig_tui::{Editor, MainEditor, TuiPlugin, WindowPlugin};
use std::sync::atomic::{AtomicBool, Ordering};

static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FOX_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STILL_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAW_CLOSED: AtomicBool = AtomicBool::new(false);
static SAMPLE: AtomicBool = AtomicBool::new(false);
struct Counts;
impl bevy::app::Plugin for Counts {
    fn build(&self, _: &mut App) {}
    fn finish(&self, app: &mut App) {
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.add_systems(Render, |instance: Res<RenderInstance>| {
                if SAMPLE.swap(false, Ordering::Relaxed)
                    && let Some(r) = instance.generate_report()
                {
                    println!(
                        "GPU surfaces={} textures={} views={} buffers={}",
                        r.surfaces.num_kept_from_user,
                        r.hub.textures.num_kept_from_user,
                        r.hub.texture_views.num_kept_from_user,
                        r.hub.buffers.num_kept_from_user
                    );
                }
            });
        }
    }
}

fn main() -> AppExit {
    let mut app = App::new();
    app.add_observer(|seen: On<rig_tui::WindowPresence>| {
        if matches!(seen.event(), rig_tui::WindowPresence::Closed) {
            SAW_CLOSED.store(true, Ordering::Relaxed);
        }
    });
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins, TuiPlugin, WindowPlugin));
    if std::env::var_os("FOX").is_some() {
        app.add_plugins(FoxPlugin);
    }
    app.add_plugins((
        Counts,
        rig_basics::BasicCommandsPlugin,
        rig_basics::reload::ReloadPlugin,
    ));
    app.add_systems(
        PostUpdate,
        (|| {
            DRAWS.fetch_add(1, Ordering::Relaxed);
        })
        .in_set(rig_tui::TuiSystems::Draw),
    );
    let stock = std::env::var_os("STOCK").is_some();
    let mut frames = 0u64;
    // Her eyes use different sprite rectangles for open and shut.
    let mut sprites = std::collections::HashMap::new();
    app.add_systems(
        Last,
        move |cameras: Query<&bevy::prelude::Camera>,
              images: Query<(Entity, &bevy::prelude::ImageNode)>| {
            let mut changed = false;
            for (entity, image) in &images {
                changed |= sprites.insert(entity, image.rect) != Some(image.rect);
            }
            if cameras
                .iter()
                .any(|camera| camera.order == 1 && camera.is_active)
            {
                FOX_DRAWS.fetch_add(1, Ordering::Relaxed);
                if !changed {
                    STILL_DRAWS.fetch_add(1, Ordering::Relaxed);
                }
            }
        },
    );
    let root = PathBuf::from(std::env::var_os("RIG_LIFE").unwrap_or_default());
    let model = Model::from_stream_turns((1..=100).map(|i| reply(&format!("answer{i:02}"))));
    let mut worker = None;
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
        frames += 1;
        if stock {
            for mut window in world.query::<&mut Window>().iter_mut(world) {
                if window.title == "fox" && !window.visible {
                    window.visible = true;
                }
            }
        }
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
        let picker = world.query::<(Entity, &Picker)>().iter(world)
            .find(|(_, p)| p.title.starts_with("Keep Rig running"))
            .map(|(e,_)|e);
        let question = picker.and_then(|e| world.get::<Picker>(e)).map(|p| {
            serde_json::json!([p.title,p.body,p.selected,p.items.iter().map(|i|&i.label).collect::<Vec<_>>()])
        });
        let mut windows =
            world.query::<(Entity, &Window, Has<rig_tui::RigWindow>, Has<RawHandleWrapper>)>();
        let mut primary = None;
        let mut fox = false;
        for (entity, window, main, ready) in windows.iter(world) {
            if window.title == "rig" && main && ready {
                primary = Some(entity);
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
            .filter_map(|e| match e.message {
                rig_core::completion::Message::Assistant(reply) => Some(reply.text()),
                _ => None,
            })
            .filter(|s| s.starts_with("answer"))
            .collect::<Vec<_>>();
        let now = serde_json::json!({
           "pid":std::process::id(), "session":std::env::var("RIG_SESSION").ok(), "asking":picker.is_some(), "question":question,
           "draws":DRAWS.load(Ordering::Relaxed), "front":picker.is_some_and(|e| world.get::<rig_tui::PickerInput>(e).is_some()),
           "primary":primary.map(|e|format!("{e:?}")), "fox":fox,
           "saw_closed":SAW_CLOSED.load(Ordering::Relaxed),
           "removed":removed,"input":input,"answers":answers,"agent":format!("{agent:?}")
        })
        .to_string();
        if last != now {
            println!("frame {frames}");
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
            "sample" => {
                let counts = format!("{frames} {} {} {}", FOX_DRAWS.load(Ordering::Relaxed), DRAWS.load(Ordering::Relaxed), STILL_DRAWS.load(Ordering::Relaxed));
                let _ = fs::write(root.join("counts"), counts);
                SAMPLE.store(true, Ordering::Relaxed);
                println!(
                    "ASSETS images={} fonts={} windows={} frames={frames}",
                    world.resource::<Assets<Image>>().len(),
                    world.resource::<Assets<Font>>().len(),
                    windows.iter(world).count()
                );
                world.resource::<Wake>().wake();
            }
            "picker" => {
                world.spawn(Picker::new("Other picker").item("Wait", ""));
            }
            "close" | "double-close" => {
                println!("closing at {frames}");
                if let Some(window) = primary {
                    old = Some(window);
                    world.write_message(WindowCloseRequested { window });
                    if action == "double-close" {
                        world.write_message(WindowCloseRequested { window });
                    }
                }
            }
            "enter" | "quit" | "esc" => {
                use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
                let keys: &[KeyCode] = match action.as_str() {
                    "enter" => &[KeyCode::Enter],
                    "quit" => &[KeyCode::Down, KeyCode::Enter],
                    _ => &[KeyCode::Esc],
                };
                for &key in keys {
                    let event = Event::Key(KeyEvent::new(key, KeyModifiers::NONE));
                    world.resource_mut::<rig_tui::PendingInput>().0.push(rig_tui::KeyInput::Event(event));
                }
                world.resource::<Wake>().wake();
            }
            "exit" => {
                world.write_message(AppExit::Success);
            }
            _ => world.trigger(Deliver::new(agent, action, DeliveryMode::Steer)),
        }
    });
    rig_harness::run(app)
}

//! The fox drawn by Bevy's renderer into images, where `RIG_DESKTOP` says there is a graphics card or
//! what stands for one, and kept in `RIG_DESKTOP_SEEN`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use bevy::DefaultPlugins;
use bevy::app::{PluginGroup, PluginsState, TaskPoolPlugin};
use bevy::asset::Handle;
use bevy::camera::ImageRenderTarget;
use bevy::diagnostic::FrameCountPlugin;
use bevy::render::RenderPlugin;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::TextureUsages;
use bevy::render::settings::{WgpuSettings, WgpuSettingsPriority};
use bevy::time::TimePlugin;
use bevy::window::{ExitCondition, WindowPlugin};
use bevy::winit::WinitPlugin;

use super::*;
use crate::act::png;
use crate::screen::lock;

struct Drawn {
    app: App,
    window: Entity,
    target: Handle<Image>,
    size: UVec2,
}

impl Drawn {
    fn new(scale: f32) -> Self {
        let mut app = App::new();
        let window = WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..Default::default()
        };
        let render = RenderPlugin {
            render_creation: WgpuSettings {
                priority: WgpuSettingsPriority::WebGPU,
                ..Default::default()
            }
            .into(),
            ..Default::default()
        };
        app.add_plugins((
            TaskPoolPlugin::default(),
            FrameCountPlugin,
            TimePlugin,
            rig_harness::windowed(DefaultPlugins.set(window).set(render))
                .disable::<WinitPlugin>()
                .disable::<PipelinedRenderingPlugin>(),
        ))
        .add_message::<Did>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .insert_resource(Shown(look(Mood::Resting, Beside::Nothing)));
        while app.plugins_state() == PluginsState::Adding {
            bevy_tasks::tick_global_task_pools_on_main_thread();
        }
        if !app.is_plugin_added::<TuiSurfacePlugin>() {
            app.add_plugins(TuiSurfacePlugin);
        }
        add(&mut app);
        bind(app.world_mut());
        app.finish();
        app.cleanup();

        let size = (Vec2::from(WINDOW) * scale).as_uvec2();
        let mut image =
            Image::new_target_texture(size.x, size.y, TextureFormat::Bgra8UnormSrgb, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let world = app.world_mut();
        let target = world.resource_mut::<Assets<Image>>().add(image);
        let window = her_window(world, scale, IVec2::new(800, 900));
        world.flush();
        let camera = world.query_filtered::<Entity, With<Camera>>().single(world);
        if let Ok(camera) = camera {
            world
                .entity_mut(camera)
                .insert(RenderTarget::Image(ImageRenderTarget {
                    handle: target.clone(),
                    scale_factor: scale,
                }));
        }
        Self {
            app,
            window,
            target,
            size,
        }
    }

    fn active(&mut self) -> bool {
        let world = self.app.world_mut();
        let mut cameras = world.query::<&Camera>();
        cameras.iter(world).any(|camera| camera.is_active)
    }

    /// Runs so many frames, each of which leaves the renderer some time; in how many she was drawn.
    fn frames(&mut self, frames: u32) -> usize {
        let drawn = (0..frames).filter(|_| {
            self.app.update();
            std::thread::sleep(Duration::from_millis(2));
            self.active()
        });
        drawn.count()
    }

    fn show(&mut self, look: Look, frames: u32) {
        self.app.world_mut().resource_mut::<Shown>().0 = look;
        self.frames(frames);
    }

    /// What is in the image, in frames that need not draw her.
    fn read(&mut self) -> Vec<u8> {
        let read = Arc::new(Mutex::new(None));
        let kept = read.clone();
        let reader = self
            .app
            .world_mut()
            .spawn(Readback::texture(self.target.clone()))
            .observe(move |done: On<ReadbackComplete>| {
                lock(&kept).get_or_insert_with(|| done.data.clone());
            })
            .id();
        for _ in 0..500 {
            self.frames(1);
            if let Some(pixels) = lock(&read).take() {
                self.app.world_mut().despawn(reader);
                // Each row is as long as the graphics card copies them.
                let row = self.size.x as usize * 4;
                let rows = pixels.chunks_exact(row.next_multiple_of(256));
                return rows.flat_map(|all| all.iter().take(row).copied()).collect();
            }
        }
        Vec::new()
    }
}

/// `pixels` as a screen shows them, before a desktop of light and dark squares.
fn before_a_desktop(pixels: &[u8], width: usize) -> Vec<u8> {
    let pixels = pixels.as_chunks::<4>().0.iter().enumerate();
    pixels
        .flat_map(|(at, [blue, green, red, alpha])| {
            let light = (at / width / 14 + at % width / 14).is_multiple_of(2);
            let back = if light { 205 } else { 60 };
            let behind = back * (255 - u32::from(*alpha)) / 255;
            [*blue, *green, *red, 255].map(|part| (u32::from(part) + behind).min(255) as u8)
        })
        .collect()
}

#[test]
fn she_looks_like_a_fox_in_every_mood() {
    if std::env::var_os("RIG_DESKTOP").is_none() {
        println!("skipped: RIG_DESKTOP=required draws her");
        return;
    }
    let long = "Done, Zoë: you are unsubscribed from this newsletter, and from the two others they \
                send. Anything else?";
    // Told once every sheet is kept to look at.
    let mut wrong = Vec::new();
    for scale in [1.0, 1.5, 2.0] {
        let mut fox = Drawn::new(scale);
        // The graphics card's programs are made meanwhile.
        fox.frames(300);
        assert_eq!(fox.frames(50), 0, "drawn at rest, at scale {scale}");
        let mut sheet = Vec::new();
        let width = fox.size.x as usize;
        let mut seen = |fox: &mut Drawn, what: &str| {
            let pixels = fox.read();
            assert_eq!(pixels.len(), width * fox.size.y as usize * 4, "{what}");
            // Only where her head is: the box beside her has an edge of the same colour.
            let within = |at: usize| {
                let x = (at % width) as f32 / scale;
                (head().min.x..head().max.x).contains(&x)
            };
            let pixel = pixels.as_chunks::<4>().0.iter().enumerate();
            let fur = pixel.filter(|(at, pixel)| within(*at) && **pixel == [58, 112, 226, 255]);
            let dots = fur.count() as f32 / (scale * 2.0).round().powi(2);
            if !(60.0..140.0).contains(&dots) {
                wrong.push(format!("{what} at scale {scale}: {dots} of fur"));
            }
            sheet.extend(before_a_desktop(&pixels, width));
        };
        for mood in Mood::ALL {
            let mut look = look(mood, Beside::Nothing);
            look.number = (mood == Mood::Acting).then_some(7);
            fox.show(look, 3);
            seen(&mut fox, &format!("{mood:?}"));
        }
        fox.show(look(Mood::Resting, Beside::Nothing), 3);
        fox.show(look(Mood::Resting, Beside::Line), 5);
        seen(&mut fox, "an empty line");
        for c in "Unsubscribe me from ça, Zoë".chars() {
            let text = c.to_string();
            let input = KeyboardInput {
                key_code: KeyCode::KeyQ,
                logical_key: Key::Character(text.as_str().into()),
                state: ButtonState::Pressed,
                text: Some(text.as_str().into()),
                repeat: false,
                window: fox.window,
            };
            fox.app.world_mut().write_message(WindowEvent::from(input));
        }
        fox.frames(5);
        seen(&mut fox, "a line");
        fox.show(look(Mood::Resting, Beside::Said(long.to_owned())), 5);
        seen(&mut fox, "a long answer");
        if let Some(mut window) = fox.app.world_mut().get_mut::<Window>(fox.window) {
            window.position = WindowPosition::At(IVec2::new((-400.0 * scale) as i32, 0));
        }
        fox.show(look(Mood::Resting, Beside::Said("On it. 狐".to_owned())), 5);
        seen(&mut fox, "a short answer at the left of the screen");

        let high = sheet.len() / 4 / width.max(1);
        let sheet = png(&sheet, [width as u32, high as u32]).unwrap_or_default();
        assert!(!sheet.is_empty());
        if let Some(folder) = std::env::var_os("RIG_DESKTOP_SEEN").map(PathBuf::from) {
            let name = format!("30-fox-{scale}.png");
            assert!(std::fs::write(folder.join(name), sheet).is_ok());
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

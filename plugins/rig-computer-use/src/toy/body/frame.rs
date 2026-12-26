//! In which frames she is drawn: only in one with something new to see.
//!
//! Bevy acquires, draws and presents a window again for every active camera in every frame, and leaves
//! what is on the screen alone without one. Her nodes stay in the render world meanwhile.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy::prelude::{CalculatedClip, Camera, ComputedNode, ImageNode, UiGlobalTransform};
use bevy::render::render_resource::PipelineCache;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedWindow;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::text::TextLayoutInfo;
use bevy::window::RawHandleWrapper;
use bevy_ecs::prelude::*;
use rig_harness::prelude::*;
use rig_tui::RatatuiTerminal;

use super::Body;
use crate::toy::FoxWindow;

/// How often she is drawn again while the graphics card's programs are made, at most.
const TRIES: u32 = 600;

/// She has a part here: a change of it is something new to see.
#[derive(Component)]
pub struct Seen;

/// The last picture of her was drawn without all it takes, and is to be drawn again.
#[derive(Resource, Clone, Default)]
pub struct Unfinished(Arc<AtomicBool>);

/// In the render world, while she is drawn there.
#[derive(Resource)]
struct Drawing {
    window: Entity,
    wake: Option<Wake>,
}

pub fn add(app: &mut App) {
    let unfinished = Unfinished::default();
    app.insert_resource(unfinished.clone());
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .insert_resource(unfinished)
            .add_systems(ExtractSchedule, tell)
            .add_systems(
                Render,
                finish
                    .in_set(RenderSystems::Cleanup)
                    .run_if(resource_exists::<Drawing>),
            );
    }
}

/// Has her drawn in this frame only if she looks other than in the last.
pub fn draw(
    seen: Query<
        (),
        (
            With<Seen>,
            Or<(
                Changed<ComputedNode>,
                Changed<UiGlobalTransform>,
                Changed<CalculatedClip>,
                Changed<ImageNode>,
                Changed<TextLayoutInfo>,
                Changed<RatatuiTerminal>,
            )>,
        ),
    >,
    surface: Query<(), (With<FoxWindow>, Added<RawHandleWrapper>)>,
    unfinished: Res<Unfinished>,
    body: Single<&Body>,
    mut cameras: Query<&mut Camera>,
) {
    let again = unfinished.0.swap(false, Ordering::AcqRel);
    let new = again || !seen.is_empty() || !surface.is_empty();
    if let Ok(camera) = cameras.get_mut(body.camera) {
        camera
            .map_unchanged(|camera| &mut camera.is_active)
            .set_if_neq(new);
    }
}

/// Tells the render world whether she is drawn in this frame.
fn tell(
    windows: Extract<Query<Entity, With<FoxWindow>>>,
    bodies: Extract<Query<&Body>>,
    cameras: Extract<Query<&Camera>>,
    wake: Extract<Option<Res<Wake>>>,
    mut commands: Commands,
) {
    let drawn = |body: &Body| {
        cameras
            .get(body.camera)
            .is_ok_and(|camera| camera.is_active)
    };
    match windows.iter().next().filter(|_| bodies.iter().any(drawn)) {
        Some(window) => commands.insert_resource(Drawing {
            window,
            wake: wake.as_deref().cloned(),
        }),
        None => commands.remove_resource::<Drawing>(),
    }
}

/// Has her drawn again if this picture of her could not be all of her: Bevy leaves out what the
/// graphics card's program is still made for, and all of it without a surface to draw on.
fn finish(
    drawing: Res<Drawing>,
    pipelines: Res<PipelineCache>,
    windows: Query<(MainEntity, &ExtractedWindow)>,
    unfinished: Res<Unfinished>,
    mut tries: Local<u32>,
) {
    let made = pipelines.waiting_pipelines().next().is_none();
    let nowhere = windows.iter().any(|(window, extracted)| {
        window == drawing.window && extracted.swap_chain_texture_view.is_none()
    });
    if !made || nowhere {
        unfinished.0.store(true, Ordering::Release);
    }
    if made {
        *tries = 0;
    } else if *tries < TRIES {
        *tries += 1;
        if let Some(wake) = &drawing.wake {
            wake.wake();
        }
    }
}

//! Hands a `Scene` to Bevy: one material and one storage buffer for every
//! shape, `Text2d` for the words.

use std::collections::HashMap;

use bevy::asset::{RenderAssetUsages, embedded_asset};
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::render::storage::ShaderBuffer;
use bevy::shader::ShaderRef;
use bevy::sprite::{Anchor, update_text2d_layout};
use bevy::sprite_render::{AlphaMode2d, Material2d, Material2dPlugin};
use bevy::text::{ComputedTextBlock, FontSource, FontWeight, LineBreak, TextBounds, TextLayout, TextLayoutInfo};
use bytemuck::Zeroable;

use crate::compose::{ComposePlugin, Painted};
use crate::model::Hud;
use crate::view::{self, Hit, Prim, TextKey, TextSpec};
use crate::wl::Wayland;

const QUADS: usize = 128;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Sdf {
    #[storage(0, read_only)]
    prims: Handle<ShaderBuffer>,
}

impl Material2d for Sdf {
    fn vertex_shader() -> ShaderRef {
        "embedded://rig_companion_hud/shaders/hud.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rig_companion_hud/shaders/hud.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode2d {
        AlphaMode2d::Blend
    }
}

/// What the frame being drawn will accept clicks on.
#[derive(Resource, Default)]
pub struct Drawn(pub Vec<Hit>);

/// Set once every pipeline is compiled: before that, shapes may be missing.
#[derive(Resource, Default)]
pub struct Warm(pub bool);

#[derive(Component)]
struct Quad;

#[derive(Component)]
struct Label(TextSpec);

#[derive(Resource)]
struct Canvas {
    font: FontSource,
    square: Handle<Mesh>,
    material: Handle<Sdf>,
    prims: Handle<ShaderBuffer>,
    quads: Vec<Entity>,
}

/// Text falls back through these before any system font. Emoji are shipped
/// because the usual colour font rasterizes to blank space here.
const FONTS: [&[u8]; 2] = [
    include_bytes!("../assets/MonaSans-VariableFont.ttf"),
    include_bytes!("../assets/NotoEmoji-Regular.ttf"),
];

/// Whether a font file carries colour glyphs, which may come out invisible.
fn is_colour(font: &[u8], index: u32) -> bool {
    let long = |at: usize| Some(u32::from_be_bytes(font.get(at..at + 4)?.try_into().ok()?) as usize);
    let start = if font.starts_with(b"ttcf") { long(12 + 4 * index as usize) } else { Some(0) };
    let Some((start, count)) = start.and_then(|s| Some((s, long(s + 2)? & 0xFFFF))) else {
        return true;
    };
    (0..count).any(|i| {
        let tag = font.get(start + 12 + 16 * i..start + 16 + 16 * i);
        matches!(tag, None | Some(b"COLR" | b"CBDT" | b"sbix" | b"SVG "))
    })
}

pub struct HudRenderPlugin;

impl Plugin for HudRenderPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/hud.wesl");
        app.add_plugins((Material2dPlugin::<Sdf>::default(), ComposePlugin))
        .init_resource::<Drawn>()
        .init_resource::<Warm>()
        .add_systems(Startup, setup)
        .add_systems(Update, write_texts)
        .add_systems(
            PostUpdate,
            draw.after(update_text2d_layout)
                .before(TransformSystems::Propagate)
                .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate)
                .before(bevy::asset::AssetEventSystems),
        )
        // Removing the handle is a teardown update, not a swapchain commit.
        .add_systems(Last, stage.run_if(any_with_component::<bevy::window::RawHandleWrapper>));
    }
}

fn buffer() -> ShaderBuffer {
    ShaderBuffer::new(vec![Prim::zeroed(); QUADS], RenderAssetUsages::default())
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<Sdf>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut fonts: ResMut<Assets<Font>>,
) {
    commands.spawn((
        Camera2d,
        Camera { clear_color: ClearColorConfig::Custom(Color::NONE), ..default() },
        Msaa::Off,
        Painted::default(),
    ));
    let prims = buffers.add(buffer());
    let mut canvas = Canvas {
        font: FontSource::list(FONTS.map(|f| fonts.add(Font::from_bytes(f.to_vec())))),
        square: meshes.add(Rectangle::new(1.0, 1.0)),
        material: materials.add(Sdf { prims: prims.clone() }),
        prims,
        quads: Vec::new(),
    };
    grow(&mut commands, &mut canvas, QUADS);
    // Text layout only runs while the camera already sees some text; this one
    // is always there, so new words are measured in the frame they appear.
    commands.spawn((
        Text2d::new(" "),
        TextFont { font: canvas.font.clone(), ..default() },
        Transform::from_xyz(-100.0, 100.0, 0.0),
        NoFrustumCulling,
    ));
    commands.insert_resource(canvas);
}

fn grow(commands: &mut Commands, canvas: &mut Canvas, len: usize) {
    for i in canvas.quads.len()..len {
        let quad = commands.spawn((
            Quad,
            Mesh2d(canvas.square.clone()),
            MeshMaterial2d(canvas.material.clone()),
            MeshTag::new(i as u32),
            Transform::default(),
            Visibility::Hidden,
            // The shader places the quad; Bevy's bounds for it mean nothing.
            NoFrustumCulling,
        ));
        canvas.quads.push(quad.id());
    }
}

/// Keep one text entity per key, touching only what changed.
fn write_texts(
    mut commands: Commands,
    hud: Res<Hud>,
    canvas: Res<Canvas>,
    mut labels: Query<(Entity, &mut Label, &mut Text2d, &mut TextFont, &mut TextBounds)>,
) {
    let mut wanted: HashMap<TextKey, TextSpec> =
        view::texts(&hud).into_iter().map(|t| (t.key.clone(), t)).collect();
    let font = |spec: &TextSpec| TextFont {
        font: canvas.font.clone(),
        font_size: FontSize::Px(spec.px),
        weight: FontWeight(spec.weight),
        ..default()
    };
    for (entity, mut label, mut text, mut style, mut bounds) in &mut labels {
        let Some(spec) = wanted.remove(&label.0.key) else {
            commands.entity(entity).despawn();
            continue;
        };
        if label.0 == spec {
            continue;
        }
        if text.0 != spec.text {
            text.0.clone_from(&spec.text);
        }
        if label.0.px != spec.px || label.0.weight != spec.weight {
            *style = font(&spec);
        }
        if label.0.max_w != spec.max_w {
            bounds.width = spec.max_w;
        }
        label.0 = spec;
    }
    for spec in wanted.into_values() {
        commands.spawn((
            Text2d::new(spec.text.clone()),
            font(&spec),
            TextLayout { linebreak: LineBreak::WordOrCharacter, ..default() },
            TextBounds { width: spec.max_w, height: None },
            Anchor::TOP_LEFT,
            NoFrustumCulling,
            Label(spec),
        ));
    }
}

#[expect(clippy::type_complexity, clippy::too_many_arguments, reason = "a Bevy system")]
fn draw(
    mut commands: Commands,
    mut hud: ResMut<Hud>,
    warm: Res<Warm>,
    mut canvas: ResMut<Canvas>,
    mut drawn: ResMut<Drawn>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    window: Single<&Window>,
    camera: Single<
        (&mut Transform, &mut Painted),
        (With<Camera2d>, Without<Quad>, Without<Label>),
    >,
    mut quads: Query<(&mut Transform, &mut Visibility), (With<Quad>, Without<Label>)>,
    mut labels: Query<(
        &Label,
        &TextLayoutInfo,
        &mut Transform,
        &mut Visibility,
        &mut TextColor,
    )>,
    blocks: Query<(&Label, &ComputedTextBlock)>,
) {
    // Consent needs every character on screen: if part of the summary may be
    // invisible, the card can only be denied.
    if let Some(card) = hud.confirm.as_ref().filter(|c| c.gate.approve_enabled) {
        let blind = blocks.iter().any(|(label, block)| {
            label.0.key == TextKey::Summary
                && label.0.text == card.summary
                && block.buffer().lines().flat_map(|l| l.runs()).any(|run| {
                    let font = run.font();
                    is_colour(font.data.as_ref(), font.index)
                })
        });
        if blind && let Some(card) = hud.confirm.as_mut() {
            card.gate.approve_enabled = false;
        }
    }

    let sizes: HashMap<TextKey, Vec2> = labels
        .iter()
        .filter(|(_, info, ..)| info.scale_factor > 0.0)
        .map(|(l, info, ..)| (l.0.key.clone(), (info.size / info.scale_factor).ceil()))
        .collect();
    let scene = view::scene(&hud, |k| sizes.get(k).copied().unwrap_or(Vec2::ZERO));
    // A transparent first animation frame is not a readable consent card.
    if warm.0 && let Some(card) = scene.confirm && scene.texts.iter().any(|(key, _, _, a)| {
        *key == TextKey::Summary && *a >= 1.0
    }) {
        hud.confirm_laid_out(card);
    }

    let area = window.resolution.size();
    let snap = window.resolution.scale_factor();
    let (mut eye, mut painted) = camera.into_inner();
    eye.set_if_neq(Transform::from_xyz(area.x / 2.0, -area.y / 2.0, 0.0));
    painted.set_if_neq(scene.bounds().map_or(Painted::default(), |r| {
        let min = (r.min * snap).floor().max(Vec2::ZERO).as_uvec2();
        let max = (r.max * snap).ceil().min(area * snap).max(Vec2::ZERO).as_uvec2();
        Painted { min, size: max.saturating_sub(min) }
    }));

    if scene.prims.len() > canvas.quads.len() {
        let len = scene.prims.len().next_power_of_two();
        grow(&mut commands, &mut canvas, len);
    }
    if let Some(mut data) = buffers.get_mut(&canvas.prims) {
        let blank = canvas.quads.len() - scene.prims.len();
        data.clear();
        data.extend(
            scene
                .prims
                .iter()
                .map(|(_, p)| *p)
                .chain(std::iter::repeat_n(Prim::zeroed(), blank)),
        );
    }
    for (i, entity) in canvas.quads.iter().enumerate() {
        let Ok((mut at, mut seen)) = quads.get_mut(*entity) else { continue };
        let Some((z, _)) = scene.prims.get(i) else {
            seen.set_if_neq(Visibility::Hidden);
            continue;
        };
        seen.set_if_neq(Visibility::Inherited);
        at.set_if_neq(Transform::from_xyz(0.0, 0.0, *z));
    }

    let places: HashMap<&TextKey, (Vec2, f32, f32)> =
        scene.texts.iter().map(|(k, at, z, a)| (k, (*at, *z, *a))).collect();
    for (label, _, mut at, mut seen, mut color) in &mut labels {
        let Some((p, z, alpha)) = places.get(&label.0.key) else {
            seen.set_if_neq(Visibility::Hidden);
            continue;
        };
        let p = (*p * snap).round() / snap;
        let [r, g, b] = label.0.color;
        seen.set_if_neq(Visibility::Inherited);
        at.set_if_neq(Transform::from_xyz(p.x, -p.y, *z));
        color.set_if_neq(TextColor(Color::srgba(r, g, b, *alpha)));
    }
    drawn.0 = scene.hits;
}

/// Attach the input region of this very picture to the commit that shows it.
fn stage(mut wl: NonSendMut<Wayland>, hud: Res<Hud>, mut drawn: ResMut<Drawn>, warm: Res<Warm>) {
    if !warm.0 {
        // Do not take clicks for shapes that may not be on screen yet.
        drawn.0.clear();
    }
    let region: Vec<_> = drawn.0.iter().map(|h| h.rect).collect();
    wl.stage_frame(hud.frame, &region);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_fonts_are_told_apart() {
        for font in FONTS {
            assert!(!is_colour(font, 0));
        }
        // A table directory with one more entry.
        let mut font = [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0].to_vec();
        font.extend(b"COLR\0\0\0\0\0\0\0\0\0\0\0\0");
        assert!(is_colour(&font, 0));
        assert!(is_colour(b"cut off", 0));
    }
}

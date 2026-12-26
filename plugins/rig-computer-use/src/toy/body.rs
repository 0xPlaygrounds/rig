//! Draws the fox in her window, and moves her.
//!
//! She is Bevy UI under a camera of her own, whose target is her window. Bevy draws a window again for
//! every active camera in every frame, so hers is active only in a frame with something new to see.
//! What moves her asks for the next frame it needs, and at rest she asks for none.
//!
//! `line` is what the person types, and `said` what she says.

mod line;
mod said;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bevy::asset::{Assets, Handle, RenderAssetUsages};
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ClearColorConfig, RenderTarget};
use bevy::image::{Image, ImageSampler};
use bevy::input::mouse::{MouseButton, MouseButtonInput};
use bevy::input::{ButtonState, InputSystems};
use bevy::input_focus::InputFocus;
use bevy::math::{IVec2, Rect, Vec2};
use bevy::prelude::{
    AlignItems, BackgroundColor, BorderColor, BorderRadius, CalculatedClip, Camera, Camera2d,
    Color, ComputedNode, Display, ImageNode, JustifyContent, Msaa, Node, NodeImageMode, Overflow,
    PositionType, Text, TextColor, TextFont, TextLayout, UiGlobalTransform, UiRect, UiTargetCamera,
    Val, percent, px,
};
use bevy::render::render_resource::{Extent3d, PipelineCache, TextureDimension, TextureFormat};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedWindow;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::text::{
    EditableText, EditableTextGeneration, FontSize, FontSource, GenericFontFamily, TextCursorStyle,
    TextLayoutInfo,
};
use bevy::time::{Real, Time};
use bevy::ui::UiSystems;
use bevy::window::{
    CursorIcon, CursorMoved, Monitor, OnMonitor, PrimaryMonitor, RawHandleWrapper,
    SystemCursorIcon, Window, WindowPosition, WindowRef,
};
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use rig_harness::prelude::*;

use super::{Did, FoxWindow, Mouse, Shown, Solid, ToySystems, WINDOW};
use crate::fox::{Beside, DOTS, HEAD_AT, Mood, Part, SIDE, glow, part};
use line::Line;

/// The box beside her: from the window's top, and how high it is.
const BOX: [f32; 2] = [12.0, 32.0];
/// Between it and her head.
const GAP: f32 = 4.0;
/// From its end to its text, its edge included.
const PAD: f32 = 12.0;
/// The widest it can be.
const WIDEST: f32 = (WINDOW[0] - HEAD_AT[2] as f32) / 2.0 - GAP;
const TEXT: f32 = 14.0;
const SMALL: f32 = 10.0;

const DARK: Color = Color::srgb_u8(30, 22, 19);
const EDGE: Color = Color::srgb_u8(226, 112, 58);
const LIGHT: Color = Color::srgb_u8(255, 241, 220);
const MARKED: Color = Color::srgb_u8(120, 62, 36);

/// How far the mouse goes, in logical pixels, before a press is a drag.
const DRAG: f32 = 4.0;
/// A step of her wobble once she is dropped, and where each has her.
const SHAKE: Duration = Duration::from_millis(70);
const SHAKES: [i32; 5] = [1, -1, 1, -1, 0];
/// How long a blink is, and at least how long until the next.
const BLINK: Duration = Duration::from_millis(130);
const OPEN: Duration = Duration::from_secs(4);
/// How often she is drawn again while the graphics card's programs are made, at most.
const TRIES: u32 = 600;
/// Whether a window's place is among all screens, as the mouse's is, or on its own.
const AMONG_ALL: bool = cfg!(target_os = "macos");

/// On the node that all of her is under.
#[derive(Component)]
struct Body {
    camera: Entity,
    glow: Entity,
    head: Entity,
    ears: Entity,
    eyes: Entity,
    number: Entity,
    said: Entity,
    words: Entity,
    line: Entity,
    typed: Entity,
    glows: Vec<(Mood, Handle<Image>)>,
    looks: Vec<(Mood, Handle<Image>)>,
    shut: Handle<Image>,
}

/// What she is in the middle of. All times are since Rig began.
#[derive(Component)]
struct Life {
    mood: Mood,
    /// When she came into that mood.
    since: Duration,
    /// The next blink is due from here on, and the last one is over at the other.
    blink: Duration,
    shut: Duration,
    dropped: Option<Duration>,
    /// Where in her window the mouse is, in logical pixels.
    cursor: Vec2,
    held: Option<Held>,
    /// How wide what is beside her can be, in logical pixels.
    room: f32,
}

/// A press on her, all in logical pixels.
#[derive(Debug, Clone, Copy)]
struct Held {
    /// Where in her window.
    at: Vec2,
    /// From the window's place to the mouse, if it is known among all screens.
    grab: Option<Vec2>,
    from: Vec2,
    dragged: bool,
}

/// She has a part here: a change of it is something new to see.
#[derive(Component)]
struct Seen;

/// The last picture of her was drawn without all it takes, and is to be drawn again.
#[derive(Resource, Clone, Default)]
struct Unfinished(Arc<AtomicBool>);

/// In the render world, while she is drawn there.
#[derive(Resource)]
struct Drawing {
    window: Entity,
    wake: Option<Wake>,
}

/// Draws her in the entity with [`FoxWindow`] while there is one.
pub fn add(app: &mut App) {
    let unfinished = Unfinished::default();
    app.init_resource::<InputFocus>()
        .init_resource::<Mouse>()
        .insert_resource(unfinished.clone())
        .add_observer(appear)
        .add_observer(leave)
        .add_observer(line::keep_keys)
        .add_systems(
            PreUpdate,
            (be_touched, line::be_typed)
                .chain()
                .after(InputSystems)
                .run_if(any_with_component::<Body>),
        )
        .add_systems(
            PostUpdate,
            (
                (show, line::open, said::say, move_about)
                    .chain()
                    .before(UiSystems::Prepare),
                (line::place, draw)
                    .chain()
                    .after(UiSystems::PostLayout)
                    .after(UiSystems::Stack),
            )
                .in_set(ToySystems::Body)
                .run_if(any_with_component::<Body>),
        );
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .insert_resource(unfinished)
            .add_systems(ExtractSchedule, tell_drawing)
            .add_systems(
                Render,
                finish
                    .in_set(RenderSystems::Cleanup)
                    .run_if(resource_exists::<Drawing>),
            );
    }
}

/// An image of `size` pixels, red, green, blue and alpha.
fn image([width, height]: [usize; 2], pixels: Vec<u8>, sampler: ImageSampler) -> Image {
    let size = Extent3d {
        width: width as u32,
        height: height as u32,
        depth_or_array_layers: 1,
    };
    let (kind, format) = (TextureDimension::D2, TextureFormat::Rgba8UnormSrgb);
    let mut image = Image::new(size, kind, pixels, format, RenderAssetUsages::RENDER_WORLD);
    image.sampler = sampler;
    image
}

fn font(size: f32) -> TextFont {
    // Bevy's own font for a system without any.
    let font = [
        FontSource::Generic(GenericFontFamily::SansSerif),
        FontSource::default(),
    ];
    TextFont {
        font: FontSource::list(font),
        font_size: FontSize::Px(size),
        ..Default::default()
    }
}

/// Makes all of her once, with each part's place and look to be set as she lives.
fn appear(
    added: On<Add<FoxWindow>>,
    images: Option<ResMut<Assets<Image>>>,
    time: Res<Time<Real>>,
    mut commands: Commands,
) {
    let Some(mut images) = images else {
        return;
    };
    let window = added.entity;
    let camera = commands.spawn((
        Camera2d,
        Camera {
            order: 1,
            clear_color: ClearColorConfig::Custom(Color::NONE),
            ..Default::default()
        },
        Msaa::Off,
        RenderTarget::Window(WindowRef::Entity(window)),
        // Nothing but the UI that names this camera.
        RenderLayers::none(),
    ));
    let camera = camera.id();

    let sharp =
        |images: &mut Assets<Image>, of| images.add(image(DOTS, part(of), ImageSampler::nearest()));
    let glows = Mood::ALL.map(|mood| {
        let glow = image([SIDE; 2], glow(mood), ImageSampler::linear());
        (mood, images.add(glow))
    });
    let looks = Mood::ALL.map(|mood| (mood, sharp(&mut images, Part::Eyes(mood))));
    let [ears, face, shut] = [Part::Ears, Part::Face, Part::Shut].map(|of| sharp(&mut images, of));

    let shown = |image: Handle<Image>| ImageNode {
        image,
        image_mode: NodeImageMode::Stretch,
        ..Default::default()
    };
    let within = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        ..Default::default()
    };
    let glow = commands
        .spawn((
            Seen,
            // Which one is set as she lives, as are her eyes.
            shown(Handle::default()),
            Node {
                position_type: PositionType::Absolute,
                left: px((WINDOW[0] - WINDOW[1]) / 2.0),
                top: px(0),
                width: px(WINDOW[1]),
                height: px(WINDOW[1]),
                ..Default::default()
            },
        ))
        .id();
    let [ears, face, eyes] = [ears, face, Handle::default()]
        .map(|image| commands.spawn((Seen, shown(image), within.clone())).id());
    let head = commands
        .spawn((
            Seen,
            Node {
                position_type: PositionType::Absolute,
                ..Default::default()
            },
        ))
        .add_children(&[ears, face, eyes])
        .id();
    let number = commands
        .spawn((
            Seen,
            Node {
                position_type: PositionType::Absolute,
                left: px((WINDOW[0] - WINDOW[1]) / 2.0),
                bottom: px(0),
                width: px(WINDOW[1]),
                justify_content: JustifyContent::Center,
                ..Default::default()
            },
        ))
        .id();
    // A child, so that its text is at the middle.
    let digits = commands
        .spawn((Seen, Text::default(), font(SMALL), TextColor(LIGHT)))
        .id();
    commands.entity(number).add_child(digits);

    let board = || {
        let node = Node {
            position_type: PositionType::Absolute,
            display: Display::None,
            top: px(BOX[0]),
            height: px(BOX[1]),
            padding: UiRect::axes(px(PAD - 1.5), px(0)),
            border: UiRect::all(px(1.5)),
            border_radius: BorderRadius::MAX,
            align_items: AlignItems::Center,
            column_gap: px(6),
            overflow: Overflow::clip(),
            ..Default::default()
        };
        (Seen, node, BackgroundColor(DARK), BorderColor::all(EDGE))
    };
    let words = commands
        .spawn((
            Seen,
            Text::default(),
            font(TEXT),
            TextColor(LIGHT),
            TextLayout::no_wrap(),
        ))
        .id();
    let said = commands.spawn(board()).add_child(words).id();
    let who = commands
        .spawn((
            Seen,
            Text::new("33 ›"),
            font(TEXT),
            TextColor(EDGE),
            TextLayout::no_wrap(),
            Node {
                flex_shrink: 0.0,
                ..Default::default()
            },
        ))
        .id();
    let typed = commands
        .spawn((
            Line::default(),
            EditableText {
                // It does not blink: that would take a frame each time.
                cursor_blink_period: Duration::MAX,
                cursor_width: 0.1,
                ..Default::default()
            },
            TextCursorStyle {
                color: LIGHT,
                selection_color: MARKED,
                unfocused_selection_color: MARKED,
                ..Default::default()
            },
            font(TEXT),
            TextColor(LIGHT),
            TextLayout::no_wrap(),
            Node {
                flex_grow: 1.0,
                flex_basis: px(0),
                min_width: px(0),
                ..Default::default()
            },
        ))
        .id();
    let line = commands.spawn(board()).add_children(&[who, typed]).id();

    let now = time.elapsed();
    commands
        .spawn((
            Node {
                width: percent(100),
                height: percent(100),
                ..Default::default()
            },
            UiTargetCamera(camera),
            Body {
                camera,
                glow,
                head,
                ears,
                eyes,
                number: digits,
                said,
                words,
                line,
                typed,
                glows: glows.into(),
                looks: looks.into(),
                shut,
            },
            Life {
                mood: Mood::Resting,
                since: now,
                blink: now + OPEN,
                shut: now,
                dropped: None,
                cursor: Vec2::ZERO,
                held: None,
                room: WIDEST,
            },
        ))
        .add_children(&[glow, head, number, said, line]);
}

/// All of her goes with her window, and gives back the input focus.
fn leave(
    _: On<Remove<FoxWindow>>,
    bodies: Query<(Entity, &Body)>,
    mut lines: Query<&mut Line>,
    mut focus: ResMut<InputFocus>,
    mut commands: Commands,
) {
    for (body, parts) in &bodies {
        if let Ok(mut line) = lines.get_mut(parts.typed) {
            line.close(parts.typed, &mut focus);
        }
        commands.entity(parts.camera).despawn();
        commands.entity(body).despawn();
    }
}

/// Her head in her window, in logical pixels.
fn head() -> Rect {
    let [left, top, wide, high] = HEAD_AT.map(|side| side as f32);
    let from = Vec2::new((WINDOW[0] - WINDOW[1]) / 2.0 + left, top);
    Rect::from_corners(from, from + Vec2::new(wide, high))
}

/// Takes what the mouse does to her: a drag carries her, and a press without one calls her.
fn be_touched(
    mut moves: MessageReader<CursorMoved>,
    mut buttons: MessageReader<MouseButtonInput>,
    mouse: Res<Mouse>,
    shown: Res<Shown>,
    time: Res<Time<Real>>,
    window: Single<(Entity, &mut Window), With<FoxWindow>>,
    life: Single<&mut Life>,
    mut did: MessageWriter<Did>,
) {
    let (hers, mut window) = window.into_inner();
    let mut life = life.into_inner();
    let moves = moves.read().filter(|moved| moved.window == hers);
    if let Some(moved) = moves.last() {
        life.cursor = moved.position;
    }
    if !shown.0.hears {
        life.held = None;
    }
    let buttons = buttons
        .read()
        .filter(|input| input.window == hers && input.button == MouseButton::Left);
    for input in buttons {
        match input.state {
            ButtonState::Pressed if shown.0.hears && head().contains(life.cursor) => {
                let from = place(&window).unwrap_or_default();
                let scale = window.scale_factor();
                life.held = Some(Held {
                    at: life.cursor,
                    grab: mouse.0.map(|mouse| mouse / scale - from),
                    from,
                    dragged: false,
                });
            }
            ButtonState::Pressed => {}
            ButtonState::Released => {
                carry(&mut life, &mut window, mouse.0);
                match life.held.take() {
                    Some(held) if held.dragged => life.dropped = Some(time.elapsed()),
                    Some(_) => {
                        did.write(Did::Called);
                    }
                    None => {}
                }
            }
        }
    }
    carry(&mut life, &mut window, mouse.0);
}

/// Where her window is, in logical pixels, once it is anywhere.
fn place(window: &Window) -> Option<Vec2> {
    match window.position {
        WindowPosition::At(at) => Some(at.as_vec2() / window.scale_factor()),
        _ => None,
    }
}

/// Keeps what is held of her under the mouse.
fn carry(life: &mut Life, window: &mut Mut<Window>, mouse: Option<Vec2>) {
    let (Some(held), Some(now)) = (&mut life.held, place(window)) else {
        return;
    };
    let scale = window.scale_factor();
    let to = match (held.grab, mouse) {
        (Some(grab), Some(mouse)) => mouse / scale - grab,
        _ => now + life.cursor - held.at,
    };
    if !held.dragged && to.distance(held.from) < DRAG {
        return;
    }
    held.dragged = true;
    // Her window moves under the mouse, which is so where it was in it.
    life.cursor = held.at;
    let to = WindowPosition::At((to * scale).round().as_ivec2());
    if window.position != to {
        window.position = to;
    }
}

/// The screen she is on.
#[derive(SystemParam)]
struct Screen<'w, 's> {
    monitors: Query<'w, 's, (&'static Monitor, Has<PrimaryMonitor>)>,
}

impl Screen<'_, '_> {
    fn of(&self, on: Option<&OnMonitor>) -> Option<&Monitor> {
        let known = on.and_then(|on| self.monitors.get(on.0).ok());
        let first = || self.monitors.iter().max_by_key(|(_, first)| *first);
        known.or_else(first).map(|(monitor, _)| monitor)
    }
}

/// Which side of her has room for the box, and how much: `head` is her head's left end on a screen
/// this `wide`.
fn side(head: f32, wide: f32) -> (bool, f32) {
    let left = (head - GAP).clamp(0.0, WIDEST);
    let right = (wide - head - HEAD_AT[2] as f32 - GAP).clamp(0.0, WIDEST);
    if left >= right {
        (false, left)
    } else {
        (true, right)
    }
}

/// Puts what is [`Shown`] beside her where there is room for it, and says where her window takes the
/// mouse.
fn show(
    shown: Res<Shown>,
    window: Single<(Entity, &Window, Option<&OnMonitor>, Option<&Solid>), With<FoxWindow>>,
    screen: Screen,
    body: Single<(&Body, &mut Life)>,
    mut nodes: Query<&mut Node>,
    mut texts: Query<&mut Text>,
    mut cursors: Query<&mut CursorIcon>,
    mut commands: Commands,
) {
    let (hers, window, on, solid) = *window;
    let (body, mut life) = body.into_inner();
    let look = &shown.0;
    let scale = window.scale_factor();
    let place = place(window).zip(screen.of(on)).map(|(place, screen)| {
        let from = if AMONG_ALL {
            screen.physical_position.x as f32 / scale
        } else {
            0.0
        };
        (place.x - from, screen.physical_width as f32 / scale)
    });
    let (right, room) = place.map_or((false, WIDEST), |(left, wide)| {
        side(left + head().min.x, wide)
    });
    let open = look.beside == Beside::Line;

    for (board, there, width) in [
        (body.line, open, px(room)),
        (body.said, matches!(look.beside, Beside::Said(_)), Val::Auto),
    ] {
        let Ok(mut node) = nodes.get_mut(board) else {
            continue;
        };
        let mut new = node.clone();
        new.display = if there { Display::Flex } else { Display::None };
        new.width = width;
        new.max_width = px(room);
        let beside = px(WINDOW[0] / 2.0 + HEAD_AT[2] as f32 / 2.0 + GAP);
        (new.left, new.right) = if right {
            (beside, Val::Auto)
        } else {
            (Val::Auto, beside)
        };
        node.set_if_neq(new);
    }

    if let Ok(mut number) = texts.get_mut(body.number) {
        let digits = look.number.map(|number| number.to_string());
        number.set_if_neq(Text(digits.unwrap_or_default()));
    }

    life.room = room;

    let mut now = Vec::new();
    if look.hears {
        now.push(head());
    }
    let mut over = SystemCursorIcon::Pointer;
    if open {
        let left = if right {
            head().max.x + GAP
        } else {
            head().min.x - GAP - room
        };
        let line = Rect::new(left, BOX[0], left + room, BOX[0] + BOX[1]);
        if line.contains(life.cursor) {
            over = SystemCursorIcon::Text;
        }
        now.push(line);
    }
    if life.held.is_some_and(|held| held.dragged) {
        over = SystemCursorIcon::Grabbing;
    }
    if solid.is_none_or(|solid| solid.0 != now) {
        commands.entity(hers).insert(Solid(now));
    }
    match cursors.get_mut(hers) {
        Ok(mut cursor) => {
            cursor.set_if_neq(over.into());
        }
        Err(_) => {
            commands.entity(hers).insert(CursorIcon::from(over));
        }
    }
}

/// Where the parts of her head are, in its own pixels from where they rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Pose {
    head: IVec2,
    /// How far down her ears are.
    ears: i32,
    eyes: IVec2,
}

/// How she moves in a mood that she is in for `long`, and how often that changes.
fn pose(mood: Mood, long: Duration) -> (Pose, Option<Duration>) {
    let rest = Pose::default();
    let step = |every: u64, steps: [i32; 4]| {
        let at = long.as_millis() / u128::from(every) % 4;
        let step = steps.get(at as usize).copied().unwrap_or_default();
        (step, Some(Duration::from_millis(every)))
    };
    match mood {
        Mood::Resting => (rest, None),
        // Her eyes go over the screen.
        Mood::Looking => {
            let (x, every) = step(450, [-1, 0, 1, 0]);
            let eyes = IVec2::new(x, 0);
            (Pose { eyes, ..rest }, every)
        }
        // She nods along.
        Mood::Acting => {
            let (y, every) = step(250, [0, -1, 0, -1]);
            let head = IVec2::new(0, y);
            (Pose { head, ..rest }, every)
        }
        // Now and then her ears twitch.
        Mood::Thinking => {
            let (ears, every) = step(400, [0, 0, 0, 1]);
            (Pose { ears, ..rest }, every)
        }
        Mood::Stopped => (Pose { ears: 1, ..rest }, None),
    }
}

/// Where her eyes go for a mouse this far from them, in logical pixels.
fn towards(mouse: Vec2) -> IVec2 {
    if mouse.length() < HEAD_AT[2] as f32 {
        return IVec2::ZERO;
    }
    mouse.normalize_or_zero().round().as_ivec2()
}

/// Has her move as her mood, a drag, the mouse and a blink have it.
fn move_about(
    time: Res<Time<Real>>,
    shown: Res<Shown>,
    mouse: Res<Mouse>,
    window: Single<(&Window, Option<&OnMonitor>), With<FoxWindow>>,
    screen: Screen,
    body: Single<(Entity, &Body, &mut Life, Has<KeepAwake>)>,
    mut nodes: Query<&mut Node>,
    mut images: Query<&mut ImageNode>,
    mut commands: Commands,
) {
    let (window, on) = *window;
    let (id, body, mut life, awake) = body.into_inner();
    let (now, mood, scale) = (time.elapsed(), shown.0.mood, window.scale_factor());
    if life.mood != mood {
        (life.mood, life.since) = (mood, now);
    }
    let (mut pose, mut next) = pose(mood, now.saturating_sub(life.since));
    let mut within = |wait: Duration| next = Some(next.map_or(wait, |next| next.min(wait)));

    if mood != Mood::Looking
        && let (Some(mouse), Some(place)) = (mouse.0, place(window))
    {
        let from = screen.of(on).filter(|_| !AMONG_ALL);
        let from = from.map_or(Vec2::ZERO, |screen| screen.physical_position.as_vec2());
        pose.eyes = towards((mouse - from) / scale - place - head().center());
    }
    if life.held.is_some_and(|held| held.dragged) {
        pose.ears = 1;
    }
    if let Some(dropped) = life.dropped {
        let shake = now.saturating_sub(dropped).as_millis() / SHAKE.as_millis();
        if let Some(aside) = SHAKES.get(shake as usize) {
            pose.head.x += aside;
            pose.ears = i32::from(*aside != 0);
            within(SHAKE);
        } else {
            life.dropped = None;
        }
    }
    // A blink begins in a frame that there is anyway, and asks only for its own end.
    if now >= life.blink {
        life.shut = now + BLINK;
        let more = u64::from(now.subsec_millis()) * 4;
        life.blink = life.shut + OPEN + Duration::from_millis(more);
    }
    let shut = now < life.shut;
    if shut {
        within(life.shut - now);
    }

    // Whole pixels of the screen for each of hers.
    let dot = HEAD_AT[2] as f32 / DOTS[0] as f32 * scale;
    let dot = dot.round().max(1.0);
    let size = Vec2::new(DOTS[0] as f32, DOTS[1] as f32) * dot;
    let corner = ((Vec2::from(WINDOW) * scale - size) / 2.0).round();
    let mut put = |part: Entity, at: Vec2, size: Option<Vec2>| {
        if let Ok(mut node) = nodes.get_mut(part) {
            let mut new = node.clone();
            (new.left, new.top) = (px(at.x / scale), px(at.y / scale));
            if let Some(size) = size {
                (new.width, new.height) = (px(size.x / scale), px(size.y / scale));
            }
            node.set_if_neq(new);
        }
    };
    put(body.head, corner + pose.head.as_vec2() * dot, Some(size));
    put(body.ears, Vec2::new(0.0, pose.ears as f32 * dot), None);
    put(body.eyes, pose.eyes.as_vec2() * dot, None);

    let of = |all: &[(Mood, Handle<Image>)]| {
        let found = all.iter().find(|(of, _)| *of == mood);
        found.map(|(_, image)| image.clone())
    };
    let eyes = if shut {
        Some(body.shut.clone())
    } else {
        of(&body.looks)
    };
    for (part, image) in [(body.glow, of(&body.glows)), (body.eyes, eyes)] {
        if let (Ok(mut node), Some(image)) = (images.get_mut(part), image)
            && node.image != image
        {
            node.image = image;
        }
    }

    if let Some(next) = next {
        commands.entity(id).insert(KeepAwake(next));
    } else if awake {
        commands.entity(id).remove::<KeepAwake>();
    }
}

/// Has her drawn in this frame only if she looks other than in the last.
fn draw(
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
            )>,
        ),
    >,
    // Its layout counts as changed in every frame, as Bevy sets the caret each time.
    typed: Query<
        (),
        (
            With<Line>,
            Or<(
                Changed<ComputedNode>,
                Changed<UiGlobalTransform>,
                Changed<EditableText>,
                Changed<EditableTextGeneration>,
            )>,
        ),
    >,
    surface: Query<(), (With<FoxWindow>, Added<RawHandleWrapper>)>,
    unfinished: Res<Unfinished>,
    body: Single<&Body>,
    mut cameras: Query<&mut Camera>,
) {
    let again = unfinished.0.swap(false, Ordering::AcqRel);
    let new = again || !seen.is_empty() || !typed.is_empty() || !surface.is_empty();
    if let Ok(camera) = cameras.get_mut(body.camera) {
        camera
            .map_unchanged(|camera| &mut camera.is_active)
            .set_if_neq(new);
    }
}

/// Tells the render world whether she is drawn in this frame.
fn tell_drawing(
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

#[cfg(test)]
mod tests;

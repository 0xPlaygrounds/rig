//! Draws the fox in her window, and moves her.
//!
//! She is Bevy UI under a camera of her own, whose target is her window. `frame` has that camera draw
//! only when there is something new. What moves her asks for the next frame it needs, and at rest she
//! asks for none. `beside` is what is written beside her.

mod beside;
mod frame;

use std::time::{Duration, Instant};

use bevy::asset::{Assets, RenderAssetUsages};
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ClearColorConfig, RenderTarget};
use bevy::image::{Image, ImageSampler};
use bevy::input::ButtonState;
use bevy::input::mouse::{MouseButton, MouseButtonInput};
use bevy::math::{IVec2, Rect, Vec2};
use bevy::prelude::{
    AlignItems, BackgroundColor, BorderColor, BorderRadius, Camera, Camera2d, Color, Display,
    ImageNode, JustifyContent, Msaa, Node, NodeImageMode, PositionType, Text, TextColor, TextFont,
    TextLayout, UiRect, UiTargetCamera, Val, percent, px,
};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::text::Justify;
use bevy::time::{Real, Time};
use bevy::ui::UiSystems;
use bevy::window::{
    CursorIcon, Monitor, OnMonitor, SystemCursorIcon, Window, WindowPosition, WindowRef,
};
use bevy_ecs::prelude::*;
use rig_basics::orchestrator::{CanTalk, TalkKey};
use rig_harness::prelude::*;

use super::{Did, FoxWindow, Mouse, Shown, Solid, ToySystems, WINDOW, her};
use crate::fox::{DOTS, HEAD_AT, Mood, Part, SIDE, glows, parts};
use frame::Seen;

/// How high the box beside her is with one row, level with her, and what each more adds.
const BOX: f32 = 32.0;
const ROW: f32 = 21.0;
/// Between it and her head.
const GAP: f32 = 4.0;
/// Its edge, as wide as one of her own pixels, and from its end to its text, the edge included.
const RIM: f32 = 2.0;
const PAD: f32 = 12.0;
/// The widest it can be.
const WIDEST: f32 = (WINDOW[0] - HEAD_AT[2] as f32) / 2.0 - GAP;
/// How wide a cell of Rig's text is, but for what makes it whole pixels of the screen.
const CELL: f32 = 9.0;

const DARK: Color = Color::srgb_u8(30, 22, 19);
const EDGE: Color = Color::srgb_u8(226, 112, 58);
const LIGHT: Color = Color::srgb_u8(255, 241, 220);

/// How far the mouse goes, in logical pixels, before a press is a drag. A finger is never quite still.
const DRAG: f32 = 8.0;
/// How long she is held still before that is the talk key. Voice takes a shorter one for a tap.
const HOLD: Duration = Duration::from_millis(400);
/// A step of her wobble once she is dropped, and where each has her.
const SHAKE: Duration = Duration::from_millis(70);
const SHAKES: [i32; 5] = [1, -1, 1, -1, 0];
/// How long a blink is, and at least how long until the next.
const BLINK: Duration = Duration::from_millis(130);
const OPEN: Duration = Duration::from_secs(4);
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
    board: Entity,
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
    held: Option<Held>,
    /// How wide what is beside her can be, in logical pixels, how many rows it has at most, and
    /// whether it grows up from her.
    room: f32,
    rows: u16,
    up: bool,
}

/// A press on her, in logical pixels, which stay the same on a screen of another scale.
struct Held {
    /// Where her window was.
    from: Vec2,
    /// From there to the mouse, if that is known.
    grab: Option<Vec2>,
    dragged: bool,
    since: Instant,
    /// The talk key is down until she is let go of.
    talks: bool,
}

/// Draws her in the entity with [`FoxWindow`] while there is one.
pub fn add(app: &mut App) {
    frame::add(app);
    app.init_resource::<Mouse>()
        .add_message::<TalkKey>()
        .add_observer(appear)
        .add_observer(leave)
        .add_systems(
            Update,
            (
                (be_touched, beside::be_typed)
                    .chain()
                    .before(ToySystems::Face),
                (show, beside::write).chain().after(ToySystems::Face),
            )
                .run_if(any_with_component::<Body>),
        )
        .add_systems(
            PostUpdate,
            (
                move_about.before(UiSystems::Prepare),
                (beside::place, frame::draw)
                    .chain()
                    .after(UiSystems::PostLayout)
                    .after(UiSystems::Stack),
            )
                .in_set(ToySystems::Body)
                .run_if(any_with_component::<Body>),
        );
}

/// An image this wide of `pixels`.
fn sheet(width: usize, pixels: Vec<u8>, sampler: ImageSampler) -> Image {
    let size = Extent3d {
        width: width as u32,
        height: (pixels.len() / 4 / width.max(1)) as u32,
        depth_or_array_layers: 1,
    };
    let (kind, format) = (TextureDimension::D2, TextureFormat::Rgba8UnormSrgb);
    let mut image = Image::new(size, kind, pixels, format, RenderAssetUsages::RENDER_WORLD);
    image.sampler = sampler;
    image
}

/// Which part of a sheet of images of this size the one in `row` is.
fn in_sheet(row: usize, [width, height]: [usize; 2]) -> Option<Rect> {
    let [width, height, top] = [width, height, row * height].map(|side| side as f32);
    Some(Rect::new(0.0, top, width, top + height))
}

/// Makes all of her once. Her place and look are set as she lives.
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
    let pointer = CursorIcon::from(SystemCursorIcon::Pointer);
    commands.entity(window).insert(pointer);
    let camera = Camera {
        order: 1,
        clear_color: ClearColorConfig::Custom(Color::NONE),
        ..Default::default()
    };
    let target = RenderTarget::Window(WindowRef::Entity(window));
    // It sees nothing but the UI that names it.
    let layers = RenderLayers::none();
    let camera = commands.spawn((Camera2d, camera, target, layers, Msaa::Off));
    let camera = camera.id();

    let glow = images.add(sheet(SIDE, glows(), ImageSampler::linear()));
    let head = images.add(sheet(DOTS[0], parts(), ImageSampler::nearest()));
    let whole = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        ..Default::default()
    };
    let shown = |image, rect| {
        let image = ImageNode {
            image,
            rect,
            image_mode: NodeImageMode::Stretch,
            ..Default::default()
        };
        (Seen, image, whole.clone())
    };
    let glow = commands.spawn(shown(glow, None)).id();
    let [ears, face, eyes] = [Part::Ears, Part::Face, Part::Shut]
        .map(|part| shown(head.clone(), in_sheet(part.row(), DOTS)))
        .map(|part| commands.spawn(part).id());
    let head = commands
        .spawn((Seen, whole.clone()))
        .add_children(&[ears, face, eyes])
        .id();
    let number = (
        Seen,
        Text::default(),
        TextFont::from_font_size(10.0),
        TextColor(LIGHT),
        TextLayout::default().with_justify(Justify::Center),
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            bottom: px(0),
            ..Default::default()
        },
    );
    let number = commands.spawn(number).id();
    let middle = Node {
        width: px(her().width()),
        height: px(her().height()),
        ..Default::default()
    };
    let middle = commands
        .spawn(middle)
        .add_children(&[glow, head, number])
        .id();

    let written = commands.spawn((Seen, beside::grid(window))).id();
    let board = Node {
        position_type: PositionType::Absolute,
        display: Display::None,
        min_height: px(BOX),
        padding: UiRect::axes(px(PAD - RIM), px(4)),
        border: UiRect::all(px(RIM)),
        border_radius: BorderRadius::all(px(BOX / 2.0)),
        align_items: AlignItems::Center,
        ..Default::default()
    };
    let board = commands
        .spawn((Seen, board, BackgroundColor(DARK), BorderColor::all(EDGE)))
        .add_child(written)
        .id();

    let now = time.elapsed();
    let life = Life {
        mood: Mood::Resting,
        since: now,
        blink: now + OPEN,
        shut: now,
        dropped: None,
        held: None,
        room: WIDEST,
        rows: 1,
        up: true,
    };
    let body = Body {
        camera,
        glow,
        head,
        ears,
        eyes,
        number,
        board,
    };
    let all = Node {
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..whole
    };
    commands
        .spawn((all, UiTargetCamera(camera), body, life))
        .add_children(&[middle, board]);
}

/// All of her goes with her window.
fn leave(_: On<Remove<FoxWindow>>, bodies: Query<(Entity, &Body)>, mut commands: Commands) {
    for (body, parts) in &bodies {
        commands.entity(parts.camera).despawn();
        commands.entity(body).despawn();
    }
}

/// Her head in her window, in logical pixels.
fn head() -> Rect {
    let [left, top, wide, high] = HEAD_AT.map(|side| side as f32);
    let from = her().min + Vec2::new(left, top);
    Rect::from_corners(from, from + Vec2::new(wide, high))
}

/// Where her window is, in logical pixels, once it is anywhere.
fn place(window: &Window) -> Option<Vec2> {
    match window.position {
        WindowPosition::At(at) => Some(at.as_vec2() / window.scale_factor()),
        _ => None,
    }
}

/// The screen she is on. Of a window that is on two, macOS names the one with more of it, which need
/// not be hers.
fn screen<'a>(
    window: &Window,
    on: Option<&OnMonitor>,
    screens: &'a Query<&Monitor>,
) -> Option<&'a Monitor> {
    let named = on.and_then(|on| screens.get(on.0).ok());
    let Some(at) = place(window).filter(|_| AMONG_ALL) else {
        return named;
    };
    let at = at + head().center();
    let has = |screen: &&Monitor| {
        let size = Vec2::new(screen.physical_width as f32, screen.physical_height as f32);
        let (corner, scale) = (
            screen.physical_position.as_vec2(),
            screen.scale_factor as f32,
        );
        Rect::from_corners(corner / scale, (corner + size) / scale).contains(at)
    };
    screens.iter().find(has).or(named)
}

/// Where her head's middle is on her screen, and among all, in logical pixels.
fn middle(window: &Window, screen: &Monitor) -> Option<[Vec2; 2]> {
    let at = place(window)? + head().center();
    let corner = screen.physical_position.as_vec2() / window.scale_factor();
    Some(if AMONG_ALL {
        [at - corner, at]
    } else {
        [at, at + corner]
    })
}

/// Takes what the mouse does to her: a drag carries her, a press without one calls her, and a long one
/// is the talk key where there is voice.
fn be_touched(
    mut buttons: MessageReader<MouseButtonInput>,
    mouse: Res<Mouse>,
    shown: Res<Shown>,
    time: Res<Time<Real>>,
    window: Single<(Entity, &mut Window), With<FoxWindow>>,
    life: Single<&mut Life>,
    mut did: MessageWriter<Did>,
    can_talk: Option<Res<CanTalk>>,
    mut keys: MessageWriter<TalkKey>,
) {
    let (hers, mut window) = window.into_inner();
    let mut life = life.into_inner();
    if !shown.0.hears && life.held.take().is_some_and(|held| held.talks) {
        keys.write(TalkKey::Up(Instant::now()));
    }
    let left =
        |input: &&MouseButtonInput| input.window == hers && input.button == MouseButton::Left;
    for input in buttons.read().filter(left) {
        if input.state == ButtonState::Pressed {
            let on_her = window
                .cursor_position()
                .is_some_and(|at| head().contains(at));
            let from = place(&window).unwrap_or_default();
            let grab = mouse.0.map(|mouse| mouse / window.scale_factor() - from);
            life.held = (on_her && shown.0.hears).then_some(Held {
                from,
                grab,
                dragged: false,
                since: Instant::now(),
                talks: false,
            });
            continue;
        }
        carry(&mut life, &mut window, &mouse);
        match life.held.take() {
            Some(held) if held.talks => _ = keys.write(TalkKey::Up(Instant::now())),
            Some(held) if held.dragged => life.dropped = Some(time.elapsed()),
            Some(_) => _ = did.write(Did::Called),
            None => {}
        }
    }
    carry(&mut life, &mut window, &mouse);
    if let Some(held) = &mut life.held
        && can_talk.is_some()
        && !held.talks
        && !held.dragged
        && held.since.elapsed() >= HOLD
    {
        held.talks = true;
        keys.write(TalkKey::Down(held.since));
    }
}

/// Keeps what is held of her under the mouse.
fn carry(life: &mut Life, window: &mut Mut<Window>, mouse: &Mouse) {
    let Some(held) = life.held.as_mut().filter(|held| !held.talks) else {
        return;
    };
    let (Some(grab), Some(mouse)) = (held.grab, mouse.0) else {
        return;
    };
    let scale = window.scale_factor();
    let to = mouse / scale - grab;
    held.dragged |= to.distance(held.from) >= DRAG;
    let to = WindowPosition::At((to * scale).round().as_ivec2());
    if held.dragged && window.position != to {
        window.position = to;
    }
}

/// How many cells of text the box has at most in this much room.
fn columns(room: f32) -> u16 {
    ((room - 2.0 * PAD) / (CELL + 0.5)).max(1.0) as u16
}

/// Whether the box goes to the right of her, and how much room it has there, with her middle here on a
/// screen this `wide`.
fn side(middle: f32, wide: f32) -> (bool, f32) {
    let taken = HEAD_AT[2] as f32 / 2.0 + GAP;
    let [left, right] = [middle, wide - middle].map(|room| (room - taken).clamp(0.0, WIDEST));
    (right > left, left.max(right))
}

/// Whether the box grows up from her, and how many rows it has room for, with her middle here on a
/// screen this `high`.
fn rows(middle: f32, high: f32) -> (bool, u16) {
    let [up, down] = [middle, high - middle].map(|room| room.clamp(0.0, WINDOW[1] / 2.0));
    let more = (up.max(down) - BOX / 2.0).max(0.0) / ROW;
    (up >= down, 1 + more as u16)
}

/// Puts what is [`Shown`] beside her where there is room for it, and says where her window takes the
/// mouse.
fn show(
    shown: Res<Shown>,
    window: Single<(Entity, &Window, Option<&OnMonitor>, Option<&Solid>), With<FoxWindow>>,
    screens: Query<&Monitor>,
    body: Single<(&Body, &mut Life)>,
    mut nodes: Query<&mut Node>,
    mut texts: Query<&mut Text>,
    mut commands: Commands,
) {
    let (hers, window, on, solid) = *window;
    let (body, mut life) = body.into_inner();
    let look = &shown.0;
    let screen = self::screen(window, on, &screens);
    let on_screen = screen.and_then(|screen| {
        let [here, _] = middle(window, screen)?;
        let size = Vec2::new(screen.physical_width as f32, screen.physical_height as f32);
        Some((here, size / window.scale_factor()))
    });
    let (here, size) = on_screen.unwrap_or((Vec2::MAX, Vec2::MAX));
    let (right, room) = side(here.x, size.x);
    (life.up, life.rows) = rows(here.y, size.y);
    life.room = room;
    if let Ok(mut node) = nodes.get_mut(body.board) {
        let mut new = node.clone();
        new.display = match look.line || look.said.is_some() {
            true => Display::Flex,
            false => Display::None,
        };
        let level = px((WINDOW[1] - BOX) / 2.0);
        (new.top, new.bottom) = if life.up {
            (Val::Auto, level)
        } else {
            (level, Val::Auto)
        };
        let there = px(head().max.x + GAP);
        (new.left, new.right) = if right {
            (there, Val::Auto)
        } else {
            (Val::Auto, there)
        };
        node.set_if_neq(new);
    }
    if let Ok(mut number) = texts.get_mut(body.number) {
        let digits = look.number.map(|number| number.to_string());
        number.set_if_neq(Text(digits.unwrap_or_default()));
    }

    let mut now = Vec::new();
    if look.hears {
        now.push(head());
    }
    if look.line {
        let wide = f32::from(columns(room)) * CELL + 2.0 * PAD;
        let left = if right {
            head().max.x + GAP
        } else {
            head().min.x - GAP - wide
        };
        let top = her().center().y - BOX / 2.0;
        now.push(Rect::new(left, top, left + wide, top + BOX));
    }
    if solid.is_none_or(|solid| solid.0 != now) {
        commands.entity(hers).insert(Solid(now));
    }
}

/// How she moves in a mood: how long a step is, none for one that is still, and in each step how far
/// up her head is, how far down her ears, and how far right her eyes, in her own pixels.
fn steps(mood: Mood) -> (u64, [[i32; 3]; 4]) {
    let rest = [0; 3];
    match mood {
        Mood::Resting | Mood::Listening => (0, [rest; 4]),
        // Her eyes go over the screen.
        Mood::Looking => (450, [[0, 0, -1], rest, [0, 0, 1], rest]),
        // She nods along.
        Mood::Acting => (250, [rest, [1, 0, 0], rest, [1, 0, 0]]),
        // Now and then her ears twitch.
        Mood::Thinking => (400, [rest, rest, rest, [0, 1, 0]]),
        Mood::Stopped => (0, [[0, 1, 0]; 4]),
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
    screens: Query<&Monitor>,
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
    let (every, steps) = steps(mood);
    let long = now.saturating_sub(life.since).as_millis() as u64;
    let step = long.checked_div(every).unwrap_or(0) % 4;
    let [up, mut ears, right] = steps.get(step as usize).copied().unwrap_or_default();
    let (mut head, mut eyes) = (IVec2::new(0, -up), IVec2::new(right, 0));
    // Until when she stays as she is now.
    let mut next = (every > 0).then_some(Duration::from_millis(every));

    let screen = self::screen(window, on, &screens);
    if mood != Mood::Looking
        && let Some([_, middle]) = screen.and_then(|screen| self::middle(window, screen))
        && let Some(mouse) = mouse.0
    {
        eyes = towards(mouse / scale - middle);
    }
    if life.held.as_ref().is_some_and(|held| held.dragged) {
        ears = 1;
    }
    // The frame in which a press has become a long one.
    if let Some(held) = life
        .held
        .as_ref()
        .filter(|held| !held.talks && !held.dragged)
        && let Some(left) = HOLD.checked_sub(held.since.elapsed())
    {
        let left = left + Duration::from_millis(1);
        next = Some(next.map_or(left, |next| next.min(left)));
    }
    if let Some(dropped) = life.dropped {
        let shake = now.saturating_sub(dropped).as_millis() / SHAKE.as_millis();
        if let Some(aside) = SHAKES.get(shake as usize) {
            head.x = *aside;
            ears = aside.abs();
            next = Some(SHAKE);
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
    let look = if now < life.shut {
        let left = life.shut - now;
        next = Some(next.map_or(left, |next| next.min(left)));
        Part::Shut
    } else {
        Part::Eyes(mood)
    };

    // Whole pixels of the screen for each of hers.
    let dot = (HEAD_AT[2] as f32 / DOTS[0] as f32 * scale)
        .round()
        .max(1.0);
    let size = Vec2::from(DOTS.map(|dots| dots as f32)) * dot;
    let corner = ((her().size() * scale - size) / 2.0).round();
    for (part, at, size) in [
        (body.head, corner + head.as_vec2() * dot, Some(size)),
        (body.ears, Vec2::new(0.0, ears as f32 * dot), None),
        (body.eyes, eyes.as_vec2() * dot, None),
    ] {
        let Ok(mut node) = nodes.get_mut(part) else {
            continue;
        };
        let mut new = node.clone();
        (new.left, new.top) = (px(at.x / scale), px(at.y / scale));
        if let Some(size) = size {
            (new.width, new.height) = (px(size.x / scale), px(size.y / scale));
        }
        node.set_if_neq(new);
    }
    let glow = Mood::ALL.iter().position(|one| *one == mood).unwrap_or(0);
    for (part, rect) in [
        (body.glow, in_sheet(glow, [SIDE; 2])),
        (body.eyes, in_sheet(look.row(), DOTS)),
    ] {
        if let Ok(image) = images.get_mut(part) {
            image
                .map_unchanged(|image| &mut image.rect)
                .set_if_neq(rect);
        }
    }

    if let Some(next) = next {
        commands.entity(id).insert(KeepAwake(next));
    } else if awake {
        commands.entity(id).remove::<KeepAwake>();
    }
}

#[cfg(test)]
mod tests;

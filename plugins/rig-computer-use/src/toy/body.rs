//! Draws the fox in her window, as `figure` has her.
//!
//! She is Bevy UI under a camera of her own, whose target is her window. `frame` has that camera draw
//! only when there is something new. What moves her asks for the next frame it needs, and at rest she
//! asks for none. `beside` is what is written beside her, and `hands` what is done to her.
//! `mark` is the small microphone above her.

mod beside;
mod frame;
mod hands;
mod mark;

use std::time::Duration;

use bevy::asset::{AssetEventSystems, Assets, Handle, RenderAssetUsages};
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ClearColorConfig, RenderTarget};
use bevy::image::{Image, ImageSampler};
use bevy::math::{Rect, Vec2};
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
    CursorIcon, Monitor, OnMonitor, RawHandleWrapper, SystemCursorIcon, Window, WindowPosition,
    WindowRef,
};
use bevy_ecs::prelude::*;
use rig_basics::orchestrator::TalkKey;
use rig_harness::prelude::*;

use super::{FoxWindow, Hers, KeyName, Mouse, Mused, Shown, Solid, ToySystems, WINDOW, her};
use crate::figure::{Around, CELL as OWN, Figure, Hand, Picture, STAGE, Talk};
use crate::sense::Feeler;
use frame::Seen;
use hands::{HOLD, Held};

/// How high the box beside her is with one row, level with her, and what each more adds.
const BOX: f32 = 32.0;
const ROW: f32 = 21.0;
/// Between it and her.
const GAP: f32 = 4.0;
/// Its edge, as wide as one of her own pixels, and from its end to its text, the edge included.
const RIM: f32 = 2.0;
const PAD: f32 = 12.0;
/// The widest it can be.
const WIDEST: f32 = WINDOW[0] / 2.0 - 48.0;
/// How wide a cell of Rig's text is, but for what makes it whole pixels of the screen.
const CELL: f32 = 9.0;

const DARK: Color = Color::BLACK;
const EDGE: Color = Color::srgb_u8(125, 129, 140);
/// The one warm colour, of where the person writes.
const WARM: Color = Color::srgb_u8(240, 138, 75);
const LIGHT: Color = Color::srgb_u8(214, 217, 224);

/// How long the line waits to be shown for the keys to be hers, where nobody says that they are.
const KEYS: Duration = Duration::from_millis(400);

/// How long it takes at most until she looks around while something is open.
const SOON: Duration = Duration::from_secs(1);
/// Whether a window's place is among all screens, as the mouse's is, or on its own.
const AMONG_ALL: bool = cfg!(target_os = "macos");

/// On the node that all of her is under.
#[derive(Component)]
struct Body {
    camera: Entity,
    figure: Entity,
    picture: Handle<Image>,
    number: Entity,
    board: Entity,
    mark: Entity,
}

/// What she is in the middle of.
#[derive(Component)]
struct Life {
    figure: Figure,
    /// Where she is in her window, in logical pixels, and what was drawn of her last.
    at: Rect,
    drawn: Option<Picture>,
    /// Where the mouse was on her, without a button.
    strokes: Option<Vec2>,
    held: Option<Held>,
    /// How far a finger petted her since she felt it last, in logical pixels.
    petted: f64,
    /// Where the small microphone is in her window while it is there.
    mark: Option<Rect>,
    /// Where her middle is on her screen, and how large that is, in logical pixels.
    screen: Option<(Vec2, Vec2)>,
    /// Since when the line is open, and whether it is shown: once what is typed comes to it.
    opened: Option<Duration>,
    listens: bool,
    /// How wide what is beside her can be, in logical pixels, how many rows it has at most, and
    /// whether it grows up from her.
    room: f32,
    rows: u16,
    up: bool,
}

/// Draws her in the entity with [`FoxWindow`] while there is one.
pub fn add(app: &mut App) {
    frame::add(app);
    let wake = app.world().get_resource::<Wake>().cloned();
    let feeler = wake.map_or_else(Feeler::none, Feeler::start);
    app.insert_resource(Feels(feeler))
        .init_resource::<Mouse>()
        .init_resource::<Hers>()
        .init_resource::<Mused>()
        .init_resource::<KeyName>()
        .add_message::<TalkKey>()
        .add_observer(appear)
        .add_observer(leave)
        .add_systems(
            Update,
            (
                (hands::be_touched, beside::be_typed)
                    .chain()
                    .before(ToySystems::Face),
                (mark::show, show, beside::write)
                    .chain()
                    .after(ToySystems::Face),
            )
                .run_if(any_with_component::<Body>),
        )
        .add_systems(
            PostUpdate,
            (
                move_about
                    .before(UiSystems::Prepare)
                    .before(AssetEventSystems),
                (beside::place, frame::draw)
                    .chain()
                    .after(UiSystems::PostLayout)
                    .after(UiSystems::Stack),
            )
                .in_set(ToySystems::Body)
                .run_if(any_with_component::<Body>),
        );
}

/// What she feels of the computer.
#[derive(Resource)]
struct Feels(Feeler);

/// An image this wide of `pixels`.
fn sheet(width: usize, pixels: Vec<u8>, sampler: ImageSampler) -> Image {
    let size = Extent3d {
        width: width as u32,
        height: (pixels.len() / 4 / width.max(1)) as u32,
        depth_or_array_layers: 1,
    };
    let (kind, format) = (TextureDimension::D2, TextureFormat::Rgba8UnormSrgb);
    let mut image = Image::new(size, kind, pixels, format, RenderAssetUsages::default());
    image.sampler = sampler;
    image
}

/// Makes all of her once. Her place and look are set as she lives.
fn appear(
    added: On<Add<FoxWindow>>,
    images: Option<ResMut<Assets<Image>>>,
    time: Res<Time<Real>>,
    hers: Res<Hers>,
    feels: Res<Feels>,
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

    let figure = Figure::new(hers.0.clone(), time.elapsed_secs_f64());
    let picture = images.add(sheet(STAGE[0], pixels(&figure), ImageSampler::nearest()));
    feels.0.is_needed(true);
    let whole = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        ..Default::default()
    };
    let shown = |image| {
        let image = ImageNode {
            image,
            image_mode: NodeImageMode::Stretch,
            ..Default::default()
        };
        (Seen, image, whole.clone())
    };
    let drawn = commands.spawn(shown(picture.clone())).id();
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
    let middle = commands.spawn(middle).add_children(&[drawn, number]).id();

    let written = commands.spawn((Seen, beside::grid(window))).id();
    let board = Node {
        position_type: PositionType::Absolute,
        display: Display::None,
        min_height: px(BOX),
        padding: UiRect::axes(px(PAD - RIM), px(4)),
        border: UiRect::all(px(RIM)),
        border_radius: BorderRadius::all(px(2.0 * RIM)),
        align_items: AlignItems::Center,
        ..Default::default()
    };
    let board = commands
        .spawn((Seen, board, BackgroundColor(DARK), BorderColor::all(EDGE)))
        .add_child(written)
        .id();

    let mark = commands.spawn(mark::picture(&mut images)).id();

    let life = Life {
        at: bounds(&figure),
        figure,
        drawn: None,
        strokes: None,
        held: None,
        petted: 0.0,
        mark: None,
        screen: None,
        opened: None,
        listens: false,
        room: WIDEST,
        rows: 1,
        up: true,
    };
    let body = Body {
        camera,
        figure: drawn,
        picture,
        number,
        board,
        mark,
    };
    let all = Node {
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..whole
    };
    commands
        .spawn((all, UiTargetCamera(camera), body, life))
        .add_children(&[middle, board, mark]);
}

/// All of her goes with her window.
fn leave(
    _: On<Remove<FoxWindow>>,
    bodies: Query<(Entity, &Body)>,
    feels: Res<Feels>,
    mut commands: Commands,
) {
    feels.0.is_needed(false);
    for (body, parts) in &bodies {
        commands.entity(parts.camera).despawn();
        commands.entity(body).despawn();
    }
}

/// Where she is in her window, in logical pixels.
fn bounds(figure: &Figure) -> Rect {
    let [left, top, right, bottom] = figure.bounds(WINDOW);
    Rect::new(left, top, right, bottom)
}

/// Her picture as red, green, blue and alpha.
fn pixels(figure: &Figure) -> Vec<u8> {
    let pixels = figure.stage().pixels.into_iter();
    let pixels = pixels.flat_map(|pixel| match pixel {
        Some([red, green, blue]) => [red, green, blue, 255],
        None => [0; 4],
    });
    pixels.collect()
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
    let at = at + her().center();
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

/// Where her middle is on her screen, and among all, in logical pixels.
fn middle(window: &Window, screen: &Monitor) -> Option<[Vec2; 2]> {
    let at = place(window)? + her().center();
    let corner = screen.physical_position.as_vec2() / window.scale_factor();
    Some(if AMONG_ALL {
        [at - corner, at]
    } else {
        [at, at + corner]
    })
}

/// How many cells of text the box has at most in this much room.
fn columns(room: f32) -> u16 {
    ((room - 2.0 * PAD) / (CELL + 0.5)).max(1.0) as u16
}

/// Whether the box goes to the right of her, and how much room it has there, with the middle of her
/// window here on a screen this `wide`, and her own shape there in it.
fn side(middle: f32, wide: f32, her: Rect) -> (bool, f32) {
    let own = WINDOW[0] / 2.0;
    let [left, right] = [
        middle - (own - her.min.x),
        wide - middle - (her.max.x - own),
    ]
    .map(|room| (room - GAP).clamp(0.0, WIDEST));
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
    time: Res<Time<Real>>,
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
    life.opened = look.line.then(|| life.opened.unwrap_or(time.elapsed()));
    life.listens = life
        .opened
        .is_some_and(|opened| life.listens || window.focused || time.elapsed() >= opened + KEYS);
    let screen = self::screen(window, on, &screens);
    let on_screen = screen.and_then(|screen| {
        let [here, _] = middle(window, screen)?;
        let size = Vec2::new(screen.physical_width as f32, screen.physical_height as f32);
        Some((here, size / window.scale_factor()))
    });
    life.screen = on_screen;
    let (here, size) = on_screen.unwrap_or((Vec2::MAX, Vec2::MAX));
    let (right, room) = side(here.x, size.x, life.at);
    (life.up, life.rows) = rows(here.y, size.y);
    life.room = room;
    if let Ok(mut node) = nodes.get_mut(body.board) {
        let mut new = node.clone();
        new.display = match look.line || look.said.is_some() {
            // Until the line is shown there is what was there.
            true if look.line && !life.listens => new.display,
            true => Display::Flex,
            false => Display::None,
        };
        let level = px((WINDOW[1] - BOX) / 2.0);
        (new.top, new.bottom) = if life.up {
            (Val::Auto, level)
        } else {
            (level, Val::Auto)
        };
        (new.left, new.right) = if right {
            (px(life.at.max.x + GAP), Val::Auto)
        } else {
            (Val::Auto, px(WINDOW[0] - life.at.min.x + GAP))
        };
        node.set_if_neq(new);
    }
    if let Ok(mut number) = texts.get_mut(body.number) {
        let digits = look.number.map(|number| number.to_string());
        number.set_if_neq(Text(digits.unwrap_or_default()));
    }

    let mut now = Vec::new();
    if look.hears {
        now.push(life.at);
    }
    if look.line {
        let wide = f32::from(columns(room)) * CELL + 2.0 * PAD;
        let left = if right {
            life.at.max.x + GAP
        } else {
            life.at.min.x - GAP - wide
        };
        let top = her().center().y - BOX / 2.0;
        now.push(Rect::new(left, top, left + wide, top + BOX));
    }
    // Else the mouse would be gone from her before it is known where she was let go of.
    now.extend(life.mark.map(|mark| mark.inflate(mark::NEAR)));
    if solid.is_none_or(|solid| solid.0 != now) {
        commands.entity(hers).insert(Solid(now));
    }
}

/// Where the mouse is from her when it is this far, in logical pixels: not on her, where it is no way
/// to look.
fn towards(mouse: Vec2) -> [i32; 2] {
    if mouse.length() < 32.0 {
        return [0; 2];
    }
    mouse.normalize_or_zero().round().as_ivec2().to_array()
}

/// How far the mouse went over her without a button since the last frame, in logical pixels.
fn strokes(life: &mut Life, window: &Window) -> f64 {
    let on_her = window.cursor_position();
    let on_her = on_her.filter(|at| life.held.is_none() && life.at.contains(*at));
    let was = std::mem::replace(&mut life.strokes, on_her);
    let far = was.zip(on_her).map(|(was, now)| was.distance(now));
    f64::from(far.unwrap_or_default())
}

/// Has her live, and draws her anew when she looks different.
fn move_about(
    time: Res<Time<Real>>,
    shown: Res<Shown>,
    mouse: Res<Mouse>,
    hers: Res<Hers>,
    feels: Res<Feels>,
    window: Single<(&Window, Option<&OnMonitor>, Has<RawHandleWrapper>), With<FoxWindow>>,
    screens: Query<&Monitor>,
    body: Single<(Entity, &Body, &mut Life, Has<KeepAwake>)>,
    mut nodes: Query<&mut Node>,
    mut shows: Query<&mut ImageNode>,
    mut images: ResMut<Assets<Image>>,
    mut mused: ResMut<Mused>,
    mut commands: Commands,
) {
    let (window, on, there) = *window;
    let (id, body, mut life, awake) = body.into_inner();
    let life = &mut *life;
    let (now, look, scale) = (time.elapsed_secs_f64(), &shown.0, window.scale_factor());
    let screen = self::screen(window, on, &screens);
    let middle = screen.and_then(|screen| self::middle(window, screen));
    let away = middle.zip(mouse.0);
    let away = away.map(|([_, middle], mouse)| mouse / scale - middle);
    let around = Around {
        mood: look.mood,
        talk: look.talk,
        reached: look.reached,
        waits: look.waits,
        beside: look.line || look.said.is_some(),
        hand: match &life.held {
            Some(held) if held.dragged => Hand::Carries,
            Some(_) => Hand::Down,
            None => Hand::None,
        },
        stroked: strokes(life, window) + std::mem::take(&mut life.petted),
        mouse: away.map_or([0; 2], towards),
        senses: feels.0.felt(),
    };
    life.figure.become_fox(&hers.0, now);
    let mut next = life.figure.lives(now, &around).map(Duration::from_secs_f64);
    // What is open or on its way may wait for a time without a wake.
    if !there || look.line || look.talk != Talk::None || life.held.is_some() {
        next = Some(next.unwrap_or(SOON).min(SOON));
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
    // And the one in which a line is shown without them.
    if let Some(opened) = life.opened.filter(|_| !life.listens) {
        let left = (opened + KEYS).saturating_sub(time.elapsed());
        next = Some(next.map_or(left, |next| next.min(left)));
    }
    if life.figure.is_new(&mut life.drawn) {
        life.at = bounds(&life.figure);
        if let Some(mut image) = images.get_mut(&body.picture) {
            image.data = Some(pixels(&life.figure));
        }
        if let Ok(mut show) = shows.get_mut(body.figure) {
            show.set_changed();
        }
    }
    let says = life.figure.says().map(str::to_owned);
    mused.set_if_neq(Mused(says));

    // Whole pixels of the screen for each of hers.
    let dot = (OWN as f32 * scale).round().max(1.0);
    let size = Vec2::from(STAGE.map(|side| side as f32)) * dot;
    if let Ok(mut node) = nodes.get_mut(body.figure) {
        let corner = ((her().size() * scale - size) / 2.0).round() / scale;
        let mut new = node.clone();
        (new.left, new.top) = (px(corner.x), px(corner.y));
        (new.width, new.height) = (px(size.x / scale), px(size.y / scale));
        node.set_if_neq(new);
    }

    if let Some(next) = next {
        commands.entity(id).insert(KeepAwake(next));
    } else if awake {
        commands.entity(id).remove::<KeepAwake>();
    }
}

#[cfg(test)]
mod tests;

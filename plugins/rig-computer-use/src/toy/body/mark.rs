//! The small microphone that is there while she is held to talk. Who slides onto it and lets go
//! there leaves the microphone open.

use bevy::asset::Assets;
use bevy::image::{Image, ImageSampler};
use bevy::math::{Rect, Vec2};
use bevy::prelude::{Display, ImageNode, Node, NodeImageMode, PositionType, px};
use bevy::window::Window;
use bevy_ecs::prelude::*;

use super::frame::Seen;
use super::{Body, Life, WINDOW, sheet};
use crate::toy::{CanCall, FoxWindow};

/// A side of it in logical pixels, three for each of its own.
const SIDE: f32 = 48.0;
/// From her to it, so that the finger that holds her does not hide it.
const GAP: f32 = 20.0;
/// From it to the edge of the screen, at least.
const EDGE: f32 = 12.0;
/// How far beside it a finger still means it.
pub const NEAR: f32 = 8.0;

const ART: [&[u8; 16]; 16] = [
    b"  ############  ",
    b" #............# ",
    b"#......##......#",
    b"#.....####.....#",
    b"#.....####.....#",
    b"#.....####.....#",
    b"#...#.####.#...#",
    b"#...#.####.#...#",
    b"#...#..##..#...#",
    b"#....#....#....#",
    b"#.....####.....#",
    b"#......##......#",
    b"#......##......#",
    b"#....######....#",
    b" #............# ",
    b"  ############  ",
];

/// White on black, and below that on orange, as it is under the finger.
fn pixels() -> Vec<u8> {
    let looks = [
        ([255, 255, 255, 255], [0, 0, 0, 255]),
        ([0, 0, 0, 255], [240, 138, 75, 255]),
    ];
    let drawn = looks.iter().flat_map(|&(line, ground)| {
        let dots = ART.iter().flat_map(|row| row.iter());
        dots.flat_map(move |dot| match dot {
            b'#' => line,
            b'.' => ground,
            _ => [0; 4],
        })
    });
    drawn.collect()
}

pub fn picture(images: &mut Assets<Image>) -> impl Bundle {
    let image = images.add(sheet(16, pixels(), ImageSampler::nearest()));
    let node = Node {
        position_type: PositionType::Absolute,
        display: Display::None,
        width: px(SIDE),
        height: px(SIDE),
        ..Default::default()
    };
    let image = ImageNode {
        image,
        image_mode: NodeImageMode::Stretch,
        rect: Some(look(false)),
        ..Default::default()
    };
    (Seen, node, image)
}

fn look(under: bool) -> Rect {
    let top = if under { 16.0 } else { 0.0 };
    Rect::new(0.0, top, 16.0, top + 16.0)
}

/// Where it is in her window: above her, or below her where there is no room, and clear of the
/// edges of the screen. `on` is where her window's corner is on the screen, and how large that is.
pub fn place(her: Rect, on: Option<(Vec2, Vec2)>) -> Rect {
    let least = EDGE + SIDE / 2.0;
    let mut middle = Vec2::new(her.center().x, her.min.y - GAP - SIDE / 2.0);
    if let Some((corner, size)) = on {
        if corner.y + middle.y < least {
            middle.y = her.max.y + GAP + SIDE / 2.0;
        }
        let most = (size.x - least - corner.x).max(least - corner.x);
        middle.x = middle.x.clamp(least - corner.x, most);
    }
    Rect::from_center_size(middle, Vec2::splat(SIDE))
}

/// Whether the finger is on it.
pub fn is_meant(mark: Option<Rect>, finger: Option<Vec2>) -> bool {
    mark.zip(finger)
        .is_some_and(|(mark, finger)| mark.inflate(NEAR).contains(finger))
}

/// Shows it while she is held to talk, where a call can stay open.
pub fn show(
    window: Single<&Window, With<FoxWindow>>,
    body: Single<(&Body, &mut Life)>,
    can_call: Option<Res<CanCall>>,
    mut marks: Query<(&mut Node, &mut ImageNode)>,
) {
    let (body, mut life) = body.into_inner();
    let talks = life.held.as_ref().is_some_and(|held| held.talks) && can_call.is_some();
    let now = talks.then(|| {
        let middle = Vec2::from(WINDOW) / 2.0;
        let on = life.screen.map(|(here, size)| (here - middle, size));
        life.mark.unwrap_or_else(|| place(life.at, on))
    });
    life.mark = now;
    let Ok((mut node, image)) = marks.get_mut(body.mark) else {
        return;
    };
    let mut new = node.clone();
    new.display = if now.is_some() {
        Display::Flex
    } else {
        Display::None
    };
    if let Some(mark) = now {
        (new.left, new.top) = (px(mark.min.x), px(mark.min.y));
    }
    node.set_if_neq(new);
    let under = is_meant(now, window.cursor_position());
    image
        .map_unchanged(|image| &mut image.rect)
        .set_if_neq(Some(look(under)));
}

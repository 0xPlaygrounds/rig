//! The desktop of the agent you look at, live beside the terminal in Rig's window.

use std::sync::Arc;

use bevy::asset::{Assets, Handle, RenderAssetUsages};
use bevy::image::Image;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::ui::widget::ImageNode;
use bevy::ui::{AlignItems, FlexDirection, JustifyContent, Node, Val};
use bevy::window::{PrimaryWindow, Window};
use rig_harness::prelude::*;
use rig_tui::WindowPlugin;

use crate::desk::Place;
use crate::screen::Picture;
use crate::tool::AgentDesktop;
use crate::virtual_desktop::SIZE;

/// Whether the person wants to see it.
#[derive(Resource)]
struct Wanted(bool);

/// The node that holds the terminal and the picture.
#[derive(Component)]
struct Split;

/// The node that shows the picture, and which one it shows: two desktops count their own, so a count
/// alone would take one agent's for another's.
#[derive(Component)]
struct Live {
    image: Handle<Image>,
    pixels: Arc<Vec<u8>>,
}

impl Live {
    fn shows(&self, picture: &Picture) -> bool {
        Arc::ptr_eq(&self.pixels, &picture.pixels)
    }
}

pub fn add(app: &mut App) {
    app.insert_resource(Wanted(true))
        .add_command(
            "virtual-desktop",
            "Show or hide the agent's virtual desktop, live beside the terminal in Rig's window",
            toggle,
        )
        .add_systems(Update, follow);
}

fn toggle(
    In(args): In<CommandArgs>,
    windows: Query<(), With<PrimaryWindow>>,
    mut wanted: ResMut<Wanted>,
    mut notices: MessageWriter<Notice>,
) {
    if windows.is_empty() {
        let why = "The desktop is shown only in Rig's window: start it with `rig --window`.";
        notices.write(Notice::warn(args.agent, why));
        return;
    }
    wanted.0 = !wanted.0;
    let state = if wanted.0 {
        "shown while it runs"
    } else {
        "hidden; it goes on working"
    };
    notices.write(Notice::info(
        args.agent,
        format!("The agent's desktop is {state}."),
    ));
}

/// Which way the window is split, and the picture's size in it: beside the terminal in a wide
/// window and below it in a tall one, at most half of it.
fn layout(width: f32, height: f32) -> (FlexDirection, f32, f32) {
    let ratio = SIZE[0] as f32 / SIZE[1] as f32;
    if width >= height {
        let across = (width / 2.0).min(height * ratio);
        (FlexDirection::Row, across, across / ratio)
    } else {
        let down = (height / 2.0).min(width / ratio);
        (FlexDirection::Column, down * ratio, down)
    }
}

fn image(picture: &Picture) -> Image {
    let size = Extent3d {
        width: SIZE[0],
        height: SIZE[1],
        depth_or_array_layers: 1,
    };
    let (kind, format) = (TextureDimension::D2, TextureFormat::Bgra8UnormSrgb);
    let pixels = picture.pixels.to_vec();
    Image::new(size, kind, pixels, format, RenderAssetUsages::default())
}

/// Keeps the split window in step with the desktop of the agent looked at.
fn follow(
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    images: Option<ResMut<Assets<Image>>>,
    wanted: Res<Wanted>,
    looked_at: Option<Res<ShownAgent>>,
    desktops: Query<&AgentDesktop>,
    mut split: Query<(Entity, &mut Node), With<Split>>,
    mut live: Query<(&mut Live, &mut Node), Without<Split>>,
    mut commands: Commands,
) {
    let (Some(window), Some(mut images)) = (window, images) else {
        return;
    };
    let agent = looked_at.and_then(|agent| agent.0).filter(|_| wanted.0);
    let theirs = agent.and_then(|agent| desktops.get(agent).ok());
    let desktop = theirs.and_then(|theirs| theirs.0.place());
    let picture = desktop.and_then(|desktop| desktop.desk().screen.picture().ok());
    let Some(picture) = picture.filter(|picture| picture.count > 0) else {
        return split
            .iter()
            .for_each(|(split, _)| commands.entity(split).despawn());
    };
    let (direction, width, height) = layout(window.width(), window.height());
    if let (Ok((_, mut split)), Ok((mut live, mut node))) = (split.single_mut(), live.single_mut())
    {
        if split.flex_direction != direction {
            split.flex_direction = direction;
        }
        if (node.width, node.height) != (Val::Px(width), Val::Px(height)) {
            (node.width, node.height) = (Val::Px(width), Val::Px(height));
        }
        if !live.shows(&picture)
            && let Some(mut shown) = images.get_mut(&live.image)
        {
            shown.data = Some(picture.pixels.to_vec());
            live.pixels = picture.pixels;
        }
        return;
    }
    let handle = images.add(image(&picture));
    let whole = Node {
        width: Val::Percent(100.0),
        height: Val::Percent(100.0),
        flex_direction: direction,
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..Default::default()
    };
    let terminal = Node {
        flex_grow: 1.0,
        flex_basis: Val::Px(0.0),
        min_width: Val::Px(0.0),
        min_height: Val::Px(0.0),
        align_self: bevy::ui::AlignSelf::Stretch,
        ..Default::default()
    };
    let shown = Node {
        width: Val::Px(width),
        height: Val::Px(height),
        flex_shrink: 0.0,
        ..Default::default()
    };
    commands.spawn((Split, whole)).with_children(|split| {
        split.spawn((terminal, WindowPlugin::surface_slot()));
        let live = Live {
            image: handle.clone(),
            pixels: picture.pixels,
        };
        split.spawn((live, shown, ImageNode::new(handle)));
    });
}

#[cfg(test)]
mod tests;

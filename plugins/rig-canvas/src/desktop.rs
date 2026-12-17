//! A pane watches one generation of the addressed agent's private desktop.
use crate::{
    client::{
        panes::{Buffer, PaneId},
        plugin::{NativeClient, PaneAreas},
    },
    screen::{LogicalRect, cell_rect_to_logical_px},
};
use bevy::{
    asset::RenderAssetUsages,
    image::{CompressedImageFormats, ImageSampler, ImageType},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    window::PrimaryWindow,
};
use bevy_ratatui::{
    WindowedContext,
    windowed::{TerminalSystems, TerminalTexture},
};
use rig_ecs::tasks::Wake;
use rig_native_client::preview::{Frame, Preview, Update as PreviewEvent};
use rig_tui::TuiFrame;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(crate) fn install(app: &mut App) {
    app.init_resource::<Views>().add_systems(
        PostUpdate,
        render
            .after(TerminalSystems::Sync)
            .before(bevy::ui::UiSystems::Prepare),
    );
}
struct View {
    agent: String,
    session: String,
    preview: Preview,
    image: Option<(Handle<Image>, f32)>,
    entity: Entity,
}
#[derive(Default, Resource)]
struct Views(BTreeMap<PaneId, View>);
fn decode(frame: Frame) -> Option<Image> {
    let usage = RenderAssetUsages::default();
    if frame.png {
        let data = &frame.bytes;
        if data.get(16..20)? != frame.width.to_be_bytes()
            || data.get(20..24)? != frame.height.to_be_bytes()
            || frame.width.checked_mul(frame.height)? > 4_194_304
        {
            return None;
        }
        Image::from_buffer(
            data,
            ImageType::Extension("png"),
            CompressedImageFormats::NONE,
            true,
            ImageSampler::linear(),
            usage,
        )
        .ok()
    } else {
        Some(Image::new(
            Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            frame.bytes,
            TextureFormat::Rgba8UnormSrgb,
            usage,
        ))
    }
}
fn fit(area: LogicalRect, aspect: f32) -> Node {
    let width = area.width.min(area.height * aspect);
    let height = width / aspect;
    Node {
        position_type: PositionType::Absolute,
        left: px(area.left + (area.width - width) / 2.),
        top: px(area.top + (area.height - height) / 2.),
        width: px(width),
        height: px(height),
        ..default()
    }
}
fn render(
    mut commands: Commands,
    mut views: ResMut<Views>,
    panes: Res<PaneAreas>,
    mut client: ResMut<NativeClient>,
    frame: Res<TuiFrame>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    texture: Option<Single<&TerminalTexture, With<WindowedContext>>>,
    scale: Res<UiScale>,
    wake: Res<Wake>,
    mut images: ResMut<Assets<Image>>,
) {
    let mut visible = BTreeSet::new();
    for (id, buffer, area) in &panes.0 {
        let Buffer::Desktop { session, agent } = buffer else {
            continue;
        };
        let Some(window) = window.as_deref() else {
            continue;
        };
        let Some(g) = texture.as_deref().and_then(|t| t.measured()) else {
            continue;
        };
        if frame.covered(*area)
            || frame.screen.width != g.grid().width
            || frame.screen.height != g.grid().height
            || client.slot(session).is_none_or(|s| s.stale.is_some())
        {
            continue;
        }
        let inner = area.inner(ratatui::layout::Margin::new(1, 1));
        let Some(rect) = cell_rect_to_logical_px(
            inner,
            g.grid(),
            g.logical_size(),
            g.cell_size(),
            window.size() / scale.0.max(0.01),
        ) else {
            continue;
        };
        visible.insert(*id);
        if views
            .0
            .get(id)
            .is_some_and(|v| &v.session != session || &v.agent != agent)
            && let Some(old) = views.0.remove(id)
        {
            commands.entity(old.entity).despawn();
        }
        if !views.0.contains_key(id) {
            let wake = (*wake).clone();
            let Ok(preview) = Preview::start(
                session.clone(),
                agent.clone(),
                Arc::new(move || wake.wake()),
            ) else {
                continue;
            };
            let entity = commands
                .spawn((Node::default(), Visibility::Hidden, GlobalZIndex(3)))
                .id();
            views.0.insert(
                *id,
                View {
                    agent: agent.clone(),
                    session: session.clone(),
                    preview,
                    image: None,
                    entity,
                },
            );
        }
        let Some(v) = views.0.get_mut(id) else {
            continue;
        };
        match v.preview.take() {
            Some(PreviewEvent::Frame(frame)) => {
                let Some(image) = decode(frame) else { continue };
                let aspect = image.width() as f32 / image.height() as f32;
                if let Some((h, ratio)) = &mut v.image
                    && let Some(mut old) = images.get_mut(h.id())
                {
                    *old = image;
                    *ratio = aspect;
                } else {
                    let h = images.add(image);
                    commands
                        .entity(v.entity)
                        .insert((ImageNode::new(h.clone()), Visibility::Visible));
                    v.image = Some((h, aspect));
                }
            }
            Some(PreviewEvent::Clear) => {
                v.image = None;
                commands
                    .entity(v.entity)
                    .insert(Visibility::Hidden)
                    .remove::<ImageNode>();
            }
            Some(PreviewEvent::Error(err)) => {
                v.image = None;
                commands
                    .entity(v.entity)
                    .insert(Visibility::Hidden)
                    .remove::<ImageNode>();
                client.notes.push(format!("Preview unavailable: {err}"));
            }
            None => {}
        }
        if let Some((_, ratio)) = v.image {
            commands.entity(v.entity).insert(fit(rect, ratio));
        }
    }
    views.0.retain(|id, v| {
        if visible.contains(id) {
            true
        } else {
            commands.entity(v.entity).despawn();
            false
        }
    });
}

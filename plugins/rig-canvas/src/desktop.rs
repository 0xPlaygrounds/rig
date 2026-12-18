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
use rig_native_client::preview::{Frame, Pointer, Preview, Update as PreviewEvent};
use rig_tui::TuiFrame;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::{Duration, Instant},
};

/// How long a click stays marked after its press.
const CLICK_SHOWN: Duration = Duration::from_millis(900);
/// The pointer marker's diameter at rest and while marking a click, in logical pixels.
const MARKER: f32 = 18.;
const MARKER_CLICK: f32 = 34.;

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
    /// The shown frame and its size in desktop pixels.
    image: Option<(Handle<Image>, [u32; 2])>,
    entity: Entity,
    /// Marks where the agent's pointer is.
    cursor: Entity,
    /// The presses last seen, and until when the newest click stays marked.
    presses: Option<u64>,
    click_until: Option<Instant>,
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
/// The largest rect of `size`'s aspect centred in `area`.
fn fitted(area: LogicalRect, [w, h]: [u32; 2]) -> LogicalRect {
    let aspect = w.max(1) as f32 / h.max(1) as f32;
    let width = area.width.min(area.height * aspect);
    let height = width / aspect;
    LogicalRect {
        left: area.left + (area.width - width) / 2.,
        top: area.top + (area.height - height) / 2.,
        width,
        height,
    }
}
/// Where desktop pixel `at` of a desktop `size` shown in `area` is, in logical pixels: the
/// pixel's centre, or `None` off the desktop.
fn locate(area: LogicalRect, size: [u32; 2], at: [u32; 2]) -> Option<Vec2> {
    let [w, h] = size;
    let [x, y] = at;
    if x >= w || y >= h {
        return None;
    }
    let shown = fitted(area, size);
    Some(Vec2::new(
        shown.left + (x as f32 + 0.5) * shown.width / w as f32,
        shown.top + (y as f32 + 0.5) * shown.height / h as f32,
    ))
}
fn absolute(rect: LogicalRect) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(rect.left),
        top: px(rect.top),
        width: px(rect.width),
        height: px(rect.height),
        ..default()
    }
}
/// The marker of a pointer at `centre`, larger and filled while a click is marked.
fn marker(centre: Vec2, clicking: bool) -> impl Bundle {
    let d = if clicking { MARKER_CLICK } else { MARKER };
    let rect = LogicalRect {
        left: centre.x - d / 2.,
        top: centre.y - d / 2.,
        width: d,
        height: d,
    };
    let fill = if clicking { 0.45 } else { 0.18 };
    (
        Node {
            border: UiRect::all(px(2.)),
            border_radius: BorderRadius::MAX,
            ..absolute(rect)
        },
        BorderColor::all(Color::srgb(1., 0.62, 0.1)),
        BackgroundColor(Color::srgba(1., 0.62, 0.1, fill)),
        Visibility::Visible,
    )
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
            commands.entity(old.cursor).despawn();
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
            let cursor = commands
                .spawn((Node::default(), Visibility::Hidden, GlobalZIndex(4)))
                .id();
            views.0.insert(
                *id,
                View {
                    agent: agent.clone(),
                    session: session.clone(),
                    preview,
                    image: None,
                    entity,
                    cursor,
                    presses: None,
                    click_until: None,
                },
            );
        }
        let Some(v) = views.0.get_mut(id) else {
            continue;
        };
        match v.preview.take() {
            Some(PreviewEvent::Frame(frame)) => {
                let Some(image) = decode(frame) else { continue };
                let size = [image.width(), image.height()];
                if let Some((h, shown)) = &mut v.image
                    && let Some(mut old) = images.get_mut(h.id())
                {
                    *old = image;
                    *shown = size;
                } else {
                    let h = images.add(image);
                    commands
                        .entity(v.entity)
                        .insert((ImageNode::new(h.clone()), Visibility::Visible));
                    v.image = Some((h, size));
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
            Some(PreviewEvent::Pointer(_)) | None => {}
        }
        if let Some((_, size)) = v.image {
            commands
                .entity(v.entity)
                .insert(absolute(fitted(rect, size)));
        }
        let pointer = v.preview.pointer();
        let now = Instant::now();
        if let Some(Pointer { presses, .. }) = pointer
            && v.presses.is_some_and(|seen| seen != presses)
        {
            v.click_until = Some(now + CLICK_SHOWN);
            // Woken again to unmark it, however idle the window is.
            let wake = (*wake).clone();
            let _ = std::thread::Builder::new()
                .name("desktop-click".into())
                .spawn(move || {
                    std::thread::sleep(CLICK_SHOWN + Duration::from_millis(30));
                    wake.wake();
                });
        }
        v.presses = pointer.map(|p| p.presses);
        let clicking = pointer.is_some_and(|p| p.pressed) || v.click_until.is_some_and(|t| now < t);
        let centre = v
            .image
            .as_ref()
            .zip(pointer)
            .and_then(|((_, size), p)| locate(rect, *size, [p.x, p.y]));
        match centre {
            Some(centre) => commands.entity(v.cursor).insert(marker(centre, clicking)),
            None => commands.entity(v.cursor).insert(Visibility::Hidden),
        };
    }
    let shown: BTreeSet<(String, String)> = views
        .0
        .iter()
        .filter(|(id, v)| visible.contains(id) && v.image.is_some())
        .map(|(_, v)| (v.session.clone(), v.agent.clone()))
        .collect();
    if client.bypass_change_detection().desktops_shown != shown {
        client.desktops_shown = shown;
    }
    views.0.retain(|id, v| {
        if visible.contains(id) {
            true
        } else {
            commands.entity(v.entity).despawn();
            commands.entity(v.cursor).despawn();
            false
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec2, b: Vec2) -> bool {
        (a - b).abs().max_element() < 1e-3
    }

    #[test]
    fn desktop_pixels_map_into_the_letterboxed_image() {
        let wide = LogicalRect {
            left: 10.,
            top: 20.,
            width: 400.,
            height: 100.,
        };
        let tall = LogicalRect {
            width: 100.,
            height: 400.,
            ..wide
        };
        for (area, size) in [
            (wide, [1280, 800]),
            (tall, [1280, 800]),
            (wide, [3, 1]),
            (tall, [1, 7]),
        ] {
            let shown = fitted(area, size);
            // The image keeps its aspect, fills one side, and is centred on the other.
            let aspect = size[0] as f32 / size[1] as f32;
            assert!((shown.width / shown.height - aspect).abs() < 1e-3);
            assert!(
                (shown.width - area.width).abs() < 1e-3
                    || (shown.height - area.height).abs() < 1e-3
            );
            let gaps = [
                shown.left - area.left,
                area.left + area.width - shown.left - shown.width,
                shown.top - area.top,
                area.top + area.height - shown.top - shown.height,
            ];
            assert!(gaps.iter().all(|g| *g > -1e-3), "{gaps:?}");
            assert!((gaps[0] - gaps[1]).abs() < 1e-3 && (gaps[2] - gaps[3]).abs() < 1e-3);

            // Every pixel lands inside the image, in order, corners at half a pixel in.
            let [w, h] = size;
            let corner = |x, y| locate(area, size, [x, y]);
            let (px_w, px_h) = (shown.width / w as f32, shown.height / h as f32);
            let first = corner(0, 0);
            let last = corner(w - 1, h - 1);
            assert!(first.is_some_and(|p| close(
                p,
                Vec2::new(shown.left + px_w / 2., shown.top + px_h / 2.)
            )));
            assert!(last.is_some_and(|p| close(
                p,
                Vec2::new(
                    shown.left + shown.width - px_w / 2.,
                    shown.top + shown.height - px_h / 2.
                )
            )));
            if w > 1 {
                assert!(
                    corner(0, 0)
                        .zip(corner(1, 0))
                        .is_some_and(|(a, b)| a.x < b.x)
                );
            }
            assert_eq!(corner(w, 0), None);
            assert_eq!(corner(0, h), None);
        }
    }
}

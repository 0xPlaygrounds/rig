//! Native Bevy `0.20.1` Parley streaming Markdown transcript renderer.
//!
//! Renders the shown agent's real `Conversation`, live `Partial` stream, tool
//! results, and vetted local inline images inside an opaque, clipped Bevy UI
//! container positioned over `TuiFrame::area(main_pane)`.
//!
//! - Completed conversation entries are parsed once and cached by `(AgentId, MessageId)`.
//! - Active streaming Markdown uses [`crate::markdown::reconcile_blocks`] so only
//!   changed trailing blocks are rebuilt while keeping leading block entities intact.
//! - Long conversations are windowed with an on-demand expand control.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bevy::asset::RenderAssetUsages;
use bevy::clipboard::Clipboard;
use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::picking::events::PointerClick;
use bevy::prelude::*;
use bevy::text::{FontSource, LineHeight};
use bevy::window::RequestRedraw as WindowRedraw;
use rig_core::completion::message::{
    AssistantContent, DocumentSourceKind, Image as RigImage, ImageMediaType, Message, ToolCall,
    ToolResult, ToolResultContent, UserContent,
};
use rig_core::conversation::{MessageId, TurnEnd};
use rig_ecs::agent::{AgentId, Conversation, Partial};
use rig_ecs::stage::{ForAgent, Settled};
use rig_ecs::turn::TurnCall;
use rig_harness::prelude::{RigHome, ShownAgent};
use rig_tui::RequestRedraw as TuiRedraw;

use crate::input::CanvasInputState;
use crate::markdown::{
    CodeToken, ImageRoots, InlineStyle, MdBlock, MdInline, parse_markdown, reconcile_blocks,
};
use crate::screen::{CanvasMode, NativePanePlacement};
use crate::selection::{CanvasSelection, Select, SelectionKey};

// Palette matching `Theme::on((20, 22, 28), true)` so TUI and native surfaces feel unified.
const BG_CANVAS: Color = Color::srgb(0.078, 0.086, 0.110);
const BG_HEADER: Color = Color::srgb(0.102, 0.114, 0.145);
const BG_CARD: Color = Color::srgb(0.110, 0.122, 0.155);
const BG_CODE: Color = Color::srgb(0.060, 0.068, 0.090);
const BG_INLINE_CODE: Color = Color::srgb(0.155, 0.170, 0.215);
const BG_BUTTON: Color = Color::srgb(0.170, 0.190, 0.245);
const BG_SELECTED: Color = Color::srgb(0.145, 0.175, 0.245);
const BORDER_SUBTLE: Color = Color::srgb(0.20, 0.22, 0.28);
const BORDER_ACCENT: Color = Color::srgb(0.38, 0.65, 0.95);
const TEXT_PRIMARY: Color = Color::srgb(0.90, 0.91, 0.94);
const TEXT_MUTED: Color = Color::srgb(0.56, 0.60, 0.68);
const TEXT_USER: Color = Color::srgb(0.45, 0.82, 0.95);
const TEXT_FROM: Color = Color::srgb(0.80, 0.58, 0.95);
const TEXT_LINK: Color = Color::srgb(0.45, 0.74, 0.98);
const TEXT_CODE: Color = Color::srgb(0.85, 0.88, 0.94);
const TEXT_OK: Color = Color::srgb(0.45, 0.82, 0.55);
const TEXT_ERR: Color = Color::srgb(0.94, 0.45, 0.45);
const TEXT_HEADING: Color = Color::srgb(0.96, 0.97, 1.0);

const BODY_SIZE: f32 = 15.0;
const CODE_SIZE: f32 = 13.5;
const SMALL_SIZE: f32 = 12.5;
const LONG_TOOL_LINES: usize = 8;
const DEFAULT_VISIBLE_ENTRIES: usize = 80;
const MAX_IMAGE_HEIGHT_PX: f32 = 340.0;

/// Root opaque overlay positioned strictly over `TuiFrame::area(main_pane)`.
#[derive(Component)]
pub(crate) struct CanvasOverlayRoot;

/// Header label showing agent name + current selection/copy status.
#[derive(Component)]
pub(crate) struct CanvasHeaderTitle;

/// Header hint text showing copy confirmations or selected citation.
#[derive(Component)]
pub(crate) struct CanvasHeaderHint;

/// Scrollable vertical viewport holding finalized and streaming transcript entries.
#[derive(Component)]
pub(crate) struct TranscriptScrollRoot;

/// Container inside [`TranscriptScrollRoot`] for finalized conversation entries.
#[derive(Component)]
pub(crate) struct FinalizedContainer;

/// Container inside [`TranscriptScrollRoot`] for live streaming reasoning text.
#[derive(Component)]
pub(crate) struct StreamingReasoningContainer;

/// Container inside [`TranscriptScrollRoot`] for incrementally reconciled streaming Markdown blocks.
#[derive(Component)]
pub(crate) struct StreamingMarkdownContainer;

/// Floating pill shown when scrolled up from the tail.
#[derive(Component)]
pub(crate) struct JumpToTailPill;

/// Internal toggle event for collapsible reasoning or tool blocks.
#[derive(Event, Clone, Debug)]
pub(crate) struct ToggleCollapsible(pub(crate) CollapsibleKey);

/// Internal copy event emitted by code-block Copy buttons.
#[derive(Event, Clone, Debug)]
pub(crate) struct CopySourceText {
    pub(crate) text: String,
    pub(crate) label: String,
}

/// Stable key for an expandable reasoning or tool block.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CollapsibleKey {
    pub(crate) agent: AgentId,
    pub(crate) message: MessageId,
    pub(crate) item: usize,
}

/// Loaded GPU texture + natural size for a vetted local or inline tool image.
#[derive(Clone, Debug)]
struct LoadedImage {
    handle: Handle<Image>,
    size: UVec2,
}

/// Cache of decoded Bevy `Image` handles for vetted local paths and inline
/// tool/user images.
#[derive(Resource, Default)]
pub(crate) struct CanvasImageCache {
    by_path: HashMap<PathBuf, Option<LoadedImage>>,
    by_hash: HashMap<u64, Option<LoadedImage>>,
}

impl CanvasImageCache {
    fn get_or_load_path(&mut self, path: &Path, images: &mut Assets<Image>) -> Option<LoadedImage> {
        if let Some(cached) = self.by_path.get(path) {
            return cached.clone();
        }
        let loaded = load_local_image(path, images);
        self.by_path.insert(path.to_path_buf(), loaded.clone());
        loaded
    }

    fn get_or_load_rig_image(
        &mut self,
        image: &RigImage,
        images: &mut Assets<Image>,
    ) -> Option<LoadedImage> {
        let mut hasher = DefaultHasher::new();
        match &image.data {
            DocumentSourceKind::Base64(b64) => {
                1u8.hash(&mut hasher);
                b64.hash(&mut hasher);
            }
            DocumentSourceKind::Raw(bytes) => {
                2u8.hash(&mut hasher);
                bytes.hash(&mut hasher);
            }
            _ => return None,
        }
        let key = hasher.finish();
        if let Some(cached) = self.by_hash.get(&key) {
            return cached.clone();
        }
        let loaded = decode_rig_image(image, images);
        self.by_hash.insert(key, loaded.clone());
        loaded
    }
}

fn load_local_image(path: &Path, images: &mut Assets<Image>) -> Option<LoadedImage> {
    let bytes = std::fs::read(path).ok()?;
    let ext = path.extension()?.to_str()?;
    let decoded = Image::from_buffer(
        &bytes,
        ImageType::Extension(ext),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::linear(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .ok()?;
    let size = decoded.size();
    let handle = images.add(decoded);
    Some(LoadedImage { handle, size })
}

fn decode_rig_image(image: &RigImage, images: &mut Assets<Image>) -> Option<LoadedImage> {
    let bytes = match &image.data {
        DocumentSourceKind::Base64(b64) => STANDARD.decode(b64).ok()?,
        DocumentSourceKind::Raw(raw) => raw.clone(),
        _ => return None,
    };
    let image_type = match image.media_type {
        Some(ImageMediaType::PNG) => ImageType::Extension("png"),
        Some(ImageMediaType::JPEG) => ImageType::Extension("jpg"),
        Some(ImageMediaType::GIF) => ImageType::Extension("gif"),
        Some(ImageMediaType::WEBP) => ImageType::Extension("webp"),
        _ => ImageType::Extension("png"),
    };
    let decoded = Image::from_buffer(
        &bytes,
        image_type,
        CompressedImageFormats::NONE,
        true,
        ImageSampler::linear(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .ok()?;
    let size = decoded.size();
    let handle = images.add(decoded);
    Some(LoadedImage { handle, size })
}

/// One parsed finalized entry rendered in the native transcript.
#[derive(Clone, Debug, PartialEq)]
enum RenderedItem {
    User {
        text: String,
    },
    UserImage {
        index: usize,
        image: RigImage,
    },
    Delivered {
        from: String,
        text: String,
    },
    Answer {
        blocks: Vec<MdBlock>,
    },
    Reasoning {
        key: CollapsibleKey,
        text: String,
        open: bool,
    },
    Tool {
        key: CollapsibleKey,
        call_id: String,
        name: String,
        arguments: String,
        result_text: Option<String>,
        result_images: Vec<RigImage>,
        failed: bool,
        long: bool,
        open: bool,
    },
    Stopped {
        replied: bool,
    },
}

#[derive(Clone, Debug)]
struct CachedEntry {
    message_id: MessageId,
    fingerprint: u64,
    items: Vec<RenderedItem>,
    entity: Option<Entity>,
}

/// Persistent transcript cache, scroll anchor state, and incremental streaming
/// block list for the native Markdown pane.
#[derive(Resource)]
pub(crate) struct NativeTranscriptState {
    pub(crate) image_roots: ImageRoots,
    pub(crate) shown_agent_entity: Option<Entity>,
    pub(crate) shown_agent_id: Option<AgentId>,
    pub(crate) opened: HashSet<CollapsibleKey>,
    pub(crate) max_visible_entries: usize,
    pub(crate) pinned_to_bottom: bool,
    /// Cached finalized entries in conversation order.
    entries: Vec<CachedEntry>,
    /// Currently reconciled streaming Markdown blocks and their Bevy entities.
    streaming_source: String,
    streaming_blocks: Vec<(MdBlock, Entity)>,
    /// Last rendered streaming reasoning string.
    streaming_reasoning: String,
    /// Last selection key reflected in entry highlighting.
    last_selection: Option<SelectionKey>,
    /// Flag requesting finalized entries be reconciled on next sync.
    dirty: bool,
}

impl Default for NativeTranscriptState {
    fn default() -> Self {
        Self {
            image_roots: ImageRoots::default(),
            shown_agent_entity: None,
            shown_agent_id: None,
            opened: HashSet::new(),
            max_visible_entries: DEFAULT_VISIBLE_ENTRIES,
            pinned_to_bottom: true,
            entries: Vec::new(),
            streaming_source: String::new(),
            streaming_blocks: Vec::new(),
            streaming_reasoning: String::new(),
            last_selection: None,
            dirty: true,
        }
    }
}

/// Initializes vetted local image roots (current working directory + `RigHome`)
/// and spawns the opaque Bevy UI overlay hierarchy (hidden until Native mode).
pub(crate) fn setup_native_overlay(
    mut commands: Commands,
    rig_home: Option<Res<RigHome>>,
    mut state: ResMut<NativeTranscriptState>,
) {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Some(home) = rig_home {
        roots.push(home.0.root().to_path_buf());
    }
    state.image_roots = ImageRoots::new(roots);

    let root = commands
        .spawn((
            Name::new("canvas:overlay_root"),
            CanvasOverlayRoot,
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                left: px(0),
                top: px(0),
                width: px(0),
                height: px(0),
                flex_direction: FlexDirection::Column,
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(BG_CANVAS),
            GlobalZIndex(20),
        ))
        .id();

    // Compact header bar (mode indicator + selection hint + quick toggle back to TUI).
    let header = commands
        .spawn((
            Name::new("canvas:header"),
            Node {
                width: percent(100),
                min_height: px(28),
                padding: UiRect::axes(px(12), px(4)),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                column_gap: px(12),
                border: UiRect::bottom(px(1)),
                ..default()
            },
            BackgroundColor(BG_HEADER),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(root),
        ))
        .id();

    commands.spawn((
        CanvasHeaderTitle,
        Text::new("Rig Canvas · Native Markdown"),
        TextFont {
            font: FontSource::sans_serif(),
            font_size: FontSize::Px(SMALL_SIZE),
            ..default()
        },
        TextColor(TEXT_PRIMARY),
        ChildOf(header),
    ));

    let header_right = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(10),
                ..default()
            },
            ChildOf(header),
        ))
        .id();

    commands.spawn((
        CanvasHeaderHint,
        Text::new("Alt+M or /canvas to toggle"),
        TextFont {
            font: FontSource::sans_serif(),
            font_size: FontSize::Px(SMALL_SIZE),
            ..default()
        },
        TextColor(TEXT_MUTED),
        ChildOf(header_right),
    ));

    commands
        .spawn((
            Node {
                padding: UiRect::axes(px(8), px(2)),
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(4)),
                ..default()
            },
            BackgroundColor(BG_BUTTON),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(header_right),
            children![(
                Text::new("TUI"),
                TextFont {
                    font: FontSource::sans_serif(),
                    font_size: FontSize::Px(11.5),
                    ..default()
                },
                TextColor(TEXT_PRIMARY),
                Pickable::IGNORE,
            )],
        ))
        .observe(
            |mut click: On<PointerClick>,
             mut mode: ResMut<CanvasMode>,
             mut tui_redraw: MessageWriter<TuiRedraw>,
             mut win_redraw: MessageWriter<WindowRedraw>| {
                click.propagate(false);
                *mode = CanvasMode::Terminal;
                tui_redraw.write(TuiRedraw);
                win_redraw.write(WindowRedraw);
            },
        );

    // Scrollable transcript viewport.
    let scroll = commands
        .spawn((
            Name::new("canvas:scroll_root"),
            TranscriptScrollRoot,
            Node {
                flex_grow: 1.0,
                min_height: px(0),
                width: percent(100),
                flex_direction: FlexDirection::Column,
                padding: UiRect::axes(px(16), px(12)),
                row_gap: px(10),
                overflow: Overflow::scroll_y(),
                ..default()
            },
            ScrollPosition::default(),
            ChildOf(root),
        ))
        .id();

    commands.spawn((
        Name::new("canvas:finalized"),
        FinalizedContainer,
        Node {
            width: percent(100),
            flex_direction: FlexDirection::Column,
            row_gap: px(10),
            ..default()
        },
        ChildOf(scroll),
    ));

    commands.spawn((
        Name::new("canvas:streaming_reasoning"),
        StreamingReasoningContainer,
        Node {
            width: percent(100),
            flex_direction: FlexDirection::Column,
            row_gap: px(4),
            ..default()
        },
        ChildOf(scroll),
    ));

    commands.spawn((
        Name::new("canvas:streaming_markdown"),
        StreamingMarkdownContainer,
        Node {
            width: percent(100),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
            ..default()
        },
        ChildOf(scroll),
    ));

    // Floating jump-to-tail pill (shown only when scrolled up).
    commands
        .spawn((
            Name::new("canvas:jump_to_tail"),
            JumpToTailPill,
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                right: px(16),
                bottom: px(12),
                padding: UiRect::axes(px(10), px(4)),
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(12)),
                ..default()
            },
            BackgroundColor(BG_BUTTON),
            BorderColor::all(BORDER_ACCENT),
            GlobalZIndex(25),
            ChildOf(root),
            children![(
                Text::new("↓ Latest"),
                TextFont {
                    font: FontSource::sans_serif(),
                    font_size: FontSize::Px(12.0),
                    ..default()
                },
                TextColor(TEXT_PRIMARY),
                Pickable::IGNORE,
            )],
        ))
        .observe(
            |mut click: On<PointerClick>,
             mut state: ResMut<NativeTranscriptState>,
             mut scroll_q: Query<&mut ScrollPosition, With<TranscriptScrollRoot>>,
             mut win_redraw: MessageWriter<WindowRedraw>| {
                click.propagate(false);
                state.pinned_to_bottom = true;
                for mut pos in &mut scroll_q {
                    pos.0.y = f32::MAX;
                }
                win_redraw.write(WindowRedraw);
            },
        );
}

/// Positions and shows/hides [`CanvasOverlayRoot`] from [`NativePanePlacement`].
pub(crate) fn sync_overlay_layout(
    placement: Res<NativePanePlacement>,
    mut root_q: Query<&mut Node, With<CanvasOverlayRoot>>,
) {
    let Ok(mut node) = root_q.single_mut() else {
        return;
    };
    match placement.active_rect {
        Some(rect) => {
            node.display = Display::Flex;
            node.left = px(rect.left);
            node.top = px(rect.top);
            node.width = px(rect.width);
            node.height = px(rect.height);
        }
        None => {
            node.display = Display::None;
        }
    }
}

/// Applies mouse-wheel scrolling routed to the native transcript pane and
/// manages tail-pinning + the jump-to-tail pill.
pub(crate) fn apply_native_scroll(
    input: Res<CanvasInputState>,
    mut state: ResMut<NativeTranscriptState>,
    mut scroll_q: Query<(&mut ScrollPosition, &ComputedNode), With<TranscriptScrollRoot>>,
    mut pill_q: Query<&mut Node, With<JumpToTailPill>>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    let Ok((mut pos, computed)) = scroll_q.single_mut() else {
        return;
    };
    let max_scroll = (computed.content_size.y - computed.size.y).max(0.0);

    if input.native_scroll_delta.abs() > f32::EPSILON {
        let base = if state.pinned_to_bottom {
            max_scroll
        } else {
            pos.0.y.min(max_scroll)
        };
        let next = (base + input.native_scroll_delta).clamp(0.0, max_scroll);
        pos.0.y = next;
        state.pinned_to_bottom = max_scroll <= 1.0 || next >= max_scroll - 8.0;
        win_redraw.write(WindowRedraw);
    } else if state.pinned_to_bottom {
        pos.0.y = f32::MAX;
    }

    if let Ok(mut pill) = pill_q.single_mut() {
        let want = if state.pinned_to_bottom || max_scroll <= 8.0 {
            Display::None
        } else {
            Display::Flex
        };
        if pill.display != want {
            pill.display = want;
        }
    }
}

/// Handles clicks on collapsible reasoning/tool headers.
pub(crate) fn on_toggle_collapsible(
    event: On<ToggleCollapsible>,
    mut state: ResMut<NativeTranscriptState>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    let key = event.event().0.clone();
    if !state.opened.remove(&key) {
        state.opened.insert(key);
    }
    state.dirty = true;
    win_redraw.write(WindowRedraw);
}

/// Handles Copy buttons on fenced code blocks.
pub(crate) fn on_copy_source(
    event: On<CopySourceText>,
    mut clipboard: Option<ResMut<Clipboard>>,
    mut selection: ResMut<CanvasSelection>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    let copy = event.event();
    if let Some(clip) = clipboard.as_deref_mut() {
        let _ = clip.set_text(&copy.text);
    }
    selection.hint = Some(copy.label.clone());
    win_redraw.write(WindowRedraw);
}

/// Updates header title & selection/copy hint whenever agent or selection changes.
pub(crate) fn sync_header(
    shown: Res<ShownAgent>,
    selection: Res<CanvasSelection>,
    agents: Query<(Option<&Name>, Option<&AgentId>)>,
    mut title_q: Query<&mut Text, (With<CanvasHeaderTitle>, Without<CanvasHeaderHint>)>,
    mut hint_q: Query<&mut Text, (With<CanvasHeaderHint>, Without<CanvasHeaderTitle>)>,
) {
    if let Ok(mut title) = title_q.single_mut() {
        let agent_label = shown
            .0
            .and_then(|e| agents.get(e).ok())
            .map(|(name, id)| {
                name.map(|n| n.as_str().to_owned())
                    .or_else(|| id.map(|id| id.0.clone()))
                    .unwrap_or_else(|| "agent".to_owned())
            })
            .unwrap_or_else(|| "no agent".to_owned());
        let next = format!("Rig Canvas · {agent_label} · Native Markdown");
        if title.0 != next {
            title.0 = next;
        }
    }
    if let Ok(mut hint) = hint_q.single_mut() {
        let next = selection
            .hint
            .clone()
            .unwrap_or_else(|| "Alt+M or /canvas to toggle".to_owned());
        if hint.0 != next {
            hint.0 = next;
        }
    }
}

/// Synchronizes finalized conversation entries (cached) and streaming `Partial`
/// Markdown (incrementally reconciled) into the native Bevy UI containers.
pub(crate) fn sync_native_transcript(
    mut commands: Commands,
    mode: Res<CanvasMode>,
    shown: Res<ShownAgent>,
    selection: Res<CanvasSelection>,
    conversations: Query<(&Conversation, Option<&AgentId>)>,
    changed_convs: Query<(), Changed<Conversation>>,
    partials: Query<(&Partial, &ForAgent), (With<TurnCall>, Without<Settled>)>,
    mut state: ResMut<NativeTranscriptState>,
    mut image_cache: ResMut<CanvasImageCache>,
    mut images: ResMut<Assets<Image>>,
    finalized_q: Query<Entity, With<FinalizedContainer>>,
    reasoning_q: Query<Entity, With<StreamingReasoningContainer>>,
    streaming_q: Query<Entity, With<StreamingMarkdownContainer>>,
    mut scroll_q: Query<&mut ScrollPosition, With<TranscriptScrollRoot>>,
) {
    if *mode != CanvasMode::Native {
        return;
    }
    let Ok(finalized_container) = finalized_q.single() else {
        return;
    };
    let Ok(reasoning_container) = reasoning_q.single() else {
        return;
    };
    let Ok(streaming_container) = streaming_q.single() else {
        return;
    };

    let switched = state.shown_agent_entity != shown.0;
    if switched {
        state.shown_agent_entity = shown.0;
        state.entries.clear();
        commands
            .entity(finalized_container)
            .despawn_related::<Children>();
        state.streaming_source.clear();
        state.streaming_blocks.clear();
        commands
            .entity(streaming_container)
            .despawn_related::<Children>();
        state.streaming_reasoning.clear();
        commands
            .entity(reasoning_container)
            .despawn_related::<Children>();
        state.pinned_to_bottom = true;
        state.dirty = true;
    }

    let Some(agent_entity) = shown.0 else {
        return;
    };
    let Ok((conversation, agent_id)) = conversations.get(agent_entity) else {
        return;
    };
    let agent_id = agent_id.cloned().unwrap_or_default();
    state.shown_agent_id = Some(agent_id.clone());

    let selection_changed = state.last_selection != selection.current;
    let conv_changed = changed_convs.contains(agent_entity);
    if switched || conv_changed || selection_changed || state.dirty {
        state.last_selection = selection.current.clone();
        state.dirty = false;
        reconcile_finalized_entries(
            &mut commands,
            finalized_container,
            conversation,
            &agent_id,
            selection.current.as_ref(),
            &mut state,
            &mut image_cache,
            &mut images,
        );
    }

    // Reconcile live streaming Partial (incremental block diffing!).
    let partial = partials
        .iter()
        .find_map(|(p, &ForAgent(a))| (a == agent_entity).then_some(p));
    let (stream_text, stream_reasoning) =
        partial.map_or(("", ""), |p| (p.text.as_str(), p.reasoning.as_str()));

    if state.streaming_reasoning != stream_reasoning {
        state.streaming_reasoning = stream_reasoning.to_owned();
        commands
            .entity(reasoning_container)
            .despawn_related::<Children>();
        if !stream_reasoning.is_empty() {
            commands.spawn((
                Node {
                    padding: UiRect::all(px(8)),
                    border: UiRect::left(px(2)),
                    border_radius: BorderRadius::all(px(4)),
                    ..default()
                },
                BackgroundColor(BG_CARD),
                BorderColor::all(BORDER_SUBTLE),
                ChildOf(reasoning_container),
                children![(
                    Text::new(format!("thinking…\n{stream_reasoning}")),
                    TextFont {
                        font: FontSource::sans_serif(),
                        font_size: FontSize::Px(SMALL_SIZE),
                        ..default()
                    },
                    TextColor(TEXT_MUTED),
                )],
            ));
        }
    }

    if state.streaming_source != stream_text {
        state.streaming_source = stream_text.to_owned();
        let next_blocks = if stream_text.is_empty() {
            Vec::new()
        } else {
            parse_markdown(stream_text, &state.image_roots)
        };
        let prev_blocks: Vec<MdBlock> = state
            .streaming_blocks
            .iter()
            .map(|(b, _)| b.clone())
            .collect();
        let diff = reconcile_blocks(&prev_blocks, &next_blocks);

        // Despawn only the invalidated trailing block entities.
        for (_, entity) in state.streaming_blocks.drain(diff.unchanged_prefix..) {
            commands.entity(entity).despawn();
        }
        // Spawn only the new or changed trailing blocks.
        for block in next_blocks.into_iter().skip(diff.unchanged_prefix) {
            let entity = spawn_md_block(
                &mut commands,
                streaming_container,
                &block,
                &agent_id,
                None,
                &mut image_cache,
                &mut images,
            );
            state.streaming_blocks.push((block, entity));
        }
        if state.pinned_to_bottom
            && let Ok(mut scroll) = scroll_q.single_mut()
        {
            scroll.0.y = f32::MAX;
        }
    }
}

fn reconcile_finalized_entries(
    commands: &mut Commands,
    container: Entity,
    conversation: &Conversation,
    agent_id: &AgentId,
    selected: Option<&SelectionKey>,
    state: &mut NativeTranscriptState,
    image_cache: &mut CanvasImageCache,
    images: &mut Assets<Image>,
) {
    let messages = conversation.messages();
    let stops: HashSet<MessageId> = conversation
        .turns()
        .filter_map(|(_, record)| match record.end {
            Some(TurnEnd::Stopped { at, .. }) => at,
            _ => None,
        })
        .collect();

    let all_entries: Vec<_> = conversation.entries().collect();
    let total = all_entries.len();
    let skip = total.saturating_sub(state.max_visible_entries);

    let mut next_cached: Vec<CachedEntry> = Vec::with_capacity(total.saturating_sub(skip));
    let mut old_by_id: HashMap<MessageId, CachedEntry> = state
        .entries
        .drain(..)
        .map(|entry| (entry.message_id, entry))
        .collect();

    for entry in all_entries.into_iter().skip(skip) {
        let index = entry.index;
        let items = extract_entry_items(
            conversation,
            messages,
            entry.id,
            index,
            entry.message,
            entry.is_stop_marker(),
            stops.contains(&entry.id),
            agent_id,
            &state.opened,
            &state.image_roots,
        );
        if items.is_empty() {
            continue;
        }
        let is_selected = entry_is_selected(selected, agent_id, entry.id, &items);
        let fingerprint = fingerprint_entry(&items, is_selected);

        if let Some(existing) = old_by_id.remove(&entry.id)
            && existing.fingerprint == fingerprint
            && existing.entity.is_some()
        {
            next_cached.push(existing);
            continue;
        } else if let Some(stale) = old_by_id.remove(&entry.id)
            && let Some(entity) = stale.entity
        {
            commands.entity(entity).despawn();
        }

        let entity = spawn_entry_card(
            commands,
            container,
            agent_id,
            entry.id,
            &items,
            is_selected,
            image_cache,
            images,
        );
        next_cached.push(CachedEntry {
            message_id: entry.id,
            fingerprint,
            items,
            entity: Some(entity),
        });
    }

    // Despawn any entries no longer in the visible window.
    for (_, removed) in old_by_id {
        if let Some(entity) = removed.entity {
            commands.entity(entity).despawn();
        }
    }

    // Ensure child order matches conversation order when entries were updated in place.
    let ordered: Vec<Entity> = next_cached.iter().filter_map(|e| e.entity).collect();
    if !ordered.is_empty() {
        commands.entity(container).add_children(&ordered);
    }
    state.entries = next_cached;
}

fn entry_is_selected(
    selected: Option<&SelectionKey>,
    agent_id: &AgentId,
    message_id: MessageId,
    items: &[RenderedItem],
) -> bool {
    match selected {
        Some(SelectionKey::Message { agent, message }) => {
            agent == agent_id && *message == message_id
        }
        Some(SelectionKey::Effect { agent, call_id })
        | Some(SelectionKey::Artifact { agent, call_id, .. }) => {
            agent == agent_id
                && items.iter().any(
                    |item| matches!(item, RenderedItem::Tool { call_id: id, .. } if id == call_id),
                )
        }
        _ => false,
    }
}

fn fingerprint_entry(items: &[RenderedItem], is_selected: bool) -> u64 {
    let mut hasher = DefaultHasher::new();
    is_selected.hash(&mut hasher);
    items.len().hash(&mut hasher);
    for item in items {
        match item {
            RenderedItem::User { text } => {
                1u8.hash(&mut hasher);
                text.hash(&mut hasher);
            }
            RenderedItem::UserImage { index, .. } => {
                2u8.hash(&mut hasher);
                index.hash(&mut hasher);
            }
            RenderedItem::Delivered { from, text } => {
                3u8.hash(&mut hasher);
                from.hash(&mut hasher);
                text.hash(&mut hasher);
            }
            RenderedItem::Answer { blocks } => {
                4u8.hash(&mut hasher);
                format!("{blocks:?}").hash(&mut hasher);
            }
            RenderedItem::Reasoning { text, open, .. } => {
                5u8.hash(&mut hasher);
                open.hash(&mut hasher);
                text.hash(&mut hasher);
            }
            RenderedItem::Tool {
                call_id,
                name,
                arguments,
                result_text,
                result_images,
                failed,
                open,
                ..
            } => {
                6u8.hash(&mut hasher);
                call_id.hash(&mut hasher);
                name.hash(&mut hasher);
                arguments.hash(&mut hasher);
                result_text.hash(&mut hasher);
                result_images.len().hash(&mut hasher);
                failed.hash(&mut hasher);
                open.hash(&mut hasher);
            }
            RenderedItem::Stopped { replied } => {
                7u8.hash(&mut hasher);
                replied.hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

fn extract_entry_items(
    conversation: &Conversation,
    messages: &[Arc<Message>],
    message_id: MessageId,
    index: usize,
    message: &Message,
    is_stop_marker: bool,
    stopped_here: bool,
    agent_id: &AgentId,
    opened: &HashSet<CollapsibleKey>,
    image_roots: &ImageRoots,
) -> Vec<RenderedItem> {
    let mut items = Vec::new();
    match message {
        Message::System { .. } => {}
        Message::User { .. } if is_stop_marker => {}
        Message::User { content } => {
            for (part_idx, part) in content.iter().enumerate() {
                match part {
                    UserContent::Text(text) => match conversation.author(index) {
                        Some(author) => {
                            let body = author
                                .header()
                                .and_then(|header| text.text.strip_prefix(&header))
                                .map_or(text.text.as_str(), |body| body.trim_start_matches('\n'))
                                .to_owned();
                            items.push(RenderedItem::Delivered {
                                from: author.label(),
                                text: body,
                            });
                        }
                        None => items.push(RenderedItem::User {
                            text: text.text.clone(),
                        }),
                    },
                    UserContent::Image(image) => items.push(RenderedItem::UserImage {
                        index: part_idx,
                        image: image.clone(),
                    }),
                    _ => {}
                }
            }
        }
        Message::Assistant(reply) => {
            for (item_idx, part) in reply.content.iter().enumerate() {
                let key = CollapsibleKey {
                    agent: agent_id.clone(),
                    message: message_id,
                    item: item_idx,
                };
                match part {
                    AssistantContent::Text(text) if !text.text.is_empty() => {
                        let blocks = parse_markdown(&text.text, image_roots);
                        items.push(RenderedItem::Answer { blocks });
                    }
                    AssistantContent::Reasoning(reasoning) if !reasoning.text.is_empty() => {
                        items.push(RenderedItem::Reasoning {
                            open: opened.contains(&key),
                            key,
                            text: reasoning.text.clone(),
                        });
                    }
                    AssistantContent::ToolCall(call) => {
                        let result = messages
                            .get(index + 1)
                            .and_then(|next| result_of(next, call));
                        items.push(build_tool_item(key, call, result, opened));
                    }
                    _ => {}
                }
            }
        }
    }
    if stopped_here {
        items.push(RenderedItem::Stopped {
            replied: matches!(message, Message::Assistant(_)),
        });
    }
    items
}

fn result_of<'a>(message: &'a Message, call: &ToolCall) -> Option<&'a ToolResult> {
    let Message::User { content } = message else {
        return None;
    };
    content.iter().find_map(|part| match part {
        UserContent::ToolResult(result) if result.call == call.id => Some(result),
        _ => None,
    })
}

fn build_tool_item(
    key: CollapsibleKey,
    call: &ToolCall,
    result: Option<&ToolResult>,
    opened: &HashSet<CollapsibleKey>,
) -> RenderedItem {
    let arguments = serde_json::to_string_pretty(&call.function.arguments).unwrap_or_default();
    let mut text_parts = Vec::new();
    let mut result_images = Vec::new();
    if let Some(res) = result {
        for content in &res.content {
            match content {
                ToolResultContent::Text(t) => text_parts.push(t.text.clone()),
                ToolResultContent::Json { value } => {
                    if let Ok(pretty) = serde_json::to_string_pretty(value) {
                        text_parts.push(pretty);
                    }
                }
                ToolResultContent::Image(img) => result_images.push(img.clone()),
            }
        }
    }
    let result_text = (!text_parts.is_empty()).then(|| text_parts.join("\n"));
    let line_count =
        arguments.lines().count() + result_text.as_deref().map_or(0, |t| t.lines().count());
    let long = line_count > LONG_TOOL_LINES;
    let open = !long || opened.contains(&key);
    RenderedItem::Tool {
        key,
        call_id: call.id.to_string(),
        name: call.function.name.as_str().to_owned(),
        arguments,
        result_text,
        result_images,
        failed: result.is_some_and(|r| r.is_error),
        long,
        open,
    }
}

fn spawn_entry_card(
    commands: &mut Commands,
    parent: Entity,
    agent_id: &AgentId,
    message_id: MessageId,
    items: &[RenderedItem],
    is_selected: bool,
    image_cache: &mut CanvasImageCache,
    images: &mut Assets<Image>,
) -> Entity {
    let border_color = if is_selected {
        BORDER_ACCENT
    } else {
        Color::NONE
    };
    let bg_color = if is_selected {
        BG_SELECTED
    } else {
        Color::NONE
    };
    let card = commands
        .spawn((
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Column,
                row_gap: px(6),
                padding: UiRect::left(px(8)),
                border: UiRect::left(px(2)),
                ..default()
            },
            BorderColor::all(border_color),
            BackgroundColor(bg_color),
            ChildOf(parent),
        ))
        .id();

    for item in items {
        match item {
            RenderedItem::User { text } => {
                let sel_agent = agent_id.clone();
                commands
                    .spawn((
                        Node {
                            width: percent(100),
                            padding: UiRect::axes(px(10), px(6)),
                            border_radius: BorderRadius::all(px(6)),
                            ..default()
                        },
                        BackgroundColor(BG_CARD),
                        ChildOf(card),
                        children![(
                            Text::new(format!("› {text}")),
                            TextFont {
                                font: FontSource::sans_serif(),
                                font_size: FontSize::Px(BODY_SIZE),
                                ..default()
                            },
                            TextColor(TEXT_USER),
                            LineHeight::RelativeToFont(1.35),
                        )],
                    ))
                    .observe(move |mut click: On<PointerClick>, mut commands: Commands| {
                        click.propagate(false);
                        commands.trigger(Select::key(SelectionKey::Message {
                            agent: sel_agent.clone(),
                            message: message_id,
                        }));
                    });
            }
            RenderedItem::UserImage { index, image } => {
                if let Some(loaded) = image_cache.get_or_load_rig_image(image, images) {
                    spawn_image_widget(
                        commands,
                        card,
                        &loaded,
                        &format!("attached image #{index}"),
                        Some(SelectionKey::Message {
                            agent: agent_id.clone(),
                            message: message_id,
                        }),
                    );
                }
            }
            RenderedItem::Delivered { from, text } => {
                commands.spawn((
                    Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::axes(px(10), px(6)),
                        border: UiRect::left(px(2)),
                        border_radius: BorderRadius::all(px(4)),
                        ..default()
                    },
                    BackgroundColor(BG_CARD),
                    BorderColor::all(TEXT_FROM),
                    ChildOf(card),
                    children![
                        (
                            Text::new(format!("⤶ {from}")),
                            TextFont {
                                font: FontSource::sans_serif(),
                                font_size: FontSize::Px(SMALL_SIZE),
                                ..default()
                            },
                            TextColor(TEXT_FROM),
                        ),
                        (
                            Text::new(text.clone()),
                            TextFont {
                                font: FontSource::sans_serif(),
                                font_size: FontSize::Px(BODY_SIZE),
                                ..default()
                            },
                            TextColor(TEXT_MUTED),
                        )
                    ],
                ));
            }
            RenderedItem::Answer { blocks } => {
                for block in blocks {
                    spawn_md_block(
                        commands,
                        card,
                        block,
                        agent_id,
                        Some(message_id),
                        image_cache,
                        images,
                    );
                }
            }
            RenderedItem::Reasoning { key, text, open } => {
                let toggle_key = key.clone();
                let glyph = if *open { "▾" } else { "▸" };
                let box_entity = commands
                    .spawn((
                        Node {
                            width: percent(100),
                            flex_direction: FlexDirection::Column,
                            row_gap: px(4),
                            padding: UiRect::axes(px(10), px(6)),
                            border: UiRect::left(px(2)),
                            border_radius: BorderRadius::all(px(4)),
                            ..default()
                        },
                        BackgroundColor(BG_CARD),
                        BorderColor::all(BORDER_SUBTLE),
                        ChildOf(card),
                    ))
                    .id();

                commands
                    .spawn((
                        Text::new(format!("{glyph} reasoning")),
                        TextFont {
                            font: FontSource::sans_serif(),
                            font_size: FontSize::Px(SMALL_SIZE),
                            ..default()
                        },
                        TextColor(TEXT_MUTED),
                        ChildOf(box_entity),
                    ))
                    .observe(move |mut click: On<PointerClick>, mut commands: Commands| {
                        click.propagate(false);
                        commands.trigger(ToggleCollapsible(toggle_key.clone()));
                    });

                if *open {
                    commands.spawn((
                        Text::new(text.clone()),
                        TextFont {
                            font: FontSource::sans_serif(),
                            font_size: FontSize::Px(SMALL_SIZE),
                            ..default()
                        },
                        TextColor(TEXT_MUTED),
                        LineHeight::RelativeToFont(1.35),
                        ChildOf(box_entity),
                    ));
                }
            }
            RenderedItem::Tool {
                key,
                call_id,
                name,
                arguments,
                result_text,
                result_images,
                failed,
                long,
                open,
            } => {
                let status_color = if *failed {
                    TEXT_ERR
                } else if result_text.is_some() || !result_images.is_empty() {
                    TEXT_OK
                } else {
                    TEXT_MUTED
                };
                let status_badge = if *failed {
                    "failed"
                } else if result_text.is_some() || !result_images.is_empty() {
                    "done"
                } else {
                    "running"
                };
                let glyph = if *open { "▾" } else { "▸" };

                let tool_box = commands
                    .spawn((
                        Node {
                            width: percent(100),
                            flex_direction: FlexDirection::Column,
                            row_gap: px(4),
                            padding: UiRect::axes(px(10), px(6)),
                            border: UiRect::all(px(1)),
                            border_radius: BorderRadius::all(px(6)),
                            ..default()
                        },
                        BackgroundColor(BG_CARD),
                        BorderColor::all(BORDER_SUBTLE),
                        ChildOf(card),
                    ))
                    .id();

                let toggle_key = key.clone();
                let select_agent = agent_id.clone();
                let select_call = call_id.clone();
                let header_label = if *long {
                    format!("{glyph} tool `{name}` · {status_badge}")
                } else {
                    format!("• tool `{name}` · {status_badge}")
                };
                let tool_name = name.clone();
                commands
                    .spawn((
                        Text::new(header_label),
                        TextFont {
                            font: FontSource::monospace(),
                            font_size: FontSize::Px(SMALL_SIZE),
                            ..default()
                        },
                        TextColor(status_color),
                        ChildOf(tool_box),
                    ))
                    .observe(move |mut click: On<PointerClick>, mut commands: Commands| {
                        click.propagate(false);
                        commands.trigger(Select::with_hint(
                            SelectionKey::Effect {
                                agent: select_agent.clone(),
                                call_id: select_call.clone(),
                            },
                            format!("Selected tool `{tool_name}`"),
                        ));
                        commands.trigger(ToggleCollapsible(toggle_key.clone()));
                    });

                if *open {
                    if !arguments.trim().is_empty() && arguments.trim() != "{}" {
                        commands.spawn((
                            Text::new(arguments.clone()),
                            TextFont {
                                font: FontSource::monospace(),
                                font_size: FontSize::Px(CODE_SIZE - 1.0),
                                ..default()
                            },
                            TextColor(TEXT_MUTED),
                            ChildOf(tool_box),
                        ));
                    }
                    if let Some(res) = result_text {
                        commands.spawn((
                            Text::new(res.clone()),
                            TextFont {
                                font: FontSource::monospace(),
                                font_size: FontSize::Px(CODE_SIZE - 1.0),
                                ..default()
                            },
                            TextColor(if *failed { TEXT_ERR } else { TEXT_PRIMARY }),
                            ChildOf(tool_box),
                        ));
                    }
                }
                for (img_idx, img) in result_images.iter().enumerate() {
                    if let Some(loaded) = image_cache.get_or_load_rig_image(img, images) {
                        spawn_image_widget(
                            commands,
                            tool_box,
                            &loaded,
                            &format!("{name} image #{img_idx}"),
                            Some(SelectionKey::Artifact {
                                agent: agent_id.clone(),
                                call_id: call_id.clone(),
                                index: img_idx,
                            }),
                        );
                    }
                }
            }
            RenderedItem::Stopped { replied } => {
                let label = if *replied {
                    "— turn stopped —"
                } else {
                    "— interrupted —"
                };
                commands.spawn((
                    Text::new(label),
                    TextFont {
                        font: FontSource::sans_serif(),
                        font_size: FontSize::Px(SMALL_SIZE),
                        ..default()
                    },
                    TextColor(TEXT_MUTED),
                    ChildOf(card),
                ));
            }
        }
    }
    card
}

fn spawn_md_block(
    commands: &mut Commands,
    parent: Entity,
    block: &MdBlock,
    agent_id: &AgentId,
    message_id: Option<MessageId>,
    image_cache: &mut CanvasImageCache,
    images: &mut Assets<Image>,
) -> Entity {
    match block {
        MdBlock::Heading { level, inlines } => {
            let size = match level {
                1 => 22.0,
                2 => 18.5,
                3 => 16.5,
                _ => 15.5,
            };
            spawn_inline_text(
                commands,
                parent,
                inlines,
                size,
                TEXT_HEADING,
                agent_id,
                message_id,
            )
        }
        MdBlock::Paragraph { inlines } => spawn_inline_text(
            commands,
            parent,
            inlines,
            BODY_SIZE,
            TEXT_PRIMARY,
            agent_id,
            message_id,
        ),
        MdBlock::CodeBlock {
            language,
            raw,
            lines,
        } => spawn_code_block(commands, parent, language.as_deref(), raw, lines),
        MdBlock::BlockQuote { blocks } => {
            let quote = commands
                .spawn((
                    Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Column,
                        row_gap: px(6),
                        padding: UiRect::axes(px(12), px(6)),
                        border: UiRect::left(px(3)),
                        ..default()
                    },
                    BackgroundColor(BG_CARD),
                    BorderColor::all(BORDER_ACCENT),
                    ChildOf(parent),
                ))
                .id();
            for child in blocks {
                spawn_md_block(
                    commands,
                    quote,
                    child,
                    agent_id,
                    message_id,
                    image_cache,
                    images,
                );
            }
            quote
        }
        MdBlock::List {
            ordered_start,
            items,
        } => {
            let list = commands
                .spawn((
                    Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Column,
                        row_gap: px(4),
                        padding: UiRect::left(px(8)),
                        ..default()
                    },
                    ChildOf(parent),
                ))
                .id();
            for (idx, item) in items.iter().enumerate() {
                let marker = match (item.checked, ordered_start) {
                    (Some(true), _) => "☑ ".to_owned(),
                    (Some(false), _) => "☐ ".to_owned(),
                    (None, Some(start)) => format!("{}. ", start.saturating_add(idx as u64)),
                    (None, None) => "• ".to_owned(),
                };
                let row = commands
                    .spawn((
                        Node {
                            width: percent(100),
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::FlexStart,
                            column_gap: px(4),
                            ..default()
                        },
                        ChildOf(list),
                    ))
                    .id();
                commands.spawn((
                    Text::new(marker),
                    TextFont {
                        font: FontSource::sans_serif(),
                        font_size: FontSize::Px(BODY_SIZE),
                        ..default()
                    },
                    TextColor(TEXT_MUTED),
                    ChildOf(row),
                ));
                let body = commands
                    .spawn((
                        Node {
                            flex_grow: 1.0,
                            min_width: px(0),
                            flex_direction: FlexDirection::Column,
                            row_gap: px(4),
                            ..default()
                        },
                        ChildOf(row),
                    ))
                    .id();
                for child in &item.blocks {
                    spawn_md_block(
                        commands,
                        body,
                        child,
                        agent_id,
                        message_id,
                        image_cache,
                        images,
                    );
                }
            }
            list
        }
        MdBlock::Table { headers, rows } => {
            let table = commands
                .spawn((
                    Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Column,
                        border: UiRect::all(px(1)),
                        border_radius: BorderRadius::all(px(4)),
                        overflow: Overflow::clip_x(),
                        ..default()
                    },
                    BackgroundColor(BG_CARD),
                    BorderColor::all(BORDER_SUBTLE),
                    ChildOf(parent),
                ))
                .id();
            if !headers.is_empty() {
                spawn_table_row(commands, table, headers, true, agent_id, message_id);
            }
            for row in rows {
                spawn_table_row(commands, table, row, false, agent_id, message_id);
            }
            table
        }
        MdBlock::Image { alt, path } => {
            if let Some(loaded) = image_cache.get_or_load_path(path, images) {
                let key = message_id.map(|message| SelectionKey::Message {
                    agent: agent_id.clone(),
                    message,
                });
                spawn_image_widget(commands, parent, &loaded, alt, key)
            } else {
                commands
                    .spawn((
                        Text::new(format!("[image unavailable: {}]", path.display())),
                        TextFont {
                            font: FontSource::monospace(),
                            font_size: FontSize::Px(SMALL_SIZE),
                            ..default()
                        },
                        TextColor(TEXT_MUTED),
                        ChildOf(parent),
                    ))
                    .id()
            }
        }
        MdBlock::Rule => commands
            .spawn((
                Node {
                    width: percent(100),
                    height: px(1),
                    margin: UiRect::vertical(px(4)),
                    ..default()
                },
                BackgroundColor(BORDER_SUBTLE),
                ChildOf(parent),
            ))
            .id(),
    }
}

fn spawn_table_row(
    commands: &mut Commands,
    table: Entity,
    cells: &[Vec<MdInline>],
    header: bool,
    agent_id: &AgentId,
    message_id: Option<MessageId>,
) {
    let row = commands
        .spawn((
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Row,
                border: UiRect::bottom(px(1)),
                ..default()
            },
            BackgroundColor(if header { BG_HEADER } else { Color::NONE }),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(table),
        ))
        .id();
    for cell in cells {
        let cell_node = commands
            .spawn((
                Node {
                    flex_grow: 1.0,
                    flex_basis: px(0),
                    min_width: px(0),
                    padding: UiRect::axes(px(8), px(4)),
                    ..default()
                },
                ChildOf(row),
            ))
            .id();
        spawn_inline_text(
            commands,
            cell_node,
            cell,
            SMALL_SIZE + 1.0,
            if header { TEXT_HEADING } else { TEXT_PRIMARY },
            agent_id,
            message_id,
        );
    }
}

fn spawn_inline_text(
    commands: &mut Commands,
    parent: Entity,
    inlines: &[MdInline],
    font_size: f32,
    base_color: Color,
    agent_id: &AgentId,
    message_id: Option<MessageId>,
) -> Entity {
    let root = commands
        .spawn((
            Text::new(""),
            TextFont {
                font: FontSource::sans_serif(),
                font_size: FontSize::Px(font_size),
                ..default()
            },
            TextColor(base_color),
            LineHeight::RelativeToFont(1.38),
            ChildOf(parent),
        ))
        .id();

    for inline in inlines {
        match inline {
            MdInline::Break => {
                commands.spawn((TextSpan::new("\n"), ChildOf(root)));
            }
            MdInline::Text { text, style } => {
                spawn_styled_span(commands, root, text, *style, font_size, base_color, None);
            }
            MdInline::Link { text, dest, style } => {
                let link_dest = dest.clone();
                let sel_agent = agent_id.clone();
                spawn_styled_span(
                    commands,
                    root,
                    text,
                    *style,
                    font_size,
                    TEXT_LINK,
                    Some((link_dest, sel_agent, message_id)),
                );
            }
        }
    }
    root
}

fn spawn_styled_span(
    commands: &mut Commands,
    root: Entity,
    text: &str,
    style: InlineStyle,
    font_size: f32,
    color: Color,
    link: Option<(String, AgentId, Option<MessageId>)>,
) {
    let font = if style.code {
        FontSource::monospace()
    } else {
        FontSource::sans_serif()
    };
    let size = if style.code {
        (font_size - 1.0).max(11.0)
    } else {
        font_size
    };
    let mut entity = commands.spawn((
        TextSpan::new(text.to_owned()),
        TextFont {
            font,
            font_size: FontSize::Px(size),
            ..default()
        },
        TextColor(if style.code { TEXT_CODE } else { color }),
        ChildOf(root),
    ));
    if style.code {
        entity.insert(TextBackgroundColor(BG_INLINE_CODE));
    }
    if style.strikethrough {
        entity.insert(Strikethrough);
    }
    if let Some((dest, agent, message)) = link {
        entity.insert(Underline);
        entity.observe(move |mut click: On<PointerClick>, mut commands: Commands| {
            click.propagate(false);
            let key = message.map_or_else(
                || SelectionKey::Agent(agent.clone()),
                |message| SelectionKey::Message {
                    agent: agent.clone(),
                    message,
                },
            );
            // Copy link destination to clipboard and show hint; never auto-fetch!
            commands.trigger(CopySourceText {
                text: dest.clone(),
                label: format!("Link: {dest}"),
            });
            commands.trigger(Select::with_hint(key, format!("Link: {dest}")));
        });
    }
}

fn spawn_code_block(
    commands: &mut Commands,
    parent: Entity,
    language: Option<&str>,
    raw: &str,
    lines: &[Vec<CodeToken>],
) -> Entity {
    let container = commands
        .spawn((
            Node {
                width: percent(100),
                flex_direction: FlexDirection::Column,
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(6)),
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(BG_CODE),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(parent),
        ))
        .id();

    // Header bar with language badge and Copy button.
    let header = commands
        .spawn((
            Node {
                width: percent(100),
                padding: UiRect::axes(px(10), px(4)),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                border: UiRect::bottom(px(1)),
                ..default()
            },
            BackgroundColor(BG_HEADER),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(container),
        ))
        .id();

    let lang_label = language.unwrap_or("text");
    commands.spawn((
        Text::new(lang_label),
        TextFont {
            font: FontSource::monospace(),
            font_size: FontSize::Px(11.5),
            ..default()
        },
        TextColor(TEXT_MUTED),
        ChildOf(header),
    ));

    let raw_copy = raw.to_owned();
    let line_count = raw.lines().count().max(1);
    commands
        .spawn((
            Node {
                padding: UiRect::axes(px(8), px(2)),
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(4)),
                ..default()
            },
            BackgroundColor(BG_BUTTON),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(header),
            children![(
                Text::new("Copy"),
                TextFont {
                    font: FontSource::sans_serif(),
                    font_size: FontSize::Px(11.5),
                    ..default()
                },
                TextColor(TEXT_PRIMARY),
                Pickable::IGNORE,
            )],
        ))
        .observe(move |mut click: On<PointerClick>, mut commands: Commands| {
            click.propagate(false);
            commands.trigger(CopySourceText {
                text: raw_copy.clone(),
                label: format!("Copied {line_count} line(s) of code"),
            });
        });

    let body = commands
        .spawn((
            Node {
                width: percent(100),
                padding: UiRect::all(px(10)),
                overflow: Overflow::clip_x(),
                ..default()
            },
            ChildOf(container),
        ))
        .id();

    let text_root = commands
        .spawn((
            Text::new(""),
            TextFont {
                font: FontSource::monospace(),
                font_size: FontSize::Px(CODE_SIZE),
                ..default()
            },
            TextColor(TEXT_CODE),
            LineHeight::RelativeToFont(1.32),
            ChildOf(body),
        ))
        .id();

    for (line_idx, tokens) in lines.iter().enumerate() {
        if line_idx > 0 {
            commands.spawn((TextSpan::new("\n"), ChildOf(text_root)));
        }
        for token in tokens {
            let [r, g, b] = token.rgb;
            commands.spawn((
                TextSpan::new(token.text.clone()),
                TextFont {
                    font: FontSource::monospace(),
                    font_size: FontSize::Px(CODE_SIZE),
                    ..default()
                },
                TextColor(Color::srgb_u8(r, g, b)),
                ChildOf(text_root),
            ));
        }
    }

    container
}

fn spawn_image_widget(
    commands: &mut Commands,
    parent: Entity,
    loaded: &LoadedImage,
    alt: &str,
    selection_key: Option<SelectionKey>,
) -> Entity {
    let aspect = if loaded.size.y > 0 {
        (loaded.size.x as f32) / (loaded.size.y as f32)
    } else {
        1.0
    };
    let display_h = (loaded.size.y as f32).clamp(24.0, MAX_IMAGE_HEIGHT_PX);
    let display_w = (display_h * aspect).max(24.0);

    let frame = commands
        .spawn((
            Node {
                max_width: percent(100),
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                padding: UiRect::all(px(6)),
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(6)),
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(BG_CARD),
            BorderColor::all(BORDER_SUBTLE),
            ChildOf(parent),
        ))
        .id();

    let mut img = commands.spawn((
        ImageNode::new(loaded.handle.clone()),
        Node {
            width: px(display_w),
            height: px(display_h),
            max_width: percent(100),
            aspect_ratio: Some(aspect),
            ..default()
        },
        ChildOf(frame),
    ));

    if let Some(key) = selection_key {
        let hint = if alt.is_empty() {
            "Selected inline image".to_owned()
        } else {
            format!("Selected image: {alt}")
        };
        img.observe(move |mut click: On<PointerClick>, mut commands: Commands| {
            click.propagate(false);
            commands.trigger(Select::with_hint(key.clone(), hint.clone()));
        });
    }

    if !alt.is_empty() {
        commands.spawn((
            Text::new(alt.to_owned()),
            TextFont {
                font: FontSource::sans_serif(),
                font_size: FontSize::Px(11.5),
                ..default()
            },
            TextColor(TEXT_MUTED),
            ChildOf(frame),
        ));
    }

    frame
}

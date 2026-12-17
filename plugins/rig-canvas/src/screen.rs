//! Direct `bevy_ratatui` windowed backend bridge and exact cell-to-UI mapping.
//!
//! `CanvasScreen` implements [`rig_tui::ExternalScreen`] directly against
//! [`bevy_ratatui::WindowedContext`] — no offscreen `TuiTestScreen` buffer
//! copies — and computes the exact logical UI pixel rectangle covering
//! `main_pane` while deferring automatically whenever a TUI overlay intersects
//! it or the fitted grid is stale.

use std::io;

use bevy::prelude::*;
use bevy::window::{PrimaryWindow, RequestRedraw as WindowRedraw};
use bevy_ratatui::WindowedContext;
use bevy_ratatui::windowed::{GridSize, TerminalGeometry, TerminalTexture};
use ratatui::Frame;
use ratatui::layout::{Position, Rect, Size};
use rig_tui::{ExternalScreen, MainPane, RequestRedraw as TuiRedraw, TuiDrawState, TuiFrame};

/// Which renderer currently owns the transcript region (`main_pane`).
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanvasMode {
    /// Pure Ratatui TUI rendered via `bevy_ratatui`'s windowed backend.
    #[default]
    Terminal,
    /// Native Bevy Parley streaming Markdown positioned over `main_pane`,
    /// while Ratatui continues to draw the editor, status line, strip, and
    /// all modal/completion overlays.
    Native,
}

impl CanvasMode {
    /// Toggles between [`Self::Terminal`] and [`Self::Native`].
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Terminal => Self::Native,
            Self::Native => Self::Terminal,
        }
    }

    /// Short human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Terminal => "tui",
            Self::Native => "native",
        }
    }
}

/// Tracks whether `WindowedPlugin` has fitted the `WindowedContext` grid to the
/// primary window yet.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CanvasFitted {
    pub(crate) fitted: bool,
    pub(crate) grid: Option<GridSize>,
}

/// Logical UI pixel rectangle for positioning the opaque native transcript root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogicalRect {
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
}

impl LogicalRect {
    /// Whether `point` (in logical window pixels, origin top-left) lies inside
    /// this rectangle.
    #[must_use]
    pub fn contains(&self, point: Vec2) -> bool {
        point.x >= self.left
            && point.y >= self.top
            && point.x < self.left + self.width
            && point.y < self.top + self.height
    }
}

/// Live placement and validity state of the native transcript overlay.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq)]
pub struct NativePanePlacement {
    /// `Some(rect)` when the native Markdown pane should be visible and own
    /// pointer/scroll input within `rect`; `None` when Terminal mode is active,
    /// an overlay covers `main_pane`, or geometry is stale/unfitted.
    pub active_rect: Option<LogicalRect>,
    /// Last draw generation observed from [`TuiDrawState`].
    pub draw_generation: u64,
    /// True when the native pane was temporarily hidden because a TUI overlay
    /// (picker, approval, completion, or Over panel) intersected `main_pane`.
    pub deferred_to_overlay: bool,
}

/// Direct [`rig_tui::ExternalScreen`] adapter borrowing `bevy_ratatui`'s
/// [`WindowedContext`] resource.
pub struct CanvasScreen;

impl ExternalScreen for CanvasScreen {
    type Res = WindowedContext;

    fn screen_size(screen: &Self::Res) -> Option<Size> {
        let size = screen.size().ok()?;
        (size.width > 0 && size.height > 0).then_some(size)
    }

    fn draw_screen(
        screen: &mut Self::Res,
        cursor: Option<Position>,
        draw: impl FnOnce(&mut Frame),
    ) -> io::Result<()> {
        screen
            .draw(|frame| {
                draw(frame);
                if let Some(pos) = cursor {
                    frame.set_cursor_position(pos);
                }
            })
            .map(|_| ())
            .map_err(|failure| io::Error::other(failure.to_string()))
    }
}

/// Tracks `WindowedPlugin`'s first grid fit and requests an immediate redraw
/// while the font/cell metrics are still settling so reactive low-power mode
/// never stalls on a blank initial window.
pub(crate) fn track_window_fit(
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    context: Option<Single<(&TerminalTexture, &WindowedContext)>>,
    mut fitted: ResMut<CanvasFitted>,
    mut tui_redraw: MessageWriter<TuiRedraw>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    let Some(window) = window else {
        return;
    };
    let Some(context) = context else {
        return;
    };
    let (texture, ctx) = context.into_inner();
    let physical = window.resolution.physical_size();
    let has_cell = texture.cell().is_some() && physical.min_element() > 0;
    let current_grid = ctx.backend().grid().size();

    if !has_cell {
        // Font metrics are measured on the first sync; wake winit so we fit immediately.
        fitted.set_if_neq(CanvasFitted {
            fitted: false,
            grid: None,
        });
        win_redraw.write(WindowRedraw);
        return;
    }

    let newly_fitted = !fitted.fitted || fitted.grid != Some(current_grid);
    fitted.set_if_neq(CanvasFitted {
        fitted: true,
        grid: Some(current_grid),
    });

    let measured_matches = texture
        .measured()
        .is_some_and(|geom| geom.grid() == current_grid);
    if newly_fitted || !measured_matches {
        tui_redraw.write(TuiRedraw);
        win_redraw.write(WindowRedraw);
    }
}

/// Maps a terminal cell rectangle into logical UI pixels inside `viewport_logical`,
/// accounting for `WindowedPlugin`'s centered `TerminalView` margins and rounding
/// shared edges once.
#[must_use]
pub fn cell_rect_to_logical_px(
    rect: Rect,
    grid: GridSize,
    texture_logical: Vec2,
    cell_logical: Vec2,
    viewport_logical: Vec2,
) -> Option<LogicalRect> {
    if rect.is_empty()
        || grid.width == 0
        || grid.height == 0
        || !texture_logical.is_finite()
        || !cell_logical.is_finite()
        || !viewport_logical.is_finite()
        || cell_logical.x <= 0.0
        || cell_logical.y <= 0.0
    {
        return None;
    }
    let margin = ((viewport_logical - texture_logical) * 0.5).max(Vec2::ZERO);
    let left = (margin.x + f32::from(rect.x) * cell_logical.x).round();
    let top = (margin.y + f32::from(rect.y) * cell_logical.y).round();
    let right = (margin.x + f32::from(rect.x.saturating_add(rect.width)) * cell_logical.x).round();
    let bottom =
        (margin.y + f32::from(rect.y.saturating_add(rect.height)) * cell_logical.y).round();
    let width = (right - left).max(0.0);
    let height = (bottom - top).max(0.0);
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    Some(LogicalRect {
        left,
        top,
        width,
        height,
    })
}

/// Pure placement & overlay-deference decision for the native Markdown pane.
///
/// Returns `(Option<LogicalRect>, deferred_to_overlay)`.
#[must_use]
pub fn compute_native_placement(
    mode: CanvasMode,
    frame: &TuiFrame,
    main_pane: Entity,
    fitted: CanvasFitted,
    measured: Option<TerminalGeometry>,
    viewport_logical: Vec2,
) -> (Option<LogicalRect>, bool) {
    if mode != CanvasMode::Native || !fitted.fitted {
        return (None, false);
    }
    let Some(geometry) = measured else {
        return (None, false);
    };
    let grid = geometry.grid();
    if fitted.grid != Some(grid)
        || frame.screen.width != grid.width
        || frame.screen.height != grid.height
    {
        return (None, false);
    }
    let Some(pane_area) = frame.area(main_pane) else {
        return (None, false);
    };
    if pane_area.is_empty() {
        return (None, false);
    }
    if frame.covered(pane_area) {
        return (None, true);
    }
    let rect = cell_rect_to_logical_px(
        pane_area,
        grid,
        geometry.logical_size(),
        geometry.cell_size(),
        viewport_logical,
    );
    (rect, false)
}

/// Updates [`NativePanePlacement`] after `TuiSystems::Render` and
/// `TerminalSystems::Sync`, before Bevy UI layout.
pub(crate) fn update_native_placement(
    mode: Res<CanvasMode>,
    frame: Res<TuiFrame>,
    draw_state: Res<TuiDrawState>,
    fitted: Res<CanvasFitted>,
    ui_scale: Option<Res<UiScale>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    texture: Option<Single<&TerminalTexture, With<WindowedContext>>>,
    main_pane: Query<Entity, With<MainPane>>,
    mut placement: ResMut<NativePanePlacement>,
) {
    let Some(pane_entity) = main_pane.iter().next() else {
        placement.set_if_neq(NativePanePlacement {
            active_rect: None,
            draw_generation: draw_state.generation,
            deferred_to_overlay: false,
        });
        return;
    };
    let Some(window) = window else {
        return;
    };
    let scale = ui_scale.map_or(1.0, |s| s.0).max(0.01);
    let viewport_logical = window.size() / scale;
    let measured = texture
        .as_deref()
        .and_then(|texture| texture.measured())
        .copied();

    let (active_rect, deferred_to_overlay) = compute_native_placement(
        *mode,
        &frame,
        pane_entity,
        *fitted,
        measured,
        viewport_logical,
    );
    placement.set_if_neq(NativePanePlacement {
        active_rect,
        draw_generation: draw_state.generation,
        deferred_to_overlay,
    });
}

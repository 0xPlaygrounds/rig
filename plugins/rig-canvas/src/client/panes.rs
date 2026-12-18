//! Window-local pane tree: splits, geometric focus moves, jump history.
//!
//! Panes are views; closing one never touches what it shows.

use super::draft::DraftId;
use super::link::SessionId;

/// What a pane shows.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum Buffer {
    /// An agent's transcript.
    Transcript {
        /// The session.
        session: SessionId,
        /// The agent's id.
        agent: String,
    },
    /// A draft.
    Draft(DraftId),
    /// The list of sessions.
    Sessions,
    /// An agent's live desktop, drawn by the desktop overlay.
    Desktop {
        /// The session.
        session: SessionId,
        /// The agent's id.
        agent: String,
    },
}

/// A pane's id, unique for the window's run.
pub type PaneId = u32;

/// One view.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Pane {
    /// Its id.
    pub id: PaneId,
    /// What it shows.
    pub buffer: Buffer,
    /// The line the point is on; `None` follows new output at the end.
    pub cursor: Option<usize>,
    /// Where a visual selection started, while one is active.
    pub anchor: Option<usize>,
    /// The first line shown, kept between frames so the view is stable.
    pub top: usize,
    /// The text width it was last drawn at, which transcripts wrap to;
    /// 0 before its first frame (no wrapping).
    pub width: usize,
}

impl Pane {
    fn new(id: PaneId, buffer: Buffer) -> Self {
        Self {
            id,
            buffer,
            cursor: None,
            anchor: None,
            top: 0,
            width: 0,
        }
    }

    fn reset(&mut self) {
        self.cursor = None;
        self.anchor = None;
        self.top = 0;
    }

    /// The point's line in a buffer of `len` lines.
    pub fn point(&self, len: usize) -> usize {
        self.cursor
            .map_or(len.saturating_sub(1), |c| c.min(len.saturating_sub(1)))
    }

    /// The selected lines, inclusive, in a buffer of `len` lines.
    pub fn selection(&self, len: usize) -> Option<(usize, usize)> {
        let anchor = self.anchor?.min(len.saturating_sub(1));
        let point = self.point(len);
        Some((anchor.min(point), anchor.max(point)))
    }

    /// The first line to show `height` rows of `len` lines with the point
    /// visible, moving `top` as little as possible.
    pub fn fit(&mut self, len: usize, height: usize) -> usize {
        let height = height.max(1);
        let last_top = len.saturating_sub(height);
        let top = match self.cursor {
            None => last_top,
            Some(_) => {
                let point = self.point(len);
                let mut top = self.top.min(last_top);
                if point < top {
                    top = point;
                } else if point >= top + height {
                    top = point + 1 - height;
                }
                top
            }
        };
        self.top = top;
        top
    }
}

/// How a split arranges its two halves.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Side by side (`SPC w v`).
    Columns,
    /// One above the other (`SPC w s`).
    Rows,
}

/// A direction to move focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    /// `h`.
    Left,
    /// `j`.
    Down,
    /// `k`.
    Up,
    /// `l`.
    Right,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
enum Node {
    Leaf(PaneId),
    Split(Axis, Box<Node>, Box<Node>),
}

/// A rectangle in a unit square, or in cells when laid out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    /// Left.
    pub x: f32,
    /// Top.
    pub y: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
}

/// The pane tree, its focus and jump history.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Panes {
    root: Node,
    panes: Vec<Pane>,
    focus: PaneId,
    next: PaneId,
    back: Vec<Buffer>,
    forward: Vec<Buffer>,
}

impl Panes {
    /// One pane showing `buffer`.
    pub fn new(buffer: Buffer) -> Self {
        Self {
            root: Node::Leaf(1),
            panes: vec![Pane::new(1, buffer)],
            focus: 1,
            next: 2,
            back: Vec::new(),
            forward: Vec::new(),
        }
    }

    /// The focused pane.
    pub fn focused(&self) -> Option<&Pane> {
        self.pane(self.focus)
    }

    /// The pane `id`.
    pub fn pane(&self, id: PaneId) -> Option<&Pane> {
        self.panes.iter().find(|pane| pane.id == id)
    }

    fn pane_mut(&mut self, id: PaneId) -> Option<&mut Pane> {
        self.panes.iter_mut().find(|pane| pane.id == id)
    }

    /// Every pane with its area within `area`, in tree order.
    pub fn layout(&self, area: Area) -> Vec<(PaneId, Area)> {
        let mut out = Vec::new();
        lay(&self.root, area, &mut out);
        out
    }

    /// Splits the focused pane along `axis`; the new pane shows the same
    /// buffer at its own position and takes focus.
    pub fn split(&mut self, axis: Axis) -> PaneId {
        let buffer = self
            .focused()
            .map(|pane| pane.buffer.clone())
            .unwrap_or(Buffer::Sessions);
        let id = self.next;
        self.next += 1;
        self.panes.push(Pane::new(id, buffer));
        replace_leaf(&mut self.root, self.focus, &|old| {
            Node::Split(axis, Box::new(Node::Leaf(old)), Box::new(Node::Leaf(id)))
        });
        self.focus = id;
        id
    }

    /// Opens a pane showing `buffer` to the left of the focused one and
    /// focuses it.
    pub fn open_left(&mut self, buffer: Buffer) -> PaneId {
        let id = self.next;
        self.next += 1;
        self.panes.push(Pane::new(id, buffer));
        replace_leaf(&mut self.root, self.focus, &|old| {
            Node::Split(
                Axis::Columns,
                Box::new(Node::Leaf(id)),
                Box::new(Node::Leaf(old)),
            )
        });
        self.focus = id;
        id
    }

    /// The first pane showing `buffer`, in tree order.
    pub fn showing(&self, buffer: &Buffer) -> Option<PaneId> {
        let unit = Area {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        };
        self.layout(unit)
            .into_iter()
            .map(|(id, _)| id)
            .find(|id| self.pane(*id).is_some_and(|p| &p.buffer == buffer))
    }

    /// Focuses pane `id` if it exists.
    pub fn focus_pane(&mut self, id: PaneId) -> bool {
        let found = self.pane(id).is_some();
        if found {
            self.focus = id;
        }
        found
    }

    /// Closes the focused pane unless it is the last; focus moves to its
    /// sibling's first pane.
    pub fn close(&mut self) -> bool {
        if self.panes.len() < 2 {
            return false;
        }
        let closing = self.focus;
        let Some(next) = remove_leaf(&mut self.root, closing) else {
            return false;
        };
        self.panes.retain(|pane| pane.id != closing);
        self.focus = next;
        true
    }

    /// Moves focus to the nearest pane in `dir`, by geometry.
    pub fn move_focus(&mut self, dir: Dir) -> bool {
        let unit = Area {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        };
        let areas = self.layout(unit);
        let Some(&(_, from)) = areas.iter().find(|(id, _)| *id == self.focus) else {
            return false;
        };
        let (cx, cy) = (from.x + from.w / 2.0, from.y + from.h / 2.0);
        let best = areas
            .iter()
            .filter(|(id, _)| *id != self.focus)
            .filter(|(_, to)| match dir {
                Dir::Left => to.x + to.w <= from.x + 1e-4,
                Dir::Right => to.x >= from.x + from.w - 1e-4,
                Dir::Up => to.y + to.h <= from.y + 1e-4,
                Dir::Down => to.y >= from.y + from.h - 1e-4,
            })
            .min_by(|(_, a), (_, b)| {
                let d = |r: &Area| {
                    let (x, y) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
                    (x - cx).powi(2) + (y - cy).powi(2)
                };
                d(a).total_cmp(&d(b))
            });
        match best {
            Some(&(id, _)) => {
                self.focus = id;
                true
            }
            None => false,
        }
    }

    /// Retired drafts cannot be revisited, including through jump history.
    pub(super) fn retire_draft(&mut self, id: DraftId, to: &super::draft::Recipient) {
        let old = Buffer::Draft(id);
        self.back.retain(|buffer| buffer != &old);
        self.forward.retain(|buffer| buffer != &old);
        for pane in &mut self.panes {
            if pane.buffer == old {
                pane.buffer = Buffer::Transcript {
                    session: to.session.clone(),
                    agent: to.agent.clone(),
                };
                pane.reset();
            }
        }
    }

    /// Shows `buffer` in the focused pane, remembering the old one.
    pub fn visit(&mut self, buffer: Buffer) {
        let focus = self.focus;
        if let Some(pane) = self.pane_mut(focus)
            && pane.buffer != buffer
        {
            let old = std::mem::replace(&mut pane.buffer, buffer);
            pane.reset();
            self.back.push(old);
            self.forward.clear();
        }
    }

    /// `Ctrl-o`: the previous buffer.
    pub fn jump_back(&mut self) -> bool {
        self.jump(true)
    }

    /// `Ctrl-i`: undo a jump back.
    pub fn jump_forward(&mut self) -> bool {
        self.jump(false)
    }

    fn jump(&mut self, back: bool) -> bool {
        let focus = self.focus;
        let target = if back {
            self.back.pop()
        } else {
            self.forward.pop()
        };
        let Some(target) = target else {
            return false;
        };
        let Some(pane) = self.pane_mut(focus) else {
            return false;
        };
        let old = std::mem::replace(&mut pane.buffer, target);
        pane.reset();
        if back {
            self.forward.push(old);
        } else {
            self.back.push(old);
        }
        true
    }

    /// Moves the focused pane's point by `lines` (negative is up) in a
    /// buffer of `len` lines; reaching the end follows output again.
    pub fn move_point(&mut self, lines: isize, len: usize) {
        if let Some(pane) = self.focused_mut() {
            let at = pane.point(len).saturating_add_signed(lines);
            pane.cursor =
                (at + 1 < len || pane.anchor.is_some()).then_some(at.min(len.saturating_sub(1)));
        }
    }

    /// Puts the focused pane's point on `line`; `None` follows the end.
    pub fn set_point(&mut self, line: Option<usize>) {
        if let Some(pane) = self.focused_mut() {
            pane.cursor = line;
        }
    }

    /// Starts a visual selection at the point, or ends it.
    pub fn toggle_visual(&mut self, len: usize) {
        if let Some(pane) = self.focused_mut() {
            pane.anchor = match pane.anchor {
                Some(_) => None,
                None => {
                    let point = pane.point(len);
                    pane.cursor = Some(point);
                    Some(point)
                }
            };
        }
    }

    fn focused_mut(&mut self) -> Option<&mut Pane> {
        let focus = self.focus;
        self.pane_mut(focus)
    }

    /// The pane `id`, to update what the view keeps between frames.
    pub fn pane_mut_by_id(&mut self, id: PaneId) -> Option<&mut Pane> {
        self.pane_mut(id)
    }

    /// Points every pane showing a buffer of `session` at the session list,
    /// as on detach. History entries for it are dropped too.
    pub fn forget_session(&mut self, session: &str) {
        let of = |buffer: &Buffer| matches!(buffer, Buffer::Transcript { session: s, .. } | Buffer::Desktop { session: s, .. } if s == session);
        for pane in &mut self.panes {
            if of(&pane.buffer) {
                pane.buffer = Buffer::Sessions;
                pane.reset();
            }
        }
        self.back.retain(|buffer| !of(buffer));
        self.forward.retain(|buffer| !of(buffer));
    }

    /// Every pane, in no particular order.
    pub fn panes(&self) -> &[Pane] {
        &self.panes
    }

    /// The focused pane's id.
    pub fn focus(&self) -> PaneId {
        self.focus
    }
}

fn lay(node: &Node, area: Area, out: &mut Vec<(PaneId, Area)>) {
    match node {
        Node::Leaf(id) => out.push((*id, area)),
        Node::Split(Axis::Columns, a, b) => {
            let half = area.w / 2.0;
            lay(a, Area { w: half, ..area }, out);
            lay(
                b,
                Area {
                    x: area.x + half,
                    w: area.w - half,
                    ..area
                },
                out,
            );
        }
        Node::Split(Axis::Rows, a, b) => {
            let half = area.h / 2.0;
            lay(a, Area { h: half, ..area }, out);
            lay(
                b,
                Area {
                    y: area.y + half,
                    h: area.h - half,
                    ..area
                },
                out,
            );
        }
    }
}

fn replace_leaf(node: &mut Node, target: PaneId, with: &dyn Fn(PaneId) -> Node) -> bool {
    match node {
        Node::Leaf(id) if *id == target => {
            *node = with(*id);
            true
        }
        Node::Leaf(_) => false,
        Node::Split(_, a, b) => replace_leaf(a, target, with) || replace_leaf(b, target, with),
    }
}

fn first_leaf(node: &Node) -> PaneId {
    match node {
        Node::Leaf(id) => *id,
        Node::Split(_, a, _) => first_leaf(a),
    }
}

/// Removes `target`, collapsing its split; the pane to focus next.
fn remove_leaf(node: &mut Node, target: PaneId) -> Option<PaneId> {
    let Node::Split(_, a, b) = node else {
        return None;
    };
    let keep = match (&**a, &**b) {
        (Node::Leaf(id), _) if *id == target => Some((**b).clone()),
        (_, Node::Leaf(id)) if *id == target => Some((**a).clone()),
        _ => None,
    };
    if let Some(keep) = keep {
        let focus = first_leaf(&keep);
        *node = keep;
        return Some(focus);
    }
    remove_leaf(a, target).or_else(|| remove_leaf(b, target))
}

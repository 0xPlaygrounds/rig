//! What the HUD knows and how it behaves, with no window, GPU or socket.
//!
//! Three clocks meet here and are kept apart on purpose:
//! - `apply`, `pointer` and `poll` run whenever something happens, even while
//!   the output is asleep and no frame may be drawn. Stop and Deny live here.
//! - `step` advances the animation, once per drawn frame.
//! - `committed` and `presented` report what the compositor really has. Hit
//!   tests, `HitRegions`, the settle guard and `CaptureHiddenAck` only ever
//!   trust those two.

use std::collections::VecDeque;

use bevy::prelude::{Rect, Resource, Vec2};
use rig_companion_proto::SETTLE_MS;
use rig_companion_proto::hud::{
    AgentPip, CompanionState, ConfirmReject, ConfirmReport, DecisionSource, HitKind, HitRegion,
    HudReport, HudToPlugin, Mode, PluginToHud, Provenance, Rect as WireRect, Rgba, Shape, Speaker,
};
use rig_companion_proto::safety::{ConfirmEval, PendingConfirm};

use crate::view::Hit;
use crate::wl::{Event, OutputInfo};

const MAX_LEASE_MS: u32 = 1000;
const PRESENT_TIMEOUT_MS: u64 = 3000;
const MAX_INK: usize = 256;
/// Longest summary the card shows in full. Approving text one cannot read is
/// not approval, so anything longer can only be denied here.
const MAX_SUMMARY: usize = 420;
const MAX_SUMMARY_LINES: usize = 10;
pub const MIC_BASE: f32 = 0.12;
const NAP_AFTER: f64 = 60.0;
/// Half size of the companion's own box, for bounds and reports.
pub const BODY: Vec2 = Vec2::new(36.0, 44.0);

const FLY_OMEGA: f32 = 17.0;
const FLY_ZETA: f32 = 0.86;
const SUBSTEP: f32 = 1.0 / 240.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    Rest,
    Fly { to: Vec2, ripple: bool },
    Drag { grab: Vec2 },
    Toss,
}

/// One googly pupil, in units of how far it may roam from the eye's centre.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pupil {
    pub at: Vec2,
    vel: Vec2,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub pos: Vec2,
    pub vel: Vec2,
    pub motion: Motion,
    pub tilt: f32,
    tilt_v: f32,
    pub tail: f32,
    tail_v: f32,
    /// Stretch along the direction of travel.
    pub stretch: f32,
    pub pupils: [Pupil; 2],
    gaze: Vec2,
    next_glance: f64,
    blink_at: f64,
    pub lids: f32,
    pub ears: [f32; 2],
    twitch: (usize, f64),
    pub hover: f32,
}

#[derive(Clone, Debug)]
pub struct Bubble {
    pub text: String,
    pub speaker: Speaker,
    pub partial: bool,
    pub born: f64,
    pub ends: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Ink {
    pub id: String,
    pub shape: Shape,
    pub color: Rgba,
    pub clip: Option<WireRect>,
    pub born: f64,
    pub ends: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Confirm {
    pub gate: PendingConfirm,
    pub summary: String,
    pub countdown_ms: u32,
    pub born: f64,
    /// First time it was ever on screen; the countdown runs from here.
    pub first_shown_ms: Option<u64>,
    /// Deadline for establishing presentation, including after surface loss.
    present_by_ms: u64,
    /// Where the card was last laid out, surface-local.
    rect: Option<Rect>,
    /// The settle clock starts when this frame, or a later one, is presented.
    since_frame: Option<u64>,
    pub refused_at: f64,
}

impl Confirm {
    fn restart(&mut self, now_ms: u64) {
        // Continuous movement must not extend an unseen card's deadline.
        if self.gate.shown_at_ms.take().is_some() {
            self.present_by_ms = now_ms + PRESENT_TIMEOUT_MS;
        }
        self.since_frame = None;
    }
}

#[derive(Clone, Copy, Debug)]
struct Hide {
    token: u64,
    until_ms: u64,
    phase: HidePhase,
}

#[derive(Clone, Copy, Debug)]
enum HidePhase {
    Blanking { since: u64 },
    Unmapping { frame: u64, at_ms: u64 },
    Hidden,
}

struct Restore {
    token: u64,
    since: u64,
    present_by_ms: u64,
}

/// A button that went down and what it went down on.
#[derive(Clone, Debug)]
pub struct Press {
    pub kind: HitKind,
    pub at: f64,
    armed: Option<Armed>,
}

#[derive(Clone, Debug)]
struct Armed {
    review_id: String,
    nonce: String,
    shown_at_ms: Option<u64>,
    press_ms: u64,
    source: DecisionSource,
}

#[derive(Clone, Copy, Debug)]
pub struct Speck {
    pub pos: Vec2,
    pub vel: Vec2,
    pub spin: f32,
    pub born: f64,
    pub hue: usize,
}

#[derive(Default)]
struct Committed {
    hits: Vec<Hit>,
    origin: Vec2,
    seq: u64,
}

#[derive(Resource)]
pub struct Hud {
    /// Monotonic seconds of the last `poll`.
    pub t: f64,
    now_ms: u64,
    pub state: CompanionState,
    pub state_at: f64,
    pub mode: Mode,
    pub roster: Vec<AgentPip>,
    pub body: Body,
    pub bubble: Option<Bubble>,
    pub ink: Vec<Ink>,
    pub confirm: Option<Confirm>,
    pub ripples: Vec<(Vec2, f64)>,
    pub trail: VecDeque<(Vec2, f64)>,
    pub specks: Vec<Speck>,
    /// Pointer in global logical pixels while it is on one of our regions.
    pub pointer: Option<Vec2>,
    pub press: Option<Press>,
    /// The current output, compositor-global logical pixels.
    pub screen: Rect,
    pub screen_name: String,
    outputs: Vec<(String, Rect)>,
    /// Another output the companion must move to first.
    pub want_output: Option<String>,
    /// `--demo` keeps the Stop pill up even when idle.
    pub always_stoppable: bool,
    pub nap: bool,
    last_busy: f64,
    queued_move: Option<(Vec2, bool, Option<String>)>,
    hide: Option<Hide>,
    unhide_ack: Option<Restore>,
    committed: Committed,
    applied_seq: u64,
    /// Id of the next frame to be drawn.
    pub frame: u64,
    dirty: bool,
    out: Vec<HudToPlugin>,
    rng: u64,
}

fn finite(v: f32) -> bool {
    v.is_finite() && v.abs() < 1e6
}

fn finite_rect(r: &WireRect) -> bool {
    [r.x, r.y, r.w, r.h].into_iter().all(finite)
}

/// Where a shape draws the eye, in global pixels.
pub fn ink_center(shape: &Shape) -> Vec2 {
    match shape {
        Shape::Circle { cx, cy, .. } => Vec2::new(*cx, *cy),
        Shape::Arrow { to, .. } => Vec2::from(*to),
        Shape::Highlight { rect: r } | Shape::Rect { rect: r } => {
            Vec2::new(r.x + r.w * 0.5, r.y + r.h * 0.5)
        }
        Shape::Label { at, .. } => Vec2::from(*at),
    }
}

/// Drop control and direction-override characters: in a confirm card they can
/// make text read as something it is not, elsewhere they only break layout.
pub fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c == '\t' { ' ' } else { c })
        .filter(|c| {
            *c == '\n'
                || !(c.is_control()
                    || matches!(*c, '\u{ad}' | '\u{61c}' | '\u{200b}' | '\u{200e}'..='\u{200f}'
                        | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}'
                        | '\u{e0000}'..='\u{e007f}'))
        })
        .collect()
}

impl Hud {
    pub fn new(now_ms: u64) -> Self {
        let t = now_ms as f64 / 1000.0;
        Self {
            t,
            now_ms,
            state: CompanionState::Idle,
            state_at: t,
            mode: Mode::default(),
            roster: Vec::new(),
            body: Body {
                pos: Vec2::ZERO,
                vel: Vec2::ZERO,
                motion: Motion::Rest,
                tilt: 0.0,
                tilt_v: 0.0,
                tail: 0.0,
                tail_v: 0.0,
                stretch: 0.0,
                pupils: [Pupil::default(); 2],
                gaze: Vec2::ZERO,
                next_glance: t + 1.5,
                blink_at: t + 2.0,
                lids: 0.0,
                ears: [0.0; 2],
                twitch: (0, t + 4.0),
                hover: 0.0,
            },
            bubble: None,
            ink: Vec::new(),
            confirm: None,
            ripples: Vec::new(),
            trail: VecDeque::new(),
            specks: Vec::new(),
            pointer: None,
            press: None,
            screen: Rect::new(0.0, 0.0, 1.0, 1.0),
            screen_name: String::new(),
            outputs: Vec::new(),
            want_output: None,
            always_stoppable: false,
            nap: false,
            last_busy: t,
            queued_move: None,
            hide: None,
            unhide_ack: None,
            committed: Committed::default(),
            applied_seq: 0,
            frame: 1,
            dirty: true,
            out: Vec::new(),
            rng: now_ms | 1,
        }
    }

    pub fn take_out(&mut self) -> Vec<HudToPlugin> {
        std::mem::take(&mut self.out)
    }

    fn random(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    // ----- outputs ------------------------------------------------------

    pub fn set_outputs(&mut self, current: &OutputInfo, size: (u32, u32), all: &[OutputInfo]) {
        let rect = |o: &OutputInfo| {
            let min = Vec2::new(o.pos.0 as f32, o.pos.1 as f32);
            Rect::from_corners(min, min + Vec2::new(o.size.0 as f32, o.size.1 as f32))
        };
        self.outputs = all.iter().map(|o| (o.name.clone(), rect(o))).collect();
        let min = rect(current).min;
        let screen = Rect::from_corners(min, min + Vec2::new(size.0 as f32, size.1 as f32));
        if screen == self.screen && current.name == self.screen_name {
            return;
        }
        let first = self.screen_name.is_empty() && self.screen.width() <= 1.0;
        self.unsettle();
        self.screen = screen;
        self.screen_name = current.name.clone();
        self.body.pos =
            if first { screen.max - Vec2::new(150.0, 170.0) } else { self.body.pos };
        self.body.pos = self.fit(self.body.pos, screen);
        self.trail.clear();
        self.dirty = true;
    }

    /// Keep the companion wholly on `screen`.
    fn fit(&self, p: Vec2, screen: Rect) -> Vec2 {
        let lo = screen.min + Vec2::new(BODY.x, BODY.y + 8.0);
        let hi = (screen.max - BODY).max(lo);
        p.clamp(lo, hi)
    }

    // ----- messages -----------------------------------------------------

    pub fn apply(&mut self, seq: u64, msg: PluginToHud) {
        self.applied_seq = seq;
        let refuse = |why: String| HudToPlugin::ProtocolError { seq: Some(seq), why };
        match msg {
            // Queries never wake a napping companion.
            PluginToHud::Ping { req } => {
                self.out.push(HudToPlugin::Pong { req, at_ms: self.now_ms });
                return;
            }
            PluginToHud::QueryHitRegions { req } => {
                let c = &self.committed;
                let regions = c.hits.iter().map(|h| h.on_screen(c.origin)).collect();
                self.out.push(HudToPlugin::HitRegions { req, applied_seq: c.seq, regions });
                return;
            }
            PluginToHud::QueryState { req } => {
                let report = self.report();
                self.out.push(HudToPlugin::StateReport { req, applied_seq: seq, report });
                return;
            }
            // The render loop answers this one; it has the numbers.
            PluginToHud::QueryMetrics { .. } => return,
            PluginToHud::Hello { .. } | PluginToHud::Shutdown => {}

            PluginToHud::State { state } => self.set_state(state),
            PluginToHud::Roster { agents } => self.roster = agents,
            PluginToHud::ModeChanged { mode } => self.mode = mode,
            PluginToHud::MoveTo { x, y, monitor, ripple } => {
                if finite(x) && finite(y) {
                    self.move_to(Vec2::new(x, y), ripple, monitor);
                } else {
                    self.out.push(refuse(format!("move_to {x},{y} is off every screen")));
                }
            }
            PluginToHud::Say { text, ttl_ms } => {
                let text = clean(&text);
                self.bubble = (!text.trim().is_empty()).then(|| Bubble {
                    text,
                    speaker: Speaker::Assistant,
                    partial: false,
                    born: self.t,
                    ends: ttl_ms.map(|ms| self.t + f64::from(ms) / 1000.0),
                });
            }
            PluginToHud::Transcript { speaker, text, is_final } => {
                let text = clean(&text);
                // A growing transcript is one bubble, not a new one each word.
                let born = self
                    .bubble
                    .as_ref()
                    .filter(|b| b.partial && b.speaker == speaker)
                    .map_or(self.t, |b| b.born);
                let read = 3.0 + text.chars().count() as f64 * 0.05;
                self.bubble = (!text.trim().is_empty()).then(|| Bubble {
                    text,
                    speaker,
                    partial: !is_final,
                    born,
                    ends: is_final.then_some(self.t + read),
                });
            }
            PluginToHud::ClearBubble => {
                if let Some(b) = &mut self.bubble {
                    b.ends = Some(self.t.min(b.ends.unwrap_or(f64::MAX)));
                }
            }
            PluginToHud::Draw { id, shape, color, ttl_ms, clip } => {
                let ok = match &shape {
                    Shape::Circle { cx, cy, r } => finite(*cx) && finite(*cy) && finite(*r),
                    Shape::Arrow { from, to } => from.iter().chain(to).copied().all(finite),
                    Shape::Highlight { rect } | Shape::Rect { rect } => finite_rect(rect),
                    Shape::Label { at, .. } => at.iter().copied().all(finite),
                } && clip.as_ref().is_none_or(finite_rect);
                let replaces = self.ink.iter().any(|i| i.id == id);
                if !ok {
                    self.out.push(refuse(format!("ink {id:?} has unusable coordinates")));
                } else if !replaces && self.ink.len() >= MAX_INK {
                    self.out.push(refuse(format!("ink {id:?}: {MAX_INK} shapes already drawn")));
                } else {
                    self.ink.retain(|i| i.id != id);
                    let ends = ttl_ms.map(|ms| self.t + f64::from(ms) / 1000.0);
                    self.ink.push(Ink { id, shape, color, clip, born: self.t, ends });
                }
            }
            PluginToHud::ClearInk { id } => {
                for ink in self.ink.iter_mut().filter(|i| id.as_ref().is_none_or(|x| *x == i.id)) {
                    ink.ends = Some(self.t.min(ink.ends.unwrap_or(f64::MAX)));
                }
            }
            PluginToHud::ShowConfirm {
                review_id,
                nonce,
                summary,
                countdown_ms,
                settle_ms,
                approve_enabled,
            } => {
                let readable = summary.chars().count() <= MAX_SUMMARY
                    && summary.lines().count() <= MAX_SUMMARY_LINES;
                self.confirm = Some(Confirm {
                    gate: PendingConfirm::new(
                        review_id,
                        nonce,
                        settle_ms.max(SETTLE_MS),
                        approve_enabled && readable,
                        true,
                    ),
                    summary: clean(&summary),
                    countdown_ms,
                    born: self.t,
                    first_shown_ms: None,
                    present_by_ms: self.now_ms + PRESENT_TIMEOUT_MS,
                    rect: None,
                    since_frame: None,
                    refused_at: 0.0,
                });
            }
            PluginToHud::CancelConfirm { review_id } => {
                self.confirm.take_if(|c| c.gate.review_id == review_id);
            }
            PluginToHud::SetCaptureHidden { token, hidden, lease_ms } => {
                if hidden {
                    if lease_ms > MAX_LEASE_MS {
                        self.out.push(refuse(format!(
                            "hide lease {lease_ms} ms shortened to {MAX_LEASE_MS} ms"
                        )));
                    }
                    self.hide = Some(Hide {
                        token,
                        until_ms: self.now_ms + u64::from(lease_ms.min(MAX_LEASE_MS)),
                        phase: HidePhase::Blanking { since: self.frame },
                    });
                    self.unhide_ack = None;
                    self.event(Event::Leave);
                    self.unsettle();
                } else {
                    self.unhide(token);
                }
            }
        }
        self.touch();
    }

    fn touch(&mut self) {
        self.dirty = true;
        self.last_busy = self.t;
        self.nap = false;
    }

    fn set_state(&mut self, state: CompanionState) {
        // A changing mic level is not a change of state.
        if std::mem::discriminant(&state) != std::mem::discriminant(&self.state) {
            self.state_at = self.t;
            if matches!(state, CompanionState::Done { .. }) {
                self.celebrate();
            }
        }
        self.state = state;
    }

    fn celebrate(&mut self) {
        for i in 0..34 {
            let a = -1.57 + (self.random() - 0.5) * 2.6;
            let v = 190.0 + 260.0 * self.random();
            let speck = Speck {
                pos: self.body.pos + Vec2::new(0.0, -10.0),
                vel: Vec2::from_angle(a) * v,
                spin: (self.random() - 0.5) * 18.0,
                born: self.t + f64::from(self.random()) * 0.06,
                hue: i,
            };
            self.specks.push(speck);
        }
    }

    fn move_to(&mut self, to: Vec2, ripple: bool, monitor: Option<String>) {
        // The user's hand wins; go where the agent wants once it lets go.
        if let Motion::Drag { .. } = self.body.motion {
            self.queued_move = Some((to, ripple, monitor));
            return;
        }
        let by_name = |n: &String| self.outputs.iter().find(|(name, _)| name == n);
        let target = monitor
            .as_ref()
            .and_then(by_name)
            .or_else(|| self.outputs.iter().find(|(_, r)| r.contains(to)));
        let screen = match target {
            Some((name, rect)) if *name != self.screen_name => {
                self.want_output = Some(name.clone());
                *rect
            }
            _ => {
                self.want_output = None;
                self.screen
            }
        };
        let to = self.fit(to, screen);
        let d = to - self.body.pos;
        let dist = d.length();
        if dist > 60.0 && !matches!(self.body.motion, Motion::Fly { .. }) {
            // Kick off sideways, always bowing up the screen, and let the
            // spring turn that into an arc.
            let n = Vec2::new(-d.y, d.x) / dist;
            let up = if n.y > 0.0 { -n } else { n };
            self.body.vel += up * (dist * 0.2).min(110.0) * FLY_OMEGA * 2.0;
        }
        self.body.motion = Motion::Fly { to, ripple };
    }

    // ----- confirm ------------------------------------------------------

    /// Restart the settle clock: it begins again at the next presented frame.
    fn unsettle(&mut self) {
        if let Some(c) = &mut self.confirm {
            c.restart(self.now_ms);
        }
    }

    /// The layout put the card here for the frame about to be drawn.
    pub fn confirm_laid_out(&mut self, rect: Rect) {
        let frame = self.frame;
        if self.hide.is_some() {
            return;
        }
        let Some(c) = &mut self.confirm else { return };
        let moved = c.rect.is_none_or(|r| {
            (r.min - rect.min).abs().max_element() > 0.5 || (r.max - rect.max).abs().max_element() > 0.5
        });
        if moved || c.since_frame.is_none() {
            c.rect = Some(rect);
            c.restart(self.now_ms);
            c.since_frame = Some(frame);
        }
    }

    fn reject(&mut self, review_id: String, reason: ConfirmReject, shown: Option<u64>, at: u64) {
        let elapsed_ms = shown.map_or(0, |s| at.saturating_sub(s) as u32);
        self.out.push(HudToPlugin::ConfirmRejected { review_id, reason, elapsed_ms });
        if let Some(c) = &mut self.confirm {
            c.refused_at = self.t;
        }
    }

    fn decide(&mut self, approved: bool, source: DecisionSource, at: u64) {
        let Some(c) = self.confirm.take() else { return };
        // A timeout measures the countdown; a click, the settled card.
        let first = c.first_shown_ms;
        let shown = if source == DecisionSource::Timeout { first } else { c.gate.shown_at_ms };
        let shown = shown.or(first).unwrap_or(at);
        self.out.push(HudToPlugin::ConfirmDecision {
            review_id: c.gate.review_id,
            nonce: c.gate.nonce,
            approved,
            source,
            elapsed_ms: at.saturating_sub(shown) as u32,
            input_at_ms: at,
        });
    }

    /// Why pressing Approve at `at` would not count, if it would not.
    fn approve_blocked(&self, c: &Confirm, at: u64) -> Option<ConfirmReject> {
        // The HUD has no physical provenance to offer and says so in its
        // capabilities; what it can judge is presentation and timing.
        let verdict =
            c.gate.clone().evaluate(&c.gate.nonce, true, at, Provenance::None, false);
        match verdict {
            ConfirmEval::Approved => None,
            ConfirmEval::RejectedApproveDisabled => Some(ConfirmReject::ApproveDisabled),
            _ if self.hide.is_some() => Some(ConfirmReject::Hidden),
            _ => Some(ConfirmReject::Settling),
        }
    }

    fn press_approve(&mut self, at: u64, source: DecisionSource) -> Option<Armed> {
        let c = self.confirm.as_ref()?;
        let id = c.gate.review_id.clone();
        let shown = c.gate.shown_at_ms;
        if let Some(reason) = self.approve_blocked(c, at) {
            self.reject(id, reason, shown, at);
            return None;
        }
        let nonce = c.gate.nonce.clone();
        Some(Armed { review_id: id, nonce, shown_at_ms: shown, press_ms: at, source })
    }

    /// Approve needs a press that was already valid and a release still on the
    /// same, unmoved, unhidden card. The press time is what counts.
    fn release_approve(&mut self, a: Armed) {
        let same = self
            .confirm
            .as_ref()
            .filter(|c| c.gate.review_id == a.review_id && c.gate.nonce == a.nonce);
        let refusal = match same {
            None => Some(ConfirmReject::UnknownReview),
            Some(_) if self.hide.is_some() => Some(ConfirmReject::Hidden),
            Some(c) if c.gate.shown_at_ms != a.shown_at_ms => Some(ConfirmReject::Settling),
            Some(c) => self.approve_blocked(c, a.press_ms),
        };
        match refusal {
            Some(reason) => self.reject(a.review_id, reason, a.shown_at_ms, a.press_ms),
            None => self.decide(true, a.source, a.press_ms),
        }
    }

    // ----- capture hiding -------------------------------------------------

    pub fn hidden(&self) -> bool {
        self.hide.is_some()
    }

    /// Frame numbers never reset, even across surfaces. Cutting the stream
    /// here makes late feedback harmless even with identical output geometry.
    pub fn surface_lost(&mut self) {
        self.unsettle();
        self.event(Event::Leave);
        self.committed.hits.clear();
        if let Some(r) = &mut self.unhide_ack {
            r.since = self.frame;
        }
        if let Some(Hide { phase: HidePhase::Blanking { since }, .. }) = &mut self.hide {
            *since = self.frame;
        }
    }

    pub fn unmapping(&self) -> Option<u64> {
        match self.hide?.phase {
            HidePhase::Unmapping { frame, .. } => Some(frame),
            _ => None,
        }
    }

    pub fn stay_unmapped(&self) -> bool {
        self.hide.is_some_and(|h| !matches!(h.phase, HidePhase::Blanking { .. }))
    }

    fn unhide(&mut self, token: u64) {
        self.hide = None;
        self.unhide_ack = Some(Restore {
            token,
            since: self.frame,
            present_by_ms: self.now_ms + PRESENT_TIMEOUT_MS,
        });
        self.unsettle();
        self.dirty = true;
    }

    // ----- pointer --------------------------------------------------------

    fn hit(&self, local: Vec2) -> Option<HitKind> {
        self.committed.hits.iter().find(|h| h.contains(local)).map(|h| h.kind)
    }

    pub fn hovered(&self) -> Option<HitKind> {
        self.hit(self.pointer? - self.screen.min)
    }

    pub fn event(&mut self, ev: Event) {
        match ev {
            Event::Motion { x, y } => {
                let p = self.screen.min + Vec2::new(x, y);
                self.pointer = Some(p);
                self.touch();
            }
            Event::Leave => {
                self.pointer = None;
                self.press = None;
                self.drop_body();
                self.touch();
            }
            Event::Down { x, y, at_ms, touch } => {
                let local = Vec2::new(x, y);
                self.pointer = Some(self.screen.min + local);
                self.touch();
                if let Some(kind) = self.hit(local) {
                    self.press_on(kind, at_ms, touch);
                }
            }
            Event::Up { x, y } => {
                let local = Vec2::new(x, y);
                self.touch();
                self.drop_body();
                if let Some(Press { armed: Some(armed), .. }) = self.press.take()
                    && self.hit(local) == Some(HitKind::Approve)
                {
                    self.release_approve(armed);
                }
            }
            Event::Presented { frame, at_ms } => self.presented(frame, at_ms),
            Event::Unmapped { frame } => {
                if let Some(h) = &mut self.hide
                    && let HidePhase::Unmapping { frame: blank, at_ms } = h.phase
                    && blank == frame && self.now_ms < h.until_ms
                {
                    h.phase = HidePhase::Hidden;
                    self.out.push(HudToPlugin::CaptureHiddenAck {
                        token: h.token, hidden: true, presented_at_ms: at_ms,
                    });
                }
            }
        }
    }

    fn press_on(&mut self, kind: HitKind, at: u64, touch: bool) {
        let source = if touch { DecisionSource::Touch } else { DecisionSource::Pointer };
        let mut armed = None;
        match kind {
            // Safe directions act on the press itself, always.
            HitKind::Stop => self.out.push(HudToPlugin::UserStop { input_at_ms: at }),
            HitKind::Pause => self.out.push(HudToPlugin::UserTogglePause { input_at_ms: at }),
            HitKind::Deny => self.decide(false, source, at),
            HitKind::Approve => armed = self.press_approve(at, source),
            HitKind::Companion => {
                if let Some(p) = self.pointer {
                    self.body.motion = Motion::Drag { grab: self.body.pos - p };
                }
            }
        }
        self.press = Some(Press { kind, at: self.t, armed });
    }

    fn drop_body(&mut self) {
        if !matches!(self.body.motion, Motion::Drag { .. }) {
            return;
        }
        if let Some((to, ripple, monitor)) = self.queued_move.take() {
            self.body.motion = Motion::Rest;
            self.report_moved();
            self.move_to(to, ripple, monitor);
            return;
        }
        let thrown = self.body.vel.length() > 140.0;
        self.body.motion = if thrown { Motion::Toss } else { Motion::Rest };
        self.body.vel = self.body.vel.clamp_length_max(3600.0);
        self.report_moved();
    }

    fn report_moved(&mut self) {
        let p = self.body.pos;
        let monitor = (!self.screen_name.is_empty()).then(|| self.screen_name.clone());
        self.out.push(HudToPlugin::CompanionMoved { x: p.x, y: p.y, monitor });
    }

    // ----- what the compositor has ---------------------------------------

    /// The frame `self.frame` was committed with this input region.
    pub fn committed(&mut self, hits: Vec<Hit>, origin: Vec2) {
        debug_assert!(!self.hidden() || hits.is_empty());
        self.committed = Committed { hits, origin, seq: self.applied_seq };
        self.frame += 1;
        self.dirty = false;
    }

    fn presented(&mut self, frame: u64, at_ms: u64) {
        if frame >= self.frame {
            return; // No such commit (e.g. a staged frame without an image).
        }
        if let Some(h) = &mut self.hide
            && let HidePhase::Blanking { since } = h.phase
            && frame >= since
        {
            h.phase = HidePhase::Unmapping { frame, at_ms };
        }
        if let Some(r) = self.unhide_ack.take_if(|r| frame >= r.since) {
            self.out.push(HudToPlugin::CaptureHiddenAck {
                token: r.token, hidden: false, presented_at_ms: at_ms,
            });
        }
        if self.hide.is_none()
            && let Some(c) = &mut self.confirm
            && c.gate.shown_at_ms.is_none()
            && c.since_frame.is_some_and(|f| frame >= f)
        {
            c.gate.mark_shown(at_ms);
            c.first_shown_ms.get_or_insert(at_ms);
            self.out.push(HudToPlugin::ConfirmShown {
                review_id: c.gate.review_id.clone(),
                nonce: c.gate.nonce.clone(),
                shown_at_ms: at_ms,
            });
        }
    }

    // ----- time -----------------------------------------------------------

    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// Deadlines. Runs on every wakeup, drawn frame or not.
    pub fn poll(&mut self, now_ms: u64) {
        self.now_ms = now_ms.max(self.now_ms);
        self.t = self.now_ms as f64 / 1000.0;
        if let Some(h) = self.hide
            && self.now_ms >= h.until_ms
        {
            // Tell the plugin: anything it captures from here on has us in it.
            self.unhide(h.token);
        }
        // A sleeping output need not deliver callbacks. Stop retrying an
        // unproven restore; never synthesize a successful acknowledgement.
        self.unhide_ack.take_if(|r| self.now_ms >= r.present_by_ms);
        if let Some(c) = &self.confirm
            && ((c.gate.shown_at_ms.is_none() && self.now_ms >= c.present_by_ms)
                || c.first_shown_ms.is_some_and(|first| {
                    c.countdown_ms > 0 && self.now_ms >= first + u64::from(c.countdown_ms)
                }))
        {
            // Silence is not consent.
            self.decide(false, DecisionSource::Timeout, self.now_ms);
            self.dirty = true;
        }
    }

    /// Milliseconds until `poll` has something to do.
    pub fn next_deadline_ms(&self) -> Option<u64> {
        self.hide.map(|h| h.until_ms.saturating_sub(self.now_ms))
    }

    /// How long the next frame may wait after the last, in seconds.
    /// Infinite when nothing on screen would change.
    pub fn frame_interval(&self) -> f64 {
        if self.dirty {
            return 0.0;
        }
        if let Some(h) = &self.hide {
            // Keep committing hidden frames only until one has been presented.
            return match h.phase {
                HidePhase::Blanking { .. } => 0.0,
                _ => f64::INFINITY,
            };
        }
        if self.unhide_ack.is_some() {
            return 0.0;
        }
        let fresh = |born: f64, for_s: f64| self.t - born < for_s;
        let fading = |ends: Option<f64>| ends.is_some_and(|e| e < self.t + 0.05);
        let unsettled = self.confirm.as_ref().is_some_and(|c| c.gate.shown_at_ms.is_none());
        let lively = self.body.motion != Motion::Rest
            || self.body.vel.length_squared() > 1.0
            || unsettled
            || !(self.specks.is_empty() && self.trail.is_empty() && self.ripples.is_empty())
            || fresh(self.state_at, 0.8)
            || self.press.as_ref().is_some_and(|p| fresh(p.at, 0.3))
            || self.ink.iter().any(|i| fresh(i.born, 0.8) || fading(i.ends))
            || self.bubble.as_ref().is_some_and(|b| fresh(b.born, 0.5) || fading(b.ends));
        if lively {
            return 0.0;
        }
        let busy = self.confirm.is_some()
            || self.pointer.is_some()
            || !self.roster.is_empty()
            || !matches!(
                self.state,
                CompanionState::Idle | CompanionState::Paused | CompanionState::Done { .. }
            );
        if busy {
            1.0 / 60.0
        } else if self.nap && self.t - self.last_busy > NAP_AFTER + 1.5 {
            f64::INFINITY
        } else {
            1.0 / 30.0
        }
    }

    /// Advance the animation by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        let t = self.t;
        let keep = |ends: Option<f64>| ends.is_none_or(|e| t < e + 0.25);
        self.bubble.take_if(|b| !keep(b.ends));
        self.ink.retain(|i| keep(i.ends));
        self.ripples.retain(|r| t - r.1 < 0.75);
        self.trail.retain(|p| t - p.1 < 0.5);
        self.specks.retain(|s| t - s.born < 1.3);
        for s in &mut self.specks {
            s.vel.y += 620.0 * dt;
            s.vel *= (-1.3 * dt).exp();
            s.pos += s.vel * dt;
        }
        let quiet = matches!(self.state, CompanionState::Idle)
            && self.confirm.is_none()
            && self.bubble.is_none()
            && self.ink.is_empty()
            && self.roster.is_empty()
            && self.pointer.is_none()
            && self.body.motion == Motion::Rest
            && !self.always_stoppable;
        self.nap = quiet && t - self.last_busy > NAP_AFTER;

        let dt = dt.clamp(0.0, 0.25);
        let before = self.body.vel;
        self.move_body(dt);
        self.animate_face(dt, self.body.vel - before);
    }

    fn move_body(&mut self, dt: f32) {
        let was = self.body.pos;
        match self.body.motion {
            Motion::Rest => self.body.vel = Vec2::ZERO,
            Motion::Drag { grab } => {
                if let (Some(p), true) = (self.pointer, dt > 0.0) {
                    self.body.pos = self.fit(p + grab, self.screen);
                    let v = (self.body.pos - was) / dt;
                    let k = 1.0 - (-dt * 28.0).exp();
                    self.body.vel += (v - self.body.vel) * k;
                }
            }
            Motion::Fly { to, ripple } => {
                let steps = (dt / SUBSTEP).ceil().max(1.0);
                let h = dt / steps;
                let b = &mut self.body;
                for _ in 0..steps as u32 {
                    let a = (to - b.pos) * FLY_OMEGA * FLY_OMEGA
                        - b.vel * 2.0 * FLY_ZETA * FLY_OMEGA;
                    b.vel += a * h;
                    b.pos += b.vel * h;
                }
                let left = b.pos.distance(to);
                if ripple && left < 8.0 {
                    b.motion = Motion::Fly { to, ripple: false };
                    self.ripples.push((to, self.t));
                }
                if left < 0.6 && self.body.vel.length() < 12.0 {
                    self.body.pos = to;
                    self.body.vel = Vec2::ZERO;
                    self.body.motion = Motion::Rest;
                }
            }
            Motion::Toss => {
                let b = &mut self.body;
                b.vel *= (-2.4 * dt).exp();
                let free = b.pos + b.vel * dt;
                let pos = self.fit(free, self.screen);
                let b = &mut self.body;
                if pos.x != free.x {
                    b.vel.x *= -0.62;
                }
                if pos.y != free.y {
                    b.vel.y *= -0.62;
                }
                b.pos = pos;
                if b.vel.length() < 14.0 {
                    b.vel = Vec2::ZERO;
                    b.motion = Motion::Rest;
                    self.report_moved();
                }
            }
        }
        let far = self.trail.back().is_none_or(|(p, _)| p.distance(self.body.pos) > 15.0);
        if self.body.vel.length() > 260.0 && far {
            self.trail.push_back((self.body.pos, self.t));
        }
    }

    fn animate_face(&mut self, dt: f32, kick: Vec2) {
        let t = self.t;
        let gaze = self.gaze();
        let (r1, r2, r3) = (self.random(), self.random(), self.random());
        let nap = self.nap;
        let listening = matches!(self.state, CompanionState::Listening { .. });
        let error = matches!(self.state, CompanionState::Error { .. });
        let paused = matches!(self.state, CompanionState::Paused);
        let done = matches!(self.state, CompanionState::Done { .. }) && t - self.state_at < 6.0;
        let hovering = self.pointer.is_some();
        let b = &mut self.body;

        if t > b.next_glance {
            b.next_glance = t + 1.2 + f64::from(r1) * 3.0;
            b.gaze = Vec2::from_angle(r2 * std::f32::consts::TAU) * (0.25 + 0.6 * r3);
        }
        let gaze = gaze.unwrap_or(b.gaze);

        let steps = (dt / SUBSTEP).ceil().max(1.0);
        let h = dt / steps;
        for (i, p) in b.pupils.iter_mut().enumerate() {
            // Slightly mismatched springs: that is what makes them googly.
            let k = [150.0, 112.0][i];
            p.vel -= kick * 0.0052;
            for _ in 0..steps as u32 {
                p.vel += ((gaze - p.at) * k - p.vel * [9.0, 7.2][i]) * h;
                p.at += p.vel * h;
                if p.at.length() > 1.0 {
                    let n = p.at.normalize();
                    p.at = n;
                    let into = p.vel.dot(n);
                    if into > 0.0 {
                        p.vel -= n * into * 1.7;
                    }
                }
            }
        }

        let speed = b.vel.length();
        let spring = |x: &mut f32, v: &mut f32, to: f32, k: f32, c: f32| {
            for _ in 0..steps as u32 {
                *v += ((to - *x) * k - *v * c) * h;
                *x += *v * h;
            }
        };
        let lean = (b.vel.x * 0.00042).clamp(-0.6, 0.6);
        spring(&mut b.tilt, &mut b.tilt_v, lean, 260.0, 20.0);
        let glad = if done || listening || hovering { 1.0 } else { 0.35 };
        let wag = (t * if glad > 0.5 { 9.0 } else { 2.1 }).sin() as f32 * 0.16 * glad;
        let drag = (-b.vel.x * 0.0005).clamp(-0.9, 0.9) + (-b.vel.y * 0.0003).clamp(-0.6, 0.6);
        spring(&mut b.tail, &mut b.tail_v, drag + if nap { 0.0 } else { wag }, 130.0, 11.0);
        let ease = |x: &mut f32, to: f32, rate: f32| *x += (to - *x) * (1.0 - (-rate * dt).exp());
        ease(&mut b.stretch, (speed / 7000.0).min(0.24), 24.0);
        ease(&mut b.hover, if hovering { 1.0 } else { 0.0 }, 14.0);

        if t > b.blink_at + 0.16 {
            b.blink_at = t + 1.8 + f64::from(r3) * 3.4;
        }
        let rest = if nap { 1.0 } else if paused { 0.46 } else { 0.0 };
        let blinking = t > b.blink_at;
        ease(&mut b.lids, if blinking { 1.0 } else { rest }, if blinking { 45.0 } else { 22.0 });

        if t > b.twitch.1 + 0.18 {
            b.twitch = ((r1 * 2.0) as usize, t + 2.5 + f64::from(r2) * 5.0);
        }
        for i in 0..2 {
            let base = if error || nap { -0.75 } else if listening { 0.35 } else { 0.0 };
            let flick = if b.twitch.0 == i && t > b.twitch.1 && !nap { -0.4 } else { 0.0 };
            let swept = -(speed / 4200.0).min(0.7);
            ease(&mut b.ears[i], base + flick + swept, 20.0);
        }
    }

    /// Something worth looking at, in pupil units.
    fn gaze(&self) -> Option<Vec2> {
        let b = &self.body;
        let toward = |p: Vec2| (p - b.pos).normalize_or_zero() * 0.95;
        if let Some(p) = self.pointer.filter(|_| !matches!(b.motion, Motion::Drag { .. })) {
            return Some(((p - b.pos) / 34.0).clamp_length_max(0.95));
        }
        if let Motion::Fly { to, .. } = b.motion {
            return Some(toward(to));
        }
        if self.confirm.is_some() {
            return Some(Vec2::new(0.0, 0.9));
        }
        if let Some(ink) = self.ink.iter().rev().find(|i| self.t - i.born < 2.5) {
            return Some(toward(ink_center(&ink.shape)));
        }
        match self.state {
            CompanionState::Thinking => {
                Some(Vec2::new((self.t * 1.7).sin() as f32 * 0.7, -0.6))
            }
            CompanionState::Listening { .. } => Some(Vec2::new(0.0, -0.35)),
            CompanionState::Error { .. } => Some(Vec2::new(0.0, 0.7)),
            _ => None,
        }
    }

    // ----- reports ----------------------------------------------------------

    fn report(&self) -> HudReport {
        let min = self.body.pos - BODY;
        HudReport {
            state: self.state.clone(),
            mode: self.mode,
            companion: WireRect { x: min.x, y: min.y, w: BODY.x * 2.0, h: BODY.y * 2.0 },
            bubble: self
                .bubble
                .as_ref()
                .filter(|b| b.ends.is_none_or(|e| self.t < e))
                .map(|b| b.text.clone()),
            ink_ids: self
                .ink
                .iter()
                .filter(|i| i.ends.is_none_or(|e| self.t < e))
                .map(|i| i.id.clone())
                .collect(),
            confirm: self.confirm.as_ref().map(|c| {
                let visible_ms = self.visible_ms(c);
                ConfirmReport {
                    review_id: c.gate.review_id.clone(),
                    visible_ms,
                    settled: c.gate.shown_at_ms.is_some() && visible_ms >= c.gate.settle_ms,
                    approve_enabled: c.gate.approve_enabled,
                }
            }),
            capture_hidden: self.hidden(),
        }
    }

    /// How long the card has been on screen, unmoved.
    pub fn visible_ms(&self, c: &Confirm) -> u32 {
        c.gate.shown_at_ms.map_or(0, |s| self.now_ms.saturating_sub(s) as u32)
    }
}

impl Hit {
    fn contains(&self, p: Vec2) -> bool {
        let [x, y, w, h] = self.rect.map(|v| v as f32);
        p.x >= x && p.y >= y && p.x < x + w && p.y < y + h
    }

    fn on_screen(&self, origin: Vec2) -> HitRegion {
        let [x, y, w, h] = self.rect.map(|v| v as f32);
        HitRegion {
            kind: self.kind,
            rect: WireRect { x: x + origin.x, y: y + origin.y, w, h },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APPROVE: Vec2 = Vec2::new(105.0, 105.0);
    const DENY: Vec2 = Vec2::new(205.0, 105.0);

    fn hud() -> Hud {
        let mut h = Hud::new(10_000);
        h.screen = Rect::new(0.0, 0.0, 1512.0, 982.0);
        h.screen_name = "A".into();
        h.body.pos = Vec2::new(1300.0, 800.0);
        h
    }

    fn hits() -> Vec<Hit> {
        vec![
            Hit { kind: HitKind::Approve, rect: [100, 100, 20, 20] },
            Hit { kind: HitKind::Deny, rect: [200, 100, 20, 20] },
        ]
    }

    fn card(h: &mut Hud, id: &str, enabled: bool) {
        h.poll(20_000);
        h.apply(1, PluginToHud::ShowConfirm {
            review_id: id.into(),
            nonce: format!("n-{id}"),
            summary: "delete it".into(),
            countdown_ms: 5000,
            settle_ms: 0,
            approve_enabled: enabled,
        });
    }

    /// Draw and present one frame with the card at `x`.
    fn show(h: &mut Hud, x: f32, at_ms: u64) {
        h.poll(at_ms);
        h.confirm_laid_out(Rect::new(x, 90.0, x + 300.0, 200.0));
        let frame = h.frame;
        h.committed(hits(), Vec2::ZERO);
        h.event(Event::Presented { frame, at_ms });
    }

    fn click(h: &mut Hud, p: Vec2, down: u64, up: u64) -> Vec<HudToPlugin> {
        h.take_out();
        h.poll(down);
        h.event(Event::Down { x: p.x, y: p.y, at_ms: down, touch: false });
        h.poll(up);
        h.event(Event::Up { x: p.x, y: p.y });
        h.take_out()
    }

    fn rejected(out: &[HudToPlugin]) -> Option<ConfirmReject> {
        assert!(!out.iter().any(|m| matches!(m, HudToPlugin::ConfirmDecision { approved: true, .. })));
        out.iter().find_map(|m| match m {
            HudToPlugin::ConfirmRejected { reason, .. } => Some(*reason),
            _ => None,
        })
    }

    #[test]
    fn press_time_decides_not_release_time() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        assert_eq!(rejected(&click(&mut h, APPROVE, 20_499, 20_505)), Some(ConfirmReject::Settling));
        let ok = click(&mut h, APPROVE, 20_500, 20_510);
        assert!(matches!(ok[..], [HudToPlugin::ConfirmDecision { approved: true, elapsed_ms: 500, .. }]));
    }

    #[test]
    fn moving_hiding_or_replacing_the_card_restarts_the_settle() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        show(&mut h, 130.0, 20_600);
        assert_eq!(rejected(&click(&mut h, APPROVE, 20_700, 20_710)), Some(ConfirmReject::Settling));

        h.apply(2, PluginToHud::SetCaptureHidden { token: 1, hidden: true, lease_ms: 100 });
        assert_eq!(rejected(&click(&mut h, APPROVE, 21_400, 21_401)), Some(ConfirmReject::Settling));
        show(&mut h, 130.0, 21_500);
        assert_eq!(rejected(&click(&mut h, APPROVE, 21_900, 21_990)), Some(ConfirmReject::Settling));

        card(&mut h, "s", true);
        show(&mut h, 130.0, 22_500);
        assert_eq!(rejected(&click(&mut h, APPROVE, 22_900, 23_100)), Some(ConfirmReject::Settling));
    }

    #[test]
    fn a_card_swapped_under_a_held_button_is_not_approved() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        h.poll(20_600);
        h.take_out();
        h.event(Event::Down { x: APPROVE.x, y: APPROVE.y, at_ms: 20_600, touch: false });
        card(&mut h, "s", true);
        h.event(Event::Up { x: APPROVE.x, y: APPROVE.y });
        assert_eq!(rejected(&h.take_out()), Some(ConfirmReject::UnknownReview));
        assert!(h.confirm.is_some());
    }

    #[test]
    fn disabled_or_unreadable_cards_can_only_be_denied() {
        let mut h = hud();
        card(&mut h, "r", false);
        show(&mut h, 90.0, 20_000);
        let out = click(&mut h, APPROVE, 21_000, 21_010);
        assert_eq!(rejected(&out), Some(ConfirmReject::ApproveDisabled));
        let out = click(&mut h, DENY, 21_020, 21_030);
        assert!(matches!(out[..], [HudToPlugin::ConfirmDecision { approved: false, .. }]));

        h.apply(3, PluginToHud::ShowConfirm {
            review_id: "long".into(),
            nonce: "n".into(),
            summary: "x".repeat(MAX_SUMMARY + 1),
            countdown_ms: 0,
            settle_ms: 500,
            approve_enabled: true,
        });
        show(&mut h, 90.0, 22_000);
        let out = click(&mut h, APPROVE, 23_000, 23_010);
        assert_eq!(rejected(&out), Some(ConfirmReject::ApproveDisabled));
    }

    #[test]
    fn deny_is_immediate_and_silence_denies() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        let out = click(&mut h, DENY, 20_001, 20_002);
        assert!(matches!(out[..], [HudToPlugin::ConfirmDecision { approved: false, .. }]));

        card(&mut h, "s", true);
        show(&mut h, 90.0, 21_000);
        h.take_out();
        h.poll(26_000);
        assert!(matches!(
            h.take_out()[..],
            [HudToPlugin::ConfirmDecision { approved: false, source: DecisionSource::Timeout, .. }]
        ));
    }

    #[test]
    fn hide_is_acked_by_presentation_and_expires_by_itself() {
        let mut h = hud();
        let stale = h.frame;
        h.committed(hits(), Vec2::ZERO);
        h.apply(5, PluginToHud::SetCaptureHidden { token: 9, hidden: true, lease_ms: 60_000 });
        assert!(matches!(h.take_out()[..], [HudToPlugin::ProtocolError { .. }]));
        // A frame drawn before the request proves nothing.
        h.event(Event::Presented { frame: stale, at_ms: 10_001 });
        assert!(h.take_out().is_empty());
        let frame = h.frame;
        h.committed(Vec::new(), Vec2::ZERO);
        assert_eq!(h.frame_interval(), 0.0);
        h.event(Event::Presented { frame, at_ms: 10_010 });
        assert_eq!(h.unmapping(), Some(frame));
        h.surface_lost();
        h.event(Event::Unmapped { frame: stale });
        assert!(h.take_out().is_empty());
        h.event(Event::Unmapped { frame });
        assert!(h.stay_unmapped());
        assert!(matches!(
            h.take_out()[..],
            [HudToPlugin::CaptureHiddenAck { token: 9, hidden: true, presented_at_ms: 10_010 }]
        ));
        h.poll(10_999);
        assert!(h.hidden());
        h.poll(11_000);
        assert!(!h.hidden());
        let frame = h.frame;
        h.committed(hits(), Vec2::ZERO);
        h.event(Event::Presented { frame, at_ms: 11_010 });
        assert!(matches!(
            h.take_out()[..],
            [HudToPlugin::CaptureHiddenAck { token: 9, hidden: false, .. }]
        ));
    }

    #[test]
    fn surface_replacement_on_same_output_needs_fresh_evidence() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        h.take_out();
        h.event(Event::Down { x: APPROVE.x, y: APPROVE.y, at_ms: 20_600, touch: true });
        let stale = h.frame;
        h.committed(hits(), Vec2::ZERO);
        h.surface_lost();
        h.confirm_laid_out(Rect::new(90.0, 90.0, 390.0, 200.0));
        h.event(Event::Presented { frame: stale, at_ms: 20_700 });
        assert!(h.take_out().is_empty());
        assert!(h.press.is_none() && h.committed.hits.is_empty());
        show(&mut h, 90.0, 20_800);
        assert!(matches!(h.take_out()[..], [HudToPlugin::ConfirmShown { shown_at_ms: 20_800, .. }]));
        assert_eq!(rejected(&click(&mut h, APPROVE, 21_299, 21_310)), Some(ConfirmReject::Settling));
    }

    #[test]
    fn occlusion_times_out_without_fabricating_presentation() {
        let mut h = hud();
        card(&mut h, "r", true);
        h.apply(2, PluginToHud::SetCaptureHidden { token: 2, hidden: true, lease_ms: 300 });
        let blank = h.frame;
        h.committed(vec![], Vec2::ZERO);
        h.poll(20_300);
        assert!(!h.hidden());
        h.event(Event::Presented { frame: blank, at_ms: 20_301 });
        h.event(Event::Unmapped { frame: blank });
        h.poll(20_300 + PRESENT_TIMEOUT_MS);
        assert!(h.unhide_ack.is_none());
        assert!(matches!(h.take_out()[..], [HudToPlugin::ConfirmDecision {
            approved: false, source: DecisionSource::Timeout, ..
        }]));
    }

    #[test]
    fn explicit_restore_supersedes_pending_unmap_and_restarts_settle() {
        let mut h = hud();
        card(&mut h, "r", true);
        show(&mut h, 90.0, 20_000);
        h.take_out();
        h.poll(20_600);
        h.apply(2, PluginToHud::SetCaptureHidden { token: 2, hidden: true, lease_ms: 300 });
        let frame = h.frame;
        h.committed(vec![], Vec2::ZERO);
        h.apply(3, PluginToHud::QueryHitRegions { req: 1 });
        assert!(matches!(&h.take_out()[..], [HudToPlugin::HitRegions { regions, .. }] if regions.is_empty()));
        h.event(Event::Presented { frame, at_ms: 20_610 });
        h.apply(4, PluginToHud::SetCaptureHidden { token: 3, hidden: false, lease_ms: 0 });
        h.event(Event::Unmapped { frame });
        assert!(h.take_out().is_empty());
        show(&mut h, 90.0, 20_660);
        assert!(matches!(h.take_out()[..], [
            HudToPlugin::CaptureHiddenAck { token: 3, hidden: false, .. },
            HudToPlugin::ConfirmShown { shown_at_ms: 20_660, .. },
        ]));
        assert_eq!(rejected(&click(&mut h, APPROVE, 21_159, 21_170)), Some(ConfirmReject::Settling));
    }

    #[test]
    fn a_long_flight_is_clickable_within_350_ms_and_lands_exactly() {
        let mut h = hud();
        let to = Vec2::new(300.0, 200.0);
        h.apply(1, PluginToHud::MoveTo { x: to.x, y: to.y, monitor: None, ripple: true });
        for _ in 0..21 {
            h.step(1.0 / 60.0);
        }
        assert!(h.body.pos.distance(to) < 12.0, "{:?}", h.body.pos);
        for _ in 0..60 {
            h.step(1.0 / 60.0);
        }
        assert_eq!((h.body.pos, h.body.motion), (to, Motion::Rest));
    }

    #[test]
    fn a_tossed_companion_stays_on_screen_and_reports_where_it_rests() {
        let mut h = hud();
        h.committed(vec![Hit { kind: HitKind::Companion, rect: [1264, 760, 72, 80] }], Vec2::ZERO);
        h.event(Event::Down { x: 1300.0, y: 800.0, at_ms: 10_000, touch: false });
        for i in 1..=6 {
            h.event(Event::Motion { x: 1300.0 + 30.0 * i as f32, y: 800.0 });
            h.step(1.0 / 60.0);
        }
        h.event(Event::Up { x: 1480.0, y: 800.0 });
        assert_eq!(h.body.motion, Motion::Toss);
        for _ in 0..400 {
            h.step(1.0 / 60.0);
            assert!(h.screen.contains(h.body.pos));
        }
        assert_eq!(h.body.motion, Motion::Rest);
        let last = h.take_out().pop();
        assert!(matches!(last, Some(HudToPlugin::CompanionMoved { x, .. }) if x == h.body.pos.x));
    }

    #[test]
    fn spoofing_characters_are_removed() {
        assert_eq!(clean("rm\u{202e}fr-\u{200b} x\ty\nz"), "rmfr- x y\nz");
    }
}

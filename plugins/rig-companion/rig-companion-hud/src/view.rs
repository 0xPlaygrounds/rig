//! The picture as a value: `scene` maps the model (and measured text) to a
//! flat, back-to-front list of primitives plus the regions that take clicks.
//!
//! Pixels and hit boxes come out of the same expression, so what is clickable
//! cannot drift from what is drawn. Everything is in surface-local logical
//! pixels, y down.

use bevy::prelude::{Rect, Vec2};
use rig_companion_proto::hud::{CompanionState, HitKind, Mode, PipState, Rgba, Shape, Speaker};

use crate::model::{Body, Confirm, Hud, Ink, MIC_BASE};
use crate::wl::IRect;

/// Primitive kinds; keep in step with `hud.wesl`.
mod kind {
    pub const BOX: f32 = 0.0;
    pub const RING: f32 = 1.0;
    pub const FOX: f32 = 2.0;
    pub const ARROW: f32 = 3.0;
    pub const LOOP: f32 = 4.0;
    pub const FRAME: f32 = 5.0;
    pub const MARKER: f32 = 6.0;
    pub const BUBBLE: f32 = 7.0;
    pub const ICON: f32 = 8.0;
    pub const GLOW: f32 = 9.0;
}

mod icon {
    pub const STOP: f32 = 1.0;
    pub const PAUSE: f32 = 2.0;
    pub const PLAY: f32 = 3.0;
    pub const CHECK: f32 = 4.0;
    pub const CROSS: f32 = 5.0;
    pub const BANG: f32 = 6.0;
    pub const SPIN: f32 = 7.0;
    pub const LOCK: f32 = 8.0;
}

/// One signed-distance shape. Colours are straight-alpha sRGB; the shader
/// composites within a shape in that space, like every other desktop toolkit.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Prim {
    pub center: [f32; 2],
    pub half: [f32; 2],
    /// How far outside `half` anything may be painted.
    pad: f32,
    rot: f32,
    radius: f32,
    kind: f32,
    fill_a: [f32; 4],
    fill_b: [f32; 4],
    stroke: [f32; 4],
    stroke_w: f32,
    shadow: f32,
    pub opacity: f32,
    time: f32,
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
    /// min.x, min.y, max.x, max.y.
    clip: [f32; 4],
}

const NO_CLIP: [f32; 4] = [-1e6, -1e6, 1e6, 1e6];
const NONE: [f32; 4] = [0.0; 4];

impl Prim {
    fn new(kind: f32, center: Vec2, half: Vec2) -> Self {
        Self {
            center: center.into(),
            half: half.into(),
            pad: 2.0,
            rot: 0.0,
            radius: 0.0,
            kind,
            fill_a: NONE,
            fill_b: NONE,
            stroke: NONE,
            stroke_w: 0.0,
            shadow: 0.0,
            opacity: 1.0,
            time: 0.0,
            p1: NONE,
            p2: NONE,
            p3: NONE,
            clip: NO_CLIP,
        }
    }

    fn bounds(&self) -> Rect {
        let half = Vec2::from(self.half) + Vec2::splat(self.pad);
        let half = if self.rot == 0.0 { half } else { Vec2::splat(half.length()) };
        Rect::from_center_half_size(self.center.into(), half)
    }

    fn rounded(r: Rect, radius: f32, fill: [f32; 4]) -> Self {
        Self { radius, fill_a: fill, fill_b: fill, ..Self::new(kind::BOX, r.center(), r.half_size()) }
    }

    fn icon(id: f32, center: Vec2, size: f32, color: [f32; 4], time: f32) -> Self {
        Self {
            fill_a: color,
            p1: [id, 0.0, 0.0, 0.0],
            time,
            ..Self::new(kind::ICON, center, Vec2::splat(size))
        }
    }

    fn ring(center: Vec2, radius: f32, width: f32, color: [f32; 4]) -> Self {
        Self {
            stroke: color,
            stroke_w: width,
            p1: [0.0, 1.0, 0.0, 0.0],
            pad: width + 2.0,
            ..Self::new(kind::RING, center, Vec2::splat(radius))
        }
    }

    fn glow(center: Vec2, radius: f32, color: [f32; 4], halo: f32) -> Self {
        Self {
            fill_a: color,
            shadow: halo,
            pad: halo + 2.0,
            ..Self::new(kind::GLOW, center, Vec2::splat(radius))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TextKey {
    Label,
    Mode,
    Bubble,
    Title,
    Summary,
    Hint,
    Count,
    Deny,
    Approve,
    Ink(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextSpec {
    pub key: TextKey,
    pub text: String,
    pub px: f32,
    pub weight: u16,
    pub color: [f32; 3],
    pub max_w: Option<f32>,
}

/// A clickable box, in whole logical pixels: exactly what goes into the
/// `wl_region` and exactly what `HitRegions` reports.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub kind: HitKind,
    pub rect: IRect,
}

#[derive(Default)]
pub struct Scene {
    pub prims: Vec<(f32, Prim)>,
    /// Key, top-left corner, depth, opacity.
    pub texts: Vec<(TextKey, Vec2, f32, f32)>,
    pub hits: Vec<Hit>,
    pub confirm: Option<Rect>,
    z: f32,
}

impl Scene {
    /// Everything painted lies in here. Words always sit on a panel.
    pub fn bounds(&self) -> Option<Rect> {
        self.prims.iter().map(|(_, p)| p.bounds()).reduce(|a, b| a.union(b))
    }

    fn prim(&mut self, p: Prim) {
        self.z += 1.0 / 64.0;
        self.prims.push((self.z, p));
    }

    fn text(&mut self, key: TextKey, at: Vec2, alpha: f32) {
        self.z += 1.0 / 64.0;
        self.texts.push((key, at, self.z, alpha));
    }

    fn hit(&mut self, kind: HitKind, r: Rect) {
        let min = r.min.floor().as_ivec2();
        let max = r.max.ceil().as_ivec2();
        self.hits.push(Hit { kind, rect: [min.x, min.y, max.x - min.x, max.y - min.y] });
    }
}

const fn hex(c: u32) -> [f32; 4] {
    [
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
        1.0,
    ]
}

fn fade(c: [f32; 4], a: f32) -> [f32; 4] {
    [c[0], c[1], c[2], c[3] * a]
}

fn mix(a: [f32; 4], b: [f32; 4], k: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k)
}

const EMBER: [f32; 4] = hex(0xFF7A3D);
const EMBER_HI: [f32; 4] = hex(0xFFA45F);
const EMBER_LO: [f32; 4] = hex(0xE9521F);
const SKY: [f32; 4] = hex(0x7EAFFF);
const TEAL: [f32; 4] = hex(0x3FD6C6);
const AMBER: [f32; 4] = hex(0xFFBB2E);
const ROSE: [f32; 4] = hex(0xFF4F6E);
const LEAF: [f32; 4] = hex(0x38C98B);
const SLATE: [f32; 4] = hex(0x8C93A3);
const WHITE: [f32; 4] = hex(0xFFFFFF);
const GLASS: [f32; 4] = [0.106, 0.114, 0.145, 0.95];
const GLASS_LO: [f32; 4] = [0.078, 0.084, 0.110, 0.95];
const INK: [f32; 3] = [0.953, 0.957, 0.969];
const INK_2: [f32; 3] = [0.68, 0.70, 0.75];
const CONFETTI: [[f32; 4]; 6] = [EMBER, SKY, AMBER, LEAF, ROSE, WHITE];

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Ease that overshoots a little before it settles.
fn pop(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0) - 1.0;
    (1.0 + 2.4 * x * x * x + 1.4 * x * x).max(0.0)
}

fn ellipsis(s: &str, max: usize) -> String {
    let line = s.replace('\n', " ");
    if line.chars().count() <= max {
        line
    } else {
        line.chars().take(max - 1).collect::<String>().trim_end().to_owned() + "…"
    }
}

fn accent(state: &CompanionState) -> [f32; 4] {
    match state {
        CompanionState::Idle => EMBER,
        CompanionState::Listening { .. } => TEAL,
        CompanionState::Thinking => SKY,
        CompanionState::Working { .. } => EMBER_HI,
        CompanionState::WaitingConfirm | CompanionState::Paused => AMBER,
        CompanionState::Error { .. } => ROSE,
        CompanionState::Done { .. } => LEAF,
    }
}

fn label(h: &Hud) -> Option<String> {
    let text = match &h.state {
        CompanionState::Idle if h.confirm.is_some() => "Waiting for you".into(),
        CompanionState::Idle => stoppable(h).then(|| "Ready".to_owned())?,
        CompanionState::Listening { .. } => "Listening".into(),
        CompanionState::Thinking => "Thinking".into(),
        CompanionState::Working { label, .. } if label.trim().is_empty() => "Working".into(),
        CompanionState::Working { label, .. } => ellipsis(label, 36),
        CompanionState::WaitingConfirm => "Waiting for you".into(),
        CompanionState::Paused => "Paused".into(),
        CompanionState::Error { msg } if msg.trim().is_empty() => "Something went wrong".into(),
        CompanionState::Error { msg } => ellipsis(msg, 42),
        CompanionState::Done { summary } if summary.trim().is_empty() => "Done".into(),
        CompanionState::Done { summary } => ellipsis(summary, 42),
    };
    Some(text)
}

/// Whether there is anything a Stop could stop.
fn stoppable(h: &Hud) -> bool {
    h.always_stoppable
        || h.mode == Mode::Drive
        || h.confirm.is_some()
        || !matches!(h.state, CompanionState::Idle | CompanionState::Done { .. })
}

const CARD_W: f32 = 348.0;
const BUBBLE_W: f32 = 270.0;

/// Every string on screen, to be measured before `scene` runs.
pub fn texts(h: &Hud) -> Vec<TextSpec> {
    let mut out = Vec::new();
    let mut add = |key, text: String, px, weight, color, max_w| {
        out.push(TextSpec { key, text, px, weight, color, max_w });
    };
    if let Some(text) = label(h) {
        add(TextKey::Label, text, 13.0, 600, INK, None);
        let mode = match h.mode {
            Mode::Guide => None,
            Mode::Background => Some(("BACKGROUND", SKY)),
            Mode::Drive => Some(("DRIVE", ROSE)),
        };
        if let Some((name, c)) = mode {
            add(TextKey::Mode, name.into(), 9.5, 800, [c[0], c[1], c[2]], None);
        }
    }
    if h.confirm.is_none() && let Some(b) = &h.bubble {
        let mut text: String = b.text.chars().take(700).collect();
        if b.partial || b.text.chars().count() > 700 {
            text.push('…');
        }
        let color = if b.speaker == Speaker::User { [0.74, 0.85, 1.0] } else { INK };
        add(TextKey::Bubble, text, 14.0, 500, color, Some(BUBBLE_W));
    }
    if let Some(c) = &h.confirm {
        let w = Some(CARD_W - 28.0 - 52.0);
        add(TextKey::Title, "Allow this?".into(), 15.0, 700, INK, w);
        add(TextKey::Summary, c.summary.clone(), 13.0, 450, INK_2, w);
        if !c.gate.approve_enabled {
            add(TextKey::Hint, "Review and approve in the Rig terminal".into(), 11.5, 600, [
                AMBER[0], AMBER[1], AMBER[2],
            ], w);
        }
        if c.countdown_ms > 0 {
            add(TextKey::Count, seconds_left(h, c).ceil().to_string(), 13.0, 700, INK, None);
        }
        add(TextKey::Deny, "Deny".into(), 13.5, 650, INK, None);
        let on = if c.gate.approve_enabled { [0.03, 0.10, 0.07] } else { [0.55, 0.57, 0.62] };
        add(TextKey::Approve, "Approve".into(), 13.5, 700, on, None);
    }
    for ink in &h.ink {
        if let Shape::Label { text, .. } = &ink.shape {
            let text = ellipsis(&crate::model::clean(text), 120);
            add(TextKey::Ink(ink.id.clone()), text, 13.5, 650, [1.0; 3], Some(280.0));
        }
    }
    out
}

fn seconds_left(h: &Hud, c: &Confirm) -> f32 {
    let total = c.countdown_ms as f32 / 1000.0;
    let gone = c.first_shown_ms.map_or(0, |s| h.now_ms().saturating_sub(s));
    (total - gone as f32 / 1000.0).max(0.0)
}

pub fn scene(h: &Hud, size: impl Fn(&TextKey) -> Vec2) -> Scene {
    let mut s = Scene::default();
    let at = h.body.pos - h.screen.min;
    let area = h.screen.size();

    if h.hidden() {
        return s;
    }
    let pill = Pill::new(h, at, area, &size);

    for pass in [true, false] {
        for ink in &h.ink {
            if matches!(ink.shape, Shape::Highlight { .. }) == pass {
                draw_ink(&mut s, h, ink, &size);
            }
        }
    }
    draw_motion(&mut s, h);
    draw_companion(&mut s, h, at);
    // The first region listed is the widest band of the body, then its ears
    // and chin, so the corners around the silhouette stay click-through.
    let band = |x: f32, y0: f32, y1: f32| {
        Rect::from_corners(at + Vec2::new(-x, y0), at + Vec2::new(x, y1))
    };
    s.hit(HitKind::Companion, band(36.0, -24.0, 24.0));
    s.hit(HitKind::Companion, band(30.0, -46.0, -24.0));
    s.hit(HitKind::Companion, band(22.0, 24.0, 40.0));

    let mut backdrops = Vec::new();
    if let Some(p) = &pill {
        p.draw(&mut s, h);
        backdrops.push(p.rect);
    }
    let pill_rect = pill.as_ref().map(|p| p.rect);
    // Consent gets the last layer and exclusive use of the speech space.
    if h.confirm.is_none() {
        draw_bubble(&mut s, h, at, area, pill_rect, &size);
    }
    if let Some(c) = &h.confirm {
        let r = draw_card(&mut s, h, c, at, area, pill_rect, &size);
        backdrops.push(r);
        s.confirm = Some(r);
    }
    // Around its buttons, a panel is one more handle to the companion: a near
    // miss on Approve must not fall through to the app underneath.
    for r in backdrops {
        s.hit(HitKind::Companion, r);
    }
    s
}

fn draw_motion(s: &mut Scene, h: &Hud) {
    let min = h.screen.min;
    let n = h.trail.len();
    for (i, (p, born)) in h.trail.iter().enumerate() {
        let age = ((h.t - born) / 0.5) as f32;
        let k = (1.0 - age).max(0.0);
        let near = (i + 1) as f32 / n as f32;
        let c = mix(AMBER, EMBER, near);
        s.prim(Prim::glow(*p - min, 1.2 + 4.6 * k, fade(c, 0.75 * k), 7.0 * k));
    }
    for (p, born) in &h.ripples {
        for lag in [0.0, 0.16] {
            let k = ((h.t - born - lag) / 0.55) as f32;
            if (0.0..1.0).contains(&k) {
                let e = 1.0 - (1.0 - k).powi(3);
                let ring = Prim::ring(*p - min, 14.0 + 62.0 * e, 3.4 * (1.0 - k) + 0.6, fade(
                    EMBER_HI,
                    0.85 * (1.0 - k),
                ));
                s.prim(ring);
            }
        }
    }
    for sp in &h.specks {
        let age = (h.t - sp.born) as f32;
        let k = (1.25 - age).clamp(0.0, 0.4) / 0.4;
        let mut p = Prim::rounded(
            Rect::from_center_half_size(sp.pos - min, Vec2::new(4.2, 2.6)),
            1.2,
            fade(CONFETTI[sp.hue % CONFETTI.len()], k),
        );
        p.rot = sp.spin * age + sp.hue as f32;
        // Tumbling: the thin axis turns through zero.
        p.half[1] *= (age * 9.0 + sp.hue as f32).cos().abs().max(0.2);
        s.prim(p);
    }
}

fn draw_companion(s: &mut Scene, h: &Hud, at: Vec2) {
    let t = (h.t % 3600.0) as f32;
    let since = (h.t - h.state_at) as f32;
    let resting = h.body.motion == crate::model::Motion::Rest;
    let breath = if resting { (t * std::f32::consts::TAU / 3.6).sin() } else { 0.0 };
    let mut c = at + Vec2::new(0.0, -1.6 * breath);
    if matches!(h.state, CompanionState::Error { .. }) {
        c.x += (since * 46.0).sin() * 9.0 * (-since * 5.5).exp();
    }
    let glow = accent(&h.state);

    if let CompanionState::Listening { mic_level } = h.state {
        // Without a meter, breathe instead of pretending to hear something.
        let idle = MIC_BASE + 0.10 * (0.5 + 0.5 * (t * 3.4).sin());
        let level = mic_level.map_or(idle, |v| if v.is_finite() { v.clamp(0.0, 1.0) } else { idle });
        for (i, (gain, alpha)) in [(16.0, 0.62), (32.0, 0.34), (50.0, 0.16)].into_iter().enumerate() {
            let wobble = 1.8 * (t * 5.0 - i as f32 * 1.1).sin();
            let r = 45.0 + i as f32 * 7.0 + gain * level + wobble;
            s.prim(Prim::ring(at, r, 2.6 - 0.6 * i as f32, fade(TEAL, alpha)));
        }
    }
    if let CompanionState::Done { .. } = h.state
        && since < 0.8
    {
        let k = since / 0.8;
        let e = 1.0 - (1.0 - k).powi(3);
        s.prim(Prim::ring(at, 26.0 + 60.0 * e, 5.0 * (1.0 - k) + 0.5, fade(LEAF, 0.8 * (1.0 - k))));
    }

    let pips = pips(h, at, t);
    for (_, p) in pips.iter().filter(|(front, _)| !front) {
        s.prim(*p);
    }
    s.prim(fox(h, c, glow, breath, t, since));
    for (_, p) in pips.iter().filter(|(front, _)| *front) {
        s.prim(*p);
    }

    let badge = match h.state {
        CompanionState::Working { .. } => Some((icon::SPIN, EMBER_LO)),
        CompanionState::WaitingConfirm => Some((icon::BANG, hex(0xD48A00))),
        CompanionState::Paused => Some((icon::PAUSE, hex(0xD48A00))),
        CompanionState::Error { .. } => Some((icon::BANG, hex(0xD92D50))),
        CompanionState::Done { .. } => Some((icon::CHECK, hex(0x1FA971))),
        _ => None,
    };
    if let Some((id, color)) = badge {
        let k = pop(since / 0.32);
        let p = c + Vec2::new(-25.0, 25.0);
        let disc = Rect::from_center_half_size(p, Vec2::splat(10.5 * k));
        s.prim(Prim {
            stroke: WHITE,
            stroke_w: 2.0,
            shadow: 5.0,
            pad: 14.0,
            ..Prim::rounded(disc, 10.5 * k, color)
        });
        s.prim(Prim::icon(id, p, 6.0 * k, WHITE, t));
    }
}

fn fox(h: &Hud, c: Vec2, glow: [f32; 4], breath: f32, t: f32, since: f32) -> Prim {
    let b: &Body = &h.body;
    let (hi, lo) = match h.state {
        CompanionState::Paused => {
            (mix(EMBER_HI, SLATE, 0.45), mix(EMBER_LO, SLATE, 0.45))
        }
        CompanionState::Error { .. } => (hex(0xFF8A70), hex(0xE0393F)),
        _ => (EMBER_HI, EMBER_LO),
    };
    let mood = match h.state {
        CompanionState::Done { .. } if since < 6.0 => 1.0,
        CompanionState::Error { .. } => 2.0,
        _ => 0.0,
    };
    let shimmer = if matches!(h.state, CompanionState::Thinking) {
        (since / 1.15).fract()
    } else {
        -1.0
    };
    let lift = if matches!(h.state, CompanionState::Done { .. }) {
        1.0 + 0.10 * (since * 11.0).sin() * (-since * 2.6).exp()
    } else {
        1.0
    };
    let scale = 31.0 * (1.0 + 0.026 * breath + 0.05 * b.hover) * lift;
    let [l, r] = b.pupils.map(|p| p.at);
    Prim {
        pad: 42.0,
        rot: b.tilt,
        fill_a: hi,
        fill_b: lo,
        stroke: glow,
        shadow: if matches!(h.state, CompanionState::Idle) { 0.42 } else { 0.75 },
        time: t,
        p1: [l.x, l.y, r.x, r.y],
        p2: [b.tail, b.lids, mood, shimmer],
        p3: [b.ears[0], b.ears[1], b.stretch, b.vel.y.atan2(b.vel.x)],
        ..Prim::new(kind::FOX, c, Vec2::splat(scale))
    }
}

/// Other agents, orbiting on a tilted ring: `true` passes in front, low enough
/// to cross the chin and never the face.
fn pips(h: &Hud, at: Vec2, t: f32) -> Vec<(bool, Prim)> {
    let n = h.roster.len().min(12);
    let mut out = Vec::with_capacity(n * 2);
    for (i, a) in h.roster.iter().take(n).enumerate() {
        let phase = t * 0.55 + i as f32 / n as f32 * std::f32::consts::TAU;
        let (sin, cos) = phase.sin_cos();
        let p = at + Vec2::from_angle(-0.2).rotate(Vec2::new(cos * 60.0, sin * 14.0)) + Vec2::new(0.0, 25.0);
        let front = sin > 0.0;
        let depth = 0.82 + 0.18 * sin;
        let beat = 0.5 + 0.5 * (t * 6.0 + i as f32).sin();
        let (color, pulse) = match a.state {
            PipState::Idle => (SLATE, 0.0),
            PipState::Working => (EMBER_HI, 0.5 + 0.5 * beat),
            PipState::Waiting => (AMBER, beat),
            PipState::Error => (ROSE, 1.0),
            PipState::Done => (LEAF, 0.4),
        };
        let r = (if a.active { 6.4 } else { 4.6 }) * depth;
        let dim = if front { 1.0 } else { 0.8 };
        out.push((front, Prim::glow(p, r, fade(color, dim), 4.0 + 6.0 * pulse)));
        if a.active {
            out.push((front, Prim::ring(p, r + 2.8, 1.5, fade(WHITE, 0.95 * dim))));
        }
    }
    out
}

struct Pill {
    rect: Rect,
    label_at: Vec2,
    label: Vec2,
    chip: Option<Rect>,
    pause: Option<Rect>,
    stop: Option<Rect>,
    alpha: f32,
}

impl Pill {
    fn new(h: &Hud, at: Vec2, area: Vec2, size: &impl Fn(&TextKey) -> Vec2) -> Option<Self> {
        label(h)?;
        let text = size(&TextKey::Label);
        let height = 34.0;
        let buttons = stoppable(h);
        let chip_w = if h.mode == Mode::Guide { 0.0 } else { size(&TextKey::Mode).x + 14.0 };
        let mut w = 13.0 + 8.0 + 8.0 + text.x + 13.0;
        w += if chip_w > 0.0 { chip_w + 6.0 } else { 0.0 };
        w += if buttons { 62.0 - 6.0 } else { 0.0 };
        let below = at.y + 48.0;
        let top = if below + height + 6.0 <= area.y { below } else { at.y - 58.0 - height };
        let left = (at.x - w / 2.0).clamp(8.0, (area.x - w - 8.0).max(8.0));
        let min = Vec2::new(left, top).round();
        let rect = Rect::from_corners(min, min + Vec2::new(w.ceil(), height));
        let label_at = min + Vec2::new(29.0, (height - text.y) / 2.0);
        let chip = (chip_w > 0.0).then(|| {
            let x = label_at.x + text.x + 9.0;
            Rect::new(x, min.y + 9.0, x + chip_w, min.y + height - 9.0)
        });
        // Buttons tile their end of the pill edge to edge: no dead gap where
        // a hurried click could land.
        let cell = |right: f32, w: f32| {
            Rect::new(rect.max.x - right - w, rect.min.y, rect.max.x - right, rect.max.y)
        };
        Some(Self {
            rect,
            label_at,
            label: text,
            chip,
            pause: buttons.then(|| cell(33.0, 30.0)),
            stop: buttons.then(|| cell(0.0, 33.0)),
            alpha: smooth((h.t - h.state_at) as f32 / 0.18).max(0.35),
        })
    }

    fn draw(&self, s: &mut Scene, h: &Hud) {
        let t = (h.t % 3600.0) as f32;
        let glow = accent(&h.state);
        let edge = match h.mode {
            Mode::Drive => fade(ROSE, 0.85),
            _ => fade(WHITE, 0.13),
        };
        s.prim(Prim {
            fill_b: GLASS_LO,
            stroke: edge,
            stroke_w: 1.0,
            shadow: 12.0,
            pad: 26.0,
            ..Prim::rounded(self.rect, 17.0, GLASS)
        });
        if matches!(h.state, CompanionState::Thinking) {
            // The same light that sweeps the companion crosses its words.
            let k = ((h.t - h.state_at) as f32 / 1.15).fract();
            let x = self.label_at.x + (self.label.x + 60.0) * k - 30.0;
            let mut band = Prim::glow(
                Vec2::new(x, self.rect.center().y),
                2.0,
                fade(SKY, 0.35 * (k * std::f32::consts::PI).sin()),
                24.0,
            );
            band.clip = [self.rect.min.x + 6.0, self.rect.min.y + 1.0, self.rect.max.x - 6.0, self.rect.max.y - 1.0];
            s.prim(band);
        }
        let dot = Vec2::new(self.rect.min.x + 17.0, self.rect.center().y);
        let beat = match h.state {
            CompanionState::Idle | CompanionState::Done { .. } | CompanionState::Paused => 0.3,
            _ => 0.5 + 0.5 * (t * 5.2).sin(),
        };
        s.prim(Prim::glow(dot, 3.8, glow, 3.0 + 6.0 * beat));
        s.text(TextKey::Label, self.label_at, self.alpha);
        if let Some(r) = self.chip {
            let c = if h.mode == Mode::Drive { ROSE } else { SKY };
            s.prim(Prim::rounded(r, r.half_size().y, fade(c, 0.18)));
            s.text(TextKey::Mode, r.min + Vec2::new(7.0, (r.height() - 11.5) / 2.0), 1.0);
        }
        let heat = |k: HitKind| {
            let hot = if h.hovered() == Some(k) { 1.0 } else { 0.0 };
            let down = h.press.as_ref().is_some_and(|p| p.kind == k);
            (hot, if down { 0.88 } else { 1.0 })
        };
        if let Some(r) = self.pause {
            let (hot, k) = heat(HitKind::Pause);
            let c = r.center();
            let disc = Rect::from_center_half_size(c, Vec2::splat(12.0 * k));
            s.prim(Prim::rounded(disc, 12.0, fade(WHITE, 0.10 + 0.14 * hot)));
            let paused = matches!(h.state, CompanionState::Paused);
            let id = if paused { icon::PLAY } else { icon::PAUSE };
            s.prim(Prim::icon(id, c, 5.6 * k, WHITE, 0.0));
            s.hit(HitKind::Pause, r);
        }
        if let Some(r) = self.stop {
            let (hot, k) = heat(HitKind::Stop);
            let c = r.center() - Vec2::new(2.0, 0.0);
            let disc = Rect::from_center_half_size(c, Vec2::splat(12.5 * k));
            s.prim(Prim {
                shadow: 5.0 * hot,
                pad: 12.0,
                ..Prim::rounded(disc, 12.5, mix(hex(0xE3365A), ROSE, hot))
            });
            s.prim(Prim::icon(icon::STOP, c, 4.6 * k, WHITE, 0.0));
            s.hit(HitKind::Stop, r);
        }
    }
}

fn draw_card(
    s: &mut Scene,
    h: &Hud,
    c: &Confirm,
    at: Vec2,
    area: Vec2,
    pill: Option<Rect>,
    size: &impl Fn(&TextKey) -> Vec2,
) -> Rect {
    let title = size(&TextKey::Title);
    let summary = size(&TextKey::Summary);
    let hint = if c.gate.approve_enabled { 0.0 } else { size(&TextKey::Hint).y + 8.0 };
    let body = (title.y + 5.0 + summary.y + hint).max(40.0);
    let dims = Vec2::new(CARD_W, (14.0 + body + 14.0 + 36.0 + 12.0).ceil());

    let under = pill.map_or(at.y + 48.0, |p| p.max.y.max(at.y + 48.0)) + 9.0;
    let over = pill.map_or(at.y - 58.0, |p| p.min.y.min(at.y - 58.0)) - 9.0 - dims.y;
    let y = if under + dims.y + 8.0 <= area.y { under } else { over };
    let fit = |v: f32, room: f32, len: f32| v.clamp(8.0, (room - len - 8.0).max(8.0));
    let min = Vec2::new(fit(at.x - dims.x / 2.0, area.x, dims.x), fit(y, area.y, dims.y)).round();
    let r = Rect::from_corners(min, min + dims);

    let age = (h.t - c.born) as f32;
    let a = smooth(age / 0.16);
    s.prim(Prim {
        fill_b: GLASS_LO,
        stroke: fade(AMBER, 0.55),
        stroke_w: 1.2,
        shadow: 20.0,
        pad: 42.0,
        opacity: a,
        ..Prim::rounded(r, 18.0, [GLASS[0], GLASS[1], GLASS[2], 0.975])
    });

    // Countdown ring, or a plain mark when there is no deadline.
    let hub = min + Vec2::new(34.0, 34.0);
    s.prim(Prim { opacity: a, ..Prim::ring(hub, 18.0, 3.4, fade(WHITE, 0.11)) });
    if c.countdown_ms > 0 {
        let left = seconds_left(h, c);
        let frac = left / (c.countdown_ms as f32 / 1000.0);
        let color = mix(ROSE, AMBER, smooth(frac * 3.0));
        let mut ring = Prim::ring(hub, 18.0, 3.4, color);
        ring.p1 = [0.0, frac, 0.0, 0.0];
        ring.opacity = a;
        s.prim(ring);
        s.text(TextKey::Count, hub - size(&TextKey::Count) / 2.0, a);
    } else {
        s.prim(Prim { opacity: a, ..Prim::icon(icon::BANG, hub, 9.0, AMBER, 0.0) });
    }

    let mut pen = min + Vec2::new(66.0, 14.0);
    s.text(TextKey::Title, pen, a);
    pen.y += title.y + 5.0;
    s.text(TextKey::Summary, pen, a);
    if hint > 0.0 {
        s.text(TextKey::Hint, pen + Vec2::new(0.0, summary.y + 8.0), a);
    }

    let top = r.max.y - 12.0 - 36.0;
    let half = (CARD_W - 28.0 - 8.0) / 2.0;
    let deny = Rect::new(min.x + 14.0, top, min.x + 14.0 + half, top + 36.0);
    let approve = Rect::new(deny.max.x + 8.0, top, r.max.x - 14.0, top + 36.0);
    let hot = h.hovered();
    let held = |k| h.press.as_ref().is_some_and(|p| p.kind == k);

    let deny_a = if held(HitKind::Deny) { 0.26 } else if hot == Some(HitKind::Deny) { 0.2 } else { 0.11 };
    s.prim(Prim { opacity: a, ..Prim::rounded(deny, 11.0, fade(WHITE, deny_a)) });
    button_label(s, TextKey::Deny, icon::CROSS, deny, 0.0, [INK[0], INK[1], INK[2], 1.0], a, size);

    // While it settles the button fills up, so "not yet" looks like "not yet".
    let settle = h.visible_ms(c) as f32 / c.gate.settle_ms.max(1) as f32;
    let ready = c.gate.approve_enabled && settle >= 1.0;
    let miss = (h.t - c.refused_at) as f32;
    let shake = if miss < 0.6 { (miss * 48.0).sin() * 5.0 * (-miss * 7.0).exp() } else { 0.0 };
    let face = Rect::from_corners(approve.min + Vec2::new(shake, 0.0), approve.max + Vec2::new(shake, 0.0));
    if c.gate.approve_enabled {
        s.prim(Prim { opacity: a, ..Prim::rounded(face, 11.0, fade(LEAF, 0.30)) });
        let lit = ready && hot == Some(HitKind::Approve);
        let mut fill = Prim::rounded(face, 11.0, if lit { hex(0x55E3A6) } else { LEAF });
        fill.shadow = if lit { 8.0 } else { 0.0 };
        fill.pad = 18.0;
        fill.opacity = a * if ready { 1.0 } else { 0.62 };
        if !ready {
            fill.clip = [-1e6, -1e6, face.min.x + face.width() * settle, 1e6];
        }
        s.prim(fill);
    } else {
        s.prim(Prim { opacity: a, ..Prim::rounded(face, 11.0, fade(WHITE, 0.05)) });
    }
    let (mark, tint) = if c.gate.approve_enabled {
        (icon::CHECK, [0.03, 0.10, 0.07, 1.0])
    } else {
        (icon::LOCK, [0.55, 0.57, 0.62, 1.0])
    };
    let dim = if ready || !c.gate.approve_enabled { a } else { a * 0.75 };
    button_label(s, TextKey::Approve, mark, face, 0.0, tint, dim, size);
    s.hit(HitKind::Deny, deny);
    s.hit(HitKind::Approve, approve);
    r
}

#[expect(clippy::too_many_arguments, reason = "one-off drawing helper")]
fn button_label(
    s: &mut Scene,
    key: TextKey,
    mark: f32,
    r: Rect,
    time: f32,
    tint: [f32; 4],
    alpha: f32,
    size: &impl Fn(&TextKey) -> Vec2,
) {
    let text = size(&key);
    let w = 14.0 + 7.0 + text.x;
    let x = r.center().x - w / 2.0;
    s.prim(Prim {
        opacity: alpha,
        ..Prim::icon(mark, Vec2::new(x + 6.0, r.center().y), 5.6, tint, time)
    });
    s.text(key, Vec2::new(x + 21.0, r.center().y - text.y / 2.0), alpha);
}

fn draw_bubble(
    s: &mut Scene,
    h: &Hud,
    at: Vec2,
    area: Vec2,
    pill: Option<Rect>,
    size: &impl Fn(&TextKey) -> Vec2,
) {
    let Some(b) = &h.bubble else { return };
    let text = size(&TextKey::Bubble);
    let dims = (text + Vec2::new(28.0, 21.0)).ceil();
    let age = (h.t - b.born) as f32;
    let out = b.ends.map_or(0.0, |e| ((h.t - e) / 0.25).max(0.0) as f32);
    let a = smooth(age / 0.14) * (1.0 - smooth(out));
    let rise = 10.0 * (1.0 - pop(age / 0.3)) - 6.0 * smooth(out);

    let blocked = pill.is_some_and(|r| r.max.y < at.y);
    let ceiling = at.y - 62.0;
    let (min, tip) = if !blocked && ceiling - dims.y >= 8.0 {
        // Lean away from whatever is being pointed at.
        let ink = h.ink.last().map_or(-1.0, |i| crate::model::ink_center(&i.shape).x);
        let lean = if ink > h.body.pos.x { dims.x - 34.0 } else { 34.0 };
        let x = (at.x - lean).clamp(8.0, (area.x - dims.x - 8.0).max(8.0));
        let tip = at.x.clamp(x + 24.0, x + dims.x - 24.0) + 2.0;
        (Vec2::new(x, ceiling - dims.y), Vec2::new(tip, ceiling + 11.0))
    } else {
        let left = at.x > area.x / 2.0;
        let x = if left { at.x - 66.0 - dims.x } else { at.x + 74.0 };
        let y = (at.y - dims.y / 2.0).clamp(8.0, (area.y - dims.y - 8.0).max(8.0));
        let min = Vec2::new(x.clamp(8.0, (area.x - dims.x - 8.0).max(8.0)), y);
        let tip_x = if left { min.x + dims.x + 11.0 } else { min.x - 11.0 };
        (min, Vec2::new(tip_x, at.y.clamp(min.y + 16.0, min.y + dims.y - 16.0)))
    };
    let min = (min + Vec2::new(0.0, rise)).round();
    let r = Rect::from_corners(min, min + dims);
    let user = b.speaker == Speaker::User;
    let tail = tip + Vec2::new(0.0, rise) - r.center();
    s.prim(Prim {
        fill_b: GLASS_LO,
        radius: 15.0,
        stroke: if user { fade(SKY, 0.55) } else { fade(WHITE, 0.14) },
        stroke_w: 1.0,
        shadow: 14.0,
        pad: 32.0,
        opacity: a,
        fill_a: GLASS,
        p1: [tail.x, tail.y, 0.0, 0.0],
        ..Prim::new(kind::BUBBLE, r.center(), r.half_size())
    });
    s.text(TextKey::Bubble, min + Vec2::new(14.0, 10.0), a);
}

fn draw_ink(s: &mut Scene, h: &Hud, ink: &Ink, size: &impl Fn(&TextKey) -> Vec2) {
    let min = h.screen.min;
    let Rgba([r, g, b, a]) = ink.color;
    let color = [r, g, b, a].map(|v| f32::from(v) / 255.0);
    let age = (h.t - ink.born) as f32;
    let gone = ink.ends.map_or(0.0, |e| ((h.t - e) / 0.25).max(0.0) as f32);
    let draw = smooth(age / 0.55);
    let clip = ink.clip.map_or(NO_CLIP, |c| {
        [c.x - min.x, c.y - min.y, c.x + c.w - min.x, c.y + c.h - min.y]
    });
    let base = |kind, center: Vec2, half: Vec2| Prim {
        stroke: color,
        stroke_w: 3.6,
        shadow: 5.0,
        pad: 14.0,
        opacity: 1.0 - smooth(gone),
        time: (h.t % 3600.0) as f32,
        p2: [draw, 0.0, 0.0, 0.0],
        clip,
        ..Prim::new(kind, center - min, half)
    };
    let boxed = |r: &rig_companion_proto::hud::Rect| {
        let half = Vec2::new(r.w, r.h).abs() / 2.0;
        (Vec2::new(r.x + r.w / 2.0, r.y + r.h / 2.0), half)
    };
    match &ink.shape {
        Shape::Circle { cx, cy, r } => {
            s.prim(base(kind::LOOP, Vec2::new(*cx, *cy), Vec2::splat(r.abs())));
        }
        Shape::Arrow { from, to } => {
            let (from, to) = (Vec2::from(*from), Vec2::from(*to));
            let mid = (from + to) / 2.0;
            let d = to - from;
            // Hand-drawn arrows bow; always the same way relative to travel.
            let bend = mid + Vec2::new(d.y, -d.x) * 0.16 * if d.x < 0.0 { -1.0 } else { 1.0 };
            let half = (d.abs() / 2.0).max((bend - mid).abs());
            let (a, b, c) = (from - mid, bend - mid, to - mid);
            let mut p = base(kind::ARROW, mid, half);
            p.pad = 26.0;
            p.p1 = [a.x, a.y, c.x, c.y];
            p.p3 = [b.x, b.y, 0.0, 0.0];
            s.prim(p);
        }
        Shape::Rect { rect } => {
            let (c, half) = boxed(rect);
            let mut p = base(kind::FRAME, c, half);
            p.radius = 9.0_f32.min(half.min_element());
            s.prim(p);
        }
        Shape::Highlight { rect } => {
            let (c, half) = boxed(rect);
            let mut p = base(kind::MARKER, c, half);
            p.fill_a = fade(color, 0.5);
            p.stroke_w = 0.0;
            p.radius = 5.0_f32.min(half.min_element());
            s.prim(p);
        }
        Shape::Label { at, .. } => {
            let key = TextKey::Ink(ink.id.clone());
            let text = size(&key);
            let half = (text + Vec2::new(24.0, 14.0)) / 2.0;
            let c = (Vec2::from(*at) - min - half).round() + half;
            let shown = smooth(age / 0.18) * (1.0 - smooth(gone));
            let mut p = base(kind::BOX, c + min, half);
            p.radius = 13.0_f32.min(half.y);
            p.fill_a = GLASS;
            p.fill_b = GLASS_LO;
            p.stroke_w = 1.8;
            p.shadow = 10.0;
            p.pad = 24.0;
            p.opacity = shown;
            s.prim(p);
            s.text(key, c - text / 2.0, shown * color[3]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_companion_proto::hud::PluginToHud;

    fn measured(k: &TextKey) -> Vec2 {
        match k {
            TextKey::Summary | TextKey::Bubble => Vec2::new(240.0, 54.0),
            _ => Vec2::new(70.0, 17.0),
        }
    }

    fn hud(at: Vec2) -> Hud {
        let mut h = Hud::new(10_000);
        h.screen = Rect::new(1920.0, 0.0, 1920.0 + 1512.0, 982.0);
        h.body.pos = h.screen.min + at;
        h.apply(1, PluginToHud::State {
            state: CompanionState::Working { label: "x".into(), agent_id: "1".into() },
        });
        h
    }

    fn confirm(h: &mut Hud) {
        h.apply(2, PluginToHud::ShowConfirm {
            review_id: "r".into(),
            nonce: "n".into(),
            summary: "s".into(),
            countdown_ms: 4000,
            settle_ms: 500,
            approve_enabled: true,
        });
    }

    #[test]
    fn every_control_is_reachable_wherever_the_companion_sits() {
        for y in [52.0, 300.0, 700.0, 938.0] {
            for x in [36.0, 756.0, 1476.0] {
                let mut h = hud(Vec2::new(x, y));
                confirm(&mut h);
                let s = scene(&h, measured);
                for kind in [HitKind::Stop, HitKind::Pause, HitKind::Approve, HitKind::Deny] {
                    let i = s.hits.iter().position(|b| b.kind == kind).expect("present");
                    let [bx, by, w, ht] = s.hits[i].rect;
                    assert!(bx >= 0 && by >= 0 && bx + w <= 1512 && by + ht <= 982, "{kind:?} at {x},{y}");
                    let (cx, cy) = (bx + w / 2, by + ht / 2);
                    let covered = s.hits[..i].iter().any(|b| {
                        let [x, y, w, h] = b.rect;
                        cx >= x && cy >= y && cx < x + w && cy < y + h
                    });
                    assert!(!covered, "{kind:?} is under something at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn drive_can_be_stopped_in_every_state() {
        for state in [CompanionState::Idle, CompanionState::Done { summary: "ok".into() }] {
            let mut h = hud(Vec2::new(300.0, 300.0));
            h.apply(2, PluginToHud::State { state });
            let stop = |h: &Hud| scene(h, measured).hits.iter().any(|b| b.kind == HitKind::Stop);
            assert!(!stop(&h), "nothing to stop");
            h.apply(3, PluginToHud::ModeChanged { mode: Mode::Drive });
            assert!(stop(&h), "holding Drive is something to stop");
        }
    }

    #[test]
    fn ink_never_takes_clicks() {
        let mut h = hud(Vec2::new(1300.0, 800.0));
        let before = scene(&h, measured).hits;
        h.apply(3, PluginToHud::Draw {
            id: "a".into(),
            shape: Shape::Circle { cx: 2300.0, cy: 300.0, r: 80.0 },
            color: Rgba([255, 0, 0, 255]),
            ttl_ms: None,
            clip: None,
        });
        let after = scene(&h, measured);
        assert_eq!(before, after.hits);
        assert!(after.prims.iter().any(|(_, p)| p.kind == kind::LOOP));
    }

    #[test]
    fn consent_never_shares_bounds_with_speech() {
        for x in [36.0, 756.0, 1476.0] {
            let mut h = hud(Vec2::new(x, 52.0));
            h.apply(1, PluginToHud::Say { text: "hello".repeat(90), ttl_ms: None });
            let bubble = |s: &Scene| s.prims.iter().any(|(_, p)| p.kind == kind::BUBBLE);
            assert!(bubble(&scene(&h, measured)));
            confirm(&mut h);
            for speaker in [None, Some(Speaker::User), Some(Speaker::Assistant)] {
                if let Some(speaker) = speaker {
                    h.apply(3, PluginToHud::Transcript { speaker, text: "word".repeat(100), is_final: false });
                }
                let s = scene(&h, measured);
                let card = s.confirm.unwrap();
                for (_, p) in &s.prims {
                    assert!(p.kind != kind::BUBBLE || card.intersect(p.bounds()).is_empty());
                }
                assert!(!bubble(&s));
                assert!(!s.texts.iter().any(|(k, ..)| *k == TextKey::Bubble));
                assert!(!texts(&h).iter().any(|t| t.key == TextKey::Bubble));
            }
            h.apply(4, PluginToHud::CancelConfirm { review_id: "r".into() });
            assert!(bubble(&scene(&h, measured)));
        }
    }

    #[test]
    fn hidden_draws_nothing_and_accepts_no_clicks() {
        let mut h = hud(Vec2::new(700.0, 400.0));
        h.apply(3, PluginToHud::SetCaptureHidden { token: 1, hidden: true, lease_ms: 500 });
        let s = scene(&h, measured);
        assert!(s.prims.is_empty() && s.texts.is_empty());
        assert!(s.hits.is_empty());
    }

    #[test]
    fn prim_matches_the_shader_struct() {
        assert_eq!(size_of::<Prim>(), 10 * 16);
    }
}

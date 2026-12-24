//! Plugin ↔ HUD JSON-lines IPC v1 wire types.

use serde::{Deserialize, Serialize};

/// Sequenced envelope; `seq` strictly increases per direction.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Frame<T> {
    pub seq: u64,
    pub msg: T,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum PluginToHud {
    Hello {
        protocol_version: u32,
        session_id: String,
        pid: u32,
    },
    State {
        state: CompanionState,
    },
    Roster {
        agents: Vec<AgentPip>,
    },
    ModeChanged {
        mode: Mode,
    },
    MoveTo {
        x: f32,
        y: f32,
        monitor: Option<String>,
        ripple: bool,
    },
    Say {
        text: String,
        ttl_ms: Option<u32>,
    },
    Transcript {
        speaker: Speaker,
        text: String,
        is_final: bool,
    },
    ClearBubble,
    Draw {
        id: String,
        shape: Shape,
        color: Rgba,
        ttl_ms: Option<u32>,
        clip: Option<Rect>,
    },
    ClearInk {
        id: Option<String>,
    },
    ShowConfirm {
        review_id: String,
        nonce: String,
        summary: String,
        countdown_ms: u32,
        settle_ms: u32,
        approve_enabled: bool,
    },
    CancelConfirm {
        review_id: String,
    },
    SetCaptureHidden {
        token: u64,
        hidden: bool,
        lease_ms: u32,
    },
    QueryHitRegions {
        req: u64,
    },
    QueryState {
        req: u64,
    },
    QueryMetrics {
        req: u64,
    },
    Ping {
        req: u64,
    },
    Shutdown,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum HudToPlugin {
    Ready {
        protocol_version: u32,
        backend: String,
        capabilities: HudCapabilities,
    },
    ConfirmShown {
        review_id: String,
        nonce: String,
        shown_at_ms: u64,
    },
    ConfirmDecision {
        review_id: String,
        nonce: String,
        approved: bool,
        source: DecisionSource,
        elapsed_ms: u32,
        input_at_ms: u64,
    },
    ConfirmRejected {
        review_id: String,
        reason: ConfirmReject,
        elapsed_ms: u32,
    },
    UserStop {
        input_at_ms: u64,
    },
    UserTogglePause {
        input_at_ms: u64,
    },
    CompanionMoved {
        x: f32,
        y: f32,
        monitor: Option<String>,
    },
    CaptureHiddenAck {
        token: u64,
        hidden: bool,
        presented_at_ms: u64,
    },
    HitRegions {
        req: u64,
        applied_seq: u64,
        regions: Vec<HitRegion>,
    },
    StateReport {
        req: u64,
        applied_seq: u64,
        report: HudReport,
    },
    HudMetrics {
        req: u64,
        metrics: Metrics,
    },
    Pong {
        req: u64,
        at_ms: u64,
    },
    ProtocolError {
        seq: Option<u64>,
        why: String,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CompanionState {
    #[default]
    Idle,
    Listening {
        mic_level: Option<f32>,
    },
    Thinking,
    Working {
        label: String,
        agent_id: String,
    },
    WaitingConfirm,
    Paused,
    Error {
        msg: String,
    },
    Done {
        summary: String,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AgentPip {
    pub id: String,
    pub name: String,
    pub state: PipState,
    pub active: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PipState {
    Idle,
    Working,
    Waiting,
    Error,
    Done,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Guide,
    Background,
    Drive,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Speaker {
    User,
    Assistant,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && py >= self.y && px < self.x + self.w && py < self.y + self.h
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgba(pub [u8; 4]);

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Circle { cx: f32, cy: f32, r: f32 },
    Arrow { from: [f32; 2], to: [f32; 2] },
    Highlight { rect: Rect },
    Rect { rect: Rect },
    Label { at: [f32; 2], text: String },
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmationCapability {
    Unavailable,
    LocalDisarmed,
    TrustedTerminal,
    IndependentlyVerifiedPhysical,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct HudCapabilities {
    pub layer_shell: bool,
    pub partial_input_region: bool,
    pub keyboard_interactivity_none: bool,
    pub capture_exclusion: CaptureExclusion,
    pub confirmation_provenance: Provenance,
    pub confirmation_capability: ConfirmationCapability,
    /// Must be `false` whenever `confirmation_provenance` is `Provenance::None`.
    pub confirmation_trusted: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CaptureExclusion {
    CompositorRule,
    HideAck,
    None,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    None,
    Evdev,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecisionSource {
    Pointer,
    Touch,
    Timeout,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmReject {
    Settling,
    ApproveDisabled,
    Hidden,
    UnknownReview,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct HitRegion {
    pub kind: HitKind,
    pub rect: Rect,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HitKind {
    Companion,
    Stop,
    Pause,
    Approve,
    Deny,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct HudReport {
    pub state: CompanionState,
    pub mode: Mode,
    pub companion: Rect,
    pub bubble: Option<String>,
    pub ink_ids: Vec<String>,
    pub confirm: Option<ConfirmReport>,
    pub capture_hidden: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ConfirmReport {
    pub review_id: String,
    pub visible_ms: u32,
    pub settled: bool,
    pub approve_enabled: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Metrics {
    pub frames: u64,
    pub frame_p50_us: u32,
    pub frame_p99_us: u32,
    pub rss_kib: u64,
    pub uptime_ms: u64,
}

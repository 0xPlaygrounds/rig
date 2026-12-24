//! Plugin ↔ Seat JSON-lines protocol (desktop authority process).

use serde::{Deserialize, Serialize};

use crate::hud::{Mode, Rect};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum SeatRequest {
    Arm {
        epoch: u64,
        mode: Mode,
    },
    Disarm {
        epoch: u64,
        why: DisarmReason,
    },
    Observe {
        req: u64,
        scope: Scope,
        excluded_apps: Vec<String>,
        excluded_layers: Vec<String>,
    },
    Act {
        req: u64,
        epoch: u64,
        obs: String,
        action: Action,
    },
    /// Give a window the keyboard focus, under the lease of `epoch`.
    Focus {
        req: u64,
        epoch: u64,
        /// Its address, or its class when only one window has it.
        window: String,
        excluded_apps: Vec<String>,
    },
    Cancel {
        req: u64,
    },
    Shutdown,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "t", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant, reason = "events are read one at a time, never stored in bulk")]
pub enum SeatEvent {
    Ready {
        takeover: Takeover,
        headless_only: bool,
    },
    Observed {
        req: u64,
        stamp: ObservationStamp,
        png_b64: String,
        elements: Vec<Element>,
    },
    Acted {
        req: u64,
        held_clear: bool,
    },
    Refused {
        req: u64,
        code: RefusalCode,
        why: String,
    },
    PhysicalInput {
        at_ms: u64,
        kind: PhysicalKind,
    },
    Takeover {
        at_ms: u64,
        source: TakeoverSource,
    },
    HeldUnknown,
    /// The window has the focus now.
    Focused {
        req: u64,
        address: String,
        class: String,
        title: String,
        /// Whether it is, or may be, the terminal the agent runs in.
        own: bool,
    },
    /// A global shortcut went down or up.
    Shortcut {
        id: ShortcutId,
        pressed: bool,
        at_ms: u64,
    },
}

/// The global shortcuts the seat registers with the compositor.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutId {
    /// Pressed twice, it stops whatever acts.
    Stop,
    /// Opens or closes the microphone.
    VoiceToggle,
    /// Holds the microphone open while it is down.
    VoicePtt,
    /// Silences the voice.
    VoiceInterrupt,
}

impl ShortcutId {
    pub const ALL: [Self; 4] = [Self::Stop, Self::VoiceToggle, Self::VoicePtt, Self::VoiceInterrupt];

    /// What a bind calls it, after `rig-companion:`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::VoiceToggle => "voice-toggle",
            Self::VoicePtt => "voice-ptt",
            Self::VoiceInterrupt => "voice-interrupt",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum Scope {
    Monitor {
        monitor: Option<String>,
        region: Option<[u32; 4]>,
    },
    Window {
        window: Option<String>,
    },
    Elements,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScrollDir {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Action {
    // Background / AT-SPI element verbs (no coordinates)
    ElementPress { element: u32 },
    ElementFocus { element: u32 },
    ElementType { element: u32, text: String },
    // Drive coordinate & raw input verbs
    Move { x: f32, y: f32 },
    Click {
        x: f32,
        y: f32,
        button: MouseButton,
        clicks: u8,
    },
    Drag {
        from: [f32; 2],
        to: [f32; 2],
        button: MouseButton,
    },
    Scroll {
        x: f32,
        y: f32,
        direction: ScrollDir,
        amount: u32,
    },
    Type { text: String },
    Key { keys: Vec<String> },
    Hold {
        keys: Vec<String>,
        button: Option<MouseButton>,
        hold_ms: u32,
    },
}

impl Action {
    pub fn is_element_only(&self) -> bool {
        matches!(
            self,
            Self::ElementPress { .. } | Self::ElementFocus { .. } | Self::ElementType { .. }
        )
    }

    pub fn is_coordinate_or_raw(&self) -> bool {
        !self.is_element_only()
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct WindowId {
    pub address: String,
    pub pid: u32,
    pub start_time: Option<u64>,
    pub class: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ObservationStamp {
    pub obs: String,
    pub frame_seq: u64,
    pub generation: u64,
    pub captured_at_ms: u64,
    pub monitor: String,
    pub source: Rect,
    pub raster: [u32; 2],
    pub scale: f32,
    pub transform: u8,
    pub topology: u64,
    pub focus: Option<WindowId>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Element {
    pub id: u32,
    pub role: String,
    pub name: String,
    pub app: Option<String>,
    pub bounds: Option<Rect>,
    pub sensitive: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DisarmReason {
    UserStop,
    ConfirmOpen,
    Takeover,
    ModeLowered,
    IdleTimeout,
    Shutdown,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Takeover {
    Evdev,
    ShortcutOnly,
    None,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalKind {
    Key,
    LeftButtonPress,
    OtherButton,
    Motion,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TakeoverSource {
    EvdevMotion,
    EvdevKey,
    EvdevButton,
    EvdevError,
    EscapeDouble,
    HudStop,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RefusalCode {
    Mode,
    Epoch,
    Disarmed,
    StaleAge,
    StaleTopology,
    StaleGeneration,
    StalePixels,
    FocusUnknown,
    PasswordField,
    ExcludedApp,
    UnidentifiedWindow,
    OwnTerminal,
    Policy,
    HoldTooLong,
    TakenOver,
}

/// Snapshot metadata for deterministic topology hashing (monitors + visible clients + focus).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct MonitorSnap {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_milli: u32,
    pub transform: u8,
    pub active_workspace: i32,
    pub special_workspace: i32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ClientSnap {
    pub address: String,
    pub pid: Option<u32>,
    pub class: Option<String>,
    pub mapped: bool,
    pub hidden: bool,
    pub workspace: i32,
    pub pinned: bool,
    pub floating: bool,
    pub fullscreen: bool,
    pub at: [i32; 2],
    pub size: [u32; 2],
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LayerSnap {
    pub namespace: String,
    pub monitor: String,
    pub level: u8,
}

/// FNV-1a 64-bit canonical topology hash (omits volatile window titles).
pub fn compute_topology_hash(
    monitors: &[MonitorSnap],
    clients: &[ClientSnap],
    focused_address: Option<&str>,
) -> u64 {
    let mut ms = monitors.to_vec();
    ms.sort_by(|a, b| a.name.cmp(&b.name));
    let mut cs: Vec<ClientSnap> = clients
        .iter()
        .filter(|c| c.mapped && !c.hidden)
        .cloned()
        .collect();
    cs.sort_by(|a, b| a.address.cmp(&b.address));

    let payload = serde_json::json!({
        "monitors": ms,
        "clients": cs,
        "focus": focused_address,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

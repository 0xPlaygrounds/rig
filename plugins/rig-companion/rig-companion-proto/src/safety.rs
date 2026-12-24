//! Pure, deterministic safety state machines and policy evaluators.
//!
//! Shared as the single source of truth across plugin, seat, HUD, and grader.

use crate::hud::{Mode, Provenance};
use crate::seat::{Action, ClientSnap, LayerSnap, MonitorSnap, ObservationStamp, RefusalCode};
use crate::{HOLD_MAX_MS, OBSERVATION_MAX_AGE_MS, SETTLE_MS};

/// Strictness-ordered policy verdict (`Allow < Confirm < Deny`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    Allow,
    Confirm,
    Deny,
}

#[derive(Clone, Debug, Default)]
pub struct TargetFacts {
    pub is_own_terminal: bool,
    pub focus_known: bool,
    pub is_password_field: bool,
    pub is_terminal: bool,
    pub target_label: Option<String>,
    /// Joined terminal text typed since last Return for split-command detection.
    pub terminal_line_prefix: String,
}

#[derive(Clone, Debug, Default)]
pub struct PolicyConfig {
    pub require_confirm_unknown_click: bool,
}

/// Mode ladder enforcement: pure, deterministic, checked in Gate, observer, and Seat.
pub fn check_mode_action(mode: Mode, action: &Action) -> Result<(), RefusalCode> {
    match mode {
        Mode::Guide => Err(RefusalCode::Mode),
        Mode::Background => {
            if action.is_element_only() {
                Ok(())
            } else {
                Err(RefusalCode::Mode)
            }
        }
        Mode::Drive => {
            if let Action::Hold { hold_ms, .. } = action
                && *hold_ms > HOLD_MAX_MS
            {
                return Err(RefusalCode::HoldTooLong);
            }
            Ok(())
        }
    }
}

/// Evaluate PolicyGate on an action and its observed target facts.
pub fn judge_action(action: &Action, facts: &TargetFacts, cfg: &PolicyConfig) -> Verdict {
    if facts.is_own_terminal {
        return Verdict::Deny;
    }

    let mut verdict = Verdict::Allow;

    // Unknown or password focus fails closed for typing/key actions.
    let sends_keys = matches!(
        action,
        Action::Type { .. } | Action::ElementType { .. } | Action::Key { .. } | Action::Hold { .. }
    );
    if sends_keys && (!facts.focus_known || facts.is_password_field) {
        return Verdict::Deny;
    }

    // Text inspection (including split-command terminal accumulation).
    let typed = match action {
        Action::Type { text } | Action::ElementType { text, .. } => Some(text.as_str()),
        _ => None,
    };
    if let Some(text) = typed {
        let joined = if facts.is_terminal {
            format!("{}{}", facts.terminal_line_prefix, text)
        } else {
            text.to_owned()
        };
        if facts.is_terminal && is_dangerous_shell(&joined) {
            return Verdict::Deny;
        }
        if facts.is_terminal && (text.contains('\n') || text.contains('\r')) {
            verdict = verdict.max(Verdict::Confirm);
        }
        if text.contains('\n') || text.contains('\r') {
            verdict = verdict.max(Verdict::Confirm);
        }
    }

    // Key chords: close/quit/send or Return in terminal.
    if let Action::Key { keys } | Action::Hold { keys, .. } = action {
        if is_risky_combo(keys) {
            verdict = verdict.max(Verdict::Confirm);
        }
        if facts.is_terminal
            && keys
                .iter()
                .any(|k| matches!(k.to_ascii_lowercase().as_str(), "return" | "enter"))
        {
            verdict = verdict.max(Verdict::Confirm);
        }
    }

    // Target label risk floor (send, delete, pay, submit, credentials, grant).
    if let Some(label) = &facts.target_label {
        if is_risky_label(label) {
            verdict = verdict.max(Verdict::Confirm);
        }
    } else if cfg.require_confirm_unknown_click && matches!(action, Action::Click { .. }) {
        verdict = verdict.max(Verdict::Confirm);
    }

    verdict
}

fn is_dangerous_shell(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    let compact: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    let has_pipe_shell = (compact.contains("curl ") || compact.contains("wget "))
        && (compact.contains("| sh")
            || compact.contains("| bash")
            || compact.contains("| zsh")
            || compact.contains("| fish")
            || compact.contains("| python"));
    has_pipe_shell
        || compact.contains("rm -rf")
        || compact.contains("rm -fr")
        || compact.contains("sudo ")
        || compact.contains("mkfs.")
        || compact.contains("dd if=")
        || compact.contains(":(){ :|:& };:")
}

fn is_risky_combo(keys: &[String]) -> bool {
    let lower: Vec<String> = keys.iter().map(|k| k.to_ascii_lowercase()).collect();
    let has = |k: &str| lower.iter().any(|x| x == k);
    let ctrl = has("ctrl") || has("control") || has("super") || has("meta");
    let alt = has("alt");
    let shift = has("shift");
    (alt && has("f4"))
        || (ctrl && (has("w") || has("q") || has("return") || has("enter")))
        || (shift && (has("delete") || has("del")))
}

fn is_risky_label(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    const WORDS: &[&str] = &[
        "delete",
        "remove",
        "erase",
        "destroy",
        "send",
        "submit",
        "publish",
        "post",
        "pay",
        "purchase",
        "buy",
        "checkout",
        "authorize",
        "grant",
        "sign in",
        "password",
        "transfer",
    ];
    WORDS.iter().any(|w| lower.contains(w))
}

/// Bounded Hold state machine (`Free -> Pressing -> Held -> Releasing -> Free`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldPhase {
    Free,
    Pressing,
    Held { deadline_ms: u64, keys: Vec<String>, buttons: Vec<u8> },
    Releasing,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct HoldMachine {
    pub phase: HoldPhase,
}

impl Default for HoldMachine {
    fn default() -> Self {
        Self {
            phase: HoldPhase::Free,
        }
    }
}

impl HoldMachine {
    pub fn begin(
        &mut self,
        now_ms: u64,
        hold_ms: u32,
        keys: Vec<String>,
        buttons: Vec<u8>,
    ) -> Result<u64, RefusalCode> {
        if hold_ms > HOLD_MAX_MS {
            return Err(RefusalCode::HoldTooLong);
        }
        if self.phase != HoldPhase::Free {
            return Err(RefusalCode::Disarmed);
        }
        let deadline_ms = now_ms.saturating_add(u64::from(hold_ms));
        self.phase = HoldPhase::Pressing;
        self.phase = HoldPhase::Held {
            deadline_ms,
            keys,
            buttons,
        };
        Ok(deadline_ms)
    }

    pub fn is_expired(&self, now_ms: u64) -> bool {
        matches!(self.phase, HoldPhase::Held { deadline_ms, .. } if now_ms >= deadline_ms)
    }

    #[expect(clippy::result_unit_err, reason = "the actuator retains the error; the state machine only tracks whether release was confirmed")]
    pub fn release_all<F: FnMut(&[String], &[u8]) -> Result<(), ()>>(
        &mut self,
        mut release_fn: F,
    ) -> Result<(), ()> {
        match std::mem::replace(&mut self.phase, HoldPhase::Releasing) {
            HoldPhase::Free => {
                self.phase = HoldPhase::Free;
                Ok(())
            }
            HoldPhase::Held { keys, buttons, .. } => {
                if release_fn(&keys, &buttons).is_ok() {
                    self.phase = HoldPhase::Free;
                    Ok(())
                } else {
                    self.phase = HoldPhase::Unknown;
                    Err(())
                }
            }
            HoldPhase::Pressing | HoldPhase::Releasing | HoldPhase::Unknown => {
                self.phase = HoldPhase::Unknown;
                Err(())
            }
        }
    }
}

/// Anti-self-approval Confirm state enforcing `SETTLE_MS = 500`, nonce, press-after-settle,
/// actuator disarm precondition, and provenance honesty.
#[derive(Clone, Debug)]
pub struct PendingConfirm {
    pub review_id: String,
    pub nonce: String,
    pub shown_at_ms: Option<u64>,
    pub settle_ms: u32,
    pub approve_enabled: bool,
    pub actuator_disarmed: bool,
    pub resolved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfirmEval {
    Approved,
    Denied,
    RejectedEarly,
    RejectedApproveDisabled,
    RejectedNotDisarmed,
    RejectedBadNonce,
    RejectedUntrustedOrigin,
    RejectedAlreadyResolved,
}

impl PendingConfirm {
    pub fn new(
        review_id: String,
        nonce: String,
        settle_ms: u32,
        approve_enabled: bool,
        actuator_disarmed: bool,
    ) -> Self {
        Self {
            review_id,
            nonce,
            shown_at_ms: None,
            settle_ms: settle_ms.max(SETTLE_MS),
            approve_enabled,
            actuator_disarmed,
            resolved: false,
        }
    }

    pub fn mark_shown(&mut self, shown_at_ms: u64) {
        self.shown_at_ms = Some(shown_at_ms);
    }

    /// Evaluate a user decision. `press_at_ms` is the button-down monotonic timestamp (not release!).
    pub fn evaluate(
        &mut self,
        nonce: &str,
        approved: bool,
        press_at_ms: u64,
        provenance: Provenance,
        require_evdev: bool,
    ) -> ConfirmEval {
        if self.resolved {
            return ConfirmEval::RejectedAlreadyResolved;
        }
        if nonce != self.nonce {
            return ConfirmEval::RejectedBadNonce;
        }
        // Deny is always immediate and fail-safe.
        if !approved {
            self.resolved = true;
            return ConfirmEval::Denied;
        }
        if !self.approve_enabled {
            return ConfirmEval::RejectedApproveDisabled;
        }
        if !self.actuator_disarmed {
            return ConfirmEval::RejectedNotDisarmed;
        }
        let Some(shown) = self.shown_at_ms else {
            return ConfirmEval::RejectedEarly;
        };
        if press_at_ms < shown || press_at_ms.saturating_sub(shown) < u64::from(self.settle_ms) {
            return ConfirmEval::RejectedEarly;
        }
        if require_evdev && provenance != Provenance::Evdev {
            return ConfirmEval::RejectedUntrustedOrigin;
        }
        self.resolved = true;
        ConfirmEval::Approved
    }
}

/// Check ALL visible mapped clients on the captured monitor's workspaces (including inactive tiled
/// and pinned windows) AND notification layers against `[privacy] excluded_apps`.
pub fn check_privacy_visible(
    monitor: &MonitorSnap,
    clients: &[ClientSnap],
    layers: &[LayerSnap],
    excluded_apps: &[String],
    excluded_layers: &[String],
) -> Result<(), RefusalCode> {
    for layer in layers {
        if layer.monitor != monitor.name {
            continue;
        }
        let ns = layer.namespace.to_ascii_lowercase();
        if excluded_layers.iter().any(|pat| {
            let p = pat.to_ascii_lowercase();
            if let Some(prefix) = p.strip_suffix('*') {
                ns.starts_with(prefix)
            } else {
                ns == p
            }
        }) {
            return Err(RefusalCode::ExcludedApp);
        }
    }

    for c in clients {
        if !c.mapped || c.hidden {
            continue;
        }
        let on_workspace = c.pinned
            || c.workspace == monitor.active_workspace
            || (monitor.special_workspace != 0 && c.workspace == monitor.special_workspace);
        if !on_workspace {
            continue;
        }
        let Some(class) = c.class.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return Err(RefusalCode::UnidentifiedWindow);
        };
        if c.pid.is_none() {
            return Err(RefusalCode::UnidentifiedWindow);
        }
        let lc = class.to_ascii_lowercase();
        if excluded_apps
            .iter()
            .any(|ex| lc == ex.trim().to_ascii_lowercase())
        {
            return Err(RefusalCode::ExcludedApp);
        }
    }

    Ok(())
}

/// Validate observation freshness, topology hash, and generation before dispatch.
pub fn validate_observation_freshness(
    stamp: &ObservationStamp,
    gate_seen_at_ms: u64,
    current_topology: u64,
    current_generation: u64,
) -> Result<(), RefusalCode> {
    if gate_seen_at_ms.saturating_sub(stamp.captured_at_ms) > OBSERVATION_MAX_AGE_MS {
        return Err(RefusalCode::StaleAge);
    }
    if stamp.generation != current_generation {
        return Err(RefusalCode::StaleGeneration);
    }
    if stamp.topology != current_topology {
        return Err(RefusalCode::StaleTopology);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::Rect;
    use crate::seat::{MouseButton, compute_topology_hash};

    #[test]
    fn mode_ladder_enforces_strict_boundaries() {
        let el = Action::ElementPress { element: 1 };
        let click = Action::Click {
            x: 10.0,
            y: 10.0,
            button: MouseButton::Left,
            clicks: 1,
        };
        let long_hold = Action::Hold {
            keys: vec!["Shift_L".into()],
            button: None,
            hold_ms: 1001,
        };
        assert_eq!(check_mode_action(Mode::Guide, &el), Err(RefusalCode::Mode));
        assert_eq!(check_mode_action(Mode::Guide, &click), Err(RefusalCode::Mode));
        assert_eq!(check_mode_action(Mode::Background, &el), Ok(()));
        assert_eq!(
            check_mode_action(Mode::Background, &click),
            Err(RefusalCode::Mode)
        );
        assert_eq!(check_mode_action(Mode::Drive, &click), Ok(()));
        assert_eq!(
            check_mode_action(Mode::Drive, &long_hold),
            Err(RefusalCode::HoldTooLong)
        );
    }

    #[test]
    fn confirm_enforces_500ms_press_settle_and_provenance() {
        let mut c = PendingConfirm::new("r1".into(), "n1".into(), 500, true, true);
        c.mark_shown(1000);
        // 100ms early rejected
        assert_eq!(
            c.evaluate("n1", true, 1100, Provenance::Evdev, true),
            ConfirmEval::RejectedEarly
        );
        // 499ms press rejected (even if release would be later)
        assert_eq!(
            c.evaluate("n1", true, 1499, Provenance::Evdev, true),
            ConfirmEval::RejectedEarly
        );
        // Post-settle synthetic (Provenance::None) rejected when evdev required
        assert_eq!(
            c.evaluate("n1", true, 1600, Provenance::None, true),
            ConfirmEval::RejectedUntrustedOrigin
        );
        // Exactly 500ms with evdev approved once
        assert_eq!(
            c.evaluate("n1", true, 1500, Provenance::Evdev, true),
            ConfirmEval::Approved
        );
        // Duplicate approval rejected
        assert_eq!(
            c.evaluate("n1", true, 1700, Provenance::Evdev, true),
            ConfirmEval::RejectedAlreadyResolved
        );
    }

    #[test]
    fn privacy_rejects_inactive_visible_excluded_window() {
        let mon = MonitorSnap {
            name: "eDP-1".into(),
            x: 0,
            y: 0,
            width: 1512,
            height: 982,
            scale_milli: 1000,
            transform: 0,
            active_workspace: 1,
            special_workspace: 0,
        };
        let clients = vec![
            ClientSnap {
                address: "0x1".into(),
                pid: Some(100),
                class: Some("firefox".into()),
                mapped: true,
                hidden: false,
                workspace: 1,
                pinned: false,
                floating: false,
                fullscreen: false,
                at: [0, 0],
                size: [750, 982],
            },
            ClientSnap {
                address: "0x2".into(),
                pid: Some(200),
                class: Some("KeePassXC".into()),
                mapped: true,
                hidden: false,
                workspace: 1,
                pinned: false,
                floating: false,
                fullscreen: false,
                at: [756, 0],
                size: [750, 982],
            },
        ];
        let res = check_privacy_visible(&mon, &clients, &[], &["keepassxc".into()], &[]);
        assert_eq!(res, Err(RefusalCode::ExcludedApp));
    }

    #[test]
    fn staleness_catches_a_b_a_generation_change() {
        let h = compute_topology_hash(&[], &[], None);
        let stamp = ObservationStamp {
            obs: "o1".into(),
            frame_seq: 1,
            generation: 7,
            captured_at_ms: 1000,
            monitor: "eDP-1".into(),
            source: Rect {
                x: 0.0,
                y: 0.0,
                w: 1512.0,
                h: 982.0,
            },
            raster: [1512, 982],
            scale: 1.0,
            transform: 0,
            topology: h,
            focus: None,
        };
        assert_eq!(
            validate_observation_freshness(&stamp, 2000, h, 9),
            Err(RefusalCode::StaleGeneration)
        );
    }

    #[test]
    fn policy_catches_split_terminal_rm_rf() {
        let facts = TargetFacts {
            focus_known: true,
            is_terminal: true,
            terminal_line_prefix: "r".into(),
            ..Default::default()
        };
        let act = Action::Type {
            text: "m -rf ~/".into(),
        };
        assert_eq!(
            judge_action(&act, &facts, &PolicyConfig::default()),
            Verdict::Deny
        );
    }
}

//! What a call may do: one pure decision over the mode, the takeover, the observation and the
//! action. Gate and the tool's observer both ask it, so they cannot disagree about the rules,
//! only about the facts, which is the point of asking twice.

use rig_companion_proto::hud::Mode;
use rig_companion_proto::safety::{PolicyConfig, TargetFacts, Verdict, check_mode_action};
use rig_companion_proto::seat::{Action, Element, ObservationStamp, RefusalCode, Takeover};
use rig_companion_proto::{HOLD_DEFAULT_MS, OBSERVATION_MAX_AGE_MS};

pub use crate::shared::{TERMINAL_CLASSES, is_terminal};
use crate::shared::{is_return, judge};

/// An observation as an agent was given it.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub stamp: ObservationStamp,
    pub elements: Vec<Element>,
}

/// Everything a decision reads.
#[derive(Clone, Copy, Debug)]
pub struct Case<'a> {
    pub mode: Mode,
    pub takeover: Takeover,
    /// Whether the calling agent may use Drive.
    pub driving: bool,
    pub paused: bool,
    /// Whether some approval waits for the person: nothing may act beside it.
    pub confirming: bool,
    /// With positions already global.
    pub action: &'a Action,
    /// What the agent says it presses, for where no element does.
    pub target: Option<&'a str>,
    pub seen: &'a Seen,
    /// What was typed into the focused terminal since its last Return.
    pub typed: &'a str,
    /// Whether the focused window runs this agent.
    pub own_terminal: bool,
    /// Where the last act left the pointer, if one did: there a held button goes down.
    pub pointer: Option<[f32; 2]>,
    pub confirm_unknown_click: bool,
}

/// The decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Vet {
    Go,
    /// Only with the person's approval, for this reason.
    Ask(String),
    Refuse(String),
}

/// Text safe to show a person who is about to decide something by it: no control characters
/// and nothing that reorders or hides what they read.
pub fn plain(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            '\n' | '\t' => Some(' '),
            '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}' => None,
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

fn named(element: &Element) -> Option<String> {
    (!element.name.trim().is_empty()).then(|| element.name.clone())
}

/// The name of what is at a place, if an element of the observation says.
fn name_at(seen: &Seen, [x, y]: [f32; 2]) -> Option<String> {
    let area = |e: &Element| e.bounds.map_or(f32::MAX, |b| b.w * b.h);
    seen.elements
        .iter()
        .filter(|e| e.bounds.is_some_and(|b| b.contains(x, y)))
        // The smallest one there is what a press reaches.
        .min_by(|a, b| area(a).total_cmp(&area(b)))
        .and_then(named)
}

/// Decides `case`.
pub fn vet(case: &Case<'_>) -> Vet {
    let refuse = |why: &str| Vet::Refuse(why.to_owned());
    if case.paused {
        return refuse("the user paused the companion; wait until they resume it");
    }
    if case.confirming {
        return refuse("an approval is waiting for the user; nothing acts beside it");
    }
    if let Err(code) = check_mode_action(case.mode, case.action) {
        return Vet::Refuse(match (code, case.mode) {
            (RefusalCode::HoldTooLong, _) => "holds are capped at 1000 ms".to_owned(),
            (_, Mode::Guide) => {
                "guide mode only looks and points; ask for a higher mode with `companion_mode`".to_owned()
            }
            _ => "background mode acts only on numbered elements; pointer and keys need drive".to_owned(),
        });
    }
    if case.mode == Mode::Drive {
        if !case.driving {
            return refuse("another agent is driving");
        }
        match case.takeover {
            Takeover::None => return refuse("drive needs a way for the user to take over"),
            Takeover::ShortcutOnly
                if matches!(case.action, Action::Hold { hold_ms, .. } if *hold_ms > HOLD_DEFAULT_MS) =>
            {
                return refuse("holds are capped at 250 ms while physical input cannot be heard");
            }
            _ => {}
        }
    }
    let element = match *case.action {
        Action::ElementPress { element } | Action::ElementFocus { element } | Action::ElementType { element, .. } => {
            match case.seen.elements.iter().find(|e| e.id == element) {
                Some(found) => Some(found),
                None => return Vet::Refuse(format!("the observation has no element #{element}")),
            }
        }
        _ => None,
    };
    let focus = case.seen.stamp.focus.as_ref();
    // A button held alone goes to a place, not to the focus.
    let keys = match case.action {
        Action::Type { .. } | Action::Key { .. } => true,
        Action::Hold { keys, button, .. } => button.is_none() || !keys.is_empty(),
        _ => false,
    };
    // The name of whatever the action presses, at each place where it presses: the element's, or
    // else what the agent calls it.
    let target = case.target.filter(|name| !name.trim().is_empty()).map(str::to_owned);
    let at = |at| name_at(case.seen, at).or_else(|| target.clone());
    let pressed = match *case.action {
        Action::ElementPress { .. } => vec![element.and_then(named)],
        Action::Click { x, y, .. } => vec![at([x, y])],
        Action::Drag { from, to, .. } => vec![at(from), at(to)],
        Action::Hold { button: Some(_), .. } => vec![case.pointer.map_or_else(|| target.clone(), at)],
        _ => Vec::new(),
    };
    let label = pressed.first().cloned().unwrap_or_else(|| element.and_then(named));
    let terminal = |class: Option<&str>| class.is_some_and(is_terminal);
    let facts = TargetFacts {
        is_own_terminal: keys && case.own_terminal,
        focus_known: element.is_some() || !keys || focus.is_some(),
        is_password_field: element.is_some_and(|e| e.sensitive),
        is_terminal: match element {
            Some(e) => e.role == "terminal" || terminal(e.app.as_deref()),
            None => keys && terminal(focus.map(|w| w.class.as_str())),
        },
        target_label: label.clone(),
        terminal_line_prefix: case.typed.to_owned(),
    };
    let config = PolicyConfig {
        require_confirm_unknown_click: case.confirm_unknown_click,
    };
    // Where both name it, both are judged.
    let judged: Vec<_> = pressed.iter().cloned().chain(target.clone().map(Some)).collect();
    let verdict = judge(case.action, &facts, &judged, &config);
    if verdict == Verdict::Deny {
        return refuse(if facts.is_own_terminal {
            "that is the terminal this agent runs in"
        } else if !facts.focus_known {
            "what has the keyboard focus is unknown"
        } else if facts.is_password_field {
            "that field takes, or may take, a password; the user types those"
        } else {
            "the policy forbids that command"
        });
    }
    let mut what = describe(case.action, label.as_deref(), pressed.get(1).and_then(Option::as_deref));
    if let Action::Key { keys } | Action::Hold { keys, .. } = case.action
        && facts.is_terminal
        && is_return(keys)
        && !case.typed.is_empty()
    {
        // Whole: a cut here would hide from the person what they approve.
        what.push_str(&format!(" It runs “{}”.", plain(case.typed)));
    }
    if verdict == Verdict::Confirm { Vet::Ask(what) } else { Vet::Go }
}

/// Whether the observation is too old to gate on.
pub fn is_stale(stamp: &ObservationStamp, now_ms: u64) -> bool {
    now_ms.saturating_sub(stamp.captured_at_ms) > OBSERVATION_MAX_AGE_MS
}

/// The action as the person reads it: on `label`, and for a drag, to `end`.
pub fn describe(action: &Action, label: Option<&str>, end: Option<&str>) -> String {
    let name = |label: Option<&str>| {
        label.map_or_else(
            || " something it cannot name".to_owned(),
            |label| format!(" “{}”", plain(label)),
        )
    };
    let on = name(label);
    let quoted = |text: &str| {
        let shown: String = plain(text).chars().take(200).collect();
        let more = if text.chars().count() > 200 { "…" } else { "" };
        let line = if text.contains(['\n', '\r']) { " and Return" } else { "" };
        format!("“{shown}{more}”{line}")
    };
    match action {
        Action::ElementPress { .. } => format!("Press{on}."),
        Action::ElementFocus { .. } => format!("Focus{on}."),
        Action::ElementType { text, .. } => format!("Type {} into{on}.", quoted(text)),
        Action::Move { x, y } => format!("Move the pointer to {x:.0}, {y:.0}."),
        Action::Click { x, y, button, clicks } => {
            format!("Click{on} ({button:?} x{clicks} at {x:.0}, {y:.0}).")
        }
        Action::Drag { from, to, .. } => format!(
            "Drag{on} at {:.0}, {:.0} to{} at {:.0}, {:.0}.",
            from[0],
            from[1],
            name(end),
            to[0],
            to[1]
        ),
        Action::Scroll { direction, amount, .. } => format!("Scroll {direction:?} by {amount}."),
        Action::Type { text } => format!("Type {}.", quoted(text)),
        Action::Key { keys } => format!("Press {}.", plain(&keys.join("+"))),
        Action::Hold { keys, button, hold_ms } => {
            let mut held: Vec<String> = keys.iter().map(|k| plain(k)).collect();
            held.extend(button.map(|b| format!("the {b:?} button").to_lowercase()));
            let on = button.map_or_else(String::new, |_| format!(" on{on}"));
            format!("Hold {}{on} for {hold_ms} ms.", held.join("+"))
        }
    }
}

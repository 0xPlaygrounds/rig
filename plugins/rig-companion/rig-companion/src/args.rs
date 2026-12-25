//! Flat tool arguments, and what they mean. Flat structs keep the schemas portable across
//! providers; the conversions refuse missing, stray and contradictory fields before anything
//! runs.

use rig_companion_proto::hud::{Mode, PluginToHud, Rect, Rgba, Shape};
use rig_companion_proto::seat::{Action, MouseButton, ObservationStamp, Scope, ScrollDir};
use rig_companion_proto::{HOLD_DEFAULT_MS, HOLD_MAX_MS};
use schemars::JsonSchema;
use serde::Deserialize;

/// Most characters one `type` takes.
const MAX_TEXT: usize = 4_000;

/// The companion's modes.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModeName {
    /// Look at the screen and point at things on it. No action.
    Guide,
    /// Also press, focus and type into interface elements by number.
    Background,
    /// Also move the pointer, click, drag, scroll and type anywhere.
    Drive,
}

impl From<ModeName> for Mode {
    fn from(mode: ModeName) -> Self {
        match mode {
            ModeName::Guide => Self::Guide,
            ModeName::Background => Self::Background,
            ModeName::Drive => Self::Drive,
        }
    }
}

/// Arguments of `companion_mode`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ModeArgs {
    /// The mode to change to; leave it out to read the current one. Raising it asks the user.
    pub mode: Option<ModeName>,
}

/// What `screen_observe` looks at.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ObserveScope {
    /// A whole monitor, or a `region` of it.
    #[default]
    Monitor,
    /// One window.
    Window,
    /// Only the numbered interface elements, without an image.
    Elements,
}

/// Arguments of `screen_observe`.
#[derive(Deserialize, JsonSchema, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct ObserveArgs {
    /// What to look at (default `monitor`).
    pub scope: Option<ObserveScope>,
    /// For `monitor`: its name, such as `eDP-1` (default the focused one).
    pub monitor: Option<String>,
    /// For `monitor`: `[x, y, width, height]` within it, in logical pixels.
    pub region: Option<[u32; 4]>,
    /// For `window`: its address, from an earlier observation (default the focused one).
    pub window: Option<String>,
}

impl TryFrom<ObserveArgs> for Scope {
    type Error = String;

    fn try_from(args: ObserveArgs) -> Result<Self, String> {
        let stray = |given: bool, field: &str, scope: &str| {
            if given {
                Err(format!("`{field}` goes with scope `{scope}`"))
            } else {
                Ok(())
            }
        };
        let scope = args.scope.unwrap_or_default();
        if scope != ObserveScope::Monitor {
            stray(args.monitor.is_some(), "monitor", "monitor")?;
            stray(args.region.is_some(), "region", "monitor")?;
        }
        if scope != ObserveScope::Window {
            stray(args.window.is_some(), "window", "window")?;
        }
        Ok(match scope {
            ObserveScope::Monitor => Self::Monitor {
                monitor: args.monitor,
                region: args.region,
            },
            ObserveScope::Window => Self::Window {
                window: args.window,
            },
            ObserveScope::Elements => Self::Elements,
        })
    }
}

/// What `desktop_act` does.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActVerb {
    /// Press `element`. Background and Drive.
    Press,
    /// Focus `element`. Background and Drive.
    Focus,
    /// Type `text` into `element` (Background and Drive), or without one, wherever the focus
    /// is (Drive).
    Type,
    /// Move the pointer to `at`. Drive.
    Move,
    /// Click `button` at `at`, `clicks` times. Drive.
    Click,
    /// Drag from `at` to `to` with `button`. Drive.
    Drag,
    /// Scroll `amount` notches in `direction` at `at`. Drive.
    Scroll,
    /// Tap the chord `keys`. Drive.
    Key,
    /// Hold `keys` and/or `button` for `hold_ms`. Drive.
    Hold,
}

/// A mouse button.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ButtonName {
    Left,
    Right,
    Middle,
}

impl From<ButtonName> for MouseButton {
    fn from(button: ButtonName) -> Self {
        match button {
            ButtonName::Left => Self::Left,
            ButtonName::Right => Self::Right,
            ButtonName::Middle => Self::Middle,
        }
    }
}

/// A scroll direction.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DirectionName {
    Up,
    Down,
    Left,
    Right,
}

impl From<DirectionName> for ScrollDir {
    fn from(direction: DirectionName) -> Self {
        match direction {
            DirectionName::Up => Self::Up,
            DirectionName::Down => Self::Down,
            DirectionName::Left => Self::Left,
            DirectionName::Right => Self::Right,
        }
    }
}

/// Arguments of `desktop_act`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ActArgs {
    /// What to do.
    pub action: ActVerb,
    /// The observation it is based on, as `screen_observe` or the last `desktop_act` named it.
    pub obs: String,
    /// An element's number in that observation, for `press`, `focus` and `type`.
    pub element: Option<u32>,
    /// `[x, y]` in that observation's image pixels.
    pub at: Option<[f32; 2]>,
    /// For `drag`: where it ends, in the same pixels.
    pub to: Option<[f32; 2]>,
    /// For `click`, `drag` and `hold`: what is there, as it reads on screen, such as `Send`.
    /// Without it the user may be asked first.
    pub target: Option<String>,
    /// For `click`, `drag` and `hold` (default `left` for the first two).
    pub button: Option<ButtonName>,
    /// For `click`: 1 to 3 (default 1).
    pub clicks: Option<u8>,
    /// For `scroll`.
    pub direction: Option<DirectionName>,
    /// For `scroll`: 1 to 50 notches (default 3).
    pub amount: Option<u32>,
    /// For `type`.
    pub text: Option<String>,
    /// For `key` and `hold`: a chord such as `ctrl+l`, `Return` or `shift`.
    pub keys: Option<String>,
    /// For `hold`: at most 1000 (default 250).
    pub hold_ms: Option<u32>,
}

/// One canonical name per key, so a policy that knows `ctrl` also knows `Control_L`.
fn canonical(key: &str) -> String {
    let lower = key.trim().to_ascii_lowercase();
    let name = match lower.strip_prefix("key_").unwrap_or(&lower) {
        "ctrl" | "control" | "control_l" | "control_r" | "ctrl_l" | "leftctrl" | "rightctrl" => "ctrl",
        "shift" | "shift_l" | "shift_r" | "leftshift" | "rightshift" => "shift",
        "alt" | "alt_l" | "alt_r" | "mod1" | "leftalt" => "alt",
        "super" | "super_l" | "super_r" | "meta" | "meta_l" | "mod4" | "win" | "logo" | "leftmeta" => "super",
        "enter" | "return" | "kp_enter" => "return",
        "del" | "delete" => "delete",
        "esc" | "escape" => "escape",
        // The case of a lone letter is its Shift.
        _ => return key.trim().to_owned(),
    };
    name.to_owned()
}

fn chord(keys: &str) -> Result<Vec<String>, String> {
    if keys.trim() == "+" {
        return Ok(vec!["+".to_owned()]);
    }
    let keys: Vec<String> = keys.split('+').map(canonical).collect();
    if keys.iter().any(String::is_empty) {
        return Err("`keys` has an empty key; write `plus` for +".to_owned());
    }
    Ok(keys)
}

impl ActArgs {
    /// The action, its positions still in image pixels.
    ///
    /// # Errors
    ///
    /// Names the field that is missing, stray or out of bounds.
    pub fn action(&self) -> Result<Action, String> {
        use ActVerb as V;
        let verb = self.action;
        let on_element = matches!(verb, V::Press | V::Focus) || (verb == V::Type && self.element.is_some());
        let takes = [
            ("element", self.element.is_some(), on_element),
            ("at", self.at.is_some(), matches!(verb, V::Move | V::Click | V::Drag | V::Scroll)),
            ("to", self.to.is_some(), verb == V::Drag),
            ("target", self.target.is_some(), matches!(verb, V::Click | V::Drag | V::Hold)),
            ("button", self.button.is_some(), matches!(verb, V::Click | V::Drag | V::Hold)),
            ("clicks", self.clicks.is_some(), verb == V::Click),
            ("direction", self.direction.is_some(), verb == V::Scroll),
            ("amount", self.amount.is_some(), verb == V::Scroll),
            ("text", self.text.is_some(), verb == V::Type),
            ("keys", self.keys.is_some(), matches!(verb, V::Key | V::Hold)),
            ("hold_ms", self.hold_ms.is_some(), verb == V::Hold),
        ];
        if let Some((field, ..)) = takes.iter().find(|(_, given, taken)| *given && !taken) {
            return Err(format!("this action takes no `{field}`"));
        }
        let need = |field: &str| format!("this action needs `{field}`");
        let point = |at: Option<[f32; 2]>, field: &str| {
            let at = at.ok_or_else(|| need(field))?;
            if at.iter().all(|v| v.is_finite() && *v >= 0.0) {
                Ok(at)
            } else {
                Err(format!("`{field}` is not a position in the image"))
            }
        };
        let within = |value: u32, max: u32, field: &str| {
            if (1..=max).contains(&value) {
                Ok(value)
            } else {
                Err(format!("`{field}` must be 1 to {max}"))
            }
        };
        let element = || self.element.ok_or_else(|| need("element"));
        let button = self.button.map(MouseButton::from);
        let text = || {
            let text = self.text.clone().ok_or_else(|| need("text"))?;
            match text.chars().count() {
                0 => Err("`text` is empty".to_owned()),
                n if n > MAX_TEXT => Err(format!("`text` is over {MAX_TEXT} characters")),
                _ => Ok(text),
            }
        };
        Ok(match verb {
            V::Press => Action::ElementPress { element: element()? },
            V::Focus => Action::ElementFocus { element: element()? },
            V::Type => match self.element {
                Some(element) => Action::ElementType { element, text: text()? },
                None => Action::Type { text: text()? },
            },
            V::Move => {
                let [x, y] = point(self.at, "at")?;
                Action::Move { x, y }
            }
            V::Click => {
                let [x, y] = point(self.at, "at")?;
                let clicks = within(self.clicks.unwrap_or(1).into(), 3, "clicks")? as u8;
                let button = button.unwrap_or(MouseButton::Left);
                Action::Click { x, y, button, clicks }
            }
            V::Drag => Action::Drag {
                from: point(self.at, "at")?,
                to: point(self.to, "to")?,
                button: button.unwrap_or(MouseButton::Left),
            },
            V::Scroll => {
                let [x, y] = point(self.at, "at")?;
                let direction = self.direction.ok_or_else(|| need("direction"))?.into();
                let amount = within(self.amount.unwrap_or(3), 50, "amount")?;
                Action::Scroll { x, y, direction, amount }
            }
            V::Key => Action::Key {
                keys: chord(self.keys.as_deref().ok_or_else(|| need("keys"))?)?,
            },
            V::Hold => {
                if self.keys.is_none() && button.is_none() {
                    return Err(need("keys` or `button"));
                }
                let hold_ms = self.hold_ms.unwrap_or(HOLD_DEFAULT_MS);
                if hold_ms > HOLD_MAX_MS {
                    return Err(format!("`hold_ms` is over the {HOLD_MAX_MS} ms cap"));
                }
                let keys = self.keys.as_deref().map(chord).transpose()?.unwrap_or_default();
                Action::Hold { keys, button, hold_ms }
            }
        })
    }
}

/// An image position as the compositor's global logical one.
pub fn to_global(stamp: &ObservationStamp, [x, y]: [f32; 2]) -> Result<[f32; 2], String> {
    let [w, h] = stamp.raster.map(|v| v as f32);
    if w <= 0.0 || h <= 0.0 {
        return Err("that observation has no image; observe a monitor or window".to_owned());
    }
    if x < 0.0 || y < 0.0 || x >= w || y >= h {
        return Err(format!("[{x}, {y}] is outside the {w}x{h} image"));
    }
    let source = stamp.source;
    Ok([source.x + x * source.w / w, source.y + y * source.h / h])
}

/// `action` with its positions made global.
pub fn globalize(action: Action, stamp: &ObservationStamp) -> Result<Action, String> {
    let at = |x, y| to_global(stamp, [x, y]);
    Ok(match action {
        Action::Move { x, y } => {
            let [x, y] = at(x, y)?;
            Action::Move { x, y }
        }
        Action::Click { x, y, button, clicks } => {
            let [x, y] = at(x, y)?;
            Action::Click { x, y, button, clicks }
        }
        Action::Drag { from, to, button } => Action::Drag {
            from: to_global(stamp, from)?,
            to: to_global(stamp, to)?,
            button,
        },
        Action::Scroll { x, y, direction, amount } => {
            let [x, y] = at(x, y)?;
            Action::Scroll { x, y, direction, amount }
        }
        other => other,
    })
}

/// What `overlay_draw` does.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DrawVerb {
    /// Circle `at` with `radius`.
    Circle,
    /// An arrow from `at` to `to`.
    Arrow,
    /// Highlight the box `at` of `size`.
    Highlight,
    /// Outline the box `at` of `size`.
    Rect,
    /// Write `text` at `at`.
    Label,
    /// Remove the drawing `id`, or all of them.
    Clear,
    /// Say `text` in the companion's bubble.
    Say,
    /// Fly the companion to `at`.
    CompanionMove,
}

/// Arguments of `overlay_draw`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct DrawArgs {
    /// What to draw or do.
    pub action: DrawVerb,
    /// The observation whose image pixels `at`, `to`, `size` and `radius` are in. Without it
    /// they are global logical pixels.
    pub obs: Option<String>,
    /// A name for the drawing, to replace or clear it by.
    pub id: Option<String>,
    /// `[x, y]`.
    pub at: Option<[f32; 2]>,
    /// For `arrow`: its head.
    pub to: Option<[f32; 2]>,
    /// For `highlight` and `rect`: `[width, height]`.
    pub size: Option<[f32; 2]>,
    /// For `circle` (default 40).
    pub radius: Option<f32>,
    /// For `label` and `say`: at most 500 characters.
    pub text: Option<String>,
    /// `[r, g, b, a]` (default a warm orange).
    pub color: Option<[u8; 4]>,
    /// How long it stays, in milliseconds (default 8000, at most 60000).
    pub ttl_ms: Option<u32>,
}

impl DrawArgs {
    /// The message for the overlay; `unnamed` names a drawing without an `id`.
    pub fn message(&self, stamp: Option<&ObservationStamp>, unnamed: &str) -> Result<PluginToHud, String> {
        let need = |field: &str| format!("this action needs `{field}`");
        let finite = |v: [f32; 2]| v.iter().all(|v| v.is_finite() && v.abs() < 100_000.0);
        let place = |at: Option<[f32; 2]>, field: &str| {
            let at = at.filter(|at| finite(*at)).ok_or_else(|| need(field))?;
            stamp.map_or(Ok(at), |stamp| to_global(stamp, at))
        };
        let ratio = stamp.map_or(1.0, |s| s.source.w / (s.raster[0].max(1) as f32));
        let text = || {
            let text = self.text.as_deref().map(crate::policy::plain).unwrap_or_default();
            match text.chars().count() {
                0 => Err(need("text")),
                n if n > 500 => Err("`text` is over 500 characters".to_owned()),
                _ => Ok(text),
            }
        };
        let ttl_ms = Some(self.ttl_ms.unwrap_or(8_000).clamp(1, 60_000));
        let boxed = || {
            let [x, y] = place(self.at, "at")?;
            let [w, h] = self
                .size
                .filter(|size| finite(*size) && size.iter().all(|v| *v > 0.0))
                .ok_or_else(|| need("size"))?;
            Ok::<_, String>(Rect { x, y, w: w * ratio, h: h * ratio })
        };
        let shape = match self.action {
            DrawVerb::Circle => {
                let [cx, cy] = place(self.at, "at")?;
                let r = self.radius.unwrap_or(40.0);
                if !(r.is_finite() && (1.0..=5_000.0).contains(&r)) {
                    return Err("`radius` must be 1 to 5000".to_owned());
                }
                Shape::Circle { cx, cy, r: r * ratio }
            }
            DrawVerb::Arrow => Shape::Arrow {
                from: place(self.at, "at")?,
                to: place(self.to, "to")?,
            },
            DrawVerb::Highlight => Shape::Highlight { rect: boxed()? },
            DrawVerb::Rect => Shape::Rect { rect: boxed()? },
            DrawVerb::Label => Shape::Label { at: place(self.at, "at")?, text: text()? },
            DrawVerb::Clear => return Ok(PluginToHud::ClearInk { id: self.id.clone() }),
            DrawVerb::Say => return Ok(PluginToHud::Say { text: text()?, ttl_ms }),
            DrawVerb::CompanionMove => {
                let [x, y] = place(self.at, "at")?;
                let monitor = stamp.map(|stamp| stamp.monitor.clone());
                return Ok(PluginToHud::MoveTo { x, y, monitor, ripple: false });
            }
        };
        Ok(PluginToHud::Draw {
            id: self.id.clone().unwrap_or_else(|| unnamed.to_owned()),
            shape,
            color: Rgba(self.color.unwrap_or([255, 140, 60, 235])),
            ttl_ms,
            clip: None,
        })
    }
}

//! What an agent can do on a desktop, its own or the person's. Each act answers with the screen as
//! it settled.

use std::fmt::Display;
use std::ops::RangeInclusive;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_harness::prelude::*;
use rig_harness::rig_core::message::{ImageMediaType, ToolResultContent};
use rig_harness::rig_core::tool::ToolOutput;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::input::{Button, Input, chord};
use crate::screen::{Screen, lock, rows, shown_size, within_picture};

/// A window that is open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: u64,
    pub app: String,
    pub title: String,
    pub focused: bool,
}

/// A desktop to act on.
pub trait Place {
    fn screen(&self) -> &Screen;
    fn input(&self) -> &Mutex<Input>;
    fn windows(&self) -> Result<Vec<Window>, String>;
    /// Brings a window to the front.
    fn focus(&self, id: u64) -> Result<(), String>;
    /// Starts `argv`, and returns once there is a new window. Without one, says so once the program
    /// ended or `limit` passed.
    fn open(&self, argv: &[String], limit: Duration) -> Result<Option<String>, String>;
}

/// The last whole picture an agent got, and where the mouse was in it.
pub struct Seen {
    pixels: Vec<u8>,
    mouse: [u32; 2],
}

/// The reply of an agent that last pointed at something.
#[derive(Default)]
pub struct Pointed(Option<CallRef>);

impl Pointed {
    /// Why the call `args` at `place` in its reply may not go on: it points, and another of that
    /// reply did, so what it points at was never seen.
    pub fn refuses(&mut self, args: &ActArgs, place: Option<CallRef>) -> Option<&'static str> {
        if !args.points() {
            return None;
        }
        let same = |a: CallRef, b: CallRef| a.reply == b.reply && a.index != b.index;
        if self.0.zip(place).is_some_and(|(last, now)| same(last, now)) {
            return Some(
                "only one click, drag, move or scroll fits in a reply: see what the first did",
            );
        }
        self.0 = place;
        None
    }
}

/// What a desktop's tool does.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Act {
    /// Start the program `argv`. A virtual desktop starts with it, or empty without one.
    Open,
    /// Only look.
    Look,
    /// Click `button` at `at`, `clicks` times.
    Click,
    /// Move the mouse to `at`.
    Move,
    /// Drag from `at` to `to`.
    Drag,
    /// Scroll by `amount` notches at `at`.
    Scroll,
    /// Type `text` where the focus is.
    Type,
    /// Press the chord `keys`.
    Key,
    /// Bring `window` to the front.
    Focus,
    /// Do `steps` one after the other, for when the later ones do not depend on what the first show.
    Steps,
    /// End the virtual desktop and every program on it.
    Close,
}

/// A mouse button.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ButtonName {
    Left,
    Right,
    Middle,
}

/// Arguments of a desktop's tool.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ActArgs {
    /// What to do.
    pub action: Act,
    /// For `open`: a program and its arguments, such as `["firefox", "https://example.org"]`. No shell. For a
    /// virtual desktop it may be left out.
    pub argv: Option<Vec<String>>,
    /// `[x, y]` in the picture.
    pub at: Option<[u32; 2]>,
    /// For `drag`: where it ends.
    pub to: Option<[u32; 2]>,
    /// For `click` (default `left`).
    pub button: Option<ButtonName>,
    /// For `click`: 1 to 3 (default 1).
    pub clicks: Option<u32>,
    /// For `scroll`: notches down, or up when negative, at most 50 (default 3).
    pub amount: Option<i32>,
    /// For `type`.
    pub text: Option<String>,
    /// For `key`: such as `ctrl+l`, `Return` or, for two at once, `w+d`.
    pub keys: Option<String>,
    /// For `key`: how long it is down, 1 to 5000 (default 50). For `type`: each character, 0 to 100
    /// (default 0, which games miss: give them 50).
    pub hold_ms: Option<u64>,
    /// For `click`, `drag`, `move` and `scroll`: keys held down meanwhile, such as `ctrl` or `space`.
    pub hold: Option<String>,
    /// For `focus`: a window's number.
    pub window: Option<u64>,
    /// For `look`: only this `[x, y, width, height]`, enlarged. Places stay those of the whole picture.
    pub region: Option<[u32; 4]>,
    /// For `steps`: 1 to 5 of them. They stop early if another window comes to the front.
    pub steps: Option<Vec<Step>>,
    /// Wait this long before the picture, at most 10000, on top of the usual moment.
    pub wait_ms: Option<u64>,
}

/// One of `steps`: an act on the open windows, its fields as in a call of its own.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Step {
    /// `click`, `move`, `drag`, `scroll`, `type`, `key`, `focus` or `look`.
    pub action: Act,
    pub at: Option<[u32; 2]>,
    pub to: Option<[u32; 2]>,
    pub button: Option<ButtonName>,
    pub clicks: Option<u32>,
    pub amount: Option<i32>,
    pub text: Option<String>,
    pub keys: Option<String>,
    pub hold_ms: Option<u64>,
    pub hold: Option<String>,
    pub window: Option<u64>,
    pub wait_ms: Option<u64>,
    /// Stop before this step unless this `[x, y, width, height]` still looks as in the last picture you got.
    pub unchanged: Option<[u32; 4]>,
}

impl ActArgs {
    /// Its own act, as a step.
    fn step(&self) -> Step {
        let args = self.clone();
        Step {
            action: args.action,
            at: args.at,
            to: args.to,
            button: args.button,
            clicks: args.clicks,
            amount: args.amount,
            text: args.text,
            keys: args.keys,
            hold_ms: args.hold_ms,
            hold: args.hold,
            window: args.window,
            wait_ms: args.wait_ms,
            unchanged: None,
        }
    }

    /// Whether it goes to a place in the last picture.
    fn points(&self) -> bool {
        let steps = self.steps.iter().flatten().map(|step| step.action);
        steps.chain([self.action]).any(Act::points)
    }
}

impl Act {
    /// Whether it goes to a place in the last picture.
    fn points(self) -> bool {
        matches!(self, Self::Click | Self::Move | Self::Drag | Self::Scroll)
    }
}

fn needed<T>(value: Option<T>, name: &str) -> Result<T, String> {
    value.ok_or_else(|| format!("this action needs `{name}`"))
}

/// A place the picture has.
fn spot(at: Option<[u32; 2]>, name: &str, [width, height]: [u32; 2]) -> Result<[u32; 2], String> {
    let [x, y] = needed(at, name)?;
    if x < width && y < height {
        Ok([x, y])
    } else {
        Err(format!(
            "[{x}, {y}] is outside the {width}x{height} picture"
        ))
    }
}

/// Carries out `args` on `place`. `seen` is what this agent saw last there, and `by` goes into the
/// answer.
pub fn answer(
    place: &dyn Place,
    args: &ActArgs,
    seen: &Mutex<Option<Seen>>,
    by: &str,
) -> Result<ToolOutput, String> {
    let program = args.argv.as_ref().filter(|argv| !argv.is_empty());
    let since = place.screen().picture()?.count;
    let mut note = String::new();
    match args.action {
        Act::Open => {
            if let Some(argv) = program
                && let Some(said) = place.open(argv, Duration::from_secs(10))?
            {
                note = format!("; {said}");
            }
        }
        Act::Steps => {
            let steps = args.steps.as_deref().unwrap_or_default();
            if !(1..=5).contains(&steps.len()) {
                return Err("`steps` takes 1 to 5 of them".to_owned());
            }
            note = follow(place, steps, lock(seen).as_ref())?;
        }
        _ => perform(place, &args.step())?,
    }
    wait(args.wait_ms)?;
    // Only looked at, the screen need not change first.
    let looks = match args.action {
        Act::Look => true,
        Act::Open => program.is_none(),
        _ => false,
    };
    let picture = place.screen().settled(if looks { 0 } else { since })?;
    let [width, height] = shown_size(picture.size);
    let (pixels, size) = match args.region.filter(|_| args.action == Act::Look) {
        Some(region) => {
            let (pixels, size, times) = picture.closer(region)?;
            note = format!(
                "; only {region:?} of it, {times} times as large. Places stay those of the whole"
            );
            (pixels, size)
        }
        None => {
            let (pixels, size) = picture.shown();
            // What a step may ask to be unchanged is what the agent saw whole.
            let mouse = lock(place.input()).at;
            *lock(seen) = Some(Seen {
                pixels: pixels.clone(),
                mouse,
            });
            (pixels, size)
        }
    };
    let mut said = format!("{width}x{height}{by}{note}. Windows:");
    let windows = place.windows()?;
    if windows.is_empty() {
        said.push_str(" none");
    }
    for window in windows {
        let front = if window.focused { ", in front" } else { "" };
        said.push_str(&format!(
            "\n#{} {} “{}”{front}",
            window.id, window.app, window.title
        ));
    }
    ToolOutput::content(vec![
        ToolResultContent::text(said),
        ToolResultContent::image_base64(
            STANDARD.encode(png(&pixels, size)?),
            Some(ImageMediaType::PNG),
            None,
        ),
    ])
    .map_err(|why| why.to_string())
}

fn wait(ms: Option<u64>) -> Result<(), String> {
    let ms = within(ms, 0, 0..=10_000, "wait_ms")?;
    thread::sleep(Duration::from_millis(ms));
    Ok(())
}

/// `value` or `usual`, refused outside `range` rather than quietly changed.
fn within<T: PartialOrd + Display>(
    value: Option<T>,
    usual: T,
    range: RangeInclusive<T>,
    name: &str,
) -> Result<T, String> {
    let value = value.unwrap_or(usual);
    if range.contains(&value) {
        Ok(value)
    } else {
        let (least, most) = (range.start(), range.end());
        Err(format!("`{name}` is {value}, not {least} to {most}"))
    }
}

/// Does `steps` until one should not or cannot be done; what became of them. `seen` is what the
/// agent chose them by.
fn follow(place: &dyn Place, steps: &[Step], seen: Option<&Seen>) -> Result<String, String> {
    let in_front = || {
        let windows = place.windows()?;
        Ok::<_, String>(
            windows
                .iter()
                .find(|window| window.focused)
                .map(|window| window.id),
        )
    };
    let mut front = in_front()?;
    for (done, step) in steps.iter().enumerate() {
        let stopped = |why: &str| Ok(format!("; stopped before step {}: {why}", done + 1));
        if in_front()? != front {
            return stopped("another window came to the front");
        }
        if let Some(area) = step.unchanged {
            let now = place.screen().picture()?;
            let mouse = lock(place.input()).at;
            let (now, size) = now.shown();
            let same =
                seen.map(|then| unchanged([&then.pixels, &now], size, area, [then.mouse, mouse]));
            match same {
                Some(Ok(true)) => {}
                Some(Err(why)) => return stopped(&why),
                _ => return stopped(&format!("{area:?} looks different now")),
            }
        }
        let since = place.screen().picture()?.count;
        if let Err(why) = perform(place, step).and_then(|()| wait(step.wait_ms)) {
            return stopped(&why);
        }
        if step.action != Act::Look {
            place.screen().settled(since)?;
        }
        if step.action == Act::Focus {
            front = in_front()?;
        }
    }
    Ok(format!("; did all {} steps", steps.len()))
}

/// Does one act on the open windows.
fn perform(place: &dyn Place, step: &Step) -> Result<(), String> {
    let size = shown_size(place.screen().picture()?.size);
    let held = step.hold.as_deref().map(chord).transpose()?;
    let held = held.unwrap_or_default();
    let mut input = lock(place.input());
    match step.action {
        Act::Look => Ok(()),
        Act::Click => {
            let at = spot(step.at, "at", size)?;
            let button = match step.button.unwrap_or(ButtonName::Left) {
                ButtonName::Left => Button::Left,
                ButtonName::Right => Button::Right,
                ButtonName::Middle => Button::Middle,
            };
            let times = within(step.clicks, 1, 1..=3, "clicks")?;
            input.acting(|input| input.holding(&held, |input| input.click(at, button, times)))
        }
        Act::Move => {
            let at = spot(step.at, "at", size)?;
            input.acting(|input| input.holding(&held, |input| input.move_to(at)))
        }
        Act::Drag => {
            let (from, to) = (spot(step.at, "at", size)?, spot(step.to, "to", size)?);
            input.acting(|input| input.holding(&held, |input| input.drag(from, to)))
        }
        Act::Scroll => {
            let at = spot(step.at, "at", size)?;
            let notches = within(step.amount, 3, -50..=50, "amount")?;
            input.acting(|input| input.holding(&held, |input| input.scroll(at, notches)))
        }
        Act::Type => {
            let text = needed(step.text.as_deref().filter(|text| !text.is_empty()), "text")?;
            let ms = within(step.hold_ms, 0, 0..=100, "hold_ms")?;
            input.acting(|input| input.type_text(text, ms))
        }
        Act::Key => {
            let keys = chord(needed(step.keys.as_deref(), "keys")?)?;
            // Three frames of a game, so that it sees the key down.
            let ms = within(step.hold_ms, 50, 1..=5_000, "hold_ms")?;
            input.acting(|input| input.press(&keys, ms))
        }
        Act::Focus => place.focus(needed(step.window, "window")?),
        Act::Open | Act::Close | Act::Steps => Err("that is no step".to_owned()),
    }
}

/// Whether `area` looks the same in two pictures, but for the mouse, which was at `mice`.
pub fn unchanged(
    [then, now]: [&[u8]; 2],
    size: [u32; 2],
    area: [u32; 4],
    mice: [[u32; 2]; 2],
) -> Result<bool, String> {
    within_picture(area, size)?;
    let [left, top, ..] = area;
    let rows = |pixels| rows(pixels, size[0], area);
    // A mouse's picture is around its place, most of it below and to the right.
    let hidden = |x: u32, y: u32| {
        let near = |at: u32, mouse: u32| at + 12 >= mouse && at <= mouse + 28;
        mice.iter()
            .any(|[across, down]| near(x, *across) && near(y, *down))
    };
    let (mut looked, mut differ) = (0_u32, 0_u32);
    for ((then, now), y) in rows(then).zip(rows(now)).zip(top..) {
        for ((then, now), x) in then.iter().zip(now).zip(left..) {
            if !hidden(x, y) {
                looked += 1;
                differ += u32::from(
                    then.iter()
                        .zip(now)
                        .any(|(then, now)| then.abs_diff(*now) > 16),
                );
            }
        }
    }
    // One in fifty may differ, as a blinking caret does.
    Ok(differ * 50 <= looked)
}

/// Blue, green, red and alpha `pixels` as a PNG file.
pub fn png(pixels: &[u8], [width, height]: [u32; 2]) -> Result<Vec<u8>, String> {
    let rgb: Vec<u8> = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[blue, green, red, _]| [red, green, blue])
        .collect();
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|why| why.to_string())?;
    writer
        .write_image_data(&rgb)
        .map_err(|why| why.to_string())?;
    writer.finish().map_err(|why| why.to_string())?;
    Ok(file)
}

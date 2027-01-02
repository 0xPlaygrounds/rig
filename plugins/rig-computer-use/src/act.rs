//! What an agent can do on a desktop, its own or the person's. Each act answers with the screen as
//! it settled.

use std::fmt::Display;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_harness::rig_core::message::{ImageMediaType, ToolResultContent};
use rig_harness::rig_core::tool::ToolOutput;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::desk::{Desk, Monitor, Place, Window, open};
use crate::input::{Button, chord};
use crate::screen::{Picture, Shot, Wait, lock, png, rows, shown_size, within_picture};

/// How many steps one call may have.
const MOST_STEPS: usize = 10;

/// The last whole picture an agent got, and where the mouse was in it.
pub struct Seen {
    shot: Arc<Shot>,
    mouse: [u32; 2],
    /// The screen it was of.
    monitor: Option<Monitor>,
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
    /// `computer`: release control only. `virtual_desktop`: end the desktop and all its programs.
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
    /// For `look`: another screen, by its name.
    pub screen: Option<String>,
    /// For `look`: only this `[x, y, width, height]`, enlarged. Places stay those of the whole picture.
    pub region: Option<[u32; 4]>,
    /// For `steps`: 1 to 10 of them. They stop early if another window comes to the front.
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
    pub fn points(&self) -> bool {
        let steps = self.steps.iter().flatten().map(|step| step.action);
        steps.chain([self.action]).any(Act::points)
    }
}

impl Step {
    /// How long its answer is waited for.
    fn wait(&self) -> Wait {
        let enters = |keys: &str| {
            let keys = keys.to_lowercase();
            keys.contains("return") || keys.contains("enter")
        };
        let loads = match self.action {
            Act::Open | Act::Click => true,
            Act::Type => self.enters(),
            Act::Key => self.keys.as_deref().is_some_and(enters),
            _ => false,
        };
        if loads { Wait::LONG } else { Wait::SHORT }
    }

    /// Whether it types to the end of a line.
    fn enters(&self) -> bool {
        self.text.as_deref().is_some_and(|text| text.contains('\n'))
    }
}

impl Act {
    /// Whether it goes to a place in the last picture.
    fn points(self) -> bool {
        matches!(self, Self::Click | Self::Move | Self::Drag | Self::Scroll)
    }

    /// Whether it is for the window in front, wherever that is.
    fn goes_to_front(self) -> bool {
        matches!(self, Self::Focus | Self::Type | Self::Key)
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
    let desk = place.desk();
    let program = args.argv.as_ref().filter(|argv| !argv.is_empty());
    let mut note = desk.stay()?.unwrap_or_default();
    let mut since = desk.screen.picture()?.count;
    match args.action {
        Act::Open => {
            if let Some(argv) = program
                && let Some(said) = open(place, argv)?
            {
                note.push_str(&format!("; {said}"));
            }
        }
        Act::Look => {
            if let Some(name) = &args.screen {
                let (all, on) = desk.monitors()?;
                if all.is_empty() {
                    return Err("there is only the one screen here".to_owned());
                }
                let names: Vec<_> = all.iter().map(|it| it.name.as_str()).collect();
                let found = all.iter().find(|it| it.name.eq_ignore_ascii_case(name));
                let found = found.ok_or_else(|| {
                    format!("there is no screen `{name}`, only {}", names.join(" and "))
                })?;
                if found.id != on {
                    desk.turn_to(found)?;
                }
            }
        }
        Act::Steps => {
            let steps = args.steps.as_deref().unwrap_or_default();
            if !(1..=MOST_STEPS).contains(&steps.len()) {
                return Err(format!("`steps` takes 1 to {MOST_STEPS} of them"));
            }
            let (said, from) = follow(desk, steps, lock(seen).as_ref())?;
            note.push_str(&said);
            since = from;
        }
        _ => perform(desk, &args.step(), lock(seen).as_ref())?,
    }
    wait(args.wait_ms)?;
    if args.screen.is_none() {
        desk.follow_front(args.action.goes_to_front())?;
    }
    desk.catch_up()?;
    // Only looked at, the screen need not change first.
    let looks = match args.action {
        Act::Look => true,
        Act::Open => program.is_none(),
        _ => false,
    };
    let since = if looks { 0 } else { since };
    // What an act is still followed by, such as a program that starts or a wait, counts as its end.
    let done = match args.action {
        Act::Look | Act::Open => Instant::now(),
        _ => lock(&desk.input).done,
    };
    let last = args.steps.as_deref().and_then(<[Step]>::last);
    let wait = last.map_or_else(|| args.step().wait(), Step::wait);
    if args.screen.is_none() && desk.monitors()?.0.len() > 1 {
        // What opens can come to the front only now.
        desk.screen.settled(since, done, wait)?;
        desk.follow_front(args.action.goes_to_front())?;
    }
    let (file, [width, height]) = match args.region.filter(|_| args.action == Act::Look) {
        Some(region) => {
            let picture = desk.screen.settled(since, done, wait)?;
            let (pixels, size, times) = picture.closer(region)?;
            note.push_str(&format!(
                "; only {region:?} of it, {times} times as large. Places stay those of the whole"
            ));
            (png(&pixels, size)?, shown_size(picture.size))
        }
        None => {
            let shot = desk.screen.shot(since, done, wait)?;
            if !looks && shot.count == since {
                note.push_str("; nothing on the screen changed");
            }
            let answer = (shot.file.clone(), shot.size);
            // What a step may ask to be unchanged is what the agent saw whole.
            let mouse = lock(&desk.input).at;
            let monitor = desk.monitor()?;
            *lock(seen) = Some(Seen {
                shot,
                mouse,
                monitor,
            });
            answer
        }
    };
    let tool = place.tool_name();
    let windows = desk.windows()?;
    let front = windows.iter().find(|window| window.focused);
    // One that came at the last moment is followed the next time.
    let on = desk.screen.picture()?.on;
    let seen = |window: &&Window| window.on.is_empty() || window.on.contains(&on);
    if args.screen.is_some() || front.is_none_or(|window| seen(&window)) {
        *lock(&desk.front) = front.map(|window| window.id);
    }
    let (here, others) = desk.screens(front)?;
    let mut said = format!("{tool}: {width}x{height}{here}{by}{note}{others}. Windows:");
    if windows.is_empty() {
        said.push_str(" none");
    }
    for window in windows {
        let front = if window.focused { ", in front" } else { "" };
        let place = desk.place(&window)?;
        said.push_str(&format!(
            "\n#{} {} “{}”{place}{front}",
            window.id, window.app, window.title
        ));
    }
    ToolOutput::content(vec![
        ToolResultContent::text(said),
        ToolResultContent::image_base64(STANDARD.encode(&file), Some(ImageMediaType::PNG), None),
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

/// Does `steps` until one should not or cannot be done; what became of them, and the picture before
/// the last. `seen` is what the agent chose them by.
fn follow(desk: &Desk, steps: &[Step], seen: Option<&Seen>) -> Result<(String, u64), String> {
    let mut front = in_front(desk)?;
    let mut since = desk.screen.picture()?.count;
    for (done, step) in steps.iter().enumerate() {
        let stopped = |why: &str| Ok((format!("; stopped before step {}: {why}", done + 1), since));
        if in_front(desk)? != front {
            return stopped("another window came to the front");
        }
        if let Some(area) = step.unchanged {
            let now = desk.screen.picture()?;
            if let Err(why) = same_screen(desk, seen, &now) {
                return stopped(&why);
            }
            let mouse = lock(&desk.input).at;
            let (now, size) = now.shown();
            let same = seen
                .map(|then| unchanged([&then.shot.pixels, &now], size, area, [then.mouse, mouse]));
            match same {
                Some(Ok(true)) => {}
                Some(Err(why)) => return stopped(&why),
                _ => return stopped(&format!("{area:?} looks different now")),
            }
        }
        let before = desk.screen.picture()?.count;
        if let Err(why) = perform(desk, step, seen).and_then(|()| wait(step.wait_ms)) {
            return stopped(&why);
        }
        since = before;
        // The last is waited for by whoever asked. Text opens no window and moves nothing a next step
        // is aimed at, unless a line of it ends.
        let quiet = match step.action {
            Act::Look => true,
            Act::Type => !step.enters(),
            _ => false,
        };
        if !quiet && done + 1 < steps.len() {
            let done = lock(&desk.input).done;
            desk.screen.settled(since, done, step.wait())?;
        }
        if step.action == Act::Focus {
            front = in_front(desk)?;
            desk.follow_front(true)?;
        }
    }
    Ok((format!("; did all {} steps", steps.len()), since))
}

/// The window in front.
fn in_front(desk: &Desk) -> Result<Option<u64>, String> {
    let windows = desk.windows()?;
    let front = windows.iter().find(|window| window.focused);
    Ok(front.map(|window| window.id))
}

/// Whether places in what the agent saw last are places on what is there now.
fn same_screen(desk: &Desk, seen: Option<&Seen>, now: &Picture) -> Result<(), String> {
    let monitor = desk.monitor()?;
    let same = |seen: &Seen| {
        seen.shot.on == now.on && seen.shot.size == shown_size(now.size) && seen.monitor == monitor
    };
    if seen.is_none_or(same) {
        return Ok(());
    }
    Err(
        "places belong to the last picture, and the screen is another one now: `look` first"
            .to_owned(),
    )
}

/// Does one act on the open windows. `seen` is what the agent chose a place by.
fn perform(desk: &Desk, step: &Step, seen: Option<&Seen>) -> Result<(), String> {
    let held = step.hold.as_deref().map(chord).transpose()?;
    let held = held.unwrap_or_default();
    // Held for all of it: no other screen comes in between.
    let mut input = lock(&desk.input);
    let now = desk.screen.picture()?;
    let size = shown_size(now.size);
    if step.action.points() {
        same_screen(desk, seen, &now)?;
        (input.size, input.area) = (size, desk.area()?);
    }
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
        Act::Focus => {
            desk.focus(needed(step.window, "window")?)?;
            input.done = Instant::now();
            Ok(())
        }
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

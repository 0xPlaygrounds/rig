//! `virtual_desktop`: what an agent does on its desktop. Each act answers with the screen as it settled.

use std::fmt::Display;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bevy::window::PrimaryWindow;
use bevy_tasks::IoTaskPool;
use rig_harness::prelude::*;
use rig_harness::rig_core::message::{ImageMediaType, ToolResultContent};
use rig_harness::rig_core::tool::ToolOutput;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::desktop::{Desktop, Drawn, Picture, SIZE, lock};
use crate::input::{Button, chord};

/// The tool's name.
pub const VIRTUAL_DESKTOP_TOOL: &str = "virtual_desktop";

const ABOUT: &str = "A virtual desktop of your own, 1280x800, for graphical programs and web browsers. It is \
    separate from the user's screen, mouse, keyboard, clipboard and browser; they can watch it. `open` starts it. \
    Every action answers with a picture of the screen once it settled, and the open windows. Windows are tabs: \
    `focus` one to see it. A click, drag, move or scroll is based on the last picture, so only one of them fits in \
    a reply; keys and text may go together, and `steps` runs a few acts whose places you can already tell. Press \
    what you see, not what you remember. If something is still \
    loading, `look` again with `wait_ms` rather than doing it twice. Programs have an empty home folder but see the \
    user's files, so give whole paths.";

/// What `virtual_desktop` does.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Act {
    /// Start the desktop if it is not running, and the program `argv` on it if there is one.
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
    /// End the desktop and every program on it.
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

/// Arguments of `virtual_desktop`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct DesktopArgs {
    /// What to do.
    pub action: Act,
    /// For `open`: a program and its arguments, such as `["firefox", "https://example.org"]`. No shell. Left
    /// out, the desktop opens empty, or stays as it is.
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

impl DesktopArgs {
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

/// Where an agent's desktop is, once it runs.
#[derive(Clone, Default)]
pub struct Slot(Arc<Inner>);

#[derive(Default)]
struct Inner {
    /// Held for a whole call, so an agent's calls take turns.
    turn: Mutex<()>,
    /// Held only to read or replace it, so it is watched while a call acts.
    desktop: Mutex<Option<Arc<Desktop>>>,
    /// The last whole picture the agent got, and where the mouse was in it.
    seen: Mutex<Option<(Picture, [u32; 2])>>,
}

impl Slot {
    /// The desktop, if there is one.
    pub fn running(&self) -> Option<Arc<Desktop>> {
        lock(&self.0.desktop).clone()
    }
}

/// An agent's desktop. It ends with the agent.
#[derive(Component, Default)]
pub struct AgentDesktop {
    pub slot: Slot,
    /// The reply that last pointed at something.
    pointed: Option<CallRef>,
}

pub fn add(app: &mut App) {
    let options = ToolOptions {
        // In the order the reply has them: text goes where the click before it put the focus.
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    app.add_open_tool(VIRTUAL_DESKTOP_TOOL, ABOUT, options, on_call);
}

fn on_call(
    called: On<ToolCalled<DesktopArgs>>,
    places: Query<&InReply>,
    mut desktops: Query<&mut AgentDesktop>,
    wake: Res<Wake>,
    windows: Query<(), With<PrimaryWindow>>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let args = called.args.clone();
    let place = places.get(called.call).ok().map(InReply::at);
    let mut fresh = AgentDesktop::default();
    let mut existing = desktops.get_mut(called.agent).ok();
    let theirs = existing.as_deref_mut().unwrap_or(&mut fresh);
    if args.points() {
        let same = |a: CallRef, b: CallRef| a.reply == b.reply && a.index != b.index;
        if let (Some(last), Some(now)) = (theirs.pointed, place)
            && same(last, now)
        {
            if let Ok(mut decision) = decisions.get_mut(called.call) {
                let why =
                    "only one click, drag, move or scroll fits in a reply: see what the first did";
                decision.decide(
                    Decider::plugin("rig-virtual-desktop"),
                    Outcome::refused(why),
                );
            }
            return;
        }
        theirs.pointed = place;
    }
    let slot = theirs.slot.clone();
    if existing.is_none() {
        commands.entity(called.agent).insert(fresh);
    }
    // Without a window nobody sees the pictures, so none wakes the app.
    let waker = (!windows.is_empty()).then(|| wake.clone());
    let task = async move {
        let work = move || act(&slot, &args, waker).map_err(ToolExecutionError::other);
        match blocking(work).await {
            Ok(output) => ToolResult::success(output),
            Err(error) => ToolResult::failed(error),
        }
    };
    let running = Running::answering(IoTaskPool::get(), &wake, task);
    // A nudge would send the agent on before it saw what it did.
    commands.entity(called.call).insert((running, Foreground));
}

fn needed<T>(value: Option<T>, name: &str) -> Result<T, String> {
    value.ok_or_else(|| format!("this action needs `{name}`"))
}

/// A place the picture has.
fn place(at: Option<[u32; 2]>, name: &str) -> Result<[u32; 2], String> {
    let [x, y] = needed(at, name)?;
    if x < SIZE[0] && y < SIZE[1] {
        Ok([x, y])
    } else {
        Err(format!(
            "[{x}, {y}] is outside the {}x{} picture",
            SIZE[0], SIZE[1]
        ))
    }
}

/// Carries out one call. `wake` is woken for each new picture.
pub fn act(slot: &Slot, args: &DesktopArgs, wake: Option<Wake>) -> Result<ToolOutput, String> {
    let _turn = lock(&slot.0.turn);
    let wake = move || wake.iter().for_each(Wake::wake);
    if args.action == Act::Close {
        let had = lock(&slot.0.desktop).take().is_some();
        wake();
        let said = if had {
            "The desktop is closed."
        } else {
            "No desktop was running."
        };
        return Ok(ToolOutput::text(said));
    }
    // One whose compositor died is replaced.
    let mut running = slot.running();
    let mut by = "";
    if args.action == Act::Open
        && running
            .as_ref()
            .is_none_or(|desktop| desktop.picture().is_err())
    {
        let desktop = Arc::new(Desktop::start(wake)?);
        by = match desktop.drawn {
            Drawn::Gpu => ", drawn by the graphics card",
            Drawn::Cpu => ", drawn by the processor, so 3D is slow",
        };
        running = Some(desktop);
        lock(&slot.0.desktop).clone_from(&running);
    }
    let desktop = running.ok_or("no desktop is running; `open` one first")?;
    let program = args.argv.as_ref().filter(|argv| !argv.is_empty());
    let since = desktop.picture()?.count;
    let mut note = String::new();
    match args.action {
        Act::Open => {
            if let Some(argv) = program
                && let Some(said) = desktop.open(argv, Duration::from_secs(10))?
            {
                note = format!("; {said}");
            }
            wait(args.wait_ms)?;
        }
        Act::Steps => {
            let steps = args.steps.as_deref().unwrap_or_default();
            if !(1..=5).contains(&steps.len()) {
                return Err("`steps` takes 1 to 5 of them".to_owned());
            }
            note = follow(&desktop, steps, lock(&slot.0.seen).as_ref())?;
            wait(args.wait_ms)?;
        }
        _ => {
            perform(&desktop, &args.step())?;
            wait(args.wait_ms)?;
        }
    }
    // Only looked at, the screen need not change first.
    let looks = match args.action {
        Act::Look => true,
        Act::Open => program.is_none(),
        _ => false,
    };
    let picture = desktop.settled(if looks { 0 } else { since })?;
    let (pixels, size) = match args.region.filter(|_| args.action == Act::Look) {
        Some(region) => {
            let (pixels, size, times) = enlarge(&picture.pixels, region)?;
            note = format!(
                "; only {region:?} of it, {times} times as large. Places stay those of the whole"
            );
            (pixels, size)
        }
        None => {
            // What a step may ask to be unchanged is what the agent saw whole.
            *lock(&slot.0.seen) = Some((picture.clone(), lock(&desktop.input).at));
            (picture.pixels.to_vec(), SIZE)
        }
    };
    let mut said = format!("{}x{}{by}{note}. Windows:", SIZE[0], SIZE[1]);
    let windows = desktop.windows()?;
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
fn follow(
    desktop: &Desktop,
    steps: &[Step],
    seen: Option<&(Picture, [u32; 2])>,
) -> Result<String, String> {
    let in_front = || {
        let windows = desktop.windows()?;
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
            let now = desktop.picture()?;
            let mouse = lock(&desktop.input).at;
            match seen.map(|(then, was)| unchanged(&then.pixels, &now.pixels, area, [*was, mouse]))
            {
                Some(Ok(true)) => {}
                Some(Err(why)) => return stopped(&why),
                _ => return stopped(&format!("{area:?} looks different now")),
            }
        }
        let since = desktop.picture()?.count;
        if let Err(why) = perform(desktop, step).and_then(|()| wait(step.wait_ms)) {
            return stopped(&why);
        }
        if step.action != Act::Look {
            desktop.settled(since)?;
        }
        if step.action == Act::Focus {
            front = in_front()?;
        }
    }
    Ok(format!("; did all {} steps", steps.len()))
}

/// Does one act on the open windows.
fn perform(desktop: &Desktop, step: &Step) -> Result<(), String> {
    let mut input = lock(&desktop.input);
    let held = step
        .hold
        .as_deref()
        .map(chord)
        .transpose()?
        .unwrap_or_default();
    match step.action {
        Act::Look => Ok(()),
        Act::Click => {
            let at = place(step.at, "at")?;
            let button = match step.button.unwrap_or(ButtonName::Left) {
                ButtonName::Left => Button::Left,
                ButtonName::Right => Button::Right,
                ButtonName::Middle => Button::Middle,
            };
            let times = within(step.clicks, 1, 1..=3, "clicks")?;
            input.holding(&held, |input| input.click(at, button, times))
        }
        Act::Move => {
            let at = place(step.at, "at")?;
            input.holding(&held, |input| input.move_to(at))
        }
        Act::Drag => {
            let (from, to) = (place(step.at, "at")?, place(step.to, "to")?);
            input.holding(&held, |input| input.drag(from, to))
        }
        Act::Scroll => {
            let at = place(step.at, "at")?;
            let notches = within(step.amount, 3, -50..=50, "amount")?;
            input.holding(&held, |input| input.scroll(at, notches))
        }
        Act::Type => {
            let text = needed(step.text.as_deref(), "text")?;
            input.type_text(text, within(step.hold_ms, 0, 0..=100, "hold_ms")?)
        }
        Act::Key => {
            let keys = chord(needed(step.keys.as_deref(), "keys")?)?;
            // Three frames of a game, so that it sees the key down.
            input.press(&keys, within(step.hold_ms, 50, 1..=5_000, "hold_ms")?)
        }
        Act::Focus => desktop.focus(needed(step.window, "window")?),
        Act::Open | Act::Close | Act::Steps => Err("that is no step".to_owned()),
    }
}

/// The rows of a `[x, y, width, height]` within the picture `pixels`.
fn rows(
    pixels: &[u8],
    [x, y, width, height]: [u32; 4],
) -> Result<impl Iterator<Item = &[[u8; 4]]>, String> {
    let inside = |from: u32, length: u32, most: u32| {
        length > 0 && from.checked_add(length).is_some_and(|end| end <= most)
    };
    if !(inside(x, width, SIZE[0]) && inside(y, height, SIZE[1])) {
        return Err(format!(
            "[{x}, {y}, {width}, {height}] is not inside the {}x{} picture",
            SIZE[0], SIZE[1]
        ));
    }
    let rows = pixels.as_chunks::<4>().0.chunks(SIZE[0] as usize);
    let rows = rows.skip(y as usize).take(height as usize);
    Ok(rows.filter_map(move |row| row.get(x as usize..(x + width) as usize)))
}

/// Whether `area` looks the same in two pictures, but for the mouse, which was at `mice`.
pub fn unchanged(
    then: &[u8],
    now: &[u8],
    area: [u32; 4],
    mice: [[u32; 2]; 2],
) -> Result<bool, String> {
    let [left, top, ..] = area;
    // A mouse's picture is around its place, most of it below and to the right.
    let hidden = |x: u32, y: u32| {
        let near = |at: u32, mouse: u32| at + 12 >= mouse && at <= mouse + 28;
        mice.iter()
            .any(|[across, down]| near(x, *across) && near(y, *down))
    };
    let (mut looked, mut differ) = (0_u32, 0_u32);
    for ((then, now), y) in rows(then, area)?.zip(rows(now, area)?).zip(top..) {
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

/// `region` as large as fits in a whole picture, each pixel a square: its pixels, size and factor.
pub fn enlarge(pixels: &[u8], region: [u32; 4]) -> Result<(Vec<u8>, [u32; 2], u32), String> {
    let rows = rows(pixels, region)?;
    let [.., width, height] = region;
    let times = (SIZE[0] / width).min(SIZE[1] / height).max(1);
    let repeat = times as usize;
    let mut large = Vec::new();
    for row in rows {
        let row: Vec<u8> = row
            .iter()
            .flat_map(|pixel| std::iter::repeat_n(*pixel, repeat))
            .flatten()
            .collect();
        std::iter::repeat_n(&row, repeat).for_each(|row| large.extend_from_slice(row));
    }
    Ok((large, [width * times, height * times], times))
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

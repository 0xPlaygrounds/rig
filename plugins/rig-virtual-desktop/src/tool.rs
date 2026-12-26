//! `computer`: what an agent does on its desktop. Each act answers with the screen as it settled.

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

use crate::desktop::{Desktop, Picture, SIZE, lock};
use crate::input::{Button, chord};

/// The tool's name.
pub const COMPUTER_TOOL: &str = "computer";

const ABOUT: &str = "A virtual desktop of your own, 1280x800, for graphical programs and web browsers. It is \
    separate from the user's screen, mouse, keyboard, clipboard and browser; they can watch it. `open` starts it. \
    Every action answers with a picture of the screen once it settled, and the open windows. Windows are tabs: \
    `focus` one to see it. A click, drag, move or scroll is based on the last picture, so only one of them fits in \
    a reply; keys and text may go together. Press what you see, not what you remember. If something is still \
    loading, `look` again with `wait_ms` rather than doing it twice. Programs have an empty home folder but see the \
    user's files, so give whole paths.";

/// What `computer` does.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Act {
    /// Start the program `argv`, and the desktop if it is not running.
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

/// Arguments of `computer`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ComputerArgs {
    /// What to do.
    pub action: Act,
    /// For `open`: the program and its arguments, such as `["firefox", "https://example.org"]`. No shell.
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
    /// For `key`: such as `ctrl+l`, `Return` or `alt+F4`.
    pub keys: Option<String>,
    /// For `focus`: a window's number.
    pub window: Option<u64>,
    /// Wait this long before the picture, at most 10000, on top of the usual moment.
    pub wait_ms: Option<u64>,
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
}

impl Slot {
    /// The desktop, if there is one.
    pub fn running(&self) -> Option<Arc<Desktop>> {
        lock(&self.0.desktop).clone()
    }
}

/// An agent's desktop. It ends with the agent.
#[derive(Component, Default)]
pub struct Computer {
    pub slot: Slot,
    /// The reply that last pointed at something.
    pointed: Option<CallRef>,
}

pub fn add(app: &mut App) {
    let options = ToolOptions {
        // In the order the reply has them: text goes where the click before it put the focus.
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    app.add_open_tool(COMPUTER_TOOL, ABOUT, options, on_computer);
}

fn on_computer(
    called: On<ToolCalled<ComputerArgs>>,
    places: Query<&InReply>,
    mut computers: Query<&mut Computer>,
    wake: Res<Wake>,
    windows: Query<(), With<PrimaryWindow>>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let args = called.args.clone();
    let place = places.get(called.call).ok().map(InReply::at);
    let mut fresh = Computer::default();
    let mut existing = computers.get_mut(called.agent).ok();
    let computer = existing.as_deref_mut().unwrap_or(&mut fresh);
    if args.action.points() {
        let same = |a: CallRef, b: CallRef| a.reply == b.reply && a.index != b.index;
        if let (Some(last), Some(now)) = (computer.pointed, place)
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
        computer.pointed = place;
    }
    let slot = computer.slot.clone();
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
    commands.entity(called.call).insert(running);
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
pub fn act(slot: &Slot, args: &ComputerArgs, wake: Option<Wake>) -> Result<ToolOutput, String> {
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
    if args.action == Act::Open
        && running
            .as_ref()
            .is_none_or(|desktop| desktop.picture().is_err())
    {
        needed(args.argv.as_ref().filter(|argv| !argv.is_empty()), "argv")?;
        running = Some(Arc::new(Desktop::start(wake)?));
        lock(&slot.0.desktop).clone_from(&running);
    }
    let desktop = running.ok_or("no desktop is running; `open` a program first")?;
    let before = desktop.picture()?.count;
    let note = perform(&desktop, args)?;
    if let Some(ms) = args.wait_ms {
        thread::sleep(Duration::from_millis(ms.min(10_000)));
    }
    let since = if args.action == Act::Look { 0 } else { before };
    let picture = desktop.settled(since)?;
    let mut said = format!("{}x{}{note}. Windows:", SIZE[0], SIZE[1]);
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
            STANDARD.encode(png(&picture)?),
            Some(ImageMediaType::PNG),
            None,
        ),
    ])
    .map_err(|why| why.to_string())
}

/// Does what `args` says; what to add to the answer.
fn perform(desktop: &Desktop, args: &ComputerArgs) -> Result<String, String> {
    let mut input = lock(&desktop.input);
    match args.action {
        Act::Open => {
            let argv = needed(args.argv.as_ref().filter(|argv| !argv.is_empty()), "argv")?;
            if let Some(said) = desktop.open(argv, Duration::from_secs(10))? {
                return Ok(format!(
                    "; no new window in 10 s. The program said: {said:?}"
                ));
            }
        }
        Act::Look | Act::Close => {}
        Act::Click => {
            let button = match args.button.unwrap_or(ButtonName::Left) {
                ButtonName::Left => Button::Left,
                ButtonName::Right => Button::Right,
                ButtonName::Middle => Button::Middle,
            };
            input.click(
                place(args.at, "at")?,
                button,
                args.clicks.unwrap_or(1).clamp(1, 3),
            )?;
        }
        Act::Move => input.move_to(place(args.at, "at")?)?,
        Act::Drag => input.drag(place(args.at, "at")?, place(args.to, "to")?)?,
        Act::Scroll => input.scroll(
            place(args.at, "at")?,
            args.amount.unwrap_or(3).clamp(-50, 50),
        )?,
        Act::Type => input.type_text(&needed(args.text.clone(), "text")?)?,
        Act::Key => input.press(chord(&needed(args.keys.clone(), "keys")?)?)?,
        Act::Focus => desktop.focus(needed(args.window, "window")?)?,
    }
    Ok(String::new())
}

/// `picture` as a PNG file.
pub fn png(picture: &Picture) -> Result<Vec<u8>, String> {
    let rgb: Vec<u8> = picture
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[blue, green, red, _]| [red, green, blue])
        .collect();
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, SIZE[0], SIZE[1]);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|why| why.to_string())?;
    writer
        .write_image_data(&rgb)
        .map_err(|why| why.to_string())?;
    writer.finish().map_err(|why| why.to_string())?;
    Ok(file)
}

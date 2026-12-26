//! `virtual_desktop`: a desktop of the agent's own.

use std::sync::{Arc, Mutex};

use bevy::window::PrimaryWindow;
use bevy_tasks::IoTaskPool;
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;

use crate::act::{Act, ActArgs, Place, Pointed, Seen, answer};
use crate::screen::lock;
use crate::virtual_desktop::{Desktop, Drawn};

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

/// Where an agent's desktop is, once it runs.
#[derive(Clone, Default)]
pub struct Slot(Arc<Inner>);

#[derive(Default)]
struct Inner {
    /// Held for a whole call, so an agent's calls take turns.
    turn: Mutex<()>,
    /// Held only to read or replace it, so it is watched while a call acts.
    desktop: Mutex<Option<Arc<Desktop>>>,
    seen: Mutex<Option<Seen>>,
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
    pointed: Pointed,
}

pub fn add(app: &mut App) {
    let options = ToolOptions {
        // In the order the reply has them: text goes where the click before it put the focus.
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    app.add_open_tool(VIRTUAL_DESKTOP_TOOL, ABOUT, options, on_call);
}

fn on_call(
    called: On<ToolCalled<ActArgs>>,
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
    if let Some(why) = theirs.pointed.refuses(&args, place) {
        if let Ok(mut decision) = decisions.get_mut(called.call) {
            decision.decide(Decider::plugin("rig-computer-use"), Outcome::refused(why));
        }
        return;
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

/// Carries out one call. `wake` is woken for each new picture.
pub fn act(slot: &Slot, args: &ActArgs, wake: Option<Wake>) -> Result<ToolOutput, String> {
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
    let gone = |desktop: &Arc<Desktop>| desktop.screen().picture().is_err();
    if args.action == Act::Open && running.as_ref().is_none_or(gone) {
        let desktop = Arc::new(Desktop::start(wake)?);
        by = match desktop.drawn {
            Drawn::Gpu => ", drawn by the graphics card",
            Drawn::Cpu => ", drawn by the processor, so 3D is slow",
        };
        running = Some(desktop);
        lock(&slot.0.desktop).clone_from(&running);
    }
    let desktop = running.ok_or("no desktop is running; `open` one first")?;
    answer(&*desktop, args, &slot.0.seen, by)
}

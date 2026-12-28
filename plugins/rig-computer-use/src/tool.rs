//! `virtual_desktop`: a desktop of the agent's own.

use std::sync::Arc;

use bevy::window::PrimaryWindow;
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;

use crate::act::{Act, ActArgs};
use crate::call::{self, Hold};
use crate::desk::Place;
use crate::virtual_desktop::{Desktop, Drawn};

/// The tool's name.
pub const VIRTUAL_DESKTOP_TOOL: &str = "virtual_desktop";

const ABOUT: &str = "A virtual desktop of your own, 1280x800, for graphical programs and web browsers. It is \
    separate from the user's screen, mouse, keyboard, clipboard and browser; they can watch it. `open` starts it. \
    Use this tool's `close` to end the virtual desktop and all its programs. Every other action answers with \
    a picture of the screen once it settled, and the open windows. Windows are tabs: \
    `focus` one to see it. A click, drag, move or scroll is based on the last picture, so only one of them fits in \
    a reply; keys and text may go together, and `steps` runs up to ten acts whose places you can already tell. Press \
    what you see, not what you remember. If something is still \
    loading, `look` again with `wait_ms` rather than doing it twice. Programs have an empty home folder but see the \
    user's files, so give whole paths.";

/// An agent's desktop. It ends with the agent.
#[derive(Component, Default)]
pub struct AgentDesktop(pub Hold<Desktop>);

pub fn add(app: &mut App) {
    app.add_open_tool(VIRTUAL_DESKTOP_TOOL, ABOUT, call::options(), on_call);
}

fn on_call(
    called: On<ToolCalled<ActArgs>>,
    places: Query<&InReply>,
    desktops: Query<&AgentDesktop>,
    wake: Res<Wake>,
    windows: Query<(), With<PrimaryWindow>>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let hold = match desktops.get(called.agent) {
        Ok(AgentDesktop(hold)) => hold.clone(),
        Err(_) => {
            let hold = Hold::default();
            commands
                .entity(called.agent)
                .insert(AgentDesktop(hold.clone()));
            hold
        }
    };
    let at = places.get(called.call).ok().map(InReply::at);
    if let Some(why) = hold.refuses(&called.args, at) {
        return call::refuse(&mut decisions, called.call, why);
    }
    // Without a window nobody sees the pictures, so none wakes the app.
    let waker = (!windows.is_empty()).then(|| wake.clone());
    let args = called.args.clone();
    let work = move || act(&hold, &args, waker);
    call::run(&mut commands, called.call, &wake, work);
}

/// Carries out one call. `wake` is woken for each new picture.
pub fn act(hold: &Hold<Desktop>, args: &ActArgs, wake: Option<Wake>) -> Result<ToolOutput, String> {
    let _turn = hold.turn();
    let wake = move || wake.iter().for_each(Wake::wake);
    if args.action == Act::Close {
        let had = hold.replace(None).is_some();
        wake();
        let said = if had {
            "virtual_desktop: closed the virtual desktop."
        } else {
            "virtual_desktop: no virtual desktop was running."
        };
        return Ok(ToolOutput::text(said));
    }
    // One whose compositor died is replaced.
    let mut running = hold.place();
    let mut by = "";
    let gone = |desktop: &Arc<Desktop>| desktop.desk().screen.picture().is_err();
    if args.action == Act::Open && running.as_ref().is_none_or(gone) {
        let desktop = Arc::new(Desktop::start(wake)?);
        by = match desktop.drawn {
            Drawn::Gpu => ", drawn by the graphics card",
            Drawn::Cpu => ", drawn by the processor, so 3D is slow",
        };
        hold.replace(Some(desktop.clone()));
        running = Some(desktop);
    }
    let desktop = running.ok_or("no virtual desktop is running; `open` one first")?;
    hold.answer(&desktop, args, by)
}

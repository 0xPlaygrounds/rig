//! Access to the workspace already shown by the terminal viewer.
use super::*;
use rig_harness::workspace::{HeldTerminal, TerminalInput, TerminalView};
use rig_tui::crossterm::event::KeyEvent;

pub(super) fn viewer() -> HeldTerminal {
    HeldTerminal { view, input }
}

fn view(world: &World) -> Option<TerminalView> {
    let pane = world.get_resource::<ActiveWorkspace>()?.pane.as_ref()?;
    let text = pane
        .status()
        .map_or_else(|| pane.terminal.text(), str::to_owned);
    Some(TerminalView {
        id: pane.id.clone(),
        name: pane.target.to_string(),
        text,
    })
}

fn input(world: &mut World, id: &str, input: TerminalInput) -> bool {
    let Some(mut active) = world.get_resource_mut::<ActiveWorkspace>() else {
        return false;
    };
    let Some(pane) = active.pane.as_mut().filter(|pane| pane.id == id) else {
        return false;
    };
    let modes = pane.terminal.input_modes();
    let bytes = match input {
        TerminalInput::Key(raw) => {
            let Ok(key) = raw.parse::<KeyPress>() else {
                return false;
            };
            encode_key(&KeyEvent::new(key.code, key.modifiers), modes)
        }
        TerminalInput::Paste(text) => bounded_paste(&text, modes.bracketed_paste, 64 * 1024),
        TerminalInput::Resize { cols, rows } => {
            let size = (cols.clamp(2, 320), rows.clamp(1, 120));
            pane.window_size = Some(size);
            if pane.terminal.resize(size.0, size.1)
                && let Some(session) = pane.session()
            {
                session.send_resize(size.0, size.1);
            }
            return true;
        }
    };
    bytes.is_some_and(|bytes| {
        pane.session()
            .is_some_and(|session| session.send_input(bytes))
    })
}

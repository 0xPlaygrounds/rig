//! The windows on the person's computer, wherever they are, and bringing one to the front.

use std::path::Path;

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{wl_output::WlOutput, wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{
    Connection, Dispatch, EventQueue, QueueHandle, delegate_dispatch, delegate_noop,
};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1, zxdg_output_v1::ZxdgOutputV1,
};
use wayland_protocols_wlr::foreign_toplevel::v1::client::{
    zwlr_foreign_toplevel_handle_v1::{Event, State, ZwlrForeignToplevelHandleV1},
    zwlr_foreign_toplevel_manager_v1::{
        EVT_TOPLEVEL_OPCODE, Event as ManagerEvent, ZwlrForeignToplevelManagerV1,
    },
};

use super::connect;
use super::outputs::{Follows, Outputs};
use crate::desk::{Monitor, Window};
use crate::screen::text;

pub struct Windows {
    queue: EventQueue<Open>,
    open: Open,
    seat: WlSeat,
}

#[derive(Default)]
pub struct Open {
    pub outputs: Outputs,
    windows: Vec<(ZwlrForeignToplevelHandleV1, Window)>,
    /// How many there ever were: a number is never used again.
    ever: u64,
}

impl Windows {
    pub fn connect(socket: Option<&Path>) -> Result<Self, String> {
        let (globals, queue) = connect::<Open>(socket)?;
        let handle = queue.handle();
        // Before the windows, as each says which of them it is on.
        let mut open = Open::default();
        open.outputs.begin(&globals, &handle).ok();
        let _: ZwlrForeignToplevelManagerV1 = globals.bind(&handle, 1..=3, ()).map_err(text)?;
        Ok(Self {
            seat: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            open,
            queue,
        })
    }

    /// The screens there are now.
    pub fn monitors(&mut self) -> Result<Vec<Monitor>, String> {
        // A new one tells of itself only once it is asked.
        for _ in 0..2 {
            self.queue.roundtrip(&mut self.open).map_err(text)?;
        }
        Ok(self.open.outputs.list())
    }

    pub fn list(&mut self) -> Result<Vec<Window>, String> {
        self.queue.roundtrip(&mut self.open).map_err(text)?;
        Ok(self
            .open
            .windows
            .iter()
            .map(|(_, window)| window.clone())
            .collect())
    }

    pub fn focus(&mut self, id: u64) -> Result<(), String> {
        self.queue.roundtrip(&mut self.open).map_err(text)?;
        let found = self.open.windows.iter().find(|(_, window)| window.id == id);
        let (handle, _) = found.ok_or_else(|| format!("there is no window #{id}"))?;
        handle.activate(&self.seat);
        self.queue.roundtrip(&mut self.open).map_err(text)?;
        Ok(())
    }
}

impl Open {
    /// No window is on the screen `id` any more.
    fn leaves(&mut self, id: u32) {
        for (_, window) in &mut self.windows {
            window.on.retain(|on| *on != id);
        }
    }
}

impl Follows for Open {
    fn outputs(&mut self) -> &mut Outputs {
        &mut self.outputs
    }

    fn changed(&mut self, gone: Option<u32>) {
        if let Some(id) = gone {
            self.leaves(id);
        }
    }
}

delegate_dispatch!(Open: [WlRegistry: GlobalListContents] => Outputs);
delegate_dispatch!(Open: [WlOutput: ()] => Outputs);
delegate_dispatch!(Open: [ZxdgOutputV1: u32] => Outputs);
delegate_noop!(Open: ignore ZxdgOutputManagerV1);

impl Dispatch<ZwlrForeignToplevelManagerV1, ()> for Open {
    fn event(
        open: &mut Self,
        _: &ZwlrForeignToplevelManagerV1,
        event: ManagerEvent,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let ManagerEvent::Toplevel { toplevel } = event {
            open.ever += 1;
            let window = Window {
                id: open.ever,
                app: String::new(),
                title: String::new(),
                focused: false,
                on: Vec::new(),
            };
            open.windows.push((toplevel, window));
        }
    }

    wayland_client::event_created_child!(Open, ZwlrForeignToplevelManagerV1, [
        EVT_TOPLEVEL_OPCODE => (ZwlrForeignToplevelHandleV1, ()),
    ]);
}

impl Dispatch<ZwlrForeignToplevelHandleV1, ()> for Open {
    fn event(
        open: &mut Self,
        handle: &ZwlrForeignToplevelHandleV1,
        event: Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, Event::Closed) {
            open.windows.retain(|(other, _)| other != handle);
            handle.destroy();
            return;
        }
        let found = open.windows.iter_mut().find(|(other, _)| other == handle);
        let Some((_, window)) = found else {
            return;
        };
        match event {
            Event::OutputEnter { output } => {
                let on = open.outputs.id(&output);
                window.on.extend(on.filter(|on| !window.on.contains(on)));
            }
            Event::OutputLeave { output } => {
                let on = open.outputs.id(&output);
                window.on.retain(|it| Some(*it) != on);
            }
            Event::Title { title } => window.title = title,
            Event::AppId { app_id } => window.app = app_id,
            Event::State { state } => {
                let states = state.as_chunks::<4>().0.iter();
                window.focused = states
                    .map(|state| u32::from_ne_bytes(*state))
                    .any(|state| state == u32::from(State::Activated));
            }
            _ => {}
        }
    }
}

delegate_noop!(Open: ignore WlSeat);

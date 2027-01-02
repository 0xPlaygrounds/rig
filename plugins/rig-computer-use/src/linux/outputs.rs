//! The screens of a compositor, as they come and go.

use wayland_client::globals::{GlobalList, GlobalListContents};
use wayland_client::protocol::wl_output::{Event, Transform, WlOutput};
use wayland_client::protocol::wl_registry::{Event as Global, WlRegistry};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{Event as Placed, ZxdgOutputV1},
};

use super::windows::Open;
use crate::desk::Monitor;
use crate::screen::shown_size;

/// The newest version with what is read here.
const NEWEST: u32 = 4;

/// The screen `on`, by the number that every program knows it by, or the first one for 0.
pub fn output<S>(globals: &GlobalList, handle: &QueueHandle<S>, on: u32) -> Result<WlOutput, String>
where
    S: Dispatch<WlOutput, ()> + Dispatch<WlRegistry, GlobalListContents> + 'static,
{
    let all = globals.contents().clone_list().into_iter();
    let mut all = all.filter(|global| global.interface == WlOutput::interface().name);
    let found = all.find(|global| on == 0 || global.name == on);
    let global = found.ok_or("there is no such screen any more")?;
    let version = global.version.min(NEWEST);
    Ok(globals.registry().bind(global.name, version, handle, ()))
}

/// How a screen hangs: upright, or turned or mirrored.
pub fn hangs(event: &Event) -> Option<Transform> {
    match event {
        Event::Geometry {
            transform: WEnum::Value(transform),
            ..
        } => Some(*transform),
        _ => None,
    }
}

/// Whether a screen that hangs like this is as wide as its picture is high.
pub fn lies(hangs: Transform) -> bool {
    use Transform as T;
    matches!(hangs, T::_90 | T::_270 | T::Flipped90 | T::Flipped270)
}

/// A screen, and what makes its place known.
pub struct Output {
    output: WlOutput,
    monitor: Monitor,
    hangs: Transform,
    pixels: [u32; 2],
}

#[derive(Default)]
pub struct Outputs {
    places: Option<ZxdgOutputManagerV1>,
    all: Vec<Output>,
}

impl Outputs {
    /// Learns of all there are and will be.
    pub fn begin(&mut self, globals: &GlobalList, handle: &QueueHandle<Open>) {
        self.places = globals.bind(handle, 2..=3, ()).ok();
        for global in globals.contents().clone_list() {
            if global.interface == WlOutput::interface().name {
                self.add(globals.registry(), handle, global.name, global.version);
            }
        }
    }

    fn add(&mut self, registry: &WlRegistry, handle: &QueueHandle<Open>, id: u32, version: u32) {
        let output: WlOutput = registry.bind(id, version.min(NEWEST), handle, ());
        if let Some(places) = &self.places {
            places.get_xdg_output(&output, handle, id);
        }
        self.all.push(Output {
            output,
            monitor: Monitor {
                id,
                name: format!("screen {id}"),
                ..Monitor::default()
            },
            hangs: Transform::Normal,
            pixels: [0; 2],
        });
    }

    pub fn list(&self) -> Vec<Monitor> {
        let known = self.all.iter().filter(|it| it.pixels != [0; 2]);
        let monitors = known.map(|it| {
            let [width, height] = it.pixels;
            let upright = if lies(it.hangs) {
                [height, width]
            } else {
                [width, height]
            };
            Monitor {
                size: shown_size(upright),
                turned: it.hangs.into(),
                ..it.monitor.clone()
            }
        });
        monitors.collect()
    }

    pub fn id(&self, output: &WlOutput) -> Option<u32> {
        let found = self.all.iter().find(|it| it.output == *output);
        found.map(|it| it.monitor.id)
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Open {
    fn event(
        open: &mut Self,
        registry: &WlRegistry,
        event: Global,
        _: &GlobalListContents,
        _: &Connection,
        handle: &QueueHandle<Self>,
    ) {
        match event {
            Global::Global {
                name,
                interface,
                version,
            } if interface == WlOutput::interface().name => {
                open.outputs.add(registry, handle, name, version);
            }
            Global::GlobalRemove { name } => {
                open.outputs.all.retain(|it| it.monitor.id != name);
                open.leaves(name);
            }
            _ => {}
        }
    }
}

impl Dispatch<WlOutput, ()> for Open {
    fn event(
        open: &mut Self,
        output: &WlOutput,
        event: Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let found = open.outputs.all.iter_mut().find(|it| it.output == *output);
        let Some(it) = found else {
            return;
        };
        if let Some(hangs) = hangs(&event) {
            it.hangs = hangs;
        }
        match event {
            Event::Mode { width, height, .. } => {
                it.pixels = [width, height].map(|side| side.max(0) as u32);
            }
            Event::Name { name } => it.monitor.name = name,
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputV1, u32> for Open {
    fn event(
        open: &mut Self,
        _: &ZxdgOutputV1,
        event: Placed,
        id: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let found = open.outputs.all.iter_mut().find(|it| it.monitor.id == *id);
        let Some(it) = found else {
            return;
        };
        match event {
            Placed::LogicalPosition { x, y } => it.monitor.at = [x, y],
            Placed::LogicalSize { width, height } => it.monitor.takes = [width, height],
            _ => {}
        }
    }
}

delegate_noop!(Open: ignore ZxdgOutputManagerV1);

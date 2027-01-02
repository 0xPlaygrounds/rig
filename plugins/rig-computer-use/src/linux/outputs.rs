//! The screens of a compositor, as they come and go.

use wayland_client::globals::{GlobalList, GlobalListContents};
use wayland_client::protocol::wl_output::{Event, Mode, Transform, WlOutput};
use wayland_client::protocol::wl_registry::{Event as Global, WlRegistry};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, WEnum};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{Event as Placed, ZxdgOutputV1},
};

use crate::desk::Monitor;
use crate::screen::{shown_size, text};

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
    pub output: WlOutput,
    /// Its name is empty until the compositor told one.
    pub monitor: Monitor,
    hangs: Transform,
    pixels: [u32; 2],
}

impl Output {
    /// Its pixels as it hangs, or none before they are known.
    pub fn upright(&self) -> [u32; 2] {
        let [width, height] = self.pixels;
        if lies(self.hangs) {
            [height, width]
        } else {
            [width, height]
        }
    }
}

/// Who follows the screens, and hands what comes of them to [`Outputs`] with `delegate_dispatch`.
pub trait Follows:
    Dispatch<WlRegistry, GlobalListContents>
    + Dispatch<ZxdgOutputManagerV1, ()>
    + Dispatch<WlOutput, ()>
    + Dispatch<ZxdgOutputV1, u32>
    + 'static
{
    fn outputs(&mut self) -> &mut Outputs;
    /// All of a change was told, by which the screen `gone` may be there no more.
    fn changed(&mut self, gone: Option<u32>);
}

#[derive(Default)]
pub struct Outputs {
    places: Option<ZxdgOutputManagerV1>,
    pub all: Vec<Output>,
}

impl Outputs {
    /// Learns of all there are and will be. Fails where their places cannot be known.
    pub fn begin<S: Follows>(
        &mut self,
        globals: &GlobalList,
        handle: &QueueHandle<S>,
    ) -> Result<(), String> {
        let places = globals.bind(handle, 2..=3, ()).map_err(text);
        self.places = places.as_ref().ok().cloned();
        for global in globals.contents().clone_list() {
            if global.interface == WlOutput::interface().name {
                self.add(globals.registry(), handle, global.name, global.version);
            }
        }
        places.map(drop)
    }

    fn add<S: Follows>(
        &mut self,
        registry: &WlRegistry,
        handle: &QueueHandle<S>,
        id: u32,
        version: u32,
    ) {
        let output: WlOutput = registry.bind(id, version.min(NEWEST), handle, ());
        if let Some(places) = &self.places {
            places.get_xdg_output(&output, handle, id);
        }
        self.all.push(Output {
            output,
            monitor: Monitor {
                id,
                ..Monitor::default()
            },
            hangs: Transform::Normal,
            pixels: [0; 2],
        });
    }

    pub fn list(&self) -> Vec<Monitor> {
        let known = self.all.iter().filter(|it| it.pixels != [0; 2]);
        let monitors = known.map(|it| {
            let mut monitor = it.monitor.clone();
            if monitor.name.is_empty() {
                monitor.name = format!("screen {}", monitor.id);
            }
            (monitor.size, monitor.turned) = (shown_size(it.upright()), it.hangs.into());
            monitor
        });
        monitors.collect()
    }

    pub fn id(&self, output: &WlOutput) -> Option<u32> {
        let found = self.all.iter().find(|it| it.output == *output);
        found.map(|it| it.monitor.id)
    }
}

impl<S: Follows> Dispatch<WlRegistry, GlobalListContents, S> for Outputs {
    fn event(
        follower: &mut S,
        registry: &WlRegistry,
        event: Global,
        _: &GlobalListContents,
        _: &Connection,
        handle: &QueueHandle<S>,
    ) {
        match event {
            Global::Global {
                name,
                interface,
                version,
            } if interface == WlOutput::interface().name => {
                follower.outputs().add(registry, handle, name, version);
            }
            Global::GlobalRemove { name } => {
                follower.outputs().all.retain(|it| it.monitor.id != name);
                follower.changed(Some(name));
            }
            _ => {}
        }
    }
}

impl<S: Follows> Dispatch<WlOutput, (), S> for Outputs {
    fn event(
        follower: &mut S,
        output: &WlOutput,
        event: Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<S>,
    ) {
        let mut all = follower.outputs().all.iter_mut();
        let found = all.find(|it| it.output == *output);
        let Some(it) = found else {
            return;
        };
        if let Some(hangs) = hangs(&event) {
            it.hangs = hangs;
        }
        match event {
            Event::Mode {
                flags: WEnum::Value(flags),
                width,
                height,
                ..
            } if flags.contains(Mode::Current) => {
                it.pixels = [width, height].map(|side| side.max(0) as u32);
            }
            Event::Name { name } => it.monitor.name = name,
            Event::Done => follower.changed(None),
            _ => {}
        }
    }
}

impl<S: Follows> Dispatch<ZxdgOutputV1, u32, S> for Outputs {
    fn event(
        follower: &mut S,
        _: &ZxdgOutputV1,
        event: Placed,
        id: &u32,
        _: &Connection,
        _: &QueueHandle<S>,
    ) {
        let mut all = follower.outputs().all.iter_mut();
        let found = all.find(|it| it.monitor.id == *id);
        let Some(it) = found else {
            return;
        };
        match event {
            Placed::LogicalPosition { x, y } => it.monitor.at = [x, y],
            Placed::LogicalSize { width, height } => it.monitor.takes = [width, height],
            Placed::Done => follower.changed(None),
            _ => {}
        }
    }
}

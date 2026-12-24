//! What is on the desktop: monitors, windows, layers and focus, plus a generation that counts
//! every event that changed them. The hash says whether two moments look alike; the generation
//! says whether anything happened in between (A→B→A).

use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rig_companion_proto::hud::Rect;
use rig_companion_proto::seat::{
    ClientSnap, LayerSnap, MonitorSnap, WindowId, compute_topology_hash,
};
use serde::Deserialize;
use serde_json::Value;

use crate::shared::{is_terminal, stat};

/// How long the compositor may take to answer one question.
const ANSWER: Duration = Duration::from_millis(500);
/// The HUD's own layer: its coming and going is not a change of the desktop.
pub const OWN_LAYER: &str = "rig-companion";

/// The desktop at one moment.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    pub monitors: Vec<MonitorSnap>,
    pub clients: Vec<ClientSnap>,
    pub layers: Vec<LayerSnap>,
    /// The focused client's address.
    pub focus: Option<String>,
    /// The name of the focused monitor.
    pub focused_monitor: Option<String>,
    pub generation: u64,
}

impl Snapshot {
    /// The frozen canonical hash.
    pub fn topology(&self) -> u64 {
        compute_topology_hash(&self.monitors, &self.clients, self.focus.as_deref())
    }

    /// The named monitor, else the focused one, else the first.
    pub fn monitor(&self, name: Option<&str>) -> Option<&MonitorSnap> {
        match name {
            Some(name) => self.monitors.iter().find(|m| m.name == name),
            None => self
                .focused_monitor
                .as_ref()
                .and_then(|name| self.monitors.iter().find(|m| m.name == *name))
                .or_else(|| self.monitors.first()),
        }
    }

    /// Whether `client` shows on `monitor` now.
    pub fn shows(monitor: &MonitorSnap, client: &ClientSnap) -> bool {
        client.mapped
            && !client.hidden
            && (client.pinned
                || client.workspace == monitor.active_workspace
                || (monitor.special_workspace != 0
                    && client.workspace == monitor.special_workspace))
    }

    /// Every client on screen on some monitor.
    pub fn visible(&self) -> impl Iterator<Item = &ClientSnap> {
        self.clients
            .iter()
            .filter(|client| self.monitors.iter().any(|m| Self::shows(m, client)))
    }

    /// What may show on `monitor`: what its workspaces hold, and what reaches onto it from
    /// another monitor, as a floating window can.
    pub fn on<'a>(&'a self, monitor: &'a MonitorSnap) -> impl Iterator<Item = &'a ClientSnap> {
        let area = logical(monitor);
        self.visible().filter(move |client| {
            let at = area_of(client);
            Self::shows(monitor, client)
                || (at.x < area.x + area.w
                    && area.x < at.x + at.w
                    && at.y < area.y + area.h
                    && area.y < at.y + at.h)
        })
    }

    /// The layers of other programs.
    pub fn foreign_layers(&self) -> Vec<&LayerSnap> {
        self.layers.iter().filter(|layer| layer.namespace != OWN_LAYER).collect()
    }

    /// The addresses of the windows that belong, or may belong, to the terminal running the
    /// agent, whose processes are `pids`. If none of them has a window, the terminal hides
    /// behind something that cuts its ancestry, and any terminal may be the one.
    ///
    /// On a `headless` desktop the agent's terminal is not to be found, and a test's witness
    /// shares its process, so there only terminals with one of `pids` count.
    pub fn own(&self, pids: &[u32], headless: bool) -> Vec<String> {
        let runs = |c: &ClientSnap| c.pid.is_some_and(|pid| pids.contains(&pid));
        let terminal = |c: &ClientSnap| is_terminal(c.class.as_deref().unwrap_or_default());
        let found = self.clients.iter().any(runs);
        self.clients
            .iter()
            .filter(|c| match headless {
                true => runs(c) && terminal(c),
                false => runs(c) || (!found && terminal(c)),
            })
            .map(|c| c.address.clone())
            .collect()
    }

    /// The focused client, if it is identified.
    pub fn focused(&self) -> Option<&ClientSnap> {
        let address = self.focus.as_deref()?;
        self.clients.iter().find(|c| {
            c.address == address && c.pid.is_some() && c.class.as_ref().is_some_and(|c| !c.is_empty())
        })
    }

    /// The focused client as the protocol names it.
    pub fn focused_id(&self) -> Option<WindowId> {
        let client = self.focused()?;
        let pid = client.pid?;
        Some(WindowId {
            address: client.address.clone(),
            pid,
            start_time: start_time(pid),
            class: client.class.clone()?,
        })
    }

    /// Every visible client whose rectangle holds the point. Stacking is unknown, so all count.
    pub fn at(&self, [x, y]: [f32; 2]) -> impl Iterator<Item = &ClientSnap> {
        self.visible().filter(move |c| area_of(c).contains(x, y))
    }
}

fn area_of(client: &ClientSnap) -> Rect {
    Rect {
        x: client.at[0] as f32,
        y: client.at[1] as f32,
        w: client.size[0] as f32,
        h: client.size[1] as f32,
    }
}

/// The monitor's area in global logical coordinates.
pub fn logical(monitor: &MonitorSnap) -> Rect {
    let scale = monitor.scale_milli.max(1) as f32 / 1000.0;
    let (mut w, mut h) = (monitor.width as f32 / scale, monitor.height as f32 / scale);
    if monitor.transform % 2 == 1 {
        std::mem::swap(&mut w, &mut h);
    }
    Rect {
        x: monitor.x as f32,
        y: monitor.y as f32,
        w,
        h,
    }
}

/// When `pid` started, in clock ticks since boot: with it, a pid names one process.
pub fn start_time(pid: u32) -> Option<u64> {
    stat(pid).map(|(_, start)| start)
}

/// A source of [`Snapshot`]s.
pub trait Metadata {
    fn focus_window(&mut self, _: &str) -> io::Result<(String, String)> {
        Err(invalid("window focus unsupported"))
    }
    /// The desktop now. An error means it cannot be known, and nothing may be done.
    fn snapshot(&mut self) -> io::Result<Snapshot>;
    /// Where the pointer is, in global logical pixels, if the compositor tells.
    fn pointer(&mut self) -> Option<[f32; 2]> {
        None
    }
}

fn text(value: &Value, key: &str) -> Option<String> {
    let text = value.get(key)?.as_str()?;
    (!text.is_empty()).then(|| text.to_owned())
}

fn int<T: TryFrom<i64>>(value: &Value) -> Option<T> {
    let n = value.as_i64().or_else(|| value.as_f64().map(|f| f as i64))?;
    T::try_from(n).ok()
}

fn pair<T: TryFrom<i64>>(value: &Value) -> Option<[T; 2]> {
    Some([int(value.get(0)?)?, int(value.get(1)?)?])
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("unreadable compositor {what}"))
}

/// Drains a nonblocking stream of events, keeping an unfinished tail.
fn drain(stream: &mut UnixStream, tail: &mut Vec<u8>) -> io::Result<()> {
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => return Err(io::Error::new(ErrorKind::UnexpectedEof, "event stream closed")),
            Ok(n) => tail.extend_from_slice(buf.get(..n).unwrap_or_default()),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}

/// Hyprland, over the sockets `hyprctl -j` and its event stream use.
pub struct Hyprland {
    dir: PathBuf,
    events: UnixStream,
    tail: Vec<u8>,
    generation: u64,
}

/// Whether a socket2 event changes what a [`Snapshot`] or its pixels' layout holds. Titles do
/// not, nor does the HUD's own layer. Anything unknown does.
fn hyprland_event_counts(line: &str) -> bool {
    let (name, data) = line.split_once(">>").unwrap_or((line, ""));
    match name {
        "windowtitle" | "windowtitlev2" | "activewindow" | "activelayout" | "submap" | "bell"
        | "screencast" | "screencastv2" | "configreloaded" | "urgent" => false,
        "openlayer" | "closelayer" => data != OWN_LAYER,
        "" => false,
        // `activewindowv2` carries the address; `activewindow` repeats on title changes.
        _ => true,
    }
}

impl Hyprland {
    /// Connects to the instance the environment names.
    pub fn connect(runtime: &Path, instance: &str) -> io::Result<Self> {
        let dir = runtime.join("hypr").join(instance);
        let events = UnixStream::connect(dir.join(".socket2.sock"))?;
        events.set_nonblocking(true)?;
        Ok(Self {
            dir,
            events,
            tail: Vec::new(),
            generation: 1,
        })
    }

    /// One `hyprctl -j` query.
    pub fn query(&self, what: &str) -> io::Result<Value> {
        let mut stream = UnixStream::connect(self.dir.join(".socket.sock"))?;
        stream.set_read_timeout(Some(ANSWER))?;
        stream.set_write_timeout(Some(ANSWER))?;
        stream.write_all(format!("j/{what}").as_bytes())?;
        let mut answer = Vec::new();
        stream.take(8 << 20).read_to_end(&mut answer)?;
        serde_json::from_slice(&answer).map_err(|_| invalid(what))
    }

    fn count(&mut self) -> io::Result<()> {
        drain(&mut self.events, &mut self.tail)?;
        while let Some(end) = self.tail.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.tail.drain(..=end).collect();
            if hyprland_event_counts(String::from_utf8_lossy(&line).trim_end()) {
                self.generation += 1;
            }
        }
        Ok(())
    }
}

/// Reads `hyprctl -j` answers. A monitor or client that cannot be read refuses the whole
/// snapshot, rather than hide a window from the privacy check.
pub fn parse_hyprland(
    monitors: &Value,
    clients: &Value,
    layers: &Value,
    active: &Value,
) -> Option<Snapshot> {
    let mut snapshot = Snapshot {
        focus: text(active, "address"),
        ..Snapshot::default()
    };
    for m in monitors.as_array()? {
        if m.get("disabled").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        let name = text(m, "name")?;
        if m.get("focused").and_then(Value::as_bool) == Some(true) {
            snapshot.focused_monitor = Some(name.clone());
        }
        let workspace = |key: &str| m.get(key).and_then(|w| w.get("id")).and_then(int);
        // With no special workspace open, Hyprland 0.57 gives one without an id or a name. One
        // that has a name and an id nobody can read hides its windows from the privacy check.
        let special = m.get("specialWorkspace");
        let special_workspace = match workspace("specialWorkspace") {
            Some(id) => id,
            None if special.is_none_or(|w| text(w, "name").is_none()) => 0,
            None => return None,
        };
        snapshot.monitors.push(MonitorSnap {
            name,
            x: int(m.get("x")?)?,
            y: int(m.get("y")?)?,
            width: int(m.get("width")?)?,
            height: int(m.get("height")?)?,
            scale_milli: (m.get("scale")?.as_f64()? * 1000.0).round() as u32,
            transform: int(m.get("transform")?)?,
            active_workspace: workspace("activeWorkspace")?,
            special_workspace,
        });
    }
    for c in clients.as_array()? {
        let flag = |key: &str, unknown: bool| {
            let value = c.get(key);
            value
                .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|n| n != 0)))
                .unwrap_or(unknown)
        };
        snapshot.clients.push(ClientSnap {
            address: text(c, "address")?,
            pid: c.get("pid").and_then(int).filter(|&pid: &u32| pid > 0),
            class: text(c, "class").or_else(|| text(c, "initialClass")),
            // What does not say whether it is on screen may be.
            mapped: flag("mapped", true),
            hidden: flag("hidden", false),
            workspace: int(c.get("workspace")?.get("id")?)?,
            pinned: flag("pinned", true),
            floating: flag("floating", false),
            fullscreen: flag("fullscreen", false),
            at: pair(c.get("at")?)?,
            size: pair(c.get("size")?)?,
        });
    }
    for (monitor, on) in layers.as_object()? {
        for (level, surfaces) in on.get("levels")?.as_object()? {
            for surface in surfaces.as_array()? {
                snapshot.layers.push(LayerSnap {
                    namespace: surface.get("namespace")?.as_str()?.to_owned(),
                    monitor: monitor.clone(),
                    level: level.parse().ok()?,
                });
            }
        }
    }
    Some(snapshot)
}

impl Metadata for Hyprland {
    fn focus_window(&mut self, address: &str) -> io::Result<(String, String)> {
        let Some(hex) = address.strip_prefix("0x") else { return Err(invalid("address")) };
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) || !self.snapshot()?.visible().any(|c| c.address == address) {
            return Err(invalid("window not visible"));
        }
        let mut stream = UnixStream::connect(self.dir.join(".socket.sock"))?;
        stream.set_read_timeout(Some(ANSWER))?;
        stream.set_write_timeout(Some(ANSWER))?;
        stream.write_all(format!("/dispatch focuswindow address:{address}").as_bytes())?;
        let mut response = String::new();
        stream.take(512).read_to_string(&mut response)?;
        let active = self.query("activewindow")?;
        if response.trim() != "ok" || active.get("address").and_then(Value::as_str) != Some(address) {
            return Err(invalid("window focus not acknowledged"));
        }
        Ok((text(&active, "class").unwrap_or_default(), text(&active, "title").unwrap_or_default()))
    }

    fn snapshot(&mut self) -> io::Result<Snapshot> {
        let [monitors, clients, layers, active] =
            ["monitors", "clients", "layers", "activewindow"].map(|what| self.query(what));
        let mut snapshot = parse_hyprland(&monitors?, &clients?, &layers?, &active?)
            .ok_or_else(|| invalid("metadata"))?;
        // Counted after the queries: an event during them makes the next look differ.
        self.count()?;
        snapshot.generation = self.generation;
        Ok(snapshot)
    }

    fn pointer(&mut self) -> Option<[f32; 2]> {
        let at = self.query("cursorpos").ok()?;
        let axis = |key: &str| at.get(key).and_then(Value::as_f64).map(|v| v as f32);
        Some([axis("x")?, axis("y")?])
    }
}

/// Sway, for isolated headless sessions.
pub struct Sway {
    socket: PathBuf,
    events: UnixStream,
    tail: Vec<u8>,
    generation: u64,
}

const SWAY_MAGIC: &[u8; 6] = b"i3-ipc";

fn sway_send(stream: &mut UnixStream, kind: u32, body: &str) -> io::Result<()> {
    let mut frame = SWAY_MAGIC.to_vec();
    frame.extend_from_slice(&(body.len() as u32).to_ne_bytes());
    frame.extend_from_slice(&kind.to_ne_bytes());
    frame.extend_from_slice(body.as_bytes());
    stream.write_all(&frame)
}

/// Takes one whole frame off `tail`.
fn sway_frame(tail: &mut Vec<u8>) -> Option<Vec<u8>> {
    let len = tail.get(6..10)?.try_into().map(u32::from_ne_bytes).ok()? as usize;
    let end = len.checked_add(14)?;
    if tail.len() < end {
        return None;
    }
    Some(tail.drain(..end).skip(14).collect())
}

impl Sway {
    /// Connects to Sway's IPC socket.
    pub fn connect(socket: &Path) -> io::Result<Self> {
        let mut events = UnixStream::connect(socket)?;
        events.set_read_timeout(Some(ANSWER))?;
        sway_send(&mut events, 2, r#"["window","workspace","output"]"#)?;
        let mut tail = vec![0u8; 14];
        events.read_exact(&mut tail)?;
        let len = tail
            .get(6..10)
            .and_then(|b| b.try_into().ok())
            .map_or(0, u32::from_ne_bytes);
        let mut body = Vec::new();
        (&events).take(u64::from(len)).read_to_end(&mut body)?;
        events.set_nonblocking(true)?;
        Ok(Self {
            socket: socket.to_owned(),
            events,
            tail: Vec::new(),
            generation: 1,
        })
    }

    fn query(&self, kind: u32) -> io::Result<Value> {
        let mut stream = UnixStream::connect(&self.socket)?;
        stream.set_read_timeout(Some(ANSWER))?;
        sway_send(&mut stream, kind, "")?;
        let mut head = [0u8; 14];
        stream.read_exact(&mut head)?;
        let [_, _, _, _, _, _, a, b, c, d, ..] = head;
        let mut body = Vec::new();
        stream
            .take(u64::from(u32::from_ne_bytes([a, b, c, d])).min(8 << 20))
            .read_to_end(&mut body)?;
        serde_json::from_slice(&body).map_err(|_| invalid("tree"))
    }
}

/// Reads Sway's outputs and tree.
pub fn parse_sway(outputs: &Value, tree: &Value) -> Option<Snapshot> {
    let mut snapshot = Snapshot::default();
    let mut workspaces = Vec::new();
    for output in tree.get("nodes")?.as_array()? {
        for (n, workspace) in output.get("nodes")?.as_array()?.iter().enumerate() {
            // Sway numbers named workspaces -1, so its node id tells them apart.
            let id: i32 = int(workspace.get("id")?).unwrap_or(n as i32 + 1);
            workspaces.push((text(output, "name")?, text(workspace, "name")?, id));
            collect_sway(workspace, id, false, &mut snapshot)?;
        }
    }
    for output in outputs.as_array()? {
        if output.get("active").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let name = text(output, "name")?;
        if output.get("focused").and_then(Value::as_bool) == Some(true) {
            snapshot.focused_monitor = Some(name.clone());
        }
        let current = text(output, "current_workspace").unwrap_or_default();
        let mode = output.get("current_mode")?;
        let rect = output.get("rect")?;
        for layer in output
            .get("layer_shell_surfaces")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            snapshot.layers.push(LayerSnap {
                namespace: text(layer, "namespace").unwrap_or_default(),
                monitor: name.clone(),
                level: match text(layer, "layer").as_deref() {
                    Some("background") => 0,
                    Some("bottom") => 1,
                    Some("top") => 2,
                    _ => 3,
                },
            });
        }
        snapshot.monitors.push(MonitorSnap {
            x: int(rect.get("x")?)?,
            y: int(rect.get("y")?)?,
            width: int(mode.get("width")?)?,
            height: int(mode.get("height")?)?,
            scale_milli: (output.get("scale")?.as_f64()? * 1000.0).round() as u32,
            transform: match text(output, "transform").as_deref() {
                Some("90") => 1,
                Some("180") => 2,
                Some("270") => 3,
                _ => 0,
            },
            active_workspace: workspaces
                .iter()
                .find(|(on, named, _)| *on == name && *named == current)
                .map_or(0, |&(.., id)| id),
            special_workspace: 0,
            name,
        });
    }
    Some(snapshot)
}

fn collect_sway(node: &Value, workspace: i32, floating: bool, out: &mut Snapshot) -> Option<()> {
    for (key, floating) in [("nodes", floating), ("floating_nodes", true)] {
        for child in node.get(key).and_then(Value::as_array).into_iter().flatten() {
            let pid = child.get("pid").and_then(int).filter(|&pid: &u32| pid > 0);
            if pid.is_some() {
                let address = child.get("id")?.to_string();
                let rect = child.get("rect")?;
                let flag = |key: &str| child.get(key).and_then(Value::as_bool);
                if flag("focused") == Some(true) {
                    out.focus = Some(address.clone());
                }
                let class = text(child, "app_id").or_else(|| {
                    child
                        .get("window_properties")
                        .and_then(|window| text(window, "class"))
                });
                out.clients.push(ClientSnap {
                    address,
                    pid,
                    class,
                    mapped: true,
                    hidden: flag("visible") == Some(false),
                    workspace,
                    pinned: flag("sticky") == Some(true),
                    floating,
                    fullscreen: child.get("fullscreen_mode").and_then(Value::as_i64) != Some(0),
                    at: [int(rect.get("x")?)?, int(rect.get("y")?)?],
                    size: [int(rect.get("width")?)?, int(rect.get("height")?)?],
                });
            }
            collect_sway(child, workspace, floating, out)?;
        }
    }
    Some(())
}

impl Metadata for Sway {
    fn snapshot(&mut self) -> io::Result<Snapshot> {
        let (outputs, tree) = (self.query(3)?, self.query(4)?);
        let mut snapshot = parse_sway(&outputs, &tree).ok_or_else(|| invalid("tree"))?;
        drain(&mut self.events, &mut self.tail)?;
        while let Some(frame) = sway_frame(&mut self.tail) {
            let event: Value = serde_json::from_slice(&frame).unwrap_or(Value::Null);
            let change = text(&event, "change").unwrap_or_default();
            if !matches!(change.as_str(), "title" | "mark" | "urgent") {
                self.generation += 1;
            }
        }
        snapshot.generation = self.generation;
        Ok(snapshot)
    }
}

/// A snapshot read from a JSON file each time, for isolated headless tests of layouts Sway
/// cannot make.
pub struct Fixture(pub PathBuf);

impl Metadata for Fixture {
    fn snapshot(&mut self) -> io::Result<Snapshot> {
        let text = std::fs::read(&self.0)?;
        serde_json::from_slice(&text).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
    }
}

/// No compositor answers: nothing can be identified, so nothing may be shown or done.
pub struct Unidentified;

impl Metadata for Unidentified {
    fn snapshot(&mut self) -> io::Result<Snapshot> {
        Err(io::Error::new(
            ErrorKind::NotFound,
            "no Hyprland or Sway socket identifies the windows on screen",
        ))
    }
}

#[cfg(test)]
mod tests {
    use rig_companion_proto::safety::check_privacy_visible;
    use rig_companion_proto::seat::RefusalCode;
    use serde_json::json;

    use super::*;

    fn hyprland() -> [Value; 4] {
        // The shape Hyprland 0.57 answers with, taken from a live session and trimmed.
        [
            json!([{"id": 0, "name": "eDP-1", "width": 3024, "height": 1964, "x": 0, "y": 0,
                "activeWorkspace": {"address": "1", "id": 1, "type": "normal", "name": "1"},
                "specialWorkspace": {"address": "", "type": "", "name": ""},
                "scale": 2, "transform": 0, "focused": true, "disabled": false}]),
            json!([
                {"address": "0xa", "mapped": true, "hidden": false, "at": [6, 49], "size": [750, 927],
                 "workspace": {"id": 1}, "floating": false, "class": "firefox", "pid": 22,
                 "pinned": false, "fullscreen": 0},
                {"address": "0xb", "mapped": true, "hidden": false, "at": [760, 49], "size": [740, 927],
                 "workspace": {"id": 1}, "floating": false, "class": "org.keepassxc.KeePassXC", "pid": 23,
                 "pinned": false, "fullscreen": 0},
                {"address": "0xc", "mapped": true, "hidden": false, "at": [0, 0], "size": [9, 9],
                 "workspace": {"id": 7}, "floating": false, "class": "", "initialClass": "", "pid": -1,
                 "pinned": false, "fullscreen": 2}
            ]),
            json!({"eDP-1": {"levels": {"0": [], "2": [{"address": "0x1", "namespace": "waybar"}], "3": []}}}),
            json!({"address": "0xa", "class": "firefox"}),
        ]
    }

    #[test]
    fn hyprland_answers_become_a_snapshot_that_sees_unfocused_windows() {
        let [m, c, l, a] = hyprland();
        let snap = parse_hyprland(&m, &c, &l, &a).unwrap();
        let monitor = snap.monitor(None).unwrap();
        assert_eq!(logical(monitor), Rect { x: 0.0, y: 0.0, w: 1512.0, h: 982.0 });
        assert_eq!(snap.visible().count(), 2, "workspace 7 is not on screen");
        assert!(snap.clients[2].fullscreen && !snap.clients[0].fullscreen);
        assert_eq!(snap.layers[0].namespace, "waybar");
        assert_eq!(snap.focused().unwrap().address, "0xa");
        assert_eq!(snap.at([800.0, 100.0]).next().unwrap().address, "0xb");
        let excluded = ["org.keepassxc.keepassxc".to_owned()];
        assert_eq!(
            check_privacy_visible(monitor, &snap.clients, &snap.layers, &excluded, &[]),
            Err(RefusalCode::ExcludedApp)
        );
    }

    #[test]
    fn an_unreadable_window_refuses_the_snapshot_instead_of_vanishing() {
        let [m, mut c, l, a] = hyprland();
        c[1].as_object_mut().unwrap().remove("workspace");
        assert_eq!(parse_hyprland(&m, &c, &l, &a), None);
    }

    #[test]
    fn what_hyprland_leaves_out_never_hides_a_window() {
        let excluded = ["org.keepassxc.keepassxc".to_owned()];
        let check = |[m, c, l, a]: &[Value; 4]| {
            let snap = parse_hyprland(m, c, l, a)?;
            Some(check_privacy_visible(snap.monitor(None)?, &snap.clients, &snap.layers, &excluded, &[]))
        };
        let refused = Some(Err(RefusalCode::ExcludedApp));
        for field in ["mapped", "hidden", "pinned", "floating", "fullscreen"] {
            let mut answers = hyprland();
            answers[1][1].as_object_mut().unwrap().remove(field);
            assert_eq!(check(&answers), refused, "without `{field}`");
        }
        // Unmapped by its own word it is not on screen; on a special workspace it is.
        let mut answers = hyprland();
        answers[1][1]["mapped"] = json!(false);
        assert_eq!(check(&answers), Some(Ok(())));
        let mut answers = hyprland();
        answers[1][1]["workspace"]["id"] = json!(-98);
        assert_eq!(check(&answers), Some(Ok(())));
        answers[0][0]["specialWorkspace"] = json!({"id": -98, "name": "special:pw"});
        assert_eq!(check(&answers), refused);
        answers[0][0]["specialWorkspace"] = json!({"name": "special:pw"});
        assert_eq!(check(&answers), None, "open, but which one is not said");
        answers[0][0].as_object_mut().unwrap().remove("specialWorkspace");
        assert_eq!(check(&answers), Some(Ok(())));
    }

    #[test]
    fn a_window_that_reaches_onto_a_monitor_is_on_it() {
        let [m, c, l, a] = hyprland();
        let mut snap = parse_hyprland(&m, &c, &l, &a).unwrap();
        let second = MonitorSnap { name: "DP-1".into(), x: 1512, active_workspace: 7, ..snap.monitors[0].clone() };
        snap.monitors.push(second);
        let on = |snap: &Snapshot, i: usize| snap.on(&snap.monitors[i]).map(|c| c.address.clone()).collect::<Vec<_>>();
        snap.clients[2].at = [1600, 0];
        assert_eq!((on(&snap, 0), on(&snap, 1)), (vec!["0xa".into(), "0xb".into()], vec!["0xc".into()]));
        snap.clients[2].at = [1508, 0];
        assert_eq!(on(&snap, 0), ["0xa", "0xb", "0xc"]);
    }

    #[test]
    fn a_terminal_that_cannot_be_told_from_the_agents_own_counts_as_it() {
        let [m, c, l, a] = hyprland();
        let mut snap = parse_hyprland(&m, &c, &l, &a).unwrap();
        snap.clients[1].class = Some("foot".into());
        snap.clients[2].class = Some("kitty".into());
        snap.clients[2].pid = Some(24);
        assert_eq!(snap.own(&[1, 24], false), ["0xc"], "found by its process");
        assert_eq!(snap.own(&[1, 22], false), ["0xa"], "an editor's built-in terminal");
        assert_eq!(snap.own(&[1], false), ["0xb", "0xc"], "found nowhere");
        assert_eq!(snap.own(&[1, 22], true), Vec::<String>::new());
    }

    #[test]
    fn only_events_that_move_the_desktop_count() {
        for quiet in ["windowtitle>>a", "activewindow>>foot,x", "openlayer>>rig-companion"] {
            assert!(!hyprland_event_counts(quiet), "{quiet}");
        }
        for loud in ["openwindow>>a,1,foot,x", "activewindowv2>>a", "openlayer>>swaync", "novel>>x"] {
            assert!(hyprland_event_counts(loud), "{loud}");
        }
    }

    #[test]
    fn this_process_descends_from_its_parent() {
        let pids = crate::shared::Own::default().pids();
        assert!(pids.contains(&std::process::id()));
        assert!(pids.contains(&std::os::unix::process::parent_id()));
        assert!(start_time(std::process::id()).is_some());
    }
}

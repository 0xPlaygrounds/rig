//! Private cutover between client builds. The workspace contains addresses,
//! drafts and receipt IDs, never host configuration, picker answers or an
//! event cursor without its corresponding snapshot.

use super::*;
use rig_harness::harness_protocol::{RunDir, fs};
use std::io;

const FORMAT: u32 = 1;
#[derive(Serialize, Deserialize)]
struct Saved {
    format: u32,
    protocol: u32,
    active: usize,
    tabs: Vec<SavedTab>,
}
#[derive(Serialize, Deserialize)]
struct SavedTab {
    address: Option<Address>,
    host: String,
    position: Position,
    windows: HashMap<String, usize>,
    focus: Option<String>,
    other: HashMap<String, Position>,
    pending: HashMap<Uuid, Option<(String, String)>>,
    live: Option<u32>,
    returned: HashMap<String, Vec<Returned>>,
}

fn load(routes: &[Route], wake: &Wake) -> io::Result<Workspace> {
    let mut workspace = Workspace::default();
    let Some(file) = std::env::var_os("RIG_CLIENT_HANDOFF") else {
        let local = routes
            .first()
            .ok_or_else(|| io::Error::other("no local environment"))?;
        let mut args = std::env::args().skip(1);
        let id = match args.next().as_deref() {
            Some("--resume" | "-r") => args.next(),
            _ => None,
        };
        workspace
            .tabs
            .push(Tab::start(local.clone(), id, wake.clone()));
        return Ok(workspace);
    };
    let saved: Saved = serde_json::from_slice(&fs::read(file)?)?;
    if saved.format != FORMAT
        || saved.protocol < rig_mux::wire::MIN_VERSION
        || saved.active >= saved.tabs.len()
    {
        return Err(io::Error::other("incompatible workspace or protocol"));
    }
    workspace.active = saved.active;
    for item in saved.tabs {
        let mut route = routes
            .iter()
            .find(|r| {
                r.name == item.host
                    && item.address.as_ref().is_none_or(|address| {
                        address.host == r.name
                            && (r.environment == address.environment || r.remote.is_none())
                    })
            })
            .cloned()
            .ok_or_else(|| io::Error::other("workspace environment changed"))?;
        let mut tab = if let Some(address) = item.address {
            route.environment = address.environment.clone();
            let mut tab =
                Tab::connect(route, "bridge", Some(address.session.clone()), wake.clone());
            tab.address = Some(address);
            tab
        } else {
            // Never repeat an ambiguous create, even on an explicit client reload.
            let mut tab = Tab::empty(route);
            tab.status = "offline · reopen from Sessions".into();
            tab
        };
        tab.windows = item.windows;
        tab.position = item.position;
        tab.focus = item.focus;
        tab.other = item.other;
        if item
            .live
            .is_some_and(|version| version < rig_mux::wire::MIN_VERSION)
        {
            return Err(io::Error::other("incompatible live owner"));
        }
        tab.restoring = item.live.is_some();
        tab.pending = item.pending;
        tab.returned = item.returned;
        workspace.tabs.push(tab);
    }
    Ok(workspace)
}

pub(super) fn start(world: &mut World) {
    let wake = world.resource::<Wake>().clone();
    match control::routes().and_then(|routes| Ok((load(&routes, &wake)?, routes))) {
        Ok((workspace, routes)) => {
            if let Some(tab) = workspace.tabs.get(workspace.active) {
                restore(world, &tab.position);
            }
            world.insert_resource(workspace);
            world.insert_resource(control::discover(routes, &wake));
            if let Ok(message) = std::env::var("RIG_NOTICE") {
                world.write_message(Notice::warn(None, message));
            }
        }
        Err(error) => {
            eprintln!("rig: could not restore client: {error}");
            world.write_message(AppExit::from_code(2));
        }
    }
}

fn save(world: &mut World, run: &RunDir) -> io::Result<()> {
    let position = capture(world);
    let mut workspace = world.resource_mut::<Workspace>();
    if let Some(tab) = workspace.current() {
        tab.position = position;
    }
    let mut tabs = Vec::new();
    for tab in &workspace.tabs {
        tabs.push(SavedTab {
            host: tab.route.name.clone(),
            address: tab.address.clone(),
            windows: tab.windows.clone(),
            position: tab.position.clone(),
            focus: tab.focus.clone(),
            other: tab.other.clone(),
            pending: tab.pending.clone(),
            returned: tab.returned.clone(),
            live: tab.runtime.and(tab.negotiated),
        });
    }
    let saved = Saved {
        format: FORMAT,
        protocol: rig_mux::wire::VERSION,
        active: workspace.active,
        tabs,
    };
    fs::replace(
        &run.path().join("client-handoff"),
        &serde_json::to_vec(&saved)?,
    )
}

#[derive(Default)]
pub(super) struct Progress {
    run: Option<RunDir>,
    ready: bool,
    status: String,
    waiting: Option<Instant>,
    cut: bool,
}

pub(super) fn supervise(world: &mut World, mut progress: Local<Progress>) {
    if progress.run.is_none() {
        progress.run = RunDir::from_env();
    }
    let Some(run) = progress.run.clone() else {
        return;
    };
    if !progress.ready {
        if world.resource::<rig_tui::TuiFrame>().screen.is_empty()
            || world.resource::<Workspace>().tabs.is_empty()
        {
            return;
        }
        let workspace = world.resource::<Workspace>();
        if workspace
            .tabs
            .iter()
            .any(|tab| tab.restoring && tab.status.contains("incompatible session protocol"))
        {
            eprintln!("rig: the client cannot resume this session protocol");
            world.write_message(AppExit::from_code(2));
            return;
        }
        // Let warm connections validate their version and render. Never
        // hold the workspace hostage to an offline or sleeping host.
        if std::env::var_os("RIG_CLIENT_HANDOFF").is_some()
            && workspace
                .tabs
                .iter()
                .any(|t| t.restoring && t.link.is_some())
        {
            if progress.waiting.get_or_insert_with(Instant::now).elapsed() < Duration::from_secs(10)
            {
                return;
            }
            // A sleeping host must not take both the trial and its fallback
            // down. Retry the bridge without repeating any pending action.
            for tab in &mut world.resource_mut::<Workspace>().tabs {
                if tab.restoring {
                    tab.restoring = false;
                    tab.runtime = None;
                    tab.link = None;
                    tab.status = "offline: waiting for session".into();
                    tab.retry = Instant::now() + Duration::from_secs(1);
                    tab.changed = true;
                }
            }
        }
        if let Err(error) = run.say_ready() {
            eprintln!("rig: client readiness failed: {error}");
            world.write_message(AppExit::from_code(1));
            return;
        }
        progress.ready = true;
    }
    let status = fs::read_to_string(run.path().join("client-build")).unwrap_or_default();
    if status != progress.status {
        if status.starts_with("failed") {
            world.write_message(Notice::error(None, status.clone()));
        }
        progress.status = status;
    }
    if !progress.cut && run.path().join("client-cutover").exists() {
        match save(world, &run) {
            Ok(()) => {
                progress.cut = true;
                world.write_message(AppExit::Success);
            }
            Err(error) => {
                let message = format!("Waiting to hand off: {error}");
                if progress.status != message {
                    world.write_message(Notice::warn(None, message.clone()));
                    progress.status = message;
                }
            }
        }
    }
}

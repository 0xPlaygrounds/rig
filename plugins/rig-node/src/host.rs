//! This machine's identity and links, held by one Rig at a time: the first that
//! starts with the plugin. What `rig node` asks for comes over a socket.

use std::fs;
use std::os::unix::net::UnixListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use rig_harness::companion::Companion;
use rig_harness::harness_protocol::node::{HELD_FLAG, Kind, Line};
use rig_harness::harness_protocol::{Home, env};
use rig_harness::prelude::*;
use rig_nodes::{PAIRING_DEFAULT, PairedNode, Pending, Target};
use tokio::runtime::Handle;
use tokio::time::timeout;

use crate::companion::{self, Choice, Reach};
use crate::tab::Tab;
use crate::{Client, go_on_apart, join, systems, wait_for_tools};

/// How long an invitation waits for the other machine.
const INVITED: Duration = Duration::from_secs(600);
/// How long the session has to drop what a machine had waiting.
const DROPPED: Duration = Duration::from_secs(10);
/// The command that reads and changes who is paired while no Rig runs.
const MACHINES: &str = "machines";
/// How long an exit waits until the other machines heard of it.
const FAREWELL: Duration = Duration::from_secs(1);

/// Lets the user's other machines reach the agents of this session, once they
/// are paired with `rig node invite` and `rig node pair`. Of several sessions on
/// one machine the first has the links, until it ends.
#[derive(Default)]
pub struct RigNodePlugin;

/// The links, for the targets of agents that come later.
#[derive(Resource)]
struct Links(PairedNode, Option<Tab>);

/// How many agents are at work.
#[derive(Resource, Default, Clone)]
struct Working(Arc<AtomicUsize>);

impl Plugin for RigNodePlugin {
    fn build(&self, app: &mut App) {
        systems(app);
        companion::add(app);
        let held = Flag::new(HELD_FLAG, "It runs in a terminal that `rig node` holds");
        app.add_flag(held.value("ID"))
            .add_front(Front::new(MACHINES).sessionless().on_command(
                MACHINES,
                "[unpair NAME]",
                "The paired machines, while no rig runs",
            ))
            .init_resource::<Working>()
            .add_command(
                "talk-to-33",
                "Have the fox and the voice talk to agent 33 of this rig again",
                |_: In<NoArgs>, mut companion: ResMut<Companion>| companion.0 = None,
            )
            .add_systems(
                PreUpdate,
                publish
                    .before(crate::answer)
                    .run_if(resource_exists::<Links>),
            )
            .add_systems(PostUpdate, count.after(ActivitySystems))
            .add_systems(
                Last,
                leave
                    .in_set(OnAppExitSystems)
                    .run_if(on_message::<AppExit>)
                    .run_if(resource_exists::<Links>),
            );
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(MACHINES) {
            app.add_systems(Startup, machines);
            return;
        }
        let world = app.world();
        let invoked = world.get_resource::<Invoked>();
        let (Some(invoked), None) = (invoked, std::env::var_os(env::DESCRIBE)) else {
            return;
        };
        // A run for one task is over too soon to be reached.
        if invoked.interactive() {
            let held = invoked.flag_value(HELD_FLAG).map(str::to_owned);
            reach(app, held);
        }
        // Without the links it still must not begin what a removed machine sent.
        if !app.world().contains_resource::<crate::Node>() {
            let dir = RigHome::of(app.world()).node();
            go_on_apart(app, dir);
        }
    }
}

/// Lets the other machines reach this rig, and says so or why not.
fn reach(app: &mut App, held: Option<String>) {
    let is_held = held.is_some();
    if is_held {
        wait_for_tools(app);
    }
    let notice = match open(app, held) {
        Ok(()) if is_held => Notice::info(
            None,
            "This rig keeps running with no window open. Ctrl+\\ twice closes this view, \
             and `rig node attach` shows it again.",
        ),
        Ok(()) => return,
        Err(why) => Notice::warn(None, why),
    };
    app.add_message::<Notice>();
    app.world_mut().write_message(notice);
}

/// Tells the other machines that this one goes, so that they look for it again at
/// once, and keeps the drafts of the tab.
fn leave(links: Res<Links>, runtime: Res<TokioRuntime>) {
    if let Some(tab) = &links.1 {
        tab.keep();
    }
    let _ = (runtime.0).block_on(async { timeout(FAREWELL, links.0.close()).await });
}

/// Takes the links and begins to answer, or says why not.
fn open(app: &mut App, held: Option<String>) -> Result<(), String> {
    let world = app.world();
    let home = RigHome::of(world);
    let session = world.get_resource::<SessionPaths>().and_then(|it| it.id());
    let session = session.ok_or("This session is not saved, so no other machine can reach it.")?;
    let session = session.to_string();
    let runtime = world.get_resource::<TokioRuntime>();
    let runtime = runtime.ok_or("There is no runtime for links to other machines.")?;
    let runtime = runtime.0.clone();

    let dir = home.node();
    let node = match runtime.block_on(PairedNode::open(&dir, &machine())) {
        Ok(node) => node,
        Err(_) if held_elsewhere(&home) => {
            return Err(
                "Another rig on this machine has the links to your other machines, so they \
                 reach that one and not this. This one works as usual. `rig node status` says \
                 which it is."
                    .to_owned(),
            );
        }
        Err(why) => {
            return Err(format!(
                "Your other machines cannot reach this rig: {why:#}"
            ));
        }
    };
    let client = {
        let peers = node.peers().into_iter().map(|(id, _)| id);
        join(app, node.id(), session.clone(), peers.collect())
    };
    let served = client.clone();
    let serving = node.clone();
    runtime.spawn(async move {
        let handler = move |pending: Pending| {
            let client = served.clone();
            let reads = pending.request().op.reads();
            async move { client.ask(reads, Box::new(|| pending.accept())).await }
        };
        serving.serve(handler).await;
    });
    let working = app.world_mut().get_resource_or_init::<Working>().0.clone();
    let reach = Reach::new(node.clone(), client.clone(), runtime.clone());
    app.insert_resource(reach.clone());
    let choice = app.world_mut().get_resource_or_init::<Choice>().clone();
    let tab = Tab::open(dir, node.clone(), reach, &runtime, choice);
    app.insert_resource(Links(node.clone(), tab.as_ref().ok().cloned()));
    let desk = Desk {
        node,
        tab: tab.map_err(|why| format!("there is no page for a browser: {why}")),
        client,
        runtime,
        session,
        working,
        held,
    };
    desk.open(&home).map_err(|why| {
        format!("`rig node` cannot speak with this rig: {why}. Your other machines reach it.")
    })
}

/// Says who is paired, or takes one out, where no Rig has the links.
fn machines(home: Res<RigHome>, invoked: Option<Res<Invoked>>, mut commands: Commands) {
    let words = invoked.as_ref().and_then(|invoked| invoked.command());
    let words = words.map_or(&[][..], |(_, words)| words);
    let dir = home.0.node();
    let said = match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => PairedNode::status_stopped(&dir).map_err(text),
        ["unpair", name] => PairedNode::unpair_stopped(&dir, name)
            .map(|()| format!("{name} is out. What it has waiting is dropped as rig starts."))
            .map_err(text),
        _ => Err("usage: rig machines [unpair NAME]".to_owned()),
    };
    let reason = match said {
        Ok(said) => {
            println!("{said}");
            ExitReason::Quit
        }
        Err(why) => {
            eprintln!("error: {why}");
            ExitReason::of(&AppExit::error())
        }
    };
    commands.trigger(Exit(reason));
}

/// Whether the Rig that has the links answers.
fn held_elsewhere(home: &Home) -> bool {
    let asked = Line::connect(home).and_then(|mut line| {
        line.say(Kind::Ask, "status")?;
        line.hear()
    });
    asked.is_ok()
}

/// A name for this machine that the others can use, from its own.
fn machine() -> String {
    let name = rustix::system::uname();
    let name = name.nodename().to_string_lossy();
    let name = name.split('.').next().unwrap_or_default();
    let fits = |letter: &char| letter.is_ascii_alphanumeric() || "-_".contains(*letter);
    let name: String = name.chars().filter(fits).take(32).collect();
    let name = name.trim_start_matches(['-', '_']);
    if name.is_empty() { "rig" } else { name }.to_owned()
}

/// Lets the paired machines ask for the agents that are new.
fn publish(links: Res<Links>, node: Res<crate::Node>, new: Query<&AgentId, Added<AgentId>>) {
    for id in &new {
        // It says why in the answer to `rig node status`.
        let _ = links.0.publish(Target {
            node: node.node.clone(),
            session: node.session.clone(),
            agent: id.0.clone(),
        });
    }
}

fn count(working: Res<Working>, agents: Query<&Activity, With<Agent>>) {
    let busy = agents.iter().filter(|activity| activity.status.works());
    working.0.store(busy.count(), Ordering::SeqCst);
}

/// What answers `rig node`.
#[derive(Clone)]
struct Desk {
    node: PairedNode,
    tab: Result<Tab, String>,
    client: Client,
    runtime: Handle,
    session: String,
    working: Arc<AtomicUsize>,
    /// The start that holds it, if one does.
    held: Option<String>,
}

impl Desk {
    fn open(self, home: &Home) -> std::io::Result<()> {
        let path = home.node_socket();
        // That of a Rig that is gone, as this one has the lock.
        match fs::remove_file(&path) {
            Err(why) if why.kind() != std::io::ErrorKind::NotFound => return Err(why),
            _ => {}
        }
        let listener = UnixListener::bind(&path)?;
        std::thread::Builder::new()
            .name("rig node".to_owned())
            .spawn(move || {
                for stream in listener.incoming() {
                    let desk = self.clone();
                    let line = stream.and_then(Line::new);
                    let Ok(mut line) = line else { continue };
                    let _ = std::thread::Builder::new().spawn(move || desk.serve(&mut line));
                }
            })?;
        Ok(())
    }

    fn serve(&self, line: &mut Line) {
        let Ok((Kind::Ask, request)) = line.hear() else {
            return;
        };
        let _ = match self.answer(&request, line) {
            Ok(text) => line.say(Kind::Done, &text),
            Err(why) => line.say(Kind::Failed, &why),
        };
    }

    fn answer(&self, request: &str, line: &mut Line) -> Result<String, String> {
        let working = self.working.load(Ordering::SeqCst);
        match request.split_once(' ').unwrap_or((request, "")) {
            ("held", "") => match &self.held {
                Some(held) => Ok(format!("{held} {working}")),
                None => Err(format!(
                    "the rig with process {}, which `rig node` does not hold, has the links to \
                     your other machines",
                    std::process::id()
                )),
            },
            ("status", "") => Ok(format!(
                "Process {} has the links, with the session {}. Agents at work: {working}.\n{}",
                std::process::id(),
                self.session,
                self.node.status().map_err(text)?
            )),
            ("open", page @ ("" | "built-in")) => {
                let tab = self.tab.as_ref().map_err(Clone::clone)?;
                if !page.is_empty() {
                    tab.built_in().map_err(text)?;
                }
                Ok(tab.invite().map_err(text)?.display().to_string())
            }
            ("invite", "") => self.invite(line),
            ("pair", "") => self.pair(line),
            ("unpair", name) if !name.is_empty() => {
                // What it has waiting first, in memory: the rest can fail or wait.
                let peers = self.node.peers().into_iter();
                let gone = peers
                    .filter(|(_, known)| known == name)
                    .map(|(id, _)| self.client.remove(id))
                    .last();
                self.node.unpair(name).map_err(text)?;
                let Some(gone) = gone else {
                    return Ok(format!("{name} is out."));
                };
                let gone = async { timeout(DROPPED, gone).await };
                Ok(match self.runtime.block_on(gone) {
                    Ok(Ok(())) => format!("{name} is out. What it had waiting is dropped."),
                    _ => format!(
                        "{name} is out. The session has not said yet that what {name} had waiting \
                         is dropped. At the latest it is when rig starts again."
                    ),
                })
            }
            // Not which: a pairing code can be in it.
            _ => Err("this rig does not know that request".to_owned()),
        }
    }

    fn invite(&self, line: &mut Line) -> Result<String, String> {
        line.say(Kind::Say, PAIRING_DEFAULT).map_err(text)?;
        self.runtime.block_on(self.node.online()).map_err(text)?;
        let (code, check) = self.node.invite().map_err(text)?;
        let said = format!(
            "On the other machine, run `rig node pair` and enter this code. It works once, for \
             ten minutes:\n\n{}\n",
            code.as_str()
        );
        line.say(Kind::Say, &said).map_err(text)?;
        let check = async { timeout(INVITED, check).await };
        let check = self.runtime.block_on(check);
        let check = check.map_err(|_| "nobody used the code in time")?;
        let check = check.map_err(|_| "the code was replaced by another")?;
        let (name, words) = (check.name.clone(), &check.words);
        let question =
            format!("{name} shows: {words}\nAre the name and both words the same there?");
        line.say(Kind::Confirm, &question).map_err(text)?;
        let yes = matches!(line.hear().map_err(text)?, (Kind::Answer, answer) if answer == "y");
        self.runtime.block_on(check.confirm(yes)).map_err(text)?;
        Ok(format!("{name} is paired."))
    }

    fn pair(&self, line: &mut Line) -> Result<String, String> {
        line.say(Kind::Say, PAIRING_DEFAULT).map_err(text)?;
        let question = "The code that the other machine shows";
        line.say(Kind::Secret, question).map_err(text)?;
        let (Kind::Answer, code) = line.hear().map_err(text)? else {
            return Err("there was no code".to_owned());
        };
        let shown = async |label: String| {
            let said = format!("Compare this with the other machine, and answer there:\n{label}");
            Ok(line.say(Kind::Say, &said)?)
        };
        let paired = self.runtime.block_on(self.node.pair(code.trim(), shown));
        Ok(format!("{} is paired.", paired.map_err(text)?))
    }
}

fn text(why: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> String {
    why.into().to_string()
}

#[cfg(test)]
mod tests;

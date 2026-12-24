//! Background mode's hands: named interface elements over AT-SPI2, acted on without moving the
//! pointer or the focus of the person at the desk.
//!
//! An application answers these calls when it likes, so they run on a thread of their own
//! ([`Worker`]) while the seat goes on listening. Dropping an [`Errand`] calls it off.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use rig_companion_proto::hud::Rect;
use rig_companion_proto::seat::{ClientSnap, Element, RefusalCode};
use zbus::blocking::{Connection, connection::Builder};
use zbus::zvariant::{DynamicType, OwnedObjectPath, OwnedValue, Type};

/// Most elements one observation lists.
const MAX_ELEMENTS: usize = 400;
/// Most nodes one walk visits.
const MAX_NODES: usize = 4_000;

/// Where an element lives, and what it was when it was observed.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub element: Element,
    /// The owning client's address.
    pub client: String,
    bus: String,
    path: String,
}

/// An element action.
#[derive(Clone, Debug)]
pub enum Verb {
    Press,
    Focus,
    Type(String),
}

/// A window whose application may be asked for its elements.
#[derive(Clone, Debug)]
pub struct Window {
    pub client: ClientSnap,
    /// Whether its process has no other window: only then is what the tree says about it.
    pub alone: bool,
}

/// Tells an errand that nobody waits for it any more.
#[derive(Clone, Debug, Default)]
pub struct Leash(Arc<AtomicBool>);

impl Leash {
    fn pull(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether to stop, and above all not to act any more.
    pub fn is_pulled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Work under way on the accessibility thread. Dropping it calls the work off.
pub struct Errand<T> {
    answer: Receiver<T>,
    leash: Leash,
}

impl<T> Errand<T> {
    /// The answer, if it is there.
    ///
    /// # Errors
    ///
    /// When there will never be one: the thread ended.
    pub fn take(&self) -> Result<Option<T>, String> {
        match self.answer.try_recv() {
            Ok(answer) => Ok(Some(answer)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err("the accessibility thread ended".to_owned()),
        }
    }

    /// Calls the work off, but keeps listening for how it ended.
    pub fn call_off(&self) {
        self.leash.pull();
    }
}

impl<T> Drop for Errand<T> {
    fn drop(&mut self) {
        self.leash.pull();
    }
}

/// The accessibility tree on a thread of its own, taking one errand at a time.
#[expect(clippy::type_complexity, reason = "the channel's payload is the worker's single private field")]
pub struct Worker(Sender<Box<dyn FnOnce(&mut dyn Accessibility) + Send>>);

impl Worker {
    pub fn new(mut a11y: Box<dyn Accessibility>) -> Self {
        let (work, errands) = channel::<Box<dyn FnOnce(&mut dyn Accessibility) + Send>>();
        let _ = std::thread::Builder::new()
            .name("accessibility".to_owned())
            .spawn(move || errands.into_iter().for_each(|work| work(&mut *a11y)));
        Self(work)
    }

    pub fn send<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut dyn Accessibility, &Leash) -> T + Send + 'static,
    ) -> Errand<T> {
        let (tx, answer) = channel();
        let leash = Leash::default();
        let held = leash.clone();
        // A thread that ended drops the work, and with it `tx`, which the errand reports.
        let _ = self.0.send(Box::new(move |a11y| {
            let _ = tx.send(work(a11y, &held));
        }));
        Errand { answer, leash }
    }
}

/// What holds the keyboard focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusField {
    /// The tree names it, and it takes a password.
    Password,
    /// The tree names it, and it does not.
    Plain,
    /// The application exposes no focused element.
    Unseen,
}

/// The accessibility tree, or a stand-in for it.
pub trait Accessibility: Send {
    /// The interactive elements of `windows`, within `limit`.
    fn elements(&mut self, windows: &[Window], limit: Duration, leash: &Leash) -> Result<Vec<Target>, String>;
    /// Whether the element is still what was observed, then acts on it, unless the leash was
    /// pulled by then.
    fn act(&mut self, target: &Target, verb: &Verb, leash: &Leash) -> Result<(), (RefusalCode, String)>;
    /// What the focused client's focus is on.
    fn focus(&mut self, client: &ClientSnap, leash: &Leash) -> FocusField;
}

/// The AT-SPI2 bus, connected when first needed.
#[derive(Default)]
pub struct Atspi {
    bus: Option<Connection>,
}

#[derive(Clone, Debug)]
struct Node {
    bus: String,
    path: String,
}

const ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const ROOT: &str = "/org/a11y/atspi/accessible/root";
const CALL: Duration = Duration::from_millis(400);

mod state {
    pub const EDITABLE: u32 = 7;
    pub const FOCUSED: u32 = 12;
    pub const FOCUSABLE: u32 = 11;
    pub const SENSITIVE: u32 = 24;
    pub const SHOWING: u32 = 25;
}

/// The two-word state set of a node.
#[derive(Clone, Copy, Default)]
struct States(u64);

impl States {
    fn has(self, bit: u32) -> bool {
        self.0 >> bit & 1 == 1
    }
}

/// Whether every character shown is one that stands for a hidden one.
fn is_masked(shown: &str) -> bool {
    !shown.is_empty()
        && shown
            .chars()
            .all(|c| matches!(c, '•' | '●' | '*' | '∗' | '⬤' | '·' | '\u{2055}'))
}

/// Whether a field takes, or may take, a password. The role settles it where the toolkit says
/// so. GTK 4 does not: its password entry is a plain `text box`, like any other. So what a
/// field shows and is called count too, and a `text box` with neither a name nor a password's
/// role is not known to be harmless.
fn is_secret(role: &str, name: &str, shown: &str) -> bool {
    const WORDS: [&str; 7] = [
        "password", "passphrase", "passcode", "passwd", "secret", "pin code", "one-time",
    ];
    let name = name.trim().to_lowercase();
    role.contains("password")
        || is_masked(shown)
        || WORDS.iter().any(|word| name.contains(word))
        || name == "pin"
        || (role == "text box" && name.is_empty())
}

const HIDES: &str = "does not show what is typed into it";
const CALLED_OFF: &str = "stopped after the first character";
const TEXT: &str = "org.a11y.atspi.Text";

/// Characters `from..to` as the application shows them.
fn shown(bus: &Connection, node: &Node, from: i32, to: i32) -> zbus::Result<String> {
    call(bus, node, TEXT, "GetText", &(from, to))
}

/// Whether an editable node takes, or may take, a password.
fn takes_secret(bus: &Connection, node: &Node, role: &str) -> bool {
    let start = shown(bus, node, 0, 8).unwrap_or_default();
    is_secret(role, &name(bus, node), &start)
}

fn call<R>(
    bus: &Connection,
    node: &Node,
    interface: &str,
    method: &str,
    args: &(impl serde::Serialize + DynamicType),
) -> zbus::Result<R>
where
    R: serde::de::DeserializeOwned + Type,
{
    bus.call_method(
        Some(node.bus.as_str()),
        node.path.as_str(),
        Some(interface),
        method,
        args,
    )?
    .body()
    .deserialize()
}

fn name(bus: &Connection, node: &Node) -> String {
    call::<OwnedValue>(
        bus,
        node,
        "org.freedesktop.DBus.Properties",
        "Get",
        &(ACCESSIBLE, "Name"),
    )
    .ok()
    .and_then(|value| String::try_from(value).ok())
    .unwrap_or_default()
}

fn role(bus: &Connection, node: &Node) -> zbus::Result<String> {
    call(bus, node, ACCESSIBLE, "GetRoleName", &())
}

fn states(bus: &Connection, node: &Node) -> zbus::Result<States> {
    let words: Vec<u32> = call(bus, node, ACCESSIBLE, "GetState", &())?;
    let word = |i: usize| u64::from(words.get(i).copied().unwrap_or(0));
    Ok(States(word(0) | word(1) << 32))
}

fn children(bus: &Connection, node: &Node) -> zbus::Result<Vec<Node>> {
    let found: Vec<(String, OwnedObjectPath)> = call(bus, node, ACCESSIBLE, "GetChildren", &())?;
    Ok(found
        .into_iter()
        .map(|(bus, path)| Node {
            bus,
            path: path.to_string(),
        })
        .collect())
}

impl Atspi {
    fn bus(&mut self) -> Result<Connection, String> {
        if let Some(bus) = &self.bus {
            return Ok(bus.clone());
        }
        let connect = || -> zbus::Result<Connection> {
            let session = Builder::session()?.method_timeout(CALL).build()?;
            let address: String = session
                .call_method(
                    Some("org.a11y.Bus"),
                    "/org/a11y/bus",
                    Some("org.a11y.Bus"),
                    "GetAddress",
                    &(),
                )?
                .body()
                .deserialize()?;
            Builder::address(address.as_str())?.method_timeout(CALL).build()
        };
        let bus = connect().map_err(|e| format!("the accessibility bus is unavailable: {e}"))?;
        Ok(self.bus.insert(bus).clone())
    }

    /// The registered applications of `clients`, matched by the process that owns their bus name.
    fn applications<'a>(
        bus: &Connection,
        clients: impl Iterator<Item = &'a ClientSnap> + Clone,
    ) -> zbus::Result<Vec<(Node, &'a ClientSnap)>> {
        let registry = Node {
            bus: "org.a11y.atspi.Registry".to_owned(),
            path: ROOT.to_owned(),
        };
        let mut found = Vec::new();
        for app in children(bus, &registry)? {
            let daemon = Node {
                bus: "org.freedesktop.DBus".to_owned(),
                path: "/org/freedesktop/DBus".to_owned(),
            };
            let pid: Option<u32> = call(
                bus,
                &daemon,
                "org.freedesktop.DBus",
                "GetConnectionUnixProcessID",
                &(app.bus.as_str(),),
            )
            .ok();
            if let Some(client) = clients.clone().find(|c| pid.is_some() && c.pid == pid) {
                found.push((app, client));
            }
        }
        Ok(found)
    }

    /// Visits the showing nodes below `root`, breadth first, until `visit` is satisfied.
    fn walk(
        bus: &Connection,
        root: Node,
        deadline: Instant,
        leash: &Leash,
        mut visit: impl FnMut(&Node, States) -> bool,
    ) {
        let mut queue = VecDeque::from([(root, true)]);
        for _ in 0..MAX_NODES {
            let Some((node, top)) = queue.pop_front() else {
                return;
            };
            if Instant::now() >= deadline || leash.is_pulled() {
                return;
            }
            let states = states(bus, &node).unwrap_or_default();
            // The application node itself never shows; hidden subtrees are skipped whole.
            if !top && !states.has(state::SHOWING) {
                continue;
            }
            if visit(&node, states) {
                return;
            }
            let below = children(bus, &node).unwrap_or_default();
            queue.extend(below.into_iter().map(|child| (child, false)));
        }
    }
}

impl Accessibility for Atspi {
    fn elements(&mut self, windows: &[Window], limit: Duration, leash: &Leash) -> Result<Vec<Target>, String> {
        let deadline = Instant::now() + limit;
        let bus = self.bus()?;
        let clients = windows.iter().map(|window| &window.client);
        let applications = Self::applications(&bus, clients).map_err(|e| {
            self.bus = None;
            format!("the accessibility registry did not answer: {e}")
        })?;
        let mut targets = Vec::new();
        for (app, client) in applications {
            // Window-relative extents can be placed only when one window owns them.
            let alone = windows.iter().any(|w| w.alone && w.client.address == client.address);
            Self::walk(&bus, app, deadline, leash, |node, states| {
                let editable = states.has(state::EDITABLE);
                if states.has(state::SENSITIVE)
                    && (editable || states.has(state::FOCUSABLE))
                    && let Ok(role) = role(&bus, node)
                {
                    let extents: Option<(i32, i32, i32, i32)> =
                        call(&bus, node, "org.a11y.atspi.Component", "GetExtents", &(1u32,)).ok();
                    let bounds = extents
                        .filter(|&(_, _, w, h)| alone && w > 0 && h > 0)
                        .map(|(x, y, w, h)| Rect {
                            x: (client.at[0] + x) as f32,
                            y: (client.at[1] + y) as f32,
                            w: w as f32,
                            h: h as f32,
                        });
                    targets.push(Target {
                        element: Element {
                            id: targets.len() as u32 + 1,
                            sensitive: role.contains("password")
                                || (editable && takes_secret(&bus, node, &role)),
                            role,
                            name: name(&bus, node),
                            app: client.class.clone(),
                            bounds,
                        },
                        client: client.address.clone(),
                        bus: node.bus.clone(),
                        path: node.path.clone(),
                    });
                }
                targets.len() >= MAX_ELEMENTS
            });
        }
        Ok(targets)
    }

    fn act(&mut self, target: &Target, verb: &Verb, leash: &Leash) -> Result<(), (RefusalCode, String)> {
        let gone = |what: String| (RefusalCode::StaleGeneration, what);
        let bus = self.bus().map_err(gone)?;
        let node = Node {
            bus: target.bus.clone(),
            path: target.path.clone(),
        };
        let id = target.element.id;
        let (role, states) = role(&bus, &node)
            .and_then(|role| Ok((role, states(&bus, &node)?)))
            .map_err(|e| gone(format!("element #{id} is gone: {e}")))?;
        if role != target.element.role || name(&bus, &node) != target.element.name {
            return Err(gone(format!("element #{id} is no longer what was observed")));
        }
        if !states.has(state::SHOWING) || !states.has(state::SENSITIVE) {
            return Err(gone(format!("element #{id} is no longer shown and enabled")));
        }
        // From here on something happens.
        let called_off = || (RefusalCode::Disarmed, "stopped before it was done".to_owned());
        if leash.is_pulled() {
            return Err(called_off());
        }
        let done: zbus::Result<bool> = match verb {
            Verb::Press => call(&bus, &node, "org.a11y.atspi.Action", "DoAction", &(0i32,)),
            Verb::Focus => call(&bus, &node, "org.a11y.atspi.Component", "GrabFocus", &()),
            Verb::Type(_) if role.contains("password") || takes_secret(&bus, &node, &role) => {
                return Err((
                    RefusalCode::PasswordField,
                    format!("element #{id} takes, or may take, a password"),
                ));
            }
            Verb::Type(_) if !states.has(state::EDITABLE) => {
                return Err((RefusalCode::Policy, format!("element #{id} takes no text")));
            }
            Verb::Type(text) => {
                let caret = call::<OwnedValue>(
                    &bus,
                    &node,
                    "org.freedesktop.DBus.Properties",
                    "Get",
                    &("org.a11y.atspi.Text", "CaretOffset"),
                )
                .ok()
                .and_then(|value| i32::try_from(value).ok())
                .unwrap_or(0)
                .max(0);
                let insert = |at: i32, text: &str| -> zbus::Result<bool> {
                    let chars = i32::try_from(text.chars().count()).unwrap_or(i32::MAX);
                    let edit = "org.a11y.atspi.EditableText";
                    call(&bus, &node, edit, "InsertText", &(at, text, chars))
                };
                // One character first: a field that does not show it back hides what it takes.
                let first = text.chars().next().map(String::from).unwrap_or_default();
                insert(caret, &first).and_then(|done| {
                    let echo = shown(&bus, &node, caret, caret + 1).unwrap_or_default();
                    if done && (echo.is_empty() || (is_masked(&echo) && echo != first)) {
                        let undone: zbus::Result<bool> = call(
                            &bus,
                            &node,
                            "org.a11y.atspi.EditableText",
                            "DeleteText",
                            &(caret, caret + 1),
                        );
                        eprintln!("rig-companion-seat: withdrew a character: {undone:?}");
                        return Err(zbus::Error::Failure(HIDES.to_owned()));
                    }
                    let rest = text.get(first.len()..).unwrap_or_default();
                    if done && !rest.is_empty() {
                        if leash.is_pulled() {
                            return Err(zbus::Error::Failure(CALLED_OFF.to_owned()));
                        }
                        return insert(caret + 1, rest);
                    }
                    Ok(done)
                })
            }
        };
        match done {
            Ok(true) => Ok(()),
            Ok(false) => Err((
                RefusalCode::Policy,
                format!("the application declined the action on element #{id}"),
            )),
            Err(zbus::Error::Failure(why)) if why == HIDES => Err((
                RefusalCode::PasswordField,
                format!("element #{id} {why}, as a password field does"),
            )),
            Err(zbus::Error::Failure(why)) if why == CALLED_OFF => Err(called_off()),
            Err(e) => Err((
                RefusalCode::Policy,
                format!("element #{id} does not support that action: {e}"),
            )),
        }
    }

    fn focus(&mut self, client: &ClientSnap, leash: &Leash) -> FocusField {
        let deadline = Instant::now() + Duration::from_millis(500);
        let Ok(bus) = self.bus() else {
            return FocusField::Unseen;
        };
        let mut field = FocusField::Unseen;
        for (app, _) in Self::applications(&bus, std::iter::once(client)).unwrap_or_default() {
            Self::walk(&bus, app, deadline, leash, |node, states| {
                if states.has(state::FOCUSED) {
                    // The deepest focused node wins; a role that cannot be read is not plain.
                    field = match role(&bus, node) {
                        Ok(role)
                            if role.contains("password")
                                || (states.has(state::EDITABLE)
                                    && takes_secret(&bus, node, &role)) =>
                        {
                            FocusField::Password
                        }
                        Ok(_) => FocusField::Plain,
                        Err(_) => FocusField::Unseen,
                    };
                }
                field == FocusField::Password
            });
        }
        field
    }
}

/// Elements read from a JSON file, logging every action back beside it. A `.slow` file beside
/// it holds how many milliseconds each answer takes, deaf to the leash as a hung application is;
/// a `.at` file, a program run at the end of each look for the focus.
#[cfg(feature = "test-replay")]
pub struct Scripted(pub std::path::PathBuf);

#[cfg(feature = "test-replay")]
impl Scripted {
    fn dawdle(&self) {
        let ms = std::fs::read_to_string(self.0.with_extension("slow")).unwrap_or_default();
        std::thread::sleep(Duration::from_millis(ms.trim().parse().unwrap_or(0)));
    }
}

#[cfg(feature = "test-replay")]
impl Accessibility for Scripted {
    fn elements(&mut self, windows: &[Window], _: Duration, _: &Leash) -> Result<Vec<Target>, String> {
        self.dawdle();
        let text = std::fs::read(&self.0).map_err(|e| e.to_string())?;
        let elements: Vec<Element> = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
        Ok(elements
            .into_iter()
            .filter_map(|element| {
                let client = &windows.iter().find(|w| w.client.class == element.app)?.client;
                Some(Target {
                    element,
                    client: client.address.clone(),
                    bus: String::new(),
                    path: String::new(),
                })
            })
            .collect())
    }

    fn act(&mut self, target: &Target, verb: &Verb, leash: &Leash) -> Result<(), (RefusalCode, String)> {
        use std::io::Write as _;
        let text = std::fs::read(&self.0).unwrap_or_default();
        let now: Vec<Element> = serde_json::from_slice(&text).unwrap_or_default();
        if !now.contains(&target.element) {
            return Err((
                RefusalCode::StaleGeneration,
                "element is no longer what was observed".to_owned(),
            ));
        }
        if matches!(verb, Verb::Type(_)) && target.element.sensitive {
            return Err((RefusalCode::PasswordField, "takes a password".to_owned()));
        }
        self.dawdle();
        if leash.is_pulled() {
            return Err((RefusalCode::Disarmed, "stopped before it was done".to_owned()));
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.0.with_extension("log"))
            .and_then(|mut log| writeln!(log, "{} {verb:?}", target.element.id))
            .map_err(|e| (RefusalCode::Policy, e.to_string()))
    }

    fn focus(&mut self, client: &ClientSnap, _: &Leash) -> FocusField {
        self.dawdle();
        let text = std::fs::read(self.0.with_extension("focus")).unwrap_or_default();
        let at = self.0.with_extension("at");
        if at.exists() {
            let _ = std::process::Command::new("sh").arg(at).status();
        }
        match (client.class.as_deref(), text.as_slice()) {
            (Some(_), b"password") => FocusField::Password,
            (Some(_), b"plain") => FocusField::Plain,
            _ => FocusField::Unseen,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_is_secret_by_its_role_its_name_what_it_shows_or_what_it_does_not_say() {
        for (role, name, shown) in [
            ("password text", "", ""),
            ("text box", "Password:", ""),
            ("entry", "Vault passphrase", "abc"),
            ("text box", "Code", "●●●"),
            ("entry", "", "****"),
            // GTK 4's password entry, exactly as Zenity's shows on the bus.
            ("text box", "", ""),
        ] {
            assert!(is_secret(role, name, shown), "{role} {name} {shown}");
        }
        for (role, name, shown) in [
            ("text box", "Name", ""),
            ("entry", "Search", "2 * 3"),
            ("text", "", ""),
            ("text box", "Shipping", ""),
        ] {
            assert!(!is_secret(role, name, shown), "{role} {name} {shown}");
        }
    }
}

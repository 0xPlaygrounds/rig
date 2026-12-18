//! Each reader has a bounded queue of whole batches. A stalled reader loses
//! the connection, not a command or an arbitrary prefix of the next
//! snapshot, and a reader that left is forgotten as soon as its input ends.
//!
//! A command's receipt is kept by its id: a repeat answers what the first
//! got, and a journal of ids and outcomes (never of what was asked) lets
//! the runtime after a reload still say what became of a command sent to
//! the one before.

use crate::wire::{
    self, AgentState, ChoiceList, Intent, Item, LiveCall, Receipt, Request, State, Update as Record,
};
use crossbeam_channel::{Receiver, Sender, bounded};
use rig_harness::pick::{Highlighted, PickPreview, TickOnAnswer, Ticked};
use rig_harness::prelude::*;
use rig_harness::rig_core::message::{Message as Chat, Text, ToolResultContent};
use rig_harness::rig_tools::workspace::{Listing, Workspace};
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::{
    fs::{OpenOptionsExt, PermissionsExt},
    net::{UnixListener, UnixStream},
};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Instant;
use uuid::Uuid;

/// Connections served at once, subscribed or not.
const CLIENTS: usize = 16;
/// Receipts kept, in memory and from the runtime before.
const RECEIPTS: usize = 8192;
/// Batches a reader may fall behind before it loses the connection.
const BEHIND: usize = 32;
/// The least time between two batches of changes.
const QUIET: Duration = Duration::from_millis(33);
/// How long an owner nobody uses stays: no reader, no message, no turn.
const ABANDONED: Duration = Duration::from_secs(60);
/// Passes of `publish` an answered choice stays hidden while its entity
/// lives unchanged, before it is offered again: a refused answer.
const ANSWERED: u8 = 8;

/// Paths of the project a reader is sent for `@` completion.
const PATHS: usize = 2048;
/// How long a walk of the project serves the readers that subscribe.
const PATHS_FRESH: Duration = Duration::from_secs(30);

/// The records of one frame, written in order or not at all.
type Batch = Arc<Vec<Record>>;
/// The input thread also owns a sender. Dropping only the publication
/// handle would strand a client on its last snapshot, still able to act.
#[derive(Clone)]
struct Output {
    queue: Sender<Batch>,
    socket: Arc<UnixStream>,
}

impl Output {
    fn try_send(&self, batch: Batch) -> Result<(), crossbeam_channel::TrySendError<Batch>> {
        self.queue.try_send(batch).inspect_err(|_| {
            let _ = self.socket.shutdown(Shutdown::Both);
        })
    }

    fn same_channel(&self, other: &Self) -> bool {
        self.queue.same_channel(&other.queue)
    }
}

enum Event {
    Request(Request),
    /// The reader's input ended.
    Gone,
}

struct Input {
    from: Output,
    event: Event,
}

fn one(record: Record) -> Batch {
    Arc::new(vec![record])
}

/// What became of each command, by its id.
struct Receipts {
    /// This runtime's, with the hash of what was asked.
    now: HashMap<Uuid, (u64, Receipt)>,
    /// The journal of the runtimes before this one.
    earlier: HashMap<Uuid, Receipt>,
    journal: Option<std::fs::File>,
    /// Receipts given whose commands the agent has not taken in yet.
    unwritten: Vec<(Uuid, Receipt)>,
}

impl Receipts {
    /// The receipts journalled at `path`, compacted to the last
    /// [`RECEIPTS`]; without a path, or one that cannot be written, they
    /// are kept in memory alone.
    fn open(path: Option<&Path>) -> Self {
        let mut earlier = HashMap::new();
        let mut journal = None;
        if let Some(path) = path {
            let text = std::fs::read_to_string(path).unwrap_or_default();
            let kept: Vec<(Uuid, Receipt)> = text.lines().filter_map(journalled).collect();
            let skip = kept.len().saturating_sub(RECEIPTS);
            let mut compact = String::new();
            for (id, receipt) in kept.into_iter().skip(skip) {
                if let Some(line) = journal_line(id, receipt) {
                    compact.push_str(&line);
                }
                earlier.insert(id, receipt);
            }
            journal = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(path)
                .and_then(|mut file| file.write_all(compact.as_bytes()).map(|()| file))
                .ok();
        }
        Self {
            now: HashMap::new(),
            earlier,
            journal,
            unwritten: Vec::new(),
        }
    }

    /// The receipt of a command sent before with this `id`: its own when
    /// `key`, the hash of what is asked, is the same, a conflict when not.
    /// Only Status may recover an earlier receipt: the journal knows no hash.
    fn seen(&self, id: &Uuid, key: u64) -> Option<Receipt> {
        if let Some((asked, receipt)) = self.now.get(id) {
            return Some(if *asked == key {
                *receipt
            } else {
                Receipt::Conflict
            });
        }
        self.earlier.contains_key(id).then_some(Receipt::Conflict)
    }

    fn status(&self, id: &Uuid) -> Receipt {
        (self.now.get(id).map(|known| known.1))
            .or_else(|| self.earlier.get(id).copied())
            .unwrap_or(Receipt::Unknown)
    }

    /// Whether this runtime keeps no more receipts: it then takes no new
    /// command, as forgetting one would let its repeat run again.
    fn full(&self) -> bool {
        self.now.len() >= RECEIPTS
    }

    /// Keeps `receipt` for `id`. The journal gets it only with
    /// [`Self::written`], once the command was handed over.
    fn record(&mut self, id: Uuid, key: u64, receipt: Receipt) {
        self.now.insert(id, (key, receipt));
        self.unwritten.push((id, receipt));
    }

    /// Journals the receipts given since the last call. Call it once the
    /// commands they stand for were applied, so a runtime that died before
    /// leaves no receipt for a command the agent never got.
    fn written(&mut self) {
        for (id, receipt) in self.unwritten.drain(..) {
            if let (Some(file), Some(line)) = (&mut self.journal, journal_line(id, receipt))
                && file.write_all(line.as_bytes()).is_err()
            {
                self.journal = None;
            }
        }
    }
}

/// A journal line: the id and a letter for the outcome, nothing of the
/// command. Outcomes that say nothing final are not journalled.
fn journal_line(id: Uuid, receipt: Receipt) -> Option<String> {
    let letter = match receipt {
        Receipt::Delivered => 'D',
        Receipt::Stale => 'S',
        Receipt::Rejected => 'R',
        Receipt::Busy | Receipt::Unknown | Receipt::Conflict => return None,
    };
    Some(format!("{id} {letter}\n"))
}

fn journalled(line: &str) -> Option<(Uuid, Receipt)> {
    let (id, letter) = line.split_once(' ')?;
    let receipt = match letter {
        "D" => Receipt::Delivered,
        "S" => Receipt::Stale,
        "R" => Receipt::Rejected,
        _ => return None,
    };
    Some((id.parse().ok()?, receipt))
}

/// A choice as offered: its list, and when it was first offered among the
/// others.
struct Offered {
    actions: Actions,
    order: u64,
    list: ChoiceList,
}

// Labels alone cannot identify an answer. Keep commands and choice IDs
// private to the owner, including the target of an implicit picker.
#[derive(PartialEq)]
enum Actions {
    Commands(Option<Entity>, Vec<String>),
    Answers(Option<Entity>, Vec<String>),
}

impl Actions {
    fn picker(picker: &Picker, shown: Option<Entity>) -> Self {
        Self::Commands(
            picker.agent.or(shown),
            picker
                .items
                .iter()
                .map(|item| item.command.clone())
                .collect(),
        )
    }
    fn ask(ask: &Ask, agent: Option<&ForAgent>) -> Self {
        Self::Answers(
            agent.map(|a| a.0),
            ask.choices.iter().map(|item| item.id.clone()).collect(),
        )
    }
}

impl Offered {
    fn update(&mut self, actions: Actions, list: ChoiceList) {
        self.list = revised((self.actions == actions).then_some(&self.list), list);
        self.actions = actions;
    }
}

/// The lists offered, oldest first, whatever the map's order.
fn ordered<K>(choices: &HashMap<K, Offered>) -> Vec<ChoiceList> {
    let mut offered: Vec<&Offered> = choices.values().collect();
    offered.sort_by_key(|offered| offered.order);
    offered.into_iter().map(|o| o.list.clone()).collect()
}

/// Whether `answer` is one `list` offers: closing it, or positions of its
/// items in rising order, one at most unless it takes several, and text
/// only where it takes text.
fn offers(list: &ChoiceList, answer: Option<&(Vec<usize>, Option<String>)>) -> bool {
    let Some((items, text)) = answer else {
        return true;
    };
    items.iter().all(|item| *item < list.items.len())
        && items.iter().zip(items.iter().skip(1)).all(|(a, b)| a < b)
        && (list.multiple || items.len() <= 1)
        && (list.free_text || text.is_none())
}

/// The version to speak with a client whose first request is `first`, for
/// the session `session`; else why it is refused. Nothing the client sent
/// is repeated back.
fn negotiate(first: &Request, session: &str) -> Result<u32, String> {
    let Request::Subscribe {
        version,
        session: wanted,
    } = first
    else {
        return Err("a connection starts by subscribing".into());
    };
    if wanted != session {
        return Err("this owner serves another session".into());
    }
    if *version < wire::MIN_VERSION {
        return Err(format!(
            "this owner speaks versions {} to {}",
            wire::MIN_VERSION,
            wire::VERSION
        ));
    }
    Ok((*version).min(wire::VERSION))
}

#[derive(Resource)]
struct Owner {
    runtime: Uuid,
    socket: std::path::PathBuf,
    closed: Arc<AtomicBool>,
    input: Receiver<Input>,
    readers: Vec<Output>,
    /// Readers that subscribed and have no snapshot yet.
    pending: Vec<Output>,
    hashes: std::collections::hash_map::RandomState,
    receipts: Receipts,
    choices: HashMap<Entity, Offered>,
    offered: u64,
    /// Choices a reader answered, hidden for so many more passes.
    answered: HashMap<Entity, u8>,
    notices: VecDeque<(u64, Option<String>, NoticeLevel, String)>,
    sequence: u64,
    last: Option<State>,
    /// When the last batch of changes went out.
    sent: Option<Instant>,
    /// Asks for a frame once [`QUIET`] passed.
    nudge: Sender<()>,
    /// Since when nobody uses the owner, which the nudging thread watches.
    alone: Option<Instant>,
    lonely: Arc<AtomicBool>,
    /// The reader that last sent each agent a message: text the agent
    /// gives back goes to it alone.
    authors: HashMap<Entity, Output>,
    /// The last walk of the project, and when.
    paths: Arc<Mutex<Option<(Instant, Batch)>>>,
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.socket);
        let _ = std::fs::remove_file(&self.socket);
    }
}

pub(super) fn install(app: &mut App) {
    if app.world().contains_resource::<launcher::Refused>() {
        return;
    }
    let Some(id) = app
        .world()
        .get_resource::<SessionPaths>()
        .and_then(|p| p.id())
    else {
        app.refuse_run("the session front needs a launcher session".into());
        return;
    };
    let dir = RigHome::of(app.world())
        .root()
        .join("mux")
        .join(id.as_str());
    let wake = app
        .world()
        .get_resource::<Wake>()
        .cloned()
        .unwrap_or_default();
    match listen(dir, id.to_string(), wake) {
        Ok(owner) => {
            app.world_mut().spawn((Answerer::default(), ShowsPickers));
            app.insert_resource(rig_harness::ask::ExplicitAnswers)
                .insert_resource(owner)
                .add_systems(PreUpdate, receive)
                .add_systems(PostUpdate, (remember, recall, publish).chain());
        }
        Err(error) => {
            app.refuse_run(format!("cannot open the session socket: {error}"));
        }
    }
}

fn listen(dir: std::path::PathBuf, session: String, wake: Wake) -> io::Result<Owner> {
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(io::Error::other("expected a private holder directory"));
    }
    let socket = dir.join("agent.sock");
    // The launcher's session lock excludes another writer across a reload.
    if socket.try_exists()? {
        std::fs::remove_file(&socket)?;
    }
    let listener = UnixListener::bind(&socket)?;
    let receipts = Receipts::open(Some(&dir.join("receipts")));
    let (tx, input) = bounded(64);
    let closed = Arc::new(AtomicBool::new(false));
    let stop = closed.clone();
    let runtime = Uuid::new_v4();
    let listener_wake = wake.clone();
    let (nudge, nudged) = bounded::<()>(1);
    let lonely = Arc::new(AtomicBool::new(false));
    let watched = lonely.clone();
    // Frames come only when asked for: after a held-back batch, and now
    // and then while nobody uses the owner, so it can give up.
    std::thread::Builder::new()
        .name("mux-nudge".into())
        .spawn(move || {
            loop {
                match nudged.recv_timeout(Duration::from_secs(5)) {
                    Ok(()) => {
                        std::thread::sleep(QUIET);
                        wake.wake();
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        if watched.load(Ordering::Acquire) {
                            wake.wake();
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            }
        })?;
    std::thread::Builder::new()
        .name("mux-listen".into())
        .spawn(move || {
            let permits = Arc::new(());
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                if stop.load(Ordering::Acquire) {
                    break;
                }
                if Arc::strong_count(&permits) > CLIENTS {
                    continue;
                }
                let permit = permits.clone();
                let tx = tx.clone();
                let wake = listener_wake.clone();
                let id = session.clone();
                let _ = std::thread::Builder::new()
                    .name("mux-input".into())
                    .spawn(move || {
                        let _permit = permit;
                        let _ = attach(stream, id, runtime, tx, wake);
                    });
            }
        })?;
    Ok(Owner {
        hashes: Default::default(),
        runtime,
        socket,
        closed,
        input,
        readers: Vec::new(),
        pending: Vec::new(),
        receipts,
        choices: HashMap::new(),
        offered: 0,
        answered: HashMap::new(),
        notices: VecDeque::new(),
        sequence: 0,
        last: None,
        sent: None,
        nudge,
        alone: None,
        lonely,
        authors: HashMap::new(),
        paths: Arc::default(),
    })
}

fn attach(
    mut stream: UnixStream,
    session: String,
    runtime: Uuid,
    tx: Sender<Input>,
    wake: Wake,
) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let first = wire::read::<Request>(&mut reader)?;
    let version = match negotiate(&first, &session) {
        Ok(version) => version,
        Err(why) => return wire::write(&mut stream, &Record::Refused(why)),
    };
    wire::write(
        &mut stream,
        &Record::Welcome {
            version,
            session,
            runtime,
            capabilities: wire::CAPABILITIES.map(String::from).to_vec(),
        },
    )?;
    stream.set_read_timeout(None)?;
    let (queue, out) = bounded::<Batch>(BEHIND);
    let from = Output {
        queue,
        socket: Arc::new(stream.try_clone()?),
    };
    std::thread::Builder::new()
        .name("mux-output".into())
        .spawn(move || {
            // Ends when the owner forgets the reader, or it stops reading.
            'batches: while let Ok(batch) = out.recv() {
                for record in batch.iter() {
                    if wire::write_update(&mut stream, record).is_err() {
                        break 'batches;
                    }
                }
            }
            let _ = stream.shutdown(Shutdown::Both);
        })?;
    let mut request = first;
    loop {
        let event = Event::Request(request);
        if tx
            .send(Input {
                from: from.clone(),
                event,
            })
            .is_err()
        {
            return Ok(());
        }
        wake.wake();
        match wire::read(&mut reader) {
            // A connection subscribes once.
            Ok(Request::Subscribe { .. }) | Err(_) => break,
            Ok(next) => request = next,
        }
    }
    // The owner forgets the reader now, not when its queue fills.
    let event = Event::Gone;
    if tx.send(Input { from, event }).is_ok() {
        wake.wake();
    }
    Ok(())
}

fn remember(mut owner: ResMut<Owner>, mut notices: MessageReader<Notice>, agents: Query<&AgentId>) {
    for notice in notices.read() {
        let id = owner.notices.back().map_or(1, |item| item.0 + 1);
        let agent = notice
            .agent
            .and_then(|e| agents.get(e).ok())
            .map(|a| a.0.clone());
        owner
            .notices
            .push_back((id, agent, notice.level, notice.text.clone()));
        if owner.notices.len() > 128 {
            owner.notices.pop_front();
        }
    }
}

fn page(agent: &str, conversation: &Conversation, before: usize, from: Option<usize>) -> Record {
    let end = before.min(conversation.messages().len());
    let start = from
        .unwrap_or_else(|| end.saturating_sub(wire::PAGE))
        .clamp(end.saturating_sub(wire::WINDOW), end);
    let entries = (start..end)
        .filter_map(|index| conversation.entry(index))
        .filter_map(public_entry)
        .collect();
    Record::History {
        agent: agent.into(),
        revision: conversation.revision(),
        start,
        requested: from.is_some(),
        entries,
    }
}

/// The entry as a reader may see it: what was said and done, without the
/// system prompt, reasoning, attachments, a provider's own form of a block
/// or the bytes of an image. A tool call keeps its id, name and arguments,
/// and a tool result its text and structured value.
fn public_entry(mut entry: Entry) -> Option<Entry> {
    let visible = match entry.message.as_ref() {
        Chat::System { .. } => return None,
        Chat::User { content } => Chat::User {
            content: content
                .iter()
                .filter_map(|part| match part {
                    UserContent::Text(t) => {
                        rig_harness::rig_core::conversation::unattached(&t.text)
                            .is_none()
                            .then(|| UserContent::Text(Text::new(t.text.clone())))
                    }
                    UserContent::ToolResult(result) => {
                        let mut result = result.clone();
                        for part in &mut result.content {
                            match part {
                                ToolResultContent::Text(text) => {
                                    *text = Text::new(text.text.clone());
                                }
                                ToolResultContent::Image(_) => {
                                    *part = ToolResultContent::Text(Text::new("[image]"));
                                }
                                // The tool's own structured answer.
                                _ => {}
                            }
                        }
                        Some(UserContent::ToolResult(result))
                    }
                    _ => None,
                })
                .collect(),
        },
        Chat::Assistant(reply) => Chat::Assistant(AssistantMessage::new(
            reply
                .content
                .iter()
                .filter(|block| {
                    matches!(
                        block,
                        AssistantContent::Text(_) | AssistantContent::ToolCall(_)
                    )
                })
                .map(AssistantContent::canonical)
                .collect(),
        )),
    };
    entry.message = Arc::new(visible);
    Some(entry)
}

/// The files among `files` under `root` and the directories that hold
/// them, relative to it, each directory once before what it holds and
/// ending in `/`, as the terminal view lists them for `@`; no more than
/// `limit`, and whether there were more.
fn relative_paths(root: &Path, files: &[PathBuf], limit: usize) -> (Vec<String>, bool) {
    // A first name `~` or one with a `:` goes after `./`, so it is not
    // read as the home directory or as `HOST:PATH`.
    let text = |path: &Path| {
        let text = path.to_string_lossy().into_owned();
        let first = text.split('/').next().unwrap_or_default();
        if first == "~" || first.contains(':') {
            format!("./{text}")
        } else {
            text
        }
    };
    let mut paths = Vec::new();
    let mut directories = std::collections::HashSet::new();
    for file in files {
        let Ok(relative) = file.strip_prefix(root) else {
            continue;
        };
        if paths.len() >= limit {
            paths.truncate(limit);
            return (paths, true);
        }
        let start = paths.len();
        for directory in relative.ancestors().skip(1) {
            if directory.as_os_str().is_empty() || !directories.insert(directory) {
                break;
            }
            paths.push(format!("{}/", text(directory)));
        }
        if let Some(added) = paths.get_mut(start..) {
            added.reverse();
        }
        paths.push(text(relative));
    }
    let more = paths.len() > limit;
    paths.truncate(limit);
    (paths, more)
}

/// Sends `to` the project's paths, walked off the main thread unless a
/// walk of the last [`PATHS_FRESH`] is kept. A walk that fails sends none.
fn send_paths(
    kept: &Arc<Mutex<Option<(Instant, Batch)>>>,
    workspace: Arc<dyn Workspace>,
    root: PathBuf,
    to: Output,
) {
    let kept = kept.clone();
    let _ = std::thread::Builder::new()
        .name("mux-paths".into())
        .spawn(move || {
            let fresh = kept.lock().ok().and_then(|kept| {
                (kept.as_ref())
                    .filter(|(at, _)| at.elapsed() < PATHS_FRESH)
                    .map(|(_, batch)| batch.clone())
            });
            let batch = match fresh {
                Some(batch) => batch,
                None => {
                    let Ok(listed) = workspace.files(&root, None, Listing::Visible) else {
                        return;
                    };
                    let (paths, more) = relative_paths(&root, &listed.files, PATHS);
                    let batch = one(Record::Paths { paths, more });
                    if let Ok(mut kept) = kept.lock() {
                        *kept = Some((Instant::now(), batch.clone()));
                    }
                    batch
                }
            };
            let _ = to.try_send(batch);
        });
}

/// Gives text an agent did not take back to the reader that sent it.
fn recall(owner: Res<Owner>, mut recalled: MessageReader<Recalled>, agents: Query<&AgentId>) {
    for back in recalled.read() {
        if let (Some(author), Ok(agent)) = (owner.authors.get(&back.agent), agents.get(back.agent))
        {
            let _ = author.try_send(one(Record::Recalled {
                agent: agent.0.clone(),
                text: back.text.clone(),
                why: back.why.clone(),
            }));
        }
    }
}

fn receive(
    mut owner: ResMut<Owner>,
    agents: Query<(Entity, &AgentId, &Conversation)>,
    project: (Option<Res<ProjectWorkspace>>, Option<Res<ProjectRoot>>),
    shown: Res<ShownAgent>,
    pickers: Query<&Picker>,
    asks: Query<(&Ask, Option<&ForAgent>), Without<Outcome>>,
    mut commands: Commands,
) {
    let owner = &mut *owner;
    let current = |entity: Entity, offered: &Offered| {
        pickers
            .get(entity)
            .map(|p| Actions::picker(p, shown.0))
            .or_else(|_| asks.get(entity).map(|(q, a)| Actions::ask(q, a)))
            .is_ok_and(|actions| actions == offered.actions)
    };
    for Input { from, event } in owner.input.try_iter().take(64) {
        let request = match event {
            Event::Request(request) => request,
            Event::Gone => {
                owner.readers.retain(|peer| !peer.same_channel(&from));
                owner.pending.retain(|peer| !peer.same_channel(&from));
                owner.authors.retain(|_, peer| !peer.same_channel(&from));
                continue;
            }
        };
        match request {
            Request::Subscribe { .. } => {
                if owner.readers.len() + owner.pending.len() >= CLIENTS {
                    let _ = from.try_send(one(Record::Refused("too many clients".into())));
                } else {
                    if let (Some(workspace), Some(root)) = (&project.0, &project.1) {
                        send_paths(
                            &owner.paths,
                            workspace.0.clone(),
                            root.0.clone(),
                            from.clone(),
                        );
                    }
                    // Only this reader gets the whole state (`publish`).
                    owner.pending.push(from);
                }
            }
            Request::Older {
                agent,
                before,
                from: lower,
                ..
            } => {
                // Answered at the revision there is: a reader that asked
                // about another one sees so and starts over.
                let found = agents.iter().find(|(_, id, _)| id.0 == agent);
                let record = match found {
                    Some((_, _, conversation)) => page(&agent, conversation, before, lower),
                    None => Record::History {
                        agent,
                        revision: 0,
                        start: 0,
                        requested: true,
                        entries: Vec::new(),
                    },
                };
                let _ = from.try_send(one(record));
            }
            Request::Status(id) => {
                let receipt = owner.receipts.status(&id);
                // A delivery receipt may cross the connection only after
                // earlier deferred commands have reached their observers.
                commands.queue(move |_: &mut World| {
                    let _ = from.try_send(one(Record::Outcome { id, receipt }));
                });
            }
            Request::Look {
                runtime,
                token,
                highlighted,
                ticked,
            } => {
                // Set where a front at this machine sets them, in the order
                // the reader sent them: an answer that follows finds them.
                let looked = (owner.choices.iter())
                    .find(|(e, offered)| offered.list.token == token && current(**e, offered))
                    .filter(|_| runtime == owner.runtime);
                if let Some((entity, offered)) = looked {
                    let count = offered.list.items.len();
                    let mut entity = commands.entity(*entity);
                    match highlighted.filter(|at| *at < count) {
                        Some(at) => {
                            entity.try_insert(Highlighted(at));
                        }
                        None => {
                            entity.try_remove::<Highlighted>();
                        }
                    }
                    if offered.list.multiple
                        && let Some(ticked) = ticked
                    {
                        let mut ticked: Vec<usize> =
                            ticked.into_iter().filter(|at| *at < count).collect();
                        ticked.sort_unstable();
                        ticked.dedup();
                        entity.try_insert(Ticked(ticked));
                    }
                }
            }
            Request::Act {
                runtime,
                id,
                intent,
            } => {
                use std::hash::BuildHasher;
                // Kept in memory alone, and keyed anew by every runtime.
                let key = owner
                    .hashes
                    .hash_one(serde_json::to_vec(&intent).unwrap_or_default());
                let receipt = if let Some(known) = owner.receipts.seen(&id, key) {
                    known
                } else if runtime != owner.runtime {
                    // Addressed to a runtime that is gone: never run here.
                    Receipt::Stale
                } else if owner.receipts.full() {
                    Receipt::Busy
                } else {
                    let find = |agent: &str| {
                        agents
                            .iter()
                            .find(|(_, a, _)| a.0 == agent)
                            .map(|(e, ..)| e)
                    };
                    let result = match intent {
                        Intent::Submit {
                            agent,
                            text,
                            mode,
                            literal,
                        } => find(&agent).map_or(Receipt::Stale, |e| {
                            let event = Deliver::new(e, text, mode);
                            commands.trigger(if literal { event.literal() } else { event });
                            owner.authors.insert(e, from.clone());
                            Receipt::Delivered
                        }),
                        Intent::Command { agent, line } => {
                            find(&agent).map_or(Receipt::Stale, |e| {
                                commands.queue(rig_harness::rig_ecs::commands::run_chosen(e, line));
                                Receipt::Delivered
                            })
                        }
                        Intent::Interrupt { agent } => find(&agent).map_or(Receipt::Stale, |e| {
                            commands.trigger(StopTurn::new(e));
                            Receipt::Delivered
                        }),
                        Intent::Pick { token, answer } => {
                            let offered = owner
                                .choices
                                .iter()
                                .find(|(e, offered)| {
                                    offered.list.token == token && current(**e, offered)
                                })
                                .map(|(e, offered)| (*e, offers(&offered.list, answer.as_ref())));
                            match offered {
                                // The token of a list since changed or answered.
                                None => Receipt::Stale,
                                Some((_, false)) => Receipt::Rejected,
                                Some((e, true)) => {
                                    owner.choices.remove(&e);
                                    owner.answered.insert(e, ANSWERED);
                                    commands.trigger(Pick::person(
                                        e,
                                        answer.map(|(items, text)| Chosen { items, text }),
                                    ));
                                    Receipt::Delivered
                                }
                            }
                        }
                        Intent::Stop => {
                            commands.trigger(Exit(ExitReason::Quit));
                            Receipt::Delivered
                        }
                    };
                    owner.receipts.record(id, key, result);
                    result
                };
                // A delivery receipt may cross the connection only after
                // earlier deferred commands have reached their observers.
                commands.queue(move |_: &mut World| {
                    let _ = from.try_send(one(Record::Outcome { id, receipt }));
                });
            }
        }
    }
}

/// Whether an answer's positions mean the same in `new` as in `old`: the
/// same items in the same places, taken the same way.
fn same_shape(old: &ChoiceList, new: &ChoiceList) -> bool {
    old.title == new.title
        && old.question == new.question
        && old.enter_ticks == new.enter_ticks
        && old.multiple == new.multiple
        && old.free_text == new.free_text
        && old.secret == new.secret
        && old.items.len() == new.items.len()
        && (old.items.iter().zip(&new.items))
            .all(|(a, b)| a.label == b.label && a.parent == b.parent)
}

/// `list` as offered after `old`: under the same token with the next
/// revision when only what it says changed, as it was when nothing did,
/// and under a new token when its items are others.
fn revised(old: Option<&ChoiceList>, mut list: ChoiceList) -> ChoiceList {
    match old.filter(|old| same_shape(old, &list)) {
        Some(old) => {
            list.token = old.token;
            list.revision = old.revision;
            if list != *old {
                list.revision += 1;
            }
        }
        None => list.token = Uuid::new_v4(),
    }
    list
}

/// Offers `list` for `entity`, keeping its place among the others. A
/// choice a reader just answered stays hidden.
fn offer(owner: &mut Owner, entity: Entity, changed: bool, actions: Actions, list: ChoiceList) {
    if owner
        .answered
        .get(&entity)
        .is_some_and(|left| changed && *left + 1 < ANSWERED)
    {
        // Changed in a frame after its answer: a new question in its place.
        owner.answered.remove(&entity);
    }
    if owner.answered.contains_key(&entity) {
        return;
    }
    match owner.choices.get_mut(&entity) {
        Some(offered) => offered.update(actions, list),
        None => {
            owner.offered += 1;
            let order = owner.offered;
            let list = revised(None, list);
            owner.choices.insert(
                entity,
                Offered {
                    order,
                    list,
                    actions,
                },
            );
        }
    }
}

fn publish(
    mut owner: ResMut<Owner>,
    shown: Res<ShownAgent>,
    agents: Query<
        (
            Entity,
            &AgentId,
            Option<&Name>,
            &Conversation,
            Option<&ActiveTurn>,
            Option<&Connection>,
            Option<&SpawnedBy>,
        ),
        With<Agent>,
    >,
    ids: Query<&AgentId>,
    turns: Query<&Calls>,
    calls: Query<
        (
            Option<&Partial>,
            Option<&InReply>,
            Has<Started>,
            Option<&ToolProgress>,
            Option<&CallOutput>,
        ),
        (Without<Outcome>, Without<SupersededBy>),
    >,
    pickers: Query<(
        Entity,
        Ref<Picker>,
        Option<&PickPreview>,
        Has<TickOnAnswer>,
        Option<&Ticked>,
    )>,
    asks: Query<(Entity, Ref<Ask>, Option<&ForAgent>), Without<Outcome>>,
    commands: Query<(&Name, &SlashCommand)>,
    mut exit: Commands,
) {
    let owner = &mut *owner;
    // What `receive` handed over this frame is applied by now.
    owner.receipts.written();
    if owner.readers.is_empty() && owner.pending.is_empty() {
        let unused = agents
            .iter()
            .all(|(_, _, _, c, active, ..)| c.messages().is_empty() && active.is_none());
        owner.lonely.store(unused, Ordering::Release);
        if !unused {
            owner.alone = None;
        } else if owner.alone.get_or_insert_with(Instant::now).elapsed() >= ABANDONED {
            // Nobody ever used it: the launcher keeps no such session.
            owner.alone = None;
            exit.trigger(Exit(ExitReason::Quit));
        }
        return;
    }
    owner.alone = None;
    owner.lonely.store(false, Ordering::Release);
    let mut state = State {
        notices: owner.notices.iter().cloned().collect(),
        ..Default::default()
    };
    for (e, id, name, c, active, model, spawner) in &agents {
        if Some(e) == shown.0 {
            state.shown = Some(id.0.clone());
        }
        let mut agent = AgentState {
            id: id.0.clone(),
            name: name.map_or_else(|| id.short().to_owned(), |n| n.to_string()),
            revision: c.revision(),
            len: c.messages().len(),
            busy: active.is_some(),
            calls: Vec::new(),
            partial: None,
            model: model.map(|connection| connection.spec.id.clone()),
            parent: spawner
                .and_then(|by| ids.get(by.parent()).ok())
                .map(|parent| parent.0.clone()),
        };
        if let Some(turn) = active.and_then(|t| turns.get(t.turn()).ok()) {
            for call in turn.iter() {
                let Ok((partial, at, started, progress, output)) = calls.get(call) else {
                    continue;
                };
                if let Some(stream) = partial {
                    agent.partial = Some((
                        stream.text.clone(),
                        stream.reasoning.clone(),
                        stream
                            .calls
                            .iter()
                            .map(PartialCall::shown)
                            .map(|call| ToolCall::new(call.id, call.function))
                            .collect(),
                    ));
                }
                if let Some(at) = at {
                    agent.calls.push(LiveCall {
                        at: at.at(),
                        started,
                        progress: progress.map(|p| p.0.clone()),
                        output: output.map(CallOutput::text).unwrap_or_default(),
                    });
                }
            }
        }
        state.agents.push(agent);
    }
    owner
        .choices
        .retain(|e, _| pickers.contains(*e) || asks.contains(*e));
    owner.answered.retain(|e, left| {
        *left = left.saturating_sub(1);
        *left > 0 && (pickers.contains(*e) || asks.contains(*e))
    });
    for (entity, picker, preview, enter_ticks, ticked) in &pickers {
        let preview = match preview {
            Some(PickPreview::Text(text)) => Some(text.clone()),
            _ => None,
        };
        offer(
            owner,
            entity,
            picker.is_changed(),
            Actions::picker(&picker, shown.0),
            ChoiceList {
                token: Uuid::nil(),
                revision: 0,
                preview,
                enter_ticks,
                question: None,
                title: picker.title.clone(),
                body: picker.body.clone(),
                selected: picker.selected,
                open_all: picker.open_all,
                multiple: picker.multiple,
                free_text: picker.free_text,
                secret: picker.secret,
                items: picker
                    .items
                    .iter()
                    .enumerate()
                    .map(|(index, i)| Item {
                        label: i.label.clone(),
                        detail: i.detail.clone(),
                        more: i.more.clone(),
                        checked: ticked.map_or(i.checked, |ticks| ticks.0.contains(&index)),
                        parent: i.parent,
                    })
                    .collect(),
            },
        );
    }
    for (entity, ask, agent) in &asks {
        offer(
            owner,
            entity,
            ask.is_changed(),
            Actions::ask(&ask, agent),
            ChoiceList {
                token: Uuid::nil(),
                revision: 0,
                preview: None,
                enter_ticks: false,
                question: Some(wire::Question {
                    initial: ask.initial.clone(),
                    multiline: ask.multiline,
                    inline: ask.inline,
                }),
                title: ask.title.clone(),
                body: ask.body.clone(),
                selected: 0,
                open_all: false,
                multiple: ask.multiple,
                free_text: ask.free_text,
                secret: false,
                items: ask
                    .choices
                    .iter()
                    .map(|i| Item {
                        label: i.label.clone(),
                        detail: None,
                        more: i.more.clone(),
                        checked: i.checked,
                        parent: None,
                    })
                    .collect(),
            },
        );
    }
    // In the order they were first offered, so an unchanged state compares
    // equal and a reader's list does not jump.
    state.choices = ordered(&owner.choices);
    state.commands = commands
        .iter()
        .map(|(name, command)| {
            (
                name.to_string(),
                command.help.clone(),
                matches!(command.args, Args::Text),
            )
        })
        .collect();
    state.commands.sort();
    let fresh = !owner.pending.is_empty();
    if owner.last.as_ref() != Some(&state) {
        // Changes that come faster than a reader can use wait for the
        // next batch, unless a new reader needs the state now.
        if !fresh && owner.sent.is_some_and(|at| at.elapsed() < QUIET) {
            let _ = owner.nudge.try_send(());
            return;
        }
        let mut records = Vec::new();
        for (_, id, _, c, ..) in &agents {
            if !owner.last.as_ref().is_some_and(|s| {
                s.agents
                    .iter()
                    .any(|a| a.id == id.0 && a.revision == c.revision())
            }) {
                records.push(page(&id.0, c, c.messages().len(), None));
            }
        }
        owner.sequence += 1;
        records.push(Record::State {
            sequence: owner.sequence,
            state: state.clone(),
        });
        let batch: Batch = Arc::new(records);
        owner
            .readers
            .retain(|peer| peer.try_send(batch.clone()).is_ok());
        owner.last = Some(state.clone());
        owner.sent = Some(Instant::now());
    }
    if fresh {
        // The whole state, for the readers that just subscribed alone.
        let mut records: Vec<Record> = agents
            .iter()
            .map(|(_, id, _, c, ..)| page(&id.0, c, c.messages().len(), None))
            .collect();
        records.push(Record::State {
            sequence: owner.sequence,
            state,
        });
        let batch: Batch = Arc::new(records);
        for peer in owner.pending.drain(..) {
            if peer.try_send(batch.clone()).is_ok() {
                owner.readers.push(peer);
            }
        }
    }
}

#[cfg(test)]
mod tests;

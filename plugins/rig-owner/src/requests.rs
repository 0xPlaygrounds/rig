//! Carrying out clients' requests, and following each to its outcome: a
//! message through its delivery to the end of the turn it went with.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use base64::Engine as _;
use bevy_ecs::lifecycle::Despawn;
use bevy_ecs::message::Messages;
use rig_harness::pick::Ticked;
use rig_harness::prelude::*;
use rig_harness::rig_core::effect::Answered;
use rig_harness::rig_ecs::commands::run_chosen;
use rig_harness::rig_ecs::inbox::DeliveredAs;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::ledger::Key;
use crate::operations::{self, Failure};
use crate::project::{self, cut};
use crate::server::{Hub, Request};
use crate::wire::{self, Mode, Op, Status};

/// The most notices and bytes of text an outcome holds.
const NOTICES: usize = 16;
const DETAIL: usize = 4 * 1024;

/// The admitted requests.
#[derive(Resource)]
pub(crate) struct Inbox(pub(crate) mpsc::Receiver<Request>);

/// On a message a request sent.
#[derive(Component)]
pub(crate) struct Requested(Key);

/// The requests that wait for a turn to end.
#[derive(Resource)]
pub(crate) struct Tracking {
    pub(crate) hub: Arc<Hub>,
    turns: HashMap<Entity, Vec<(Key, Wait)>>,
}

/// What a request waits for its turn to end for.
#[derive(Clone, Copy)]
enum Wait {
    /// The message went with it.
    Answer,
    /// It asked for the end.
    Stop,
}

impl Tracking {
    pub(crate) fn new(hub: Arc<Hub>) -> Self {
        Self {
            hub,
            turns: HashMap::new(),
        }
    }

    fn set(&self, key: &Key, status: Status, detail: Option<String>) {
        self.hub.update(key, |outcome| {
            outcome.status = status;
            outcome.detail = detail.map(|detail| cut(&detail, DETAIL).0);
        });
    }
}

fn refused<T>(why: impl Into<String>) -> Result<T, (Status, String)> {
    Err((Status::Refused, why.into()))
}

/// Carries out every admitted request, in the order they were admitted.
pub(crate) fn carry_out(world: &mut World) {
    while let Ok(Request { key, op }) = world.resource_mut::<Inbox>().0.try_recv() {
        let done = match op {
            Op::Message {
                agent,
                text,
                literal,
                mode,
            } => message(world, &key, &agent, (text, literal, mode)),
            Op::Report {
                agent,
                text,
                images,
            } => report(world, &key, &agent, text, images),
            Op::Command { agent, line } => {
                agent_of(world, &agent).and_then(|agent| command(world, agent, line).map(Some))
            }
            Op::Invoke {
                agent,
                scope,
                name,
                revision,
                params,
            } => agent_of(world, &agent).and_then(|agent| {
                invoke(world, agent, (&scope, &name, revision), params).map(Some)
            }),
            Op::Stop { agent, turn } => stop(world, &key, &agent, turn),
            Op::Pick {
                picker,
                revision,
                items,
                text,
            } => {
                let chosen = Chosen { items, text };
                pick(world, (&picker, revision), Some(chosen)).map(Some)
            }
            Op::ClosePicker { picker, revision } => {
                pick(world, (&picker, revision), None).map(Some)
            }
        };
        let tracking = world.resource::<Tracking>();
        match done {
            // What became of it is told as it happens.
            Ok(None) => {}
            Ok(Some(report)) => tracking.hub.update(&key, |outcome| {
                outcome.status = Status::Completed;
                outcome.result = report.result;
                outcome.notices = report.notices;
                outcome.pickers = report.pickers;
            }),
            Err((status, why)) => tracking.set(&key, status, Some(why)),
        }
    }
}

/// The agent whose id is exactly `id`.
fn agent_of(world: &mut World, id: &str) -> Result<Entity, (Status, String)> {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let found = agents.iter(world).find(|(_, agent)| agent.0 == id);
    match found {
        Some((agent, _)) => Ok(agent),
        None => refused("no such agent"),
    }
}

/// Sends a message, or runs the command it is.
fn message(
    world: &mut World,
    key: &Key,
    agent: &str,
    (text, literal, mode): (String, bool, Mode),
) -> Result<Option<Report>, (Status, String)> {
    let agent = agent_of(world, agent)?;
    if text.trim().is_empty() {
        return refused("the message is empty");
    }
    let mode = match mode {
        Mode::Steer => DeliveryMode::Steer,
        Mode::Queue => DeliveryMode::Queue,
    };
    let message = Incoming {
        literal,
        ..Incoming::new(text, mode)
    };
    if let Some(line) = message.command() {
        let line = line.to_owned();
        return command(world, agent, line).map(Some);
    }
    world.spawn((message, ForAgent(agent), Requested(key.clone())));
    world.flush();
    Ok(None)
}

/// The 8-byte PNG file signature.
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Sends a user's report about their client as an ordinary message: the
/// text, then each image as an attachment. Never a command.
fn report(
    world: &mut World,
    key: &Key,
    agent: &str,
    text: String,
    images: Vec<wire::ReportImage>,
) -> Result<Option<Report>, (Status, String)> {
    let agent = agent_of(world, agent)?;
    if text.trim().is_empty() {
        return refused("the report is empty");
    }
    let parts = report_parts(text, images)?;
    if parts.len() > 1
        && let Some(why) = image_refusal(world.get::<Connection>(agent))
    {
        return refused(why);
    }
    let message = Incoming {
        parts,
        ..Incoming::new(String::new(), DeliveryMode::Queue)
    }
    .literal();
    world.spawn((message, ForAgent(agent), Requested(key.clone())));
    world.flush();
    Ok(None)
}

/// Why `agent`'s current model cannot receive a report's images, if any.
fn image_refusal(connection: Option<&Connection>) -> Option<String> {
    match connection {
        Some(Connection { spec, .. }) if spec.input.image => None,
        Some(Connection { spec, .. }) => Some(format!(
            "{} does not read images; send the report without a screenshot",
            spec.display_name
        )),
        None => Some(
            "no model is connected to read images; send the report without a screenshot".to_owned(),
        ),
    }
}

/// A report's text and images as message parts, or why they are refused.
fn report_parts(
    text: String,
    images: Vec<wire::ReportImage>,
) -> Result<Vec<MessagePart>, (Status, String)> {
    if images.len() > wire::REPORT_IMAGES {
        return refused(format!(
            "a report has at most {} images",
            wire::REPORT_IMAGES
        ));
    }
    let mut parts = vec![MessagePart::Text(text)];
    for image in images {
        if image.media_type != wire::PNG {
            return refused(format!("a report image is {}", wire::PNG));
        }
        if image.base64.is_empty() {
            return refused("a report image is not base64");
        }
        let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(&image.base64) else {
            return refused("a report image is not base64");
        };
        if !bytes.starts_with(PNG_SIGNATURE) {
            return refused("a report image is not a PNG");
        }
        let content = UserContent::image_base64(
            image.base64,
            Some(rig_harness::rig_core::message::ImageMediaType::PNG),
            None,
        );
        parts.push(MessagePart::Attachment(Attachment {
            label: image.label,
            content,
        }));
    }
    Ok(parts)
}

/// Runs the command `line` for `agent`.
fn command(world: &mut World, agent: Entity, line: String) -> Result<Report, (Status, String)> {
    let report = observe(world, agent, |world| {
        world.commands().queue(run_chosen(agent, line));
    });
    match report.error {
        Some(why) => refused(why),
        None => Ok(report),
    }
}

/// Runs the operation `target` names for `agent`. What its system returns
/// decides how it went; what it said meanwhile is told with it.
fn invoke(
    world: &mut World,
    agent: Entity,
    target: (&str, &str, u64),
    params: Value,
) -> Result<Report, (Status, String)> {
    let mut done = None;
    let mut report = observe(world, agent, |world| {
        done = Some(operations::invoke(world, agent, target, params));
    });
    match done {
        Some(Ok(result)) => {
            report.result = Some(result);
            Ok(report)
        }
        Some(Err(Failure::Refused(why))) => refused(why),
        Some(Err(Failure::Failed(why))) => Err((Status::Failed, why)),
        None => Err((Status::Failed, "the operation did not run".to_owned())),
    }
}

/// Stops the agent's turn, if it is the one meant.
fn stop(
    world: &mut World,
    key: &Key,
    agent: &str,
    meant: Option<String>,
) -> Result<Option<Report>, (Status, String)> {
    let agent = agent_of(world, agent)?;
    let running = world.get::<ActiveTurn>(agent).map(ActiveTurn::turn);
    let name = running.and_then(|turn| Some(project::turn_id(world.get::<Turn>(turn)?)));
    if meant.is_some() && meant != name {
        return refused("that turn is not running");
    }
    let Some(turn) = running else {
        // Agents below it may still work.
        world.trigger(StopTurn::new(agent));
        world.flush();
        return Ok(Some(Report::default()));
    };
    let mut tracking = world.resource_mut::<Tracking>();
    let waits = tracking.turns.entry(turn).or_default();
    waits.push((key.clone(), Wait::Stop));
    world.trigger(StopTurn::new(agent));
    world.flush();
    Ok(None)
}

/// Picks from, or closes, the picker shown as `id` at `revision`.
fn pick(
    world: &mut World,
    (id, revision): (&str, u64),
    chosen: Option<Chosen>,
) -> Result<Report, (Status, String)> {
    Pickers::sync(world, None);
    let pickers = world.resource::<Pickers>();
    let Some(open) = pickers.0.iter().find(|open| open.id() == id) else {
        return refused("the picker is closed");
    };
    if open.revision != revision {
        return refused("the picker changed since it was shown");
    }
    let (entity, agent) = (open.entity, open.agent);
    if let Some(chosen) = &chosen {
        check(&open.seen, chosen).or_else(refused)?;
    }
    let mut picker = world.entity_mut(entity);
    if let Some(mut picker) = picker.get_mut::<Picker>()
        && picker.agent.is_none()
    {
        picker.agent = agent;
    }
    // A picker of several is answered by its ticks.
    if let Some(chosen) = &chosen
        && picker.get::<Picker>().is_some_and(|it| it.multiple)
    {
        let mut ticks = chosen.items.clone();
        ticks.sort_unstable();
        picker.insert(Ticked(ticks));
    }
    let act = |world: &mut World| world.trigger(Pick::person(entity, chosen));
    let Some(agent) = agent else {
        act(world);
        world.flush();
        return Ok(Report::default());
    };
    let report = observe(world, agent, act);
    match report.error {
        // Some of several commands may have run.
        Some(why) => Err((Status::Failed, why)),
        None => Ok(report),
    }
}

/// Whether `picker` can be answered by `chosen`.
fn check(picker: &Picker, chosen: &Chosen) -> Result<(), &'static str> {
    let distinct: HashSet<_> = chosen.items.iter().collect();
    if distinct.len() != chosen.items.len() {
        return Err("an item is chosen twice");
    }
    if chosen.items.iter().any(|item| *item >= picker.items.len()) {
        return Err("the picker has no such item");
    }
    if !picker.multiple && chosen.items.len() > 1 {
        return Err("the picker takes one item");
    }
    if !picker.free_text && chosen.text.is_some() {
        return Err("the picker takes no text");
    }
    if !picker.multiple && chosen.items.is_empty() && chosen.text.is_none() {
        return Err("nothing is chosen");
    }
    Ok(())
}

/// What was said and opened while something ran.
#[derive(Default)]
struct Report {
    notices: Vec<wire::Notice>,
    pickers: Vec<String>,
    /// The errors about the agent, which is how a command refuses.
    error: Option<String>,
    /// What an operation gave.
    result: Option<Value>,
}

/// Does `act` with everything it triggers, for `agent`.
fn observe(world: &mut World, agent: Entity, act: impl FnOnce(&mut World)) -> Report {
    Pickers::sync(world, None);
    let known = world.resource::<Pickers>().last();
    let messages = world.get_resource_or_init::<Messages<Notice>>();
    let mut cursor = messages.get_cursor_current();
    act(world);
    world.flush();
    let notices: Vec<Notice> = cursor
        .read(world.resource::<Messages<Notice>>())
        .cloned()
        .collect();
    let about = |notice: &&Notice| notice.agent.is_none_or(|about| about == agent);
    let (errors, said): (Vec<_>, Vec<_>) = notices
        .iter()
        .filter(about)
        .partition(|notice| notice.level == NoticeLevel::Error);
    let errors: Vec<_> = errors.iter().map(|notice| notice.text.as_str()).collect();
    let error = (!errors.is_empty()).then(|| errors.join(" "));
    let said = said.into_iter().take(NOTICES);
    let notices = said
        .map(|notice| project::notice(project::agent_id(world, notice.agent), notice))
        .collect();
    Pickers::sync(world, Some(agent));
    let pickers = world.resource::<Pickers>().0.iter();
    let opened = pickers.filter(|open| open.number > known);
    Report {
        notices,
        pickers: opened.map(OpenPicker::id).collect(),
        error,
        result: None,
    }
}

/// The open pickers, oldest first.
#[derive(Resource, Default)]
pub(crate) struct Pickers(pub(crate) Vec<OpenPicker>, u64);

/// A picker as clients know it.
pub(crate) struct OpenPicker {
    number: u64,
    entity: Entity,
    pub(crate) revision: u64,
    /// The agent its choice is for, kept from when it opened, so looking
    /// at another agent never moves it.
    pub(crate) agent: Option<Entity>,
    /// What it shows at `revision`.
    pub(crate) seen: Picker,
}

impl OpenPicker {
    /// Its id on the wire.
    pub(crate) fn id(&self) -> String {
        format!("p{}", self.number)
    }
}

impl Pickers {
    /// The number of the last picker that opened.
    fn last(&self) -> u64 {
        self.1
    }

    /// Follows the world's pickers. A new one that names no agent is for
    /// `opener`, else for the agent shown.
    pub(crate) fn sync(world: &mut World, opener: Option<Entity>) {
        let mut query = world.query::<(Entity, &Picker)>();
        let mut live: HashMap<Entity, Picker> = query
            .iter(world)
            .map(|(entity, picker)| (entity, picker.clone()))
            .collect();
        let shown = world.get_resource::<ShownAgent>().and_then(|shown| shown.0);
        let mut pickers = world.resource_mut::<Self>();
        let Self(open, last) = &mut *pickers;
        open.retain_mut(|open| {
            let Some(now) = live.remove(&open.entity) else {
                return false;
            };
            if now != open.seen {
                open.agent = now.agent.or(open.agent);
                open.seen = now;
                open.revision += 1;
            }
            true
        });
        let mut new: Vec<_> = live.into_iter().collect();
        new.sort_unstable_by_key(|(entity, _)| *entity);
        for (entity, seen) in new {
            *last += 1;
            open.push(OpenPicker {
                number: *last,
                entity,
                revision: 1,
                agent: seen.agent.or(opener).or(shown),
                seen,
            });
        }
    }
}

/// A request's message settled: delivered into a turn, or not sent.
pub(crate) fn message_settled(
    settled: On<Add<Settled>>,
    messages: Query<(
        &Requested,
        Option<&Outcome>,
        Option<&DeliveredIn>,
        Option<&DeliveredAs>,
    )>,
    turns: Query<&Turn>,
    mut tracking: ResMut<Tracking>,
) {
    let Ok((Requested(key), outcome, into, item)) = messages.get(settled.entity) else {
        return;
    };
    if let Some(DeliveredAs(item)) = item {
        let turn = into.map(|into| into.0);
        let name = turn.and_then(|turn| Some(project::turn_id(turns.get(turn).ok()?)));
        tracking.hub.update(key, |outcome| {
            outcome.status = match turn {
                Some(_) => Status::Delivered,
                None => Status::Completed,
            };
            outcome.item = Some(item.to_string());
            outcome.turn = name;
        });
        if let Some(turn) = turn {
            let waits = tracking.turns.entry(turn).or_default();
            waits.push((key.clone(), Wait::Answer));
        }
        return;
    }
    let (status, detail) = match outcome {
        Some(Outcome(Err(report))) => (Status::Refused, report.message.clone()),
        Some(Outcome(Ok(Answered::Custom { payload }))) => match payload.as_str() {
            Some("recalled") => (
                Status::Refused,
                "not sent: the turn it waited for ended first".to_owned(),
            ),
            Some("empty") => (Status::Refused, "the message is empty".to_owned()),
            Some(taken) => (Status::Completed, format!("taken as: {taken}")),
            None => (Status::Completed, "taken over by a plugin".to_owned()),
        },
        _ => (Status::Unknown, "the message ended unanswered".to_owned()),
    };
    tracking.set(key, status, Some(detail));
}

/// A request's message is gone. One that settled has its outcome.
pub(crate) fn message_gone(
    gone: On<Despawn<Requested>>,
    messages: Query<&Requested, Without<Settled>>,
    tracking: Res<Tracking>,
) {
    if let Ok(Requested(key)) = messages.get(gone.entity) {
        let why = "the message was dropped before it was delivered";
        tracking.set(key, Status::Unknown, Some(why.to_owned()));
    }
}

/// A turn ended: so did what waited for it.
pub(crate) fn turn_ended(
    ended: On<Remove<TurnOf>>,
    turns: Query<&TurnOutcome>,
    mut tracking: ResMut<Tracking>,
) {
    let Some(waits) = tracking.turns.remove(&ended.entity) else {
        return;
    };
    let (status, detail) = match turns.get(ended.entity) {
        Ok(TurnOutcome::Answered(_)) => (Status::Completed, None),
        Ok(TurnOutcome::Failed(failure)) => (Status::Failed, Some(failure.why().to_owned())),
        Ok(TurnOutcome::Stopped(stop)) => (Status::Stopped, Some(stop.cause().to_string())),
        Err(_) => (Status::Unknown, None),
    };
    for (key, wait) in waits {
        match wait {
            Wait::Answer => tracking.set(&key, status, detail.clone()),
            Wait::Stop => tracking.set(&key, Status::Completed, None),
        }
    }
}

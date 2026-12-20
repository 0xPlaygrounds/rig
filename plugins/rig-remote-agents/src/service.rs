//! Resolve numbers at receipt and move each return address from the message to its turn.

use rig_harness::prelude::*;
use rig_harness::roster::{RosterPlugin, Seats};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write;
use std::io;
use tokio::sync::mpsc::{OwnedPermit, Sender};

pub(super) fn install(app: &mut App) {
    app.ensure_plugin(RosterPlugin)
        .init_resource::<Reports>()
        .add_observer(request)
        .add_observer(delivered)
        .add_observer(settled)
        .add_observer(disappeared);
}

#[derive(Event)]
pub(super) enum Request {
    Call {
        line: Value,
        receipt: Option<OwnedPermit<Value>>,
        report: Option<OwnedPermit<Value>>,
    },
    Closed(Sender<Value>),
}

impl Request {
    // Charge the stream before crossing the frame boundary. Never wait for a
    // report credit: an unfinished turn may itself need another message.
    pub(super) async fn call(line: Value, stream: &Sender<Value>) -> std::io::Result<Self> {
        let receipt = stream
            .clone()
            .reserve_owned()
            .await
            .map_err(std::io::Error::other)?;
        let report = if line.get("send").is_some() {
            stream.clone().try_reserve_owned().ok()
        } else {
            None
        };
        Ok(Self::Call {
            line,
            receipt: Some(receipt),
            report,
        })
    }
}

#[derive(Deserialize)]
struct SendRequest {
    to: usize,
    from: String,
    text: String,
}

#[derive(Deserialize, Serialize)]
struct Row<'a> {
    number: usize,
    name: &'a str,
    status: &'a str,
}

/// Keep each address on one logical line, even when an agent has a multiline name.
pub(super) fn listing(peer: &str, agents: &Value) -> io::Result<String> {
    let rows = Vec::<Row>::deserialize(agents)
        .map_err(|e| io::Error::other(format!("{peer}: invalid agent list: {e}")))?;
    if rows.is_empty() {
        return Ok(format!("{peer}: no agents"));
    }
    let mut text = format!("{peer}:");
    for row in rows {
        let status = row.status.escape_debug().to_string();
        let name = row.name.escape_debug();
        let _ = write!(text, "\n  {:>2}  {status:<7}  {name}", row.number);
    }
    Ok(text)
}

fn request(
    mut event: On<Request>,
    seats: Res<Seats>,
    mut next_request: Local<u64>,
    mut reports: ResMut<Reports>,
    roots: Query<(Entity, &AgentId, &Name, Has<ActiveTurn>), (With<Agent>, Without<SpawnedBy>)>,
    questions: Query<(&ForAgent, &Decision), (With<Ask>, Without<Outcome>, Without<SupersededBy>)>,
    mut commands: Commands,
) {
    let (line, receipt, report) = match event.event_mut() {
        Request::Call {
            line,
            receipt,
            report,
        } => (line, receipt, report),
        Request::Closed(stream) => {
            reports.0.retain(|_, tickets| {
                tickets.retain(|ticket| !ticket.stream.same_channel(stream));
                !tickets.is_empty()
            });
            return;
        }
    };
    let Some(receipt) = receipt.take() else {
        return;
    };
    let id = line.get("id");
    if line.get("list").is_some_and(Value::is_object) {
        let live = roots
            .iter()
            .map(|(agent, key, name, busy)| (key, (agent, name, busy)));
        let agents: Vec<_> = seats
            .numbered(live)
            .map(|(number, (agent, name, busy))| {
                let asking = questions
                    .iter()
                    .any(|(owner, decision)| owner.0 == agent && !decision.is_decided());
                let status = if asking {
                    "asking"
                } else if busy {
                    "working"
                } else {
                    "idle"
                };
                Row {
                    number,
                    name: name.as_str(),
                    status,
                }
            })
            .collect();
        receipt.send(json!({"id":id,"agents":agents}));
        return;
    }
    let Some(SendRequest { to, from, text }) = line
        .get("send")
        .and_then(|v| SendRequest::deserialize(v).ok())
    else {
        receipt.send(json!({"id":id,"error":"Expected list or send"}));
        return;
    };
    let target = seats
        .id(to)
        .and_then(|wanted| roots.iter().find(|(_, key, ..)| *key == wanted));
    let Some((agent, _, name, _)) = target else {
        receipt.send(json!({"id":id,"error":format!("Unknown agent {to}")}));
        return;
    };
    if text.trim().is_empty() {
        receipt.send(json!({"id":id,"error":"Empty message"}));
        return;
    }
    let Some(report) = report.take() else {
        receipt.send(json!({"id":id,"error":"Too many pending requests; message not sent"}));
        return;
    };
    *next_request += 1;
    let request = format!("r-{}", *next_request);
    let author = Author::agent(format!("peer:{from}"), Some(RequestId(request.clone())))
        .titled(format!("peer {from}"));
    let incoming = Incoming::new(text, DeliveryMode::Steer)
        .with_author(author)
        .literal();
    let message = commands.spawn((incoming, ForAgent(agent))).id();
    let stream = receipt.send(json!({"id":id,"sent":true,"request":request}));
    let ticket = Ticket {
        stream,
        report,
        request,
        number: to,
        name: name.to_string(),
    };
    reports.0.insert(message, vec![ticket]);
}

struct Ticket {
    stream: Sender<Value>,
    report: OwnedPermit<Value>,
    request: String,
    number: usize,
    name: String,
}

#[derive(Resource, Default)]
struct Reports(HashMap<Entity, Vec<Ticket>>);

fn delivered(
    event: On<Add<DeliveredIn>>,
    messages: Query<&DeliveredIn>,
    mut reports: ResMut<Reports>,
) {
    if let Ok(&DeliveredIn(turn)) = messages.get(event.entity)
        && let Some(tickets) = reports.0.remove(&event.entity)
    {
        reports.0.entry(turn).or_default().extend(tickets);
    }
}

fn final_text(outcome: &TurnOutcome) -> String {
    match outcome {
        TurnOutcome::Answered(message::Message::Assistant(reply)) => reply.text(),
        TurnOutcome::Answered(_) => String::new(),
        TurnOutcome::Failed(why) => format!("Turn failed: {why}"),
        TurnOutcome::Stopped(stop) => format!("Turn stopped: {}", stop.cause()),
    }
}

fn settled(
    event: On<Add<Settled>>,
    turns: Query<&TurnOutcome>,
    messages: Query<&Unsent>,
    mut reports: ResMut<Reports>,
) {
    let Some(tickets) = reports.0.remove(&event.entity) else {
        return;
    };
    let outcome = turns
        .get(event.entity)
        .ok()
        .or_else(|| messages.get(event.entity).ok()?.ended.as_ref());
    let text = outcome
        .map(final_text)
        .unwrap_or_else(|| "Turn failed: message not delivered".into());
    report(tickets, &text);
}

// Closing an agent despawns its messages and turns without necessarily settling them.
fn disappeared(event: On<Despawn<ForAgent>>, mut reports: ResMut<Reports>) {
    if let Some(tickets) = reports.0.remove(&event.entity) {
        report(tickets, "Turn failed: target disappeared");
    }
}

fn report(tickets: Vec<Ticket>, text: &str) {
    for ticket in tickets {
        ticket.report.send(json!({"report": {
            "request": ticket.request,
            "from": ticket.number,
            "name": ticket.name,
            "text": text,
        }}));
    }
}

#[cfg(test)]
mod tests;

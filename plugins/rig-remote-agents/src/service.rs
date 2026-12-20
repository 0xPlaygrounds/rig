//! Resolve numbers at receipt and move each return address from the message to its turn.

use rig_harness::prelude::*;
use rig_harness::roster::{RosterPlugin, Seats};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use tokio::sync::mpsc::UnboundedSender;

pub(super) fn install(app: &mut App) {
    if !app.is_plugin_added::<RosterPlugin>() {
        app.add_plugins(RosterPlugin);
    }
    app.init_resource::<Reports>()
        .add_observer(request)
        .add_observer(delivered)
        .add_observer(settled)
        .add_observer(disappeared);
}

#[derive(Event)]
pub(super) struct Request(pub Value, pub UnboundedSender<Value>);

#[derive(Deserialize)]
struct SendRequest {
    to: usize,
    from: String,
    text: String,
}

fn request(
    event: On<Request>,
    seats: Res<Seats>,
    mut next_request: Local<u64>,
    mut reports: ResMut<Reports>,
    roots: Query<(Entity, &AgentId, &Name, Has<ActiveTurn>), (With<Agent>, Without<SpawnedBy>)>,
    questions: Query<(&ForAgent, &Decision), (With<Ask>, Without<Outcome>, Without<SupersededBy>)>,
    mut commands: Commands,
) {
    let Request(line, stream) = &*event;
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
                json!({"number":number,"name":name.as_str(),"status":status})
            })
            .collect();
        let _ = stream.send(json!({"id":id,"agents":agents}));
        return;
    }
    let Some(SendRequest { to, from, text }) = line
        .get("send")
        .and_then(|v| SendRequest::deserialize(v).ok())
    else {
        let _ = stream.send(json!({"id":id,"error":"Expected list or send"}));
        return;
    };
    let target = seats
        .id(to)
        .and_then(|wanted| roots.iter().find(|(_, key, ..)| *key == wanted));
    let Some((agent, _, name, _)) = target else {
        let _ = stream.send(json!({"id":id,"error":format!("Unknown agent {to}")}));
        return;
    };
    if text.trim().is_empty() {
        let _ = stream.send(json!({"id":id,"error":"Empty message"}));
        return;
    }
    *next_request += 1;
    let request = format!("r-{}", *next_request);
    let author = Author::agent(format!("peer:{from}"), Some(RequestId(request.clone())))
        .titled(format!("peer {from}"));
    let incoming = Incoming::new(text, DeliveryMode::Steer)
        .with_author(author)
        .literal();
    let message = commands.spawn((incoming, ForAgent(agent))).id();
    let ticket = Ticket {
        stream: stream.clone(),
        request: request.clone(),
        number: to,
        name: name.to_string(),
    };
    reports.0.insert(message, vec![ticket]);
    let _ = stream.send(json!({"id":id,"sent":true,"request":request}));
}

struct Ticket {
    stream: UnboundedSender<Value>,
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
        let _ = ticket.stream.send(json!({"report": {
            "request": ticket.request,
            "from": ticket.number,
            "name": ticket.name,
            "text": text,
        }}));
    }
}

#[cfg(test)]
mod tests;

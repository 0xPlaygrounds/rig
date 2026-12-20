//! Resolve numbers at receipt and move each return address from the message to its turn.

use rig_harness::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use tokio::sync::mpsc::UnboundedSender;

pub(super) fn install(app: &mut App) {
    let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
    let arrivals = agents.iter(app.world()).collect();
    app.insert_resource(Roster {
        arrivals,
        ..Default::default()
    })
    .init_resource::<Reports>()
    .add_observer(arrived)
    .add_observer(request)
    .add_observer(delivered)
    .add_observer(settled);
}

#[derive(Resource, Default)]
struct Roster {
    arrivals: Vec<Entity>,
    numbered: Vec<Entity>,
    next_request: u64,
}

fn arrived(event: On<Add<Agent>>, mut roster: ResMut<Roster>) {
    roster.arrivals.push(event.entity);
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
    mut roster: ResMut<Roster>,
    mut reports: ResMut<Reports>,
    roots: Query<(&Name, Has<ActiveTurn>), (With<Agent>, Without<SpawnedBy>)>,
    questions: Query<(&ForAgent, &Decision), (With<Ask>, Without<Outcome>, Without<SupersededBy>)>,
    mut commands: Commands,
) {
    // Restoring a session adds SpawnedBy after spawning the agents.
    for agent in std::mem::take(&mut roster.arrivals) {
        if roots.contains(agent) {
            roster.numbered.push(agent);
        }
    }
    let Request(line, stream) = &*event;
    let id = line.get("id");
    if line.get("list").is_some_and(Value::is_object) {
        let agents: Vec<_> = roster
            .numbered
            .iter()
            .enumerate()
            .filter_map(|(index, &agent)| {
                let (name, busy) = roots.get(agent).ok()?;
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
                Some(json!({"number":index+1,"name":name.as_str(),"status":status}))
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
    let target = to
        .checked_sub(1)
        .and_then(|index| roster.numbered.get(index))
        .and_then(|&agent| Some((agent, roots.get(agent).ok()?.0)));
    let Some((agent, name)) = target else {
        let _ = stream.send(json!({"id":id,"error":format!("Unknown agent {to}")}));
        return;
    };
    if text.trim().is_empty() {
        let _ = stream.send(json!({"id":id,"error":"Empty message"}));
        return;
    }
    roster.next_request += 1;
    let request = format!("r-{}", roster.next_request);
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
    for ticket in tickets {
        let _ = ticket.stream.send(json!({"report": {
            "request": ticket.request,
            "from": ticket.number,
            "name": ticket.name,
            "text": text,
        }}));
    }
}

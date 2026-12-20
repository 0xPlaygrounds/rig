//! Messages and turn reports between running Rig sessions over the local link daemon.
//! Add `rig_remote_agents::RemoteAgentsPlugin` after the harness plugins.

#![cfg(unix)]

use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use std::io;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

mod link;
mod service;
#[cfg(test)]
mod tests;

/// Serves numbered top-level agents and adds `remote_list`, `remote_send` and `/remote`.
#[derive(Default)]
pub struct RemoteAgentsPlugin;

impl Plugin for RemoteAgentsPlugin {
    fn build(&self, app: &mut App) {
        service::install(app);
        app.add_systems(Startup, start)
            .add_systems(First, receive)
            .add_open_tool(
                "remote_list",
                "List a linked peer's numbered agents and their status. Use addressed=true for \
                 JSON with peer and agents. Pass that peer unchanged to remote_send.",
                ToolOptions::default(),
                list,
            )
            .add_open_tool(
                "remote_send",
                "Send text to a linked peer's numbered agent. Use the full peer from an addressed \
                 remote_list. A bare alias can reach a replacement session. If the address expires, \
                 list again. Returns a request ID at acceptance. \
                 Its turn report arrives later as a message and wakes you. A lost report leaves only a note.",
                ToolOptions::default(),
                send,
            )
            .add_command(
                "remote",
                "List peers and agents, or /remote send PEER AGENT TEXT",
                remote,
            );
    }
}

#[derive(Deserialize, JsonSchema)]
struct ListArgs {
    peer: String,
    /// Include the live stream address so a send cannot silently switch sessions.
    #[serde(default)]
    addressed: bool,
}

#[derive(Deserialize, JsonSchema)]
struct SendArgs {
    peer: String,
    agent: u64,
    text: String,
}

#[derive(Clone, Copy)]
struct Caller {
    agent: Entity,
    call: Option<ToolReply>,
}

#[derive(Clone, Copy)]
struct ToolReply {
    call: Entity,
    addressed: bool,
}

struct Job {
    caller: Caller,
    peer: String,
    send: Option<(u64, String)>,
}

enum Work {
    Peers(Entity),
    Ask(Job),
}

enum Event {
    Request(service::Request),
    Answer(Caller, io::Result<String>),
    Message(Deliver),
    Notice(Notice),
}

#[derive(Resource)]
struct Link {
    work: UnboundedSender<Work>,
    events: UnboundedReceiver<Event>,
}

fn start(
    home: Res<RigHome>,
    runtime: Option<Res<TokioRuntime>>,
    wake: Res<Wake>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let (work, jobs) = unbounded_channel();
    let (events, inbox) = unbounded_channel();
    if let Some(runtime) = runtime {
        runtime.0.spawn(link::run(
            home.0.root().join("link"),
            jobs,
            events,
            wake.clone(),
        ));
    } else {
        notices.write(Notice::error(
            None,
            "Remote agents need the harness Tokio runtime.",
        ));
    }
    commands.insert_resource(Link {
        work,
        events: inbox,
    });
}

fn tool(
    reply: ToolReply,
    agent: Entity,
    peer: &str,
    send: Option<(u64, String)>,
    link: &Link,
    mut decisions: Query<&mut Decision>,
) {
    let caller = Caller {
        agent,
        call: Some(reply),
    };
    let job = Job {
        caller,
        peer: peer.to_owned(),
        send,
    };
    if link.work.send(Work::Ask(job)).is_err() {
        answer(
            &mut decisions,
            reply.call,
            Err(io::Error::other("Remote agents offline")),
        );
    }
}

fn list(event: On<ToolCalled<ListArgs>>, link: Res<Link>, decisions: Query<&mut Decision>) {
    tool(
        ToolReply {
            call: event.call,
            addressed: event.args.addressed,
        },
        event.agent,
        &event.args.peer,
        None,
        &link,
        decisions,
    );
}

fn send(event: On<ToolCalled<SendArgs>>, link: Res<Link>, decisions: Query<&mut Decision>) {
    tool(
        ToolReply {
            call: event.call,
            addressed: false,
        },
        event.agent,
        &event.args.peer,
        Some((event.args.agent, event.args.text.clone())),
        &link,
        decisions,
    );
}

fn answer(decisions: &mut Query<&mut Decision>, call: Entity, result: io::Result<String>) {
    if let Ok(mut decision) = decisions.get_mut(call) {
        let output = match result {
            Ok(text) => ToolResult::success(text.into()),
            Err(error) => ToolResult::failed(ToolExecutionError::other(error.to_string())),
        };
        decision.decide(Decider::plugin("remote-agents"), output);
    }
}

fn parse(agent: Entity, args: &str) -> Option<Work> {
    if args.is_empty() {
        return Some(Work::Peers(agent));
    }
    let ("send", rest) = args.split_once(char::is_whitespace)? else {
        return None;
    };
    let (peer, rest) = rest.trim_start().split_once(char::is_whitespace)?;
    let (number, text) = rest.trim_start().split_once(char::is_whitespace)?;
    Some(Work::Ask(Job {
        caller: Caller { agent, call: None },
        peer: peer.to_owned(),
        send: Some((number.parse().ok()?, text.trim_start().to_owned())),
    }))
}

fn remote(In(args): In<CommandArgs>, link: Res<Link>, mut notices: MessageWriter<Notice>) {
    let Some(work) = parse(args.agent, &args.args) else {
        notices.write(Notice::error(
            args.agent,
            "Use /remote or /remote send PEER AGENT TEXT",
        ));
        return;
    };
    if link.work.send(work).is_err() {
        notices.write(Notice::error(args.agent, "Remote agents offline"));
    }
}

fn receive(
    mut link: ResMut<Link>,
    mut decisions: Query<&mut Decision>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
    wake: Res<Wake>,
) {
    for _ in 0..128 {
        let Ok(event) = link.events.try_recv() else {
            return;
        };
        match event {
            Event::Notice(note) => {
                notices.write(note);
            }
            Event::Message(message) => commands.trigger(message),
            Event::Request(request) => commands.trigger(request),
            Event::Answer(caller, result) => match caller.call {
                Some(reply) => answer(&mut decisions, reply.call, result),
                None => {
                    notices.write(match result {
                        Ok(text) => Notice::info(caller.agent, text),
                        Err(error) => Notice::error(caller.agent, error.to_string()),
                    });
                }
            },
        }
    }
    wake.wake();
}

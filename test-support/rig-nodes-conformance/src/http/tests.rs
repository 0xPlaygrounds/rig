use serde_json::json;

use super::{read, told_by_rig};
use crate::play::{Pace, play};
use crate::sample::Sample;
use crate::world::{Evidence, ModelRequest, What, World};
use crate::{Role, judge, stories};

/// `request` as an OpenAI chat, with each tool's result as two parts of one
/// message, read back off it.
fn in_parts(world: &World, node: &str, request: &ModelRequest) -> Option<ModelRequest> {
    let messages = request.messages.iter().map(|said| {
        let role = match said.role {
            Role::System => "system",
            Role::User | Role::Report => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let content = match said.role {
            Role::Tool => json!([
                {"type": "text", "text": "exit status \"0\""},
                {"type": "text", "text": said.text},
            ]),
            _ => json!(said.text),
        };
        json!({"role": role, "tool_call_id": said.call, "content": content})
    });
    let tools = request.tools.iter();
    let tools = tools.map(|name| json!({"type": "function", "function": {"name": name}}));
    let body = json!({
        "messages": messages.collect::<Vec<_>>(),
        "tools": tools.collect::<Vec<_>>(),
    });
    let (read, _) = read(world, &[], told_by_rig, node, body.to_string())?;
    Some(read)
}

/// A good run whose requests go over the wire in parts, each then changed.
fn run(change: impl Fn(&mut ModelRequest)) -> crate::Judgement {
    let story = stories::unasked_cut();
    let world = World::new(&story, 8);
    let mut evidence: Evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let mut results = 0;
    for fact in &mut evidence.0 {
        if let What::Asked { agent, request } = &mut fact.what {
            let read = in_parts(&world, &agent.node, request);
            assert!(read.is_some(), "{request:?}");
            if let Some(read) = read {
                *request = read;
            }
            results += request
                .messages
                .iter()
                .filter(|m| m.role == Role::Tool)
                .count();
            change(request);
        }
    }
    assert!(results > 0, "no result was sent");
    judge(&story, &world, &evidence)
}

#[test]
fn a_result_in_parts_is_in_the_request() {
    let judged = run(|_| {});
    assert!(judged.passed(), "{judged:#?}");
}

#[test]
fn a_line_that_was_not_sent_is_not() {
    let judged = run(|request| {
        for said in request.messages.iter_mut().filter(|m| m.role == Role::Tool) {
            said.text.push_str("\nand all went well");
        }
    });
    let mut findings = judged.findings.iter();
    let found = findings.any(|finding| finding.what.contains("does not have what the model"));
    assert!(found && !judged.passed(), "{judged:#?}");
}

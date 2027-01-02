use rig_core::catalog::ModelSpec;
use rig_core::completion::Message;
use rig_core::conversation::Author;
use rig_core::providers::registry::ProviderId;
use rig_memory::summary_request;
use serde_json::json;

use super::{read, told_by_rig};
use crate::play::{Pace, play};
use crate::sample::Sample;
use crate::world::{Evidence, ModelReply, ModelRequest, What, World};
use crate::{AgentRef, Role, judge, stories};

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

/// What the model of `server` says, out of its turn, to one message of a user.
fn helped(world: &World, text: &str) -> Option<ModelReply> {
    let context = world.context(&AgentRef::new("server", "b"));
    let body = json!({"messages": [
        {"role": "system", "content": context},
        {"role": "user", "content": text},
    ]});
    let (request, _) = read(world, &[], told_by_rig, "server", body.to_string())?;
    let port = world.node("server");
    port.help(&request.raw, &request.messages)
}

/// Rig gives a helper its task as the words of the agent that started it.
#[test]
fn a_helper_is_known_by_the_task_rig_gives_it() {
    let world = World::new(&stories::reported(), 9);
    let words = world.worded("found");
    let typed = world.helper(&AgentRef::new("server", "b"), &words);
    let task = match helped(&world, &typed) {
        Some(ModelReply::Call { op, .. }) => op,
        _ => String::new(),
    };
    assert!(!task.is_empty(), "no helper is started");
    let author = Author::agent("d086ff64", None).titled("Check release details");
    let header = author.header().unwrap_or_default();
    assert!(header.starts_with("[Output of agent"), "{header}");
    let says = helped(&world, &format!("{header}\n{task}"));
    let words = vec![words];
    assert_eq!(
        says,
        Some(ModelReply::Say {
            words: words.clone()
        })
    );
    // Its report to the agent asks for nothing of the kind.
    let report = format!("{header}\n{}", words.concat());
    assert_eq!(helped(&world, &report), None);
}

/// The request for a summary is Rig's own, so that a change of its words is found.
#[test]
fn a_summary_is_known_by_what_rig_asks() {
    let world = World::new(&stories::compacted(), 9);
    let words = world.worded("summary");
    world.summary(&AgentRef::new("server", "b"), &words);
    let asked = ProviderId::catalog("ollama").map(|vendor| {
        let spec = ModelSpec::new(vendor, "qwen3");
        let history = [Message::user(world.worded("first"))];
        summary_request(&history, (None, ""), &spec, None, None)
    });
    let Some(Ok(asked)) = asked else {
        return assert!(matches!(asked, Some(Ok(_))), "{asked:?}");
    };
    assert_eq!(helped(&world, "an ordinary message"), None);
    let says = helped(&world, &format!("{asked:?}"));
    assert_eq!(says, Some(ModelReply::Say { words: vec![words] }));
}

/// The companion of a real program: a recording is written down as what the person
/// says, once, and each sentence whose sound is asked for is heard.
#[test]
fn speech_goes_over_the_wire() -> std::io::Result<()> {
    use std::io::{Read, Write};
    let world = World::new(&stories::old_voice(), 9);
    let service = super::Service::start(&world, Vec::new())?;
    let url = service.speech_url("laptop");
    let (at, path) = url
        .strip_prefix("http://")
        .and_then(|url| url.split_once('/'))
        .unwrap_or_default();
    let ask = |what: &str, body: &[u8]| -> std::io::Result<String> {
        let mut stream = std::net::TcpStream::connect(at)?;
        let length = body.len();
        write!(
            stream,
            "POST /{path}/audio/{what} HTTP/1.1\r\ncontent-length: {length}\r\n\r\n"
        )?;
        stream.write_all(body)?;
        let mut reply = String::new();
        stream.read_to_string(&mut reply)?;
        Ok(reply)
    };
    world.speaks("hear me");
    let first = ask("transcriptions", b"RIFF\xff\xfe")?;
    let second = ask("transcriptions", b"RIFF\xff\xfe")?;
    let spoken = ask("speech", br#"{"input": "said aloud"}"#)?;
    world.fill_speaker(true);
    let full = ask("speech", br#"{"input": "too much"}"#)?;
    let heard = world
        .take()
        .0
        .into_iter()
        .filter_map(|fact| match fact.what {
            What::Heard { text } => Some(text),
            _ => None,
        });
    let heard: Vec<String> = heard.collect();
    let all = first.ends_with(r#"{"text":"hear me"}"#)
        && second.ends_with(r#"{"text":""}"#)
        && spoken.starts_with("HTTP/1.1 200")
        && full.starts_with("HTTP/1.1 503")
        && heard == ["said aloud"];
    all.then_some(())
        .ok_or_else(|| std::io::Error::other(format!("{first} {second} {full} {heard:?}")))
}

/// A model that does not know what came of its call makes it again. Each result
/// belongs to the call it answers, also where Rig gave the calls other ids or the
/// first is no longer sent.
#[test]
fn the_same_call_made_twice_is_two_calls() {
    let world = World::new(&stories::unasked_receipt(), 9);
    let arguments = json!({"command": world.payload("typed.0")}).to_string();
    let answered = |ids: &[&str]| -> Vec<Option<String>> {
        let messages = ids.iter().flat_map(|id| {
            let call = json!({"id": id, "type": "function",
                "function": {"name": "shell", "arguments": arguments}});
            [
                json!({"role": "assistant", "tool_calls": [call]}),
                json!({"role": "tool", "tool_call_id": id, "content": "it may have partly run"}),
            ]
        });
        let body = json!({"messages": messages.collect::<Vec<_>>()});
        let read = read(&world, &[], told_by_rig, "server", body.to_string());
        let said = read.into_iter().flat_map(|(request, _)| request.messages);
        let results = said.filter(|said| said.role == Role::Tool);
        results.map(|said| said.call).collect()
    };
    let (first, second) = (Some("typed.0".to_owned()), Some("typed.1".to_owned()));
    let both = [first, second.clone()];
    assert_eq!(answered(&["typed.0", "typed.1"]), both);
    assert_eq!(answered(&["x", "y"]), both);
    assert_eq!(answered(&["typed.1"]), [second]);
}

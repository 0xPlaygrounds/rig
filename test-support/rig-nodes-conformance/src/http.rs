//! The model of a run as a server that real programs ask: OpenAI's chat
//! completions, one address for each node, such as for
//! `LLAMACPP_API_BASE_URL`. It takes each request off the wire itself, so
//! nobody has to say what was sent.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::scenario::{AgentRef, CallStatus, Role};
use crate::world::{ModelReply, ModelRequest, Said, World};

/// The longest request taken.
const LONGEST: u64 = 64 * 1024 * 1024;

/// The product's tool that stands for the tool of a story.
#[derive(Clone)]
pub struct Tool {
    /// The story's name of it, which is its plugin's.
    pub plugin: String,
    /// The product's.
    pub name: String,
    /// Its arguments for an operation and its payload.
    pub arguments: fn(&str, &str) -> Value,
}

/// What the text of a tool's result tells a model of the call, in Rig's words.
/// The judge finds a finished result by itself.
pub fn told_by_rig(text: &str) -> Option<CallStatus> {
    if text.contains("uncertain") || text.contains("may have partly run") {
        Some(CallStatus::Uncertain)
    } else if text.contains("continues in the background") {
        Some(CallStatus::Running)
    } else if text.starts_with("Not run") || text.contains("denied") {
        Some(CallStatus::Refused)
    } else {
        None
    }
}

/// Where the model of each node is, by the node's key.
pub fn base_url(at: SocketAddr, key: &str) -> String {
    format!("http://{at}/{key}/v1")
}

/// Serves the model of `world` on loopback until the process ends.
///
/// # Errors
///
/// When no loopback port can be opened.
pub fn serve(
    world: &World,
    tools: Vec<Tool>,
    told: fn(&str) -> Option<CallStatus>,
) -> io::Result<SocketAddr> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let at = listener.local_addr()?;
    let (world, tools) = (world.clone(), Arc::new(tools));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (world, tools) = (world.clone(), tools.clone());
            std::thread::spawn(move || answer(&world, &tools, told, stream).ok());
        }
    });
    Ok(at)
}

fn answer(
    world: &World,
    tools: &[Tool],
    told: fn(&str) -> Option<CallStatus>,
    stream: TcpStream,
) -> io::Result<()> {
    let mut to = stream.try_clone()?;
    let mut from = BufReader::new(stream.take(LONGEST));
    let (mut first, mut length) = (String::new(), 0);
    from.read_line(&mut first)?;
    loop {
        let mut line = String::new();
        if from.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0; length];
    from.read_exact(&mut body)?;
    let path = first.split(' ').nth(1).unwrap_or_default();
    let key = path.trim_start_matches('/').split('/').next();
    let port = world.by_key(key.unwrap_or_default());
    let (status, kind, body) = match (port, String::from_utf8(body)) {
        _ if path.ends_with("/models") => {
            let list = json!({"object": "list", "data": [{"id": "m", "object": "model"}]});
            ("200 OK", "application/json", list.to_string())
        }
        (Ok(port), Ok(raw)) => match read(world, tools, told, port.name(), raw) {
            Some((request, stream)) => {
                let (kind, body) = write(tools, port.model(request), stream);
                ("200 OK", kind, body)
            }
            None => (
                "400 Bad Request",
                "text/plain",
                "no chat request".to_owned(),
            ),
        },
        _ => ("404 Not Found", "text/plain", "no such node".to_owned()),
    };
    let length = body.len();
    write!(
        to,
        "HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {length}\r\n\
         connection: close\r\n\r\n{body}"
    )?;
    to.flush()
}

/// The text of a message, or its JSON when it holds more.
fn text(message: &Value) -> String {
    let content = message.get("content");
    let parts = content.and_then(Value::as_array).map(Vec::as_slice);
    let text = match parts {
        Some([part]) => part.get("text"),
        _ => content,
    };
    match text {
        Some(Value::String(text)) if message.get("tool_calls").is_none() => text.clone(),
        _ => message.to_string(),
    }
}

/// The request as the harness knows it, and whether it is to be streamed.
fn read(
    world: &World,
    tools: &[Tool],
    told: fn(&str) -> Option<CallStatus>,
    node: &str,
    raw: String,
) -> Option<(ModelRequest, bool)> {
    let body: Value = serde_json::from_str(&raw).ok()?;
    let messages = body.get("messages")?.as_array()?;
    // Rig sends an id that repeats as another, so the payload says which it is.
    let calls = messages.iter().filter_map(|it| it.get("tool_calls"));
    let calls = calls.filter_map(Value::as_array).flatten();
    let own: BTreeMap<&str, String> = calls
        .filter_map(|call| {
            let place = world.place(&call.get("function")?.get("arguments")?.to_string())?;
            let own = world.scenario().call(&place).and_then(|it| it.id.clone());
            Some((call.get("id")?.as_str()?, own.unwrap_or(place)))
        })
        .collect();
    let mut all = Vec::new();
    // The background calls a model was told of, by what the product calls them.
    let mut running = BTreeMap::new();
    for message in messages {
        let text = text(message);
        let role = match message.get("role")?.as_str()? {
            "system" | "developer" => Role::System,
            "user" if text.starts_with("[Output of agent") => Role::Report,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => return None,
        };
        let call = message.get("tool_call_id").and_then(Value::as_str);
        let mut call = call.map(|sent| own.get(sent).cloned().unwrap_or_else(|| sent.to_owned()));
        let mut status = told(&text).filter(|_| role == Role::Tool);
        let effect = text.split('`').nth(1).unwrap_or_default().to_owned();
        if status == Some(CallStatus::Running) {
            running.insert(effect, call.clone());
        } else if role == Role::User && text.contains("Background call") {
            call = running.get(&effect).cloned().flatten();
            status = call.as_ref().and_then(|_| told(&text));
        }
        all.push(Said {
            role,
            call,
            text,
            status,
        });
    }
    let offered = body.get("tools").and_then(Value::as_array);
    let offered = offered.into_iter().flatten().filter_map(|tool| {
        let name = tool.get("function")?.get("name")?.as_str()?;
        let plugin = tools.iter().find(|tool| tool.name == name);
        Some(plugin.map_or(name, |tool| tool.plugin.as_str()).to_owned())
    });
    let offered = offered.collect();
    let mut agents = world.scenario().agents().filter(|it| it.node == node);
    let agent = agents.find(|agent: &&AgentRef| raw.contains(&world.context(agent)));
    let request = ModelRequest {
        agent: agent.map(|agent| agent.name.clone()).unwrap_or_default(),
        raw,
        messages: all,
        tools: offered,
    };
    Some((request, body.get("stream") == Some(&Value::Bool(true))))
}

fn write(tools: &[Tool], reply: ModelReply, stream: bool) -> (&'static str, String) {
    let (mut message, finish) = match reply {
        ModelReply::Say { words } => (
            json!({"role": "assistant", "content": format!("{}.", words.join(" "))}),
            "stop",
        ),
        ModelReply::Call {
            id,
            op,
            tool,
            payload,
        } => {
            let known = tools.iter().find(|known| known.plugin == tool);
            let arguments = known.map_or_else(
                || json!({"op": op, "payload": payload}),
                |known| (known.arguments)(&op, &payload),
            );
            let name = known.map_or(tool, |known| known.name.clone());
            let call = json!({"index": 0, "id": id, "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()}});
            (
                json!({"role": "assistant", "content": null, "tool_calls": [call]}),
                "tool_calls",
            )
        }
    };
    let part = if stream { "delta" } else { "message" };
    let kind = if stream { ".chunk" } else { "" };
    let choice = json!({"index": 0, part: message.take(), "finish_reason": finish});
    let all = json!({"id": "c", "object": format!("chat.completion{kind}"), "created": 0,
        "model": "m", "choices": [choice],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}});
    match stream {
        true => (
            "text/event-stream",
            format!("data: {all}\n\ndata: [DONE]\n\n"),
        ),
        false => ("application/json", all.to_string()),
    }
}

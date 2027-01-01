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
use crate::world::{HELPER, ModelReply, ModelRequest, Said, World};

/// The longest request taken.
const LONGEST: u64 = 64 * 1024 * 1024;

/// The product's tool that stands for the tool of a story.
#[derive(Clone, Debug)]
pub struct Tool {
    /// The story's name of it, which is its plugin's.
    pub plugin: String,
    /// The product's.
    pub name: String,
    /// Its arguments for an operation and its payload.
    pub arguments: fn(&str, &str) -> Value,
}

impl Tool {
    /// The shell, which runs `nodes-port write` for the plugin's tool.
    pub fn shell(plugin: &str) -> Self {
        Self {
            plugin: plugin.to_owned(),
            name: "shell".to_owned(),
            arguments: |op, payload| {
                let quoted = |word: &str| format!("'{}'", word.replace('\'', r"'\''"));
                let (op, payload) = (quoted(op), quoted(payload));
                json!({"command": format!("nodes-port write {op} {payload}")})
            },
        }
    }

    /// A tool the product has in any case, for a plugin no model calls.
    pub fn idle(plugin: &str, name: &str) -> Self {
        Self {
            plugin: plugin.to_owned(),
            name: name.to_owned(),
            arguments: |op, payload| json!({"op": op, "payload": payload}),
        }
    }
}

/// The sound of some words, in 16 bits at 24 kHz: a tenth of a second of silence.
const SILENCE: usize = 4_800;

/// The model of a story to real programs, by its name there.
pub const MODEL: &str = "qwen3";

/// All that real programs ask: the model and the ports of one run.
#[derive(Clone)]
pub struct Service {
    world: World,
    model: SocketAddr,
    ports: SocketAddr,
}

impl Service {
    /// Serves `world` on loopback until the process ends.
    ///
    /// # Errors
    ///
    /// When no loopback port can be opened.
    pub fn start(world: &World, tools: Vec<Tool>) -> io::Result<Self> {
        Ok(Self {
            world: world.clone(),
            model: serve(world, tools, told_by_rig)?,
            ports: crate::wire::serve(world)?,
        })
    }

    /// `LLAMACPP_API_BASE_URL` for Rig on `node`. The model is
    /// `llamacpp/` and [`MODEL`], or `ollama/` with `OLLAMA_API_BASE_URL` and no
    /// `/v1` at the end.
    pub fn model_url(&self, node: &str) -> String {
        base_url(self.model, &self.world.node(node).key())
    }

    /// Where a program of `node` has its recordings written down and its words
    /// spoken, as `base_url` of `[voice.stt]` and `[voice.tts]` for Rig. Any
    /// recording has the words the person is to say then. Words count as heard once
    /// their sound is asked for, which can be just before they are played.
    pub fn speech_url(&self, node: &str) -> String {
        self.model_url(node)
    }

    /// What `nodes-port` needs in its environment on `node`. Give it to no
    /// other. The program has to be in `PATH` too.
    pub fn environment(&self, node: &str) -> [(&'static str, String); 2] {
        [
            ("NODES_PORT", self.ports.to_string()),
            ("NODES_KEY", self.world.node(node).key()),
        ]
    }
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
        // A recording is no text.
        (Ok(_), _) if path.ends_with("/audio/transcriptions") => {
            let words = json!({"text": world.recorded()});
            ("200 OK", "application/json", words.to_string())
        }
        (Ok(_), Ok(asked)) if path.ends_with("/audio/speech") => {
            let asked: Value = serde_json::from_str(&asked).unwrap_or_default();
            let words = asked.get("input").and_then(Value::as_str);
            match words.map(|words| world.speaker().play(words)) {
                Some(true) => ("200 OK", "audio/pcm", "\0".repeat(SILENCE)),
                Some(false) => (
                    "503 Service Unavailable",
                    "text/plain",
                    "the speaker is full".to_owned(),
                ),
                None => ("400 Bad Request", "text/plain", "no words".to_owned()),
            }
        }
        _ if path.ends_with("/models") => {
            let list = json!({"object": "list", "data": [{"id": MODEL, "object": "model"}]});
            ("200 OK", "application/json", list.to_string())
        }
        _ if path.ends_with("/props") => {
            let props = json!({"default_generation_settings": {"n_ctx": 1_000_000}});
            ("200 OK", "application/json", props.to_string())
        }
        (Ok(port), Ok(raw)) => match read(world, tools, told, port.name(), raw) {
            Some((request, stream)) => {
                let (raw, all) = (request.raw.clone(), request.messages.clone());
                let helped = port.help(&raw, &all);
                let reply = match helped {
                    // The agent's own, and it is judged as any.
                    Some(call @ ModelReply::Call { .. }) => {
                        port.model(request);
                        call
                    }
                    Some(says) => says,
                    None => port.model(request),
                };
                let (kind, body) = write(tools, reply, stream);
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

#[cfg(test)]
mod tests;

/// The text of a message, its parts each on lines of their own, or its JSON when
/// it has calls or no text.
fn text(message: &Value) -> String {
    let content = message.get("content");
    let texts: Vec<&str> = match content {
        Some(Value::String(text)) => vec![text],
        Some(Value::Array(parts)) => {
            let texts = parts.iter().filter_map(|part| part.get("text")?.as_str());
            texts.collect()
        }
        _ => Vec::new(),
    };
    if texts.is_empty() || message.get("tool_calls").is_some() {
        return message.to_string();
    }
    texts.join("\n")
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
    // Rig sends an id that repeats as another, so the payload says which it is. Of
    // calls with the same one it is that with the id, or the next.
    let mut made: BTreeMap<String, usize> = BTreeMap::new();
    let calls = messages.iter().filter_map(|it| it.get("tool_calls"));
    let calls = calls.filter_map(Value::as_array).flatten();
    let own: BTreeMap<&str, String> = calls
        .filter_map(|call| {
            let sent = call.get("id")?.as_str()?;
            let places = world.places(&call.get("function")?.get("arguments")?.to_string());
            let nth = made.entry(places.first()?.clone()).or_default();
            let named = places.iter().find(|place| *place == sent);
            let place = named.or_else(|| places.get(*nth)).or(places.last())?;
            *nth += 1;
            let own = world.scenario().call(place).and_then(|it| it.id.clone());
            Some((sent, own.unwrap_or_else(|| place.clone())))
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
    let mut nodes = world.scenario().nodes();
    let own_plugins = nodes.find(|(name, _)| *name == node);
    let own_plugins = own_plugins.map(|(_, plugins)| plugins).unwrap_or_default();
    let offered = body.get("tools").and_then(Value::as_array);
    let offered = offered.into_iter().flatten().filter_map(|tool| {
        let name = tool.get("function")?.get("name")?.as_str()?;
        // Two machines can have one tool, for a plugin of each.
        let plugin = tools
            .iter()
            .find(|tool| tool.name == name && own_plugins.contains(&tool.plugin));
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
        // The endpoint does not play such stories.
        ModelReply::Calls(_) | ModelReply::Fails => (json!({"role": "assistant"}), "stop"),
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
            let helper = (tool == HELPER).then(
                || json!({"description": "Check release details", "prompt": op, "tools": []}),
            );
            let arguments = helper.unwrap_or_else(|| {
                known.map_or_else(
                    || json!({"op": op, "payload": payload}),
                    |known| (known.arguments)(&op, &payload),
                )
            });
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
        "model": MODEL, "choices": [choice],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}});
    match stream {
        true => (
            "text/event-stream",
            format!("data: {all}\n\ndata: [DONE]\n\n"),
        ),
        false => ("application/json", all.to_string()),
    }
}

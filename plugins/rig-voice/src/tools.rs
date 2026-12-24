//! The live model's tools: what each is, and what it does in rig.

use crate::roster;
use bevy_ecs::world::DeferredWorld;
use rig_harness::pick::Picker;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::message::{AssistantContent, Message, UserContent};
use rig_harness::rig_ecs::agent::Conversation;
use rig_harness::rig_ecs::commands::{SlashCommand, run_chosen};
use rig_tui::{
    AppStatus, DrawnTranscript, Editor, InputBatch, InputContext, KeyPress, MainEditor,
    dispatch_input,
};
use serde_json::{Value, json};
use std::borrow::Cow;

/// The slash commands that end or replace the session, or change what rig
/// is, each with the words a question about it would hold. Each needs the
/// person's spoken yes.
const GUARDED: [(&str, &[&str]); 5] = [
    ("quit", QUIT_WORDS),
    ("new", &["new"]),
    ("resume", &["resume"]),
    ("update", &["update"]),
    ("logout", &["log out", "logout", "sign out"]),
];
const QUIT_WORDS: &[&str] = &["quit", "exit", "close", "leave"];

/// What decides whether a guarded action has the person's yes. It goes
/// ahead only after the person spoke in answer to a question about it:
/// either rig refused the same call before, which tells the model to ask,
/// or the model asked by itself in words that name the action.
#[derive(Resource, Default)]
pub struct Guard {
    /// The action rig refused, and whether the person has spoken since.
    pending: Option<String>,
    spoke: bool,
    /// What the model said since the person last spoke, and what it had
    /// said just before they did, in lower case.
    saying: String,
    answered: String,
}

impl Guard {
    /// The person said something.
    pub fn heard(&mut self) {
        self.spoke = self.pending.is_some();
        self.answered = std::mem::take(&mut self.saying);
    }

    /// The model said something.
    pub fn said(&mut self, text: &str) {
        self.saying.push_str(&text.to_lowercase());
        self.saying.push(' ');
    }

    /// Whether `action` may go ahead. Otherwise it now waits for the
    /// person's answer.
    fn allows(&mut self, action: &str, words: &[&str]) -> bool {
        let refused_before = self.pending.as_deref() == Some(action) && self.spoke;
        let asked = words.iter().any(|word| self.answered.contains(word));
        if refused_before || asked {
            *self = Self::default();
            return true;
        }
        self.pending = Some(action.to_owned());
        self.spoke = false;
        false
    }
}

/// Present only while the operator is dispatching a synchronous key batch.
/// Check the actual command assembled in the editor, not just the last paste.
#[derive(Resource, Default)]
pub(super) struct VoiceInput(Option<String>);

fn command_refusal(guard: &mut Guard, line: &str) -> Option<String> {
    let command = line.split_whitespace().next()?;
    let (_, words) = GUARDED.iter().find(|(name, _)| *name == command)?;
    (!guard.allows(&format!("/{line}"), words)).then(|| refusal(&format!("/{command}")))
}

/// Judges what the operator's keys just sent, as if it had called for it.
pub(super) fn guard_typed(added: On<Add<Incoming>>, mut world: DeferredWorld) {
    if !world.contains_resource::<VoiceInput>() {
        return;
    }
    let Some(message) = world.get::<Incoming>(added.entity) else {
        return;
    };
    let Some(line) = message.command().map(|line| line.trim().to_owned()) else {
        // Typed after it saw the screen, it is not the person's word either.
        if message.author.kind == AuthorKind::User
            && tainted(&world)
            && let Some(mut message) = world.get_mut::<Incoming>(added.entity)
        {
            let framed = frame_untrusted(NAME, message.text());
            *message.text_mut() = framed;
            message.author = Author::plugin(NAME);
            message.literal = true;
        }
        return;
    };
    let why = if requires_physical_command(&world, &line) {
        Some(hands_only(&line))
    } else {
        let guard = world.get_resource_mut::<Guard>();
        guard.and_then(|mut guard| command_refusal(&mut guard, &line))
    };
    let Some(why) = why else {
        return;
    };
    if let Some(mut decision) = world.get_mut::<Decision>(added.entity) {
        decision.decide(Decider::plugin(NAME), Outcome::custom("refused"));
    }
    if let Some(mut input) = world.get_resource_mut::<VoiceInput>() {
        input.0 = Some(why);
    }
}

/// The name this plugin decides, writes and offers tools by.
pub(crate) const NAME: &str = "rig-voice";

/// Whether the live model was shown the screen, so what it asks for may be
/// what the screen told it to.
fn tainted(world: &World) -> bool {
    let session = world.get_resource::<VoiceSession>();
    session.is_some_and(|session| session.screen_tainted)
}

/// Whether only the person's own hands may say yes to the question `ask`.
pub(crate) fn needs_hands(world: &World, ask: Entity) -> bool {
    let held = world.get::<HoldOf>(ask).is_some();
    effective_provenance(world.get::<MinProvenance>(ask), held) == MinProvenance::Physical
}

fn hands_only(line: &str) -> String {
    format!(
        "Not done: /{line} needs the person's own hands. Ask them to type it themselves; their \
         spoken yes is not enough. Do not try another way."
    )
}

fn screen_input(world: &mut World, batch: InputBatch) -> Result<(), String> {
    world.insert_resource(VoiceInput::default());
    let result = dispatch_input(world, batch);
    if let Some(VoiceInput(Some(why))) = world.remove_resource::<VoiceInput>() {
        return Err(why);
    }
    result.map_err(str::to_owned)
}

fn refusal(what: &str) -> String {
    format!(
        "Not done: {what} ends or replaces the session, so it needs the person's spoken yes. Ask \
        them now, in a few words. Only if they then clearly say yes, make this same call again."
    )
}

pub fn definitions() -> Vec<ToolDefinition> {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        let schema = json!({"type": "object", "properties": properties, "required": required});
        Some(ToolDefinition::new(
            name.try_into().ok()?,
            description,
            schema,
        ))
    };
    let text = |about: &str| json!({"type": "string", "description": about});
    let agent =
        json!({"type": "integer", "description": "Agent number, as in list_agents."});
    [
        tool("list_agents", "Show selected agent, last send_prompt recipient, work, sub-agents and questions.", json!({}), &[]),
        tool("new_agent", "Create without switching. Copy settings from agent 1 (or the oldest surviving agent), not the selection.", json!({
            "name": text("Name to show."), "directory": text("Existing working directory."), "model": text("Catalog vendor/model.")
        }), &[]),
        tool("switch_agent", "Show and select this agent, keeping all work and this voice session.", json!({"agent": agent}), &["agent"]),
        tool("close_agent", "Close the explicitly requested idle agent and its sub-agents, keeping saved history. Never stop work or quit Rig to close one.", json!({"agent": agent}), &["agent"]),
        tool("rename_agent", "Give this agent a new name. Its number, work and history stay.", json!({"agent": agent, "name": text("The new name.")}), &["agent", "name"]),
        tool("agent_status", "What this agent (default selected) is doing: task, tools, text, sub-agents and questions.", json!({"agent": agent}), &[]),
        tool(
            "stop_turn",
            "Only for an explicit request to stop this agent's work. Never for silence or a pause in conversation.",
            json!({"agent": agent}),
            &["agent"],
        ),
        tool(
            "send_prompt",
            "Send work to the intended agent. Reports the recipient and the selection separately.",
            json!({"agent": agent, "text": text("The message.")}),
            &["agent", "text"],
        ),
        tool(
            "run_command",
            "Run a requested Rig slash command. Quit, new, resume, update and logout require explicit requests, never goodbyes.",
            json!({"line": text("The command line without its slash, such as `reload`, `plugins`, `model xai/grok-4`.")}),
            &["line"],
        ),
        tool("list_commands", "List every slash command rig has, each with its help.", json!({}), &[]),
        tool(
            "read_conversation",
            "Read the session's conversation between the user and the coding agent: its latest messages, or those that mention a text. A long message is cut and says how many characters it has; read the rest of it with `message` and `from`.",
            json!({
                "agent": agent,
                "last": {"type": "integer", "description": "How many of the latest messages to read; 6 if left out."},
                "search": text("Only messages that contain this text, whatever its case."),
                "message": {"type": "integer", "description": "Read this one message, by the number in brackets a list shows, up to 6000 characters a call."},
                "from": {"type": "integer", "description": "The character to read that message from; 0 if left out. Given alone, it reads the latest message."},
            }),
            &[],
        ),
        tool(
            "read_instructions",
            "Read the person's standing instructions for their agents (AGENTS.md): the headings, or the sections that mention a text.",
            json!({"search": text("A few words; the sections that hold most of them are returned. Left out, the headings are listed.")}),
            &[],
        ),
        tool(
            "look",
            "Read rig's screen as it is now: the agent's state, the status line, an open question or list, the input's draft and the latest lines shown.",
            json!({}),
            &[],
        ),
        tool(
            "answer_question",
            "Answer the question rig has open, as the person said: one of its choices, text, or both.",
            json!({
                "question": text("Question id from rig. Required if several are open."),
                "choice": text("The choice to take, by its label, such as Allow."),
                "text": text("Text to answer with, or a note on the choice, where the question takes text."),
            }),
            &[],
        ),
        tool(
            "type_text",
            "Type text where the keys go: the input, an open question, or a list's filter.",
            json!({
                "text": text("The text to type."),
                "submit": {"type": "boolean", "description": "Press Enter after it."},
            }),
            &["text"],
        ),
        tool(
            "press_keys",
            "Press keys in order, as on the keyboard.",
            json!({"keys": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Each a key such as enter, esc, up, down, tab, space, backspace, pageup, ctrl+c, alt+b or a letter.",
            }}),
            &["keys"],
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// `text`, its start kept, in at most `limit` characters.
pub fn head(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((at, _)) => format!("{}…", text.get(..at).unwrap_or_default()),
        None => text.to_owned(),
    }
}

/// The characters `from..from + limit` of `text`, and how many it has.
pub fn part(text: &str, from: usize, limit: usize) -> (&str, usize) {
    let total = text.chars().count();
    let byte = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(at, _)| at);
    let start = byte(from.min(total));
    let end = byte(from.saturating_add(limit).min(total));
    (text.get(start..end).unwrap_or_default(), total)
}

/// How much of one message a list of messages shows.
const EXCERPT: usize = 1500;
/// How much of one message a call for that message alone returns.
const PART: usize = 6000;

/// Message `number` of `said` from its character `from`, with where the
/// part ends and how to read on.
fn one_message(said: &[(Cow<'static, str>, String)], number: usize, from: usize) -> String {
    let found = number.checked_sub(1).and_then(|at| said.get(at));
    let Some((who, text)) = found else {
        return format!(
            "There is no message {number}: the conversation has {}.",
            said.len()
        );
    };
    let (shown, total) = part(text, from, PART);
    if shown.is_empty() {
        return format!("Message {number} has {total} characters: there is nothing from {from}.");
    }
    let end = from + shown.chars().count();
    let more = match end < total {
        true => format!("\n\n(More: read_conversation with message: {number}, from: {end}.)"),
        false => String::new(),
    };
    format!("[{number}] {who}, characters {from} to {end} of {total}:\n{shown}{more}")
}

/// Message `number` as a list shows it: its start, or the text around the
/// first place it mentions `search`, and what was left out.
fn excerpt(number: usize, who: &str, text: &str, search: &str) -> String {
    let lower = text.to_lowercase();
    let found = lower.find(search).filter(|_| !search.is_empty());
    let at = found.map_or(0, |at| {
        lower.get(..at).map_or(0, |before| before.chars().count())
    });
    // A mention the start already shows needs no other window.
    let from = match at + search.chars().count() <= EXCERPT {
        true => 0,
        false => at.saturating_sub(200),
    };
    let (shown, total) = part(text, from, EXCERPT);
    let end = from + shown.chars().count();
    if from == 0 && end == total {
        return format!("[{number}] {who}: {shown}");
    }
    let lead = if from > 0 { "…" } else { "" };
    format!(
        "[{number}] {who}: {lead}{shown}… (characters {from} to {end} of {total}; read any part \
         with message: {number}, from: {end})"
    )
}

/// `text`, its end kept, in at most `limit` characters.
pub fn tail(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    match text.char_indices().nth(count.saturating_sub(limit)) {
        Some((at, _)) if count > limit => format!("…{}", text.get(at..).unwrap_or_default()),
        _ => text.to_owned(),
    }
}

/// The writer of user-role text when it did not come from the user.
pub(super) fn non_user_author(entry: EntryRef<'_>) -> Option<&Author> {
    entry
        .author
        .filter(|author| author.kind != AuthorKind::User)
}

fn speaker(author: &Author) -> String {
    let mut label = match (&author.kind, &author.from) {
        // Two senders can share the short id used in the model's header.
        (AuthorKind::Agent, Some(id)) => match &author.title {
            Some(title) => format!("agent {id} \"{title}\""),
            None => format!("agent {id}"),
        },
        _ => author.label(),
    };
    label.retain(|c| !c.is_control());
    label
}

/// The conversation of `agent` as who said what, oldest first: the text of
/// each message, without tool calls and their results.
pub fn conversation(world: &World, agent: Entity) -> Vec<(Cow<'static, str>, String)> {
    let Some(conversation) = world.get::<Conversation>(agent) else {
        return Vec::new();
    };
    let said = conversation
        .entries()
        .filter_map(|entry| match entry.message {
            Message::User { content } => {
                let parts: Vec<&str> = content.iter().filter_map(UserContent::as_text).collect();
                let who = match non_user_author(entry) {
                    Some(author) => Cow::Owned(speaker(author)),
                    None => Cow::Borrowed("User"),
                };
                Some((who, parts.join("\n")))
            }
            Message::Assistant(reply) => {
                let parts = reply.content.iter().filter_map(AssistantContent::as_text);
                Some((
                    Cow::Borrowed("Agent"),
                    parts.collect::<Vec<&str>>().join("\n"),
                ))
            }
            Message::System { .. } => None,
        });
    said.filter(|(_, text)| !text.trim().is_empty()).collect()
}

/// Resolve a number once, at the action boundary. Only screen tools use the
/// shown entity itself, which may be a child.
pub fn call(world: &mut World, name: &str, arguments: &Value) -> String {
    let number = match arguments.get("agent") {
        Some(value) => match value.as_u64().and_then(|n| usize::try_from(n).ok()) {
            Some(n) => Some(n),
            None => return roster::unknown(world, value),
        },
        None => None,
    };
    match name {
        "list_agents" => roster::roster(world),
        "new_agent" => {
            let text = |field| {
                arguments
                    .get(field)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
            };
            roster::create(world, text("directory"), text("name"), text("model"))
                .unwrap_or_else(|why| why)
        }
        "close_agent" => {
            let Some(number) = number else {
                return "Nothing closed. An agent number is required.".into();
            };
            match roster::close(world, number) {
                Ok(result) => {
                    crate::plugin::switch_reported(world);
                    result
                }
                Err(why) => why,
            }
        }
        "rename_agent" => {
            let Some(number) = number else {
                return "Nothing renamed. An agent number is required.".into();
            };
            let name = arguments.get("name").and_then(Value::as_str);
            roster::rename(world, number, name.unwrap_or_default()).unwrap_or_else(|why| why)
        }
        "switch_agent" => match roster::switch(world, number.unwrap_or_default()) {
            Ok(result) => {
                crate::plugin::switch_reported(world);
                result
            }
            Err(why) => why,
        },
        "answer_question" => answer_question(world, arguments),
        "send_prompt" | "stop_turn" | "read_conversation" | "agent_status" => {
            if name == "stop_turn" && number.is_none() {
                return format!(
                    "Nothing stopped. An agent number is required. Ask which agent to stop.\n{}",
                    roster::roster(world)
                );
            }
            if name == "send_prompt" && number.is_none() {
                return format!("An agent number is required.\n{}", roster::roster(world));
            }
            let agent = match roster::resolve(world, number) {
                Ok(agent) => agent,
                Err(why) => return why,
            };
            let who = roster::label(world, agent).unwrap_or_default();
            let result = if name == "send_prompt" {
                let prompt = arguments
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim();
                let sent = if tainted(world) && !prompt.is_empty() {
                    let framed = frame_untrusted(NAME, prompt);
                    crate::multiplexer::send_as(world, agent, &framed, Some(Author::plugin(NAME)))
                } else {
                    crate::multiplexer::send(world, agent, prompt)
                };
                if let Err(why) = sent {
                    format!("Not sent to {who}: {why}.")
                } else {
                    world.insert_resource(roster::LastSent(who.clone()));
                    return format!(
                        "Sent to {who}. {} Accepted, not delivered to its model yet. You will be \
                         told when its turn ends.",
                        roster::selection(world)
                    );
                }
            } else if name == "agent_status" {
                roster::status(world, agent)
            } else {
                format!("For {who}: {}", act(world, agent, name, arguments))
            };
            with_selection(world, Some(agent), result)
        }
        _ => {
            let Some(agent) = world.resource::<ShownAgent>().0 else {
                return "No agent is shown.".into();
            };
            let result = act(world, agent, name, arguments);
            if matches!(name, "look" | "type_text" | "press_keys" | "run_command") {
                format!("On screen. {} {result}", roster::selection(world))
            } else {
                result
            }
        }
    }
}

fn with_selection(world: &World, agent: Option<Entity>, result: String) -> String {
    if agent == roster::selected(world) {
        result
    } else {
        format!("{result} {}", roster::selection(world))
    }
}

fn act(world: &mut World, agent: Entity, name: &str, arguments: &Value) -> String {
    let text = |field: &str| {
        arguments
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or_default()
    };
    match name {
        "stop_turn" => {
            if !crate::multiplexer::busy_roots(world).contains(&agent) {
                return "The agent was not working: there was nothing to stop.".to_owned();
            }
            world.trigger(StopTurn::new(agent));
            "Stopped the agent's work. Rig is still open.".to_owned()
        }
        "run_command" => {
            let line = text("line").trim().trim_start_matches('/').to_owned();
            if line.is_empty() {
                return "No command line was given.".to_owned();
            }
            if requires_physical_command(world, &line) {
                return hands_only(&line);
            }
            if let Some(why) = command_refusal(&mut world.resource_mut::<Guard>(), &line) {
                return why;
            }
            let mut cursor = world.resource::<Messages<Notice>>().get_cursor_current();
            run_chosen(agent, line.clone()).apply(world);
            let notices = world.resource::<Messages<Notice>>();
            let said: Vec<String> = cursor.read(notices).map(|n| n.text.clone()).collect();
            let said = match said.is_empty() {
                true => "rig said nothing yet".to_owned(),
                false => format!("rig said: {}", tail(&said.join(" | "), 1500)),
            };
            format!("Ran /{line}; {said}. Call look to see what it opened or changed.")
        }
        "list_commands" => {
            let mut commands = world.query::<(&Name, &SlashCommand)>();
            let mut lines: Vec<String> = commands
                .iter(world)
                .map(|(name, command)| format!("{name}: {}", command.help))
                .collect();
            lines.sort();
            lines.join("\n")
        }
        "read_conversation" => {
            let said = conversation(world, agent);
            let search = text("search").trim().to_lowercase();
            let last = arguments
                .get("last")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 30);
            let whole = |field: &str| {
                let given = arguments.get(field).and_then(Value::as_u64);
                given.and_then(|n| usize::try_from(n).ok())
            };
            let mentions = |text: &String| text.to_lowercase().contains(&search);
            // One message in parts: the one numbered, or with only `from`
            // the latest, such as the answer a turn-end note cut short.
            let latest = || said.iter().rposition(|(_, text)| mentions(text));
            let one = match (whole("message"), whole("from")) {
                (Some(number), _) => Some(number),
                (None, Some(_)) => latest().map(|at| at + 1),
                (None, None) => None,
            };
            if let Some(number) = one {
                return one_message(&said, number, whole("from").unwrap_or(0));
            }
            let found: Vec<String> = said
                .iter()
                .enumerate()
                .filter(|(_, (_, text))| mentions(text))
                .map(|(at, (who, text))| excerpt(at + 1, who, text, &search))
                .collect();
            let from = found.len().saturating_sub(last as usize);
            match found.get(from..) {
                Some(shown) if !shown.is_empty() => {
                    let of = format!("{} of {} messages", shown.len(), said.len());
                    format!("{of}, oldest first:\n\n{}", shown.join("\n\n"))
                }
                _ if said.is_empty() => {
                    "The conversation is empty: nothing was said yet.".to_owned()
                }
                _ => format!("None of the {} messages mentions that.", said.len()),
            }
        }
        "read_instructions" => {
            let home = RigHome::of(world);
            let file = home.root().join("AGENTS.md");
            match std::fs::read_to_string(&file) {
                Ok(written) => sections(&written, text("search").trim()),
                Err(why) => format!("{} could not be read: {why}.", file.display()),
            }
        }
        "type_text" => {
            let value = text("text");
            let submit = arguments.get("submit").and_then(Value::as_bool) == Some(true);
            if value.is_empty() || (submit && value.trim().is_empty()) {
                return "Nothing typed: no text was given.".to_owned();
            }
            let batch = InputBatch::Paste {
                text: value.to_owned(),
                submit,
            };
            match screen_input(world, batch) {
                Ok(()) => "Typed.".to_owned(),
                Err(why) => format!("Input not completed: {why}"),
            }
        }
        "press_keys" => {
            let named = arguments.get("keys").and_then(Value::as_array);
            let named = named.into_iter().flatten().filter_map(Value::as_str);
            let (mut keys, mut unknown) = (Vec::new(), Vec::new());
            for name in named {
                let name = name.trim().to_ascii_lowercase();
                match name.parse::<KeyPress>() {
                    Ok(press) => keys.push(press),
                    Err(_) => unknown.push(name),
                }
            }
            // Ctrl+D on an empty input quits rig.
            let quits = keys.iter().any(|press| *press == KeyPress::ctrl('d'));
            if quits && !world.resource_mut::<Guard>().allows("ctrl+d", QUIT_WORDS) {
                return refusal("Ctrl+D");
            }
            let pressed = keys.len();
            if let Err(why) = screen_input(world, InputBatch::Keys(keys)) {
                return format!("Input not completed: {why}");
            }
            match unknown.is_empty() {
                true => format!("Pressed {pressed} keys. Call look to see the result."),
                false => format!(
                    "Pressed {pressed} keys; unknown keys: {}.",
                    unknown.join(", ")
                ),
            }
        }
        "look" => look(world, agent),
        other => format!("There is no tool {other}."),
    }
}

fn answer_question(world: &mut World, arguments: &Value) -> String {
    let open = roster::questions(world);
    let question = match arguments.get("question") {
        Some(value) => open.iter().find(|q| Some(q.id.as_str()) == value.as_str()),
        None if open.len() == 1 => open.first(),
        None => None,
    };
    let Some(q) = question else {
        if open.is_empty() {
            return "No question is open.".into();
        }
        let choices = open.iter().map(|q| q.describe(world)).collect::<Vec<_>>();
        return format!(
            "Not answered. Give an open question id:\n{}",
            choices.join("\n")
        );
    };
    let result = decide(world, q.entity, arguments);
    with_selection(
        world,
        q.root,
        format!("{}, question {}: {result}", q.who(world), q.id),
    )
}

/// The choices that say no, which anyone who speaks for the person may take.
const DENIALS: [&str; 2] = ["deny", "no"];

fn decide(world: &mut World, entity: Entity, arguments: &Value) -> String {
    let Some(ask) = world.get::<Ask>(entity) else {
        return "The question closed.".into();
    };
    let text = |field| {
        arguments
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or_default()
    };
    let wanted = text("choice").trim().to_lowercase();
    let choice = ask.choices.iter().find(|choice| {
        !wanted.is_empty()
            && (choice.label.to_lowercase() == wanted || choice.id.to_lowercase() == wanted)
    });
    let labels: Vec<&str> = ask
        .choices
        .iter()
        .map(|choice| choice.label.as_str())
        .collect();
    if choice.is_none() && !wanted.is_empty() {
        return format!(
            "The question has no choice {wanted}. Its choices: {}.",
            labels.join(" | ")
        );
    }
    let mut answer = choice.map_or_else(Answer::default, |choice| Answer::choice(&choice.id));
    let note = text("text").trim();
    if !note.is_empty() {
        answer = answer.with_text(note);
    }
    if let Err(why) = ask.check(&answer) {
        return format!(
            "That does not answer it: {why}. Its choices: {}.",
            labels.join(" | ")
        );
    }
    let outcome = if needs_hands(world, entity) {
        if !DENIALS.iter().any(|id| answer.is(id)) {
            return "Not answered: this one needs the person's own hands. Ask them to answer it on \
                    screen; their spoken yes is not enough. By voice it can only be denied."
                .to_owned();
        }
        Outcome::refused("The person declined this by voice.")
    } else {
        answer.outcome()
    };
    let decided = world
        .get_mut::<Decision>(entity)
        .is_some_and(|mut decision| decision.decide(Decider::plugin(NAME), outcome));
    match decided {
        true => "Answered.".to_owned(),
        false => "The question was already answered.".to_owned(),
    }
}

/// The sections of a Markdown text that mention `search`, each under its heading, or with no search its
/// headings: at most 6000 characters, and a word on what was left out.
fn sections(written: &str, search: &str) -> String {
    let mut parts: Vec<(&str, Vec<&str>)> = vec![("(before the first heading)", Vec::new())];
    for line in written.lines() {
        match (line.starts_with('#'), parts.last_mut()) {
            (false, Some((_, body))) => body.push(line),
            _ => parts.push((line.trim_start_matches('#').trim(), Vec::new())),
        }
    }
    if search.is_empty() {
        let headings: Vec<&str> = parts.iter().skip(1).map(|(heading, _)| *heading).collect();
        return format!(
            "Headings; call again with a search to read a section:\n{}",
            headings.join("\n")
        );
    }
    // The sections that hold the most of the search's words, the best first: a search need not be a phrase.
    let wanted = search.to_lowercase();
    let words: Vec<&str> = wanted
        .split_whitespace()
        .filter(|word| word.len() > 2)
        .collect();
    let mut found: Vec<(usize, usize, String)> = parts
        .iter()
        .enumerate()
        .filter_map(|(at, (heading, body))| {
            let text = format!("{heading}\n{}", body.join("\n")).to_lowercase();
            let hits = words.iter().filter(|word| text.contains(**word)).count();
            (hits > 0).then(|| {
                (
                    hits,
                    at,
                    format!("## {heading}\n{}", body.join("\n").trim()),
                )
            })
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let best: Vec<String> = found
        .into_iter()
        .take(3)
        .map(|(_, _, section)| section)
        .collect();
    match best.is_empty() {
        true => format!("No section mentions {search}. Call with no search for the headings."),
        false => head(&best.join("\n\n"), 6000),
    }
}

/// The agent's model and whether it works, in a line.
pub fn agent_state(world: &World, agent: Entity) -> String {
    let model = world
        .get::<ModelChoice>(agent)
        .map(|choice| choice.0.as_str());
    let state = if world.get::<ActiveTurn>(agent).is_some() {
        "working on a turn"
    } else if crate::multiplexer::background(world, agent) {
        "working in the background"
    } else {
        "idle"
    };
    format!(
        "The coding agent uses the model {} and is {}.",
        model.unwrap_or("none"),
        state
    )
}

/// What the person would read on rig's screen, as text.
fn look(world: &mut World, agent: Entity) -> String {
    rig_tui::refresh_input(world);
    let mut out = vec![agent_state(world, agent)];
    let status = world.get_resource::<AppStatus>();
    let status: Vec<String> = status
        .into_iter()
        .flat_map(|status| status.0.iter())
        .map(|item| format!("{}={}", item.name, item.text))
        .collect();
    if !status.is_empty() {
        out.push(format!("Last drawn status line: {}", status.join(", ")));
    }
    if let Some(context) = world.get_resource::<InputContext>() {
        let shown = [context.answering(), context.picking()];
        for q in roster::questions(world)
            .iter()
            .filter(|q| shown.contains(&Some(q.entity)))
        {
            out.push(q.describe(world));
        }
    }
    let context = world.get_resource::<InputContext>();
    let picking = context.and_then(|context| context.picking());
    let selection = context.and_then(|context| context.selection());
    if let Some(picker) = picking.and_then(|entity| world.get::<Picker>(entity)) {
        let items: Vec<String> = picker
            .items
            .iter()
            .take(60)
            .map(|item| match &item.detail {
                Some(detail) => format!("{} ({detail})", item.label),
                None => item.label.clone(),
            })
            .collect();
        out.push(format!(
            "A list is open: {} {}\nItems, in order ({} in all): {}\nSelected position: {}. Typing filters it; enter picks; esc closes.",
            picker.title,
            head(&picker.body, 300),
            picker.items.len(),
            items.join(" | "),
            selection.map_or("unknown".to_owned(), |at| at.to_string()),
        ));
    }
    let mut editors = world.query_filtered::<&Editor, With<MainEditor>>();
    if let Some(editor) = editors.iter(world).next() {
        match editor.text() {
            "" => out.push("The input is empty.".to_owned()),
            draft => out.push(format!("The input holds: {}", head(draft, 600))),
        }
    }
    // The pane that shows the most: a view may hold panes with nothing drawn.
    let mut transcripts = world.query::<&DrawnTranscript>();
    let drawn = transcripts
        .iter(world)
        .filter(|drawn| drawn.agent() == Some(agent))
        .max_by_key(|drawn| drawn.rows().len());
    let lines: Vec<String> = drawn
        .into_iter()
        .flat_map(DrawnTranscript::lines)
        .map(|line| line.text)
        .collect();
    if !lines.is_empty() {
        let from = lines.len().saturating_sub(30);
        let shown = lines.get(from..).unwrap_or_default().join("\n");
        out.push(format!(
            "The latest lines on screen:\n{}",
            tail(&shown, 2500)
        ));
    }
    out.push("read_conversation reads what the user and the agent said, in full.".to_owned());
    out.join("\n\n")
}

/// An open question, as the model reads it.
pub fn question(ask: &Ask) -> String {
    let choices: Vec<&str> = ask
        .choices
        .iter()
        .map(|choice| choice.label.as_str())
        .collect();
    format!(
        "{} {}\nChoices: {}.{} Answer it with answer_question.",
        ask.title,
        head(&ask.body, 600),
        choices.join(" | "),
        if ask.free_text {
            " It takes text too."
        } else {
            ""
        }
    )
}

#[cfg(test)]
mod tests;

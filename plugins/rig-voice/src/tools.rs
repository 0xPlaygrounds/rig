//! The live model's tools: what each is, and what it does in rig.

use rig_harness::pick::Picker;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::message::{AssistantContent, Message, UserContent};
use rig_harness::rig_ecs::agent::Conversation;
use rig_harness::rig_ecs::commands::{SlashCommand, run_chosen};
use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use rig_tui::{
    AppStatus, DrawnTranscript, Editor, InputContext, KeyInput, KeyPress, MainEditor, PendingInput,
};
use serde_json::{Value, json};

/// The slash commands that end or replace the session, or change what rig
/// is: each needs the person's spoken yes.
const GUARDED: [&str; 5] = ["quit", "new", "resume", "update", "logout"];

/// An action that waits for the person's yes, and whether they have spoken
/// since the model was told to ask.
#[derive(Resource, Default)]
pub struct Guard {
    pending: Option<String>,
    spoke: bool,
}

impl Guard {
    /// The person said something.
    pub fn heard(&mut self) {
        self.spoke = self.pending.is_some();
    }

    /// Whether `action` may go ahead: only when it was refused before and
    /// the person has spoken since. Otherwise it now waits for them.
    fn allows(&mut self, action: &str) -> bool {
        if self.pending.as_deref() == Some(action) && self.spoke {
            *self = Self::default();
            return true;
        }
        *self = Self {
            pending: Some(action.to_owned()),
            spoke: false,
        };
        false
    }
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
        Some(ToolDefinition::new(name.try_into().ok()?, description, schema))
    };
    let text = |about: &str| json!({"type": "string", "description": about});
    [
        tool(
            "stop_turn",
            "Stop what the coding agent is doing right now: interrupt, cancel, halt. Rig stays open.",
            json!({}),
            &[],
        ),
        tool(
            "send_prompt",
            "Send a message to the coding agent as the user, starting or steering its work.",
            json!({"text": text("The message.")}),
            &["text"],
        ),
        tool(
            "run_command",
            "Run one of rig's slash commands, as if typed in its input. Returns what rig said.",
            json!({"line": text("The command line without its slash, such as `reload`, `plugins`, `model xai/grok-4`.")}),
            &["line"],
        ),
        tool("list_commands", "List every slash command rig has, each with its help.", json!({}), &[]),
        tool(
            "read_conversation",
            "Read the session's conversation between the user and the coding agent: its latest messages, or those that mention a text.",
            json!({
                "last": {"type": "integer", "description": "How many of the latest messages to read; 6 if left out."},
                "search": text("Only messages that contain this text, whatever its case."),
            }),
            &[],
        ),
        tool(
            "look",
            "Read rig's screen as it is now: the agent's state, the status line, an open question or list, the input's draft and the latest lines shown.",
            json!({}),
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

/// `text`, its end kept, in at most `limit` characters.
pub fn tail(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    match text.char_indices().nth(count.saturating_sub(limit)) {
        Some((at, _)) if count > limit => format!("…{}", text.get(at..).unwrap_or_default()),
        _ => text.to_owned(),
    }
}

/// The conversation of `agent` as who said what, oldest first: the text of
/// each message, without tool calls and their results.
pub fn conversation(world: &World, agent: Entity) -> Vec<(&'static str, String)> {
    let Some(conversation) = world.get::<Conversation>(agent) else {
        return Vec::new();
    };
    let said = |message: &Message| match message {
        Message::User { content } => {
            let parts: Vec<&str> = content.iter().filter_map(UserContent::as_text).collect();
            Some(("User", parts.join("\n")))
        }
        Message::Assistant(reply) => {
            let parts = reply.content.iter().filter_map(AssistantContent::as_text);
            Some(("Agent", parts.collect::<Vec<&str>>().join("\n")))
        }
        Message::System { .. } => None,
    };
    let messages = conversation.messages().iter();
    let said = messages.filter_map(|message| said(message));
    said.filter(|(_, text)| !text.trim().is_empty()).collect()
}

/// Does one tool call for `agent` and answers what the model reads.
pub fn call(world: &mut World, agent: Entity, name: &str, arguments: &Value) -> String {
    let text = |field: &str| arguments.get(field).and_then(Value::as_str).unwrap_or_default();
    match name {
        "stop_turn" => {
            if world.get::<ActiveTurn>(agent).is_none() {
                return "The agent was not working: there was nothing to stop.".to_owned();
            }
            world.trigger(StopTurn::new(agent));
            "Stopped the agent's turn. Rig is still open.".to_owned()
        }
        "run_command" => {
            let line = text("line").trim().trim_start_matches('/').to_owned();
            let command = line.split_whitespace().next().unwrap_or_default().to_owned();
            if command.is_empty() {
                return "No command line was given.".to_owned();
            }
            if GUARDED.contains(&command.as_str())
                && !world.resource_mut::<Guard>().allows(&format!("/{line}"))
            {
                return refusal(&format!("/{command}"));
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
        "send_prompt" => {
            let prompt = text("text").trim().to_owned();
            if prompt.is_empty() {
                return "No text was given.".to_owned();
            }
            world.trigger(Deliver::new(agent, prompt, DeliveryMode::Steer));
            "Sent to the agent. You will be told when its turn ends.".to_owned()
        }
        "read_conversation" => {
            let said = conversation(world, agent);
            let search = text("search").trim().to_lowercase();
            let last = arguments.get("last").and_then(Value::as_u64).unwrap_or(6).clamp(1, 30);
            let found: Vec<String> = said
                .iter()
                .enumerate()
                .filter(|(_, (_, text))| text.to_lowercase().contains(&search))
                .map(|(at, (who, text))| format!("[{}] {who}: {}", at + 1, head(text, 1500)))
                .collect();
            let from = found.len().saturating_sub(last as usize);
            match found.get(from..) {
                Some(shown) if !shown.is_empty() => {
                    let of = format!("{} of {} messages", shown.len(), said.len());
                    format!("{of}, oldest first:\n\n{}", shown.join("\n\n"))
                }
                _ if said.is_empty() => "The conversation is empty: nothing was said yet.".to_owned(),
                _ => format!("None of the {} messages mentions that.", said.len()),
            }
        }
        "type_text" => {
            let mut keys = vec![KeyInput::Event(Event::Paste(text("text").to_owned()))];
            if arguments.get("submit").and_then(Value::as_bool) == Some(true) {
                keys.push(KeyInput::Event(Event::Key(KeyEvent::from(KeyCode::Enter))));
            }
            world.resource_mut::<PendingInput>().0.extend(keys);
            "Typed.".to_owned()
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
            if quits && !world.resource_mut::<Guard>().allows("ctrl+d") {
                return refusal("Ctrl+D");
            }
            let pressed = keys.len();
            let events = keys.into_iter().map(|press| {
                let modifiers: KeyModifiers = press.modifiers;
                KeyInput::Event(Event::Key(KeyEvent::new(press.code, modifiers)))
            });
            world.resource_mut::<PendingInput>().0.extend(events);
            match unknown.is_empty() {
                true => format!("Pressed {pressed} keys. Call look to see the result."),
                false => format!("Pressed {pressed} keys; unknown keys: {}.", unknown.join(", ")),
            }
        }
        "look" => look(world, agent),
        other => format!("There is no tool {other}."),
    }
}

/// The agent's model and whether it works, in a line.
pub fn agent_state(world: &World, agent: Entity) -> String {
    let model = world.get::<ModelChoice>(agent).map(|choice| choice.0.as_str());
    let working = world.get::<ActiveTurn>(agent).is_some();
    format!(
        "The coding agent uses the model {} and is {}.",
        model.unwrap_or("none"),
        if working { "working on a turn" } else { "idle" }
    )
}

/// What the person would read on rig's screen, as text.
fn look(world: &mut World, agent: Entity) -> String {
    let mut out = vec![agent_state(world, agent)];
    let status = world.get_resource::<AppStatus>();
    let status: Vec<String> = status
        .into_iter()
        .flat_map(|status| status.0.iter())
        .map(|item| format!("{}={}", item.name, item.text))
        .collect();
    if !status.is_empty() {
        out.push(format!("Status line: {}", status.join(", ")));
    }
    let context = world.get_resource::<InputContext>();
    let asked = context.and_then(|context| context.answering());
    let picking = context.and_then(|context| context.picking());
    let selection = context.and_then(|context| context.selection());
    if let Some(ask) = asked.and_then(|entity| world.get::<Ask>(entity)) {
        out.push(question(ask));
    }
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
    let drawn = transcripts.iter(world).max_by_key(|drawn| drawn.rows().len());
    let lines: Vec<String> = drawn.into_iter().flat_map(DrawnTranscript::lines).map(|line| line.text).collect();
    if !lines.is_empty() {
        let from = lines.len().saturating_sub(30);
        let shown = lines.get(from..).unwrap_or_default().join("\n");
        out.push(format!("The latest lines on screen:\n{}", tail(&shown, 2500)));
    }
    out.push("read_conversation reads what the user and the agent said, in full.".to_owned());
    out.join("\n\n")
}

/// An open question, as the model reads it.
pub fn question(ask: &Ask) -> String {
    let choices: Vec<&str> = ask.choices.iter().map(|choice| choice.label.as_str()).collect();
    format!(
        "A question is open: {} {}\nChoices, in order: {}.{}",
        ask.title,
        head(&ask.body, 600),
        choices.join(" | "),
        if ask.free_text { " Text may be typed too." } else { "" }
    )
}

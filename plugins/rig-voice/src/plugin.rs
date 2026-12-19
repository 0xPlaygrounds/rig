//! The plugin: an open microphone to a live model that operates rig with a
//! few general tools (run any slash command, send a prompt, type, press
//! keys, look at the screen), toggled with a key and `/voice`.

use std::path::PathBuf;
use std::sync::Mutex;

use rig_harness::pick::Picker;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_ecs::commands::{SlashCommand, run_chosen};
use rig_harness::rig_ecs::session_log::ReflectSaved;
use rig_tui::crossterm::event::{Event, KeyEvent};
use rig_tui::{
    AppKeyBindingsExt, AppKeyHintsExt, AppStatus, AppStatusPartsExt, DrawnTranscript, Editor,
    FRONT, InputContext, KeyBinding, KeyHint, KeyInput, KeyPress, KeyPressed, Keys, MainEditor,
    PendingInput, Side, StatusItem, StatusSystems, Tone,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::engine::{self, Config, Down, Handle, Provider, Source, Up};

/// Voice control of rig through a live model: `[voice]` in settings.toml.
#[derive(Default)]
pub struct VoicePlugin;

/// `[voice]` of `RIG_HOME/settings.toml`.
#[derive(Resource, Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceSettings {
    /// `openai`, `gemini` or `xai`; `/voice <provider>` changes it for the session.
    pub provider: Option<String>,
    /// Each provider's live model, in place of its default.
    pub openai_model: Option<String>,
    pub gemini_model: Option<String>,
    pub xai_model: Option<String>,
    /// The provider's voice, by name.
    pub voice: Option<String>,
    /// The key that opens and closes the microphone. Default `ctrl+t`.
    pub key: Option<String>,
    /// Keep listening while a reply plays, for headphones. Off, the
    /// microphone is closed while the speaker sounds.
    pub barge_in: bool,
    /// How loud the microphone must be to send anything (RMS, 0 to 32767).
    pub gate: Option<u32>,
    /// More instructions for the live model.
    pub instructions: Option<String>,
    /// Do not play the replies.
    pub mute: bool,
    /// A WAV file spoken in the microphone's place, once: for tests.
    pub clip: Option<PathBuf>,
}

/// Whether the microphone is meant to be open, and to whom. Kept with the
/// session, so `/reload` reopens it.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved)]
pub struct VoiceWanted {
    pub open: bool,
    /// The provider chosen with `/voice`, else the setting's.
    pub provider: Option<String>,
}

#[derive(Default, PartialEq, Clone, Copy)]
enum Phase {
    #[default]
    Off,
    Connecting,
    Listening,
}

/// The session that runs, if one does.
#[derive(Resource, Default)]
struct Live {
    session: Option<(Provider, Mutex<Handle>)>,
    phase: Phase,
}

const ITEM: StatusItem = StatusItem::new("voice", Side::Left, 90, 9);
const DEFAULT_KEY: &str = "ctrl+t";

impl Plugin for VoicePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<VoiceSettings>("voice");
    }

    fn finish(&self, app: &mut App) {
        if !app.runs_front(FRONT) {
            return;
        }
        let settings = app.world().resource::<VoiceSettings>().clone();
        let key = settings.key.as_deref().unwrap_or(DEFAULT_KEY);
        let keys = key.parse::<Keys>().or_else(|_| DEFAULT_KEY.parse::<Keys>());
        if let Ok(keys) = keys {
            let binding = KeyBinding::new(keys, "Voice: open or close the microphone");
            app.add_key_binding(binding, |_: On<KeyPressed>, mut wanted: ResMut<VoiceWanted>| {
                wanted.open = !wanted.open;
            });
        }
        app.add_key_hint(KeyHint::new("Ctrl+T voice", 4));
        app.register_type::<VoiceWanted>()
            .init_resource::<VoiceWanted>()
            .init_resource::<Live>()
            .init_resource::<AppStatus>()
            .add_status_part(&ITEM, "Voice: the microphone")
            .add_command(
                "voice",
                "Voice control: on, off, or a provider (openai, gemini, xai)",
                voice,
            )
            .add_systems(Update, (reconcile, pump).chain())
            .add_systems(PostUpdate, show.in_set(StatusSystems::Show));
    }
}

/// `/voice [on|off|openai|gemini|xai]`; alone it toggles.
fn voice(
    In(args): In<CommandArgs>,
    mut wanted: ResMut<VoiceWanted>,
    mut notices: MessageWriter<Notice>,
) {
    match args.args.trim() {
        "" => wanted.open = !wanted.open,
        "on" => wanted.open = true,
        "off" => wanted.open = false,
        name => match Provider::named(name) {
            Some(provider) => {
                wanted.provider = Some(provider.name().to_owned());
                wanted.open = true;
            }
            None => {
                let why = "/voice takes on, off, openai, gemini or xai";
                notices.write(Notice::error(args.agent, why));
            }
        },
    }
}

/// The provider's API key: the one `/login <provider>` saved, else the
/// environment's.
fn api_key(home: &std::path::Path, provider: Provider) -> Result<String, String> {
    let saved = home.join("auth/keys").join(format!("{}.json", provider.name()));
    if let Ok(text) = std::fs::read_to_string(&saved) {
        let key = serde_json::from_str::<Value>(&text).ok();
        let key = key.and_then(|value| Some(value.get("key")?.as_str()?.to_owned()));
        return key.ok_or_else(|| format!("{} holds no key", saved.display()));
    }
    std::env::var(provider.key_env()).map_err(|_| {
        let (name, env) = (provider.name(), provider.key_env());
        format!("no API key for {name}: /login {name}, or set {env}")
    })
}

/// Opens or closes the session as [`VoiceWanted`] says.
fn reconcile(
    mut wanted: ResMut<VoiceWanted>,
    mut live: ResMut<Live>,
    settings: Res<VoiceSettings>,
    (home, wake, shown): (Res<RigHome>, Res<Wake>, Res<ShownAgent>),
    mut notices: MessageWriter<Notice>,
) {
    let named = wanted.provider.as_deref().or(settings.provider.as_deref());
    let provider = named.and_then(Provider::named).unwrap_or(Provider::OpenAi);
    let running = live.session.as_ref().map(|(provider, _)| *provider);
    if running.is_some() && (!wanted.open || running != Some(provider)) {
        live.session = None;
        live.phase = Phase::Off;
    }
    if !wanted.open || live.session.is_some() {
        return;
    }
    let model = match provider {
        Provider::OpenAi => &settings.openai_model,
        Provider::Gemini => &settings.gemini_model,
        Provider::Xai => &settings.xai_model,
    };
    let opened = api_key(home.0.root(), provider).and_then(|key| {
        let config = Config {
            provider,
            model: model.clone().unwrap_or_else(|| provider.default_model().to_owned()),
            voice: settings.voice.clone(),
            key,
            instructions: instructions(settings.instructions.as_deref()),
            tools: tools(),
            source: settings.clip.clone().map_or(Source::Microphone, Source::Clip),
            speaker: !settings.mute,
            barge_in: settings.barge_in,
            gate: settings.gate.unwrap_or(350),
            idle_close: None,
        };
        let wake = wake.clone();
        engine::spawn(config, move || wake.wake()).map_err(|error| error.to_string())
    });
    match opened {
        Ok(handle) => {
            live.session = Some((provider, Mutex::new(handle)));
            live.phase = Phase::Connecting;
        }
        Err(why) => {
            wanted.open = false;
            notices.write(Notice::error(shown.0, format!("Voice: {why}.")));
        }
    }
}

/// Takes what the session tells: shows what was heard and said, and does
/// the model's tool calls.
fn pump(world: &mut World) {
    let events: Vec<Up> = {
        let live = world.resource::<Live>();
        let Some((_, handle)) = &live.session else {
            return;
        };
        let Ok(handle) = handle.lock() else {
            return;
        };
        handle.up.try_iter().collect()
    };
    let agent = world.resource::<ShownAgent>().0;
    for event in events {
        match event {
            Up::Connecting => world.resource_mut::<Live>().phase = Phase::Connecting,
            Up::Listening => world.resource_mut::<Live>().phase = Phase::Listening,
            Up::Heard(text) => {
                world.write_message(Notice::info(agent, format!("Voice heard: {}", text.trim())));
            }
            Up::Said(text) => {
                world.write_message(Notice::info(agent, format!("Voice: {}", text.trim())));
            }
            Up::Usage(_) => {}
            Up::Call { id, name, arguments } => {
                let arguments = serde_json::from_str::<Value>(&arguments).unwrap_or(Value::Null);
                let output = match agent {
                    Some(agent) => call(world, agent, &name, &arguments),
                    None => "No agent is shown.".to_owned(),
                };
                let live = world.resource::<Live>();
                if let Some(Ok(handle)) = live.session.as_ref().map(|(_, handle)| handle.lock()) {
                    handle.send(Down::Result { id, output });
                }
                world.resource::<Wake>().wake();
            }
            Up::Ended(ended) => {
                let mut live = world.resource_mut::<Live>();
                (live.session, live.phase) = (None, Phase::Off);
                // Asked to stop, the wish already says so: a provider change reopens.
                if let Err(why) = ended {
                    world.resource_mut::<VoiceWanted>().open = false;
                    world.write_message(Notice::error(agent, format!("Voice ended: {why}.")));
                }
            }
        }
    }
}

fn show(live: Res<Live>, wanted: Res<VoiceWanted>, mut status: ResMut<AppStatus>) {
    let provider = live.session.as_ref().map_or("", |(provider, _)| provider.name());
    let item = match live.phase {
        Phase::Off if wanted.open => ITEM.says("mic …", Tone::Yellow),
        Phase::Off => ITEM.says("", Tone::Plain),
        Phase::Connecting => ITEM.says(format!("mic … {provider}"), Tone::Yellow),
        Phase::Listening => ITEM.says(format!("● mic {provider}"), Tone::Red),
    };
    let current = status.0.iter().find(|shown| shown.name == ITEM.name);
    if current.map_or(!item.text.is_empty(), |shown| shown.text != item.text) {
        status.0.show(item);
    }
}

fn instructions(more: Option<&str>) -> String {
    let mut text = "You are the voice operator of rig, a coding agent running in a terminal. The \
        person speaking is its user: they cannot type right now, so you are their hands. Do what \
        they ask with your tools at once, without asking for confirmation, then say what happened \
        in a few words.\n\
        - A task, question or instruction for the coding agent (write, fix, explain, look into \
        something) goes to it with send_prompt, in the person's words, made complete. You never do \
        such work yourself and you never answer for the agent.\n\
        - Anything about rig itself (reload, plugins, models, sessions, compaction, settings, \
        quitting) is a slash command: run it with run_command. If you do not know the command, \
        call list_commands first. Many commands take arguments, and without them open a list.\n\
        - When a list or a question is open on screen, call look to read it, then answer with \
        press_keys (up, down, enter, esc, tab, space) or type_text.\n\
        - To dictate into the input without sending, use type_text.\n\
        - When asked what is happening or what the agent said, call look and summarize briefly.\n\
        Speak little: one short sentence. Never read code, paths or long output aloud. If you did \
        not understand, ask briefly."
        .to_owned();
    if let Some(more) = more {
        text.push('\n');
        text.push_str(more);
    }
    text
}

fn tools() -> Vec<ToolDefinition> {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        let schema = json!({"type": "object", "properties": properties, "required": required});
        Some(ToolDefinition::new(name.try_into().ok()?, description, schema))
    };
    let text = |about: &str| json!({"type": "string", "description": about});
    [
        tool(
            "run_command",
            "Run one of rig's slash commands, as if typed in its input. Returns what rig said.",
            json!({"line": text("The command line without its slash, such as `reload`, `plugins`, `model xai/grok-4`.")}),
            &["line"],
        ),
        tool("list_commands", "List every slash command rig has, each with its help.", json!({}), &[]),
        tool(
            "send_prompt",
            "Send a message to the coding agent as the user, starting or steering its work.",
            json!({"text": text("The message.")}),
            &["text"],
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
        tool(
            "look",
            "Read rig's screen: the status line, an open question or list, the input's draft and the end of the transcript.",
            json!({}),
            &[],
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Does one tool call for `agent` and answers what the model reads.
fn call(world: &mut World, agent: Entity, name: &str, arguments: &Value) -> String {
    let text = |field: &str| arguments.get(field).and_then(Value::as_str).unwrap_or_default();
    match name {
        "run_command" => {
            let line = text("line").trim().trim_start_matches('/').to_owned();
            if line.is_empty() {
                return "No command line was given.".to_owned();
            }
            let mut cursor = world.resource::<Messages<Notice>>().get_cursor_current();
            run_chosen(agent, line.clone()).apply(world);
            let notices = world.resource::<Messages<Notice>>();
            let said: Vec<String> = cursor.read(notices).map(|n| n.text.clone()).collect();
            let said = match said.is_empty() {
                true => "rig said nothing yet".to_owned(),
                false => format!("rig said: {}", clip(&said.join(" | "), 1500)),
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
            "Sent to the agent. Its answer will be on screen; look reads it.".to_owned()
        }
        "type_text" => {
            let mut keys = vec![KeyInput::Event(Event::Paste(text("text").to_owned()))];
            if arguments.get("submit").and_then(Value::as_bool) == Some(true) {
                keys.push(KeyInput::Event(Event::Key(KeyEvent::from(
                    rig_tui::crossterm::event::KeyCode::Enter,
                ))));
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
                    Ok(press) => {
                        let key = KeyEvent::new(press.code, press.modifiers);
                        keys.push(KeyInput::Event(Event::Key(key)));
                    }
                    Err(_) => unknown.push(name),
                }
            }
            let pressed = keys.len();
            world.resource_mut::<PendingInput>().0.extend(keys);
            match unknown.is_empty() {
                true => format!("Pressed {pressed} keys. Call look to see the result."),
                false => format!("Pressed {pressed} keys; unknown keys: {}.", unknown.join(", ")),
            }
        }
        "look" => look(world, agent),
        other => format!("There is no tool {other}."),
    }
}

/// `text`, its end kept, in at most `limit` characters.
fn clip(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_owned();
    }
    let tail: String = text.chars().skip(count - limit).collect();
    format!("…{tail}")
}

/// What the person would read on rig's screen, as text.
fn look(world: &mut World, agent: Entity) -> String {
    let mut out = Vec::new();
    let model = world.get::<ModelChoice>(agent).map(|choice| choice.0.clone());
    let working = world.get::<ActiveTurn>(agent).is_some();
    out.push(format!(
        "Agent: model {}, {}.",
        model.as_deref().unwrap_or("none"),
        if working { "working on a turn" } else { "idle" }
    ));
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
        let choices: Vec<&str> = ask.choices.iter().map(|choice| choice.label.as_str()).collect();
        out.push(format!(
            "A question is open: {} {}\nChoices, in order: {}.{}",
            ask.title,
            clip(&ask.body, 600),
            choices.join(" | "),
            if ask.free_text { " Text may be typed too." } else { "" }
        ));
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
            clip(&picker.body, 300),
            picker.items.len(),
            items.join(" | "),
            selection.map_or("unknown".to_owned(), |at| at.to_string()),
        ));
    }
    let mut editors = world.query_filtered::<&Editor, With<MainEditor>>();
    if let Some(editor) = editors.iter(world).next() {
        match editor.text() {
            "" => out.push("The input is empty.".to_owned()),
            draft => out.push(format!("The input holds: {}", clip(draft, 600))),
        }
    }
    let mut transcripts = world.query::<&DrawnTranscript>();
    if let Some(drawn) = transcripts.iter(world).next() {
        let lines: Vec<String> = drawn.lines().map(|line| line.text).collect();
        let from = lines.len().saturating_sub(40);
        let tail = lines.get(from..).unwrap_or_default().join("\n");
        out.push(format!("End of the transcript:\n{}", clip(&tail, 3000)));
    }
    out.join("\n\n")
}

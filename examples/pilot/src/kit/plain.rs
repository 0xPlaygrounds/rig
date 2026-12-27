//! What a test reads and says, as plain data: requests, replies, lines of a
//! conversation and questions. It reads rig-core's messages, no kernel type.

use std::fmt;

use rig_core::completion::CompletionRequest;
use rig_core::conversation::{Author, AuthorKind, is_attachment_text};
use rig_core::message::{AssistantContent, Message, UserContent};
use serde_json::Value;

/// A line of a conversation, or of what a model was sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Line {
    /// `user`, `model`, `thought`, `call`, `result`, `failed` (a result that
    /// is a failure or a refusal), `attached`, or in a conversation another
    /// writer: `agent`, `rig`, `plugin <name>`.
    pub(crate) who: String,
    /// What it says; empty for a call.
    pub(crate) text: String,
    /// For a call and its result: the tool and its arguments, such as
    /// `shell {"command":"rm a.txt"}`.
    pub(crate) call: String,
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.who.as_str() {
            "call" => write!(f, "call {}", self.call),
            "result" | "failed" => {
                write!(f, "{} of {}: {}", self.who, self.call, self.text.trim_end())
            }
            who => write!(f, "{who}: {}", self.text),
        }
    }
}

/// The lines of `messages`, each with who wrote it when that is known.
pub(super) fn lines<'a>(
    messages: impl IntoIterator<Item = (&'a Message, Option<&'a Author>)>,
) -> Vec<Line> {
    let mut lines = Vec::new();
    // The calls not answered yet: providers may use an id twice.
    let mut open = Vec::new();
    let mut add = |who: &str, text: String, call: String| {
        lines.push(Line {
            who: who.to_owned(),
            text,
            call,
        });
    };
    for (message, author) in messages {
        match message {
            Message::System { content } => add("system", content.clone(), String::new()),
            Message::Assistant(reply) => {
                for part in &reply.content {
                    match part {
                        AssistantContent::Text(text) => {
                            add("model", text.text.clone(), String::new());
                        }
                        AssistantContent::Reasoning(thought) => {
                            add("thought", thought.text.clone(), String::new());
                        }
                        AssistantContent::ToolCall(call) => {
                            let tool = &call.function;
                            let shown = format!("{} {}", tool.name.as_str(), tool.raw_arguments());
                            open.push((call.id.clone(), shown.clone()));
                            add("call", String::new(), shown);
                        }
                        _ => add("model", "(something else)".to_owned(), String::new()),
                    }
                }
            }
            Message::User { content } => {
                let who = match author.map(|author| &author.kind) {
                    Some(AuthorKind::Agent) => "agent".to_owned(),
                    Some(AuthorKind::Plugin(name)) => format!("plugin {name}"),
                    Some(AuthorKind::Rig) => "rig".to_owned(),
                    Some(AuthorKind::User) | None => "user".to_owned(),
                };
                for part in content {
                    match part {
                        UserContent::Text(text) if is_attachment_text(&text.text) => {
                            add("attached", text.text.clone(), String::new());
                        }
                        UserContent::Text(text) => add(&who, text.text.clone(), String::new()),
                        UserContent::ToolResult(result) => {
                            let of = open.iter().position(|(id, _)| *id == result.call);
                            let of = of.map(|at| open.remove(at).1).unwrap_or_default();
                            let texts = result.content.iter().map(|part| part.to_text("(image)"));
                            let who = if result.is_error { "failed" } else { "result" };
                            add(who, texts.collect(), of);
                        }
                        _ => add("attached", "(not text)".to_owned(), String::new()),
                    }
                }
            }
        }
    }
    lines
}

/// How many of `lines` say `text`, in their words or in a call.
pub(crate) fn count(lines: &[Line], text: &str) -> usize {
    let says = |line: &&Line| line.text.contains(text) || line.call.contains(text);
    lines.iter().filter(says).count()
}

/// The result of the first call whose tool and arguments hold `call`.
pub(crate) fn result_of<'a>(lines: &'a [Line], call: &str) -> Option<&'a Line> {
    let results = |line: &&Line| matches!(line.who.as_str(), "result" | "failed");
    let mut results = lines.iter().filter(results);
    results.find(|line| line.call.contains(call))
}

/// A part of a system prompt; the part before every section has no name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Section {
    pub(crate) name: String,
    pub(crate) text: String,
}

/// The parts of `prompt`, whose sections stand between `<name>` and `</name>`.
fn sections(prompt: &str) -> Vec<Section> {
    let (mut found, mut own, mut rest) = (Vec::new(), String::new(), prompt);
    while let Some((line, after)) = rest.split_once('\n') {
        let name = line.strip_prefix('<').and_then(|it| it.strip_suffix('>'));
        let whole = name.and_then(|name| Some((name, after.split_once(&format!("</{name}>"))?)));
        rest = match whole {
            Some((name, (text, after))) => {
                found.push(Section {
                    name: name.to_owned(),
                    text: text.trim().to_owned(),
                });
                after.trim_start()
            }
            None => {
                own.push_str(line);
                own.push('\n');
                after
            }
        };
    }
    own.push_str(rest);
    let text = own.trim().to_owned();
    let name = String::new();
    found.insert(0, Section { name, text });
    found.retain(|section| !section.text.is_empty());
    found
}

/// A request as a model got it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Asked {
    pub(crate) model: String,
    /// The agent it was made for; `main` is the session's first.
    pub(crate) agent: String,
    pub(crate) system: Vec<Section>,
    pub(crate) messages: Vec<Line>,
    /// The tools offered, by name.
    pub(crate) tools: Vec<String>,
}

impl Asked {
    pub(super) fn new(model: &str, agent: String, request: &CompletionRequest) -> Self {
        let messages = request.chat_history.iter().map(|it| (&**it, None));
        let (system, messages): (Vec<_>, _) =
            (lines(messages).into_iter()).partition(|line| line.who == "system");
        let system = system.iter().flat_map(|line| sections(&line.text));
        let tools = request.tools.iter().map(|tool| tool.name.as_str());
        Self {
            model: model.to_owned(),
            agent,
            system: system.collect(),
            messages,
            tools: tools.map(str::to_owned).collect(),
        }
    }

    /// Whether a message says `text`.
    pub(crate) fn has(&self, text: &str) -> bool {
        self.count(text) > 0
    }

    /// How many messages say `text`.
    pub(crate) fn count(&self, text: &str) -> usize {
        count(&self.messages, text)
    }

    /// Whether a message that says `first` stands before one that says
    /// `second`.
    pub(crate) fn before(&self, first: &str, second: &str) -> bool {
        let at = |text| {
            (self.messages.iter()).position(|line| count(std::slice::from_ref(line), text) > 0)
        };
        matches!((at(first), at(second)), (Some(first), Some(second)) if first < second)
    }

    /// What the model reads as the result of `call`.
    pub(crate) fn result_of(&self, call: &str) -> Option<&Line> {
        result_of(&self.messages, call)
    }
}

/// How a reply ends.
#[derive(Clone, Debug)]
pub(super) enum End {
    Normally,
    AtTheLimit,
    /// Normally, but the provider gives no reason.
    Unsaid,
    /// With a failure: why, its HTTP status, and whether trying again helps.
    Failed(String, u16, bool),
}

/// What a scripted model answers.
#[derive(Clone, Debug)]
pub(crate) struct Reply {
    pub(super) text: String,
    /// Each call's tool and its arguments as they came, and whether whole.
    pub(super) calls: Vec<(String, String, bool)>,
    pub(super) end: End,
    /// Tokens in and out.
    pub(super) tokens: (u64, u64),
}

impl Reply {
    pub(crate) fn says(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            calls: Vec::new(),
            end: End::Normally,
            tokens: (10, 5),
        }
    }

    /// A reply without text that calls `tool`.
    pub(crate) fn calls(tool: &str, arguments: Value) -> Self {
        Self::says("").call(tool, arguments)
    }

    /// The same reply, which calls `tool` too, after its other calls.
    pub(crate) fn call(mut self, tool: &str, arguments: Value) -> Self {
        let call = (tool.to_owned(), arguments.to_string(), true);
        self.calls.push(call);
        self
    }

    /// The same reply, cut at the output limit.
    pub(crate) fn cut(self) -> Self {
        let end = End::AtTheLimit;
        Self { end, ..self }
    }

    /// The same reply, cut at the output limit in a call of `tool`, whose
    /// arguments came as far as `json`.
    pub(crate) fn cut_in_call(mut self, tool: &str, json: &str) -> Self {
        self.calls.push((tool.to_owned(), json.to_owned(), false));
        self.cut()
    }

    /// The same reply, for whose end the provider gives no reason.
    pub(crate) fn without_reason(self) -> Self {
        let end = End::Unsaid;
        Self { end, ..self }
    }

    /// The same reply, which used so many tokens.
    pub(crate) fn tokens(self, input: u64, output: u64) -> Self {
        let tokens = (input, output);
        Self { tokens, ..self }
    }

    /// A passing failure: the agent asks again after about two seconds.
    pub(crate) fn overloaded() -> Self {
        Self::failed("overloaded", 529, true)
    }

    /// A failure that asking again does not help.
    pub(crate) fn refused(why: &str) -> Self {
        Self::failed(why, 400, false)
    }

    /// The refusal of a request that does not fit the model's window.
    pub(crate) fn too_long() -> Self {
        Self::failed("prompt is too long", 413, false)
    }

    fn failed(why: &str, status: u16, again: bool) -> Self {
        let end = End::Failed(why.to_owned(), status, again);
        Self {
            end,
            ..Self::says("")
        }
    }
}

/// A question, or a list to choose from, as the user sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Question {
    /// The agent it is about; empty for the app's own.
    pub(crate) agent: String,
    pub(crate) title: String,
    pub(crate) body: String,
    /// What can be chosen.
    pub(crate) choices: Vec<Choice>,
    /// Whether a typed text answers it.
    pub(crate) takes_text: bool,
    /// Whether several choices can be ticked.
    pub(crate) several: bool,
}

/// One line of a [`Question`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    pub(crate) text: String,
    /// More about it, which the user can open.
    pub(crate) more: String,
    pub(crate) ticked: bool,
}

impl Question {
    /// Whether its title, body or a choice says `text`.
    pub(crate) fn says(&self, text: &str) -> bool {
        self.to_string().contains(text)
    }
}

impl fmt::Display for Question {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.title)?;
        if !self.body.is_empty() {
            write!(f, "\n    {}", self.body.replace('\n', "\n    "))?;
        }
        for Choice { text, more, ticked } in &self.choices {
            let mark = match (self.several, ticked) {
                (false, _) => "-",
                (true, true) => "[x]",
                (true, false) => "[ ]",
            };
            write!(f, "\n    {mark} {text}")?;
            if !more.is_empty() {
                write!(f, " ({more})")?;
            }
        }
        Ok(())
    }
}

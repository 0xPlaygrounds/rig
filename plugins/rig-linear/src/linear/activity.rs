//! What the agent's effect records become on Linear: agent activities, cut
//! to size and redacted, and the pull request link a `gh pr create`
//! command printed.

use crate::linear::{OutcomeKind, SessionLink};
use rig_core::completion::CompletionResponse;
use rig_core::effect::Answered;
use rig_core::error::ErrorReport;
use rig_core::message::AssistantContent;
use rig_core::redact::REDACTED;
use rig_core::tool::{ExitStatus, ToolResultContext};
use serde_json::{Value, json};

#[cfg(test)]
mod tests;

/// The most characters of a note.
const NOTE_MOST: usize = 2000;

/// The most characters of an action's parameter, and of the output a
/// failed action keeps.
const ACTION_MOST: usize = 300;

/// One agent activity sent to Linear. Only heartbeats (`Activity::Passing`) are
/// ephemeral.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Activity {
    /// A thought that stays.
    Note(String),
    /// A thought the next activity replaces, such as a heartbeat.
    Passing(String),
    /// A question to the people watching, with the answers offered to pick
    /// from, if any.
    Elicitation {
        /// The question.
        body: String,
        /// The answers offered; none for a free answer.
        options: Vec<String>,
    },
    /// The run's result.
    Response(String),
    /// Why the run failed.
    Error(String),
    /// A tool call, which stays in the session trace.
    Action {
        /// A short verb, such as `Ran`.
        action: String,
        /// What it acted on, such as the command.
        parameter: String,
        /// How it failed, when it did.
        result: Option<String>,
    },
}

impl Activity {
    /// Whether the next activity replaces this one.
    pub(crate) fn ephemeral(&self) -> bool {
        matches!(self, Self::Passing(_))
    }

    /// The JSON Linear takes.
    pub(crate) fn json(&self) -> Value {
        match self {
            Self::Note(body) | Self::Passing(body) => json!({ "type": "thought", "body": body }),
            Self::Elicitation { body, .. } => json!({ "type": "elicitation", "body": body }),
            Self::Response(body) => json!({ "type": "response", "body": body }),
            Self::Error(body) => json!({ "type": "error", "body": body }),
            Self::Action {
                action,
                parameter,
                result,
            } => {
                let mut json =
                    json!({ "type": "action", "action": action, "parameter": parameter });
                if let (Some(result), Some(fields)) = (result, json.as_object_mut()) {
                    fields.insert("result".to_owned(), json!(result));
                }
                json
            }
        }
    }

    /// The `signalMetadata` of a question that offers answers, which goes
    /// with the `select` signal: each option as its label and value.
    pub(crate) fn select(&self) -> Option<Value> {
        match self {
            Self::Elicitation { options, .. } if !options.is_empty() => {
                let options: Vec<Value> = options
                    .iter()
                    .map(|option| json!({ "label": option, "value": option }))
                    .collect();
                Some(json!({ "options": options }))
            }
            _ => None,
        }
    }

    /// The run outcome this activity reports, if it ends the session on Linear.
    pub(crate) fn outcome(&self) -> Option<OutcomeKind> {
        match self {
            Self::Response(_) => Some(OutcomeKind::Done),
            Self::Error(_) => Some(OutcomeKind::GaveUp),
            Self::Elicitation { .. } => Some(OutcomeKind::NeedsInput),
            Self::Note(_) | Self::Passing(_) | Self::Action { .. } => None,
        }
    }
}

/// Scrubs the plugin's own credentials, such as the Linear token, as well as
/// known secret patterns, from what is sent to Linear.
#[derive(Clone, Debug, Default)]
pub(crate) struct Redactor {
    secrets: Vec<String>,
}

impl Redactor {
    /// Scrubs these values longest-first; empty and duplicate values are left out.
    pub(crate) fn new(secrets: impl IntoIterator<Item = String>) -> Self {
        let mut secrets: Vec<String> = secrets
            .into_iter()
            .filter(|secret| !secret.is_empty())
            .collect();
        Self::sort_secrets(&mut secrets);
        Self { secrets }
    }

    /// Scrubs `secret` too.
    pub(crate) fn add(&mut self, secret: String) {
        if !secret.is_empty() && !self.secrets.contains(&secret) {
            self.secrets.push(secret);
            Self::sort_secrets(&mut self.secrets);
        }
    }

    fn sort_secrets(secrets: &mut Vec<String>) {
        secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        secrets.dedup();
    }

    /// `text` scrubbed of known literal credentials and secret patterns.
    pub(crate) fn text(&self, text: &str) -> String {
        let mut text = text.to_owned();
        self.scrub(&mut text);
        text
    }

    pub(crate) fn scrub(&self, text: &mut String) {
        for secret in &self.secrets {
            if text.contains(secret.as_str()) {
                *text = text.replace(secret.as_str(), REDACTED);
            }
        }
        if let std::borrow::Cow::Owned(clean) = rig_core::redact::text(text) {
            *text = clean;
        }
    }

    /// Every string in `value` redacted.
    pub(crate) fn json(&self, value: &mut Value) {
        match value {
            Value::String(text) => self.scrub(text),
            Value::Array(items) => items.iter_mut().for_each(|item| self.json(item)),
            Value::Object(fields) => fields.values_mut().for_each(|field| self.json(field)),
            _ => {}
        }
    }

    /// Every string of `activity` redacted.
    pub(crate) fn activity(&self, mut activity: Activity) -> Activity {
        match &mut activity {
            Activity::Note(body)
            | Activity::Passing(body)
            | Activity::Response(body)
            | Activity::Error(body) => self.scrub(body),
            Activity::Elicitation { body, options } => {
                self.scrub(body);
                options.iter_mut().for_each(|s| self.scrub(s));
            }
            Activity::Action {
                action,
                parameter,
                result,
            } => {
                self.scrub(action);
                self.scrub(parameter);
                if let Some(result) = result {
                    self.scrub(result);
                }
            }
        }
        activity
    }
}

/// `text` cut to `most` characters, ending with `…` when cut.
pub(crate) fn head(text: &str, most: usize) -> String {
    let text = text.trim();
    match text.char_indices().nth(most) {
        Some((at, _)) => format!("{}…", text.get(..at).unwrap_or_default().trim_end()),
        None => text.to_owned(),
    }
}

/// The last `most` characters of `text`, starting with `…` when cut.
pub(crate) fn tail(text: &str, most: usize) -> String {
    let text = text.trim();
    match text.char_indices().nth_back(most) {
        None => text.to_owned(),
        Some(_) if most == 0 => String::new(),
        Some((at, ch)) => {
            let end = text.get(at + ch.len_utf8()..).unwrap_or_default();
            format!("…{}", end.trim_start())
        }
    }
}

/// The reasoning shown and the reply text, each as a lasting note scrubbed
/// before it is cut short. The caller also keeps the text for the fallback.
pub(crate) fn notes(
    response: &CompletionResponse,
    text: &str,
    redactor: &Redactor,
) -> impl Iterator<Item = Activity> {
    let reasoning = response
        .choice
        .iter()
        .filter_map(|part| match part {
            AssistantContent::Reasoning(part) if !part.redacted => Some(part.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let note = |text: &str| {
        let text = text.trim();
        (!text.is_empty()).then(|| Activity::Note(head(&redactor.text(text), NOTE_MOST)))
    };
    [note(&reasoning), note(text)].into_iter().flatten()
}

/// A settled call. Link detection, plan advancement and activity rendering
/// share the same parsed arguments and reviewed answer.
pub(crate) struct Call<'a> {
    name: &'a str,
    raw: &'a str,
    args: Value,
    outcome: &'a Result<Answered, ErrorReport>,
    published: Option<&'a ToolResultContext>,
}

impl<'a> Call<'a> {
    pub(crate) fn new(
        name: &'a str,
        raw: &'a str,
        outcome: &'a Result<Answered, ErrorReport>,
        published: Option<&'a ToolResultContext>,
    ) -> Self {
        Self {
            name,
            raw,
            args: serde_json::from_str(raw).unwrap_or(Value::Null),
            outcome,
            published,
        }
    }

    pub(crate) fn arg(&self, field: &str) -> Option<&str> {
        self.args.get(field).and_then(Value::as_str)
    }

    /// The output it answered with, as text: its error's or refusal's
    /// message when it has no output.
    pub(crate) fn output(&self) -> &str {
        match self.outcome {
            Ok(Answered::ToolResult { result }) => match result.output().as_text() {
                Some(text) if !text.is_empty() => text,
                _ => (result.error().or(result.refusal()))
                    .map(|error| error.message())
                    .unwrap_or_default(),
            },
            Ok(_) => "",
            Err(report) => &report.message,
        }
    }

    /// Whether it ran to the end and, for a shell command, exited with 0.
    pub(crate) fn succeeded(&self) -> bool {
        self.why().is_none()
    }

    /// How it failed, if it did: its exit status or error kind, then the
    /// end of its output, scrubbed before it is cut short.
    fn failure(&self, redactor: &Redactor) -> Option<String> {
        let why = self.why()?;
        let output = tail(&redactor.text(self.output()), ACTION_MOST);
        Some(match output.is_empty() {
            true => why,
            false => format!("{why}\n{output}"),
        })
    }

    /// Its exit status or error kind, if it failed.
    fn why(&self) -> Option<String> {
        let status = self
            .published
            .and_then(|published| published.get::<ExitStatus>().ok().flatten());
        let why = match (self.outcome, status) {
            (Err(_), _) => "failed".to_owned(),
            (Ok(Answered::ToolResult { result }), _) if result.is_refused() => "refused".to_owned(),
            (Ok(Answered::ToolResult { result }), _) if result.is_error() => result
                .error()
                .map_or("failed", |error| error.kind().as_str())
                .to_owned(),
            (_, Some(ExitStatus::Exited(0)) | None) => return None,
            (_, Some(ExitStatus::Exited(code))) => format!("exit code {code}"),
            (_, Some(ExitStatus::Signaled)) => "killed by a signal".to_owned(),
            (_, Some(ExitStatus::TimedOut)) => "timed out".to_owned(),
            (_, Some(ExitStatus::Killed)) => "stopped".to_owned(),
        };
        Some(why)
    }

    /// The action it becomes: a verb by tool, what it acted on (scrubbed
    /// before it is cut short), and how it failed, if it did.
    pub(crate) fn activity(&self, redactor: &Redactor) -> Activity {
        let arg = |field| self.arg(field).unwrap_or_default().to_owned();
        let (mut action, mut parameter) = match self.name {
            "shell" => ("Ran".to_owned(), arg("command")),
            "read" => ("Read".to_owned(), arg("path")),
            "write" | "edit" => ("Edited".to_owned(), arg("path")),
            "search" => {
                let pattern = arg("pattern");
                let parameter = match self.arg("path") {
                    Some(path) => format!("{pattern} in {path}"),
                    None => pattern,
                };
                ("Searched".to_owned(), parameter)
            }
            "task" => ("Delegated".to_owned(), self.compact()),
            name => match name.split_once("__") {
                Some((_, tool)) => (format!("Called {tool}"), self.compact()),
                None => (name.to_owned(), self.compact()),
            },
        };
        redactor.scrub(&mut action);
        redactor.scrub(&mut parameter);
        Activity::Action {
            action,
            parameter: head(&parameter, ACTION_MOST),
            result: self.failure(redactor),
        }
    }

    /// The arguments on one line.
    fn compact(&self) -> String {
        match &self.args {
            Value::Null => self.raw.trim().to_owned(),
            Value::Object(fields) if fields.is_empty() => String::new(),
            args => args.to_string(),
        }
    }
}

/// The pull request `output` names, when `command` created one with `gh pr
/// create`: the last `https://github.com/<owner>/<repo>/pull/<n>` in it.
pub(crate) fn pull_request(command: &str, output: &str) -> Option<SessionLink> {
    if !command.contains("gh pr create") {
        return None;
    }
    const PREFIX: &str = "https://github.com/";
    output
        .match_indices(PREFIX)
        .filter_map(|(at, _)| {
            let rest = output.get(at + PREFIX.len()..)?;
            let mut parts = rest.splitn(4, '/');
            let owner = parts.next().filter(|part| is_name(part))?;
            let repo = parts.next().filter(|part| is_name(part))?;
            (parts.next()? == "pull").then_some(())?;
            let number: String = parts
                .next()?
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            (!number.is_empty()).then_some(())?;
            let url = format!("{PREFIX}{owner}/{repo}/pull/{number}");
            Some(SessionLink::new(format!("Pull request #{number}"), url))
        })
        .last()
}

/// Whether one of the `gh pr create`s in `command` opens a pull request that
/// is not a draft.
pub(crate) fn opens_ready_pull_request(command: &str) -> bool {
    shell_words(command).iter().any(|words| {
        words
            .windows(3)
            .position(|window| window == ["gh", "pr", "create"])
            .is_some_and(|at| !drafts(words.get(at + 3..).unwrap_or_default()))
    })
}

/// `gh pr create` options that take a value.
const VALUED_OPTIONS: &[&str] = &[
    "assignee",
    "base",
    "body",
    "body-file",
    "head",
    "label",
    "milestone",
    "project",
    "recover",
    "repo",
    "reviewer",
    "template",
    "title",
];

/// Short forms of [`VALUED_OPTIONS`].
const VALUED_SHORTS: &str = "aBbFHlmpRrTt";

/// Whether `gh pr create` with `args` opens a draft (`--draft`, `-d`, or the
/// last of them that says `true`), skipping what other options take.
fn drafts(args: &[String]) -> bool {
    let mut draft = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--" {
            break;
        }
        if let Some(long) = arg.strip_prefix("--") {
            match long.split_once('=') {
                Some(("draft", value)) => draft = is_true(value),
                Some(_) => {}
                None if long == "draft" => draft = true,
                None if VALUED_OPTIONS.contains(&long) => {
                    args.next();
                }
                None => {}
            }
        } else if let Some(shorts) = arg.strip_prefix('-') {
            for (at, short) in shorts.char_indices() {
                let rest = shorts.get(at + short.len_utf8()..).unwrap_or_default();
                if short == 'd' {
                    draft = rest.strip_prefix('=').is_none_or(is_true);
                    if rest.starts_with('=') {
                        break;
                    }
                } else if VALUED_SHORTS.contains(short) {
                    if rest.is_empty() {
                        args.next();
                    }
                    break;
                }
            }
        }
    }
    draft
}

/// Whether a boolean option's `value` reads as `true` to `gh`.
fn is_true(value: &str) -> bool {
    matches!(value, "1" | "t" | "T" | "true" | "TRUE" | "True")
}

/// The words of each command `line` runs, unquoted, split at `;`, `&`, `|`
/// and line breaks.
fn shell_words(line: &str) -> Vec<Vec<String>> {
    let mut commands = vec![Vec::new()];
    let mut word: Option<String> = None;
    let mut quote = None;
    let mut escaped = false;
    for c in line.chars() {
        if escaped {
            escaped = false;
            if c != '\n' {
                word.get_or_insert_default().push(c);
            }
            continue;
        }
        match (quote, c) {
            (Some('\''), '\'') | (Some('"'), '"') => quote = None,
            (Some('"') | None, '\\') => escaped = true,
            (Some(_), c) => word.get_or_insert_default().push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            (None, ';' | '&' | '|' | '\n') => {
                end_word(&mut commands, &mut word);
                commands.push(Vec::new());
            }
            (None, c) if c.is_whitespace() => end_word(&mut commands, &mut word),
            (None, c) => word.get_or_insert_default().push(c),
        }
    }
    end_word(&mut commands, &mut word);
    commands
}

/// Adds the word read so far, if any, to the last command.
fn end_word(commands: &mut [Vec<String>], word: &mut Option<String>) {
    if let (Some(command), Some(word)) = (commands.last_mut(), word.take()) {
        command.push(word);
    }
}

/// Whether `part` reads as a GitHub owner or repository name.
fn is_name(part: &str) -> bool {
    !part.is_empty()
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

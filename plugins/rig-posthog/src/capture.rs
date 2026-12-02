//! Values found in the session, without the model's help, that tag every event from then on:
//! each `[[posthog.captures]]` names a property and a pattern to find it in the user's prompts or
//! in the output of some tools. The first match of each is kept with the session.

use std::collections::BTreeMap;

use rig_core::conversation::AuthorKind;
use rig_core::effect::{Answered, EffectKind, EffectRecord};
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};

/// A `[[posthog.captures]]` entry of `settings.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capture {
    /// The event property the value goes in.
    pub property: String,
    /// Where the value is looked for.
    pub from: Source,
    /// The tools whose output is read, as globs such as `posthog-*__exec`; every tool when empty.
    /// Only for `from = "output"`.
    #[serde(default)]
    pub tools: Vec<ToolGlob>,
    /// What the value is: the pattern's first group, or its whole match when it has no group.
    pub pattern: Pattern,
}

/// Where a [`Capture`] looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The messages a user wrote; not a subagent's task, which its parent wrote.
    Prompt,
    /// The text output of a tool call that settled.
    Output,
}

/// A regular expression read from `settings.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "String")]
pub struct Pattern(regex::Regex);

impl TryFrom<String> for Pattern {
    type Error = regex::Error;

    fn try_from(pattern: String) -> Result<Self, Self::Error> {
        regex::Regex::new(&pattern).map(Self)
    }
}

/// A tool name glob read from `settings.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "String")]
pub struct ToolGlob(glob::Pattern);

impl TryFrom<String> for ToolGlob {
    type Error = glob::PatternError;

    fn try_from(pattern: String) -> Result<Self, Self::Error> {
        glob::Pattern::new(&pattern).map(Self)
    }
}

impl Capture {
    /// The value `text` holds, if any.
    fn find(&self, text: &str) -> Option<String> {
        let found = self.pattern.0.captures(text)?;
        let value = found.get(1).or_else(|| found.get(0))?.as_str();
        (!value.is_empty()).then(|| value.to_owned())
    }

    /// Whether the output of `tool` is read.
    fn reads(&self, tool: &str) -> bool {
        self.tools.is_empty() || self.tools.iter().any(|glob| glob.0.matches(tool))
    }
}

/// The values found so far, by property. Kept with the session, so a `/reload` or `/resume` goes
/// on tagging its events.
#[derive(Resource, Reflect, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
#[reflect(opaque, Resource, Saved, Default, Clone, Serialize, Deserialize)]
pub struct Captured(pub BTreeMap<String, String>);

impl Captured {
    /// Fills in what `record` reveals of the properties `captures` name and not yet found.
    pub fn learn(&mut self, record: &EffectRecord, captures: &[Capture]) {
        let (source, tool, text) = match &record.kind {
            EffectKind::ToolCall { name, .. } => match output(record) {
                Some(text) => (Source::Output, Some(name.as_str()), text),
                None => return,
            },
            kind => match MessageRecord::read(kind) {
                Some(message) if message.author.kind == AuthorKind::User => {
                    (Source::Prompt, None, message.text)
                }
                _ => return,
            },
        };
        for capture in captures {
            if capture.from != source
                || self.0.contains_key(&capture.property)
                || tool.is_some_and(|tool| !capture.reads(tool))
            {
                continue;
            }
            if let Some(value) = capture.find(&text) {
                self.0.insert(capture.property.clone(), value);
            }
        }
    }
}

/// The text a tool call answered, as the model saw it.
fn output(record: &EffectRecord) -> Option<String> {
    let answered = record.reviewed.as_ref().unwrap_or(&record.outcome).as_ref();
    match answered {
        Ok(Answered::ToolResult { result }) => result.output().as_text().map(str::to_owned),
        _ => None,
    }
}

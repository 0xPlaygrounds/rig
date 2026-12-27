//! Whether a model request is the recorded one, and what differs.

use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{CompletionRequest, Message};
use rig_harness::rig_core::effect::{EffectKind, EffectRecord};
use serde_json::Value;
use similar::{ChangeTag, TextDiff};

/// The most lines shown of a difference.
const LINES: usize = 20;

/// What differs between the recorded request and `request` as it would be
/// sent; `None` when nothing does.
pub(super) fn differences(
    record: &EffectRecord,
    request: &ModelRequest,
    adapted: Option<&Adapted>,
) -> Option<String> {
    let EffectKind::Completion { request: old, .. } = &record.kind else {
        return Some("The record holds no request.".to_owned());
    };
    let Some(adapted) = adapted else {
        return Some("No model is connected.".to_owned());
    };
    let mut differences = Vec::new();
    let model = adapted.0.handler.0.key();
    if *model != record.key {
        differences.push(format!("Its model: {model} for {}", record.key));
    }
    let parts = parts(old).into_iter().zip(parts(&adapted.sent(request)));
    for ((name, old), (_, new)) in parts {
        if old != new {
            let diff = TextDiff::from_lines(&old, &new);
            let changed = diff.iter_all_changes().filter_map(|line| {
                let sign = match line.tag() {
                    ChangeTag::Equal => return None,
                    ChangeTag::Delete => '-',
                    ChangeTag::Insert => '+',
                };
                Some(format!("\n{sign} {}", line.value().trim_end()))
            });
            let changed: String = changed.take(LINES).collect();
            differences.push(format!("Its {name}:{changed}"));
        }
    }
    (!differences.is_empty()).then(|| differences.join("\n"))
}

/// The parts of a request, each as text.
fn parts(request: &CompletionRequest) -> [(&'static str, String); 4] {
    let mut system = String::new();
    let mut messages = String::new();
    for message in &request.chat_history {
        match &**message {
            Message::System { content } => system += content,
            message => messages += &text(message),
        }
    }
    let mut settings = request.clone();
    settings.chat_history.clear();
    settings.tools.clear();
    // The agent's id, which each session has its own of.
    settings.options.cache_key = None;
    [
        ("system prompt", system),
        ("messages", messages),
        ("tools", text(&request.tools)),
        ("settings", text(&settings)),
    ]
}

fn text(value: &impl serde::Serialize) -> String {
    let value = serde_json::to_value(value).unwrap_or(Value::Null);
    format!("{value:#}\n")
}

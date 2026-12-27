//! Context inspector: `/why` shows the agent's last model request as it was
//! sent, with who added each section of its system prompt and what plugins
//! changed for that request alone. `/why full` writes it whole to a file, and
//! `/context --last` is another name for it.

use std::sync::Arc;
use std::{fmt, fs, io};

use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{CompletionRequest, Message, Section, ToolDefinition};
use rig_harness::rig_memory::request_estimate;

/// On a model call: its request before any plugin edited it.
#[derive(Component)]
struct Unedited(ModelRequest);

/// On a model call about to start: what the request it sends does not say.
#[derive(Component, Clone)]
struct Edits {
    /// Each section of the system prompt, with who added it.
    sections: Vec<String>,
    /// What plugins changed for this request.
    changes: Vec<String>,
}

/// On an agent: the last request it sent.
#[derive(Component)]
struct LastRequest {
    model: String,
    request: Arc<CompletionRequest>,
    edits: Edits,
    sent_ms: u64,
}

/// Shows what the agent's last model request held.
#[derive(Default)]
pub struct ContextInspectorPlugin;

impl Plugin for ContextInspectorPlugin {
    fn build(&self, app: &mut App) {
        app.add_command("why", "Show the last model request [full]", why)
            .add_systems(
                AgentPass,
                (
                    keep_unedited
                        .in_set(Stage::Prepare)
                        .before(PrepareSystems::Input),
                    other_name.in_set(Stage::Gate).before(CommandSystems),
                    // Once every plugin had its say, in the pass that sends it.
                    compare.after(GateSystems::Fallback).before(Stage::Start),
                ),
            )
            .add_observer(sent);
    }
}

fn keep_unedited(
    calls: Query<(Entity, &ModelRequest), (With<TurnCall>, Added<Admitted>)>,
    mut commands: Commands,
) {
    for (call, request) in &calls {
        commands.entity(call).insert(Unedited(request.clone()));
    }
}

/// Notes what the plugins made of each request about to be sent. Start joins
/// the parts of its prompt, so this is the last time they are apart.
fn compare(
    calls: Query<(Entity, &ModelRequest, &Unedited, &ForAgent), (ReadyToStart, With<TurnCall>)>,
    added: Query<(&PromptSection, Option<&SectionOf>, Option<&ProvidedBy>)>,
    names: Query<&Name>,
    mut commands: Commands,
) {
    for (call, now, Unedited(before), &ForAgent(agent)) in &calls {
        let added_by = |section: &Section| {
            let of_agent = added.iter().filter(|(it, of, _)| {
                it.tag == section.tag && of.is_none_or(|&SectionOf(of)| of == agent)
            });
            // Two plugins may use one tag.
            let entity = of_agent.max_by_key(|(it, ..)| it.text == section.text);
            match entity {
                None => "added for this request",
                Some((.., by)) => by
                    .and_then(|&ProvidedBy(by)| names.get(by).ok())
                    .map_or("by no known plugin", Name::as_str),
            }
        };
        let sections = sections(now)
            .map(|section| format!("{} ({})", section.tag, added_by(section)))
            .collect();
        let changes = [
            differences(prompt(before), prompt(now)),
            differences(tools(before), tools(now)),
            differences(messages(before), messages(now)),
        ];
        let changes = changes.concat();
        commands.entity(call).insert(Edits { sections, changes });
    }
}

/// The sections of a request that are sent: a blank one is left out.
fn sections(request: &ModelRequest) -> impl Iterator<Item = &Section> {
    let sections = request.prompt.iter().flat_map(|prompt| &prompt.sections);
    sections.filter(|section| !section.text.trim().is_empty())
}

fn prompt(request: &ModelRequest) -> Vec<(String, &str)> {
    let role = request.prompt.iter().map(|prompt| prompt.role.trim());
    let role = role.filter(|role| !role.is_empty());
    let role = role.map(|role| ("the agent's own instructions".to_owned(), role));
    let sections = sections(request).map(|it| (format!("section {}", it.tag), it.text.as_str()));
    role.chain(sections).collect()
}

fn tools(request: &ModelRequest) -> Vec<(String, &Arc<ToolDefinition>)> {
    let tools = request.request.tools.iter();
    let named = tools.map(|tool| (format!("tool {}", tool.name.as_str()), tool));
    named.collect()
}

fn messages(request: &ModelRequest) -> Vec<(String, &Message)> {
    let entries = request.history.iter().flat_map(|it| it.entries());
    let named = entries.map(|entry| (format!("message {}", entry.id), entry.message));
    named.collect()
}

/// Which of the named things in `now` are new or changed, and which of those
/// `before` are gone.
fn differences<T: PartialEq>(
    mut before: Vec<(String, T)>,
    mut now: Vec<(String, T)>,
) -> Vec<String> {
    now.retain(|thing| {
        let same = before.iter().position(|it| it == thing);
        same.map(|at| before.remove(at)).is_none()
    });
    let mut differences = Vec::new();
    for (name, _) in now {
        let had = before.iter().position(|(it, _)| *it == name);
        let how = match had.map(|at| before.remove(at)) {
            Some(_) => "changed",
            None => "added",
        };
        differences.push(format!("{name} {how}"));
    }
    let gone = before.into_iter().map(|(name, _)| name);
    differences.extend(gone.map(|name| format!("{name} left out")));
    differences
}

/// A request that started is the last one its agent sent, whatever becomes
/// of it.
fn sent(
    started: On<Add<Started>>,
    calls: Query<(&ModelRequest, &SentTo, &Edits, &ForAgent), With<TurnCall>>,
    mut commands: Commands,
) {
    if let Ok((model, SentTo(connection), edits, &ForAgent(agent))) = calls.get(started.entity) {
        commands.entity(agent).insert(LastRequest {
            model: connection.spec.reference(),
            request: model.request.clone(),
            edits: edits.clone(),
            sent_ms: now_ms(),
        });
    }
}

/// Runs the user's `/context --last` as `/why`, before any `/context` sees it.
fn other_name(
    mut typed: Query<(&Incoming, &ForAgent, &mut Decision), (ReadyToStart, IncomingMessages)>,
    mut commands: Commands,
) {
    for (message, &ForAgent(agent), mut decision) in &mut typed {
        let mut words = message.command().unwrap_or_default().split_whitespace();
        if (words.next(), words.next()) == (Some("context"), Some("--last"))
            && decision.decide(
                Decider::plugin("context-inspector"),
                Outcome::custom("command"),
            )
        {
            let rest = words.collect::<Vec<_>>().join(" ");
            commands.trigger(RunCommand::new(agent, format!("why {rest}")));
        }
    }
}

fn why(
    In(CommandArgs { agent, args, .. }): In<CommandArgs>,
    last: Query<&LastRequest>,
    scratch: Res<Scratch>,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(last) = last.get(agent) else {
        notices.write(Notice::info(agent, "No model request was sent yet."));
        return;
    };
    notices.write(match args.as_str() {
        "" => Notice::info(agent, last.to_string()),
        "full" => match last.write(&scratch) {
            Ok(file) => Notice::info(agent, format!("The whole request is in {file}")),
            Err(why) => Notice::error(agent, format!("The request was not written: {why}.")),
        },
        _ => Notice::error(agent, "/why takes nothing, or `full`."),
    });
}

impl LastRequest {
    /// Writes the request to a file of the session; its path.
    fn write(&self, scratch: &Scratch) -> io::Result<String> {
        let Some(dir) = &scratch.0 else {
            return Err(io::Error::other("this session keeps no files"));
        };
        let dir = dir.join("requests");
        fs::create_dir_all(&dir)?;
        let file = dir.join(format!("{}.json", self.sent_ms));
        fs::write(&file, serde_json::to_vec_pretty(&*self.request)?)?;
        Ok(file.display().to_string())
    }
}

impl fmt::Display for LastRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (mut users, mut models, mut results) = (0, 0, 0);
        for message in &self.request.chat_history {
            let is_result = |it: &UserContent| matches!(it, UserContent::ToolResult(_));
            match &**message {
                Message::System { .. } => {}
                Message::Assistant(_) => models += 1,
                Message::User { content } if content.iter().all(is_result) => results += 1,
                Message::User { .. } => users += 1,
            }
        }
        let tools = self.request.tools.iter().map(|tool| tool.name.as_str());
        let tools = tools.collect::<Vec<_>>().join(", ");
        let tokens = request_estimate(&self.request);
        let Edits { sections, changes } = &self.edits;
        writeln!(f, "Last request: to {}, about {tokens} tokens", self.model)?;
        writeln!(f, "Sections: {}", sections.join(", "))?;
        writeln!(f, "Tools: {tools}")?;
        writeln!(
            f,
            "Messages: {users} user, {models} model, {results} tool results"
        )?;
        write!(f, "Changed by plugins: {}", changes.join(", "))
    }
}

#[cfg(test)]
mod tests;

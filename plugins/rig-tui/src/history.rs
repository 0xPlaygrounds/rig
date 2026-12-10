//! The prompt history.

use std::collections::HashSet;
use std::sync::Arc;

use bevy_ecs::prelude::*;
use bevy_log::warn;
use rig_ecs::agent::{Agent, Conversation};
use rig_harness::prelude::{Files, PluginData, ShownAgent};
use rig_tools::attach::typed_prompts;

use super::editor::Editor;
use super::jsonl::{self, FailedAppend, Kept};

/// The file of the history in its [`PromptHistory::file`].
const HISTORY_FILE: &str = "tui/history.jsonl";

/// The prompts Up and Down browse, oldest first, each text once, kept
/// across sessions in the project's [`PluginData`] as `tui/history.jsonl`
/// (`file: None` saves nothing). Prompts are kept as typed, slash commands
/// included.
///
/// The view loads it in `PreStartup`, puts each prompt [`Sent`] and the
/// text an [`Editor`] dropped unsent, in the order they happened, as the
/// newest in [`HistorySystems::Record`], and in [`HistorySystems::Save`]
/// adds to the file those recorded since that are still in `entries`;
/// every distinct prompt is kept. A plugin filters `entries` between
/// the two, such as to keep secrets out. After another agent is shown,
/// [`HistorySystems::Seed`] [seeds](Self::seed) its conversation's typed
/// prompts as the newest before the next key; a filter that should also
/// keep them from Up runs after it too.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::{HistorySystems, InputSystems, PromptHistory, TuiKeys};
///
/// /// Prompts that look like they hold a key are never kept.
/// fn scrub(mut history: ResMut<PromptHistory>) {
///     history.entries.retain(|prompt| !prompt.contains("sk-"));
/// }
///
/// fn build(app: &mut App) {
///     app.add_systems(Update, scrub.after(HistorySystems::Record).before(HistorySystems::Save))
///         .add_systems(
///             TuiKeys,
///             scrub.after(HistorySystems::Seed).before(InputSystems::Dispatch),
///         );
/// }
/// ```
#[derive(Resource, Default)]
pub struct PromptHistory {
    /// The prompts, oldest first.
    pub entries: Vec<String>,
    /// The files prompts are saved in, as `tui/history.jsonl`, one JSON
    /// string per line.
    pub file: Option<Arc<dyn Files>>,
    /// The prompts recorded since the last save.
    unsaved: Vec<String>,
    /// Exact byte range left behind when the last append failed, so a
    /// retry reconciles only what this session wrote.
    failed: Option<FailedAppend>,
}

impl PromptHistory {
    /// The distinct prompts kept in `files`, each where it was last typed,
    /// which new ones are saved to. Saving only appends, so the file is
    /// rewritten with them once it holds more than twice as many prompts.
    pub fn load(files: Arc<dyn Files>) -> Self {
        let file = Kept(files.clone(), HISTORY_FILE);
        let text = files.read_file(HISTORY_FILE).unwrap_or_default();
        let text = String::from_utf8_lossy(&text);
        let mut entries: Vec<String> = (text.lines())
            .filter_map(|line| serde_json::from_str::<String>(line).ok())
            .collect();
        let saved_len = entries.len();
        dedup_last(&mut entries);
        // Only repeats make it rewrite the file; lines it cannot read go then.
        if saved_len > 2 * entries.len()
            && let Err(failure) = jsonl::write(&file, &entries)
        {
            warn!("could not trim {file}: {failure}");
        }
        Self {
            entries,
            file: Some(files),
            unsaved: Vec::new(),
            failed: None,
        }
    }

    /// Rewrites each prompt, those still to be saved too, that `rewrite`
    /// returns a new text for, such as one with its secrets redacted: a
    /// filter between [`HistorySystems::Record`] and [`HistorySystems::Save`]
    /// that changes prompts instead of leaving them out. Any prompts that
    /// become equal after rewriting are deduplicated by their last
    /// occurrence.
    pub fn rewrite(&mut self, rewrite: impl Fn(&str) -> Option<String>) {
        for prompt in self.entries.iter_mut().chain(&mut self.unsaved) {
            if let Some(rewritten) = rewrite(prompt) {
                *prompt = rewritten;
            }
        }
        dedup_last(&mut self.entries);
        dedup_last(&mut self.unsaved);
    }

    /// Puts `prompts`, in order, as the newest, moving any already there,
    /// without saving them: the prompts of a conversation shown, which
    /// the file has already.
    pub fn seed(&mut self, prompts: impl IntoIterator<Item = String>) {
        for prompt in prompts {
            self.newest(prompt);
        }
    }

    /// Puts `prompt` as the newest, moving it if it is already there.
    fn newest(&mut self, prompt: String) {
        self.entries.retain(|entry| *entry != prompt);
        self.entries.push(prompt);
    }
}

/// Keeps only the last occurrence of each distinct prompt, preserving order.
fn dedup_last(entries: &mut Vec<String>) {
    let keep: Vec<bool> = {
        let mut seen = HashSet::with_capacity(entries.len());
        entries
            .iter()
            .rev()
            .map(|entry| seen.insert(entry.as_str()))
            .collect()
    };
    let mut keep = keep.into_iter().rev();
    entries.retain(|_| keep.next().unwrap_or(false));
}

/// Loads the history kept in the project's [`PluginData`], before any
/// plugin's `Startup` system edits it.
pub(crate) fn load(data: Option<Res<PluginData>>, mut history: ResMut<PromptHistory>) {
    if let Some(data) = data {
        *history = PromptHistory::load(data.project.clone());
    }
}

/// Seeds the history with the typed prompts of the agent shown, once each
/// time another one is shown.
pub(crate) fn seed_shown(
    shown: Res<ShownAgent>,
    conversations: Query<&Conversation, With<Agent>>,
    mut seeded: Local<Option<Entity>>,
    mut history: ResMut<PromptHistory>,
) {
    if *seeded == shown.0 {
        return;
    }
    let Some((agent, conversation)) = shown
        .0
        .and_then(|agent| Some((agent, conversations.get(agent).ok()?)))
    else {
        return;
    };
    *seeded = Some(agent);
    history.seed(typed_prompts(conversation));
}

/// Where the terminal view records the prompts sent and saves them, in
/// `Update`, in this order, and seeds them in [`TuiKeys`](crate::TuiKeys).
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HistorySystems {
    /// Puts the text editors dropped and the prompts sent this frame as
    /// the newest of [`PromptHistory::entries`], moving any already there.
    Record,
    /// Saves the prompts recorded that are still there.
    Save,
    /// In `TuiKeys`, before each key's
    /// [`InputSystems::Filter`](crate::InputSystems::Filter): after
    /// another agent is shown, puts its conversation's typed prompts as
    /// the newest, so a key right after the one that showed it browses
    /// them. A filter runs after it and before
    /// [`InputSystems::Dispatch`](crate::InputSystems::Dispatch).
    Seed,
}

/// A prompt sent, which [`HistorySystems::Record`] puts as the newest of
/// the [`PromptHistory`]: the input writes one for each prompt it sends,
/// and a plugin writes one for a prompt it sent for the user, such as
/// from a panel of its own.
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct Sent(pub String);

/// Adds what each [`Editor`] sent and dropped unsent (a panel's too, as its
/// Up browses this history), in its order, then each other prompt
/// [`Sent`], to the history as the newest.
pub(crate) fn record(
    mut sent: MessageReader<Sent>,
    mut editors: Query<&mut Editor>,
    mut history: ResMut<PromptHistory>,
) {
    let kept: Vec<_> = editors
        .iter_mut()
        .flat_map(|mut editor| editor.bypass_change_detection().take_dropped())
        .collect();
    // An editor's sends are among the messages too: each is recorded once,
    // in its place among what the editor dropped.
    let mut by_editors: Vec<&String> = kept
        .iter()
        .filter(|(_, sent)| *sent)
        .map(|(text, _)| text)
        .collect();
    let others = sent.read().filter_map(|Sent(text)| {
        let at = by_editors.iter().position(|sent| *sent == text);
        at.map(|at| by_editors.swap_remove(at))
            .is_none()
            .then_some(text)
    });
    for text in kept.iter().map(|(text, _)| text).chain(others) {
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        history.newest(text.to_owned());
        history.unsaved.push(text.to_owned());
    }
}

/// Adds the prompts recorded since the last save that are still kept to
/// the file. Pending prompts stay queued when the write fails, so a later
/// save retries them against the current filter: the next one that records
/// a prompt, and one last try as the app exits. A retry adds only what the
/// failed write left out, so the file holds each line once, and takes out
/// what it left of a prompt the filter has changed or dropped since.
pub(crate) fn save(mut history: ResMut<PromptHistory>) {
    if history.unsaved.is_empty() {
        return;
    }
    if let Some(file) = history.file.clone() {
        let kept: Vec<&String> = history
            .unsaved
            .iter()
            .filter(|text| history.entries.contains(text))
            .collect();
        let target = Kept(file, HISTORY_FILE);
        let mut failed = history.failed.clone();
        let result = match &mut failed {
            Some(failed) => jsonl::append_rest(&target, kept, failed),
            None if kept.is_empty() => Ok(()),
            None => match jsonl::append_tracked(&target, kept) {
                Ok(()) => Ok(()),
                Err((failure, recorded)) => {
                    failed = recorded;
                    Err(failure)
                }
            },
        };
        if let Err(failure) = result {
            history.bypass_change_detection().failed = failed;
            warn!("could not save the prompt history: {failure}");
            return;
        }
        history.failed = None;
    }
    history.unsaved.clear();
}

/// The configured [`save`] system, gated on [`PromptHistory`] changing and
/// placed in [`HistorySystems::Save`].
pub(crate) fn save_system() -> bevy_ecs::schedule::ScheduleConfigs<bevy_ecs::system::ScheduleSystem>
{
    save.run_if(resource_changed::<PromptHistory>)
        .in_set(HistorySystems::Save)
}

#[cfg(test)]
mod tests;

//! Redaction ([`RedactPlugin`]): each distinct API key, token, private key
//! and value of a secret-named variable that [`rig_core::redact`] finds
//! becomes a placeholder, `‹SECRET_1›`, where it comes in: the model's reply
//! as it streams, each tool's output and answer, and each message. The
//! model, the conversation, the logs, every front, subagents and a resumed
//! session hold only placeholders. Without this plugin nothing is redacted.
//! Each effect record is redacted whole as the kernel writes it, and again
//! from the kernel's private raw copy before a plugin reads it after
//! [`RecordRedactSystems`] or the effect log writes it, but for a model request,
//! which is redacted in its own text: its system prompt, documents and user
//! messages' text. Text a plugin saves itself, such as a command's
//! argument, is saved as the plugin gives it.
//!
//! A tool call that names a placeholder runs with its secret: the secrets
//! are kept in memory for the run, never saved or sent, and a call naming
//! one this run does not know, such as one from before a restart, is
//! refused.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_basics::redact::RedactPlugin);
//! ```

use std::borrow::Cow;
use std::cmp::Reverse;
use std::future::ready;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bevy_ecs::message::{MessageCursor, Messages};
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{CompletionRequest, CompletionResponse, Usage};
use rig_harness::rig_core::effect::{Answered, EffectId, EffectKind, EffectRecord, HandlerKey};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
use rig_harness::rig_core::message::{self, Origin};
use rig_harness::rig_core::redact::{self, Redactor, Streamed};
use rig_harness::rig_core::serve::{BeforeServe, Intercept};
use rig_harness::rig_core::streaming::{Item, Relayed};
use rig_harness::rig_core::tool::{ContextValue, FilesChanged, Hunk, HunkLine};
use rig_harness::rig_ecs::effects::Handler;
use rig_harness::rig_ecs::stage::{RecordSealer, Seal};
use rig_harness::rig_ecs::tools::ResultFilter;
use rig_harness::rig_ecs::{SaveInbox, StopTurnsOnExit};
use rig_harness::run::RunExitSystems;
use rig_tools::LineFilter;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

#[cfg(test)]
mod tests;

/// The layers' and the decider's name.
const NAME: &str = "redact";

/// The shortest original found again where it shows bare, as short as a
/// secret [`redact::find`] finds: shorter text is likely something else.
const SHORTEST: usize = 8;

/// The most of a private key block a command's output holds for it.
const BLOCK_MOST: usize = 16 * 1024;

/// What a secret revealed into a shell command may not hold: the shell would
/// read it as code, not the value the call was approved with.
const SHELL_SPECIAL: &[char] = &[
    '\'', '"', '`', '$', '\\', ';', '&', '|', '<', '>', '(', ')', '\n', '\r', ' ', '\t', '*', '?',
    '!', '#', '~', '{', '}', '[', ']',
];

/// What takes the place of data that held a secret but whose redacted form
/// no longer reads as that data.
const WITHHELD: &str = "withheld: it held a secret that could not be redacted in place";

/// The name that takes the place of a handler, a provider or a model whose
/// redacted form does not read back.
const WITHHELD_NAME: &str = "withheld";

/// The fact a call's published facts hold, [`WITHHELD`], when one of them
/// was left out.
const WITHHELD_FACT: &str = "redact.withheld";

/// Why a tool call is refused when the secrets revealed into the JSON its
/// argument holds would give two of that JSON's keys one name.
const KEYS_COLLIDE: &str = "a secret its arguments name in a key would give that key another \
key's name, so it did not run";

/// What the model is told of the placeholders.
const PROMPT: &str = "A secret, such as an API key, shows as a placeholder such as \
‹SECRET_1›. Write the placeholder where its value is needed in a tool call: the tool gets \
the value, which you never see.";

/// Redacts every secret where it comes in, so nothing downstream holds it.
#[derive(Default)]
pub struct RedactPlugin;

/// After every [`ReviewSystems`] phase, in [`Stage::Review`]: each tool
/// call's answer redacted again, as a reviewer may have changed it in
/// place. A system that reads answers there to keep them goes after it.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RedactSystems;

/// In `Last`, after [`StopTurnsOnExit`]: the system that redacts each
/// [`EffectRecorded`] record. A plugin that reads the records in `Last`,
/// to send or keep them, goes `.after(RecordRedactSystems)`; one in
/// [`Persist`](rig_harness::rig_ecs::Persist) reads them redacted.
///
/// A reader in any schedule sees the kernel's published records already
/// sealed; this set re-redacts them from the kernel's private raw copies with
/// every secret learned in the frame, and redacts any records written directly.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecordRedactSystems;

/// Private handle for re-redacting published [`EffectRecorded`] messages from
/// the kernel's raw copies in `Last`.
#[derive(Resource)]
struct RecordSeal(RecordSealer);

/// The run's secrets, shared with the calls that stream and run off the
/// main thread. Never saved.
#[derive(Resource, Clone, Default)]
struct Secrets(Arc<Mutex<Vault>>);

/// The secrets, `‹SECRET_n›` being the n-th, `None` for a number an earlier
/// run handed out; and the names a model request gives, its model's and its
/// tools', which a secret the run knows is never found in, a name being the
/// program's text.
#[derive(Default)]
struct Vault {
    secrets: Vec<Option<String>>,
    names: Vec<String>,
}

impl Vault {
    /// The secret the placeholder numbered `number` names.
    fn secret(&self, number: usize) -> Option<&str> {
        self.secrets.get(number.checked_sub(1)?)?.as_deref()
    }

    /// Each secret found again wherever it shows, with its number: one of
    /// at least [`SHORTEST`] characters that is no name, nor part of one.
    fn findable(&self) -> impl Iterator<Item = (usize, &str)> {
        (1..)
            .zip(&self.secrets)
            .filter_map(|(number, secret)| Some((number, secret.as_deref()?)))
            .filter(|(_, secret)| {
                secret.len() >= SHORTEST && !self.names.iter().any(|name| name.contains(secret))
            })
    }
}

/// How many placeholders the session handed out, saved with it, so a later
/// run never gives an old number to a new secret.
#[derive(Resource, Reflect, Default, PartialEq)]
#[reflect(Resource, Saved)]
struct Issued(usize);

/// What redacting data did.
#[derive(Debug, PartialEq)]
enum Redaction<T> {
    /// It held no secret.
    Unchanged,
    /// It held one, and this is it redacted.
    Redacted(T),
    /// It held one, and its redacted form does not read back as the data:
    /// the caller withholds the data, never keeping it as given.
    Unrepresentable,
}

impl<T> Redaction<T> {
    /// Keeps the original only when unchanged. A stream terminates on `None`.
    fn for_stream<U: From<T>>(self, original: U) -> Option<U> {
        match self {
            Self::Unchanged => Some(original),
            Self::Redacted(redacted) => Some(redacted.into()),
            Self::Unrepresentable => None,
        }
    }

    /// The replacement, or `None` when unchanged.
    fn or_withheld(self, withheld: impl FnOnce() -> T) -> Option<T> {
        match self {
            Self::Unchanged => None,
            Self::Redacted(redacted) => Some(redacted),
            Self::Unrepresentable => Some(withheld()),
        }
    }
}

impl Plugin for RedactPlugin {
    fn build(&self, app: &mut App) {
        let secrets = Secrets::default();
        let filter = secrets.clone();
        let (sealed, recorded) = (secrets.clone(), secrets.clone());
        let (seal, sealer) = Seal::new(
            Arc::new(move |answer| redacted_answer(answer, &sealed).map(Outcome)),
            Arc::new(move |record| redact_record(record, &recorded)),
        );
        app.insert_resource(secrets)
            .insert_resource(ResultFilter(Arc::new(move |answer| {
                redacted_answer(answer, &filter).map(Outcome)
            })))
            // Runs before observers and live readers; the passes below still
            // catch edits after the seal, direct writes, and late secrets.
            .insert_resource(seal)
            .insert_resource(RecordSeal(sealer))
            .init_resource::<Issued>()
            .register_type::<Issued>()
            .configure_sets(Last, RecordRedactSystems.after(StopTurnsOnExit))
            .configure_sets(
                AgentPass,
                RedactSystems
                    .in_set(Stage::Review)
                    .after(ReviewSystems::Act),
            )
            .add_observer(redact_outcome)
            .add_observer(redact_if_stopped)
            .add_observer(redact_facts)
            .add_systems(Startup, (keep_count, tell_the_model))
            .add_systems(
                AgentPass,
                // Each after every other plugin that edits the same data.
                (
                    adapt_model_calls
                        .in_set(Stage::Prepare)
                        .after(PrepareSystems::AdaptOutermost)
                        .before(PrepareSystems::Fit),
                    reveal_to_tools
                        .in_set(Stage::Prepare)
                        .after(PrepareSystems::Edit)
                        .before(PrepareSystems::Adapt),
                    filter_output
                        .after(PerCallSystems::Place)
                        .before(PerCallSystems::Build),
                    redact_reviewed.in_set(RedactSystems),
                    refuse_unknown.in_set(Stage::Gate),
                    redact_messages
                        .after(GateSystems::After)
                        .after(crate::approval::ApprovalSystems)
                        .before(GateSystems::Fallback),
                ),
            )
            .add_systems(BetweenStages, (redact_recalled, redact_notices))
            .add_systems(
                Last,
                (
                    // On the exit frame: what is kept and printed as it is.
                    (redact_messages, redact_stopped)
                        .run_if(on_message::<AppExit>)
                        .before(RunExitSystems)
                        .before(StopTurnsOnExit),
                    (
                        redact_records.in_set(RecordRedactSystems),
                        redact_kept.before(SaveInbox),
                        // Every number handed out, the exit's too, is saved.
                        keep_count,
                    )
                        .chain()
                        .after(StopTurnsOnExit),
                ),
            );
        // In the key schedule too, so a prompt seeded from a conversation
        // shown is redacted before the key after it recalls it.
        #[cfg(feature = "tui")]
        app.add_systems(
            Update,
            redact_history
                .run_if(resource_exists_and_changed::<rig_tui::PromptHistory>)
                .after(rig_tui::HistorySystems::Record)
                .before(rig_tui::HistorySystems::Save),
        )
        .add_systems(
            rig_tui::TuiKeys,
            redact_history
                .run_if(resource_exists_and_changed::<rig_tui::PromptHistory>)
                .after(rig_tui::HistorySystems::Seed)
                .before(rig_tui::InputSystems::Filter),
        );
    }
}

/// The placeholder of the n-th secret.
fn placeholder(number: usize) -> String {
    format!("‹SECRET_{number}›")
}

/// Each placeholder in `text`: where it is, and its number.
fn placeholders(text: &str) -> impl Iterator<Item = (Range<usize>, usize)> + '_ {
    text.match_indices("‹SECRET_")
        .filter_map(move |(at, open)| {
            let digits = text.get(at + open.len()..)?;
            let len = digits.find(|ch: char| !ch.is_ascii_digit())?;
            let number = digits.get(..len)?.parse().ok()?;
            let end = at + open.len() + len + '›'.len_utf8();
            digits
                .get(len..)?
                .starts_with('›')
                .then_some((at..end, number))
        })
}

impl Secrets {
    fn vault(&self) -> MutexGuard<'_, Vault> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `input` with each secret replaced by its placeholder, learned when
    /// new, and each one this run knows wherever it shows bare.
    fn text<'a>(&self, input: &'a str) -> Cow<'a, str> {
        let mut vault = self.vault();
        let mut redacted = redact::text_with(input, |secret| name(&mut vault.secrets, secret));
        if let Some(bare) = known_as(&vault, &redacted, placeholder) {
            redacted = Cow::Owned(bare);
        }
        redacted
    }

    /// Redacts `text` in place as [`text`](Self::text) does; whether it
    /// changed.
    fn redact(&self, text: &mut String) -> bool {
        owned(self.text(text))
            .map(|redacted| *text = redacted)
            .is_some()
    }

    /// `data` with every string in it redacted, through its JSON form.
    /// [`Redaction::Unrepresentable`] when it held a secret and its
    /// redacted form does not read back, or it has no JSON form to search.
    ///
    /// A secret that is, or holds, an enum's variant name, such as a tag,
    /// would change the name, so a string whose change alone `T` rejects as
    /// an unknown variant is kept as given: a variant's name is the
    /// program's text, not data. Any other string whose change keeps it
    /// from reading back makes it unrepresentable.
    fn redacted<T: Serialize + DeserializeOwned>(&self, data: &T) -> Redaction<T> {
        let Ok(mut given) = serde_json::to_value(data) else {
            return Redaction::Unrepresentable;
        };
        let Some(mut redacted) = twice(self, &given) else {
            return Redaction::Unchanged;
        };
        if let Ok(value) = rig_core::json_utils::from_value::<T>(&redacted) {
            return Redaction::Redacted(value);
        }
        let mut strings = Vec::new();
        changed(&given, &redacted, String::new(), &mut strings);
        for at in strings {
            let (Some(Value::String(new)), Some(slot)) =
                (redacted.pointer_mut(&at), given.pointer_mut(&at))
            else {
                return Redaction::Unrepresentable;
            };
            // Probe one replacement at a time. Restore the original before
            // the next probe, including when this one was a variant tag.
            let old = std::mem::replace(slot, Value::String(new.clone()));
            let unknown = format!("unknown variant `{new}`, expected ");
            let variant = rig_core::json_utils::from_value::<T>(&given)
                .is_err_and(|error| error.to_string().starts_with(&unknown));
            let Some(slot) = given.pointer_mut(&at) else {
                return Redaction::Unrepresentable;
            };
            *slot = old;
            if variant && let Value::String(original) = slot {
                new.clone_from(original);
            }
        }
        match rig_core::json_utils::from_value(&redacted) {
            Ok(redacted) => Redaction::Redacted(redacted),
            Err(_) => Redaction::Unrepresentable,
        }
    }

    /// Redacts `data` in place, putting what `withheld` gives there when its
    /// redacted form does not read back; whether it changed.
    fn redact_as<T: Serialize + DeserializeOwned>(
        &self,
        data: &mut T,
        withheld: impl FnOnce() -> T,
    ) -> bool {
        self.redacted(&*data)
            .or_withheld(withheld)
            .map(|redacted| *data = redacted)
            .is_some()
    }

    /// `request` redacted in its own text: its system prompt, its documents
    /// and each user message's text, such as a plugin's request-only ask.
    /// Its other messages were redacted as they came in, and the rest
    /// (tools, schemas, media, settings) is the program's text or data a
    /// key's shape could match by chance. `None` when none held a secret.
    fn request(&self, request: &CompletionRequest) -> Option<CompletionRequest> {
        let mut asked = request.clone();
        if !self.request_once(&mut asked) {
            return None;
        }
        // Again, for a secret a later field taught to show bare in an
        // earlier one.
        self.request_once(&mut asked);
        Some(asked)
    }

    /// One pass of [`Self::request`].
    fn request_once(&self, asked: &mut CompletionRequest) -> bool {
        let mut changed = false;
        for entry in &mut asked.chat_history {
            let redacted = match &**entry {
                message::Message::System { content } => {
                    owned(self.text(content)).map(|content| message::Message::System { content })
                }
                message::Message::User { content } => {
                    let mut parts = None;
                    for (i, part) in content.iter().enumerate() {
                        if let UserContent::Text(text) = part
                            && let Cow::Owned(redacted) = self.text(&text.text)
                            && let Some(UserContent::Text(copy)) =
                                parts.get_or_insert_with(|| content.clone()).get_mut(i)
                        {
                            copy.text = redacted;
                        }
                    }
                    parts.map(|content| message::Message::User { content })
                }
                _ => None,
            };
            if let Some(redacted) = redacted {
                *entry = Arc::new(redacted);
                changed = true;
            }
        }
        for document in &mut asked.documents {
            let props = document.additional_props.values_mut();
            for text in [&mut document.id, &mut document.text]
                .into_iter()
                .chain(props)
            {
                changed |= self.redact(text);
            }
        }
        changed
    }

    /// `text` with each placeholder this run knows replaced by its secret.
    fn reveal<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if !text.contains("‹SECRET_") {
            return Cow::Borrowed(text);
        }
        let vault = self.vault();
        replace_placeholders(text, |number| vault.secret(number))
    }
}

/// `text` with each placeholder replaced by what `with` gives for its number.
fn replace_placeholders<'a, 'b>(
    text: &'a str,
    with: impl Fn(usize) -> Option<&'b str>,
) -> Cow<'a, str> {
    let mut out = String::new();
    let mut from = 0;
    for (at, number) in placeholders(text) {
        if let Some(replacement) = with(number) {
            out.push_str(text.get(from..at.start).unwrap_or(""));
            out.push_str(replacement);
            from = at.end;
        }
    }
    if from == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(text.get(from..).unwrap_or(""));
    Cow::Owned(out)
}

/// The placeholder that names `secret`, learning it when new.
fn name(vault: &mut Vec<Option<String>>, secret: &str) -> String {
    let known = vault
        .iter()
        .position(|known| known.as_deref() == Some(secret));
    let at = known.unwrap_or_else(|| {
        vault.push(Some(secret.to_owned()));
        vault.len() - 1
    });
    placeholder(at + 1)
}

/// `text` with each secret `vault` finds again ([`Vault::findable`])
/// replaced by what `with` gives for its number, longest first, so one
/// inside another goes with it, but never inside a placeholder; `None` when
/// none shows.
fn known_as(vault: &Vault, text: &str, with: impl Fn(usize) -> String) -> Option<String> {
    let mut shown: Vec<(usize, &str)> = vault
        .findable()
        .filter(|(_, secret)| text.contains(secret))
        .collect();
    shown.sort_by_key(|(_, secret)| Reverse(secret.len()));
    let mut out = Cow::Borrowed(text);
    for (number, secret) in shown {
        // Between the placeholders already there, `SECRET_1` is not found in
        // `‹SECRET_1›`.
        let mut replaced = String::with_capacity(out.len());
        let replacement = with(number);
        let mut from = 0;
        let spans = placeholders(&out).map(|(at, _)| at);
        for span in spans.chain(std::iter::once(out.len()..out.len())) {
            let gap = out.get(from..span.start).unwrap_or_default();
            replaced.push_str(&gap.replace(secret, &replacement));
            replaced.push_str(out.get(span.clone()).unwrap_or_default());
            from = span.end;
        }
        if replaced != *out {
            out = Cow::Owned(replaced);
        }
    }
    owned(out)
}

/// The JSON pointer of each string in `before` that `after`, the same JSON
/// but for its strings, changes.
fn changed(before: &Value, after: &Value, at: String, out: &mut Vec<String>) {
    match (before, after) {
        (Value::String(before), Value::String(after)) if before != after => out.push(at),
        (Value::Array(before), Value::Array(after)) => {
            for (index, (before, after)) in before.iter().zip(after).enumerate() {
                changed(before, after, format!("{at}/{index}"), out);
            }
        }
        (Value::Object(before), Value::Object(after)) => {
            for (key, before) in before {
                if let Some(after) = after.get(key) {
                    let key = key.replace('~', "~0").replace('/', "~1");
                    changed(before, after, format!("{at}/{key}"), out);
                }
            }
        }
        _ => {}
    }
}

/// Every string in `value` redacted as [`redact::json_with`] redacts it,
/// each secret by [`Secrets::text`]; whether any was. A file's encoded
/// bytes, such as an image's base64, are left whole: a key's shape or a
/// known secret could match them by chance and break them.
fn json(secrets: &Secrets, value: &mut Value) -> bool {
    redact::json_with(value, &mut &*secrets)
}

/// `given` redacted as [`json`] redacts it, and once more as given when
/// that changed it, for a secret a later string taught to show bare in an
/// earlier one: what told the first pass to leave a part whole, such as a
/// `data:` URL's header, may itself have been redacted. `None` when it held
/// no secret.
fn twice(secrets: &Secrets, given: &Value) -> Option<Value> {
    let mut redacted = given.clone();
    if !json(secrets, &mut redacted) {
        return None;
    }
    redacted.clone_from(given);
    json(secrets, &mut redacted);
    Some(redacted)
}

impl Redactor for &Secrets {
    fn replace(&mut self, secret: &str) -> String {
        name(&mut self.vault().secrets, secret)
    }

    fn text<'a>(&mut self, input: &'a str) -> Cow<'a, str> {
        Secrets::text(self, input)
    }

    fn keeps(&self, object: &Map<String, Value>, key: &str) -> bool {
        encoded(self, object, key)
    }

    /// A `data:` URL's base64, after `;base64,`: its header, such as a
    /// media type's parameters, is redacted. Check the literal delimiter
    /// first so a placeholder in a header parameter that expands to
    /// `;base64,` does not shadow the real one, then fall back to resolving
    /// placeholders across the URL so redacting a value again still leaves
    /// its base64 whole.
    fn kept(&self, text: &str) -> Option<Range<usize>> {
        if let Some((header, encoded)) = text.split_once(";base64,") {
            let is_data = header.starts_with("data:") || self.reveal(header).starts_with("data:");
            return (is_data && is_base64(encoded)).then(|| text.len() - encoded.len()..text.len());
        }
        if !text.contains("‹SECRET_") {
            return None;
        }
        let revealed = self.reveal(text);
        let (_, encoded) = revealed.strip_prefix("data:")?.split_once(";base64,")?;
        (is_base64(encoded) && text.ends_with(encoded))
            .then(|| text.len() - encoded.len()..text.len())
    }
}

/// Whether the value under `key` in `object` is a media source's base64,
/// as one serializes: `{"type": "base64", "value": "…"}`. A placeholder
/// already placed in `type` is resolved so redacting or revealing the
/// object again still leaves its base64 whole.
fn encoded(secrets: &Secrets, object: &Map<String, Value>, key: &str) -> bool {
    key == "value"
        && object
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| secrets.reveal(kind) == "base64")
        && object
            .get("value")
            .and_then(Value::as_str)
            .is_some_and(is_base64)
}

/// Whether `text` is made of base64's characters only.
fn is_base64(text: &str) -> bool {
    text.bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'='))
}

/// The text a [`Cow`] holds when it was changed.
fn owned(text: Cow<'_, str>) -> Option<String> {
    match text {
        Cow::Owned(text) => Some(text),
        Cow::Borrowed(_) => None,
    }
}

/// The longest end of `text` that starts a secret `vault` knows, which a
/// later piece may finish: held back from a stream until it does.
fn starts_known(vault: &Vault, text: &str) -> usize {
    vault
        .findable()
        .map(|(_, secret)| secret)
        .flat_map(|secret| {
            (1..secret.len().min(text.len() + 1))
                .rev()
                .filter(|&len| secret.is_char_boundary(len))
                .find(|&len| secret.get(..len).is_some_and(|start| text.ends_with(start)))
        })
        .max()
        .unwrap_or(0)
}

/// The numbers earlier runs handed out stay taken; the ones this run hands
/// out are saved as taken.
fn keep_count(mut issued: ResMut<Issued>, secrets: Res<Secrets>) {
    let mut vault = secrets.vault();
    while vault.secrets.len() < issued.0 {
        vault.secrets.push(None);
    }
    issued.set_if_neq(Issued(vault.secrets.len()));
}

/// Tells every agent's model how to use a placeholder.
fn tell_the_model(mut commands: Commands) {
    commands.spawn(PromptSection::new(900, "secrets", PROMPT));
}

/// A tool call's result or an error, redacted, or an error that withholds
/// it when its redacted form does not read back; `None` when it holds no
/// secret. A plugin's own answer, such as the line that answers its
/// question, reaches it as given.
fn redacted_answer(answer: &Outcome, secrets: &Secrets) -> Option<Result<Answered, ErrorReport>> {
    match &answer.0 {
        Ok(Answered::ToolResult { .. }) | Err(_) => {
            secrets.redacted(&answer.0).or_withheld(|| Err(withheld()))
        }
        Ok(_) => None,
    }
}

/// The error that takes the place of an answer [`Redaction::Unrepresentable`].
fn withheld() -> ErrorReport {
    ErrorReport::new(ErrorKind::Internal, WITHHELD).with_retryable(false)
}

/// An answer as it is inserted: a result, a stop's answer, one kept at
/// exit, a model call's error.
fn redact_outcome(
    inserted: On<Insert<Outcome>>,
    mut answers: Query<&mut Outcome>,
    secrets: Res<Secrets>,
) {
    if let Ok(mut answer) = answers.get_mut(inserted.entity)
        && let Some(redacted) = redacted_answer(&answer, &secrets)
    {
        answer.0 = redacted;
    }
}

/// What a running call answers if stopped, which a stop reads as it is.
fn redact_if_stopped(
    inserted: On<Insert<IfStopped>>,
    mut answers: Query<&mut IfStopped>,
    secrets: Res<Secrets>,
) {
    if let Ok(mut answer) = answers.get_mut(inserted.entity)
        && let Some(redacted) = redacted_answer(&answer.0, &secrets)
    {
        answer.0.0 = redacted;
    }
}

/// What a running call answers if stopped, changed in place since it was
/// inserted, as the exit prints and keeps it.
fn redact_stopped(mut answers: Query<&mut IfStopped, Changed<IfStopped>>, secrets: Res<Secrets>) {
    for mut answer in &mut answers {
        if let Some(redacted) = redacted_answer(&answer.0, &secrets) {
            answer.0.0 = redacted;
        }
    }
}

/// Each tool call's answer after every reviewer, which may have changed it
/// in place, and before it is committed.
fn redact_reviewed(
    mut answers: Query<&mut Outcome, (ToolCalls, Changed<Outcome>, Without<Settled>)>,
    secrets: Res<Secrets>,
) {
    for mut answer in &mut answers {
        if let Some(redacted) = redacted_answer(&answer, &secrets) {
            answer.0 = redacted;
        }
    }
}

/// What a call published, which the conversation keeps with its result.
/// A changed file's old text, which it never keeps, stays whole. A fact
/// whose redacted form does not read back is left out, and the facts then
/// hold [`WITHHELD`] under [`WITHHELD_FACT`].
fn redact_facts(
    inserted: On<Insert<Published>>,
    mut published: Query<&mut Published>,
    secrets: Res<Secrets>,
) {
    let Ok(mut published) = published.get_mut(inserted.entity) else {
        return;
    };
    let withheld_facts = || {
        let facts = Value::Object(Map::from_iter([(
            WITHHELD_FACT.to_owned(),
            Value::from(WITHHELD),
        )]));
        rig_core::json_utils::from_value(&facts).unwrap_or_default()
    };
    let Ok(Value::Object(mut slots)) = serde_json::to_value(&published.0) else {
        published.0 = withheld_facts();
        return;
    };
    // Learn from every slot before applying replacements to the originals.
    // A slot withheld on either pass stays out.
    let original = slots.len();
    for apply in [false, true] {
        let mut changed = false;
        slots.retain(|key, value| {
            let redacted = match key == FilesChanged::KEY {
                true => redacted_files(value, &secrets),
                false => secrets.redacted(value),
            };
            match redacted {
                Redaction::Unchanged => true,
                Redaction::Redacted(redacted) => {
                    changed = true;
                    if apply {
                        *value = redacted;
                    }
                    true
                }
                Redaction::Unrepresentable => false,
            }
        });
        if !apply && !changed && slots.len() == original {
            return;
        }
    }
    // After both passes, so no secret the run knows rewrites the marker.
    if slots.len() != original {
        slots.insert(WITHHELD_FACT.to_owned(), Value::from(WITHHELD));
    }
    published.0 = rig_core::json_utils::from_value(&Value::Object(slots))
        .unwrap_or_else(|_| withheld_facts());
}

/// A [`FilesChanged`] fact redacted in its own JSON: each path, each hunk's
/// lines ([`redact_hunks`]), and every other field, a file's or a hunk's,
/// as any fact is, but a file's old text. One that does not read as one,
/// each file an object, is redacted as any other fact is.
fn redacted_files(value: &Value, secrets: &Secrets) -> Redaction<Value> {
    let parsed = rig_core::json_utils::from_value::<FilesChanged>(value);
    let (Ok(files), Value::Array(entries)) = (parsed, value) else {
        return secrets.redacted(value);
    };
    if !entries.iter().all(Value::is_object) {
        return secrets.redacted(value);
    }
    let mut entries = entries.clone();
    match redact_entries(files, &mut entries, secrets) {
        None => return Redaction::Unrepresentable,
        Some(false) => return Redaction::Unchanged,
        Some(true) => {}
    }
    let entries = Value::Array(entries);
    match rig_core::json_utils::from_value::<FilesChanged>(&entries) {
        Ok(_) => Redaction::Redacted(entries),
        Err(_) => Redaction::Unrepresentable,
    }
}

/// Patches the original objects so extension fields survive. Any failed
/// patch withholds the whole fact, including patches already applied.
fn redact_entries(files: FilesChanged, entries: &mut [Value], secrets: &Secrets) -> Option<bool> {
    let mut changed = false;
    for (mut change, entry) in files.0.into_iter().zip(entries) {
        let fields = entry.as_object_mut()?;
        if secrets.redact(&mut change.path) {
            fields.insert("path".to_owned(), Value::String(change.path));
            changed = true;
        }
        if redact_hunks(&mut change.hunks, secrets) {
            let given = fields.get_mut("hunks")?.as_array_mut()?;
            if given.len() != change.hunks.len() {
                return None;
            }
            for (hunk, given) in change.hunks.iter().zip(given) {
                match given {
                    Value::Object(fields) => {
                        fields.insert("lines".to_owned(), serde_json::to_value(&hunk.lines).ok()?);
                    }
                    given => *given = serde_json::to_value(hunk).ok()?,
                }
            }
            changed = true;
        }
        changed |= redact_fields(fields, &["path", "hunks", "before_text"], secrets)?;
        let hunks = fields.get_mut("hunks").and_then(Value::as_array_mut);
        for hunk in hunks.into_iter().flatten().filter_map(Value::as_object_mut) {
            changed |= redact_fields(hunk, &["lines"], secrets)?;
        }
    }
    Some(changed)
}

/// Redacts `fields` but those `skipped` names together, keys and all, as
/// any fact is, so a value under a key named as a secret is one; whether
/// any changed, `None` when they do not read back.
fn redact_fields(
    fields: &mut Map<String, Value>,
    skipped: &[&str],
    secrets: &Secrets,
) -> Option<bool> {
    let rest: Map<String, Value> = fields
        .iter()
        .filter(|(key, _)| !skipped.contains(&key.as_str()))
        .map(|(key, field)| (key.clone(), field.clone()))
        .collect();
    match secrets.redacted(&Value::Object(rest)) {
        Redaction::Unchanged => Some(false),
        Redaction::Redacted(Value::Object(redacted)) => {
            fields.extend(redacted);
            Some(true)
        }
        Redaction::Redacted(_) | Redaction::Unrepresentable => None,
    }
}

/// Redacts each line of `hunks` alone, as its JSON form's diff sign would
/// hide a secret at its start; a secret across lines takes every hunk's
/// lines. Whether any changed.
fn redact_hunks(hunks: &mut [Hunk], secrets: &Secrets) -> bool {
    // Each line ends in a break, so one without its ending (the file's
    // last) does not run into the next.
    let mut joined = String::new();
    for line in hunks.iter().flat_map(|hunk| &hunk.lines) {
        joined.push_str(line.text());
        if !line.text().ends_with(['\n', '\r']) {
            joined.push('\n');
        }
    }
    let across = redact::find(&joined).any(|found| {
        let text = joined.get(found.range).unwrap_or_default();
        text.trim_end().contains(['\n', '\r'])
    });
    if across {
        for hunk in hunks.iter_mut() {
            hunk.lines.clear();
        }
        return true;
    }
    let mut changed = false;
    for line in hunks.iter_mut().flat_map(|hunk| &mut hunk.lines) {
        let (HunkLine::Same(text) | HunkLine::Removed(text) | HunkLine::Added(text)) = line;
        changed |= secrets.redact(text);
    }
    changed
}

/// Each message that goes to its agent, its files attached, once every
/// gate took the lines it takes as typed (a slash command, an answer), and
/// before the fallback keeps or hands back one a turn did not send. One its
/// agent accepted already, as before a restart, is redacted again once edited.
fn redact_messages(
    mut messages: Query<
        (&mut Incoming, &Decision),
        (IncomingMessages, Or<(Without<Started>, Changed<Incoming>)>),
    >,
    secrets: Res<Secrets>,
) {
    for (mut message, decision) in &mut messages {
        if decision.is_decided() {
            continue;
        }
        redact_message(&mut message, &secrets);
    }
}

/// Each message in an inbox that changed since, before it is kept for a
/// restart.
fn redact_kept(
    mut messages: Query<
        &mut Incoming,
        (
            IncomingMessages,
            With<Started>,
            Without<Outcome>,
            Changed<Incoming>,
        ),
    >,
    secrets: Res<Secrets>,
) {
    for mut message in &mut messages {
        redact_message(&mut message, &secrets);
    }
}

/// A message redacted in place, a change only if it held a secret.
fn redact_message(message: &mut Mut<Incoming>, secrets: &Secrets) {
    let parts = &mut message.bypass_change_detection().parts;
    // Again, for a secret a later part taught to show bare in an earlier
    // one.
    if redact_parts(parts, secrets) {
        redact_parts(parts, secrets);
        message.set_changed();
    }
}

/// Each of a message's parts redacted: its text, an attachment's label,
/// text and link, a document's or a result's text; whether any was.
fn redact_parts(parts: &mut [MessagePart], secrets: &Secrets) -> bool {
    let mut changed = false;
    for part in parts {
        let text = match part {
            MessagePart::Text(text) => text,
            MessagePart::Attachment(Attachment { label, content }) => {
                // A label is a path or a URI, which may hold a key too.
                changed |= secrets.redact(label);
                match content {
                    UserContent::Text(text) => &mut text.text,
                    // A medium's link, not its data, which a key's shape
                    // could match by chance.
                    UserContent::Image(message::Image { data, .. })
                    | UserContent::Audio(message::Audio { data, .. })
                    | UserContent::Video(message::Video { data, .. }) => match data {
                        message::DocumentSourceKind::Url(url) => url,
                        _ => continue,
                    },
                    // A document's or a result's text, as JSON.
                    content => {
                        changed |= secrets.redact_as(content, || UserContent::text(WITHHELD));
                        continue;
                    }
                }
            }
        };
        changed |= secrets.redact(text);
    }
    changed
}

/// A notice, which may quote what the user typed, such as a file a message
/// names that is not there; between the stages, before a later stage, a
/// front's observer of it or a front after the agent loop reads it. Every
/// one kept, each time, so a secret learned since is found in it too.
fn redact_notices(mut notices: ResMut<Messages<Notice>>, secrets: Res<Secrets>) {
    for notice in MessageCursor::default().read_mut(&mut notices) {
        secrets.redact(&mut notice.text);
    }
}

/// A refused command's line, and why it was refused, which may quote it;
/// every one kept, as [`redact_notices`] does.
fn redact_recalled(mut recalled: ResMut<Messages<Recalled>>, secrets: Res<Secrets>) {
    for recalled in MessageCursor::default().read_mut(&mut recalled) {
        let texts = std::iter::once(&mut recalled.text).chain(&mut recalled.why);
        for text in texts {
            secrets.redact(text);
        }
    }
}

/// Each tool call runs with the secrets its placeholders name: only the
/// call as it is sent to its tool holds them, not the call every view and
/// log reads, and its answer is redacted again.
fn reveal_to_tools(
    mut calls: Query<&mut CallHandler, (ToolCalls, Added<Admitted>)>,
    secrets: Res<Secrets>,
) {
    for mut handler in &mut calls {
        let revealing = handler.0.0.clone().layered(AsSent(secrets.clone()));
        handler.0 = Handler(revealing);
    }
}

/// What a call sends: a tool call's arguments with their secrets put back,
/// a model request redacted in its own text ([`Secrets::request`]), and any
/// other effect redacted whole.
struct AsSent(Secrets);

impl Intercept for AsSent {
    fn name(&self) -> String {
        NAME.to_owned()
    }

    /// An effect whose redacted form does not read back is denied, never
    /// sent as given.
    fn before(&self, _: EffectId, kind: &EffectKind) -> impl Future<Output = BeforeServe> + Send {
        let sent = match kind {
            EffectKind::ToolCall { name, args } => match serde_json::from_str::<Value>(args) {
                Ok(mut args) => match reveal_json(&mut args, &self.0, false) {
                    None => return ready(BeforeServe::deny(KEYS_COLLIDE)),
                    Some(changed) => changed.then(|| EffectKind::ToolCall {
                        name: name.clone(),
                        args: args.to_string(),
                    }),
                },
                Err(_) => None,
            },
            EffectKind::Completion { request, stream } => {
                let mut vault = self.0.vault();
                for tool in &request.tools {
                    let name = tool.name.as_str();
                    if !vault.names.iter().any(|known| known == name) {
                        vault.names.push(name.to_owned());
                    }
                }
                drop(vault);
                self.0.request(request).map(|asked| EffectKind::Completion {
                    request: Arc::new(asked),
                    stream: *stream,
                })
            }
            kind => match self.0.redacted(kind) {
                Redaction::Unchanged => None,
                Redaction::Redacted(redacted) => Some(redacted),
                Redaction::Unrepresentable => return ready(BeforeServe::deny(WITHHELD)),
            },
        };
        ready(sent.map_or(BeforeServe::Proceed, BeforeServe::Patch))
    }
}

/// Each placeholder in `value`'s strings, and in its objects' keys when
/// `keys` says so, replaced by its secret, but in a media source's base64,
/// which [`json`] leaves whole. JSON a string holds is revealed as that JSON,
/// keys and all, and written back, so a quote or a backslash in a secret is
/// escaped there, and a placeholder it writes escaped is found. Whether any
/// was; `None` when a revealed key would take the name of another.
fn reveal_json(value: &mut Value, secrets: &Secrets, keys: bool) -> Option<bool> {
    match value {
        Value::String(text) => {
            if text.trim_start().starts_with(['{', '['])
                && let Ok(mut inner) = serde_json::from_str::<Value>(text)
            {
                let revealed = reveal_json(&mut inner, secrets, true)?;
                if revealed {
                    *text = inner.to_string();
                }
                return Some(revealed);
            }
            Some(
                owned(secrets.reveal(text))
                    .map(|revealed| *text = revealed)
                    .is_some(),
            )
        }
        Value::Array(items) => items.iter_mut().try_fold(false, |any, item| {
            Some(reveal_json(item, secrets, keys)? | any)
        }),
        Value::Object(fields) => {
            let kept = encoded(secrets, fields, "value");
            let mut any = false;
            for (key, field) in fields.iter_mut() {
                if !(kept && key == "value") {
                    any |= reveal_json(field, secrets, keys)?;
                }
            }
            if keys
                && fields
                    .keys()
                    .any(|key| owned(secrets.reveal(key)).is_some())
            {
                let mut revealed = Map::new();
                for (key, field) in std::mem::take(fields) {
                    if revealed
                        .insert(secrets.reveal(&key).into_owned(), field)
                        .is_some()
                    {
                        return None;
                    }
                }
                *fields = revealed;
                any = true;
            }
            Some(any)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => Some(false),
    }
}

/// A tool call naming a placeholder this run does not know, such as one
/// from before a restart, is refused: nothing runs with the placeholder
/// as its value. So is a shell command naming one whose secret holds what
/// the shell reads as code: the command that ran would not be the one
/// approved.
fn refuse_unknown(
    mut calls: Query<(&ToolRequest, &mut Decision), (ReadyToStart, ToolCalls)>,
    secrets: Res<Secrets>,
) {
    for (request, mut decision) in &mut calls {
        let args = Value::Object(request.call.function.arguments.clone()).to_string();
        let vault = secrets.vault();
        let shell = request.call.function.name.as_str() == rig_tools::Shell::NAME;
        let why = if shell
            && let Some((at, _)) = placeholders(&args).find(|(_, number)| {
                vault
                    .secret(*number)
                    .is_some_and(|secret| secret.contains(SHELL_SPECIAL))
            }) {
            format!(
                "{} holds characters a shell reads as code, such as a quote, a space or `$`, \
                 so it is not put in a command. Nothing ran; ask the user to run the command \
                 with the value themselves.",
                args.get(at).unwrap_or_default()
            )
        } else if let Some((at, _)) =
            placeholders(&args).find(|(_, number)| vault.secret(*number).is_none())
        {
            format!(
                "{} is not a secret this run knows: secrets are kept in memory only, so one \
                 from before a restart, a /reload or a /resume is gone. Nothing ran; ask the \
                 user for the value again.",
                args.get(at).unwrap_or_default()
            )
        } else {
            continue;
        };
        decision.decide(Decider::plugin(NAME), Outcome::refused(why));
    }
}

/// Every model call is sent redacted and streams its reply redacted,
/// wrapping the outermost adapters too, such as a replay.
fn adapt_model_calls(
    mut calls: Query<&mut Adapted, (Added<Admitted>, ModelCalls)>,
    secrets: Res<Secrets>,
) {
    for mut adapted in &mut calls {
        let handler = adapted.0.handler.0.clone().layered(AsSent(secrets.clone()));
        let secrets = secrets.clone();
        let redacting = handler.map_stream(NAME, move |_| redact_stream(secrets.clone()));
        adapted.0.handler = Handler(redacting);
    }
}

/// What one part of a reply holds back: text or reasoning, and the end of
/// what it settled, redacted, that may start a secret the run knows; a
/// call's argument JSON, which is not text and is redacted whole at its end.
enum Held {
    Text(Streamed, String),
    Reasoning(Streamed, String),
    Arguments(String),
}

impl Held {
    /// Takes `piece`; what can go out now, redacted.
    fn push(&mut self, piece: &str, secrets: &Secrets) -> String {
        match self {
            Self::Text(text, start) | Self::Reasoning(text, start) => {
                let mut settled = std::mem::take(start);
                settled.push_str(&text.push(piece));
                // Redacted first, so a whole secret the run knows goes as a
                // placeholder, and only the end that may start one waits.
                secrets.redact(&mut settled);
                let cut = settled.len() - starts_known(&secrets.vault(), &settled);
                *start = settled.split_off(cut);
                settled
            }
            Self::Arguments(json) => {
                json.push_str(piece);
                String::new()
            }
        }
    }

    /// What it still holds, redacted: arguments as the JSON text a string
    /// holds is ([`redact::json_with`]), so a secret only their raw text
    /// holds or their syntax splits is found too, a JSON string as the item
    /// of a JSON array, so it is redacted as the text it reads as first;
    /// arguments that are no JSON, of a call that fails, as text. `None`
    /// when arguments that read as JSON no longer do once redacted.
    fn finish(&mut self, secrets: &Secrets) -> Option<String> {
        match self {
            Self::Text(text, start) | Self::Reasoning(text, start) => {
                let mut rest = std::mem::take(start);
                rest.push_str(&text.finish());
                secrets.redact(&mut rest);
                Some(rest)
            }
            Self::Arguments(given) => {
                let given = std::mem::take(given);
                // A JSON string's escapes, such as `\u0041`, hide from its
                // raw text a secret it reads as, and its quote a `data:` URL.
                if serde_json::from_str::<String>(&given).is_ok() {
                    let listed = Value::String(format!("[{given}]"));
                    let Some(Value::String(listed)) = twice(secrets, &listed) else {
                        return Some(given);
                    };
                    let item = listed.strip_prefix('[')?.strip_suffix(']')?;
                    let reads = serde_json::from_str::<String>(item).is_ok();
                    return reads.then(|| item.to_owned());
                }
                let reads = |text: &str| serde_json::from_str::<Value>(text).is_ok();
                let Some(Value::String(arguments)) = twice(secrets, &Value::String(given.clone()))
                else {
                    return Some(given);
                };
                (!reads(&given) || reads(&arguments)).then_some(arguments)
            }
        }
    }

    /// `text` as an event of `part`, of this kind; none when empty.
    fn event(&self, part: Part, text: String) -> Option<Relayed> {
        let event = match self {
            _ if text.is_empty() => return None,
            Self::Text(..) => StreamEvent::Text { part, text },
            Self::Reasoning(..) => StreamEvent::Reasoning { part, text },
            Self::Arguments(_) => StreamEvent::Arguments { part, json: text },
        };
        Some(Relayed::Item(Item::Event(event)))
    }
}

/// One reply's stream redacted: text and reasoning as they stream
/// ([`Streamed`]), a call's arguments at its end, its origin and the rest
/// as JSON. What a part holds goes out before its end, and all of it before
/// the response. An item, a call's arguments or a response whose redacted
/// form does not read back ends the reply: a response that holds nothing
/// but why, the usage so far and the origin, redacted then, as all that
/// came may have taught a secret it holds, goes out in its place, and
/// nothing after it.
fn redact_stream(secrets: Secrets) -> impl FnMut(Relayed) -> Vec<Relayed> {
    let mut held: Vec<(Part, Held)> = Vec::new();
    // The origin as given, never sent so.
    let (mut usage, mut origin, mut ended) = (Usage::default(), None, false);
    move |item| {
        let mut out = Vec::new();
        if ended {
            return out;
        }
        let mut grow = |part, new: Held, piece: &str| {
            let (_, buffer) = match held.iter_mut().find(|(at, _)| *at == part) {
                Some(buffer) => buffer,
                None => held.push_mut((part, new)),
            };
            let shown = buffer.push(piece, &secrets);
            buffer.event(part, shown).into_iter().collect()
        };
        let next = match item {
            Relayed::Item(Item::Event(StreamEvent::Text { part, text })) => {
                return grow(part, Held::Text(Streamed::default(), String::new()), &text);
            }
            Relayed::Item(Item::Event(StreamEvent::Reasoning { part, text })) => {
                return grow(
                    part,
                    Held::Reasoning(Streamed::default(), String::new()),
                    &text,
                );
            }
            Relayed::Item(Item::Event(StreamEvent::Arguments { part, json })) => {
                return grow(part, Held::Arguments(String::new()), &json);
            }
            Relayed::Item(item) => {
                let whole = match &item {
                    Item::Event(StreamEvent::End { part, .. }) => {
                        let_go(&mut held, Some(*part), (&secrets, &mut out))
                    }
                    _ => true,
                };
                secrets
                    .redacted(&item)
                    .for_stream(item)
                    .filter(|_| whole)
                    .map(Relayed::Item)
            }
            Relayed::Done(response) => {
                usage = response.usage;
                origin = Some(response.origin.clone());
                let whole = let_go(&mut held, None, (&secrets, &mut out));
                // Even after a failed flush the response can teach secrets in the origin.
                secrets
                    .redacted(&*response)
                    .for_stream(response)
                    .filter(|_| whole)
                    .map(Relayed::Done)
            }
            Relayed::Origin(given) => {
                let redacted = redacted_origin(&given, &secrets);
                origin = Some(given);
                Some(Relayed::Origin(redacted))
            }
            Relayed::Usage(given) => {
                usage = given;
                Some(Relayed::Usage(given))
            }
        };
        if let Some(next) = next {
            out.push(next);
        } else {
            let origin = origin
                .as_ref()
                .map_or_else(withheld_origin, |origin| redacted_origin(origin, &secrets));
            let mut withheld = CompletionResponse::new(Vec::new(), usage, origin, Value::Null);
            withheld.error = Some(WITHHELD.to_owned());
            out.push(Relayed::Done(Arc::new(withheld)));
            ended = true;
        }
        out
    }
}

/// `origin` redacted: a provider's response id or model may hold a secret.
/// One that names nothing ([`withheld_origin`]) when its redacted form does
/// not read back.
fn redacted_origin(origin: &Origin, secrets: &Secrets) -> Origin {
    secrets
        .redacted(origin)
        .or_withheld(withheld_origin)
        .unwrap_or_else(|| origin.clone())
}

/// The origin of a reply whose own was withheld: no wire, provider or model
/// a replay could match.
fn withheld_origin() -> Origin {
    Origin::new(WITHHELD_NAME, WITHHELD_NAME, WITHHELD_NAME)
}

/// Puts in `out` what `part`, or every part, holds; whether all of it
/// read back once redacted.
fn let_go(
    held: &mut Vec<(Part, Held)>,
    part: Option<Part>,
    (secrets, out): (&Secrets, &mut Vec<Relayed>),
) -> bool {
    let mut whole = true;
    for (part, mut going) in held.extract_if(.., |(at, _)| part.is_none_or(|part| part == *at)) {
        match going.finish(secrets) {
            Some(text) => out.extend(going.event(part, text)),
            None => whole = false,
        }
    }
    whole
}

/// Each line of every call's output, before the tool reports, spills or
/// keeps it ([`redact_line`]).
fn filter_output(
    mut places: Query<&mut CallPlace, (ToolCalls, Added<CallPlace>)>,
    secrets: Res<Secrets>,
) {
    for mut place in &mut places {
        let block = Mutex::new(None);
        let secrets = secrets.clone();
        place.filter = Some(LineFilter::new(move |line| {
            let mut block = block.lock().unwrap_or_else(PoisonError::into_inner);
            redact_line(line, &mut block, &secrets)
        }));
    }
}

/// `line` redacted. A private key block spans lines: its placeholder goes
/// out with its first line, which stands for the whole block, and the lines
/// after it, through its end line or past [`BLOCK_MOST`], are added to that
/// secret and left out, so a call naming it gets the whole key. `block` is
/// the secret's number while one is open.
fn redact_line(line: &str, block: &mut Option<usize>, secrets: &Secrets) -> String {
    if let Some(number) = *block {
        let mut vault = secrets.vault();
        let held = number
            .checked_sub(1)
            .and_then(|at| vault.secrets.get_mut(at)?.as_mut());
        let full = held.is_none_or(|held| {
            held.push_str(line);
            held.len() > BLOCK_MOST
        });
        if full || line.contains("-----END ") {
            *block = None;
        }
        return String::new();
    }
    let opened = redact::find(line).find(|secret| {
        secret.kind == redact::Kind::PrivateKey
            && line
                .get(secret.range.clone())
                .is_some_and(|key| !key.contains("-----END "))
    });
    let Some(opened) = opened else {
        return secrets.text(line).into_owned();
    };
    let before = secrets
        .text(line.get(..opened.range.start).unwrap_or_default())
        .into_owned();
    let mut vault = secrets.vault();
    vault
        .secrets
        .push(Some(line.get(opened.range).unwrap_or_default().to_owned()));
    *block = Some(vault.secrets.len());
    format!("{before}{}\n", placeholder(vault.secrets.len()))
}

/// Every record reaches the plugins that read it after
/// [`RecordRedactSystems`], and the effect log, redacted from the kernel's
/// raw copy (or in place when written directly): the record whole, but for a
/// model request, redacted in its own text ([`Secrets::request`]) as
/// [`AsSent`] sends it, which also covers one a gate refused before it was
/// sent. A record whose redacted form does not read back is redacted part by
/// part ([`withhold_record`]).
fn redact_records(
    mut records: ResMut<Messages<EffectRecorded>>,
    mut cursor: Local<MessageCursor<EffectRecorded>>,
    sealer: Option<Res<RecordSeal>>,
    secrets: Res<Secrets>,
) {
    match sealer {
        Some(sealer) => sealer.0.reseal(&mut records, &mut cursor),
        None => {
            for EffectRecorded(record) in cursor.read_mut(&mut records) {
                redact_record(record, &secrets);
            }
        }
    }
}

/// Redacts one record whole, except a model request, which is redacted in its
/// own text ([`Secrets::request`]). The request is redacted first so secrets
/// it teaches are hidden in the rest of the record too, and again from the raw
/// request if the rest taught any new secret.
fn redact_record(record: &mut EffectRecord, secrets: &Secrets) {
    let asked = match &mut record.kind {
        EffectKind::Completion { request, .. } => {
            let asked = std::mem::replace(request, Arc::new(CompletionRequest::new("")));
            let first = secrets.request(&asked);
            Some((asked, first))
        }
        _ => None,
    };
    let before = secrets.vault().secrets.len();
    match secrets.redacted(&*record) {
        Redaction::Unchanged => {}
        Redaction::Redacted(redacted) => *record = redacted,
        Redaction::Unrepresentable => withhold_record(record, secrets),
    }
    if let (EffectKind::Completion { request, .. }, Some((asked, first))) =
        (&mut record.kind, asked)
    {
        let final_asked = if secrets.vault().secrets.len() != before {
            secrets.request(&asked)
        } else {
            first
        };
        *request = final_asked.map_or(asked, Arc::new);
    }
}

/// `record` redacted part by part, each part whose redacted form does not
/// read back withheld: its handler as one named `withheld`, its kind as a
/// `withheld` custom effect, its answer as an error, and what else it holds
/// left out. Its ids, turn, times and disposition are the program's.
fn withhold_record(record: &mut EffectRecord, secrets: &Secrets) {
    // Every field named, so one added later says how it is withheld.
    let EffectRecord {
        published,
        id: _,
        key,
        kind,
        outcome,
        events,
        items_after_done,
        stream_origin,
        parent: _,
        scope,
        purpose,
        turn: _,
        call,
        started_ms: _,
        first_item_ms: _,
        finished_ms: _,
        reviewed,
        disposition: _,
        decided_by,
    } = record;
    secrets.redact_as(key, || HandlerKey::new(WITHHELD_NAME));
    secrets.redact_as(kind, || EffectKind::Custom {
        kind: WITHHELD_NAME.into(),
        payload: Value::Null,
    });
    secrets.redact_as(outcome, || Err(withheld()));
    secrets.redact_as(reviewed, || Some(Err(withheld())));
    secrets.redact_as(published, || None);
    secrets.redact_as(events, || None);
    if events.is_none()
        || !matches!(kind, EffectKind::Completion { .. })
        || !matches!(outcome, Ok(Answered::Completion(_)))
    {
        *items_after_done = None;
    }
    secrets.redact_as(stream_origin, || None);
    secrets.redact_as(call, || None);
    secrets.redact_as(scope, || None);
    secrets.redact_as(purpose, || None);
    secrets.redact_as(decided_by, || None);
}

/// Every prompt the terminal view keeps for Up and saves across sessions,
/// each secret, and each placeholder, as [`redact::REDACTED`]: a
/// placeholder there would name another session's secret of that number.
#[cfg(feature = "tui")]
fn redact_history(mut history: ResMut<rig_tui::PromptHistory>, secrets: Res<Secrets>) {
    let vault = secrets.vault();
    let rewrite = |prompt: &str| {
        let shaped = redact::text(prompt);
        let bare = known_as(&vault, &shaped, |_| redact::REDACTED.to_owned());
        let bare = bare.map_or(shaped, Cow::Owned);
        let out = replace_placeholders(&bare, |_| Some(redact::REDACTED));
        (*out != *prompt).then(|| out.into_owned())
    };
    history.bypass_change_detection().rewrite(rewrite);
}

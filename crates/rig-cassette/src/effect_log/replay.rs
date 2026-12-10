//! Handlers that replay recorded effect requests, outcomes, and stream items.
//!
//! ```
//! use rig_cassette::effect_log::{EffectLog, EffectLogReplayer};
//! let handlers = EffectLogReplayer::for_log(&EffectLog::default())?;
//! assert!(handlers.is_empty());
//! # Ok::<(), rig_core::error::ErrorReport>(())
//! ```

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use rig_core::{
    completion::{ModelRef, ProviderCapabilities},
    effect::{
        EffectFamily, EffectId, EffectKind, EffectRecord, EmbedModality, FamilyDescriptor,
        HandlerDescriptor, HandlerKey,
    },
    error::{ErrorKind, ErrorReport},
};

use rig_core::serve::{Dispatch, Reply, Serve};
use serde_json::Value;

use super::log::{canonical_compact_json, canonical_tool_args, stable_hash_value};
use super::{EffectLog, canonical_local_ids};

/// Selects request comparison by payload, by [`stable_hash`], or none. The
/// comparison leaves out what a new session issues afresh: rig's tool call
/// ids, and a completion's prompt-cache key. Payload diagnostics name the
/// first differing field path; hash diagnostics give both hashes. Records
/// keep the full request in every mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RequestCheck {
    /// Compare the payloads as data.
    #[default]
    Payload,
    /// Compare their stable hashes: as strict as `Payload`, reported as
    /// the two hashes. It saves neither space nor privacy: records still
    /// hold the full payloads.
    Hash,
    /// Compare nothing: answer in recorded order, for a host whose requests
    /// carry other values that differ in every session. It verifies no
    /// request at all, so a host opts into it by name.
    Skip,
}

/// A shared signal for refusals a replayer makes, kept apart from the error
/// outcomes the log recorded: a host's scheduler can stop waiting on a
/// trace that cannot happen without mistaking a recorded failure for a new
/// refusal.
#[derive(Clone, Debug, Default)]
pub struct ReplayRefusals(Arc<Mutex<Option<ErrorReport>>>);

impl ReplayRefusals {
    /// Take the first pending refusal, if a replayer refused a dispatch.
    pub fn take(&self) -> Option<ErrorReport> {
        crate::lock(&self.0).take()
    }

    fn report(&self, report: &ErrorReport) {
        crate::lock(&self.0).get_or_insert_with(|| report.clone());
    }
}

enum ReplayQueue {
    Ordered(VecDeque<EffectRecord>),
    ById(BTreeMap<EffectId, EffectRecord>),
}

fn required_rows(log: &EffectLog) -> impl Iterator<Item = &rig_core::effect::EffectRow> {
    std::iter::once(&log.header.required).chain(
        log.header
            .programs
            .values()
            .map(|program| &program.required),
    )
}

/// Replays one handler key's recorded dispatches, checking incoming
/// requests and returning divergence errors for missing or mismatched
/// records.
///
/// [`for_key`](Self::for_key) answers in recorded order, for a runtime
/// that mints new ids. [`for_key_by_id`](Self::for_key_by_id) answers each
/// dispatch with the record of its id, whatever order dispatches arrive
/// in, for a runtime that issues the recorded ids again: rig-agent's
/// `Handlers` resumed from a [`Checkpoint`](super::Checkpoint) with
/// `Handlers::resume_ids_after` its [`last`](super::Checkpoint::last).
pub struct EffectLogReplayer {
    descriptor: HandlerDescriptor,
    records: Mutex<ReplayQueue>,
    stream_errors: BTreeMap<EffectId, Vec<super::RecordedStreamError>>,
    check: RequestCheck,
    refusals: Option<ReplayRefusals>,
}

impl EffectLogReplayer {
    /// Build an ordered replayer for `key`, validating the log header.
    /// Required keys without records return divergence on dispatch. Returns an
    /// error if the key is unknown or lacks enough metadata to describe it.
    pub fn for_key(log: &EffectLog, key: &HandlerKey) -> Result<Self, ErrorReport> {
        Self::check_header(log)?;
        Self::build_for_key(log, key, false)
    }

    /// A replayer for `key` answering by id: see the type's docs. Described
    /// as [`for_key`](Self::for_key) describes.
    ///
    /// # Errors
    ///
    /// As [`for_key`](Self::for_key), and `Divergence` when `key`'s records
    /// hold one id twice, as two dispatchers numbering from 1 into one log
    /// leave them: answering by id could serve one program another's record.
    pub fn for_key_by_id(log: &EffectLog, key: &HandlerKey) -> Result<Self, ErrorReport> {
        Self::check_header(log)?;
        Self::build_for_key(log, key, true)
    }

    fn build_for_key(log: &EffectLog, key: &HandlerKey, by_id: bool) -> Result<Self, ErrorReport> {
        // `key`'s records in the recorder's observed serve order. An ID may
        // be reserved by a dispatch future long before that future is polled.
        let mut records = log.iter().filter(|record| &record.key == key).peekable();
        let first = records.peek().copied();
        // A replayer supplies recorded data beneath the application's layers.
        // Preserve the recorded family (including model identity/capabilities),
        // but let the caller reapply executable middleware.
        let described = if let Some(installed) = log
            .header
            .handlers
            .iter()
            .find(|installed| &installed.key == key)
        {
            installed.family.clone()
        } else if let Some(first) = first {
            describe(key, &first.kind, log)
        } else {
            let family = required_rows(log)
                .find_map(|row| row.get(key))
                .copied()
                .ok_or_else(|| {
                    ErrorReport::new(
                        ErrorKind::HandlerUnavailable,
                        format!(
                            "`{key}` has no records in the log, no entry in its handler table and no place in its required row: nothing describes it"
                        ),
                    )
                })?;
            describe_required(key, family, log)?
        };
        let queue = if by_id {
            let mut map = BTreeMap::new();
            for record in records {
                if map.insert(record.id, record.clone()).is_some() {
                    return Err(ErrorReport::new(
                        ErrorKind::Divergence,
                        format!(
                            "by-id replay refused: `{key}` records {} twice; one log's programs must dispatch through one table",
                            record.id
                        ),
                    ));
                }
            }
            ReplayQueue::ById(map)
        } else {
            ReplayQueue::Ordered(records.cloned().collect())
        };
        let stream_errors = log
            .header
            .stream_errors
            .iter()
            .filter(|(id, _)| match &queue {
                ReplayQueue::Ordered(records) => records.iter().any(|record| record.id == **id),
                ReplayQueue::ById(records) => records.contains_key(id),
            })
            .map(|(id, errors)| (*id, errors.clone()))
            .collect();
        Ok(Self {
            descriptor: HandlerDescriptor {
                key: key.clone(),
                family: described,
                layers: Vec::new(),
            },
            records: Mutex::new(queue),
            stream_errors,
            check: RequestCheck::Payload,
            refusals: None,
        })
    }

    /// The same replayer comparing requests as `check` says.
    #[must_use = "the setting applies to the returned value"]
    pub fn checking(mut self, check: RequestCheck) -> Self {
        self.check = check;
        self
    }

    /// The same replayer also signalling to `refusals` each dispatch it
    /// refuses: a missing record, a request that diverges, or no slot to
    /// publish a recorded tool output into. A recorded error outcome is
    /// replayed, never signalled.
    #[must_use = "the setting applies to the returned value"]
    pub fn reporting_refusals(mut self, refusals: ReplayRefusals) -> Self {
        self.refusals = Some(refusals);
        self
    }

    fn refuse(&self, report: ErrorReport) -> ErrorReport {
        if let Some(refusals) = &self.refusals {
            refusals.report(&report);
        }
        report
    }

    /// Build replayers in record first-appearance order, followed by missing keys
    /// from the required and per-program rows. Returns an error for invalid
    /// headers or keys that cannot be described.
    pub fn for_log(log: &EffectLog) -> Result<Vec<Self>, ErrorReport> {
        Self::build_for_log(log, false)
    }

    /// [`for_log`](Self::for_log) with every replayer answering by id.
    pub fn for_log_by_id(log: &EffectLog) -> Result<Vec<Self>, ErrorReport> {
        Self::build_for_log(log, true)
    }

    fn build_for_log(log: &EffectLog, by_id: bool) -> Result<Vec<Self>, ErrorReport> {
        Self::check_header(log)?;
        let mut keys: Vec<&HandlerKey> = Vec::new();
        for key in log
            .iter()
            .map(|record| &record.key)
            .chain(required_rows(log).flat_map(|row| row.keys()))
        {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        keys.into_iter()
            .map(|key| Self::build_for_key(log, key, by_id))
            .collect()
    }

    /// Validate stream error positions, consistent key families and
    /// descriptors, and that every program's required key is described.
    /// Returns an error for invalid or conflicting metadata.
    pub fn check_header(log: &EffectLog) -> Result<(), ErrorReport> {
        for (id, errors) in &log.header.stream_errors {
            let events = log
                .records
                .iter()
                .find(|record| record.id == *id && record.kind.streams())
                .and_then(|record| record.events.as_ref())
                .ok_or_else(|| {
                    ErrorReport::new(
                        ErrorKind::Divergence,
                        format!("stream errors for {id} require a kept stream record"),
                    )
                })?;
            let total = events.len().checked_add(errors.len()).ok_or_else(|| {
                ErrorReport::new(ErrorKind::Divergence, "stream item count overflow")
            })?;
            if errors.iter().any(|error| error.item >= total)
                || errors
                    .windows(2)
                    .any(|pair| matches!(pair, [first, second] if first.item >= second.item))
            {
                return Err(ErrorReport::new(
                    ErrorKind::Divergence,
                    format!("invalid stream error positions for {id}"),
                ));
            }
        }
        let mut families = BTreeMap::new();
        let rows = std::iter::once(&log.header.signature).chain(required_rows(log));
        let entries = rows
            .flat_map(|row| row.into_iter().map(|(key, family)| (key, *family)))
            .chain(
                log.header
                    .handlers
                    .iter()
                    .map(|descriptor| (&descriptor.key, descriptor.family.family())),
            )
            .chain(
                log.records
                    .iter()
                    .map(|record| (&record.key, record.kind.family())),
            );
        for (key, family) in entries {
            if let Some(previous) = families.insert(key, family)
                && previous != family
            {
                return Err(ErrorReport::new(
                    ErrorKind::Internal,
                    format!(
                        "replay refused: conflicting families for `{key}`: {previous} and {family}"
                    ),
                ));
            }
        }
        let mut descriptors = BTreeMap::new();
        for descriptor in &log.header.handlers {
            if let Some(previous) = descriptors.insert(&descriptor.key, descriptor)
                && previous != descriptor
            {
                return Err(ErrorReport::new(
                    ErrorKind::Internal,
                    format!(
                        "replay refused: conflicting descriptors for `{}`",
                        descriptor.key
                    ),
                ));
            }
        }
        for (scope, program) in &log.header.programs {
            if let Some(key) = program
                .required
                .keys()
                .find(|key| !descriptors.contains_key(key))
            {
                return Err(ErrorReport::new(
                    ErrorKind::HandlerUnavailable,
                    format!(
                        "replay refused: scope `{scope}` requires `{key}` but its recorded descriptor is missing"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The key this replayer serves.
    pub fn key(&self) -> &HandlerKey {
        &self.descriptor.key
    }

    /// Records not yet replayed.
    pub fn remaining(&self) -> usize {
        match &*crate::lock(&self.records) {
            ReplayQueue::Ordered(records) => records.len(),
            ReplayQueue::ById(records) => records.len(),
        }
    }
}

/// An effect a replay compares with its records under a [`RequestCheck`]:
/// its canonical form ([`canonical`]) is made once, whatever it is
/// compared with.
pub(super) struct Incoming<'a> {
    kind: &'a EffectKind,
    compared: Compared,
}

/// What of an incoming effect a [`RequestCheck`] compares.
enum Compared {
    /// Tool calls compare name and canonicalized arguments directly without
    /// materializing a JSON value tree.
    ToolCall {
        canonical_args: std::cell::OnceCell<String>,
    },
    /// Compact JSON bytes with UUID local ids renamed in place; falls back
    /// to a lazily materialized `Value` tree only on mismatch or when the
    /// recorded side needs full `Value` canonicalization.
    PayloadBytes {
        bytes: Vec<u8>,
        value: std::cell::OnceCell<serde_json::Result<Value>>,
    },
    Payload(serde_json::Result<Value>),
    /// The stable hash of the canonical form, `None` when it has none.
    Hash(Option<u64>),
    Nothing,
}

impl<'a> Incoming<'a> {
    pub(super) fn new(check: RequestCheck, kind: &'a EffectKind) -> Self {
        let compared = match check {
            RequestCheck::Payload => match kind {
                EffectKind::ToolCall { .. } => Compared::ToolCall {
                    canonical_args: std::cell::OnceCell::new(),
                },
                _ => match canonical_bytes(kind, 0) {
                    Some(bytes) => Compared::PayloadBytes {
                        bytes,
                        value: std::cell::OnceCell::new(),
                    },
                    None => Compared::Payload(canonical(kind)),
                },
            },
            RequestCheck::Hash => Compared::Hash(hash(canonical(kind))),
            RequestCheck::Skip => Compared::Nothing,
        };
        Self { kind, compared }
    }

    /// How it differs from `recorded`, or `None` when it matches or the
    /// check compares nothing.
    pub(super) fn divergence(&self, recorded: &EffectKind) -> Option<String> {
        match &self.compared {
            Compared::ToolCall { canonical_args } => {
                if recorded.family() != self.kind.family() {
                    return Some(format!(
                        "family {:?} was recorded, {:?} arrived",
                        recorded.family(),
                        self.kind.family()
                    ));
                }
                if let (
                    EffectKind::ToolCall {
                        name: rec_name,
                        args: rec_args,
                    },
                    EffectKind::ToolCall { name, args },
                ) = (recorded, self.kind)
                {
                    if rec_name != name {
                        return Some(format!(
                            "tool `{rec_name}` was recorded, `{name}` arrived"
                        ));
                    }
                    if rec_args == args {
                        return None;
                    }
                    let got_canon = canonical_args.get_or_init(|| canonical_tool_args(args));
                    let rec_canon = canonical_tool_args(rec_args);
                    if rec_canon == *got_canon {
                        return None;
                    }
                    return Some(format!(
                        "arguments differ for `{name}`: recorded `{rec_canon}`, arrived `{got_canon}`"
                    ));
                }
                divergence(
                    recorded,
                    canonical(recorded),
                    self.kind,
                    &canonical(self.kind),
                )
            }
            Compared::PayloadBytes { bytes, value } => {
                if recorded.family() != self.kind.family() {
                    return Some(format!(
                        "family {:?} was recorded, {:?} arrived",
                        recorded.family(),
                        self.kind.family()
                    ));
                }
                if let Some(rec_bytes) = canonical_bytes(recorded, bytes.len())
                    && rec_bytes == *bytes
                {
                    return None;
                }
                let got = value.get_or_init(|| canonical(self.kind));
                divergence(recorded, canonical(recorded), self.kind, got)
            }
            Compared::Payload(got) => divergence(recorded, canonical(recorded), self.kind, got),
            Compared::Hash(got) => match (hash(canonical(recorded)), got) {
                (Some(recorded), Some(got)) => (recorded != *got)
                    .then(|| format!("hash {recorded:#018x} was recorded, {got:#018x} arrived")),
                _ => Some("the payload could not be hashed".to_owned()),
            },
            Compared::Nothing => None,
        }
    }
}

/// The [`stable_hash`](super::stable_hash) of a canonical form, if it has one.
fn hash(canonical: serde_json::Result<Value>) -> Option<u64> {
    canonical.map(|value| stable_hash_value(&value)).ok()
}

/// Compact canonical JSON bytes for `kind`, omitting a completion's
/// prompt-cache key, or `None` when `Value` canonicalization is required.
fn canonical_bytes(kind: &EffectKind, capacity_hint: usize) -> Option<Vec<u8>> {
    match kind {
        EffectKind::Completion { request, stream } if request.options.cache_key.is_some() => {
            let mut request = rig_core::completion::CompletionRequest::clone(request);
            request.options.cache_key = None;
            canonical_compact_json(
                &EffectKind::Completion {
                    request: std::sync::Arc::new(request),
                    stream: *stream,
                },
                capacity_hint,
            )
        }
        _ => canonical_compact_json(kind, capacity_hint),
    }
}

/// The effect as a replay compares it: serialized, with its rig-issued
/// call ids renamed in order of appearance, a tool call's arguments in
/// canonical key order, and a completion's prompt-cache key left out, so a
/// replay does not diverge on key order or on the ids and cache keys a new
/// session issues afresh alone.
fn canonical(kind: &EffectKind) -> serde_json::Result<Value> {
    let value = match kind {
        EffectKind::Completion { request, stream } if request.options.cache_key.is_some() => {
            // Copies pointers: the messages and tools are shared.
            let mut request = rig_core::completion::CompletionRequest::clone(request);
            request.options.cache_key = None;
            serde_json::to_value(EffectKind::Completion {
                request: std::sync::Arc::new(request),
                stream: *stream,
            })?
        }
        _ => serde_json::to_value(kind)?,
    };
    let mut value = canonical_local_ids(value);
    if let (EffectKind::ToolCall { .. }, Some(Value::String(args))) = (kind, value.get_mut("args"))
    {
        *args = canonical_tool_args(args);
    }
    Ok(value)
}

/// A diagnostic for how `got` differs from `recorded`, by their canonical
/// forms, or `None` when they match.
fn divergence(
    recorded_kind: &EffectKind,
    recorded: serde_json::Result<Value>,
    got_kind: &EffectKind,
    got: &serde_json::Result<Value>,
) -> Option<String> {
    if recorded_kind.family() != got_kind.family() {
        return Some(format!(
            "family {:?} was recorded, {:?} arrived",
            recorded_kind.family(),
            got_kind.family()
        ));
    }
    let (Ok(recorded), Ok(got)) = (recorded, got) else {
        return Some("the payload could not be compared".to_owned());
    };
    if recorded == *got {
        return None;
    }
    if let EffectKind::ToolCall { .. } = got_kind {
        // The tool and its arguments first; the live tool context travels
        // beside the sink and is not on the wire.
        let text = |value: &Value, field: &str| {
            value
                .get(field)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let (recorded_name, name) = (text(&recorded, "name"), text(got, "name"));
        if recorded_name != name {
            return Some(format!(
                "tool `{recorded_name}` was recorded, `{name}` arrived"
            ));
        }
        let (recorded_args, args) = (text(&recorded, "args"), text(got, "args"));
        if recorded_args != args {
            return Some(format!(
                "arguments differ for `{name}`: recorded `{recorded_args}`, arrived `{args}`"
            ));
        }
    }
    Some(first_difference(&recorded, got, "payload"))
}

/// The path of the first differing field between two serialized payloads.
fn first_difference(recorded: &Value, got: &Value, path: &str) -> String {
    match (recorded, got) {
        (Value::Object(recorded), Value::Object(got)) => {
            for key in recorded
                .keys()
                .chain(got.keys())
                .collect::<std::collections::BTreeSet<_>>()
            {
                match (recorded.get(key), got.get(key)) {
                    (Some(a), Some(b)) if a == b => {}
                    (Some(a), Some(b)) => return first_difference(a, b, &format!("{path}.{key}")),
                    (Some(_), None) => {
                        return format!("{path}.{key} was recorded but did not arrive");
                    }
                    (None, Some(_)) => return format!("{path}.{key} arrived but was not recorded"),
                    (None, None) => {}
                }
            }
            format!("{path} differs")
        }
        (Value::Array(recorded), Value::Array(got)) => {
            if recorded.len() != got.len() {
                return format!(
                    "{path} has {} recorded elements, {} arrived",
                    recorded.len(),
                    got.len()
                );
            }
            for (index, (a, b)) in recorded.iter().zip(got).enumerate() {
                if a != b {
                    return first_difference(a, b, &format!("{path}[{index}]"));
                }
            }
            format!("{path} differs")
        }
        _ => format!("{path} differs: recorded `{recorded}`, arrived `{got}`"),
    }
}

/// Return a recorded or inferred descriptor for an undispatched required key.
/// Returns an error when the family needs unavailable metadata or a tool has no
/// advertised definition.
fn describe_required(
    key: &HandlerKey,
    family: EffectFamily,
    log: &EffectLog,
) -> Result<FamilyDescriptor, ErrorReport> {
    let gap = |what: &str| {
        ErrorReport::new(
            ErrorKind::HandlerUnavailable,
            format!(
                "the required key `{key}` ({family}) cannot be described: {what}; the log's handler table has no entry for it"
            ),
        )
    };
    match family {
        EffectFamily::Tool => {
            let name = match key.kind() {
                Some("tool") => key.label(),
                _ => return Err(gap("the key does not name a tool")),
            };
            let advertised = advertised_tool(name, log)
                .ok_or_else(|| gap("no recorded request advertises the tool"))?;
            Ok(tool_descriptor(advertised))
        }
        EffectFamily::Completion => Ok(FamilyDescriptor::Completion {
            model: ModelRef::new(format!("replay:{key}")),
            capabilities: ProviderCapabilities::default(),
        }),
        EffectFamily::Retrieve => Ok(FamilyDescriptor::Retrieve {}),
        // These families require modality, document limits, or custom labels
        // absent from the effect row.
        EffectFamily::Embed | EffectFamily::Rerank | EffectFamily::Custom => Err(gap(
            "a descriptor of this family is not derivable from the row",
        )),
    }
}

fn tool_descriptor(tool: rig_core::completion::ToolDefinition) -> FamilyDescriptor {
    FamilyDescriptor::Tool {
        name: tool.name.into(),
        description: tool.description,
        parameters: tool.parameters,
        embedding: None,
    }
}

/// The definition of the tool `name` as some completion request in `log`
/// advertised it.
fn advertised_tool(name: &str, log: &EffectLog) -> Option<rig_core::completion::ToolDefinition> {
    log.iter().find_map(|record| match &record.kind {
        EffectKind::Completion { request, .. } => request
            .tools
            .iter()
            .find(|tool| tool.name == name)
            .map(|tool| (**tool).clone()),
        _ => None,
    })
}

fn describe(key: &HandlerKey, kind: &EffectKind, log: &EffectLog) -> FamilyDescriptor {
    match kind {
        EffectKind::Completion { .. } => FamilyDescriptor::Completion {
            model: ModelRef::new(format!("replay:{key}")),
            capabilities: ProviderCapabilities::default(),
        },
        EffectKind::ToolCall { name, .. } => advertised_tool(name, log).map_or_else(
            || FamilyDescriptor::Tool {
                name: name.clone(),
                description: format!("replayed from the effect log under `{key}`"),
                parameters: serde_json::json!({"type": "object"}),
                embedding: None,
            },
            tool_descriptor,
        ),
        EffectKind::Embed { inputs } => FamilyDescriptor::Embed {
            model: format!("replay:{key}"),
            dims: None,
            max_documents: usize::MAX,
            modality: match inputs {
                rig_core::effect::EmbedInputs::Texts(_) => EmbedModality::Text,
                rig_core::effect::EmbedInputs::Images(_) => EmbedModality::Image,
            },
        },
        EffectKind::Rerank { .. } => FamilyDescriptor::Rerank {
            model: format!("replay:{key}"),
            max_documents: usize::MAX,
        },
        EffectKind::Retrieve { .. } => FamilyDescriptor::Retrieve {},
        EffectKind::Custom { .. } => FamilyDescriptor::Custom {
            kind: kind.name().to_owned(),
        },
    }
}

impl Serve for EffectLogReplayer {
    fn descriptor(&self) -> HandlerDescriptor {
        self.descriptor.clone()
    }

    fn checks_requests(&self) -> bool {
        true
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        let next = match &mut *crate::lock(&self.records) {
            ReplayQueue::Ordered(records) => {
                (records.pop_front()).ok_or_else(|| "after its log ran out".to_owned())
            }
            ReplayQueue::ById(records) => records.remove(&dispatch.id()).ok_or_else(|| {
                format!("as {}, and the log has no record of that id", dispatch.id())
            }),
        };
        let diverged = |what: String| {
            let report = ErrorReport::new(ErrorKind::Divergence, what);
            Reply::Outcome(Err(self.refuse(report)))
        };
        let record = match next {
            Ok(record) => record,
            Err(missing) => {
                let (key, kind) = (self.key(), kind.name());
                return diverged(format!(
                    "replay divergence: `{key}` received a `{kind}` dispatch {missing}"
                ));
            }
        };
        if let Some(what) = Incoming::new(self.check, &kind).divergence(&record.kind) {
            return diverged(format!(
                "replay divergence: `{}` recorded {} ({}) but received {}: {what}",
                self.key(),
                record.kind.name(),
                record.id,
                kind.name()
            ));
        }
        if let Some(output) = record.published {
            let Some(published) = dispatch.scope::<rig_core::tool::PublishedContext>() else {
                return diverged("replay requires a tool-result publication slot".to_owned());
            };
            let context = dispatch
                .scope::<rig_core::tool::ToolContext>()
                .map(|context| context.for_dispatch())
                .unwrap_or_default();
            published.publish(context.with_result_context(output));
        }
        // Preserve original item positions; the stream then ends with the
        // recorded response, or with the recorded failure when no kept item
        // reproduced it.
        let (Some(events), true) = (record.events, dispatch.is_stream()) else {
            return Reply::Outcome(record.outcome);
        };
        let errors = self
            .stream_errors
            .get(&record.id)
            .cloned()
            .unwrap_or_default();
        // A reply that ended well ended before any error it went on to carry:
        // an earlier error would have been its outcome.
        let (mut done, ending) = match record.outcome {
            Ok(rig_core::effect::Answered::Completion(response)) => (Some(response), None),
            Err(error) if errors.is_empty() && error != rig_core::serve::stream_truncated() => {
                (None, Some(Err(error)))
            }
            Ok(_) | Err(_) => (None, None),
        };
        let items = events.into_items();
        let events = items.len();
        let mut replayed = Vec::with_capacity(events + errors.len() + 2);
        replayed.extend(
            (record.stream_origin).map(|origin| Ok(rig_core::streaming::Relayed::Origin(origin))),
        );
        let mut errors = errors.into_iter().peekable();
        let mut items = items.into_iter();
        for position in 0..events + errors.len() {
            if errors.peek().is_some_and(|error| error.item == position) {
                if position >= events
                    && let Some(response) = done.take()
                {
                    replayed.push(Ok(rig_core::streaming::Relayed::Done(response)));
                }
                replayed.extend(errors.next().map(|error| Err(error.error)));
            } else {
                replayed.extend(
                    items
                        .next()
                        .map(|item| Ok(rig_core::streaming::Relayed::Item(item))),
                );
            }
        }
        replayed.extend(done.map(|response| Ok(rig_core::streaming::Relayed::Done(response))));
        replayed.extend(ending);
        Reply::Stream(Box::pin(futures::stream::iter(replayed)))
    }
}

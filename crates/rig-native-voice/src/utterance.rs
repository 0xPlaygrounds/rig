//! Bounded retrospective utterance handles, speech-onset context snapshots,
//! marks, registers, and provider-neutral utterance assembly.
//!
//! Enforces core Native Rig invariants:
//! - Only **verbatim user speech** enters the utterance ring — never assistant
//!   replies, tool outputs, or model paraphrases.
//! - Every sealed utterance receives a monotonic [`UtteranceId`] handle and
//!   preserves the [`OnsetContext`] captured when the person began speaking.
//! - Marks, registers, and span queries resolve strictly against retained
//!   handles. Evicted handles or marks return explicit
//!   [`UtteranceLookupError::Expired`] / [`UtteranceLookupError::MarkExpired`]
//!   errors — never fabricated or guessed text.
//! - Provider-neutral [`UtteranceAssembler`] mirrors `rig-core::live::Utterances`
//!   so missing `done: true` finals and late fragments outside the grace window
//!   behave consistently across `GptLive`, `OpenAiRealtime`, `GeminiLive`, and
//!   `GrokVoice`.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use rig_core::live::{Activity, CaptionAdmission, TrackAt, UtteranceClose, Utterances};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::adapter::VoiceProviderKind;

/// Monotonically increasing handle identifying one sealed user utterance.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UtteranceId(pub u64);

/// Monotonically increasing handle identifying one conversational mark.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MarkId(pub u64);

/// Provenance boundary for a sealed utterance or quote span.
///
/// Allows downstream UI/draft sinks to keep remote/VM-derived material
/// strictly ephemeral without local persistence.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtteranceProvenance {
    /// Captured solely from local user speech while focused on local context.
    #[default]
    LocalSpeech,
    /// Captured while focused on or referencing a remote/VM session or mixed context.
    MixedOrRemoteContext,
}

/// Serializable reason an utterance closed and was sealed into the ring.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtteranceCloseReason {
    /// Quiet period elapsed after speech end / last caption fragment.
    Quiet,
    /// Hard deadline after speech end elapsed while fragments kept arriving.
    Deadline,
    /// A subsequent speech onset closed the prior utterance.
    NextSpeech,
    /// A substantive assistant reply began while the utterance was open.
    Reply,
    /// The live provider session closed or switched.
    Session,
    /// Explicit provider final transcript (`done: true`) sealed the turn.
    ProviderFinal,
    /// Sealed manually (e.g. push-to-talk release or explicit flush).
    Manual,
}

impl From<UtteranceClose> for UtteranceCloseReason {
    fn from(value: UtteranceClose) -> Self {
        match value {
            UtteranceClose::Quiet => Self::Quiet,
            UtteranceClose::Deadline => Self::Deadline,
            UtteranceClose::NextSpeech => Self::NextSpeech,
            UtteranceClose::Reply => Self::Reply,
            UtteranceClose::Session => Self::Session,
        }
    }
}

/// Visible UI/client addressing context captured at speech onset.
///
/// Captures stable identities (host, session, agent, draft, picker order) —
/// never transient display guesses or ECS entity numbers — so looking at
/// another pane mid-sentence never silently retargets an in-flight thought.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OnsetContext {
    /// Stable host identity (e.g. `"local"` or authenticated iroh peer alias/key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Stable top-level Rig session identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    /// Stable agent/thread identifier within the session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Active draft identifier and revision, if a draft was focused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_id: Option<String>,
    /// Active draft revision observed at onset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_revision: Option<u64>,
    /// Active pane identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_pane: Option<String>,
    /// Visible picker items in exact display order at speech onset.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub picker_order: Vec<String>,
    /// Optional explicit UI selection handle/range at onset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<String>,
    /// True when the visible context includes remote/VM material (must stay ephemeral).
    #[serde(default)]
    pub ephemeral: bool,
    /// Monotonic client timestamp in milliseconds when this snapshot was captured.
    #[serde(default)]
    pub captured_at_ms: u64,
    /// Extensible Canvas/UI metadata carried transparently.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub extra: Value,
}

/// One sealed, immutable user utterance stored in [`UtteranceRing`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SealedUtterance {
    /// Stable monotonic handle for retrospective quoting.
    pub id: UtteranceId,
    /// Verbatim user transcript text (never assistant text or paraphrase).
    pub text: String,
    /// Provider active when this utterance was captured.
    pub provider: VoiceProviderKind,
    /// Why this utterance closed.
    pub close_reason: UtteranceCloseReason,
    /// Visible UI context captured at speech onset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onset_context: Option<OnsetContext>,
    /// Monotonic session clock timestamp (ms) when sealed.
    pub sealed_at_ms: u64,
    /// Provenance flag for remote/ephemeral privacy enforcement.
    pub provenance: UtteranceProvenance,
}

/// A conversational boundary mark ("remember this point").
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UtteranceMark {
    /// Unique mark identifier.
    pub id: MarkId,
    /// Optional human/model-supplied label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Last utterance sealed before this mark (`None` if placed before utterance 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_utterance: Option<UtteranceId>,
    /// Monotonic timestamp (ms) when placed.
    pub created_at_ms: u64,
}

/// A named register saving a resolved set of utterance handles ("remember that
/// as the cache idea").
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UtteranceRegister {
    /// Register name.
    pub name: String,
    /// Ordered utterance handles pinned in this register.
    pub ids: Vec<UtteranceId>,
    /// Monotonic timestamp (ms) when saved.
    pub saved_at_ms: u64,
}

/// Bounded retention configuration for [`UtteranceRing`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UtteranceRingLimits {
    /// Maximum sealed utterances retained in the ring.
    pub max_utterances: usize,
    /// Maximum total UTF-8 characters across retained utterances.
    pub max_total_chars: usize,
    /// Maximum retained conversational marks.
    pub max_marks: usize,
    /// Maximum retained named registers.
    pub max_registers: usize,
}

impl Default for UtteranceRingLimits {
    fn default() -> Self {
        Self {
            max_utterances: 64,
            max_total_chars: 32_768,
            max_marks: 32,
            max_registers: 32,
        }
    }
}

/// Query selecting one or more sealed user utterances by handle, range, mark,
/// register, or recency.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UtteranceSpanQuery {
    /// Explicit ordered list of utterance handles.
    Ids {
        /// Utterance handles in desired output order.
        ids: Vec<UtteranceId>,
    },
    /// Inclusive monotonic range `start..=end`.
    Range {
        /// First utterance handle (inclusive).
        start: UtteranceId,
        /// Last utterance handle (inclusive).
        end: UtteranceId,
    },
    /// All utterances sealed strictly after a mark, optionally excluding the
    /// newest `exclude_latest` utterances (e.g. `1` to drop the retrieval request).
    SinceMark {
        /// Exact mark id (takes precedence if supplied).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mark_id: Option<MarkId>,
        /// Optional mark name (if `mark_id` is absent).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mark_name: Option<String>,
        /// Number of trailing utterances to exclude (for example, the retrieval
        /// instruction itself).
        #[serde(default)]
        exclude_latest: usize,
    },
    /// Previously saved named register.
    Register {
        /// Register name.
        name: String,
    },
    /// Most recent `count` sealed utterances after skipping `exclude_latest`
    /// trailing utterances.
    Latest {
        /// Number of utterances to select.
        count: usize,
        /// Number of trailing utterances to skip (e.g. current command).
        #[serde(default)]
        exclude_latest: usize,
    },
}

/// One verbatim utterance entry returned by controller-side span resolution.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResolvedUtteranceQuote {
    /// Authoritative handle id.
    pub id: UtteranceId,
    /// Exact verbatim user text copied from [`UtteranceRing`].
    pub text: String,
    /// Monotonic timestamp (ms) when sealed.
    pub sealed_at_ms: u64,
    /// Provider active when captured.
    pub provider: VoiceProviderKind,
    /// Provenance boundary of this utterance.
    pub provenance: UtteranceProvenance,
}

/// Authoritative resolution of an [`UtteranceSpanQuery`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResolvedUtteranceSpan {
    /// Ordered resolved handles.
    pub ids: Vec<UtteranceId>,
    /// Per-utterance verbatim entries in exact order.
    pub quotes: Vec<ResolvedUtteranceQuote>,
    /// Verbatim joined text (`" "` separator) copied directly from the ring.
    pub combined_verbatim_text: String,
    /// True if any contributing utterance carried remote/mixed provenance.
    pub contains_remote_or_mixed: bool,
}

/// Explicit, non-fabricating lookup errors for retrospective utterance queries.
#[derive(Clone, Debug, Eq, PartialEq, Error, Serialize, Deserialize)]
#[serde(tag = "error_kind", rename_all = "snake_case")]
pub enum UtteranceLookupError {
    /// The requested utterance handle existed earlier but was evicted from the
    /// bounded ring.
    #[error("utterance {id:?} has expired and is no longer in the bounded ring")]
    Expired {
        /// Evicted utterance handle.
        id: UtteranceId,
    },
    /// The requested utterance handle was never issued.
    #[error("utterance {id:?} was not found")]
    NotFound {
        /// Unknown utterance handle.
        id: UtteranceId,
    },
    /// A requested mark existed, but utterances after it were evicted from the
    /// bounded ring.
    #[error("mark `{label}` expired because utterances after it were evicted from the ring")]
    MarkExpired {
        /// Mark name or id description.
        label: String,
    },
    /// Mark was not found.
    #[error("mark `{label}` was not found")]
    MarkNotFound {
        /// Missing mark name or id description.
        label: String,
    },
    /// Register was not found.
    #[error("register `{name}` was not found")]
    RegisterNotFound {
        /// Missing register name.
        name: String,
    },
    /// Query matched multiple candidates ambiguously and requires clarification.
    #[error("ambiguous utterance reference `{reference}`: {candidates} candidates match")]
    Ambiguous {
        /// Offending reference.
        reference: String,
        /// Number of matching candidates.
        candidates: usize,
    },
    /// Query was syntactically invalid or resolved to zero utterances.
    #[error("utterance span resolved to empty: {reason}")]
    EmptySpan {
        /// Human-readable explanation.
        reason: String,
    },
}

/// Compact metadata summary of one retained utterance for model inspection.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UtteranceListEntry {
    /// Utterance handle id.
    pub id: UtteranceId,
    /// Verbatim text (possibly truncated preview if requested).
    pub text: String,
    /// Character length of the full verbatim utterance.
    pub char_len: usize,
    /// Sealed timestamp in milliseconds.
    pub sealed_at_ms: u64,
    /// Provider active when captured.
    pub provider: VoiceProviderKind,
    /// Provenance boundary.
    pub provenance: UtteranceProvenance,
}

/// Bounded retrospective ring buffer of sealed user-only utterances, marks,
/// and named registers.
#[derive(Clone, Debug)]
pub struct UtteranceRing {
    limits: UtteranceRingLimits,
    next_id: u64,
    next_mark_id: u64,
    evicted_through: Option<UtteranceId>,
    utterances: VecDeque<SealedUtterance>,
    total_chars: usize,
    marks: VecDeque<UtteranceMark>,
    registers: HashMap<String, UtteranceRegister>,
    register_order: VecDeque<String>,
}

impl Default for UtteranceRing {
    fn default() -> Self {
        Self::new(UtteranceRingLimits::default())
    }
}

impl UtteranceRing {
    /// Create an empty ring bounded by `limits`.
    #[must_use]
    pub fn new(limits: UtteranceRingLimits) -> Self {
        Self {
            limits,
            next_id: 1,
            next_mark_id: 1,
            evicted_through: None,
            utterances: VecDeque::new(),
            total_chars: 0,
            marks: VecDeque::new(),
            registers: HashMap::new(),
            register_order: VecDeque::new(),
        }
    }

    /// Configured retention limits.
    #[must_use]
    pub const fn limits(&self) -> UtteranceRingLimits {
        self.limits
    }

    /// Number of currently retained sealed utterances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.utterances.len()
    }

    /// Whether the ring currently holds zero utterances.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.utterances.is_empty()
    }

    /// Total UTF-8 characters across retained utterances.
    #[must_use]
    pub const fn total_chars(&self) -> usize {
        self.total_chars
    }

    /// Highest utterance handle evicted so far, if any.
    #[must_use]
    pub const fn evicted_through(&self) -> Option<UtteranceId> {
        self.evicted_through
    }

    /// Most recently sealed utterance id, if any.
    #[must_use]
    pub fn latest_id(&self) -> Option<UtteranceId> {
        self.utterances.back().map(|u| u.id)
    }

    /// Seal a new verbatim user utterance into the ring, enforcing bounded
    /// count and character budgets. Returns `None` if `text` is blank.
    pub fn seal(
        &mut self,
        text: &str,
        provider: VoiceProviderKind,
        close_reason: UtteranceCloseReason,
        onset_context: Option<OnsetContext>,
        sealed_at_ms: u64,
    ) -> Option<SealedUtterance> {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.limits.max_utterances == 0 || self.limits.max_total_chars == 0
        {
            return None;
        }

        let provenance = if onset_context.as_ref().is_some_and(|ctx| ctx.ephemeral) {
            UtteranceProvenance::MixedOrRemoteContext
        } else {
            UtteranceProvenance::LocalSpeech
        };

        let bounded: String = trimmed.chars().take(self.limits.max_total_chars).collect();
        let char_len = bounded.chars().count();

        let id = UtteranceId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        let utterance = SealedUtterance {
            id,
            text: bounded,
            provider,
            close_reason,
            onset_context,
            sealed_at_ms,
            provenance,
        };

        self.utterances.push_back(utterance.clone());
        self.total_chars = self.total_chars.saturating_add(char_len);
        self.evict_excess();
        Some(utterance)
    }

    /// Look up one utterance by handle. Distinguishes evicted (`Expired`) from
    /// never-issued (`NotFound`).
    ///
    /// # Errors
    /// Returns [`UtteranceLookupError::Expired`] or [`UtteranceLookupError::NotFound`].
    pub fn get(&self, id: UtteranceId) -> Result<&SealedUtterance, UtteranceLookupError> {
        if let Some(found) = self.utterances.iter().find(|u| u.id == id) {
            return Ok(found);
        }
        if self.evicted_through.is_some_and(|e| id <= e) {
            return Err(UtteranceLookupError::Expired { id });
        }
        Err(UtteranceLookupError::NotFound { id })
    }

    /// List retained utterances (most recent `limit`, or all if `limit == 0`).
    #[must_use]
    pub fn list(&self, limit: usize) -> Vec<UtteranceListEntry> {
        let count = if limit == 0 {
            self.utterances.len()
        } else {
            limit.min(self.utterances.len())
        };
        let skip = self.utterances.len().saturating_sub(count);
        self.utterances
            .iter()
            .skip(skip)
            .map(|u| UtteranceListEntry {
                id: u.id,
                text: u.text.clone(),
                char_len: u.text.chars().count(),
                sealed_at_ms: u.sealed_at_ms,
                provider: u.provider,
                provenance: u.provenance,
            })
            .collect()
    }

    /// Place a conversational mark at the current utterance boundary.
    pub fn set_mark(&mut self, name: Option<String>, now_ms: u64) -> UtteranceMark {
        let id = MarkId(self.next_mark_id);
        self.next_mark_id = self.next_mark_id.saturating_add(1);
        let cleaned_name = name
            .map(|n| n.trim().to_owned())
            .filter(|n| !n.is_empty());
        let mark = UtteranceMark {
            id,
            name: cleaned_name,
            after_utterance: self.latest_id().or(self.evicted_through),
            created_at_ms: now_ms,
        };
        if self.limits.max_marks > 0 {
            while self.marks.len() >= self.limits.max_marks {
                let _ = self.marks.pop_front();
            }
            self.marks.push_back(mark.clone());
        }
        mark
    }

    /// Inspect all currently retained marks.
    #[must_use]
    pub fn marks(&self) -> Vec<UtteranceMark> {
        self.marks.iter().cloned().collect()
    }

    /// Save a resolved utterance span into a named register.
    ///
    /// # Errors
    /// Returns [`UtteranceLookupError`] if `name` is blank or `query` fails to
    /// resolve cleanly.
    pub fn save_register(
        &mut self,
        name: impl Into<String>,
        query: &UtteranceSpanQuery,
        now_ms: u64,
    ) -> Result<UtteranceRegister, UtteranceLookupError> {
        let name = name.into().trim().to_owned();
        if name.is_empty() {
            return Err(UtteranceLookupError::EmptySpan {
                reason: "register name must not be empty".to_owned(),
            });
        }
        let resolved = self.resolve(query)?;
        let reg = UtteranceRegister {
            name: name.clone(),
            ids: resolved.ids,
            saved_at_ms: now_ms,
        };
        if self.limits.max_registers > 0 {
            if !self.registers.contains_key(&name) {
                while self.registers.len() >= self.limits.max_registers {
                    if let Some(oldest) = self.register_order.pop_front() {
                        let _ = self.registers.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.register_order.push_back(name.clone());
            }
            let _ = self.registers.insert(name, reg.clone());
        }
        Ok(reg)
    }

    /// Resolve a retrospective [`UtteranceSpanQuery`] strictly against retained
    /// verbatim user utterances.
    ///
    /// # Errors
    /// Returns an explicit [`UtteranceLookupError`] whenever any referenced
    /// utterance or mark is expired, missing, ambiguous, or empty.
    pub fn resolve(
        &self,
        query: &UtteranceSpanQuery,
    ) -> Result<ResolvedUtteranceSpan, UtteranceLookupError> {
        match query {
            UtteranceSpanQuery::Ids { ids } => {
                if ids.is_empty() {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: "no utterance ids specified".to_owned(),
                    });
                }
                let mut selected = Vec::with_capacity(ids.len());
                for &id in ids {
                    selected.push(self.get(id)?);
                }
                Ok(build_resolved_span(&selected))
            }
            UtteranceSpanQuery::Range { start, end } => {
                if start > end {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: format!("range start {} exceeds end {}", start.0, end.0),
                    });
                }
                let mut selected = Vec::new();
                let mut cur = start.0;
                while cur <= end.0 {
                    selected.push(self.get(UtteranceId(cur))?);
                    let Some(next) = cur.checked_add(1) else {
                        break;
                    };
                    cur = next;
                }
                if selected.is_empty() {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: "range contained no utterances".to_owned(),
                    });
                }
                Ok(build_resolved_span(&selected))
            }
            UtteranceSpanQuery::SinceMark {
                mark_id,
                mark_name,
                exclude_latest,
            } => {
                let mark = self.find_mark(*mark_id, mark_name.as_deref())?;
                let first_after = match mark.after_utterance {
                    Some(prev) => UtteranceId(prev.0.saturating_add(1)),
                    None => UtteranceId(1),
                };
                if self.evicted_through.is_some_and(|e| e >= first_after) {
                    let label = mark
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("mark#{}", mark.id.0));
                    return Err(UtteranceLookupError::MarkExpired { label });
                }

                let mut selected: Vec<&SealedUtterance> = self
                    .utterances
                    .iter()
                    .filter(|u| u.id >= first_after)
                    .collect();
                let keep = selected.len().saturating_sub(*exclude_latest);
                selected.truncate(keep);
                if selected.is_empty() {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: "no utterances available after mark with requested exclusions"
                            .to_owned(),
                    });
                }
                Ok(build_resolved_span(&selected))
            }
            UtteranceSpanQuery::Register { name } => {
                let reg = self.registers.get(name.trim()).ok_or_else(|| {
                    UtteranceLookupError::RegisterNotFound {
                        name: name.clone(),
                    }
                })?;
                let mut selected = Vec::with_capacity(reg.ids.len());
                for &id in &reg.ids {
                    selected.push(self.get(id)?);
                }
                if selected.is_empty() {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: format!("register `{name}` is empty"),
                    });
                }
                Ok(build_resolved_span(&selected))
            }
            UtteranceSpanQuery::Latest {
                count,
                exclude_latest,
            } => {
                if *count == 0 {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: "count must be at least 1".to_owned(),
                    });
                }
                let available = self.utterances.len().saturating_sub(*exclude_latest);
                if available == 0 {
                    return Err(UtteranceLookupError::EmptySpan {
                        reason: "no retained utterances match latest query".to_owned(),
                    });
                }
                let take = (*count).min(available);
                let start = available.saturating_sub(take);
                let selected: Vec<&SealedUtterance> =
                    self.utterances.iter().skip(start).take(take).collect();
                Ok(build_resolved_span(&selected))
            }
        }
    }

    /// Purge all utterances and marks tagged with [`UtteranceProvenance::MixedOrRemoteContext`],
    /// e.g. when detaching from a remote VM host so zero VM material remains.
    pub fn purge_remote_material(&mut self) -> usize {
        let mut removed = 0usize;
        let mut retained = VecDeque::with_capacity(self.utterances.len());
        let mut new_chars = 0usize;
        for u in self.utterances.drain(..) {
            if u.provenance == UtteranceProvenance::MixedOrRemoteContext {
                removed = removed.saturating_add(1);
                self.evicted_through = Some(match self.evicted_through {
                    Some(prev) => prev.max(u.id),
                    None => u.id,
                });
            } else {
                new_chars = new_chars.saturating_add(u.text.chars().count());
                retained.push_back(u);
            }
        }
        self.utterances = retained;
        self.total_chars = new_chars;
        removed
    }

    fn find_mark(
        &self,
        mark_id: Option<MarkId>,
        mark_name: Option<&str>,
    ) -> Result<&UtteranceMark, UtteranceLookupError> {
        if let Some(id) = mark_id {
            return self
                .marks
                .iter()
                .find(|m| m.id == id)
                .ok_or_else(|| UtteranceLookupError::MarkNotFound {
                    label: format!("mark#{}", id.0),
                });
        }
        if let Some(name) = mark_name.map(str::trim).filter(|n| !n.is_empty()) {
            let matches: Vec<&UtteranceMark> = self
                .marks
                .iter()
                .filter(|m| m.name.as_deref() == Some(name))
                .collect();
            return match matches.as_slice() {
                [] => Err(UtteranceLookupError::MarkNotFound {
                    label: name.to_owned(),
                }),
                [single] => Ok(single),
                many => Err(UtteranceLookupError::Ambiguous {
                    reference: name.to_owned(),
                    candidates: many.len(),
                }),
            };
        }
        // Unnamed lookup selects the single most recent mark, if any exists.
        self.marks
            .back()
            .ok_or_else(|| UtteranceLookupError::MarkNotFound {
                label: "latest".to_owned(),
            })
    }

    fn evict_excess(&mut self) {
        while self.utterances.len() > self.limits.max_utterances
            || (self.total_chars > self.limits.max_total_chars && self.utterances.len() > 1)
        {
            if let Some(dropped) = self.utterances.pop_front() {
                self.total_chars = self
                    .total_chars
                    .saturating_sub(dropped.text.chars().count());
                self.evicted_through = Some(match self.evicted_through {
                    Some(prev) => prev.max(dropped.id),
                    None => dropped.id,
                });
            } else {
                break;
            }
        }
    }
}

fn build_resolved_span(selected: &[&SealedUtterance]) -> ResolvedUtteranceSpan {
    let mut ids = Vec::with_capacity(selected.len());
    let mut quotes = Vec::with_capacity(selected.len());
    let mut parts = Vec::with_capacity(selected.len());
    let mut contains_remote_or_mixed = false;

    for u in selected {
        ids.push(u.id);
        parts.push(u.text.as_str());
        if u.provenance == UtteranceProvenance::MixedOrRemoteContext {
            contains_remote_or_mixed = true;
        }
        quotes.push(ResolvedUtteranceQuote {
            id: u.id,
            text: u.text.clone(),
            sealed_at_ms: u.sealed_at_ms,
            provider: u.provider,
            provenance: u.provenance,
        });
    }

    ResolvedUtteranceSpan {
        ids,
        quotes,
        combined_verbatim_text: parts.join(" "),
        contains_remote_or_mixed,
    }
}

// =============================================================================
// Provider-neutral UtteranceAssembler (mirrors rig-core::live::Utterances)
// =============================================================================

/// Provider-neutral caller utterance assembler that enforces `CaptionAdmission`
/// (rejecting late fragments outside the post-speech grace window) and seals
/// utterances on quiet/deadline/next-speech/substantive-reply/session-close
/// even when a provider drops a `done: true` final transcript.
#[derive(Clone, Debug)]
pub struct UtteranceAssembler {
    config: Utterances,
    ever_marked: bool,
    stopped: bool,
    speaking: bool,
    last_ended_track: Option<TrackAt>,
    ended_at_session: Option<Duration>,
    last_fragment_session: Option<Duration>,
    fragments: Vec<String>,
    pending_onset: Option<OnsetContext>,
}

impl Default for UtteranceAssembler {
    fn default() -> Self {
        Self::new(Utterances::default())
    }
}

impl UtteranceAssembler {
    /// Create a fresh assembler governed by `config`.
    #[must_use]
    pub fn new(config: Utterances) -> Self {
        Self {
            config,
            ever_marked: false,
            stopped: false,
            speaking: false,
            last_ended_track: None,
            ended_at_session: None,
            last_fragment_session: None,
            fragments: Vec::new(),
            pending_onset: None,
        }
    }

    /// Configured utterance assembly policy.
    #[must_use]
    pub const fn config(&self) -> Utterances {
        self.config
    }

    /// Next deadline at which [`Self::on_tick`] will seal an open utterance.
    #[must_use]
    pub fn next_close(&self) -> Option<(Duration, UtteranceCloseReason)> {
        let ended = self.ended_at_session?;
        if self.speaking || self.fragments.is_empty() {
            return None;
        }
        let quiet_base = self
            .last_fragment_session
            .map_or(ended, |frag| frag.max(ended));
        let quiet_at = quiet_base.saturating_add(self.config.quiet);
        let deadline_at = ended.saturating_add(self.config.deadline_after_end);
        if deadline_at <= quiet_at {
            Some((deadline_at, UtteranceCloseReason::Deadline))
        } else {
            Some((quiet_at, UtteranceCloseReason::Quiet))
        }
    }

    /// Capture an [`OnsetContext`] for the currently open or imminent utterance.
    pub fn set_onset_context(&mut self, context: OnsetContext) {
        if self.pending_onset.is_none() || self.fragments.is_empty() {
            self.pending_onset = Some(context);
        }
    }

    /// Process a local VAD [`Activity`] mark at session time `now` and audio
    /// track position `track_at`.
    pub fn on_activity(
        &mut self,
        now: Duration,
        track_at: TrackAt,
        activity: Activity,
        onset_snapshot: Option<OnsetContext>,
    ) -> Vec<(String, UtteranceCloseReason, Option<OnsetContext>)> {
        let mut closed = Vec::new();
        if let Some(due) = self.on_tick(now) {
            closed.push(due);
        }
        match activity {
            Activity::Started => {
                if self.config.close_on_next_speech
                    && self.has_open_utterance()
                    && let Some(prev) = self.finish(UtteranceCloseReason::NextSpeech)
                {
                    closed.push(prev);
                }
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = true;
                self.last_ended_track = None;
                self.ended_at_session = None;
                self.last_fragment_session = None;
                if let Some(ctx) = onset_snapshot {
                    self.pending_onset = Some(ctx);
                }
            }
            Activity::Ended => {
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = false;
                self.last_ended_track = Some(track_at);
                self.ended_at_session = Some(now);
            }
            Activity::EndedAt(explicit_track) => {
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = false;
                self.last_ended_track = Some(explicit_track);
                self.ended_at_session = Some(now);
            }
            Activity::Stopped => {
                self.stopped = true;
                self.speaking = false;
                if !self.fragments.is_empty() && self.ended_at_session.is_none() {
                    self.ended_at_session = Some(now);
                }
            }
            Activity::Lagging { .. } => {}
        }
        closed
    }

    /// Process an inbound user caption (`Heard { text, done }`) at session time
    /// `now` and input track position `track_at`.
    ///
    /// Returns `(admitted, closed_utterances)`.
    pub fn on_caption(
        &mut self,
        now: Duration,
        track_at: TrackAt,
        text: &str,
        done: bool,
        fallback_onset: Option<OnsetContext>,
    ) -> (bool, Vec<(String, UtteranceCloseReason, Option<OnsetContext>)>) {
        let mut closed = Vec::new();
        if let Some(due) = self.on_tick(now) {
            closed.push(due);
        }

        let admitted = match self.config.admission {
            CaptionAdmission::Every => true,
            CaptionAdmission::Heard { after_end } => {
                if !self.ever_marked || self.stopped || self.speaking {
                    true
                } else {
                    self.last_ended_track
                        .is_some_and(|end| track_at.0 <= end.0.saturating_add(after_end))
                }
            }
        };

        if admitted {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                if self.pending_onset.is_none() {
                    self.pending_onset = fallback_onset;
                }
                if done {
                    self.fragments.clear();
                    self.fragments.push(trimmed.to_owned());
                    self.last_fragment_session = Some(now);
                    if !self.speaking
                        && let Some(sealed) = self.finish(UtteranceCloseReason::ProviderFinal)
                    {
                        closed.push(sealed);
                    } else if !self.speaking && self.ended_at_session.is_none() {
                        self.ended_at_session = Some(now);
                    }
                } else {
                    self.fragments.push(trimmed.to_owned());
                    self.last_fragment_session = Some(now);
                    if !self.speaking && self.ended_at_session.is_none() {
                        self.ended_at_session = Some(now);
                    }
                }
            }
        }

        (admitted, closed)
    }

    /// Advance deadlines at session time `now`.
    pub fn on_tick(
        &mut self,
        now: Duration,
    ) -> Option<(String, UtteranceCloseReason, Option<OnsetContext>)> {
        let (_, why) = self.next_close().filter(|(at, _)| now >= *at)?;
        self.finish(why)
    }

    /// Close any open utterance when a substantive assistant reply starts.
    pub fn on_substantive_reply(
        &mut self,
    ) -> Option<(String, UtteranceCloseReason, Option<OnsetContext>)> {
        if self.config.close_on_substantive_reply && self.has_open_utterance() {
            return self.finish(UtteranceCloseReason::Reply);
        }
        None
    }

    /// Close any open utterance when the live session closes or switches.
    pub fn on_session_close(
        &mut self,
    ) -> Option<(String, UtteranceCloseReason, Option<OnsetContext>)> {
        if self.has_open_utterance() {
            return self.finish(UtteranceCloseReason::Session);
        }
        None
    }

    /// Take and clear the pending onset snapshot (used when `GptLive` seals an
    /// utterance natively via `LiveEvent::PersonSaid`).
    pub fn take_onset_context(&mut self) -> Option<OnsetContext> {
        self.pending_onset.take()
    }

    /// Clear fragments without emitting (used when `GptLive`'s built-in
    /// `UtteranceTracker` already emitted `PersonSaid`).
    pub fn clear_fragments(&mut self) {
        self.fragments.clear();
        self.ended_at_session = None;
        self.last_fragment_session = None;
    }

    fn has_open_utterance(&self) -> bool {
        self.ended_at_session.is_some() || !self.fragments.is_empty()
    }

    fn finish(
        &mut self,
        why: UtteranceCloseReason,
    ) -> Option<(String, UtteranceCloseReason, Option<OnsetContext>)> {
        self.ended_at_session = None;
        self.last_fragment_session = None;
        let onset = self.pending_onset.take();
        let joined = self.fragments.drain(..).collect::<Vec<_>>().join(" ");
        (!joined.is_empty()).then_some((joined, why, onset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_registers_and_exclusions_resolve_verbatim_spans() {
        let mut ring = UtteranceRing::default();

        let u1 = ring
            .seal(
                "Changing the scale factor leaves stale textures in the cache.",
                VoiceProviderKind::GptLive,
                UtteranceCloseReason::Quiet,
                None,
                100,
            )
            .unwrap();
        let mark = ring.set_mark(Some("cache_idea".to_owned()), 150);
        let u2 = ring
            .seal(
                "We should invalidate the atlas when DPI changes.",
                VoiceProviderKind::GptLive,
                UtteranceCloseReason::Quiet,
                None,
                200,
            )
            .unwrap();
        let u3 = ring
            .seal(
                "Also add a regression test for 2x scale.",
                VoiceProviderKind::GeminiLive,
                UtteranceCloseReason::ProviderFinal,
                None,
                300,
            )
            .unwrap();
        // Simulated retrieval request utterance that must be excluded.
        let _u4 = ring
            .seal(
                "Put everything I said since the mark except this sentence into a draft.",
                VoiceProviderKind::GrokVoice,
                UtteranceCloseReason::Quiet,
                None,
                400,
            )
            .unwrap();

        let span = ring
            .resolve(&UtteranceSpanQuery::SinceMark {
                mark_id: Some(mark.id),
                mark_name: None,
                exclude_latest: 1,
            })
            .unwrap();
        assert_eq!(span.ids, vec![u2.id, u3.id]);
        assert_eq!(
            span.combined_verbatim_text,
            "We should invalidate the atlas when DPI changes. Also add a regression test for 2x scale."
        );

        let reg = ring
            .save_register(
                "cache_plan",
                &UtteranceSpanQuery::Ids {
                    ids: vec![u1.id, u2.id],
                },
                450,
            )
            .unwrap();
        assert_eq!(reg.ids, vec![u1.id, u2.id]);
        let from_reg = ring
            .resolve(&UtteranceSpanQuery::Register {
                name: "cache_plan".to_owned(),
            })
            .unwrap();
        assert_eq!(from_reg.ids, vec![u1.id, u2.id]);
    }

    #[test]
    fn evicted_utterances_and_expired_marks_never_fabricate_text() {
        let mut ring = UtteranceRing::new(UtteranceRingLimits {
            max_utterances: 2,
            max_total_chars: 1_000,
            max_marks: 4,
            max_registers: 4,
        });

        let mark = ring.set_mark(Some("start".to_owned()), 10);
        let u1 = ring
            .seal("first", VoiceProviderKind::OpenAiRealtime, UtteranceCloseReason::Quiet, None, 20)
            .unwrap();
        let _u2 = ring
            .seal("second", VoiceProviderKind::OpenAiRealtime, UtteranceCloseReason::Quiet, None, 30)
            .unwrap();
        let u3 = ring
            .seal("third", VoiceProviderKind::OpenAiRealtime, UtteranceCloseReason::Quiet, None, 40)
            .unwrap();

        assert_eq!(ring.len(), 2);
        assert_eq!(ring.get(u1.id), Err(UtteranceLookupError::Expired { id: u1.id }));
        assert_eq!(
            ring.get(UtteranceId(99)),
            Err(UtteranceLookupError::NotFound {
                id: UtteranceId(99)
            })
        );
        assert_eq!(
            ring.resolve(&UtteranceSpanQuery::SinceMark {
                mark_id: Some(mark.id),
                mark_name: None,
                exclude_latest: 0,
            }),
            Err(UtteranceLookupError::MarkExpired {
                label: "start".to_owned()
            })
        );
        assert_eq!(ring.get(u3.id).unwrap().text, "third");
    }

    #[test]
    fn ambiguous_mark_names_require_clarification() {
        let mut ring = UtteranceRing::default();
        let _m1 = ring.set_mark(Some("bug".to_owned()), 10);
        let _ = ring.seal("alpha", VoiceProviderKind::GptLive, UtteranceCloseReason::Quiet, None, 20);
        let _m2 = ring.set_mark(Some("bug".to_owned()), 30);
        let _ = ring.seal("beta", VoiceProviderKind::GptLive, UtteranceCloseReason::Quiet, None, 40);

        let err = ring
            .resolve(&UtteranceSpanQuery::SinceMark {
                mark_id: None,
                mark_name: Some("bug".to_owned()),
                exclude_latest: 0,
            })
            .unwrap_err();
        assert_eq!(
            err,
            UtteranceLookupError::Ambiguous {
                reference: "bug".to_owned(),
                candidates: 2,
            }
        );
    }

    #[test]
    fn assembler_handles_missing_finals_and_rejects_late_fragments() {
        let cfg = Utterances {
            admission: CaptionAdmission::Heard {
                after_end: Duration::from_millis(500),
            },
            quiet: Duration::from_millis(300),
            deadline_after_end: Duration::from_millis(1_000),
            close_on_next_speech: true,
            close_on_substantive_reply: true,
        };
        let mut asm = UtteranceAssembler::new(cfg);

        // Start speaking at t=0, partial fragments arrive, provider never sends done=true.
        assert!(
            asm.on_activity(Duration::ZERO, TrackAt(Duration::ZERO), Activity::Started, None)
                .is_empty()
        );
        let (admitted1, closed1) = asm.on_caption(
            Duration::from_millis(100),
            TrackAt(Duration::from_millis(100)),
            "stale textures",
            false,
            None,
        );
        assert!(admitted1);
        assert!(closed1.is_empty());

        // Speech ends at t=400ms.
        assert!(
            asm.on_activity(
                Duration::from_millis(400),
                TrackAt(Duration::from_millis(400)),
                Activity::EndedAt(TrackAt(Duration::from_millis(400))),
                None
            )
            .is_empty()
        );

        // Within grace window (500ms after end): admitted.
        let (admitted2, _) = asm.on_caption(
            Duration::from_millis(600),
            TrackAt(Duration::from_millis(600)),
            "in the cache",
            false,
            None,
        );
        assert!(admitted2);

        // Quiet period elapses (600 + 300 = 900ms): seals without a `done: true` final!
        let sealed = asm
            .on_tick(Duration::from_millis(900))
            .expect("missing-final utterance must seal on quiet deadline");
        assert_eq!(sealed.0, "stale textures in the cache");
        assert_eq!(sealed.1, UtteranceCloseReason::Quiet);

        // Late fragment outside grace window (400 + 500 = 900ms < 1200ms): rejected!
        let (admitted_late, closed_late) = asm.on_caption(
            Duration::from_millis(1_200),
            TrackAt(Duration::from_millis(1_200)),
            "spurious echo",
            false,
            None,
        );
        assert!(!admitted_late);
        assert!(closed_late.is_empty());
    }

    #[test]
    fn remote_material_purge_clears_ephemeral_utterances() {
        let mut ring = UtteranceRing::default();
        let local_ctx = OnsetContext {
            host: Some("local".to_owned()),
            ephemeral: false,
            ..OnsetContext::default()
        };
        let vm_ctx = OnsetContext {
            host: Some("vm-box2".to_owned()),
            ephemeral: true,
            ..OnsetContext::default()
        };
        let u_local = ring
            .seal("local thought", VoiceProviderKind::GptLive, UtteranceCloseReason::Quiet, Some(local_ctx), 10)
            .unwrap();
        let u_vm = ring
            .seal("vm secret prompt", VoiceProviderKind::GptLive, UtteranceCloseReason::Quiet, Some(vm_ctx), 20)
            .unwrap();

        assert_eq!(ring.purge_remote_material(), 1);
        assert_eq!(ring.get(u_local.id).unwrap().text, "local thought");
        assert_eq!(ring.get(u_vm.id), Err(UtteranceLookupError::Expired { id: u_vm.id }));
    }
}

//! One model's row as models.dev spells it, plus the facts rig adds under
//! `rig`, and how a row becomes a [`ModelSpec`].

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::details::{
    CostDetails, CostTier, Interleaved, Mode, ModelDetails, ProviderOverride, Rates, Tier,
};
use super::spec::{
    CacheSupport, ChatTools, Compat, Modalities, ModelSpec, Pricing, ReasoningSupport, Sampling,
};
use crate::completion::{CacheRetention, Effort};
use crate::json_utils::struct_fields;
use crate::providers::registry::{Format, ProviderId};

/// A models.dev model row, every field models.dev publishes but its `id`,
/// which is the row's key. Every field is optional, so an override row
/// names only what it changes.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(super) struct Row {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    family: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    canonical_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_options: Option<Vec<ReasoningOption>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured_output: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    attachment: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    interleaved: Option<Interleaved>,
    #[serde(skip_serializing_if = "Option::is_none")]
    modalities: Option<RowModalities>,
    #[serde(default, skip_serializing_if = "is_default")]
    limit: Limit,
    #[serde(default, skip_serializing_if = "is_default")]
    cost: Cost,
    #[serde(skip_serializing_if = "Option::is_none")]
    knowledge: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_updated: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    open_weights: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<ProviderOverride>,
    #[serde(skip_serializing_if = "Option::is_none")]
    experimental: Option<Experimental>,
    #[serde(default, skip_serializing_if = "is_default")]
    rig: Facts,
}

/// A row's `experimental` features: the service modes it is offered in.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
struct Experimental {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    modes: BTreeMap<String, Mode>,
}

/// One entry of `reasoning_options`: `effort` with its `values`,
/// `budget_tokens` with its `min` and `max`, or `toggle`.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct ReasoningOption {
    #[serde(rename = "type")]
    kind: OptionKind,
    #[serde(default, skip_serializing_if = "EffortValues::is_empty")]
    values: EffortValues,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OptionKind {
    Effort,
    Toggle,
    BudgetTokens,
    Other,
}

impl Serialize for OptionKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let s = match self {
            Self::Effort => "effort",
            Self::Toggle => "toggle",
            Self::BudgetTokens => "budget_tokens",
            Self::Other => "",
        };
        serializer.serialize_str(s)
    }
}

impl<'de> Deserialize<'de> for OptionKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = OptionKind;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a reasoning option type string")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "effort" => OptionKind::Effort,
                    "toggle" => OptionKind::Toggle,
                    "budget_tokens" => OptionKind::BudgetTokens,
                    _ => OptionKind::Other,
                })
            }
        }
        deserializer.deserialize_str(Visitor)
    }
}

/// Ordered distinct effort levels plus whether `"none"` appeared, stored
/// inline without heap allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EffortValues {
    levels: [Option<Effort>; 6],
    len: u8,
    can_disable: bool,
}

impl EffortValues {
    fn is_empty(&self) -> bool {
        self.len == 0 && !self.can_disable
    }

    fn push_level(&mut self, level: Effort) {
        let count = usize::from(self.len);
        if self
            .levels
            .get(..count)
            .is_some_and(|existing| existing.contains(&Some(level)))
        {
            return;
        }
        if let Some(slot) = self.levels.get_mut(count) {
            *slot = Some(level);
            self.len += 1;
        }
    }

    fn iter_levels(&self) -> impl Iterator<Item = Effort> + '_ {
        self.levels
            .get(..usize::from(self.len))
            .unwrap_or_default()
            .iter()
            .flatten()
            .copied()
    }
}

impl Serialize for EffortValues {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let len = usize::from(self.len) + usize::from(self.can_disable);
        let mut seq = serializer.serialize_seq(Some(len))?;
        if self.can_disable {
            seq.serialize_element("none")?;
        }
        for level in self.iter_levels() {
            seq.serialize_element(level.as_str())?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for EffortValues {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EffortValues;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a list of effort value strings")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = EffortValues::default();
                while let Some(word) = seq.next_element::<Cow<'de, str>>()? {
                    match Effort::named(&word) {
                        Some(level) => out.push_level(level),
                        None => out.can_disable |= word == "none",
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

/// A list of modality names decoded directly into [`Modalities`] without
/// allocating strings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ModalityList {
    modalities: Modalities,
    non_empty: bool,
}

impl ModalityList {
    fn is_empty(&self) -> bool {
        !self.non_empty
    }

    fn from_modalities(modalities: Modalities) -> Self {
        let non_empty = modalities.text
            || modalities.image
            || modalities.audio
            || modalities.video
            || modalities.pdf;
        Self {
            modalities,
            non_empty,
        }
    }
}

impl Serialize for ModalityList {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let m = self.modalities;
        let count = usize::from(m.text)
            + usize::from(m.image)
            + usize::from(m.audio)
            + usize::from(m.video)
            + usize::from(m.pdf);
        let mut seq = serializer.serialize_seq(Some(count))?;
        if m.text {
            seq.serialize_element("text")?;
        }
        if m.image {
            seq.serialize_element("image")?;
        }
        if m.audio {
            seq.serialize_element("audio")?;
        }
        if m.video {
            seq.serialize_element("video")?;
        }
        if m.pdf {
            seq.serialize_element("pdf")?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for ModalityList {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ModalityList;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a list of modality strings")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = ModalityList::default();
                while let Some(word) = seq.next_element::<Cow<'de, str>>()? {
                    out.non_empty = true;
                    match word.as_ref() {
                        "text" => out.modalities.text = true,
                        "image" => out.modalities.image = true,
                        "audio" => out.modalities.audio = true,
                        "video" => out.modalities.video = true,
                        "pdf" => out.modalities.pdf = true,
                        _ => {}
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
struct RowModalities {
    #[serde(default)]
    input: ModalityList,
    #[serde(default, skip_serializing_if = "ModalityList::is_empty")]
    output: ModalityList,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
struct Limit {
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
struct Cost {
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_read: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_write: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_audio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_audio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tiers: Option<Vec<CostTier>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_over_200k: Option<Rates>,
}

/// The facts models.dev does not carry, entered by hand under `rig`.
/// [`Catalog::from_overrides`](super::Catalog::from_overrides) rejects a key
/// it does not name.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
struct Facts {
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Format>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_default: Option<Effort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_control: Option<ReasoningControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache: Option<Vec<CacheRetention>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling: Option<Sampling>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptive_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_off: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mid_conversation_system: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rejects_forced_tool_choice: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    binds_context: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_options: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_tools: Option<ChatTools>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pinned: Option<PinnedSet>,
}

/// Compact bitset of [`Pinned`] keys stored inline without heap allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PinnedSet(u32);

impl PinnedSet {
    const ALL: [Pinned; 32] = [
        Pinned::Name,
        Pinned::Description,
        Pinned::Family,
        Pinned::Type,
        Pinned::CanonicalModelId,
        Pinned::Reasoning,
        Pinned::ReasoningOptions,
        Pinned::ToolCall,
        Pinned::StructuredOutput,
        Pinned::Temperature,
        Pinned::Attachment,
        Pinned::Interleaved,
        Pinned::Modalities,
        Pinned::LimitContext,
        Pinned::LimitInput,
        Pinned::LimitOutput,
        Pinned::CostInput,
        Pinned::CostOutput,
        Pinned::CostCacheRead,
        Pinned::CostCacheWrite,
        Pinned::CostReasoning,
        Pinned::CostInputAudio,
        Pinned::CostOutputAudio,
        Pinned::CostTiers,
        Pinned::CostContextOver200k,
        Pinned::Knowledge,
        Pinned::ReleaseDate,
        Pinned::LastUpdated,
        Pinned::OpenWeights,
        Pinned::Status,
        Pinned::Provider,
        Pinned::Experimental,
    ];

    const fn bit(key: Pinned) -> u32 {
        1u32 << (key as u32)
    }

    fn insert(&mut self, key: Pinned) {
        self.0 |= Self::bit(key);
    }

    pub(super) const fn contains(self, key: Pinned) -> bool {
        (self.0 & Self::bit(key)) != 0
    }

    pub(super) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[cfg(test)]
    pub(super) fn to_vec(self) -> Vec<Pinned> {
        let mut out = Vec::with_capacity(self.0.count_ones() as usize);
        for key in Self::ALL {
            if self.contains(key) {
                out.push(key);
            }
        }
        out
    }
}

impl Serialize for PinnedSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.count_ones() as usize))?;
        for key in Self::ALL {
            if self.contains(key) {
                seq.serialize_element(&key)?;
            }
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for PinnedSet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = PinnedSet;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a list of pinned row keys")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut set = PinnedSet::default();
                while let Some(key) = seq.next_element::<Pinned>()? {
                    set.insert(key);
                }
                Ok(set)
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

/// A row key that rig's review or the generator's joins set, written by
/// `cargo xtask catalog sync` under `rig.pinned`.
/// [`Catalog::with_models_dev`](super::Catalog::with_models_dev) leaves a
/// pinned key as it is, so a refresh from models.dev keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Pinned {
    Name,
    Description,
    Family,
    Type,
    CanonicalModelId,
    Reasoning,
    ReasoningOptions,
    ToolCall,
    StructuredOutput,
    Temperature,
    Attachment,
    Interleaved,
    Modalities,
    #[serde(rename = "limit.context")]
    LimitContext,
    #[serde(rename = "limit.input")]
    LimitInput,
    #[serde(rename = "limit.output")]
    LimitOutput,
    #[serde(rename = "cost.input")]
    CostInput,
    #[serde(rename = "cost.output")]
    CostOutput,
    #[serde(rename = "cost.cache_read")]
    CostCacheRead,
    #[serde(rename = "cost.cache_write")]
    CostCacheWrite,
    #[serde(rename = "cost.reasoning")]
    CostReasoning,
    #[serde(rename = "cost.input_audio")]
    CostInputAudio,
    #[serde(rename = "cost.output_audio")]
    CostOutputAudio,
    #[serde(rename = "cost.tiers")]
    CostTiers,
    #[serde(rename = "cost.context_over_200k")]
    CostContextOver200k,
    Knowledge,
    ReleaseDate,
    LastUpdated,
    OpenWeights,
    Status,
    Provider,
    Experimental,
}

/// What a reasoning row that lists no `reasoning_options` means, entered by
/// hand under `rig`. Without it such a row is unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ReasoningControl {
    /// The catalog does not know which controls the model takes.
    Unknown,
    /// The model's API rejects every reasoning control.
    None,
}

/// Compact metadata stored beside [`ModelSpec`] when a [`Row`] can be
/// reconstructed losslessly from the spec without keeping a duplicate copy
/// of all its strings and maps.
#[derive(Clone, Copy, Debug)]
pub(super) struct CompactRowMeta {
    present: u32,
    temperature: Option<bool>,
    rig_format: Option<Format>,
    rig_reasoning_control: Option<ReasoningControl>,
    pinned: Option<PinnedSet>,
}

const P_NAME: u32 = 1 << 0;
const P_REASONING: u32 = 1 << 1;
const P_REASONING_OPTIONS: u32 = 1 << 2;
const P_TOOL_CALL: u32 = 1 << 3;
const P_STRUCTURED_OUTPUT: u32 = 1 << 4;
const P_MODALITIES: u32 = 1 << 5;
const P_MODALITIES_INPUT: u32 = 1 << 6;
const P_MODALITIES_OUTPUT: u32 = 1 << 7;
const P_STATUS_ACTIVE: u32 = 1 << 8;
const P_RIG_SAMPLING: u32 = 1 << 9;
const P_RIG_ADAPTIVE_THINKING: u32 = 1 << 10;
const P_RIG_MID_CONV_SYSTEM: u32 = 1 << 11;
const P_RIG_REJECTS_FORCED: u32 = 1 << 12;
const P_RIG_BINDS_CONTEXT: u32 = 1 << 13;
const P_RIG_PROMPT_CACHE_OPTS: u32 = 1 << 14;
const P_RIG_PREFILL: u32 = 1 << 15;
const P_RIG_CACHE_EMPTY: u32 = 1 << 16;
const P_COST_TIERS_EMPTY: u32 = 1 << 17;
const P_EXPERIMENTAL_EMPTY: u32 = 1 << 18;

/// The row state stored beside a [`ModelSpec`] in a [`Catalog`](super::Catalog).
#[derive(Clone, Debug)]
pub(super) enum EntryRow {
    /// Losslessly reconstructible from the sibling [`ModelSpec`] plus inline metadata.
    Compact(CompactRowMeta),
    /// Full row kept for sparse overrides or rows with fields not represented in [`ModelSpec`].
    Full(std::sync::Arc<Row>),
}

impl EntryRow {
    #[cfg(test)]
    pub(super) fn pinned(&self) -> Vec<Pinned> {
        match self {
            Self::Compact(meta) => meta.pinned.unwrap_or_default().to_vec(),
            Self::Full(row) => row.pinned_set().to_vec(),
        }
    }

    pub(super) fn pinned_set(&self) -> PinnedSet {
        match self {
            Self::Compact(meta) => meta.pinned.unwrap_or_default(),
            Self::Full(row) => row.pinned_set(),
        }
    }

    pub(super) fn to_row(&self, spec: &ModelSpec) -> Row {
        match self {
            Self::Full(row) => Row::clone(row),
            Self::Compact(meta) => Row::from_spec_and_meta(spec, *meta),
        }
    }
}

impl Row {
    /// The row that builds `spec` again: every fact the spec knows, set
    /// explicitly, so laid over another row it replaces that row's value.
    pub(super) fn from_spec(spec: &ModelSpec) -> Row {
        let reasoning = &spec.reasoning;
        let reasoning_options = reasoning.supported().then(|| {
            let mut options = Vec::new();
            let levels = reasoning.levels().unwrap_or_default();
            if !levels.is_empty() {
                let mut values = EffortValues::default();
                for &level in levels {
                    values.push_level(level);
                }
                options.push(ReasoningOption {
                    kind: OptionKind::Effort,
                    values,
                    min: None,
                    max: None,
                });
            }
            if reasoning.can_disable() == Some(true) {
                options.push(ReasoningOption {
                    kind: OptionKind::Toggle,
                    values: EffortValues::default(),
                    min: None,
                    max: None,
                });
            }
            if let Some(budget) = reasoning.budget() {
                options.push(ReasoningOption {
                    kind: OptionKind::BudgetTokens,
                    values: EffortValues::default(),
                    min: Some(*budget.start()),
                    max: Some(*budget.end()),
                });
            }
            options
        });
        // An empty option list reads back as unknown unless the row says
        // the model takes no control.
        let reasoning_control = match reasoning {
            ReasoningSupport::Unknown { .. } => Some(ReasoningControl::Unknown),
            _ if reasoning_options.as_ref().is_some_and(Vec::is_empty) => {
                Some(ReasoningControl::None)
            }
            _ => None,
        };
        let compat = &spec.compat;
        let details = &spec.details;
        let cost = &details.cost;
        Row {
            name: Some(spec.display_name.clone()),
            description: details.description.clone(),
            family: details.family.clone(),
            kind: details.kind.clone(),
            canonical_model_id: details.canonical_model_id.clone(),
            reasoning: Some(reasoning.supported()),
            reasoning_options,
            tool_call: Some(spec.tools),
            structured_output: Some(spec.structured_output),
            temperature: None,
            attachment: details.attachment,
            interleaved: details.interleaved.clone(),
            modalities: Some(RowModalities {
                input: ModalityList::from_modalities(spec.input),
                output: details
                    .output
                    .map(ModalityList::from_modalities)
                    .unwrap_or_default(),
            }),
            limit: Limit {
                context: spec.context_window.map(u64::from),
                input: spec.max_input_tokens.map(u64::from),
                output: spec.max_output_tokens.map(u64::from),
            },
            cost: Cost {
                input: spec.pricing.map(|pricing| pricing.input),
                output: spec.pricing.map(|pricing| pricing.output),
                cache_read: spec.pricing.and_then(|pricing| pricing.cache_read),
                cache_write: spec.pricing.and_then(|pricing| pricing.cache_write),
                reasoning: cost.reasoning,
                input_audio: cost.input_audio,
                output_audio: cost.output_audio,
                tiers: (!cost.tiers.is_empty()).then(|| cost.tiers.clone()),
                context_over_200k: cost.context_over_200k,
            },
            knowledge: details.knowledge.clone(),
            release_date: details.release_date.clone(),
            last_updated: details.last_updated.clone(),
            open_weights: details.open_weights,
            // A listed lifecycle other than deprecation stays unless the spec
            // was deprecated.
            status: Some(match (spec.deprecated, details.status.as_deref()) {
                (true, _) => "deprecated".to_owned(),
                (false, Some(status)) if status != "deprecated" => status.to_owned(),
                (false, _) => "active".to_owned(),
            }),
            provider: details.provider.clone(),
            experimental: (!details.modes.is_empty()).then(|| Experimental {
                modes: details.modes.clone(),
            }),
            rig: Facts {
                format: spec.provider.format(),
                reasoning_default: reasoning.default_effort(),
                reasoning_control,
                cache: (!spec.caching.retention.is_empty()).then(|| spec.caching.retention.clone()),
                sampling: spec.sampling,
                reasoning_field: compat.reasoning_field.clone(),
                adaptive_thinking: Some(compat.adaptive_thinking),
                thinking_off: compat.thinking_off.clone(),
                mid_conversation_system: Some(compat.mid_conversation_system),
                rejects_forced_tool_choice: Some(compat.rejects_forced_tool_choice),
                binds_context: Some(compat.binds_context),
                prompt_cache_options: Some(compat.prompt_cache_options),
                chat_tools: compat.chat_tools,
                prefill: Some(compat.prefill),
                pinned: None,
            },
        }
    }

    fn from_spec_and_meta(spec: &ModelSpec, meta: CompactRowMeta) -> Row {
        let mut row = Self::from_spec(spec);
        let has = |bit: u32| (meta.present & bit) != 0;
        if !has(P_NAME) {
            row.name = None;
        }
        if !has(P_REASONING) {
            row.reasoning = None;
        }
        if !has(P_REASONING_OPTIONS) {
            row.reasoning_options = None;
        }
        if !has(P_TOOL_CALL) {
            row.tool_call = None;
        }
        if !has(P_STRUCTURED_OUTPUT) {
            row.structured_output = None;
        }
        row.temperature = meta.temperature;
        if !has(P_MODALITIES) {
            row.modalities = None;
        } else if let Some(modalities) = &mut row.modalities {
            modalities.input.non_empty = has(P_MODALITIES_INPUT);
            modalities.output.non_empty = has(P_MODALITIES_OUTPUT);
        }
        if has(P_STATUS_ACTIVE) {
            row.status = Some("active".to_owned());
        } else if !spec.deprecated && spec.details.status.is_none() {
            row.status = None;
        }
        if has(P_COST_TIERS_EMPTY) && row.cost.tiers.is_none() {
            row.cost.tiers = Some(Vec::new());
        }
        if has(P_EXPERIMENTAL_EMPTY) && row.experimental.is_none() {
            row.experimental = Some(Experimental::default());
        }
        row.rig.format = meta.rig_format;
        row.rig.reasoning_control = meta.rig_reasoning_control;
        if !has(P_RIG_SAMPLING) {
            row.rig.sampling = None;
        }
        if !has(P_RIG_ADAPTIVE_THINKING) {
            row.rig.adaptive_thinking = None;
        }
        if !has(P_RIG_MID_CONV_SYSTEM) {
            row.rig.mid_conversation_system = None;
        }
        if !has(P_RIG_REJECTS_FORCED) {
            row.rig.rejects_forced_tool_choice = None;
        }
        if !has(P_RIG_BINDS_CONTEXT) {
            row.rig.binds_context = None;
        }
        if !has(P_RIG_PROMPT_CACHE_OPTS) {
            row.rig.prompt_cache_options = None;
        }
        if !has(P_RIG_PREFILL) {
            row.rig.prefill = None;
        }
        if has(P_RIG_CACHE_EMPTY) && row.rig.cache.is_none() {
            row.rig.cache = Some(Vec::new());
        }
        row.rig.pinned = meta.pinned;
        row
    }

    fn can_compact(&self) -> bool {
        let valid_limit = |v: Option<u64>| v.is_none_or(|n| n > 0 && u32::try_from(n).is_ok());
        if !valid_limit(self.limit.context)
            || !valid_limit(self.limit.input)
            || !valid_limit(self.limit.output)
        {
            return false;
        }
        let has_pricing = self.cost.input.is_some() && self.cost.output.is_some();
        if !has_pricing
            && (self.cost.input.is_some()
                || self.cost.output.is_some()
                || self.cost.cache_read.is_some()
                || self.cost.cache_write.is_some())
        {
            return false;
        }
        if let Some(options) = &self.reasoning_options {
            if self.reasoning != Some(true) {
                return false;
            }
            for option in options {
                match option.kind {
                    OptionKind::Other => return false,
                    // `budget_tokens` without explicit `max` depends on `limit.output`,
                    // which a later overlay could change.
                    OptionKind::BudgetTokens if option.max.is_none() => return false,
                    _ => {}
                }
            }
        }
        if self.reasoning != Some(true) && self.rig.reasoning_default.is_some() {
            return false;
        }
        if self.rig.sampling.is_some() && self.temperature.is_some() {
            return false;
        }
        true
    }

    /// Consume `self` into `(ModelSpec, EntryRow)`, moving owned fields into
    /// `ModelSpec` without cloning when the row can be represented compactly.
    pub(super) fn into_entry(self, provider: ProviderId, id: String) -> (ModelSpec, EntryRow) {
        if !self.can_compact() {
            let spec = self.spec(provider, &id);
            return (spec, EntryRow::Full(std::sync::Arc::new(self)));
        }
        let mut present = 0u32;
        if self.name.is_some() {
            present |= P_NAME;
        }
        if self.reasoning.is_some() {
            present |= P_REASONING;
        }
        if self.reasoning_options.is_some() {
            present |= P_REASONING_OPTIONS;
        }
        if self.tool_call.is_some() {
            present |= P_TOOL_CALL;
        }
        if self.structured_output.is_some() {
            present |= P_STRUCTURED_OUTPUT;
        }
        if let Some(modalities) = self.modalities {
            present |= P_MODALITIES;
            if modalities.input.non_empty {
                present |= P_MODALITIES_INPUT;
            }
            if modalities.output.non_empty {
                present |= P_MODALITIES_OUTPUT;
            }
        }
        if self.status.as_deref() == Some("active") {
            present |= P_STATUS_ACTIVE;
        }
        if self.rig.sampling.is_some() {
            present |= P_RIG_SAMPLING;
        }
        if self.rig.adaptive_thinking.is_some() {
            present |= P_RIG_ADAPTIVE_THINKING;
        }
        if self.rig.mid_conversation_system.is_some() {
            present |= P_RIG_MID_CONV_SYSTEM;
        }
        if self.rig.rejects_forced_tool_choice.is_some() {
            present |= P_RIG_REJECTS_FORCED;
        }
        if self.rig.binds_context.is_some() {
            present |= P_RIG_BINDS_CONTEXT;
        }
        if self.rig.prompt_cache_options.is_some() {
            present |= P_RIG_PROMPT_CACHE_OPTS;
        }
        if self.rig.prefill.is_some() {
            present |= P_RIG_PREFILL;
        }
        if self.rig.cache.as_ref().is_some_and(Vec::is_empty) {
            present |= P_RIG_CACHE_EMPTY;
        }
        if self.cost.tiers.as_ref().is_some_and(Vec::is_empty) {
            present |= P_COST_TIERS_EMPTY;
        }
        if self
            .experimental
            .as_ref()
            .is_some_and(|exp| exp.modes.is_empty())
        {
            present |= P_EXPERIMENTAL_EMPTY;
        }
        let meta = CompactRowMeta {
            present,
            temperature: self.temperature,
            rig_format: self.rig.format,
            rig_reasoning_control: self.rig.reasoning_control,
            pinned: self.rig.pinned,
        };
        let spec = self.into_spec(provider, id);
        (spec, EntryRow::Compact(meta))
    }

    /// The row as JSON, as an override file spells it.
    pub(super) fn to_json(&self) -> serde_json::Value {
        // A row holds only strings, numbers, booleans and lists, and no map
        // keyed by anything but a string, so it always converts.
        serde_json::to_value(self).unwrap_or_default()
    }

    /// `self` with every field `over` sets put on top. `limit`, `cost` and
    /// `rig` merge field by field; any other field `over` sets replaces.
    pub(super) fn overlay(self, over: Row) -> Row {
        Row {
            name: over.name.or(self.name),
            description: over.description.or(self.description),
            family: over.family.or(self.family),
            kind: over.kind.or(self.kind),
            canonical_model_id: over.canonical_model_id.or(self.canonical_model_id),
            reasoning: over.reasoning.or(self.reasoning),
            reasoning_options: over.reasoning_options.or(self.reasoning_options),
            tool_call: over.tool_call.or(self.tool_call),
            structured_output: over.structured_output.or(self.structured_output),
            temperature: over.temperature.or(self.temperature),
            attachment: over.attachment.or(self.attachment),
            interleaved: over.interleaved.or(self.interleaved),
            modalities: both(self.modalities, over.modalities, RowModalities::overlay),
            limit: Limit {
                context: over.limit.context.or(self.limit.context),
                input: over.limit.input.or(self.limit.input),
                output: over.limit.output.or(self.limit.output),
            },
            cost: Cost {
                input: over.cost.input.or(self.cost.input),
                output: over.cost.output.or(self.cost.output),
                cache_read: over.cost.cache_read.or(self.cost.cache_read),
                cache_write: over.cost.cache_write.or(self.cost.cache_write),
                reasoning: over.cost.reasoning.or(self.cost.reasoning),
                input_audio: over.cost.input_audio.or(self.cost.input_audio),
                output_audio: over.cost.output_audio.or(self.cost.output_audio),
                tiers: over.cost.tiers.or(self.cost.tiers),
                context_over_200k: both(
                    self.cost.context_over_200k,
                    over.cost.context_over_200k,
                    rates,
                ),
            },
            knowledge: over.knowledge.or(self.knowledge),
            release_date: over.release_date.or(self.release_date),
            last_updated: over.last_updated.or(self.last_updated),
            open_weights: over.open_weights.or(self.open_weights),
            status: over.status.or(self.status),
            provider: both(self.provider, over.provider, provider),
            experimental: both(self.experimental, over.experimental, Experimental::overlay),
            rig: self.rig.overlay(over.rig),
        }
    }

    /// [`Self::overlay`] for `fresh`, a models.dev row, which writes
    /// `provider` whole: one in `fresh` replaces this row's, so an AI SDK
    /// package models.dev drops (the API a model moved off) goes with it.
    pub(super) fn refresh(mut self, fresh: Row) -> Row {
        if fresh.provider.is_some() {
            self.provider = None;
        }
        self.overlay(fresh)
    }

    /// The keys the row's `rig` facts pin against a refresh.
    pub(super) fn pinned_set(&self) -> PinnedSet {
        self.rig.pinned.unwrap_or_default()
    }

    /// `self` without the keys in `pinned`, so laid over a row it leaves
    /// that row's values of them.
    pub(super) fn without(mut self, pinned: PinnedSet) -> Row {
        if pinned.is_empty() {
            return self;
        }
        for key in PinnedSet::ALL {
            if !pinned.contains(key) {
                continue;
            }
            match key {
                Pinned::Name => self.name = None,
                Pinned::Description => self.description = None,
                Pinned::Family => self.family = None,
                Pinned::Type => self.kind = None,
                Pinned::CanonicalModelId => self.canonical_model_id = None,
                Pinned::Reasoning => self.reasoning = None,
                Pinned::ReasoningOptions => self.reasoning_options = None,
                Pinned::ToolCall => self.tool_call = None,
                Pinned::StructuredOutput => self.structured_output = None,
                Pinned::Temperature => self.temperature = None,
                Pinned::Attachment => self.attachment = None,
                Pinned::Interleaved => self.interleaved = None,
                Pinned::Modalities => self.modalities = None,
                Pinned::LimitContext => self.limit.context = None,
                Pinned::LimitInput => self.limit.input = None,
                Pinned::LimitOutput => self.limit.output = None,
                Pinned::CostInput => self.cost.input = None,
                Pinned::CostOutput => self.cost.output = None,
                Pinned::CostCacheRead => self.cost.cache_read = None,
                Pinned::CostCacheWrite => self.cost.cache_write = None,
                Pinned::CostReasoning => self.cost.reasoning = None,
                Pinned::CostInputAudio => self.cost.input_audio = None,
                Pinned::CostOutputAudio => self.cost.output_audio = None,
                Pinned::CostTiers => self.cost.tiers = None,
                Pinned::CostContextOver200k => self.cost.context_over_200k = None,
                Pinned::Knowledge => self.knowledge = None,
                Pinned::ReleaseDate => self.release_date = None,
                Pinned::LastUpdated => self.last_updated = None,
                Pinned::OpenWeights => self.open_weights = None,
                Pinned::Status => self.status = None,
                Pinned::Provider => self.provider = None,
                Pinned::Experimental => self.experimental = None,
            }
        }
        self
    }

    /// The protocol family the row's `rig` facts name, if any.
    pub(super) fn format(&self) -> Option<Format> {
        self.rig.format
    }

    /// The protocol family of the AI SDK package models.dev reaches the
    /// model with, where it names one apart from OpenAI's.
    pub(super) fn sdk_format(&self) -> Option<Format> {
        match self.provider.as_ref()?.npm.as_deref()? {
            "@ai-sdk/anthropic" => Some(Format::Anthropic),
            "@ai-sdk/google" => Some(Format::Gemini),
            _ => None,
        }
    }

    /// The spec of model `id` served by `provider`'s vendor, in the family
    /// the row names (its `rig` facts', else its AI SDK package's) when that
    /// family is registered for the vendor, else in the vendor's primary.
    /// The package is read for every vendor: one registered for Messages
    /// serves it there.
    pub(super) fn spec(&self, provider: ProviderId, id: &str) -> ModelSpec {
        let vendor = provider.vendor();
        let provider = self
            .rig
            .format
            .or(self.sdk_format())
            .and_then(|format| ProviderId::new(vendor, format))
            .or_else(|| ProviderId::catalog(vendor).filter(ProviderId::is_registered))
            .unwrap_or(provider);
        let max_output_tokens = positive(self.limit.output);
        ModelSpec {
            id: id.to_owned(),
            provider,
            display_name: self.name.clone().unwrap_or_else(|| id.to_owned()),
            context_window: positive(self.limit.context),
            max_input_tokens: positive(self.limit.input),
            max_output_tokens,
            input: self.input(),
            reasoning: self.reasoning(max_output_tokens),
            caching: CacheSupport {
                retention: self.rig.cache.clone().unwrap_or_default(),
            },
            tools: self.tool_call.unwrap_or(false),
            structured_output: self.structured_output.unwrap_or(false),
            pricing: self.pricing(),
            deprecated: self.status.as_deref() == Some("deprecated"),
            sampling: self.rig.sampling.or_else(|| {
                self.temperature
                    .filter(|takes| *takes)
                    .map(|_| Sampling::Any)
            }),
            compat: self.rig.compat(),
            details: self.details(),
        }
    }

    /// Consuming counterpart to [`Self::spec`] that moves owned fields into
    /// the resulting [`ModelSpec`] without cloning.
    fn into_spec(self, provider: ProviderId, id: String) -> ModelSpec {
        let vendor = provider.vendor();
        let provider = self
            .rig
            .format
            .or(self.sdk_format())
            .and_then(|format| ProviderId::new(vendor, format))
            .or_else(|| ProviderId::catalog(vendor).filter(ProviderId::is_registered))
            .unwrap_or(provider);
        let max_output_tokens = positive(self.limit.output);
        let input = self.input();
        let reasoning = self.reasoning(max_output_tokens);
        let pricing = self.pricing();
        let deprecated = self.status.as_deref() == Some("deprecated");
        let sampling = self.rig.sampling.or_else(|| {
            self.temperature
                .filter(|takes| *takes)
                .map(|_| Sampling::Any)
        });
        let output = self
            .modalities
            .filter(|listed| !listed.output.is_empty())
            .map(|listed| listed.output.modalities);
        let display_name = self.name.unwrap_or_else(|| id.clone());
        let details = ModelDetails {
            description: self.description,
            family: self.family,
            kind: self.kind,
            canonical_model_id: self.canonical_model_id,
            attachment: self.attachment,
            interleaved: self.interleaved,
            output,
            knowledge: self.knowledge,
            release_date: self.release_date,
            last_updated: self.last_updated,
            open_weights: self.open_weights,
            status: self.status.filter(|status| status != "active"),
            cost: CostDetails {
                reasoning: self.cost.reasoning,
                input_audio: self.cost.input_audio,
                output_audio: self.cost.output_audio,
                tiers: self.cost.tiers.unwrap_or_default(),
                context_over_200k: self.cost.context_over_200k,
            },
            provider: self.provider,
            modes: self
                .experimental
                .map(|experimental| experimental.modes)
                .unwrap_or_default(),
        };
        let compat = Compat {
            reasoning_field: self.rig.reasoning_field,
            adaptive_thinking: self.rig.adaptive_thinking.unwrap_or(false),
            thinking_off: self.rig.thinking_off,
            mid_conversation_system: self.rig.mid_conversation_system.unwrap_or(false),
            rejects_forced_tool_choice: self.rig.rejects_forced_tool_choice.unwrap_or(false),
            binds_context: self.rig.binds_context.unwrap_or(false),
            prompt_cache_options: self.rig.prompt_cache_options.unwrap_or(false),
            chat_tools: self.rig.chat_tools,
            prefill: self.rig.prefill.unwrap_or(false),
        };
        ModelSpec {
            id,
            provider,
            display_name,
            context_window: positive(self.limit.context),
            max_input_tokens: positive(self.limit.input),
            max_output_tokens,
            input,
            reasoning,
            caching: CacheSupport {
                retention: self.rig.cache.unwrap_or_default(),
            },
            tools: self.tool_call.unwrap_or(false),
            structured_output: self.structured_output.unwrap_or(false),
            pricing,
            deprecated,
            sampling,
            compat,
            details,
        }
    }

    fn input(&self) -> Modalities {
        self.modalities
            .map(|m| m.input.modalities)
            .unwrap_or_default()
    }

    fn details(&self) -> ModelDetails {
        let cost = &self.cost;
        ModelDetails {
            description: self.description.clone(),
            family: self.family.clone(),
            kind: self.kind.clone(),
            canonical_model_id: self.canonical_model_id.clone(),
            attachment: self.attachment,
            interleaved: self.interleaved.clone(),
            output: self
                .modalities
                .filter(|listed| !listed.output.is_empty())
                .map(|listed| listed.output.modalities),
            knowledge: self.knowledge.clone(),
            release_date: self.release_date.clone(),
            last_updated: self.last_updated.clone(),
            open_weights: self.open_weights,
            // `active` is how a row from a spec says it is not deprecated.
            status: self.status.clone().filter(|status| status != "active"),
            cost: CostDetails {
                reasoning: cost.reasoning,
                input_audio: cost.input_audio,
                output_audio: cost.output_audio,
                tiers: cost.tiers.clone().unwrap_or_default(),
                context_over_200k: cost.context_over_200k,
            },
            provider: self.provider.clone(),
            modes: (self.experimental.as_ref())
                .map(|experimental| experimental.modes.clone())
                .unwrap_or_default(),
        }
    }

    /// The reasoning `reasoning_options` describes: effort `values` but
    /// `none` (and any word that is no [`Effort`], such as Groq's
    /// `default`), a `none` value or a `toggle` entry for turning it off,
    /// and `budget_tokens`, whose absent `max` is the output limit. A
    /// reasoning row whose options list no control rig reads is unknown,
    /// unless its `rig` facts say `"reasoning_control": "none"`.
    fn reasoning(&self, max_output_tokens: Option<u32>) -> ReasoningSupport {
        if !self.reasoning.unwrap_or(false) {
            return ReasoningSupport::None;
        }
        let default = self.rig.reasoning_default;
        let options = self.reasoning_options.as_deref().unwrap_or_default();
        let mut levels = Vec::new();
        let mut can_disable = false;
        let mut budget = None;
        for option in options {
            match option.kind {
                OptionKind::Effort => {
                    if levels.is_empty() && option.values.len > 0 {
                        levels.reserve_exact(usize::from(option.values.len));
                    }
                    for level in option.values.iter_levels() {
                        if !levels.contains(&level) {
                            levels.push(level);
                        }
                    }
                    can_disable |= option.values.can_disable;
                }
                OptionKind::Toggle => can_disable = true,
                OptionKind::BudgetTokens => {
                    let min = option.min.unwrap_or(0);
                    let max = option.max.or(max_output_tokens).unwrap_or(u32::MAX);
                    budget = Some(min..=max);
                }
                OptionKind::Other => {}
            }
        }
        let lists_nothing = levels.is_empty() && budget.is_none() && !can_disable;
        if lists_nothing && self.rig.reasoning_control != Some(ReasoningControl::None) {
            return ReasoningSupport::Unknown { default };
        }
        ReasoningSupport::Listed {
            levels,
            budget,
            can_disable,
            default,
        }
    }

    fn pricing(&self) -> Option<Pricing> {
        Some(Pricing {
            input: self.cost.input?,
            output: self.cost.output?,
            cache_read: self.cost.cache_read,
            cache_write: self.cost.cache_write,
        })
    }
}

impl Facts {
    fn overlay(self, over: Facts) -> Facts {
        Facts {
            format: over.format.or(self.format),
            reasoning_default: over.reasoning_default.or(self.reasoning_default),
            reasoning_control: over.reasoning_control.or(self.reasoning_control),
            cache: over.cache.or(self.cache),
            sampling: over.sampling.or(self.sampling),
            reasoning_field: over.reasoning_field.or(self.reasoning_field),
            adaptive_thinking: over.adaptive_thinking.or(self.adaptive_thinking),
            thinking_off: over.thinking_off.or(self.thinking_off),
            mid_conversation_system: over
                .mid_conversation_system
                .or(self.mid_conversation_system),
            rejects_forced_tool_choice: over
                .rejects_forced_tool_choice
                .or(self.rejects_forced_tool_choice),
            binds_context: over.binds_context.or(self.binds_context),
            prompt_cache_options: over.prompt_cache_options.or(self.prompt_cache_options),
            chat_tools: over.chat_tools.or(self.chat_tools),
            prefill: over.prefill.or(self.prefill),
            pinned: over.pinned.or(self.pinned),
        }
    }

    fn compat(&self) -> Compat {
        Compat {
            reasoning_field: self.reasoning_field.clone(),
            adaptive_thinking: self.adaptive_thinking.unwrap_or(false),
            thinking_off: self.thinking_off.clone(),
            mid_conversation_system: self.mid_conversation_system.unwrap_or(false),
            rejects_forced_tool_choice: self.rejects_forced_tool_choice.unwrap_or(false),
            binds_context: self.binds_context.unwrap_or(false),
            prompt_cache_options: self.prompt_cache_options.unwrap_or(false),
            chat_tools: self.chat_tools,
            prefill: self.prefill.unwrap_or(false),
        }
    }
}

/// The keys an object at `path` inside a row may hold, where `path` is the
/// keys leading to it (`[]` for the row, `["limit"]`, `["reasoning_options",
/// "0"]`), or `None` when that object's keys are free, such as a provider
/// body or the names of its modes.
pub(super) fn known_fields(path: &[&str]) -> Option<Vec<&'static str>> {
    Some(match path {
        [] => struct_fields::<Row>().to_vec(),
        ["limit"] => struct_fields::<Limit>().to_vec(),
        ["cost"] => struct_fields::<Cost>().to_vec(),
        ["rig"] => struct_fields::<Facts>().to_vec(),
        ["modalities"] => struct_fields::<RowModalities>().to_vec(),
        ["reasoning_options", _] => struct_fields::<ReasoningOption>().to_vec(),
        // `interleaved` is `true`, `false`, or this object.
        ["interleaved"] => vec!["field"],
        ["cost", "context_over_200k"] | ["experimental", "modes", _, "cost"] => {
            struct_fields::<Rates>().to_vec()
        }
        // A tier's rates are flattened beside it, which serde does not list.
        ["cost", "tiers", _] => [struct_fields::<Rates>(), &["tier"]].concat(),
        ["cost", "tiers", _, "tier"] => struct_fields::<Tier>().to_vec(),
        ["provider"] | ["experimental", "modes", _, "provider"] => {
            struct_fields::<ProviderOverride>().to_vec()
        }
        ["experimental"] => struct_fields::<Experimental>().to_vec(),
        ["experimental", "modes", _] => struct_fields::<Mode>().to_vec(),
        _ => return None,
    })
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// A limit models.dev records, unless it is `0` (its spelling of "none") or
/// does not fit a `u32`.
fn positive(limit: Option<u64>) -> Option<u32> {
    limit
        .filter(|limit| *limit > 0)
        .and_then(|limit| u32::try_from(limit).ok())
}

/// `over` laid over `base` by `merge` when both are given, else whichever
/// is.
fn both<T>(base: Option<T>, over: Option<T>, merge: impl FnOnce(T, T) -> T) -> Option<T> {
    match (base, over) {
        (Some(base), Some(over)) => Some(merge(base, over)),
        (base, over) => over.or(base),
    }
}

impl RowModalities {
    /// `over` laid over these, input and output apart: an empty list is
    /// one the override does not name.
    fn overlay(self, over: RowModalities) -> RowModalities {
        let pick = |base: ModalityList, over: ModalityList| match over.is_empty() {
            true => base,
            false => over,
        };
        RowModalities {
            input: pick(self.input, over.input),
            output: pick(self.output, over.output),
        }
    }
}

impl Experimental {
    /// `over` laid over this, mode by mode.
    fn overlay(mut self, over: Experimental) -> Experimental {
        for (name, mode) in over.modes {
            let merged = match self.modes.remove(&name) {
                Some(base) => Mode {
                    cost: both(base.cost, mode.cost, rates),
                    provider: both(base.provider, mode.provider, provider),
                },
                None => mode,
            };
            self.modes.insert(name, merged);
        }
        self
    }
}

/// `over` laid over `base`, price by price.
fn rates(base: Rates, over: Rates) -> Rates {
    Rates {
        input: over.input.or(base.input),
        output: over.output.or(base.output),
        cache_read: over.cache_read.or(base.cache_read),
        cache_write: over.cache_write.or(base.cache_write),
        reasoning: over.reasoning.or(base.reasoning),
        input_audio: over.input_audio.or(base.input_audio),
        output_audio: over.output_audio.or(base.output_audio),
    }
}

/// `over` laid over `base` field by field, its headers and body key by key.
fn provider(base: ProviderOverride, over: ProviderOverride) -> ProviderOverride {
    let mut headers = base.headers;
    headers.extend(over.headers);
    ProviderOverride {
        npm: over.npm.or(base.npm),
        api: over.api.or(base.api),
        shape: over.shape.or(base.shape),
        body: both(base.body, over.body, json),
        headers,
    }
}

/// `over` laid over `base`: objects key by key, anything else replaced.
fn json(base: serde_json::Value, over: serde_json::Value) -> serde_json::Value {
    match (base, over) {
        (serde_json::Value::Object(mut base), serde_json::Value::Object(over)) => {
            crate::json_utils::deep_merge(&mut base, over);
            serde_json::Value::Object(base)
        }
        (_, over) => over,
    }
}

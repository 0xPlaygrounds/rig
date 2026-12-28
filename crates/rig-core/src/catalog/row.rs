//! One model's row as models.dev spells it, plus the facts rig adds under
//! `rig`, and how a row becomes a [`ModelSpec`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::details::{
    CostDetails, CostTier, Interleaved, Mode, ModelDetails, ProviderOverride, Rates, Tier,
};
use super::spec::{
    AudioPricing, CacheSupport, ChatTools, Compat, Modalities, ModelSpec, Pricing,
    ReasoningSupport, Sampling, TierPricing,
};
use crate::completion::{CacheRetention, Effort};
use crate::json_utils::struct_fields;
use crate::providers::registry::{Format, ProviderId};

/// Declare [`Row`] with its groups, the [`Pinned`] key of each field, and
/// `Row::merge`.
///
/// A line `field: Type => Pin;` is an optional field, the pin that keeps it
/// through a refresh, and the rule that the row laid over replaces it when it
/// sets it. `merged by f` lays one value over the other with `f` instead, and
/// `as "key"` is the row's key where it is not the field's name. In a group a
/// line also gives the pin's key, `= "group.field"`. Fields serialize and pins
/// are listed in the order of the lines. `provider`, `experimental` and `rig`
/// come last and are written out, as each merges its own way.
macro_rules! row {
    (
        before {
            $(
                $before:ident $(as $key:literal)?: $before_ty:ty
                    => $before_pin:ident $(merged by $before_merge:expr)?;
            )*
        }
        $(
            group $group:ident: $Group:ident {
                $(
                    $part:ident: $part_ty:ty
                        => $part_pin:ident = $part_key:literal $(merged by $part_merge:expr)?;
                )*
            }
        )*
        after {
            $($after:ident: $after_ty:ty => $after_pin:ident;)*
        }
    ) => {
        /// A models.dev model row, every field models.dev publishes but its
        /// `id`, which is the row's key. Every field is optional, so an
        /// override row names only what it changes.
        #[derive(Clone, Debug, Default, Deserialize, Serialize)]
        pub(super) struct Row {
            $(
                #[serde($(rename = $key,)? skip_serializing_if = "Option::is_none")]
                $before: Option<$before_ty>,
            )*
            $(
                #[serde(default, skip_serializing_if = "is_default")]
                $group: $Group,
            )*
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                $after: Option<$after_ty>,
            )*
            #[serde(skip_serializing_if = "Option::is_none")]
            provider: Option<ProviderOverride>,
            #[serde(skip_serializing_if = "Option::is_none")]
            experimental: Option<Experimental>,
            #[serde(default, skip_serializing_if = "is_default")]
            rig: Facts,
        }

        $(
            #[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
            struct $Group {
                $(
                    #[serde(skip_serializing_if = "Option::is_none")]
                    $part: Option<$part_ty>,
                )*
            }
        )*

        /// A row key that rig's review or the generator's joins set, written by
        /// `cargo xtask catalog sync` under `rig.pinned`.
        /// [`Catalog::with_models_dev`](super::Catalog::with_models_dev) leaves a
        /// pinned key as it is, so a refresh from models.dev keeps it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
        #[serde(rename_all = "snake_case")]
        pub(super) enum Pinned {
            $($before_pin,)*
            $($(
                #[serde(rename = $part_key)]
                $part_pin,
            )*)*
            $($after_pin,)*
            Provider,
            Experimental,
        }

        impl Row {
            fn merge(&self, over: Row, layer: Layer<'_>) -> Row {
                Row {
                    $(
                        $before: row!(
                            @merge layer, $before_pin, self.$before, over.$before
                            $(, $before_merge)?
                        ),
                    )*
                    $(
                        $group: $Group {
                            $(
                                $part: row!(
                                    @merge layer, $part_pin, self.$group.$part, over.$group.$part
                                    $(, $part_merge)?
                                ),
                            )*
                        },
                    )*
                    $($after: layer.pick(Pinned::$after_pin, &self.$after, over.$after),)*
                    provider: match layer {
                        Layer::Override => both(self.provider.clone(), over.provider, provider),
                        Layer::Refresh(_) => {
                            layer.pick(Pinned::Provider, &self.provider, over.provider)
                        }
                    },
                    experimental: layer.merge(
                        Pinned::Experimental,
                        &self.experimental,
                        over.experimental,
                        Experimental::overlay,
                    ),
                    rig: self.rig.clone().overlay(over.rig),
                }
            }
        }
    };
    (@merge $layer:ident, $pin:ident, $base:expr, $over:expr) => {
        $layer.pick(Pinned::$pin, &$base, $over)
    };
    (@merge $layer:ident, $pin:ident, $base:expr, $over:expr, $merge:expr) => {
        $layer.merge(Pinned::$pin, &$base, $over, $merge)
    };
}

row! {
    before {
        name: String => Name;
        description: String => Description;
        family: String => Family;
        kind as "type": String => Type;
        canonical_model_id: String => CanonicalModelId;
        reasoning: bool => Reasoning;
        reasoning_options: Vec<ReasoningOption> => ReasoningOptions;
        tool_call: bool => ToolCall;
        structured_output: bool => StructuredOutput;
        temperature: bool => Temperature;
        attachment: bool => Attachment;
        interleaved: Interleaved => Interleaved;
        modalities: RowModalities => Modalities merged by RowModalities::overlay;
    }
    group limit: Limit {
        context: u64 => LimitContext = "limit.context";
        input: u64 => LimitInput = "limit.input";
        output: u64 => LimitOutput = "limit.output";
    }
    group cost: Cost {
        input: f64 => CostInput = "cost.input";
        output: f64 => CostOutput = "cost.output";
        cache_read: f64 => CostCacheRead = "cost.cache_read";
        cache_write: f64 => CostCacheWrite = "cost.cache_write";
        reasoning: f64 => CostReasoning = "cost.reasoning";
        input_audio: f64 => CostInputAudio = "cost.input_audio";
        cache_read_audio: f64 => CostCacheReadAudio = "cost.cache_read_audio";
        output_audio: f64 => CostOutputAudio = "cost.output_audio";
        session_per_minute: f64 => CostSessionPerMinute = "cost.session_per_minute";
        tiers: Vec<CostTier> => CostTiers = "cost.tiers";
        context_over_200k: Rates => CostContextOver200k = "cost.context_over_200k" merged by rates;
    }
    after {
        knowledge: String => Knowledge;
        release_date: String => ReleaseDate;
        last_updated: String => LastUpdated;
        open_weights: bool => OpenWeights;
        status: String => Status;
    }
}

/// A row's `experimental` features: the service modes it is offered in.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
struct Experimental {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    modes: BTreeMap<String, Mode>,
}

/// One entry of `reasoning_options`: `effort` with its `values`,
/// `budget_tokens` with its `min` and `max`, or `toggle`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct ReasoningOption {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    values: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct RowModalities {
    #[serde(default)]
    input: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    output: Vec<String>,
}

/// Declare [`Facts`] and how one is laid over another. A line `key: Type,` is
/// an optional key of `rig`, which the fact laid over replaces whole when it
/// sets it.
macro_rules! facts {
    ($($key:ident: $ty:ty,)*) => {
        /// The facts models.dev does not carry, entered by hand under `rig`.
        /// [`Catalog::from_overrides`](super::Catalog::from_overrides) rejects
        /// a key it does not name.
        #[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
        struct Facts {
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                $key: Option<$ty>,
            )*
        }

        impl Facts {
            fn overlay(self, over: Facts) -> Facts {
                Facts {
                    $($key: over.$key.or(self.$key),)*
                }
            }
        }
    };
}

facts! {
    format: Format,
    reasoning_default: Effort,
    reasoning_control: ReasoningControl,
    cache: Vec<CacheRetention>,
    sampling: Sampling,
    reasoning_field: String,
    adaptive_thinking: bool,
    thinking_off: String,
    mid_conversation_system: bool,
    rejects_forced_tool_choice: bool,
    binds_context: bool,
    prompt_cache_options: bool,
    chat_tools: ChatTools,
    prefill: bool,
    bills_output: bool,
    pricing_tiers: Vec<TierPricing>,
    pinned: Vec<Pinned>,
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

/// A refresh treats each pinned field as absent. An explicit override always wins.
enum Layer<'a> {
    Override,
    Refresh(&'a [Pinned]),
}

impl Layer<'_> {
    fn incoming<T>(&self, key: Pinned, value: Option<T>) -> Option<T> {
        value.filter(|_| !matches!(self, Self::Refresh(pins) if pins.contains(&key)))
    }

    fn pick<T: Clone>(&self, key: Pinned, base: &Option<T>, value: Option<T>) -> Option<T> {
        self.incoming(key, value).or_else(|| base.clone())
    }

    fn merge<T: Clone>(
        &self,
        key: Pinned,
        base: &Option<T>,
        value: Option<T>,
        merge: impl FnOnce(T, T) -> T,
    ) -> Option<T> {
        both(base.clone(), self.incoming(key, value), merge)
    }
}

impl Row {
    /// The row that builds `spec` again: every fact the spec knows, set
    /// explicitly, so laid over another row it replaces that row's value.
    pub(super) fn from_spec(spec: &ModelSpec) -> Row {
        let reasoning = &spec.reasoning;
        let reasoning_options = reasoning.supported().then(|| {
            let mut options = Vec::new();
            let option = |kind: &str| ReasoningOption {
                kind: kind.to_owned(),
                ..ReasoningOption::default()
            };
            let levels = reasoning.levels().unwrap_or_default();
            if !levels.is_empty() {
                options.push(ReasoningOption {
                    values: levels
                        .iter()
                        .map(|level| level.as_str().to_owned())
                        .collect(),
                    ..option("effort")
                });
            }
            if reasoning.can_disable() == Some(true) {
                options.push(option("toggle"));
            }
            if let Some(budget) = reasoning.budget() {
                options.push(ReasoningOption {
                    min: Some(*budget.start()),
                    max: Some(*budget.end()),
                    ..option("budget_tokens")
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
        let modalities = words(spec.input);
        let compat = &spec.compat;
        let details = &spec.details;
        let cost = &details.cost;
        let pricing = spec.pricing.as_ref();
        let token_prices = pricing.filter(|pricing| pricing.has_token_rates());
        let (audio, session_per_minute) = match pricing {
            Some(pricing) => (
                pricing.audio.unwrap_or_default(),
                pricing.session_per_minute,
            ),
            None => (cost.audio(), cost.session_per_minute),
        };
        let (tiers, context_over_200k) = match pricing {
            Some(pricing) if pricing.long_context != cost.long_context() => {
                let tiers = pricing.long_context.as_ref().map(|schedule| {
                    schedule
                        .brackets()
                        .map(|bracket| CostTier {
                            rates: bracket.rates,
                            tier: Tier {
                                kind: "context".to_owned(),
                                size: bracket.threshold,
                            },
                        })
                        .collect()
                });
                (tiers, None)
            }
            _ => (
                (!cost.tiers.is_empty()).then(|| cost.tiers.clone()),
                cost.context_over_200k,
            ),
        };
        let pricing_tiers = pricing
            .filter(|pricing| pricing.tiers != modes_to_tiers(&details.modes))
            .map(|pricing| pricing.tiers.clone());
        let bills_output = pricing.and_then(|pricing| (!pricing.bills_output).then_some(false));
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
                input: modalities,
                output: details.output.map(words).unwrap_or_default(),
            }),
            limit: Limit {
                context: spec.context_window.map(u64::from),
                input: spec.max_input_tokens.map(u64::from),
                output: spec.max_output_tokens.map(u64::from),
            },
            cost: Cost {
                input: token_prices.map(|pricing| pricing.input),
                output: token_prices.map(|pricing| pricing.output),
                cache_read: pricing.and_then(|pricing| pricing.cache_read),
                cache_write: pricing.and_then(|pricing| pricing.cache_write),
                reasoning: cost.reasoning,
                input_audio: audio.input,
                cache_read_audio: audio.cache_read,
                output_audio: audio.output,
                session_per_minute,
                tiers,
                context_over_200k,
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
                bills_output,
                pricing_tiers,
                pinned: None,
            },
        }
    }

    /// Explicit overrides merge the provider field by field, even on pinned rows.
    pub(super) fn overlay(&self, over: Row) -> Row {
        self.merge(over, Layer::Override)
    }

    /// A refresh replaces the provider whole so an API the model moved off
    /// does not survive through a stale SDK package name.
    pub(super) fn refresh(&self, fresh: Row) -> Row {
        self.merge(fresh, Layer::Refresh(self.pinned()))
    }

    pub(super) fn pinned(&self) -> &[Pinned] {
        self.rig.pinned.as_deref().unwrap_or_default()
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
            .or_else(|| ProviderId::declared_primary(vendor))
            .unwrap_or(provider);
        let max_output_tokens = positive(self.limit.output);
        let details = self.details();
        ModelSpec {
            id: id.to_owned(),
            provider,
            display_name: self.name.clone().unwrap_or_else(|| id.to_owned()),
            context_window: positive(self.limit.context),
            max_input_tokens: positive(self.limit.input),
            max_output_tokens,
            input: modalities(self.modalities.iter().flat_map(|m| &m.input)),
            reasoning: self.reasoning(max_output_tokens),
            caching: CacheSupport {
                retention: self.rig.cache.clone().unwrap_or_default(),
            },
            tools: self.tool_call.unwrap_or(false),
            structured_output: self.structured_output.unwrap_or(false),
            pricing: self.pricing(&details),
            deprecated: self.status.as_deref() == Some("deprecated"),
            sampling: self
                .rig
                .sampling
                .or((self.temperature == Some(true)).then_some(Sampling::Any)),
            compat: self.rig.compat(),
            details,
        }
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
                .as_ref()
                .filter(|listed| !listed.output.is_empty())
                .map(|listed| modalities(&listed.output)),
            knowledge: self.knowledge.clone(),
            release_date: self.release_date.clone(),
            last_updated: self.last_updated.clone(),
            open_weights: self.open_weights,
            // `active` is how a row from a spec says it is not deprecated.
            status: self.status.clone().filter(|status| status != "active"),
            cost: CostDetails {
                reasoning: cost.reasoning,
                input_audio: cost.input_audio,
                cache_read_audio: cost.cache_read_audio,
                output_audio: cost.output_audio,
                session_per_minute: cost.session_per_minute,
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
            match option.kind.as_str() {
                "effort" => {
                    for value in &option.values {
                        match Effort::named(value) {
                            Some(level) if !levels.contains(&level) => levels.push(level),
                            Some(_) => {}
                            None => can_disable |= value == "none",
                        }
                    }
                }
                "toggle" => can_disable = true,
                "budget_tokens" => {
                    let min = option.min.unwrap_or(0);
                    let max = option.max.or(max_output_tokens).unwrap_or(u32::MAX);
                    budget = Some(min..=max);
                }
                _ => {}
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

    fn pricing(&self, details: &ModelDetails) -> Option<Pricing> {
        let audio = details.cost.audio();
        let audio = (!audio.is_empty()).then_some(audio);
        let session_per_minute = details.cost.session_per_minute;
        let tiers = self
            .rig
            .pricing_tiers
            .clone()
            .unwrap_or_else(|| modes_to_tiers(&details.modes));
        let mut pricing = match (self.cost.input, self.cost.output) {
            (Some(input), Some(output)) => Pricing::new(input, output),
            _ if audio.is_some() || session_per_minute.is_some() || !tiers.is_empty() => {
                Pricing::without_token_rates()
            }
            _ => return None,
        };
        pricing.cache_read = self.cost.cache_read;
        pricing.cache_write = self.cost.cache_write;
        pricing.audio = audio;
        pricing.session_per_minute = session_per_minute;
        pricing.long_context = details.cost.long_context();
        pricing.tiers = tiers;
        if let Some(bills_output) = self.rig.bills_output {
            pricing.bills_output = bills_output;
        }
        Some(pricing)
    }
}

impl CostDetails {
    fn audio(&self) -> AudioPricing {
        AudioPricing {
            input: self.input_audio,
            cache_read: self.cache_read_audio,
            output: self.output_audio,
        }
    }
}

impl Facts {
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
pub(super) fn known_fields(path: &[&str]) -> Option<&'static [&'static str]> {
    static TIER: std::sync::OnceLock<Vec<&str>> = std::sync::OnceLock::new();
    Some(match path {
        [] => struct_fields::<Row>(),
        ["limit"] => struct_fields::<Limit>(),
        ["cost"] => struct_fields::<Cost>(),
        ["rig"] => struct_fields::<Facts>(),
        ["modalities"] => struct_fields::<RowModalities>(),
        ["reasoning_options", _] => struct_fields::<ReasoningOption>(),
        // `interleaved` is `true`, `false`, or this object.
        ["interleaved"] => &["field"],
        ["cost", "context_over_200k"] | ["experimental", "modes", _, "cost"] => {
            struct_fields::<Rates>()
        }
        // A tier's rates are flattened beside it, which serde does not list.
        ["cost", "tiers", _] => TIER.get_or_init(|| [struct_fields::<Rates>(), &["tier"]].concat()),
        ["cost", "tiers", _, "tier"] => struct_fields::<Tier>(),
        ["provider"] | ["experimental", "modes", _, "provider"] => {
            struct_fields::<ProviderOverride>()
        }
        ["experimental"] => struct_fields::<Experimental>(),
        ["experimental", "modes", _] => struct_fields::<Mode>(),
        _ => return None,
    })
}

/// The modalities `words` names, as models.dev spells them.
fn modalities<'a>(words: impl IntoIterator<Item = &'a String>) -> Modalities {
    let mut read = Modalities::default();
    for word in words {
        match word.as_str() {
            "text" => read.text = true,
            "image" => read.image = true,
            "audio" => read.audio = true,
            "video" => read.video = true,
            "pdf" => read.pdf = true,
            _ => {}
        }
    }
    read
}

/// `modalities` as models.dev spells them.
fn words(modalities: Modalities) -> Vec<String> {
    [
        (modalities.text, "text"),
        (modalities.image, "image"),
        (modalities.audio, "audio"),
        (modalities.video, "video"),
        (modalities.pdf, "pdf"),
    ]
    .into_iter()
    .filter(|(listed, _)| *listed)
    .map(|(_, word)| word.to_owned())
    .collect()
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
    fn overlay(self, mut over: RowModalities) -> RowModalities {
        if over.input.is_empty() {
            over.input = self.input;
        }
        if over.output.is_empty() {
            over.output = self.output;
        }
        over
    }
}

impl Experimental {
    /// `over` laid over this, mode by mode.
    fn overlay(mut self, over: Experimental) -> Experimental {
        for (name, mode) in over.modes {
            let base = self.modes.entry(name).or_default();
            base.cost = both(base.cost, mode.cost, rates);
            base.provider = both(base.provider.take(), mode.provider, provider);
        }
        self
    }
}

/// Extract service-tier schedules from `modes`. If two modes normalize to the
/// same case-insensitive wire tier with different rates, that ambiguous tier
/// is omitted so callers never bill an arbitrary winner.
fn modes_to_tiers(modes: &BTreeMap<String, Mode>) -> Vec<TierPricing> {
    // Preserve the first spelling and position. A conflict stays ambiguous
    // even if a later mode agrees with the first.
    let mut tiers: Vec<(&str, Option<&Rates>)> = Vec::new();
    for (mode_name, mode) in modes {
        let Some(rates) = mode.cost.as_ref() else {
            continue;
        };
        let name = mode_served_tier(mode_name, mode);
        match tiers
            .iter_mut()
            .find(|(tier, _)| tier.eq_ignore_ascii_case(name))
        {
            Some((_, previous)) if *previous != Some(rates) => *previous = None,
            Some(_) => {}
            None => tiers.push((name, Some(rates))),
        }
    }
    tiers
        .into_iter()
        .filter_map(|(name, rates)| rates.map(|rates| TierPricing::rates(name, *rates)))
        .collect()
}

/// The served tier name a service mode corresponds to on the wire, falling
/// back to the mode key when no explicit non-empty wire tier string is set.
fn mode_served_tier<'a>(mode_name: &'a str, mode: &'a Mode) -> &'a str {
    let body = mode
        .provider
        .as_ref()
        .and_then(|provider| provider.body.as_ref());
    [
        "/service_tier",
        "/additionalModelRequestFields/service_tier",
        "/speed",
    ]
    .into_iter()
    .filter_map(|path| body?.pointer(path)?.as_str())
    .find(|tier| !tier.is_empty())
    .unwrap_or(mode_name)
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
        cache_read_audio: over.cache_read_audio.or(base.cache_read_audio),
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
        body: both(base.body, over.body, |mut body, upper| {
            crate::json_utils::merge_value(&mut body, upper);
            body
        }),
        headers,
    }
}

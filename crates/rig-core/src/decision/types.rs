//! Provider-neutral request, question, and answer types for [`Decide`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::Usage;
use crate::completion::message::ImageDetail;
use crate::error::ProviderError;
use crate::wire::{Call, Fold, Free, Operation, Reply};

/// A batch of independent questions evaluated against one shared input.
pub struct Decide;

/// Checks the reply against the request and stamps transport metadata.
pub struct DecideFold {
    questions: Vec<Question>,
}

impl Fold<Decide> for DecideFold {
    fn absorb(&mut self, event: &std::convert::Infallible) -> Result<(), ProviderError> {
        match *event {}
    }

    fn finish(
        self,
        mut response: DecisionResponse,
        reply: Reply,
    ) -> Result<DecisionResponse, ProviderError> {
        response.provider_request_id = reply.provider_request_id;
        response.checked(Some(&self.questions))
    }
}

impl Operation for Decide {
    type Request = DecisionRequest;
    type Event = std::convert::Infallible;
    type End = DecisionResponse;
    type Response = DecisionResponse;
    type Fold = DecideFold;
    type Emit = Free;

    fn fold(request: &DecisionRequest, _call: &mut Call<'_>) -> DecideFold {
        DecideFold {
            questions: request.questions.clone(),
        }
    }

    fn clone_request(request: &DecisionRequest) -> Option<DecisionRequest> {
        Some(request.clone())
    }

    fn request_telemetry(request: &DecisionRequest) -> crate::telemetry::RequestTelemetry {
        let count = u64::try_from(request.questions.len()).unwrap_or(u64::MAX);
        crate::telemetry::RequestTelemetry {
            operation: "decide",
            requested_tier: None,
            question_count: Some(count),
        }
    }

    fn response_telemetry(state: &crate::wire::State<Self>) -> crate::telemetry::ResponseTelemetry {
        let served_tier = state
            .end
            .as_ref()
            .and_then(|end| end.extra.get("service_tier"))
            .and_then(Value::as_str)
            .and_then(crate::telemetry::sanitize_served_tier);
        let usage = state.end.as_ref().and_then(|end| end.usage.as_ref());
        crate::telemetry::ResponseTelemetry {
            served_tier,
            input_tokens: usage.and_then(|u| u.input_tokens),
            output_tokens: usage.and_then(|u| u.output_tokens),
            cache_read_tokens: usage.and_then(|u| u.cached_input_tokens),
            cache_write_tokens: usage.and_then(|u| u.cache_creation_input_tokens),
        }
    }
}

/// Model-independent input to a [`Decide`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRequest {
    /// The shared text, messages, or structured state evaluated by every question.
    pub input: DecisionInput,
    /// Nonempty batch in evaluation order. Names are optional, but each supplied
    /// name must be nonempty and unique. Providers may require all names.
    pub questions: Vec<Question>,
    /// Optional provider safety identifier.
    pub safety_identifier: Option<String>,
    /// Extra provider-specific top-level fields merged over the encoded body.
    pub extra: Option<Value>,
}

impl DecisionRequest {
    /// Create a request from `input` and `questions`.
    pub fn new(input: impl Into<DecisionInput>, questions: Vec<Question>) -> Self {
        Self {
            input: input.into(),
            questions,
            safety_identifier: None,
            extra: None,
        }
    }

    /// Attach a provider safety identifier.
    #[must_use]
    pub fn with_safety_identifier(mut self, identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(identifier.into());
        self
    }

    /// Attach provider-specific extra fields merged onto the encoded request body.
    #[must_use]
    pub fn with_extra(mut self, extra: Value) -> Self {
        self.extra = Some(extra);
        self
    }
}

/// The content evaluated by a [`Decide`] request.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionInput {
    /// Plain text evaluated directly.
    Text(String),
    /// User messages carrying text and/or images.
    Messages(Vec<DecisionMessage>),
    /// Structured JSON state (used natively by Jev and serialized for text-based endpoints).
    Value(Value),
}

impl From<String> for DecisionInput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for DecisionInput {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<Vec<DecisionMessage>> for DecisionInput {
    fn from(messages: Vec<DecisionMessage>) -> Self {
        Self::Messages(messages)
    }
}

/// One user message in [`DecisionInput::Messages`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionMessage {
    /// Ordered text and image parts of the message.
    pub parts: Vec<DecisionPart>,
}

impl DecisionMessage {
    /// Create a user message from its content parts.
    pub fn user(parts: Vec<DecisionPart>) -> Self {
        Self { parts }
    }
}

/// One part of a [`DecisionMessage`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionPart {
    /// Plain text.
    Text(String),
    /// An image referenced by data URL or public HTTP(S) URL.
    Image {
        /// Data URL (`data:image/...;base64,...`) or public HTTP(S) URL.
        url: String,
        /// Optional resolution hint (`low`, `high`, `auto`, `original`, ...).
        detail: Option<ImageDetail>,
    },
}

/// A choice alternative value that keeps booleans distinct from strings
/// (`true` vs `"true"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChoiceValue {
    /// JSON boolean choice (`true` or `false`).
    Boolean(bool),
    /// JSON string choice.
    String(String),
}

impl ChoiceValue {
    /// Return the value as a string slice when it is [`ChoiceValue::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value.as_str()),
            Self::Boolean(_) => None,
        }
    }

    /// Return the value as a boolean when it is [`ChoiceValue::Boolean`].
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Boolean(value) => Some(*value),
            Self::String(_) => None,
        }
    }

    /// Convert to a serde JSON value preserving boolean vs string type.
    pub fn to_json_value(&self) -> Value {
        match self {
            Self::Boolean(value) => Value::Bool(*value),
            Self::String(value) => Value::String(value.clone()),
        }
    }

    /// String label for string-keyed wire maps (such as Jev's JSON object keys).
    pub fn wire_key(&self) -> String {
        match self {
            Self::Boolean(value) => value.to_string(),
            Self::String(value) => value.clone(),
        }
    }
}

impl fmt::Display for ChoiceValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boolean(value) => write!(f, "{value}"),
            Self::String(value) => f.write_str(value),
        }
    }
}

impl From<bool> for ChoiceValue {
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

impl From<String> for ChoiceValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for ChoiceValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl Serialize for ChoiceValue {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Boolean(value) => serializer.serialize_bool(*value),
            Self::String(value) => serializer.serialize_str(value),
        }
    }
}

impl<'de> Deserialize<'de> for ChoiceValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ChoiceValueVisitor;
        impl serde::de::Visitor<'_> for ChoiceValueVisitor {
            type Value = ChoiceValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a boolean or string choice value")
            }

            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(ChoiceValue::Boolean(v))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ChoiceValue::String(v.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ChoiceValue::String(v))
            }
        }
        deserializer.deserialize_any(ChoiceValueVisitor)
    }
}

/// One alternative in [`Question::Choice`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceOption {
    /// Typed alternative value (`Boolean` or `String`).
    pub value: ChoiceValue,
    /// Optional description explaining when this choice applies.
    pub description: Option<Value>,
}

impl ChoiceOption {
    /// Create a choice alternative with no description.
    pub fn new(value: impl Into<ChoiceValue>) -> Self {
        Self {
            value: value.into(),
            description: None,
        }
    }

    /// Create a choice alternative with a description.
    pub fn with_description(value: impl Into<ChoiceValue>, description: Value) -> Self {
        Self {
            value: value.into(),
            description: Some(description),
        }
    }
}

/// One ordered rubric level in [`Question::Score`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreLevel {
    /// Numeric score value for this level (e.g. `1..=5` on OpenAI Decisions, or `0..N` on Jev).
    pub value: i64,
    /// Optional rubric description for this level.
    pub description: Option<Value>,
}

impl ScoreLevel {
    /// Create a numeric score level with no description.
    pub const fn new(value: i64) -> Self {
        Self {
            value,
            description: None,
        }
    }

    /// Create a numeric score level with a description.
    pub fn with_description(value: i64, description: Value) -> Self {
        Self {
            value,
            description: Some(description),
        }
    }
}

pub(super) const MAX_CHOICES: usize = 255;
pub(super) const MAX_LEVELS: usize = 10;

/// One provider-neutral decision question.
#[derive(Debug, Clone, PartialEq)]
pub enum Question {
    /// Yes/no probability question.
    Predicate {
        /// Optional question identifier echoed on the answer.
        name: Option<String>,
        /// Question instructions (string on OpenAI; string/object/array/null on Jev).
        instructions: Value,
        /// Optional yes/no criteria descriptions (used by Jev).
        criteria: Option<BTreeMap<String, Value>>,
    },
    /// Discrete selection from 2 to 255 alternatives.
    Choice {
        /// Optional question identifier echoed on the answer.
        name: Option<String>,
        /// Question instructions.
        instructions: Value,
        /// Allowed alternatives in order.
        choices: Vec<ChoiceOption>,
    },
    /// Ordered numeric rubric from 2 to 10 levels.
    Score {
        /// Optional question identifier echoed on the answer.
        name: Option<String>,
        /// Question instructions.
        instructions: Value,
        /// Ordered score levels.
        levels: Vec<ScoreLevel>,
    },
}

impl Question {
    /// Return the optional name of this question.
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                name.as_deref()
            }
        }
    }

    /// Return a copy of this question with its name set to `name`.
    #[must_use]
    pub fn with_name(mut self, new_name: impl Into<String>) -> Self {
        self.set_name(new_name.into());
        self
    }

    pub(super) fn set_name(&mut self, id: String) {
        match self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                *name = Some(id);
            }
        }
    }

    /// Convenience constructor for a string-instructed predicate question.
    pub fn predicate(name: Option<String>, instructions: impl Into<String>) -> Self {
        Self::Predicate {
            name,
            instructions: Value::String(instructions.into()),
            criteria: None,
        }
    }

    /// Convenience constructor for a string-instructed choice question.
    pub fn choice(
        name: Option<String>,
        instructions: impl Into<String>,
        choices: Vec<ChoiceOption>,
    ) -> Self {
        Self::Choice {
            name,
            instructions: Value::String(instructions.into()),
            choices,
        }
    }

    /// Convenience constructor for a string-instructed score question.
    pub fn score(
        name: Option<String>,
        instructions: impl Into<String>,
        levels: Vec<ScoreLevel>,
    ) -> Self {
        Self::Score {
            name,
            instructions: Value::String(instructions.into()),
            levels,
        }
    }
}

/// Provider fields attached to an individual answer, redacted in debug output.
#[derive(Clone, Default, PartialEq)]
pub struct AnswerExtra(serde_json::Map<String, Value>);

impl From<serde_json::Map<String, Value>> for AnswerExtra {
    fn from(fields: serde_json::Map<String, Value>) -> Self {
        Self(fields)
    }
}

impl fmt::Debug for AnswerExtra {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AnswerExtra([redacted])")
    }
}

/// One answer returned by a [`Decide`] call or a live native delegation.
/// Use `extra: Default::default()` when constructing answers without provider
/// fields and `..` in patterns that ignore them.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// Answer to a [`Question::Predicate`].
    Predicate {
        /// Question identifier when present.
        name: Option<String>,
        /// Provider fields available through [`Answer::extra`].
        extra: AnswerExtra,
        /// Probability that the predicate holds (`0.0..=1.0`).
        probability: f64,
        /// Optional distribution over alternatives when reported.
        distribution: Option<BTreeMap<ChoiceValue, f64>>,
    },
    /// Answer to a [`Question::Choice`].
    Choice {
        /// Question identifier when present.
        name: Option<String>,
        /// Provider fields available through [`Answer::extra`].
        extra: AnswerExtra,
        /// Selected alternative, preserving boolean vs string identity.
        choice: ChoiceValue,
        /// Provider-reported concentration (`None` when omitted by a wire).
        confidence: Option<f64>,
        /// Full distribution over alternatives when reported.
        distribution: Option<BTreeMap<ChoiceValue, f64>>,
    },
    /// Answer to a [`Question::Score`].
    Score {
        /// Question identifier when present.
        name: Option<String>,
        /// Provider fields available through [`Answer::extra`].
        extra: AnswerExtra,
        /// Expected numeric score or selected level value.
        score: f64,
        /// Provider-reported concentration (`None` when omitted by a wire).
        confidence: Option<f64>,
        /// Distribution keyed by level value when reported.
        distribution: Option<BTreeMap<i64, f64>>,
        /// Optional rubric legend keyed by level index (reported by Jev).
        legend: Option<BTreeMap<usize, Value>>,
    },
    /// Per-question refusal; other questions in the same batch remain answered.
    Refusal {
        /// Question identifier when present.
        name: Option<String>,
        /// Provider fields available through [`Answer::extra`].
        extra: AnswerExtra,
        /// Optional refusal reason.
        reason: Option<String>,
    },
}

impl Answer {
    /// Borrow unmodeled provider fields. Treat both keys and values as sensitive.
    pub fn extra(&self) -> &serde_json::Map<String, Value> {
        match self {
            Self::Predicate { extra, .. }
            | Self::Choice { extra, .. }
            | Self::Score { extra, .. }
            | Self::Refusal { extra, .. } => &extra.0,
        }
    }

    /// Return the optional name of this answer.
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Predicate { name, .. }
            | Self::Choice { name, .. }
            | Self::Score { name, .. }
            | Self::Refusal { name, .. } => name.as_deref(),
        }
    }
}

/// Whole response to a [`Decide`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionResponse {
    /// Answers in the same order as [`DecisionRequest::questions`].
    pub answers: Vec<Answer>,
    /// Model identifier reported by the provider.
    pub model: Option<String>,
    /// Token and cost accounting when reported.
    pub usage: Option<Usage>,
    /// Unknown top-level response fields preserved verbatim.
    pub extra: BTreeMap<String, Value>,
    /// Transport request identifier for diagnostics.
    pub provider_request_id: Option<String>,
}

impl DecisionResponse {
    /// Align and validate a batch, or check only numeric bounds for unsolicited events.
    pub(crate) fn checked(mut self, questions: Option<&[Question]>) -> Result<Self, ProviderError> {
        let Some(questions) = questions else {
            for answer in &self.answers {
                answer.validate_bounds()?;
            }
            return Ok(self);
        };
        if self.answers.len() != questions.len() {
            return Err(ProviderError::Response(
                "response answer count differs from requested questions".into(),
            ));
        }
        let mut positions = BTreeMap::new();
        for (index, question) in questions.iter().enumerate() {
            if let Some(name) = question.name()
                && (name.is_empty() || positions.insert(name, index).is_some())
            {
                return Err(ProviderError::Response(
                    "requested question IDs must be nonempty and unique".into(),
                ));
            }
        }
        let all_named = positions.len() == questions.len();
        if all_named {
            self.answers
                .sort_by_cached_key(|a| a.name().and_then(|id| positions.get(id).copied()));
        }
        for (question, answer) in questions.iter().zip(&mut self.answers) {
            // Mixed batches are positional. Providers may omit an ID, but never substitute one.
            if (all_named || answer.name().is_some()) && answer.name() != question.name() {
                return Err(ProviderError::Response(
                    "response question IDs differ from request".into(),
                ));
            }
            if let Question::Choice { choices, .. } = question {
                answer.normalize_booleans(choices)?;
            }
            validate_answer(question, answer)?;
        }
        Ok(self)
    }
}

impl Answer {
    fn normalize_booleans(&mut self, choices: &[ChoiceOption]) -> Result<(), ProviderError> {
        let Self::Choice {
            choice,
            distribution,
            ..
        } = self
        else {
            return Ok(());
        };
        // Object keys lose type information. An explicitly declared string always wins.
        for flag in [true, false] {
            let boolean = ChoiceValue::Boolean(flag);
            if !choices.iter().any(|opt| opt.value == boolean) {
                continue;
            }
            let label = ChoiceValue::String(flag.to_string());
            if choices.iter().any(|opt| opt.value == label) {
                continue;
            }
            if *choice == label {
                *choice = boolean.clone();
            }
            if let Some(dist) = distribution
                && let Some(p) = dist.remove(&label)
                && dist.insert(boolean, p).is_some()
            {
                return Err(ProviderError::Response(
                    "choice distribution contains duplicate alternatives".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_bounds(&self) -> Result<(), ProviderError> {
        fn probabilities<K>(
            value: Option<f64>,
            distribution: Option<&BTreeMap<K, f64>>,
        ) -> Result<(), ProviderError> {
            let mut values = value
                .iter()
                .chain(distribution.into_iter().flat_map(BTreeMap::values));
            if !values.all(|p| (0.0..=1.0).contains(p)) {
                return Err(ProviderError::Response(
                    "probability must be finite and within 0..=1".into(),
                ));
            }
            Ok(())
        }
        match self {
            Self::Predicate {
                probability,
                distribution,
                ..
            } => probabilities(Some(*probability), distribution.as_ref()),
            Self::Choice {
                confidence,
                distribution,
                ..
            } => probabilities(*confidence, distribution.as_ref()),
            Self::Score { score, .. } if !score.is_finite() => {
                Err(ProviderError::Response("score must be finite".into()))
            }
            Self::Score {
                confidence,
                distribution,
                ..
            } => probabilities(*confidence, distribution.as_ref()),
            Self::Refusal { .. } => Ok(()),
        }
    }
}

pub(super) fn valid_content(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::Object(_) | Value::Array(_) | Value::Null
    )
}

/// Check a batch with the caller's per-question rules. Keep the label separate
/// from the error so only Live's scrubbed setup diagnostics can include it.
pub(crate) fn validate_questions(
    questions: &[Question],
    check: fn(&Question) -> Result<(), ProviderError>,
) -> Result<(), (&str, ProviderError)> {
    if questions.is_empty() {
        return Err((
            "0",
            ProviderError::request("at least one question is required"),
        ));
    }
    let mut names = BTreeSet::new();
    for question in questions {
        let name = question.name();
        check(question).map_err(|err| (name.unwrap_or("unnamed"), err))?;
        if let Some(id) = name
            && !names.insert(id)
        {
            return Err((
                id,
                ProviderError::request("question IDs must be nonempty and unique"),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_level_count(count: usize) -> Result<(), ProviderError> {
    if !(2..=MAX_LEVELS).contains(&count) {
        return Err(ProviderError::request("score requires 2 to 10 levels"));
    }
    Ok(())
}

/// Check one question's name, content, predicate criteria and alternatives.
/// Batch uniqueness and provider-specific restrictions are checked separately.
pub fn validate_question(question: &Question) -> Result<(), ProviderError> {
    if question.name() == Some("") {
        return Err(ProviderError::request("question name cannot be empty"));
    }
    let instructions = match question {
        Question::Predicate { instructions, .. }
        | Question::Choice { instructions, .. }
        | Question::Score { instructions, .. } => instructions,
    };
    if !valid_content(instructions) {
        return Err(ProviderError::request(
            "question instructions must be a string, object, array, or null",
        ));
    }
    match question {
        Question::Predicate { criteria, .. } => {
            if let Some(criteria) = criteria
                && (criteria.len() != 2
                    || !criteria.get("true").is_some_and(valid_content)
                    || !criteria.get("false").is_some_and(valid_content))
            {
                return Err(ProviderError::request(
                    "predicate criteria must define valid `true` and `false` entries",
                ));
            }
            Ok(())
        }
        Question::Choice { choices, .. } => {
            if !(2..=MAX_CHOICES).contains(&choices.len()) {
                return Err(ProviderError::request(
                    "choice requires 2 to 255 alternatives",
                ));
            }
            let mut seen = BTreeSet::new();
            for option in choices {
                if matches!(&option.value, ChoiceValue::String(s) if s.is_empty()) {
                    return Err(ProviderError::request("choice label cannot be empty"));
                }
                if !seen.insert(&option.value) {
                    return Err(ProviderError::request("choice alternatives must be unique"));
                }
                if let Some(description) = &option.description
                    && !valid_content(description)
                {
                    return Err(ProviderError::request(
                        "choice description must be a string, object, array, or null",
                    ));
                }
            }
            Ok(())
        }
        Question::Score { levels, .. } => {
            validate_level_count(levels.len())?;
            let mut seen = BTreeSet::new();
            for level in levels {
                if !seen.insert(level.value) {
                    return Err(ProviderError::request("score level values must be unique"));
                }
                if let Some(description) = &level.description
                    && !valid_content(description)
                {
                    return Err(ProviderError::request(
                        "score description must be a string, object, array, or null",
                    ));
                }
            }
            Ok(())
        }
    }
}

/// Check an aligned answer's kind, probabilities, alternatives and rubric.
/// Refusals are valid for every question. Batch alignment checks identifiers.
pub fn validate_answer(question: &Question, answer: &Answer) -> Result<(), ProviderError> {
    answer.validate_bounds()?;
    match (question, answer) {
        (_, Answer::Refusal { .. }) | (Question::Predicate { .. }, Answer::Predicate { .. }) => {}
        (
            Question::Choice { choices, .. },
            Answer::Choice {
                choice,
                distribution,
                ..
            },
        ) => {
            let known = |key: &ChoiceValue| choices.iter().any(|opt| &opt.value == key);
            if !known(choice) {
                return Err(ProviderError::Response(
                    "choice answer is not among the requested alternatives".into(),
                ));
            }
            if distribution
                .as_ref()
                .is_some_and(|dist| !dist.keys().all(known))
            {
                return Err(ProviderError::Response(
                    "choice distribution contains an unknown alternative".into(),
                ));
            }
        }
        (
            Question::Score { levels, .. },
            Answer::Score {
                score,
                distribution,
                legend,
                ..
            },
        ) => {
            let values = levels.iter().map(|level| level.value);
            let min = values.clone().min().unwrap_or(0) as f64;
            let max = values.max().unwrap_or(0) as f64;
            if !(min..=max).contains(score) {
                return Err(ProviderError::Response(
                    "score is outside the requested rubric".into(),
                ));
            }
            if let Some(dist) = distribution {
                if dist
                    .keys()
                    .any(|k| !levels.iter().any(|level| level.value == *k))
                {
                    return Err(ProviderError::Response(
                        "score distribution contains an unknown level".into(),
                    ));
                }
                if legend.is_some() && dist.len() != levels.len() {
                    return Err(ProviderError::Response(
                        "score levels differ from the requested rubric".into(),
                    ));
                }
            }
            if let Some(legend) = legend
                && (legend.len() != levels.len()
                    || levels.iter().enumerate().any(|(idx, level)| {
                        let fallback = Value::from(level.value);
                        legend.get(&idx) != Some(level.description.as_ref().unwrap_or(&fallback))
                    }))
            {
                return Err(ProviderError::Response(
                    "score legend differs from the requested rubric".into(),
                ));
            }
        }
        _ => {
            return Err(ProviderError::Response(
                "answer kind differs from question kind".into(),
            ));
        }
    }
    Ok(())
}

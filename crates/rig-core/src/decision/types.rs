//! Provider-neutral request, question, and answer types for [`Decide`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::completion::Usage;
use crate::completion::message::ImageDetail;
use crate::error::ProviderError;
use crate::wire::{Call, Fold, Free, Operation, Reply};

/// A batch of independent questions evaluated against one shared input.
pub struct Decide;

/// Checks the reply against the request and stamps transport metadata.
pub struct DecideFold {
    source_limit: usize,
    document: Option<Bytes>,
    questions: Vec<Question>,
}

impl Fold<Decide> for DecideFold {
    fn absorb(&mut self, event: &std::convert::Infallible) -> Result<(), ProviderError> {
        match *event {}
    }

    fn finish(
        self,
        mut response: DecisionResponse<Vec<Answer>>,
        reply: Reply,
    ) -> Result<DecisionResponse, ProviderError> {
        response.provider_request_id = reply.provider_request_id;
        let sources = self
            .document
            .and_then(|doc| DecisionSources::http(doc, &response.answers));
        response.checked(Some(&self.questions), sources)
    }
}

impl Operation for Decide {
    type Request = DecisionRequest;
    type Event = std::convert::Infallible;
    type End = DecisionResponse<Vec<Answer>>;
    type Response = DecisionResponse;
    type Fold = DecideFold;
    type Emit = Free;

    fn fold(request: &DecisionRequest, _call: &mut Call<'_>) -> DecideFold {
        DecideFold {
            questions: request.questions.clone(),
            source_limit: request.source_limit,
            document: None,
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
    /// Retain sensitive original Decisions or Jev JSON for replies no larger than
    /// this many bytes. Zero (default) disables retention, including offline.
    pub source_limit: usize,
}

impl DecisionRequest {
    /// Create a request from `input` and `questions`.
    pub fn new(input: impl Into<DecisionInput>, questions: Vec<Question>) -> Self {
        Self {
            input: input.into(),
            questions,
            safety_identifier: None,
            source_limit: 0,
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
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(untagged)]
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
        self.clone().into_json_value()
    }

    pub(crate) fn into_json_value(self) -> Value {
        match self {
            Self::Boolean(value) => Value::Bool(value),
            Self::String(value) => Value::String(value),
        }
    }

    /// String label for string-keyed wire maps (such as Jev's JSON object keys).
    pub fn wire_key(&self) -> String {
        self.to_string()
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
    /// Numeric score value for this level. OpenAI and Jev number levels from
    /// zero in order, and refuse any other scale before sending.
    pub value: i64,
    /// Optional name of this level. Label every level of a rubric or none.
    /// OpenAI needs a name, so an unlabelled level goes by its number there.
    pub label: Option<String>,
    /// Optional rubric description for this level.
    pub description: Option<Value>,
}

impl ScoreLevel {
    /// Create a numeric score level with no description.
    pub const fn new(value: i64) -> Self {
        Self {
            value,
            label: None,
            description: None,
        }
    }

    /// This level named `label`.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Create a numeric score level with a description.
    pub fn with_description(value: i64, description: Value) -> Self {
        Self {
            value,
            label: None,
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
        match &mut self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                *name = Some(new_name.into());
            }
        }
        self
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

/// Original answer tokens in question order (wire order for unsolicited Live).
/// Retained bytes are sensitive. Live never retains the surrounding frame.
#[derive(Clone)]
pub struct DecisionSources {
    document: Option<Bytes>,
    rows: Vec<Bytes>,
}

impl DecisionSources {
    /// Exact HTTP reply frame, including whitespace. Absent for Live.
    pub fn document(&self) -> Option<&[u8]> {
        self.document.as_deref()
    }

    /// Exact original JSON token for a zero-based question, before normalization.
    pub fn answer(&self, index: usize) -> Option<&[u8]> {
        self.rows.get(index).map(Bytes::as_ref)
    }

    /// Deserialize one token. Missing slots and rejected projections never echo input.
    pub fn read<'a, T: Deserialize<'a>>(&'a self, index: usize) -> Result<T, ProviderError> {
        self.answer(index)
            .and_then(|bytes| serde_json::from_slice(bytes).ok())
            .ok_or_else(|| ProviderError::Response("cannot project original answer".into()))
    }
}

#[derive(Deserialize)]
struct Tokens<T> {
    answers: T,
}

impl DecisionSources {
    // Only run after canonical decoding has accepted the document, including
    // duplicate checks. Never use an evidence read to decide validity.
    fn http(body: Bytes, answers: &[Answer]) -> Option<Self> {
        let row = |r: &RawValue| body.slice_ref(r.get().as_bytes());
        let rows = if let Ok(tokens) = serde_json::from_slice::<Tokens<Vec<&RawValue>>>(&body) {
            tokens.answers.into_iter().map(row).collect()
        } else {
            let tokens: Tokens<BTreeMap<String, &RawValue>> = serde_json::from_slice(&body).ok()?;
            answers
                .iter()
                .map(|a| tokens.answers.get(a.name()?).copied().map(row))
                .collect::<Option<_>>()?
        };
        Some(Self {
            document: Some(body),
            rows,
        })
    }

    pub(crate) fn live(payload: &[u8], limit: usize) -> Option<Self> {
        if limit == 0 {
            return None;
        }
        let tokens: Tokens<Vec<&RawValue>> = serde_json::from_slice(payload).ok()?;
        let size = tokens
            .answers
            .iter()
            .map(|row| row.get().len())
            .sum::<usize>();
        (size <= limit).then(|| Self {
            document: None,
            rows: tokens
                .answers
                .into_iter()
                .map(|row| Bytes::copy_from_slice(row.get().as_bytes()))
                .collect(),
        })
    }
}

impl crate::wire::Out<'_, Decide> {
    /// End a decoded reply with its original JSON frame. The decoder must
    /// reject repeated answer IDs and emit array answers in wire order, or
    /// keyed answers named by their original object keys.
    pub fn end_json(
        self,
        frame: Vec<u8>,
        response: DecisionResponse<Vec<Answer>>,
    ) -> crate::wire::Flow {
        if frame.len() <= self.state.fold.source_limit {
            self.state.fold.document = Some(Bytes::from(frame.into_boxed_slice()));
        }
        self.end(response)
    }
}

/// Immutable answers aligned to questions or bounds-checked for unsolicited Live.
///
/// ```compile_fail
/// use rig_core::decision::DecisionResponse;
/// fn reorder(mut response: DecisionResponse) { response.answers.reverse(); }
/// ```
#[derive(Clone)]
pub struct CheckedAnswers {
    values: Vec<Answer>,
    pub(super) sources: Option<DecisionSources>,
    matched: bool,
}

impl fmt::Debug for CheckedAnswers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheckedAnswers")
            .field("count", &self.values.len())
            .field("matched", &self.matched)
            .finish_non_exhaustive()
    }
}

impl PartialEq for CheckedAnswers {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl std::ops::Deref for CheckedAnswers {
    type Target = [Answer];

    fn deref(&self) -> &[Answer] {
        &self.values
    }
}

impl CheckedAnswers {
    /// Whether these answers were checked against questions, not just numeric bounds.
    pub fn is_matched(&self) -> bool {
        self.matched
    }

    /// Original sources when enabled and within budget.
    pub fn sources(&self) -> Option<&DecisionSources> {
        self.sources.as_ref()
    }

    /// Move out editable answers, discarding validation and source information.
    pub fn into_vec(self) -> Vec<Answer> {
        self.values
    }
}

/// Whole response to a [`Decide`] call, or a decoder's intermediate batch.
#[derive(Clone, PartialEq)]
pub struct DecisionResponse<A = CheckedAnswers> {
    /// Answers in question order after validation, or wire order for unsolicited Live.
    pub answers: A,
    /// Model identifier reported by the provider.
    pub model: Option<String>,
    /// Token and cost accounting when reported.
    pub usage: Option<Usage>,
    /// Unknown top-level response fields preserved verbatim.
    pub extra: BTreeMap<String, Value>,
    /// Transport request identifier for diagnostics.
    pub provider_request_id: Option<String>,
}

impl<A> fmt::Debug for DecisionResponse<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecisionResponse").finish_non_exhaustive()
    }
}

impl DecisionResponse<Vec<Answer>> {
    pub(crate) fn checked(
        self,
        questions: Option<&[Question]>,
        sources: Option<DecisionSources>,
    ) -> Result<DecisionResponse, ProviderError> {
        let sources = sources.filter(|s| s.rows.len() == self.answers.len());
        let mut answers = CheckedAnswers {
            values: self.answers,
            sources,
            matched: questions.is_some(),
        };
        if let Some(questions) = questions {
            answers.align(questions)?;
        } else {
            for answer in &answers.values {
                answer.validate_bounds()?;
            }
        }
        Ok(DecisionResponse {
            answers,
            model: self.model,
            usage: self.usage,
            extra: self.extra,
            provider_request_id: self.provider_request_id,
        })
    }
}

// Only static diagnostics may leave the answer checker. Never include provider values.
fn invalid_answer(why: &'static str) -> Result<(), ProviderError> {
    Err(ProviderError::Response(why.into()))
}

impl CheckedAnswers {
    fn align(&mut self, questions: &[Question]) -> Result<(), ProviderError> {
        if self.values.len() != questions.len() {
            return invalid_answer("response answer count differs from requested questions");
        }
        let mut positions = BTreeMap::new();
        let mut ordered = true;
        for (index, (question, answer)) in questions.iter().zip(&self.values).enumerate() {
            let name = question.name();
            ordered = ordered && name == answer.name();
            if let Some(name) = name
                && (name.is_empty() || positions.insert(name, index).is_some())
            {
                return invalid_answer("requested question IDs must be nonempty and unique");
            }
        }
        let all_named = positions.len() == questions.len();
        if all_named && !ordered {
            let position = |a: &Answer| a.name().and_then(|id| positions.get(id).copied());
            // Each answer moves with its own source.
            let sources = self.sources.as_mut();
            let mut rows = sources
                .map(|s| std::mem::take(&mut s.rows))
                .into_iter()
                .flatten();
            let answers = self.values.drain(..);
            let mut paired: Vec<_> = answers.map(|answer| (answer, rows.next())).collect();
            paired.sort_by_cached_key(|(answer, _)| position(answer));
            let (answers, rows): (Vec<_>, Vec<_>) = paired.into_iter().unzip();
            self.values = answers;
            if let Some(sources) = &mut self.sources {
                sources.rows = rows.into_iter().flatten().collect();
            }
        }
        for (question, answer) in questions.iter().zip(&mut self.values) {
            // Mixed batches are positional. Providers may omit an ID, but never substitute one.
            let id = answer.name();
            if !ordered && (all_named || id.is_some()) && id != question.name() {
                return invalid_answer("response question IDs differ from request");
            }
            answer.check_against(question)?;
        }
        Ok(())
    }
}

impl Answer {
    pub(crate) fn check_against(&mut self, question: &Question) -> Result<(), ProviderError> {
        if let Question::Choice { choices, .. } = question {
            self.normalize_booleans(choices)?;
        }
        validate_answer(question, self)?;
        self.check_labels(question)
    }

    /// Retained rows may repeat the name of a level the caller labelled. Whoever
    /// reads them by name must see the level that the typed distribution holds.
    fn check_labels(&self, question: &Question) -> Result<(), ProviderError> {
        let (Question::Score { levels, .. }, Self::Score { .. }) = (question, self) else {
            return Ok(());
        };
        let rows = self.extra().get("probabilities").and_then(Value::as_array);
        let differs = |row: &Value| {
            let value = row.get("value").and_then(Value::as_i64);
            let level = levels.iter().find(|level| Some(level.value) == value);
            let asked = level.and_then(|level| level.label.as_deref());
            let named = row.get("label").filter(|label| !label.is_null());
            asked.is_some() && named.is_some_and(|label| label.as_str() != asked)
        };
        if rows.into_iter().flatten().any(differs) {
            return invalid_answer("score label differs from the requested rubric");
        }
        Ok(())
    }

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
        for (flag, label) in [(true, "true"), (false, "false")] {
            if !choices.iter().any(|opt| opt.value.as_bool() == Some(flag))
                || choices.iter().any(|opt| opt.value.as_str() == Some(label))
            {
                continue;
            }
            if choice.as_str() == Some(label) {
                *choice = flag.into();
            }
            if let Some(dist) = distribution
                && let Some(p) = dist.remove(&ChoiceValue::from(label))
                && dist.insert(flag.into(), p).is_some()
            {
                return invalid_answer("choice distribution contains duplicate alternatives");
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
                return invalid_answer("probability must be finite and within 0..=1");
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
                invalid_answer("score must be finite")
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

pub(super) fn validate_content(value: Option<&Value>, field: &str) -> Result<(), ProviderError> {
    if value.is_none_or(valid_content) {
        return Ok(());
    }
    Err(ProviderError::request(format!(
        "{field} must be a string, object, array, or null"
    )))
}

fn valid_content(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::Object(_) | Value::Array(_) | Value::Null
    )
}

/// Read a batch with the caller's per-question rules. Keep the label separate
/// from the error so only Live's scrubbed setup diagnostics can include it.
pub(crate) fn validate_questions<T>(
    questions: &[Question],
    check: fn(&Question) -> Result<T, ProviderError>,
) -> Result<Vec<T>, (&str, ProviderError)> {
    if questions.is_empty() {
        return Err((
            "0",
            ProviderError::request("at least one question is required"),
        ));
    }
    let mut names = BTreeSet::new();
    let mut checked = Vec::with_capacity(questions.len());
    for question in questions {
        let name = question.name();
        checked.push(check(question).map_err(|err| (name.unwrap_or("unnamed"), err))?);
        if let Some(id) = name
            && !names.insert(id)
        {
            return Err((
                id,
                ProviderError::request("question IDs must be nonempty and unique"),
            ));
        }
    }
    Ok(checked)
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
    validate_content(Some(instructions), "question instructions")?;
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
                if option.value.as_str() == Some("") {
                    return Err(ProviderError::request("choice label cannot be empty"));
                }
                if !seen.insert(&option.value) {
                    return Err(ProviderError::request("choice alternatives must be unique"));
                }
                validate_content(option.description.as_ref(), "choice description")?;
            }
            Ok(())
        }
        Question::Score { levels, .. } => {
            validate_level_count(levels.len())?;
            let named =
                |level: &ScoreLevel| level.label.as_ref().is_some_and(|l| !l.trim().is_empty());
            if levels.iter().any(|level| level.label.is_some()) && !levels.iter().all(named) {
                return Err(ProviderError::request("name every score level or none"));
            }
            // At most ten levels. Check the prefix to keep the first diagnostic in order.
            for (i, level) in levels.iter().enumerate() {
                if levels.iter().take(i).any(|old| old.value == level.value) {
                    return Err(ProviderError::request("score level values must be unique"));
                }
                validate_content(level.description.as_ref(), "score description")?;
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
        (_, Answer::Refusal { .. }) => {}
        (Question::Predicate { .. }, Answer::Predicate { distribution, .. }) => {
            let mut keys = distribution.iter().flat_map(BTreeMap::keys);
            if keys.any(|key| key.as_bool().is_none()) {
                return invalid_answer("predicate distribution contains a non-boolean alternative");
            }
        }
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
                return invalid_answer("choice answer is not among the requested alternatives");
            }
            if !distribution.iter().flat_map(BTreeMap::keys).all(known) {
                return invalid_answer("choice distribution contains an unknown alternative");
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
                return invalid_answer("score is outside the requested rubric");
            }
            let known = |k: &i64| levels.iter().any(|level| level.value == *k);
            if !distribution.iter().flat_map(BTreeMap::keys).all(known) {
                return invalid_answer("score distribution contains an unknown level");
            }
            if let Some(legend) = legend {
                if distribution.iter().any(|dist| dist.len() != levels.len()) {
                    return invalid_answer("score levels differ from the requested rubric");
                }
                let matches = |(idx, level): (usize, &ScoreLevel)| match &level.description {
                    Some(desc) => legend.get(&idx) == Some(desc),
                    None => legend.get(&idx) == Some(&Value::from(level.value)),
                };
                if legend.len() != levels.len() || !levels.iter().enumerate().all(matches) {
                    return invalid_answer("score legend differs from the requested rubric");
                }
            }
        }
        _ => return invalid_answer("answer kind differs from question kind"),
    }
    Ok(())
}

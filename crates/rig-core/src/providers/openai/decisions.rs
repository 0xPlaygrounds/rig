//! OpenAI Decisions wire (`POST .../decisions`) implementing [`Wire<Op = Decide>`].
//!
//! ```no_run
//! use rig_core::decision::{ChoiceOption, DecisionRequest, Question};
//! use rig_core::providers::openai::OpenAI;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAI::from_env()?.decisions("gpt-6-luna");
//! let request = DecisionRequest::new(
//!     "Yes, save this record.",
//!     vec![Question::choice(
//!         Some("action".into()),
//!         "What should happen next?",
//!         vec![ChoiceOption::new("SAVE"), ChoiceOption::new("ASK"), ChoiceOption::new(true)],
//!     )],
//! );
//! let response = model.call(request).await?;
//! # let _ = response;
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;

use serde::Deserialize;
use serde::de::{IgnoredAny, MapAccess, Visitor};
use serde_json::{Map, Value, json};

use crate::completion::Usage;
use crate::decision::{
    Answer, AnswerExtra, ChoiceValue, Decide, DecisionInput, DecisionMessage, DecisionPart,
    DecisionRequest, DecisionResponse, Question, validate_question,
};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::NoRedirects;
use crate::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Mode, Out, Wire, WireEvent, WireFrame,
};

use super::OpenAIConfig;
use super::wire::{chat::reported, encoded};

/// OpenAI's Decisions wire (`POST .../decisions`).
/// Direct encoding and GPT Live setup both reject predicate criteria in
/// addition to the provider-neutral batch checks.
#[derive(Clone, Debug, PartialEq)]
pub struct Decisions {
    /// Provider configuration (base URL, credentials, dialect).
    pub provider: OpenAIConfig,
    /// Decisions model identifier (for example `gpt-6-luna`).
    pub model: String,
}

impl Decisions {
    /// Create a Decisions wire for `model` on `provider`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }
}

/// Scrubbed decoder for OpenAI Decisions JSON replies.
///
/// Distribution keys must be unique after conversion to the answer's key type.
/// Rows prefer `level`, then `score`, then `value` for scores, and `choice`
/// before `value` otherwise. Repeated distribution members are rejected, but
/// refusals ignore distribution errors. Weights need not sum to one or favor
/// the selected alternative.
///
/// Missing or null usage fields stay absent. Selected counts must be unsigned
/// integers. Only a missing or null nested cache count selects the flat count.
/// Unknown root fields stay on the response. [`Answer::extra`] retains unknown
/// answer fields, including nested refusal extensions under `refusal`. A non-null
/// refusal takes precedence over answer data. Errors never quote rejected values.
#[derive(Default)]
pub struct DecisionsDecoder;

impl Decoder<Decide> for DecisionsDecoder {
    type Event = Vec<u8>;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        WireEvent::Known(frame.into_bytes())
    }

    fn decode(&mut self, event: Self::Event, out: Out<'_, Decide>) -> Result<Flow, ProviderError> {
        Ok(out.end(decode_response(&event)?))
    }
}

impl Wire for Decisions {
    type Op = Decide;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = Vec<u8>;
    type Decoder = DecisionsDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name).model(self.model.as_str())
    }

    fn encode(&self, request: DecisionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if self.model.trim().is_empty() {
            return Err(EncodeError::request("decisions model must be nonempty"));
        }
        validate_questions(&request.questions).map_err(|(_, err)| EncodeError::request(err))?;
        let uri = decisions_uri(&self.provider.base_url)?;
        let mut body = Map::new();
        body.insert("model".into(), Value::String(self.model.clone()));
        body.insert("input".into(), encode_input(request.input)?);
        let questions = request
            .questions
            .into_iter()
            .map(encode_question)
            .collect::<Result<Vec<_>, _>>()?;
        body.insert("questions".into(), Value::Array(questions));
        if let Some(safety) = request.safety_identifier {
            body.insert("safety_identifier".into(), Value::String(safety));
        }
        if let Some(extra) = request.extra {
            let Value::Object(extra) = extra else {
                return Err(EncodeError::request(
                    "decisions extra must be a JSON object",
                ));
            };
            if extra.contains_key("questions") {
                return Err(EncodeError::request(
                    "decisions extra must not override questions",
                ));
            }
            crate::json_utils::deep_merge(&mut body, extra);
        }
        let bytes = serde_json::to_vec(&Value::Object(body))?;
        let builder = http::Request::post(uri).header("Content-Type", "application/json");
        let mut out = encoded(&self.provider, builder, Body::Bytes(bytes))?;
        out.request.extensions_mut().insert(NoRedirects);
        Ok(out.with_scrubbed_error_body())
    }

    fn decoder(&self) -> Self::Decoder {
        DecisionsDecoder
    }

    fn with_model(&self, model: &str) -> Option<Self> {
        let mut next = self.clone();
        next.model = model.to_owned();
        Some(next)
    }
}

/// Validate that `base_url` is an absolute HTTP(S) URL and append `/decisions`.
fn decisions_uri(base_url: &str) -> Result<String, EncodeError> {
    let mut parsed = url::Url::parse(base_url)
        .map_err(|_| EncodeError::request("decisions base URL must be an absolute HTTP(S) URL"))?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || parsed.fragment().is_some()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(EncodeError::request(
            "decisions base URL must be an absolute HTTP(S) URL",
        ));
    }
    parsed
        .path_segments_mut()
        .map_err(|()| EncodeError::request("decisions base URL cannot be a base"))?
        .pop_if_empty()
        .push("decisions");
    Ok(parsed.into())
}

fn encode_input(input: DecisionInput) -> Result<Value, EncodeError> {
    match input {
        DecisionInput::Text(text) => Ok(Value::String(text)),
        DecisionInput::Value(value) => Ok(Value::String(serde_json::to_string(&value)?)),
        DecisionInput::Messages(messages) => {
            let encoded = messages
                .into_iter()
                .map(encode_message)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Value::Array(encoded))
        }
    }
}

fn encode_message(message: DecisionMessage) -> Result<Value, EncodeError> {
    let content = message
        .parts
        .into_iter()
        .map(|part| match part {
            DecisionPart::Text(text) => Ok(json!({
                "type": "input_text",
                "text": text,
            })),
            DecisionPart::Image { url, detail } => {
                let mut obj = Map::new();
                obj.insert("type".into(), Value::String("input_image".into()));
                obj.insert("image_url".into(), Value::String(url));
                if let Some(detail) = detail {
                    obj.insert("detail".into(), Value::String(detail.as_str().to_owned()));
                }
                Ok(Value::Object(obj))
            }
        })
        .collect::<Result<Vec<_>, EncodeError>>()?;
    Ok(json!({
        "role": "user",
        "content": content,
    }))
}

fn alternative(value: Value, description: Option<Value>) -> Value {
    match description {
        None => value,
        Some(description) => json!({ "value": value, "description": description }),
    }
}

pub(super) fn validate_questions(questions: &[Question]) -> Result<(), (&str, ProviderError)> {
    crate::decision::validate_questions(questions, |question| {
        validate_question(question)?;
        if matches!(question, Question::Predicate { criteria: Some(_), .. }) {
            return Err(ProviderError::request(
                "OpenAI Decisions predicate questions do not accept criteria",
            ));
        }
        Ok(())
    })
}

/// Encode a member of a batch accepted by `validate_questions`.
pub(super) fn encode_question(question: Question) -> Result<Value, EncodeError> {
    let (kind, name, instructions, options) = match question {
        Question::Predicate { name, instructions, .. } => ("predicate", name, instructions, None),
        Question::Choice {
            name,
            instructions,
            choices,
        } => {
            let choices = choices
                .into_iter()
                .map(|c| alternative(c.value.to_json_value(), c.description))
                .collect();
            ("choice", name, instructions, Some(("choices", choices)))
        }
        Question::Score {
            name,
            instructions,
            levels,
        } => {
            let levels = levels
                .into_iter()
                .map(|l| alternative(l.value.into(), l.description))
                .collect();
            ("score", name, instructions, Some(("levels", levels)))
        }
    };
    let mut obj = Map::new();
    obj.insert("type".into(), kind.into());
    if let Some(name) = name {
        obj.insert("name".into(), Value::String(name));
    }
    let instructions = match instructions {
        Value::String(text) => text,
        other => serde_json::to_string(&other)?,
    };
    obj.insert("instructions".into(), Value::String(instructions));
    if let Some((key, options)) = options {
        obj.insert(key.into(), Value::Array(options));
    }
    Ok(Value::Object(obj))
}

fn scrubbed_json_error(error: serde_json::Error) -> ProviderError {
    let category = match error.classify() {
        serde_json::error::Category::Io => "io",
        serde_json::error::Category::Syntax => "syntax",
        serde_json::error::Category::Data => "data",
        serde_json::error::Category::Eof => "eof",
    };
    ProviderError::Response(format!(
        "decisions decode error ({category} at line {}, column {})",
        error.line(),
        error.column()
    ))
}

fn decode_error(position: &str, category: &str) -> ProviderError {
    ProviderError::Response(format!("decisions decode error ({category} at {position})"))
}

#[derive(Deserialize)]
struct Reply {
    model: Option<String>,
    usage: Option<Value>,
    answers: Vec<WireAnswer>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

pub(crate) fn decode_response(payload: &[u8]) -> Result<DecisionResponse, ProviderError> {
    serde_json::from_slice::<Reply>(payload)
        .map_err(scrubbed_json_error)?
        .decode()
}

impl Reply {
    fn decode(self) -> Result<DecisionResponse, ProviderError> {
        Ok(DecisionResponse {
            model: self.model,
            usage: self.usage.as_ref().map(decode_usage).transpose()?,
            answers: self
                .answers
                .into_iter()
                .enumerate()
                .map(|(index, answer)| answer.decode(index))
                .collect::<Result<_, _>>()?,
            extra: self.extra,
            provider_request_id: None,
        })
    }
}

fn decode_usage(usage: &Value) -> Result<Usage, ProviderError> {
    if !usage.is_object() {
        return Err(decode_error("usage", "expected_object"));
    }
    let field = |path: &str| usage.pointer(path).filter(|v| !v.is_null());
    for key in ["/input_tokens_details", "/output_tokens_details"] {
        if field(key).is_some_and(|v| !v.is_object()) {
            return Err(decode_error(key, "expected_object"));
        }
    }
    let count = |path: &str| {
        field(path)
            .map(|v| v.as_u64().ok_or_else(|| decode_error(path, "expected_count")))
            .transpose()
    };
    let cached = match count("/input_tokens_details/cached_tokens")? {
        None => count("/cached_input_tokens")?,
        nested => nested,
    };
    let cost = reported::cost(Some(usage), &Map::new());
    if field("/cost").is_some() && cost.is_none() {
        return Err(decode_error("usage.cost", "invalid_cost"));
    }
    Ok(Usage::new()
        .input_tokens(count("/input_tokens")?)
        .output_tokens(count("/output_tokens")?)
        .total_tokens(count("/total_tokens")?)
        .cached_input_tokens(cached)
        .cache_creation_input_tokens(count("/input_tokens_details/cache_write_tokens")?)
        .reasoning_tokens(count("/output_tokens_details/reasoning_tokens")?)
        .cost(cost))
}

struct WireAnswer {
    name: Option<String>,
    distribution: Option<Distribution>,
    fields: Map<String, Value>,
}

impl<'de> Deserialize<'de> for WireAnswer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Collect;
        impl<'de> Visitor<'de> for Collect {
            type Value = WireAnswer;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an answer object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<WireAnswer, A::Error> {
                let mut name: Option<Option<String>> = None;
                let mut distribution = None;
                let mut fields = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "name" if name.is_some() => {
                            return Err(serde::de::Error::duplicate_field("name"));
                        }
                        "name" => name = Some(map.next_value()?),
                        "distribution" if distribution.is_some() => {
                            map.next_value::<Value>()?;
                            distribution = Some(Distribution::Duplicate);
                        }
                        "distribution" => distribution = Some(map.next_value()?),
                        _ => {
                            fields.insert(key, map.next_value()?);
                        }
                    }
                }
                Ok(WireAnswer {
                    name: name.flatten(),
                    distribution,
                    fields,
                })
            }
        }
        d.deserialize_map(Collect)
    }
}

fn refusal_reason(fields: &Map<String, Value>) -> Option<String> {
    fields
        .get("reason")
        .or_else(|| fields.get("message"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite())
}

fn answer_extra(mut fields: Map<String, Value>, known: &[&str]) -> AnswerExtra {
    fields.remove("type");
    for key in known {
        fields.remove(*key);
    }
    fields.into()
}

impl WireAnswer {
    fn decode(self, index: usize) -> Result<Answer, ProviderError> {
        let name = self.name;
        let mut fields = self.fields;
        let error = |field: &str, category| {
            decode_error(&format!("answers[{index}].{field}"), category)
        };
        if let Some(refusal) = fields.remove("refusal").filter(|v| !v.is_null()) {
            let reason = match refusal {
                Value::String(reason) => Some(reason),
                Value::Object(mut obj) => {
                    let reason = refusal_reason(&obj);
                    obj.remove("reason");
                    obj.remove("message");
                    if !obj.is_empty() {
                        fields.insert("refusal".into(), Value::Object(obj));
                    }
                    reason
                }
                _ => return Err(error("refusal", "expected_string_or_object")),
            };
            return Ok(Answer::Refusal {
                name,
                reason,
                extra: answer_extra(fields, &["choice", "score", "probability", "confidence"]),
            });
        }
        let required = |key: &str| {
            fields
                .get(key)
                .and_then(number)
                .ok_or_else(|| error(key, "expected_number"))
        };
        let confidence = || match fields.get("confidence") {
            None | Some(Value::Null) => Ok(None),
            Some(_) => required("confidence").map(Some),
        };
        let choices = |normalize: fn(ChoiceValue) -> ChoiceValue| {
            decode_distribution(
                self.distribution.as_ref(),
                index,
                &["choice", "value"],
                |s| Some(normalize(s.into())),
                |v| ChoiceValue::deserialize(v).ok().map(normalize),
            )
        };
        match fields.get("type").and_then(Value::as_str) {
            Some("refusal") => Ok(Answer::Refusal {
                name,
                reason: refusal_reason(&fields),
                extra: answer_extra(fields, &["reason", "message"]),
            }),
            Some("predicate") => Ok(Answer::Predicate {
                name,
                probability: required("probability")?,
                distribution: choices(|key| match key {
                    ChoiceValue::String(s) if s == "true" => true.into(),
                    ChoiceValue::String(s) if s == "false" => false.into(),
                    other => other,
                })?,
                extra: answer_extra(fields, &["probability"]),
            }),
            Some("choice") => Ok(Answer::Choice {
                name,
                choice: fields
                    .get("choice")
                    .and_then(|v| ChoiceValue::deserialize(v).ok())
                    .ok_or_else(|| error("choice", "expected_boolean_or_string"))?,
                confidence: confidence()?,
                distribution: choices(std::convert::identity)?,
                extra: answer_extra(fields, &["choice", "confidence"]),
            }),
            Some("score") => Ok(Answer::Score {
                name,
                score: required("score")?,
                confidence: confidence()?,
                distribution: decode_distribution(
                    self.distribution.as_ref(),
                    index,
                    &["level", "score", "value"],
                    |s| s.parse().ok(),
                    Value::as_i64,
                )?,
                legend: None,
                extra: answer_extra(fields, &["score", "confidence"]),
            }),
            _ => Err(error("type", "unknown_answer_type")),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Distribution {
    Rows(Vec<Members>),
    Object(Members),
    Null,
    // A refusal can follow even a malformed or repeated distribution.
    Invalid(IgnoredAny),
    #[serde(skip)]
    Duplicate,
}

// A JSON map would discard repeated members before the typed key check.
struct Members(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Members {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Collect;
        impl<'de> Visitor<'de> for Collect {
            type Value = Members;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a distribution object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Members, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Members(entries))
            }
        }
        d.deserialize_map(Collect)
    }
}

fn decode_distribution<K: Ord>(
    distribution: Option<&Distribution>,
    index: usize,
    aliases: &[&str],
    label: impl Fn(&str) -> Option<K>,
    value: impl Fn(&Value) -> Option<K>,
) -> Result<Option<BTreeMap<K, f64>>, ProviderError> {
    let error = |category| decode_error(&format!("answers[{index}].distribution"), category);
    let mut out = BTreeMap::new();
    let mut insert = |key: Option<K>, probability: &Value| {
        let key = key.ok_or_else(|| error("invalid_key"))?;
        let p = number(probability).ok_or_else(|| error("expected_number"))?;
        if out.insert(key, p).is_some() {
            return Err(error("duplicate_key"));
        }
        Ok(())
    };
    match distribution {
        None | Some(Distribution::Null) => return Ok(None),
        Some(Distribution::Duplicate) => return Err(error("duplicate_key")),
        Some(Distribution::Object(Members(entries))) => {
            for (key, p) in entries {
                insert(label(key), p)?;
            }
        }
        Some(Distribution::Rows(rows)) => {
            for Members(fields) in rows {
                let mut row = BTreeMap::new();
                for (key, v) in fields {
                    if (key == "probability" || aliases.contains(&key.as_str()))
                        && row.insert(key.as_str(), v).is_some()
                    {
                        return Err(error("duplicate_key"));
                    }
                }
                let key = aliases
                    .iter()
                    .find_map(|&alias| row.get(alias).copied())
                    .ok_or_else(|| error("missing_field"))?;
                let p = row.get("probability").ok_or_else(|| error("missing_field"))?;
                insert(value(key), p)?;
            }
        }
        Some(Distribution::Invalid(_)) => return Err(error("expected_object_or_array")),
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests;

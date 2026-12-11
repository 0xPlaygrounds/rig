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

use serde_json::{Map, Value, json};

use crate::completion::Usage;
use crate::decision::{
    Answer, ChoiceOption, ChoiceValue, Decide, DecisionInput, DecisionMessage, DecisionPart,
    DecisionRequest, DecisionResponse, Question, ScoreLevel, validate_question,
};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::NoRedirects;
use crate::json_utils::remove_preserving_order;
use crate::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Mode, Out, Wire, WireEvent, WireFrame,
};

use super::OpenAIConfig;
use super::wire::encoded;

/// OpenAI's Decisions wire (`POST .../decisions`).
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
/// Parse failures report only the JSON error category and line/column position,
/// never quoting rejected input values.
#[derive(Default)]
pub struct DecisionsDecoder;

impl Decoder<Decide> for DecisionsDecoder {
    type Event = Vec<u8>;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        WireEvent::Known(frame.into_bytes())
    }

    fn decode(&mut self, event: Self::Event, out: Out<'_, Decide>) -> Result<Flow, ProviderError> {
        let value: Value = serde_json::from_slice(&event).map_err(scrubbed_json_error)?;
        let response = decode_response(value)?;
        Ok(out.end(response))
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
        if request.questions.is_empty() {
            return Err(EncodeError::request("at least one question is required"));
        }
        let mut seen_names = std::collections::BTreeSet::new();
        for question in &request.questions {
            validate_question(question).map_err(|error| EncodeError::request(error.to_string()))?;
            if let Some(name) = question.name()
                && !seen_names.insert(name)
            {
                return Err(EncodeError::request(
                    "question IDs must be nonempty and unique",
                ));
            }
        }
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

fn encode_instructions(value: Value) -> Result<String, EncodeError> {
    match value {
        Value::String(text) => Ok(text),
        other => Ok(serde_json::to_string(&other)?),
    }
}

fn encode_choice_option(option: ChoiceOption) -> Value {
    match option.description {
        None => option.value.to_json_value(),
        Some(description) => json!({
            "value": option.value.to_json_value(),
            "description": description,
        }),
    }
}

fn encode_score_level(level: ScoreLevel) -> Value {
    match level.description {
        None => Value::from(level.value),
        Some(description) => json!({
            "value": level.value,
            "description": description,
        }),
    }
}

pub(crate) fn encode_question(question: Question) -> Result<Value, EncodeError> {
    let mut obj = Map::new();
    match question {
        Question::Predicate {
            name,
            instructions,
            criteria,
        } => {
            if criteria.is_some() {
                return Err(EncodeError::request(
                    "OpenAI Decisions predicate questions do not accept criteria",
                ));
            }
            obj.insert("type".into(), Value::String("predicate".into()));
            if let Some(name) = name {
                obj.insert("name".into(), Value::String(name));
            }
            obj.insert(
                "instructions".into(),
                Value::String(encode_instructions(instructions)?),
            );
        }
        Question::Choice {
            name,
            instructions,
            choices,
        } => {
            obj.insert("type".into(), Value::String("choice".into()));
            if let Some(name) = name {
                obj.insert("name".into(), Value::String(name));
            }
            obj.insert(
                "instructions".into(),
                Value::String(encode_instructions(instructions)?),
            );
            obj.insert(
                "choices".into(),
                Value::Array(choices.into_iter().map(encode_choice_option).collect()),
            );
        }
        Question::Score {
            name,
            instructions,
            levels,
        } => {
            obj.insert("type".into(), Value::String("score".into()));
            if let Some(name) = name {
                obj.insert("name".into(), Value::String(name));
            }
            obj.insert(
                "instructions".into(),
                Value::String(encode_instructions(instructions)?),
            );
            obj.insert(
                "levels".into(),
                Value::Array(levels.into_iter().map(encode_score_level).collect()),
            );
        }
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

pub(crate) fn decode_response(value: Value) -> Result<DecisionResponse, ProviderError> {
    let Value::Object(mut obj) = value else {
        return Err(decode_error("root", "expected_object"));
    };
    let model = match remove_preserving_order(&mut obj, "model") {
        Some(Value::String(model)) => Some(model),
        Some(Value::Null) | None => None,
        Some(_) => return Err(decode_error("model", "expected_string")),
    };
    let usage = match remove_preserving_order(&mut obj, "usage") {
        Some(Value::Object(usage_obj)) => Some(decode_usage(&usage_obj)),
        Some(Value::Null) | None => None,
        Some(_) => return Err(decode_error("usage", "expected_object")),
    };
    let raw_answers = match remove_preserving_order(&mut obj, "answers") {
        Some(Value::Array(items)) => items,
        _ => return Err(decode_error("answers", "expected_array")),
    };
    let mut answers = Vec::with_capacity(raw_answers.len());
    for (idx, item) in raw_answers.into_iter().enumerate() {
        answers.push(decode_answer(idx, item)?);
    }
    let extra: BTreeMap<String, Value> = obj.into_iter().collect();
    Ok(DecisionResponse {
        answers,
        model,
        usage,
        extra,
        provider_request_id: None,
    })
}

fn decode_usage(obj: &Map<String, Value>) -> Usage {
    let input = obj.get("input_tokens").and_then(Value::as_u64);
    let output = obj.get("output_tokens").and_then(Value::as_u64);
    let total = obj.get("total_tokens").and_then(Value::as_u64);
    let cached = obj
        .get("input_tokens_details")
        .and_then(Value::as_object)
        .and_then(|details| details.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| obj.get("cached_input_tokens").and_then(Value::as_u64));
    Usage::new()
        .input_tokens(input)
        .output_tokens(output)
        .total_tokens(total)
        .cached_input_tokens(cached)
}

fn decode_answer(index: usize, value: Value) -> Result<Answer, ProviderError> {
    let Value::Object(mut obj) = value else {
        return Err(decode_error(
            &format!("answers[{index}]"),
            "expected_object",
        ));
    };
    let name = match remove_preserving_order(&mut obj, "name") {
        Some(Value::String(name)) => Some(name),
        Some(Value::Null) | None => None,
        Some(_) => {
            return Err(decode_error(
                &format!("answers[{index}].name"),
                "expected_string",
            ));
        }
    };
    if let Some(refusal) = remove_preserving_order(&mut obj, "refusal").filter(|v| !v.is_null()) {
        let reason = match refusal {
            Value::String(reason) => Some(reason),
            Value::Object(ref map) => map
                .get("reason")
                .or_else(|| map.get("message"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            _ => {
                return Err(decode_error(
                    &format!("answers[{index}].refusal"),
                    "expected_string_or_object",
                ));
            }
        };
        return Ok(Answer::Refusal { name, reason });
    }
    let kind = remove_preserving_order(&mut obj, "type")
        .and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .ok_or_else(|| decode_error(&format!("answers[{index}].type"), "missing_or_invalid"))?;
    match kind.as_str() {
        "refusal" => {
            let reason = remove_preserving_order(&mut obj, "reason")
                .or_else(|| remove_preserving_order(&mut obj, "message"))
                .and_then(|v| match v {
                    Value::String(s) => Some(s),
                    _ => None,
                });
            Ok(Answer::Refusal { name, reason })
        }
        "predicate" => {
            let probability = required_f64(&obj, "probability", index)?;
            let distribution = remove_preserving_order(&mut obj, "distribution")
                .filter(|v| !v.is_null())
                .map(|v| decode_predicate_distribution(v, index))
                .transpose()?;
            Ok(Answer::Predicate {
                name,
                probability,
                distribution,
            })
        }
        "choice" => {
            let choice_raw = remove_preserving_order(&mut obj, "choice")
                .ok_or_else(|| decode_error(&format!("answers[{index}].choice"), "missing"))?;
            let choice = decode_choice_value(choice_raw, &format!("answers[{index}].choice"))?;
            let confidence = optional_f64(&obj, "confidence", index)?;
            let distribution = remove_preserving_order(&mut obj, "distribution")
                .filter(|v| !v.is_null())
                .map(|v| decode_choice_distribution(v, index))
                .transpose()?;
            Ok(Answer::Choice {
                name,
                choice,
                confidence,
                distribution,
            })
        }
        "score" => {
            let score = required_f64(&obj, "score", index)?;
            let confidence = optional_f64(&obj, "confidence", index)?;
            let distribution = remove_preserving_order(&mut obj, "distribution")
                .filter(|v| !v.is_null())
                .map(|v| decode_score_distribution(v, index))
                .transpose()?;
            Ok(Answer::Score {
                name,
                score,
                confidence,
                distribution,
                legend: None,
            })
        }
        _ => Err(decode_error(
            &format!("answers[{index}].type"),
            "unknown_answer_type",
        )),
    }
}

fn required_f64(obj: &Map<String, Value>, field: &str, index: usize) -> Result<f64, ProviderError> {
    let value = obj
        .get(field)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| decode_error(&format!("answers[{index}].{field}"), "expected_number"))?;
    Ok(value)
}

fn optional_f64(
    obj: &Map<String, Value>,
    field: &str,
    index: usize,
) -> Result<Option<f64>, ProviderError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| decode_error(&format!("answers[{index}].{field}"), "expected_number")),
    }
}

fn decode_choice_value(value: Value, position: &str) -> Result<ChoiceValue, ProviderError> {
    match value {
        Value::Bool(flag) => Ok(ChoiceValue::Boolean(flag)),
        Value::String(label) => Ok(ChoiceValue::String(label)),
        _ => Err(decode_error(position, "expected_boolean_or_string")),
    }
}

fn decode_predicate_distribution(
    value: Value,
    index: usize,
) -> Result<BTreeMap<ChoiceValue, f64>, ProviderError> {
    let raw = decode_choice_distribution(value, index)?;
    let mut out = BTreeMap::new();
    for (k, p) in raw {
        let key = match k {
            ChoiceValue::String(ref label) if label == "true" => ChoiceValue::Boolean(true),
            ChoiceValue::String(ref label) if label == "false" => ChoiceValue::Boolean(false),
            other => other,
        };
        if out.insert(key, p).is_some() {
            return Err(decode_error(
                &format!("answers[{index}].distribution"),
                "duplicate_key",
            ));
        }
    }
    Ok(out)
}

fn decode_choice_distribution(
    value: Value,
    index: usize,
) -> Result<BTreeMap<ChoiceValue, f64>, ProviderError> {
    let mut out = BTreeMap::new();
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let p = v.as_f64().filter(|p| p.is_finite()).ok_or_else(|| {
                    decode_error(&format!("answers[{index}].distribution"), "expected_number")
                })?;
                if out.insert(ChoiceValue::String(k), p).is_some() {
                    return Err(decode_error(
                        &format!("answers[{index}].distribution"),
                        "duplicate_key",
                    ));
                }
            }
            Ok(out)
        }
        Value::Array(items) => {
            for (entry_idx, entry) in items.into_iter().enumerate() {
                let Value::Object(mut map) = entry else {
                    return Err(decode_error(
                        &format!("answers[{index}].distribution[{entry_idx}]"),
                        "expected_object",
                    ));
                };
                let key_val = remove_preserving_order(&mut map, "choice")
                    .or_else(|| remove_preserving_order(&mut map, "value"))
                    .ok_or_else(|| {
                        decode_error(
                            &format!("answers[{index}].distribution[{entry_idx}].value"),
                            "missing",
                        )
                    })?;
                let key = decode_choice_value(
                    key_val,
                    &format!("answers[{index}].distribution[{entry_idx}].value"),
                )?;
                let p = map
                    .get("probability")
                    .and_then(Value::as_f64)
                    .filter(|p| p.is_finite())
                    .ok_or_else(|| {
                        decode_error(
                            &format!("answers[{index}].distribution[{entry_idx}].probability"),
                            "expected_number",
                        )
                    })?;
                if out.insert(key, p).is_some() {
                    return Err(decode_error(
                        &format!("answers[{index}].distribution[{entry_idx}].value"),
                        "duplicate_key",
                    ));
                }
            }
            Ok(out)
        }
        _ => Err(decode_error(
            &format!("answers[{index}].distribution"),
            "expected_object_or_array",
        )),
    }
}

fn decode_score_distribution(
    value: Value,
    index: usize,
) -> Result<BTreeMap<i64, f64>, ProviderError> {
    let mut out = BTreeMap::new();
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let level = k.parse::<i64>().map_err(|_| {
                    decode_error(
                        &format!("answers[{index}].distribution"),
                        "expected_integer_key",
                    )
                })?;
                let p = v.as_f64().filter(|p| p.is_finite()).ok_or_else(|| {
                    decode_error(&format!("answers[{index}].distribution"), "expected_number")
                })?;
                out.insert(level, p);
            }
            Ok(out)
        }
        Value::Array(items) => {
            for (entry_idx, entry) in items.into_iter().enumerate() {
                let Value::Object(map) = entry else {
                    return Err(decode_error(
                        &format!("answers[{index}].distribution[{entry_idx}]"),
                        "expected_object",
                    ));
                };
                let level = map
                    .get("level")
                    .or_else(|| map.get("score"))
                    .or_else(|| map.get("value"))
                    .and_then(Value::as_i64)
                    .ok_or_else(|| {
                        decode_error(
                            &format!("answers[{index}].distribution[{entry_idx}].level"),
                            "expected_integer",
                        )
                    })?;
                let p = map
                    .get("probability")
                    .and_then(Value::as_f64)
                    .filter(|p| p.is_finite())
                    .ok_or_else(|| {
                        decode_error(
                            &format!("answers[{index}].distribution[{entry_idx}].probability"),
                            "expected_number",
                        )
                    })?;
                out.insert(level, p);
            }
            Ok(out)
        }
        _ => Err(decode_error(
            &format!("answers[{index}].distribution"),
            "expected_object_or_array",
        )),
    }
}

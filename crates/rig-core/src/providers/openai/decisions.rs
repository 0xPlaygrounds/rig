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

mod distribution;

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::completion::Usage;
use crate::decision::{
    Answer, AnswerExtra, ChoiceValue, Decide, DecisionInput, DecisionMessage, DecisionPart,
    DecisionRequest, DecisionResponse, Question, validate_question,
};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{NoRedirects, RequestBody};
use crate::json_utils::{Lenient, remove_preserving_order};
use crate::providers::internal::wire::decode_known;
use crate::providers::internal::{object, set_fields};
use crate::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Mode, Out, Wire, WireEvent, WireFrame,
};

pub(super) use self::distribution::Members;
use self::distribution::decode_distribution;
use super::OpenAIConfig;
use super::wire::{Route, chat::reported, encoded, json_post_to};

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

/// A named question's checked answer or its local error, in request order.
pub struct QuestionOutcome {
    /// Request identity, even when the answer is malformed.
    pub name: String,
    /// Original zero-based position in the provider array.
    pub wire_index: usize,
    /// A refusal is a valid answer. A malformed or unoffered answer is an error.
    pub result: Result<Answer, ProviderError>,
}

impl Decisions {
    /// Decode a named batch with positional score rubrics and ordered probability rows.
    /// Unlike the ordinary strict call, a bad answer does not discard valid siblings.
    ///
    /// # Errors
    /// Rejects invalid requests, malformed envelopes and ambiguous or missing identities.
    pub fn decode_partial(
        questions: &[Question],
        payload: &[u8],
    ) -> Result<DecisionResponse<Vec<QuestionOutcome>>, ProviderError> {
        validate_questions(questions, true).map_err(|(_, err)| err)?;
        decode_reply(payload, |rows| {
            let framing = || decode_error("answers", "expected_unique_named_batch");
            if rows.len() != questions.len() {
                return Err(framing());
            }
            let mut named = BTreeMap::new();
            for (wire_index, row) in rows.into_iter().enumerate() {
                let mut names = row.0.iter().filter(|(key, _)| key == "name");
                let raw = names.next().ok_or_else(framing)?.1;
                let name: String = decode_known(raw.get().as_bytes()).map_err(|_| framing())?;
                if names.next().is_some() || named.insert(name, (wire_index, row)).is_some() {
                    return Err(framing());
                }
            }
            let outcome = |question: &Question| {
                let row = question.name().and_then(|id| named.remove_entry(id));
                let (name, (wire_index, row)) = row.ok_or_else(framing)?;
                let result = row.decode(wire_index, true).and_then(|mut answer| {
                    answer.check_against(question)?;
                    Ok(answer)
                });
                Ok(QuestionOutcome {
                    name,
                    wire_index,
                    result,
                })
            };
            questions.iter().map(outcome).collect()
        })
    }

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
/// before `value` otherwise. Recognized answer and distribution members must
/// be unique. Refusals ignore distribution errors. Weights need not sum to
/// one or favor the selected alternative.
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
        let response = decode_response(&event)?;
        Ok(out.end_json(event, response))
    }
}

impl Wire for Decisions {
    crate::wire::unreassembled!(Decide, DecisionsDecoder);

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name).model(self.model.as_str())
    }

    fn encode(&self, request: DecisionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if self.model.trim().is_empty() {
            return Err(EncodeError::request("decisions model must be nonempty"));
        }
        validate_questions(&request.questions, false)
            .map_err(|(_, err)| EncodeError::request(err))?;
        let uri = decisions_uri(&self.provider.base_url)?;
        let input = encode_input(request.input)?;
        let questions = request
            .questions
            .into_iter()
            .map(|q| encode_question(q, false))
            .collect::<Result<_, _>>()?;
        let mut body = set_fields([
            ("model", Some(self.model.clone().into())),
            ("input", Some(input)),
            ("questions", Some(Value::Array(questions))),
            (
                "safety_identifier",
                request.safety_identifier.map(Value::String),
            ),
        ]);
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
        let mut out = json_post_to(&self.provider, uri, &Value::Object(body))?;
        out.request.extensions_mut().insert(NoRedirects);
        Ok(out.with_scrubbed_error_body())
    }

    fn decoder(&self) -> Self::Decoder {
        DecisionsDecoder
    }
}

/// Header-free evidence from one Decisions POST. Bodies are sensitive.
pub enum ExchangeEvent<'a> {
    /// Exact serialized request, before transport admission.
    Request(&'a [u8]),
    /// Status before any body reads.
    Status(http::StatusCode),
    /// One response chunk, including error bodies.
    Chunk(&'a [u8]),
}

/// A single-attempt exchange did not complete. Status codes are observations, not errors.
#[derive(Debug, thiserror::Error)]
pub enum ExchangeError {
    /// The endpoint or authenticated request could not be constructed.
    #[error("invalid Decisions request")]
    Request,
    /// The transport reported a transient failure before any status arrived.
    #[error("Decisions transport unavailable")]
    Unavailable,
    /// No response head arrived.
    #[error("Decisions transport failed")]
    Transport,
    /// The response was interrupted after its status was reported.
    #[error("Decisions body interrupted")]
    Interrupted,
}

pub(crate) fn post_request(
    provider: &OpenAIConfig,
    body: bytes::Bytes,
) -> Result<http::Request<RequestBody>, ExchangeError> {
    let uri = decisions_uri(&provider.base_url).map_err(|_| ExchangeError::Request)?;
    let builder = http::Request::post(uri).header("Content-Type", "application/json");
    let body = Body::Bytes(body.into());
    let encoded = encoded(provider, builder.extension(NoRedirects), body);
    let request = encoded.map_err(|_| ExchangeError::Request)?.request;
    Ok(request.map(Body::into_request))
}

/// Validate that `base_url` is an absolute HTTP(S) URL and append `/decisions`.
fn decisions_uri(base_url: &str) -> Result<String, EncodeError> {
    let invalid = || EncodeError::request("decisions base URL must be an absolute HTTP(S) URL");
    let mut parsed = url::Url::parse(base_url).map_err(|_| invalid())?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || parsed.fragment().is_some()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(invalid());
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
        DecisionInput::Messages(messages) => Ok(Value::Array(
            messages.into_iter().map(encode_message).collect(),
        )),
    }
}

fn encode_message(message: DecisionMessage) -> Value {
    let content = message
        .parts
        .into_iter()
        .map(|part| match part {
            DecisionPart::Text(text) => Route::Responses.text_part(text),
            DecisionPart::Image { url, detail } => Value::Object(set_fields([
                ("type", Some("input_image".into())),
                ("image_url", Some(url.into())),
                ("detail", detail.map(|detail| detail.as_str().into())),
            ])),
        })
        .collect::<Vec<_>>();
    object! {"role": "user", "content": content}
}

pub(super) fn validate_questions(
    questions: &[Question],
    positional: bool,
) -> Result<(), (&str, ProviderError)> {
    crate::decision::validate_questions(questions, |question| {
        validate_question(question)?;
        if positional && let Question::Score { levels, .. } = question {
            for (at, level) in (0_i64..).zip(levels) {
                let valid = level
                    .description
                    .as_ref()
                    .and_then(Value::as_object)
                    .is_some_and(|row| {
                        row.get("label")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                            && row.get("description").is_none_or(Value::is_string)
                            && row
                                .keys()
                                .all(|key| matches!(key.as_str(), "label" | "description"))
                    });
                if level.value != at || !valid {
                    return Err(ProviderError::request(
                        "expected labelled score levels in position order from zero",
                    ));
                }
            }
        }
        if matches!(
            question,
            Question::Predicate {
                criteria: Some(_),
                ..
            }
        ) {
            return Err(ProviderError::request(
                "OpenAI Decisions predicate questions do not accept criteria",
            ));
        }
        Ok(())
    })
}

/// Encode a member of a batch accepted by `validate_questions`.
pub(super) fn encode_question(question: Question, positional: bool) -> Result<Value, EncodeError> {
    let (kind, name, instructions, options) = match question {
        Question::Predicate {
            name, instructions, ..
        } => ("predicate", name, instructions, None),
        Question::Choice {
            name,
            instructions,
            choices,
        } => {
            let choices = choices
                .into_iter()
                .map(|c| {
                    Value::Object(set_fields([
                        ("value", Some(c.value.into_json_value())),
                        ("description", c.description),
                    ]))
                })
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
                .map(|l| match l.description {
                    Some(row) if positional => row,
                    None => l.value.into(),
                    Some(description) => object! {"value": l.value, "description": description},
                })
                .collect();
            ("score", name, instructions, Some(("levels", levels)))
        }
    };
    let instructions = match instructions {
        Value::String(text) => text,
        other => serde_json::to_string(&other)?,
    };
    let mut obj = set_fields([
        ("type", Some(kind.into())),
        ("name", name.map(Value::String)),
        ("instructions", Some(Value::String(instructions))),
    ]);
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
    decode_error(
        format_args!("line {}, column {}", error.line(), error.column()),
        category,
    )
}

fn decode_error(position: impl std::fmt::Display, category: &str) -> ProviderError {
    ProviderError::Response(format!("decisions decode error ({category} at {position})"))
}

#[derive(Deserialize)]
struct Reply<'a> {
    model: Option<String>,
    usage: Option<Value>,
    #[serde(borrow)]
    answers: Vec<Members<&'a RawValue>>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

pub(crate) fn decode_response(
    payload: &[u8],
) -> Result<DecisionResponse<Vec<Answer>>, ProviderError> {
    decode_batch(payload, false)
}

pub(super) fn decode_batch(
    payload: &[u8],
    ordered: bool,
) -> Result<DecisionResponse<Vec<Answer>>, ProviderError> {
    decode_reply(payload, |rows| {
        let rows = rows.into_iter().enumerate();
        rows.map(|(index, answer)| answer.decode(index, ordered))
            .collect()
    })
}

fn decode_reply<'a, A>(
    payload: &'a [u8],
    answers: impl FnOnce(Vec<Members<&'a RawValue>>) -> Result<A, ProviderError>,
) -> Result<DecisionResponse<A>, ProviderError> {
    let reply: Reply<'a> = decode_known(payload).map_err(scrubbed_json_error)?;
    Ok(DecisionResponse {
        model: reply.model,
        usage: reply.usage.as_ref().map(decode_usage).transpose()?,
        answers: answers(reply.answers)?,
        extra: reply.extra,
        provider_request_id: None,
    })
}

fn decode_usage(usage: &Value) -> Result<Usage, ProviderError> {
    if !usage.is_object() {
        return Err(decode_error("usage", "expected_object"));
    }
    for key in ["/input_tokens_details", "/output_tokens_details"] {
        if usage.at(key).is_some_and(|v| !v.is_object()) {
            return Err(decode_error(key, "expected_object"));
        }
    }
    let count = |path: &str| {
        usage
            .at(path)
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| decode_error(path, "expected_count"))
            })
            .transpose()
    };
    let cached = match count("/input_tokens_details/cached_tokens")? {
        None => count("/cached_input_tokens")?,
        nested => nested,
    };
    let cost = reported::usage_cost(usage);
    if usage.at("/cost").is_some() && cost.is_none() {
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

fn take_refusal_reason(fields: &mut Map<String, Value>) -> Option<String> {
    let reason = remove_preserving_order(fields, "reason");
    let message = remove_preserving_order(fields, "message");
    match reason.or(message) {
        Some(Value::String(reason)) => Some(reason),
        _ => None,
    }
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite())
}

fn answer_extra(mut fields: Map<String, Value>, known: &[&str]) -> AnswerExtra {
    fields.retain(|key, _| key != "type" && !known.contains(&key.as_str()));
    fields.into()
}

impl Members<&RawValue> {
    fn decode(self, index: usize, ordered: bool) -> Result<Answer, ProviderError> {
        let error = |field: &str, category| {
            decode_error(format_args!("answers[{index}].{field}"), category)
        };
        let mut fields = Map::new();
        let mut distribution = None;
        let mut repeated = false;
        for (key, raw) in self.0 {
            // Defer even the shape check until we know this isn't a refusal.
            let rows = ordered && key == "probabilities";
            if rows || key == "distribution" {
                let field = if rows {
                    "probabilities"
                } else {
                    "distribution"
                };
                repeated |= distribution.replace((field, raw)).is_some();
                // Rows also stay in the extension, in provider order.
                if !rows {
                    continue;
                }
            }
            let known = matches!(
                key.as_str(),
                "name"
                    | "type"
                    | "probability"
                    | "choice"
                    | "score"
                    | "confidence"
                    | "refusal"
                    | "reason"
                    | "message"
            );
            if known && fields.contains_key(&key) {
                return Err(error(&key, "duplicate_key"));
            }
            let value = if key == "refusal" && raw.get().starts_with('{') {
                let Members(entries) =
                    decode_known::<Members>(raw.get().as_bytes()).map_err(scrubbed_json_error)?;
                let mut obj = Map::new();
                for (key, value) in entries {
                    if matches!(key.as_str(), "reason" | "message") && obj.contains_key(&key) {
                        return Err(error("refusal", "duplicate_key"));
                    }
                    obj.insert(key, value);
                }
                Value::Object(obj)
            } else {
                decode_known(raw.get().as_bytes()).map_err(scrubbed_json_error)?
            };
            fields.insert(key, value);
        }
        let name = match remove_preserving_order(&mut fields, "name") {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) => Some(name),
            _ => return Err(error("name", "expected_string")),
        };
        let refusal = remove_preserving_order(&mut fields, "refusal").filter(|v| !v.is_null());
        if refusal.is_some() || fields.get("type").and_then(Value::as_str) == Some("refusal") {
            let outer = take_refusal_reason(&mut fields);
            let reason = match refusal {
                None => outer,
                Some(Value::String(reason)) => Some(reason),
                Some(Value::Object(mut obj)) => {
                    let reason = take_refusal_reason(&mut obj);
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
        if repeated {
            return Err(error("distribution", "duplicate_key"));
        }
        let at = (
            index,
            distribution.map_or("distribution", |(field, _)| field),
        );
        let distribution = distribution
            .map(|(_, raw)| decode_known(raw.get().as_bytes()))
            .transpose()
            .map_err(scrubbed_json_error)?;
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
        let choices = |distribution, normalize: fn(ChoiceValue) -> ChoiceValue| {
            decode_distribution(
                distribution,
                at,
                ["choice", "value"],
                |s| Some(normalize(s.into())),
                |v| ChoiceValue::deserialize(v).ok().map(normalize),
            )
        };
        match fields.get("type").and_then(Value::as_str) {
            Some("predicate") => Ok(Answer::Predicate {
                name,
                probability: required("probability")?,
                distribution: choices(distribution, |key| match key {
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
                distribution: choices(distribution, std::convert::identity)?,
                extra: answer_extra(fields, &["choice", "confidence"]),
            }),
            Some("score") => Ok(Answer::Score {
                name,
                score: required("score")?,
                confidence: confidence()?,
                distribution: decode_distribution(
                    distribution,
                    at,
                    ["level", "score", "value"],
                    |s| s.parse().ok(),
                    |v| v.as_i64(),
                )?,
                legend: None,
                extra: answer_extra(fields, &["score", "confidence"]),
            }),
            _ => Err(error("type", "unknown_answer_type")),
        }
    }
}

#[cfg(test)]
mod tests;

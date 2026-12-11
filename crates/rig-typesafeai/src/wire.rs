//! TypeSafe's `POST /v1/systemone` wire implementing [`Wire<Op = Decide>`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use rig_core::client::{EnvError, env};
use rig_core::decision::{
    Answer, ChoiceValue, Decide, DecisionInput, DecisionRequest, DecisionResponse, Question,
    validate_question,
};
use rig_core::driver::Model;
use rig_core::error::{EncodeError, ProviderError};
use rig_core::http_client::{DynHttpClient, HttpClientExt};
use rig_core::providers::openrouter::extension::ProviderPreferences;
use rig_core::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Framing, Mode, Out, Secret, Wire, WireEvent,
    WireFrame,
};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::types;

/// The settings of Jev's `POST /v1/systemone` endpoint, which are also its
/// wire. [`connect`](Self::connect) puts them on a transport as a [`Jev`]
/// client.
///
/// Credentials are redacted when this configuration is printed or serialized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JevConfig {
    token: Secret,
    model: String,
    endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<ProviderPreferences>,
}

impl JevConfig {
    /// Use `jev-latest` at the Typesafe API.
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into().into(),
            model: "jev-latest".into(),
            endpoint: "https://api.typesafe.ai/v1/systemone".into(),
            provider: None,
        }
    }

    /// Read the credential from `JEV_TOKEN` without loading a secrets file.
    pub fn from_env() -> Result<Self, EnvError> {
        let token = env::required("JEV_TOKEN")?;
        if token.trim().is_empty() {
            return Err(EnvError::Invalid {
                name: "JEV_TOKEN",
                detail: "credential is empty".into(),
            });
        }
        Ok(Self::new(token))
    }

    /// Set the bearer credential. A stored configuration loads with an empty
    /// one, so set it again before sending.
    pub fn with_token(mut self, token: impl Into<Secret>) -> Self {
        self.token = token.into();
        self
    }

    /// Select the provider model identifier.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set the complete endpoint URL, including `/v1/systemone`.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Send `preferences` as the request's `provider` object, which
    /// OpenRouter's `/systemone` routes by. Set it only with an OpenRouter
    /// endpoint.
    pub fn provider(mut self, preferences: ProviderPreferences) -> Self {
        self.provider = Some(preferences);
        self
    }

    /// A client that sends these settings' requests through `http`.
    pub fn connect(self, http: impl HttpClientExt + 'static) -> Jev {
        Jev {
            config: self,
            http: DynHttpClient::new(http),
        }
    }

    /// A client that sends through the shared reqwest client, built once
    /// per process.
    #[cfg(feature = "reqwest")]
    pub fn client(self) -> Jev {
        self.connect(rig_reqwest::shared())
    }
}

/// Jev: its [`JevConfig`] on a transport. The model it builds sends through
/// that transport.
#[derive(Debug, Clone)]
pub struct Jev {
    config: JevConfig,
    http: DynHttpClient,
}

impl Jev {
    /// `jev-latest` at the Typesafe API with `token`, on the shared reqwest
    /// client.
    #[cfg(feature = "reqwest")]
    pub fn new(token: impl Into<String>) -> Self {
        JevConfig::new(token).client()
    }

    /// The credential from `JEV_TOKEN`, on the shared reqwest client.
    #[cfg(feature = "reqwest")]
    pub fn from_env() -> Result<Self, EnvError> {
        Ok(JevConfig::from_env()?.client())
    }

    /// The settings this client sends with.
    pub fn config(&self) -> &JevConfig {
        &self.config
    }

    /// The evaluation model: the configured Jev model on this client's
    /// transport.
    pub fn evaluation(&self) -> Model<JevConfig> {
        Model::new(self.config.clone(), self.http.clone())
    }
}

/// Decoder for TypeSafe Jev `POST /v1/systemone` JSON replies.
#[derive(Default)]
pub struct JevDecoder;

impl Decoder<Decide> for JevDecoder {
    type Event = Vec<u8>;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        WireEvent::Known(frame.into_bytes())
    }

    fn decode(&mut self, event: Self::Event, out: Out<'_, Decide>) -> Result<Flow, ProviderError> {
        let reply: types::Response =
            serde_json::from_slice(&event).map_err(scrubbed_jev_json_error)?;
        let raw_answers = decode_unique_answers(reply.answers.get())?;
        let mut answers = Vec::with_capacity(raw_answers.len());
        for (id, answer) in raw_answers {
            answers.push(convert_answer(id, answer)?);
        }
        let extra = match serde_json::from_slice::<Value>(&event) {
            Ok(Value::Object(mut obj)) => {
                rig_core::json_utils::remove_preserving_order(&mut obj, "model");
                rig_core::json_utils::remove_preserving_order(&mut obj, "answers");
                rig_core::json_utils::remove_preserving_order(&mut obj, "usage");
                obj.into_iter().collect()
            }
            _ => BTreeMap::new(),
        };
        Ok(out.end(DecisionResponse {
            answers,
            model: Some(reply.model),
            usage: reply.usage,
            extra,
            provider_request_id: None,
        }))
    }
}

impl Wire for JevConfig {
    type Op = Decide;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = Vec<u8>;
    type Decoder = JevDecoder;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new("typesafeai").model(self.model.as_str())
    }

    fn encode(&self, request: DecisionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if self.token.is_empty() || self.model.trim().is_empty() {
            return Err(EncodeError::request(
                "credential and model must be nonempty",
            ));
        }
        if request.questions.is_empty() {
            return Err(EncodeError::request("at least one question is required"));
        }
        let state = match request.input {
            DecisionInput::Text(text) => Value::String(text),
            DecisionInput::Value(Value::Null) => {
                return Err(EncodeError::request("evaluation state cannot be null"));
            }
            DecisionInput::Value(value) => value,
            DecisionInput::Messages(_) => {
                return Err(EncodeError::request(
                    "Jev does not support multimodal message inputs",
                ));
            }
        };
        let mut questions = BTreeMap::new();
        for question in request.questions {
            validate_question(&question)
                .map_err(|error| EncodeError::request(error.to_string()))?;
            let id = question
                .name()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| EncodeError::request("Jev requires every question to have a name"))?
                .to_owned();
            let encoded_q = convert_question(question)?;
            if questions.insert(id, encoded_q).is_some() {
                return Err(EncodeError::request(
                    "question IDs must be nonempty and unique",
                ));
            }
        }
        #[derive(Serialize)]
        struct Payload<'a> {
            model: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            provider: Option<&'a ProviderPreferences>,
            state: Value,
            questions: BTreeMap<String, types::Question>,
        }
        let mut body = serde_json::to_value(Payload {
            model: &self.model,
            provider: self.provider.as_ref(),
            state,
            questions,
        })?;
        if let Some(extra) = request.extra {
            let Value::Object(extra) = extra else {
                return Err(EncodeError::request("Jev extra must be a JSON object"));
            };
            if extra.contains_key("questions") {
                return Err(EncodeError::request(
                    "Jev extra must not override questions",
                ));
            }
            if let Value::Object(map) = &mut body {
                rig_core::json_utils::deep_merge(map, extra);
            }
        }
        let mut authorization =
            http::HeaderValue::from_str(&format!("Bearer {}", self.token.expose()))
                .map_err(EncodeError::request)?;
        authorization.set_sensitive(true);
        let request = http::Request::post(&self.endpoint)
            .header(http::header::CONTENT_TYPE, "application/json")
            .header(http::header::AUTHORIZATION, authorization)
            .body(Body::Bytes(serde_json::to_vec(&body)?))?;
        Ok(Encoded::new(request, Framing::Whole)
            .with_request_id_header(Some("x-typesafe-request-id")))
    }

    fn decoder(&self) -> Self::Decoder {
        JevDecoder
    }
}

fn convert_question(question: Question) -> Result<types::Question, EncodeError> {
    match question {
        Question::Predicate {
            instructions,
            criteria,
            ..
        } => Ok(types::Question::Noul {
            instructions,
            criteria,
        }),
        Question::Choice {
            instructions,
            choices,
            ..
        } => {
            let mut criteria = BTreeMap::new();
            for option in choices {
                let key = option.value.wire_key();
                if criteria.insert(key, option.description).is_some() {
                    return Err(EncodeError::request(
                        "Jev choice wire labels must be unique",
                    ));
                }
            }
            Ok(types::Question::Choice {
                instructions,
                criteria,
            })
        }
        Question::Score {
            instructions,
            levels,
            ..
        } => {
            for (idx, level) in levels.iter().enumerate() {
                if i64::try_from(idx).ok() != Some(level.value) {
                    return Err(EncodeError::request(
                        "Jev score levels must be zero-based consecutive indices",
                    ));
                }
            }
            let criteria = levels
                .into_iter()
                .map(|level| {
                    level
                        .description
                        .unwrap_or_else(|| Value::from(level.value))
                })
                .collect();
            Ok(types::Question::Score {
                instructions,
                criteria,
            })
        }
    }
}

fn valid_probability(value: f64) -> Result<(), ProviderError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(ProviderError::Response(
            "probability or confidence is outside [0, 1]".into(),
        ));
    }
    Ok(())
}

fn rounded_to_hundredths(probabilities: &BTreeMap<String, f64>) -> bool {
    probabilities.values().all(|value| {
        let cents = value * 100.0;
        (cents - cents.round()).abs() <= 1e-9
    })
}

fn validate_jev_distribution(probabilities: &BTreeMap<String, f64>) -> Result<(), ProviderError> {
    for &weight in probabilities.values() {
        valid_probability(weight)?;
    }
    // Recorded Jev responses round probabilities to hundredths independently.
    let tolerance = if rounded_to_hundredths(probabilities) {
        (probabilities.len() as f64 * 0.005).min(0.02) + 1e-12
    } else {
        1e-3
    };
    if (probabilities.values().sum::<f64>() - 1.0).abs() > tolerance {
        return Err(ProviderError::Response(
            "probabilities do not sum to one".into(),
        ));
    }
    Ok(())
}

fn scrubbed_jev_json_error(error: serde_json::Error) -> ProviderError {
    let category = match error.classify() {
        serde_json::error::Category::Io => "io",
        serde_json::error::Category::Syntax => "syntax",
        serde_json::error::Category::Data => "data",
        serde_json::error::Category::Eof => "eof",
    };
    ProviderError::Response(format!(
        "jev decode error ({category} at line {} column {})",
        error.line(),
        error.column()
    ))
}

fn convert_answer(id: String, answer: types::Answer) -> Result<Answer, ProviderError> {
    match answer {
        types::Answer::Noul { noul } => {
            valid_probability(noul)?;
            Ok(Answer::Predicate {
                name: Some(id),
                probability: noul,
                distribution: None,
            })
        }
        types::Answer::Choice {
            choice,
            probabilities,
            confidence,
        } => {
            validate_jev_distribution(&probabilities)?;
            valid_probability(confidence)?;
            let selected = probabilities.get(&choice).copied().ok_or_else(|| {
                ProviderError::Response("selected choice has no probability".into())
            })?;
            if probabilities.values().any(|p| *p > selected + 1e-6) {
                return Err(ProviderError::Response(
                    "selected choice is not a maximum".into(),
                ));
            }
            let distribution = probabilities
                .into_iter()
                .map(|(k, p)| (ChoiceValue::String(k), p))
                .collect();
            Ok(Answer::Choice {
                name: Some(id),
                choice: ChoiceValue::String(choice),
                confidence: Some(confidence),
                distribution: Some(distribution),
            })
        }
        types::Answer::Score {
            score,
            probabilities,
            legend,
            confidence,
        } => {
            if probabilities.len() < 2 || !legend.keys().eq(probabilities.keys()) {
                return Err(ProviderError::Response(
                    "score levels differ from the requested rubric".into(),
                ));
            }
            validate_jev_distribution(&probabilities)?;
            valid_probability(confidence)?;
            let count = probabilities.len();
            let mut dist = BTreeMap::new();
            let mut parsed_legend = BTreeMap::new();
            let mut mean = 0.0_f64;
            let total = probabilities.values().sum::<f64>();
            for idx in 0..count {
                let key = idx.to_string();
                let Some(&p) = probabilities.get(&key) else {
                    return Err(ProviderError::Response(
                        "score levels differ from the requested rubric".into(),
                    ));
                };
                let Some(desc) = legend.get(&key) else {
                    return Err(ProviderError::Response(
                        "score levels differ from the requested rubric".into(),
                    ));
                };
                mean += idx as f64 * p;
                let level = i64::try_from(idx)
                    .map_err(|_| ProviderError::Response("score level out of range".into()))?;
                dist.insert(level, p);
                parsed_legend.insert(idx, desc.clone());
            }
            mean /= total;
            if !score.is_finite() || score < 0.0 || score > (count - 1) as f64 {
                return Err(ProviderError::Response(
                    "score is outside the rubric".into(),
                ));
            }
            let weight_error = if rounded_to_hundredths(&probabilities) {
                (0..count)
                    .map(|idx| (idx as f64 - mean).abs() * 0.005)
                    .sum::<f64>()
            } else {
                0.0
            };
            if (score - mean).abs() > weight_error + 0.005 + 1e-12 {
                return Err(ProviderError::Response(
                    "score differs from the probability-weighted mean".into(),
                ));
            }
            Ok(Answer::Score {
                name: Some(id),
                score,
                confidence: Some(confidence),
                distribution: Some(dist),
                legend: Some(parsed_legend),
            })
        }
    }
}

fn decode_unique_answers(raw: &str) -> Result<BTreeMap<String, types::Answer>, ProviderError> {
    struct UniqueAnswers;
    impl<'de> Visitor<'de> for UniqueAnswers {
        type Value = BTreeMap<String, types::Answer>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object of unique question IDs to Jev answers")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut seen = BTreeSet::new();
            let mut out = BTreeMap::new();
            while let Some((id, answer)) = map.next_entry::<String, types::Answer>()? {
                if id.is_empty() || !seen.insert(id.clone()) {
                    return Err(serde::de::Error::custom(
                        "response question IDs must be nonempty and unique",
                    ));
                }
                out.insert(id, answer);
            }
            Ok(out)
        }
    }
    let mut de = serde_json::Deserializer::from_str(raw);
    let answers = de
        .deserialize_map(UniqueAnswers)
        .map_err(scrubbed_jev_json_error)?;
    de.end().map_err(scrubbed_jev_json_error)?;
    Ok(answers)
}

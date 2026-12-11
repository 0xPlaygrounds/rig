//! Wire-neutral typed question queries over [`Decide`].
//!
//! Each [`Query`] produces provider-neutral [`Question`]s and decodes validated
//! [`Answer`]s into strongly typed Rust values, so the same query runs
//! unchanged on OpenAI Decisions, TypeSafe Jev, or any other [`Wire<Op = Decide>`].

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::completion::Usage;
use crate::driver::{Model, Transport};
use crate::error::ProviderError;
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::Wire;

use super::types::{
    Answer, ChoiceOption, ChoiceValue, Decide, DecisionInput, DecisionRequest, Question,
    ScoreLevel, validate_answer, validate_question,
};

/// Typed answers together with provider metadata.
#[derive(Debug, Clone)]
pub struct EvaluationResult<A> {
    /// Answers with the structure determined by the query.
    pub answers: A,
    /// Model identifier returned by the provider, when reported.
    pub model: Option<String>,
    /// Token and cost accounting when reported by the provider.
    pub usage: Option<Usage>,
    /// Transport request identifier for diagnostics.
    pub provider_request_id: Option<String>,
}

/// Typed evaluation of a [`Query`] over any [`Model`] whose wire serves [`Decide`].
pub trait Evaluate {
    /// Evaluate `state` against `questions` in one call and validate the typed answers.
    ///
    /// ```compile_fail
    /// use rig_core::decision::{DynamicScoreAnswer, Evaluate, EvaluationResult, Predicate, Query};
    /// async fn wrong(client: impl Evaluate) -> Result<(), rig_core::error::ProviderError> {
    ///     let question = Predicate::new("Ready?")?.named("ready")?;
    ///     let _result: EvaluationResult<DynamicScoreAnswer> =
    ///         client.evaluate(&"state", question).await?;
    ///     Ok(())
    /// }
    /// ```
    fn evaluate<S, Q>(
        &self,
        state: &S,
        questions: Q,
    ) -> impl Future<Output = Result<EvaluationResult<Q::Output>, ProviderError>> + WasmCompatSend
    where
        S: Serialize + WasmCompatSync,
        Q: Query;
}

impl<W, T> Evaluate for Model<W, T>
where
    W: Wire<Op = Decide> + WasmCompatSend + WasmCompatSync,
    T: Transport<W>,
{
    async fn evaluate<S, Q>(
        &self,
        state: &S,
        questions: Q,
    ) -> Result<EvaluationResult<Q::Output>, ProviderError>
    where
        S: Serialize + WasmCompatSync,
        Q: Query,
    {
        let mut definitions = Vec::new();
        questions.collect(None, &mut definitions)?;
        if definitions.is_empty() {
            return Err(ProviderError::request("at least one question is required"));
        }
        let mut names = BTreeSet::new();
        for question in &definitions {
            validate_question(question)?;
            if let Some(name) = question.name()
                && !names.insert(name.to_owned())
            {
                return Err(ProviderError::request(
                    "question IDs must be nonempty and unique",
                ));
            }
        }
        let state_value = serde_json::to_value(state)?;
        let input = match state_value {
            Value::Null => {
                return Err(ProviderError::request("evaluation state cannot be null"));
            }
            Value::String(text) => DecisionInput::Text(text),
            other => DecisionInput::Value(other),
        };
        let response = self.call(DecisionRequest::new(input, definitions)).await?;
        let (answers, rest) = questions.decode(&response.answers)?;
        if !rest.is_empty() {
            return Err(ProviderError::Response(
                "response returned more answers than requested questions".into(),
            ));
        }
        Ok(EvaluationResult {
            answers,
            model: response.model,
            usage: response.usage,
            provider_request_id: response.provider_request_id,
        })
    }
}

/// Wire-neutral typed query that produces [`Question`]s and decodes validated [`Answer`]s.
pub trait Query: WasmCompatSend + WasmCompatSync {
    /// Strongly typed application answer produced by [`decode`](Self::decode).
    type Output;

    /// Append this query's questions into `out`, applying `name` to a single leaf question.
    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError>;

    /// Validate and consume this query's answers from the front of `answers`.
    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError>;

    /// Attach a runtime question name to a standalone question.
    fn named(self, id: impl Into<String>) -> Result<NamedQuery<Self>, ProviderError>
    where
        Self: Sized,
    {
        let id = id.into();
        if id.is_empty() {
            return Err(ProviderError::request("question ID cannot be empty"));
        }
        Ok(NamedQuery { id, question: self })
    }

    /// Combine two queries into one request evaluated in order.
    fn join<Q: Query>(self, other: Q) -> JoinedQuery<Self, Q>
    where
        Self: Sized,
    {
        JoinedQuery {
            first: self,
            second: other,
        }
    }

    /// Project validated answers into an application value.
    fn map<A, F>(self, map: F) -> MappedQuery<Self, F>
    where
        Self: Sized,
        F: Fn(Self::Output) -> A + WasmCompatSend + WasmCompatSync,
    {
        MappedQuery {
            questions: self,
            map,
        }
    }
}

/// A selected application value and the full distribution over alternatives.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChoiceAnswer<T: Ord> {
    /// The selected application value.
    pub choice: T,
    /// Full distribution over the supplied alternatives when reported.
    pub probabilities: BTreeMap<T, f64>,
    /// Provider-reported concentration, when reported.
    pub confidence: Option<f64>,
}

/// Expected numeric score and the distribution over rubric levels.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoreAnswer<L: Ord> {
    /// Expected score value.
    pub score: f64,
    /// Probability for each rubric level when reported.
    pub probabilities: BTreeMap<L, f64>,
    /// Provider-reported concentration, when reported.
    pub confidence: Option<f64>,
}

/// Expected numeric rubric position and the distribution that produced it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DynamicScoreAnswer {
    /// Probability-weighted mean of zero-based rubric indices.
    pub score: f64,
    /// Probability for each rubric index when reported.
    pub probabilities: BTreeMap<usize, f64>,
    /// Level indices mapped to their original descriptions when reported.
    pub legend: BTreeMap<usize, Value>,
    /// Provider-reported concentration, when reported.
    pub confidence: Option<f64>,
}

/// Probability of yes for a [`Predicate`]. Thresholds stay in application policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PredicateAnswer {
    /// Probability that the predicate holds (`0.0..=1.0`).
    pub probability: f64,
    /// Full distribution over alternatives when reported.
    pub distribution: Option<BTreeMap<ChoiceValue, f64>>,
}

fn content(value: impl Serialize) -> Result<Value, ProviderError> {
    let value = serde_json::to_value(value)?;
    if !matches!(
        value,
        Value::String(_) | Value::Object(_) | Value::Array(_) | Value::Null
    ) {
        return Err(ProviderError::request(
            "question content must be a string, object, array, or null",
        ));
    }
    Ok(value)
}

fn take_one(answers: &[Answer]) -> Result<(&Answer, &[Answer]), ProviderError> {
    answers.split_first().ok_or_else(|| {
        ProviderError::Response("response returned fewer answers than requested questions".into())
    })
}

fn decode_choice_value<T: DeserializeOwned>(value: &ChoiceValue) -> Result<T, serde_json::Error> {
    serde_json::from_value(value.to_json_value())
}

/// A yes/no question whose successful answer is [`PredicateAnswer`].
#[derive(Debug, Clone)]
pub struct Predicate {
    instructions: Value,
    criteria: Option<BTreeMap<String, Value>>,
}

impl Predicate {
    /// Define a statement or question for which a high probability means yes.
    pub fn new(instructions: impl Serialize) -> Result<Self, ProviderError> {
        Ok(Self {
            instructions: content(instructions)?,
            criteria: None,
        })
    }

    /// Clarify yes/no outcomes using strings, objects, arrays, or null descriptions.
    pub fn criteria(
        mut self,
        yes: impl Serialize,
        no: impl Serialize,
    ) -> Result<Self, ProviderError> {
        self.criteria = Some(BTreeMap::from([
            ("true".into(), content(yes)?),
            ("false".into(), content(no)?),
        ]));
        Ok(self)
    }

    fn definition(&self, name: Option<&str>) -> Question {
        Question::Predicate {
            name: name.map(str::to_owned),
            instructions: self.instructions.clone(),
            criteria: self.criteria.clone(),
        }
    }
}

impl Query for Predicate {
    type Output = PredicateAnswer;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.definition(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = take_one(answers)?;
        validate_answer(&self.definition(None), answer)?;
        match answer {
            Answer::Predicate {
                probability,
                distribution,
                ..
            } => Ok((
                PredicateAnswer {
                    probability: *probability,
                    distribution: distribution.clone(),
                },
                rest,
            )),
            Answer::Refusal { reason, .. } => Err(ProviderError::Response(format!(
                "question refused{}",
                reason
                    .as_deref()
                    .map(|r| format!(": {r}"))
                    .unwrap_or_default()
            ))),
            _ => Err(ProviderError::Response(
                "answer kind differs from question kind".into(),
            )),
        }
    }
}

/// A choice question whose successful answer contains `T`.
/// Values serialize to strings or booleans, keeping `true` distinct from `"true"`.
#[derive(Debug)]
pub struct Choice<T> {
    instructions: Value,
    choices: Vec<ChoiceOption>,
    marker: PhantomData<fn() -> T>,
}

impl<T> Clone for Choice<T> {
    fn clone(&self) -> Self {
        Self {
            instructions: self.instructions.clone(),
            choices: self.choices.clone(),
            marker: PhantomData,
        }
    }
}

impl<T: Serialize + DeserializeOwned + Ord> Choice<T> {
    /// Define a fixed set of alternatives, with its count checked at compile time.
    ///
    /// ```compile_fail,E0080
    /// use rig_core::decision::Choice;
    /// let _ = Choice::new("Choose a route", [("only".to_owned(), "One option")]);
    /// ```
    pub fn new<const N: usize, D: Serialize>(
        instructions: impl Serialize,
        alternatives: [(T, D); N],
    ) -> Result<Self, ProviderError> {
        const { assert!(N >= 2 && N <= 255, "choice requires 2 to 255 alternatives") };
        Self::try_from_iter(instructions, alternatives)
    }

    /// Define alternatives with no descriptions from a compile-time array.
    pub fn from_values<const N: usize>(
        instructions: impl Serialize,
        alternatives: [T; N],
    ) -> Result<Self, ProviderError> {
        const { assert!(N >= 2 && N <= 255, "choice requires 2 to 255 alternatives") };
        Self::try_from_iter(
            instructions,
            alternatives.into_iter().map(|v| (v, Value::Null)),
        )
    }

    /// Define runtime-supplied alternatives, validating their count and round-trip fidelity.
    pub fn try_from_iter<I, D>(
        instructions: impl Serialize,
        alternatives: I,
    ) -> Result<Self, ProviderError>
    where
        I: IntoIterator<Item = (T, D)>,
        D: Serialize,
    {
        let mut choices = Vec::new();
        let mut seen = Vec::new();
        for (value, description) in alternatives {
            let choice_value = match serde_json::to_value(&value)? {
                Value::String(label) => {
                    if label.is_empty() {
                        return Err(ProviderError::request(
                            "choice labels must be nonempty and unique",
                        ));
                    }
                    ChoiceValue::String(label)
                }
                Value::Bool(flag) => ChoiceValue::Boolean(flag),
                _ => {
                    return Err(ProviderError::request(
                        "choice values must serialize to strings or booleans",
                    ));
                }
            };
            let decoded: T = decode_choice_value(&choice_value).map_err(|_| {
                ProviderError::request("choice labels must deserialize to their original values")
            })?;
            if decoded != value {
                return Err(ProviderError::request(
                    "choice labels must round-trip without changing values",
                ));
            }
            if seen.contains(&choice_value) {
                return Err(ProviderError::request(
                    "choice labels must be nonempty and unique",
                ));
            }
            seen.push(choice_value.clone());
            let description = match serde_json::to_value(description)? {
                Value::Null => None,
                other => Some(content(other)?),
            };
            choices.push(ChoiceOption {
                value: choice_value,
                description,
            });
        }
        if !(2..=255).contains(&choices.len()) {
            return Err(ProviderError::request(
                "choice requires 2 to 255 alternatives",
            ));
        }
        Ok(Self {
            instructions: content(instructions)?,
            choices,
            marker: PhantomData,
        })
    }

    fn definition(&self, name: Option<&str>) -> Question {
        Question::Choice {
            name: name.map(str::to_owned),
            instructions: self.instructions.clone(),
            choices: self.choices.clone(),
        }
    }
}

impl<T: Serialize + DeserializeOwned + Ord + WasmCompatSend + WasmCompatSync> Query for Choice<T> {
    type Output = ChoiceAnswer<T>;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.definition(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = take_one(answers)?;
        validate_answer(&self.definition(None), answer)?;
        match answer {
            Answer::Choice {
                choice,
                confidence,
                distribution,
                ..
            } => {
                let decoded: T = decode_choice_value(choice)?;
                let mut probabilities = BTreeMap::new();
                if let Some(distribution) = distribution {
                    for (label, &probability) in distribution {
                        let key: T = decode_choice_value(label)?;
                        probabilities.insert(key, probability);
                    }
                }
                Ok((
                    ChoiceAnswer {
                        choice: decoded,
                        probabilities,
                        confidence: *confidence,
                    },
                    rest,
                ))
            }
            Answer::Refusal { reason, .. } => Err(ProviderError::Response(format!(
                "question refused{}",
                reason
                    .as_deref()
                    .map(|r| format!(": {r}"))
                    .unwrap_or_default()
            ))),
            _ => Err(ProviderError::Response(
                "answer kind differs from question kind".into(),
            )),
        }
    }
}

/// A score question with a statically known ordered rubric.
#[derive(Debug)]
pub struct Score<L> {
    instructions: Value,
    levels: Vec<(L, ScoreLevel)>,
}

impl<L: Clone> Clone for Score<L> {
    fn clone(&self) -> Self {
        Self {
            instructions: self.instructions.clone(),
            levels: self.levels.clone(),
        }
    }
}

impl<L: Ord> Score<L> {
    /// Define an ordered, typed rubric. Array order determines zero-based rubric positions.
    ///
    /// ```compile_fail,E0080
    /// use rig_core::decision::Score;
    /// let _ = Score::new("Rate risk", [(0u8, "Only one level")]);
    /// ```
    pub fn new<const N: usize, D: Serialize>(
        instructions: impl Serialize,
        levels: [(L, D); N],
    ) -> Result<Self, ProviderError> {
        const { assert!(N >= 2 && N <= 10, "score requires 2 to 10 levels") };
        Self::try_from_iter(instructions, levels)
    }

    /// Define a typed rubric from a runtime collection, validating size and uniqueness.
    pub fn try_from_iter<I, D>(
        instructions: impl Serialize,
        levels: I,
    ) -> Result<Self, ProviderError>
    where
        I: IntoIterator<Item = (L, D)>,
        D: Serialize,
    {
        let mut parsed = Vec::new();
        for (idx, (level, description)) in levels.into_iter().enumerate() {
            if parsed.iter().any(|(existing, _)| existing == &level) {
                return Err(ProviderError::request("score levels must be unique"));
            }
            let value = i64::try_from(idx)
                .map_err(|_| ProviderError::request("score level index out of range"))?;
            parsed.push((
                level,
                ScoreLevel::with_description(value, content(description)?),
            ));
        }
        if !(2..=10).contains(&parsed.len()) {
            return Err(ProviderError::request("score requires 2 to 10 levels"));
        }
        Ok(Self {
            instructions: content(instructions)?,
            levels: parsed,
        })
    }

    fn definition(&self, name: Option<&str>) -> Question {
        Question::Score {
            name: name.map(str::to_owned),
            instructions: self.instructions.clone(),
            levels: self.levels.iter().map(|(_, level)| level.clone()).collect(),
        }
    }
}

impl<L: Ord + Clone + WasmCompatSend + WasmCompatSync> Query for Score<L> {
    type Output = ScoreAnswer<L>;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.definition(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = take_one(answers)?;
        validate_answer(&self.definition(None), answer)?;
        match answer {
            Answer::Score {
                score,
                confidence,
                distribution,
                ..
            } => {
                let mut probabilities = BTreeMap::new();
                if let Some(distribution) = distribution {
                    for (&level_value, &probability) in distribution {
                        let (variant, _) = self
                            .levels
                            .iter()
                            .find(|(_, level)| level.value == level_value)
                            .ok_or_else(|| {
                                ProviderError::Response(format!(
                                    "unknown score level: {level_value}"
                                ))
                            })?;
                        probabilities.insert(variant.clone(), probability);
                    }
                }
                Ok((
                    ScoreAnswer {
                        score: *score,
                        probabilities,
                        confidence: *confidence,
                    },
                    rest,
                ))
            }
            Answer::Refusal { reason, .. } => Err(ProviderError::Response(format!(
                "question refused{}",
                reason
                    .as_deref()
                    .map(|r| format!(": {r}"))
                    .unwrap_or_default()
            ))),
            _ => Err(ProviderError::Response(
                "answer kind differs from question kind".into(),
            )),
        }
    }
}

/// A score question whose rubric is supplied at runtime.
#[derive(Debug, Clone)]
pub struct DynamicScore {
    instructions: Value,
    levels: Vec<ScoreLevel>,
}

impl DynamicScore {
    /// Define a fixed rubric with two to ten levels, checked at compile time.
    ///
    /// ```compile_fail,E0080
    /// use rig_core::decision::DynamicScore;
    /// let _ = DynamicScore::new("Rate severity", ["Only one level"]);
    /// ```
    pub fn new<const N: usize, D: Serialize>(
        instructions: impl Serialize,
        levels: [D; N],
    ) -> Result<Self, ProviderError> {
        const { assert!(N >= 2 && N <= 10, "score requires 2 to 10 levels") };
        Self::try_from_iter(instructions, levels)
    }

    /// Define a runtime-supplied rubric, validating its count at construction.
    pub fn try_from_iter<I, D>(
        instructions: impl Serialize,
        levels: I,
    ) -> Result<Self, ProviderError>
    where
        I: IntoIterator<Item = D>,
        D: Serialize,
    {
        let levels = levels
            .into_iter()
            .enumerate()
            .map(|(idx, desc)| {
                let value = i64::try_from(idx)
                    .map_err(|_| ProviderError::request("score level index out of range"))?;
                Ok(ScoreLevel::with_description(value, content(desc)?))
            })
            .collect::<Result<Vec<_>, ProviderError>>()?;
        if !(2..=10).contains(&levels.len()) {
            return Err(ProviderError::request("score requires 2 to 10 levels"));
        }
        Ok(Self {
            instructions: content(instructions)?,
            levels,
        })
    }

    fn definition(&self, name: Option<&str>) -> Question {
        Question::Score {
            name: name.map(str::to_owned),
            instructions: self.instructions.clone(),
            levels: self.levels.clone(),
        }
    }
}

impl Query for DynamicScore {
    type Output = DynamicScoreAnswer;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.definition(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = take_one(answers)?;
        validate_answer(&self.definition(None), answer)?;
        match answer {
            Answer::Score {
                score,
                confidence,
                distribution,
                legend,
                ..
            } => {
                let mut probabilities = BTreeMap::new();
                if let Some(distribution) = distribution {
                    for (&level_value, &probability) in distribution {
                        let idx = usize::try_from(level_value).map_err(|_| {
                            ProviderError::Response(format!("negative score index: {level_value}"))
                        })?;
                        probabilities.insert(idx, probability);
                    }
                }
                Ok((
                    DynamicScoreAnswer {
                        score: *score,
                        probabilities,
                        legend: legend.clone().unwrap_or_default(),
                        confidence: *confidence,
                    },
                    rest,
                ))
            }
            Answer::Refusal { reason, .. } => Err(ProviderError::Response(format!(
                "question refused{}",
                reason
                    .as_deref()
                    .map(|r| format!(": {r}"))
                    .unwrap_or_default()
            ))),
            _ => Err(ProviderError::Response(
                "answer kind differs from question kind".into(),
            )),
        }
    }
}

/// Runtime-defined questions with runtime-keyed answers.
#[derive(Debug, Clone)]
pub struct DynamicQuery {
    definitions: BTreeMap<String, Question>,
}

impl DynamicQuery {
    /// Validate runtime question definitions before accepting them.
    pub fn new(definitions: BTreeMap<String, Question>) -> Result<Self, ProviderError> {
        if definitions.is_empty() {
            return Err(ProviderError::request("at least one question is required"));
        }
        let mut normalized = BTreeMap::new();
        for (id, question) in definitions {
            if id.is_empty() {
                return Err(ProviderError::request("question ID cannot be empty"));
            }
            let named = question.with_name(id.clone());
            validate_question(&named)?;
            normalized.insert(id, named);
        }
        Ok(Self {
            definitions: normalized,
        })
    }
}

impl Query for DynamicQuery {
    type Output = BTreeMap<String, Answer>;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.extend(self.definitions.values().cloned());
        Ok(())
    }

    fn decode<'a>(
        &self,
        mut answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let mut out = BTreeMap::new();
        for (id, question) in &self.definitions {
            let (answer, rest) = take_one(answers)?;
            validate_answer(question, answer)?;
            out.insert(id.clone(), answer.clone());
            answers = rest;
        }
        Ok((out, answers))
    }
}

/// A standalone query tagged with a runtime question identifier.
#[derive(Debug, Clone)]
pub struct NamedQuery<Q> {
    id: String,
    question: Q,
}

impl<Q: Query> Query for NamedQuery<Q> {
    type Output = Q::Output;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.question.collect(Some(&self.id), out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        self.question.decode(answers)
    }
}

/// Two queries combined into one flat request evaluated in order.
#[derive(Debug, Clone)]
pub struct JoinedQuery<A, B> {
    first: A,
    second: B,
}

impl<A: Query, B: Query> Query for JoinedQuery<A, B> {
    type Output = (A::Output, B::Output);

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.first.collect(None, out)?;
        self.second.collect(None, out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (first, rest) = self.first.decode(answers)?;
        let (second, rest) = self.second.decode(rest)?;
        Ok(((first, second), rest))
    }
}

/// A query with a typed projection of its validated answers.
#[derive(Debug, Clone)]
pub struct MappedQuery<Q, F> {
    questions: Q,
    map: F,
}

impl<Q: Query, F, A> Query for MappedQuery<Q, F>
where
    F: Fn(Q::Output) -> A + WasmCompatSend + WasmCompatSync,
{
    type Output = A;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.questions.collect(name, out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (output, rest) = self.questions.decode(answers)?;
        Ok(((self.map)(output), rest))
    }
}

impl<Q: Query + ?Sized> Query for &Q {
    type Output = Q::Output;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        (**self).collect(name, out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        (**self).decode(answers)
    }
}

impl<Q: Query> Query for BTreeMap<String, Q> {
    type Output = BTreeMap<String, Q::Output>;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        for (id, question) in self {
            question.collect(Some(id), out)?;
        }
        Ok(())
    }

    fn decode<'a>(
        &self,
        mut answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let mut out = BTreeMap::new();
        for (id, question) in self {
            let (decoded, rest) = question.decode(answers)?;
            out.insert(id.clone(), decoded);
            answers = rest;
        }
        Ok((out, answers))
    }
}

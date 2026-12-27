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
use crate::error::{
    ProviderError,
    ResponseFault::{Mismatch, Refused},
};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::Wire;

use super::types::{
    Answer, ChoiceOption, ChoiceValue, Decide, DecisionInput, DecisionRequest, DecisionSources,
    MAX_CHOICES, MAX_LEVELS, Question, ScoreLevel, validate_answer, validate_content,
    validate_level_count, validate_question, validate_questions,
};

/// Typed answers together with provider metadata.
#[derive(Clone)]
pub struct EvaluationResult<A> {
    sources: Option<DecisionSources>,
    /// Answers with the structure determined by the query.
    pub answers: A,
    /// Model identifier returned by the provider, when reported.
    pub model: Option<String>,
    /// Token and cost accounting when reported by the provider.
    pub usage: Option<Usage>,
    /// Transport request identifier for diagnostics.
    pub provider_request_id: Option<String>,
}

impl<A> std::fmt::Debug for EvaluationResult<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvaluationResult").finish_non_exhaustive()
    }
}

impl<A> EvaluationResult<A> {
    /// Original tokens indexed by collected question, never by projected output.
    pub fn sources(&self) -> Option<&DecisionSources> {
        self.sources.as_ref()
    }
}

/// Typed evaluation of a [`Query`] over any [`Model`] whose wire serves [`Decide`].
pub trait Evaluate {
    /// Evaluate `state` against `questions` in one call and validate the typed answers.
    /// Reject empty batches, invalid questions and repeated names before serializing
    /// `state`, including for custom queries and wires.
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
        self.evaluate_with_sources(state, questions, 0).await
    }
}

impl<W, T> Model<W, T>
where
    W: Wire<Op = Decide> + WasmCompatSend + WasmCompatSync,
    T: Transport<W>,
{
    /// Evaluate and retain original JSON for supported wires when the reply fits
    /// `limit` bytes. See [`DecisionRequest::source_limit`].
    pub async fn evaluate_with_sources<S, Q>(
        &self,
        state: &S,
        questions: Q,
        limit: usize,
    ) -> Result<EvaluationResult<Q::Output>, ProviderError>
    where
        S: Serialize + WasmCompatSync,
        Q: Query,
    {
        let mut definitions = Vec::new();
        questions.collect(None, &mut definitions)?;
        validate_questions(&definitions, validate_question).map_err(|(_, err)| err)?;
        let state_value = serde_json::to_value(state)
            .map_err(|_| ProviderError::request("failed to serialize decision input"))?;
        let input = match state_value {
            Value::Null => {
                return Err(ProviderError::request("evaluation state cannot be null"));
            }
            Value::String(text) => DecisionInput::Text(text),
            other => DecisionInput::Value(other),
        };
        let mut request = DecisionRequest::new(input, definitions);
        request.source_limit = limit;
        let response = self.call(request).await?;
        let (answers, rest) = questions.decode(&response.answers)?;
        if !rest.is_empty() {
            return Err(ProviderError::response(
                Mismatch,
                "response returned more answers than requested questions",
            ));
        }
        Ok(EvaluationResult {
            sources: response.answers.sources,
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

    /// Validate and consume the prefix for this query. Pass answers in question order
    /// with wire labels already normalized. Typed leaves reject refusals.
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
    validate_content(Some(&value), "question content")?;
    Ok(value)
}

fn description(value: Value) -> Option<Value> {
    (!value.is_null()).then_some(value)
}

impl Question {
    fn named_copy(&self, name: Option<&str>) -> Self {
        match name {
            Some(id) => self.clone().with_name(id),
            None => self.clone(),
        }
    }

    fn take_one<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(&'a Answer, &'a [Answer]), ProviderError> {
        let (answer, rest) = answers.split_first().ok_or_else(|| {
            ProviderError::response(
                Mismatch,
                "response returned fewer answers than requested questions",
            )
        })?;
        // Direct callers and custom queries can supply a different slice.
        validate_answer(self, answer)?;
        Ok((answer, rest))
    }
}

// After take_one validates the kind, only a refusal can lack the typed payload.
fn refused_error() -> ProviderError {
    ProviderError::response(Refused, "question refused")
}

// The cause stays out: a serde error can quote the value the provider sent.
fn decode_choice_value<T: DeserializeOwned>(value: &ChoiceValue) -> Result<T, ProviderError> {
    serde_json::from_value(value.to_json_value())
        .map_err(|_| ProviderError::request("choice value failed to decode into target type"))
}

/// A yes/no question whose successful answer is [`PredicateAnswer`].
#[derive(Debug, Clone)]
pub struct Predicate(Question);

impl Predicate {
    /// Define a statement or question for which a high probability means yes.
    pub fn new(instructions: impl Serialize) -> Result<Self, ProviderError> {
        Ok(Self(Question::Predicate {
            name: None,
            instructions: content(instructions)?,
            criteria: None,
        }))
    }

    /// Clarify yes/no outcomes using strings, objects, arrays, or null descriptions.
    pub fn criteria(
        mut self,
        yes: impl Serialize,
        no: impl Serialize,
    ) -> Result<Self, ProviderError> {
        if let Question::Predicate { criteria, .. } = &mut self.0 {
            *criteria = Some(BTreeMap::from([
                ("true".into(), content(yes)?),
                ("false".into(), content(no)?),
            ]));
        }
        Ok(self)
    }
}

impl Query for Predicate {
    type Output = PredicateAnswer;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.0.named_copy(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = self.0.take_one(answers)?;
        let Answer::Predicate {
            probability,
            distribution,
            ..
        } = answer
        else {
            return Err(refused_error());
        };
        let output = PredicateAnswer {
            probability: *probability,
            distribution: distribution.clone(),
        };
        Ok((output, rest))
    }
}

const fn check_choice_count(count: usize) {
    assert!(
        count >= 2 && count <= MAX_CHOICES,
        "choice requires 2 to 255 alternatives"
    );
}

/// A choice question whose successful answer contains `T`.
/// Values serialize to strings or booleans, keeping `true` distinct from `"true"`.
/// Alternatives must be unique both as serialized labels and as keys in the probability map.
#[derive(Debug)]
pub struct Choice<T> {
    question: Question,
    marker: PhantomData<fn() -> T>,
}

impl<T> Clone for Choice<T> {
    fn clone(&self) -> Self {
        Self {
            question: self.question.clone(),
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
        const { check_choice_count(N) };
        Self::try_from_iter(instructions, alternatives)
    }

    /// Define alternatives with no descriptions from a compile-time array.
    pub fn from_values<const N: usize>(
        instructions: impl Serialize,
        alternatives: [T; N],
    ) -> Result<Self, ProviderError> {
        const { check_choice_count(N) };
        Self::try_from_iter(instructions, alternatives.into_iter().map(|v| (v, ())))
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
        let mut keys = BTreeSet::new();
        for (value, desc) in alternatives.into_iter().take(MAX_CHOICES + 1) {
            let choice_value =
                serde_json::from_value(serde_json::to_value(&value)?).map_err(|_| {
                    ProviderError::request("choice values must serialize to strings or booleans")
                })?;
            let decoded: T = decode_choice_value(&choice_value).map_err(|_| {
                ProviderError::request("choice labels must deserialize to their original values")
            })?;
            if decoded != value {
                return Err(ProviderError::request(
                    "choice labels must round-trip without changing values",
                ));
            }
            if !keys.insert(decoded) {
                return Err(ProviderError::request("choice alternatives must be unique"));
            }
            choices.push(ChoiceOption {
                value: choice_value,
                description: description(serde_json::to_value(desc)?),
            });
        }
        let question = Question::Choice {
            name: None,
            instructions: serde_json::to_value(instructions)?,
            choices,
        };
        validate_question(&question)?;
        Ok(Self {
            question,
            marker: PhantomData,
        })
    }
}

impl<T: Serialize + DeserializeOwned + Ord + WasmCompatSend + WasmCompatSync> Query for Choice<T> {
    type Output = ChoiceAnswer<T>;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.question.named_copy(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (answer, rest) = self.question.take_one(answers)?;
        let Answer::Choice {
            choice,
            confidence,
            distribution,
            ..
        } = answer
        else {
            return Err(refused_error());
        };
        let mut probabilities = BTreeMap::new();
        for (label, &p) in distribution.iter().flatten() {
            let key = decode_choice_value(label)?;
            if probabilities.insert(key, p).is_some() {
                return Err(ProviderError::request(
                    "choice distribution contains duplicate alternatives",
                ));
            }
        }
        let output = ChoiceAnswer {
            choice: decode_choice_value(choice)?,
            probabilities,
            confidence: *confidence,
        };
        Ok((output, rest))
    }
}

/// A score question with a statically known ordered rubric.
#[derive(Debug, Clone)]
pub struct Score<L> {
    rubric: DynamicScore,
    labels: Vec<L>,
}

impl<L: Ord> Score<L> {
    /// Define an ordered, typed rubric. Array order determines zero-based rubric positions.
    /// The keys stay on this side and the provider sees only the descriptions.
    /// To send names, label the levels of a
    /// [`Question::Score`](super::Question::Score).
    ///
    /// ```compile_fail,E0080
    /// use rig_core::decision::Score;
    /// let _ = Score::new("Rate risk", [(0u8, "Only one level")]);
    /// ```
    pub fn new<const N: usize, D: Serialize>(
        instructions: impl Serialize,
        levels: [(L, D); N],
    ) -> Result<Self, ProviderError> {
        const { assert!(N >= 2 && N <= MAX_LEVELS, "score requires 2 to 10 levels") };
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
        let mut labels = Vec::new();
        let descriptions = levels.into_iter().map(|(label, desc)| {
            if labels.contains(&label) {
                return Err(ProviderError::request("score levels must be unique"));
            }
            labels.push(label);
            Ok(desc)
        });
        let rubric = DynamicScore::build(instructions, descriptions)?;
        Ok(Self { rubric, labels })
    }
}

impl<L: Ord + Clone + WasmCompatSend + WasmCompatSync> Query for Score<L> {
    type Output = ScoreAnswer<L>;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.rubric.collect(name, out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        self.rubric
            .project(answers, |i| self.labels.get(i).cloned(), |score, _| score)
    }
}

/// A score question whose rubric is supplied at runtime.
#[derive(Debug, Clone)]
pub struct DynamicScore(Question);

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
        const { assert!(N >= 2 && N <= MAX_LEVELS, "score requires 2 to 10 levels") };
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
        Self::build(instructions, levels.into_iter().map(Ok))
    }

    fn build<D: Serialize>(
        instructions: impl Serialize,
        descriptions: impl Iterator<Item = Result<D, ProviderError>>,
    ) -> Result<Self, ProviderError> {
        let mut levels = Vec::new();
        for (value, desc) in (0_i64..).zip(descriptions).take(MAX_LEVELS + 1) {
            levels.push(ScoreLevel {
                value,
                label: None,
                description: description(content(desc?)?),
            });
        }
        validate_level_count(levels.len())?;
        Ok(Self(Question::Score {
            name: None,
            instructions: content(instructions)?,
            levels,
        }))
    }

    fn project<'a, L: Ord, A>(
        &self,
        answers: &'a [Answer],
        label_for: impl Fn(usize) -> Option<L>,
        finish: impl FnOnce(ScoreAnswer<L>, Option<&BTreeMap<usize, Value>>) -> A,
    ) -> Result<(A, &'a [Answer]), ProviderError> {
        let (answer, rest) = self.0.take_one(answers)?;
        let Answer::Score {
            score,
            confidence,
            distribution,
            legend,
            ..
        } = answer
        else {
            return Err(refused_error());
        };
        let mut probabilities = BTreeMap::new();
        for (&index, &p) in distribution.iter().flatten() {
            let label = usize::try_from(index)
                .ok()
                .and_then(&label_for)
                .ok_or_else(|| ProviderError::response(Mismatch, "unknown score level"))?;
            probabilities.insert(label, p);
        }
        let output = ScoreAnswer {
            score: *score,
            probabilities,
            confidence: *confidence,
        };
        Ok((finish(output, legend.as_ref()), rest))
    }
}

impl Query for DynamicScore {
    type Output = DynamicScoreAnswer;

    fn collect(&self, name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.push(self.0.named_copy(name));
        Ok(())
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        self.project(answers, Some, |score, legend| DynamicScoreAnswer {
            score: score.score,
            probabilities: score.probabilities,
            legend: legend.cloned().unwrap_or_default(),
            confidence: score.confidence,
        })
    }
}

/// Runtime-defined questions with runtime-keyed answers.
#[derive(Debug, Clone)]
pub struct DynamicQuery(Vec<Question>);

impl DynamicQuery {
    /// Validate runtime question definitions before accepting them.
    pub fn new(definitions: BTreeMap<String, Question>) -> Result<Self, ProviderError> {
        if definitions.is_empty() {
            return Err(ProviderError::request("at least one question is required"));
        }
        let mut questions = Vec::with_capacity(definitions.len());
        for (id, question) in definitions {
            let question = question.with_name(id);
            validate_question(&question)?;
            questions.push(question);
        }
        Ok(Self(questions))
    }
}

impl Query for DynamicQuery {
    type Output = BTreeMap<String, Answer>;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        out.extend_from_slice(&self.0);
        Ok(())
    }

    fn decode<'a>(
        &self,
        mut answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let mut out = BTreeMap::new();
        for question in &self.0 {
            let id = question
                .name()
                .ok_or_else(|| ProviderError::request("question ID cannot be empty"))?;
            let (answer, rest) = question.take_one(answers)?;
            out.insert(id.to_owned(), answer.clone());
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

//! Provider-neutral decision operations and typed question queries.
//!
//! A [`Decide`] operation evaluates one or more independent [`Question`]s
//! against a shared [`DecisionInput`] and returns [`Answer`]s in question
//! order. Both OpenAI's Decisions endpoint and TypeSafe's Jev provider
//! implement [`Wire<Op = Decide>`](crate::wire::Wire).
//!
//! HTTP replies and GPT Live completions for pending Decisions delegations
//! must match the question count, kinds, alternatives and rubrics. Fully named
//! batches align by ID. Other batches are positional and any echoed ID must
//! match. A string such as `"true"` resolves to a declared boolean only if the
//! literal string is not an alternative. Refusals retain their slots. OpenAI
//! preserves unmodeled answer fields through alignment. [`Answer::extra`]
//! exposes sensitive keys and values on raw answers, including those returned
//! by [`DynamicQuery`]. Typed leaf projections omit them. Set
//! [`DecisionRequest::source_limit`] or use [`crate::Model::evaluate_with_sources`]
//! to retain sensitive original JSON independently of the projection.
//!
//! Without a matching delegation, Live preserves wire order and choice types.
//! Scores must still be finite and probabilities and confidence in `0..=1`.
//! Both OpenAI paths reject malformed non-null usage counts, invalid detail
//! objects and a non-null `cost` with no recoverable total. Decode or validation
//! errors fail the HTTP call or emit `DecisionFailed` without closing Live.
//!
//! ```no_run
//! use rig_core::decision::{Choice, Evaluate, Query};
//! use rig_core::providers::openai::OpenAI;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAI::from_env()?.decisions("gpt-6-luna");
//! let query = Choice::new(
//!     "Which field is next?",
//!     [("NAME".to_owned(), "Name field"), ("ADDRESS".to_owned(), "Address field")],
//! )?
//! .named("next")?;
//! let result = model.evaluate(&"User gave their name.", query).await?;
//! # let _ = result.answers.choice;
//! # Ok(())
//! # }
//! ```

mod query;
mod types;

pub use query::{
    Choice, ChoiceAnswer, DynamicQuery, DynamicScore, DynamicScoreAnswer, Evaluate,
    EvaluationResult, JoinedQuery, MappedQuery, NamedQuery, Predicate, PredicateAnswer, Query,
    Score, ScoreAnswer,
};
pub(crate) use types::validate_questions;
pub use types::{
    Answer, AnswerExtra, CheckedAnswers, ChoiceOption, ChoiceValue, Decide, DecisionInput,
    DecisionMessage, DecisionPart, DecisionRequest, DecisionResponse, DecisionSources, Question,
    ScoreLevel, validate_answer, validate_question,
};

#[cfg(test)]
mod tests;

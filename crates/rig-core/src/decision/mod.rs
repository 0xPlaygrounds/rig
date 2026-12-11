//! Provider-neutral decision operations and typed question queries.
//!
//! A [`Decide`] operation evaluates one or more independent [`Question`]s
//! against a shared [`DecisionInput`] and returns [`Answer`]s in question
//! order. Both OpenAI's Decisions endpoint and TypeSafe's Jev provider
//! implement [`Wire<Op = Decide>`](crate::wire::Wire), and live voice
//! delegation reuses the same [`Question`] and [`Answer`] types.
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
pub use types::{
    Answer, ChoiceOption, ChoiceValue, Decide, DecisionInput, DecisionMessage, DecisionPart,
    DecisionRequest, DecisionResponse, Question, ScoreLevel, validate_answer, validate_question,
};

#[cfg(test)]
mod tests;

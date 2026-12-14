//! TypeSafe Jev provider for Rig's shared [`Decide`] operation.
//!
//! Build a [`Jev`] client, take its [`evaluation`](Jev::evaluation) model, then
//! call [`Evaluate::evaluate`] with serializable state and any [`Query`] from
//! [`rig_core::decision`]. Reported probabilities are preserved without silent
//! normalization.

pub mod types;
mod wire;

pub use rig_core::decision::{
    Answer, AnswerExtra, CheckedAnswers, Choice, ChoiceAnswer, ChoiceOption, ChoiceValue, Decide,
    DecisionInput, DecisionRequest, DecisionResponse, DecisionSources, DynamicQuery, DynamicScore,
    DynamicScoreAnswer, Evaluate,
    EvaluationResult, JoinedQuery, MappedQuery, NamedQuery, Predicate, PredicateAnswer, Query,
    Question, Score, ScoreAnswer, ScoreLevel,
};
pub use wire::{Jev, JevConfig, JevDecoder};

#[cfg(test)]
mod tests;

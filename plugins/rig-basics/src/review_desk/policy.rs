use bevy_tasks::futures_lite::future::zip;
use rig_harness::prelude::{ToolExecutionError, ToolResult};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{blank_question, finish, review};
use crate::workflow::Workflow;

pub(super) const EVIDENCE_REVIEW: &str = "evidence_review";
pub(super) const EVIDENCE_DESCRIPTION: &str = "Main agent only. Collect source evidence, then check a claim with two reviewers. \
     Put the exact proposal in claim, not your preferred answer. Both reviewers see it. \
     Collectors each see only their own question with its allowed relative paths. \
     The challenger sees no prior reports by default.";
pub(super) const TRACE_CLAIM: &str = "trace_claim";
pub(super) const TRACE_DESCRIPTION: &str = "Main agent only. Find a concrete trace for or against a claim, then check that trace. \
     Include the claim and its exact allowed relative source paths in the question.";

const BASELINE: &str = "Establish baseline";
const COMPARISON: &str = "Establish comparison";
const CONTRACT: &str = "Review contract";
const CHALLENGE: &str = "Challenge evidence";
const ESTABLISH: &str = "Establish source facts relevant to the question.";
const REVIEW_GUIDANCE: &str = "Check that the challenge addresses the actual claim. A source summary is not a challenge. \
     Do not claim consensus among split readers or observed execution from a plan. \
     Only you, the main agent, may ask the user for a decision or permission.";

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EvidenceArgs {
    /// A self-contained question naming the exact allowed relative source paths.
    question: String,
    /// A second question naming its own allowed relative source paths. Blank omits it.
    #[serde(default)]
    comparison: String,
    /// Self-contained claim or proposal to test. Both reviewers see it, neither collector does.
    claim: String,
    /// Also show the accepted evidence reports to the challenger.
    #[serde(default)]
    share_baseline: bool,
}

#[derive(Clone, Copy, Serialize)]
struct Question<'a> {
    question: &'a str,
}

#[derive(Clone, Copy, Serialize)]
struct Review<'a> {
    claim: &'a str,
    question: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    comparison: Option<&'a str>,
}

pub(super) async fn evidence_review(workflow: Workflow, args: EvidenceArgs) -> ToolResult {
    if args.question.trim().is_empty() {
        return blank_question();
    }
    let Some(claim) = nonblank(&args.claim) else {
        return ToolResult::failed(ToolExecutionError::invalid_args("The claim is blank"));
    };
    let comparison = nonblank(&args.comparison);
    let original = Question {
        question: &args.question,
    };
    let baseline = review(&workflow, BASELINE, ESTABLISH, original, &[]);
    let mut steps = if let Some(question) = comparison {
        let compared = review(&workflow, COMPARISON, ESTABLISH, Question { question }, &[]);
        let (baseline, compared) = zip(baseline, compared).await;
        vec![baseline, compared]
    } else {
        vec![baseline.await]
    };

    let Some(evidence) = steps
        .iter()
        .map(|step| step.accepted())
        .collect::<Option<Vec<_>>>()
    else {
        return finish(steps, &[CONTRACT, CHALLENGE], REVIEW_GUIDANCE);
    };
    let brief = Review {
        claim,
        question: &args.question,
        comparison,
    };
    let contract = review(
        &workflow,
        CONTRACT,
        "Check the claim against the contracts. Verify the supplied evidence against the sources.",
        brief,
        &evidence,
    );
    let challenge = review(
        &workflow,
        CHALLENGE,
        "Try to falsify the claim. Give the smallest separating example and its preconditions, \
         or explain exactly why the evidence does not distinguish the alternatives.",
        brief,
        if args.share_baseline { &evidence } else { &[] },
    );
    let (contract, challenge) = zip(contract, challenge).await;
    steps.extend([contract, challenge]);
    finish(steps, &[], REVIEW_GUIDANCE)
}

const FIND: &str = "Find witness";
const CHECK: &str = "Check witness";
const TRACE_GUIDANCE: &str = "Return the trace and its check, not a vote. Do not claim a source prediction was run. \
     Only you, the main agent, may ask the user for a decision or permission.";

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TraceArgs {
    /// The claim to check and the exact allowed relative source paths.
    question: String,
}

pub(super) async fn trace_claim(workflow: Workflow, args: TraceArgs) -> ToolResult {
    if args.question.trim().is_empty() {
        return blank_question();
    }
    let question = Question {
        question: &args.question,
    };
    let witness = review(
        &workflow,
        FIND,
        "Identify the smallest concrete trace supporting or refuting the claim. Make clear \
         whether it is a prediction from source or backed by evidence of an actual run.",
        question,
        &[],
    )
    .await;
    let Some(report) = witness.accepted() else {
        return finish(vec![witness], &[CHECK], TRACE_GUIDANCE);
    };
    let check = review(
        &workflow,
        CHECK,
        "Check the supplied trace for a missing precondition or hidden assumption. Identify \
         anything that would change what the trace establishes about the claim.",
        question,
        &[report],
    )
    .await;
    finish(vec![witness, check], &[], TRACE_GUIDANCE)
}

fn nonblank(value: &str) -> Option<&str> {
    (!value.trim().is_empty()).then_some(value)
}

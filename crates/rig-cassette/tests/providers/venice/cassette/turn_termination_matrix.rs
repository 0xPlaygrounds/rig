//! Live-recorded matrix for model-turn termination metadata against Venice.

use rig::completion::FinishReason;

use super::super::support::with_venice_cassette;
use crate::smoke_suites::{
    assert_recorded_request_cap as assert_cap, assert_recorded_wire_finish_reason as assert_reason,
};
use crate::support::{Adder, TurnTerminationProbe, collect_stream_final_response};

pub(super) const MODEL: &str = rig::providers::venice::MISTRAL_SMALL_3_2_24B;
pub(super) const TINY_CAP: u64 = 16;
pub(super) const ROOMY_CAP: u64 = 512;
pub(super) const TRUNCATING_PROMPT: &str = "Write two sentences about maple trees.";
pub(super) const TOOL_PROMPT: &str = "Calculate 2 + 3.";
pub(super) const CONCISE_PREAMBLE: &str =
    "You are a concise assistant. Answer directly in plain text.";
pub(super) const TOOL_PREAMBLE: &str = "Use the provided tool to answer arithmetic questions.";

fn assert_recorded_wire_reason(scenario: &str, expected: &str) {
    assert_reason("venice", scenario, expected);
}

fn assert_recorded_request_cap(scenario: &str, expected: u64) {
    assert_cap("venice", scenario, expected);
}

crate::matrix::case_matrix! {
    wrapper: with_venice_cassette, family: turn_termination_matrix_case;
    # [tokio :: test]
    blocking_truncated_turn_reports_length_and_cap: ("turn_termination_matrix/blocking_truncated_turn_reports_length_and_cap", blocking_truncated_turn_reports_length_and_cap_15);
    # [tokio :: test]
    streaming_truncated_turn_reports_length_and_cap: ("turn_termination_matrix/streaming_truncated_turn_reports_length_and_cap", streaming_truncated_turn_reports_length_and_cap_16);
    # [ignore = "Venice mistral-small-3-2-24b-instruct answered without calling add in attempts 1, 2 and 3 (2026-09-13, record-venice-termination-blocking-attempt-{1,2,3}.log); exhausted the reasoning-matrix prompt's three-attempt limit"]
    # [tokio :: test]
    blocking_tool_turn_reports_tool_calls: ("turn_termination_matrix/blocking_tool_turn_reports_tool_calls", blocking_tool_turn_reports_tool_calls_19);
    # [ignore = "Venice mistral-small-3-2-24b-instruct answered without calling add in attempts 1, 2 and 3 (2026-09-13, record-venice-termination-streaming-attempt-{1,2,3}.log); exhausted the reasoning-matrix prompt's three-attempt limit"]
    # [tokio :: test]
    streaming_tool_turn_reports_tool_calls: ("turn_termination_matrix/streaming_tool_turn_reports_tool_calls", streaming_tool_turn_reports_tool_calls_20);
}

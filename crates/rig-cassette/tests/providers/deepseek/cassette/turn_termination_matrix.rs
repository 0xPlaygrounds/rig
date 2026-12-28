//! Model-turn termination metadata against DeepSeek.

use rig::completion::FinishReason;

use crate::deepseek::support::with_deepseek_cassette;
use crate::smoke_suites::{
    assert_recorded_request_cap as assert_cap, assert_recorded_wire_finish_reason as assert_reason,
};
use crate::support::{TurnTerminationProbe, collect_stream_final_response};

const MODEL: &str = "deepseek-chat";
const TINY_CAP: u64 = 16;
const TRUNCATING_PROMPT: &str = "Write two sentences about maple trees.";
const CONCISE_PREAMBLE: &str = "You are a concise assistant. Answer directly in plain text.";

fn assert_recorded_wire_reason(scenario: &str, expected: &str) {
    assert_reason("deepseek", scenario, expected);
}

fn assert_recorded_request_cap(scenario: &str, expected: u64) {
    assert_cap("deepseek", scenario, expected);
}

crate::matrix::case_matrix! {
    wrapper: with_deepseek_cassette, family: turn_termination_matrix_case;
    # [tokio :: test]
    blocking_truncated_turn_reports_length_and_cap: ("turn_termination_matrix/blocking_truncated_turn_reports_length_and_cap", blocking_truncated_turn_reports_length_and_cap_15);
    # [tokio :: test]
    streaming_truncated_turn_reports_length_and_cap: ("turn_termination_matrix/streaming_truncated_turn_reports_length_and_cap", streaming_truncated_turn_reports_length_and_cap_16);
}

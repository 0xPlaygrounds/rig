use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use rig_core::decision::{Answer, DecisionRequest, Question};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::wire::{Mode, WireFrame, decode_reply};

#[test]
fn immutable_decode_cost() {
    let wire = OpenAIConfig::new("offline").decisions("gpt-6-luna");
    for (width, padding) in [(1, 0), (32, 0), (32, 1024)] {
        let questions = (0..width).map(|i| Question::predicate(Some(i.to_string()), "ready?")).collect();
        let mut request = DecisionRequest::new("test", questions);
        let rows: Vec<_> = (0..width).rev().map(|i| serde_json::json!({
            "name":i.to_string(), "type":"predicate", "probability":0.75,
            "vendor": {"label":i.to_string(),"extra":"x".repeat(padding)}
        })).collect();
        let input = serde_json::json!({"answers":rows}).to_string();
        for enabled in [false, true] {
            // CONFIGURE
            let measure = || {
                let before = COUNTS.get();
                let frames = [WireFrame::Bytes(input.as_bytes().to_vec())];
                let Ok(reply) = decode_reply(&wire, &request, Mode::Unary, frames) else {
                    panic!("reordered predicates should be valid");
                };
                let decoded = COUNTS.get();
                for (i, answer) in reply.answers.iter().enumerate() {
                    assert!(matches!(answer, Answer::Predicate { .. }));
                    assert_eq!(answer.name(), Some(i.to_string().as_str()));
                    let token: Option<&[u8]> = None; // READ
                    if let Some(bytes) = token {
                        let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
                            panic!("invalid source");
                        };
                        assert_eq!(value.pointer("/vendor/label").and_then(|v| v.as_str()), answer.name());
                    }
                    // EXPECT
                }
                let projected = COUNTS.get();
                drop(reply);
                let final_state = COUNTS.get();
                (decoded.allocations-before.allocations, decoded.bytes-before.bytes,
                 decoded.live-before.live, projected.bytes-decoded.bytes, final_state.live-before.live)
            };
            let _ = measure();
            let sample = measure();
            let again = measure();
            println!("INTEGRATED {} {width} {padding} {enabled} {sample:?} stable={}", env!("STUDY"), sample == again);
            assert_eq!(sample.4, 0);
        }
    }
}

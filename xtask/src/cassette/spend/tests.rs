use super::*;

#[test]
fn usage_is_read_from_every_provider_shape() {
    assert_eq!(
        usage(r#"{"usage":{"prompt_tokens":10,"completion_tokens":3}}"#),
        Some((10, 3))
    );
    assert_eq!(
        usage(r#"{"usage":{"input_tokens":7,"output_tokens":2}}"#),
        Some((7, 2))
    );
    // Anthropic cache reads count as input, writes at 1.25 times.
    assert_eq!(
        usage(
            r#"{"usage":{"input_tokens":7,"cache_read_input_tokens":100,"cache_creation_input_tokens":8,"output_tokens":2}}"#
        ),
        Some((117, 2))
    );
    assert_eq!(
        usage(
            r#"{"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":1,"thoughtsTokenCount":4}}"#
        ),
        Some((5, 5))
    );
    assert_eq!(
        usage(r#"{"prompt_eval_count":8,"eval_count":6}"#),
        Some((8, 6))
    );
    let stream = "data: {\"type\":\"response.created\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":4,\"output_tokens\":9}}}\n\n";
    assert_eq!(usage(stream), Some((4, 9)));
    assert_eq!(usage(r#"{"text":"no usage"}"#), None);
}

#[test]
fn an_anthropic_stream_bills_its_start_input_and_final_output() {
    let stream = "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"cache_read_input_tokens\":100,\"output_tokens\":1}}}\n\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n\n";
    assert_eq!(usage(stream), Some((107, 42)));
    let zero = stream.replace("\"output_tokens\":42", "\"output_tokens\":0");
    assert_eq!(usage(&zero), Some((107, 0)), "a reported zero is kept");
}

fn cassette(request: &str, response: &str) -> String {
    format!(
        "when:\n  path: /v1/chat/completions\n  body: '{request}'\nthen:\n  status: 200\n  body: '{response}'\n"
    )
}

#[test]
fn a_cassette_costs_its_usage_or_its_bound() {
    let known = cassette(
        "{}",
        r#"{"usage":{"prompt_tokens":1000000,"completion_tokens":0}}"#,
    );
    let (cost, unknown) = cassette_cost("openai", &known).unwrap();
    assert!((cost - 2.5).abs() < 1e-9, "{cost}");
    assert_eq!(unknown, 0);

    // No usage: the request at three bytes a token plus the whole budget.
    let bounded = cassette(r#"{"max_tokens":1000000}"#, "{}");
    let (cost, unknown) = cassette_cost("openai", &bounded).unwrap();
    assert!(cost >= 10.0, "{cost}");
    assert_eq!(unknown, 1);

    assert_eq!(cassette_cost("llamacpp", &bounded).unwrap().0, 0.0);

    // Image routes report no tokens and are priced per image.
    let image =
        "when:\n  path: /api/v1/image/generate\n  body: '{}'\nthen:\n  status: 200\n  body: '{}'\n";
    assert!(cassette_cost("venice", image).unwrap().0 >= 0.05);
    assert!(is_image_call(
        "/v1beta/models/gemini-2.5-flash-image:generateContent"
    ));
    assert!(!is_image_call(
        "/v1beta/models/gemini-2.5-flash:generateContent"
    ));
}

#[test]
fn failed_attempts_cost_at_least_the_floor_and_unrun_ones_nothing() {
    let dir = std::env::temp_dir().join(format!("xtask-spend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("groq")).expect("dir");
    std::fs::write(
        dir.join("groq/cheap.yaml"),
        cassette(
            "{}",
            r#"{"usage":{"prompt_tokens":10,"completion_tokens":1}}"#,
        ),
    )
    .expect("fixture");
    std::fs::write(dir.join("groq/cheap.clock.json"), r#"{"readings":[]}"#).unwrap();
    std::fs::write(dir.join("groq/cheap.requests.json"), "[]").unwrap();
    let ledger = format!(
        "{}\n\
         groq\tgroq/cheap.yaml\tgroq::cheap\t1\tstarted\t-\n\
         groq\tgroq/cheap.yaml\tgroq::cheap\t1\t1\tfailed\n\
         groq\tgroq/cheap.yaml\tgroq::cheap\t2\tstarted\t-\n\
         groq\tgroq/cheap.yaml;groq/cheap.clock.json;groq/cheap.requests.json;groq/removed.yaml\tgroq::cheap\t2\t0\trecorded\n\
         groq\tgroq/cheap.yaml\tgroq::interrupted\t1\tstarted\t-\n\
         groq\tgroq/cheap.yaml\t-\t0\tskipped\towner unknown\n\
         ollama\tollama/missing.yaml\tollama::x\t1\t1\tfailed\n",
        super::super::record::LEDGER_HEADER
    );
    let (per_provider, _) = spend(&ledger, &dir).unwrap();
    let groq = per_provider["groq"];
    // One failed and one interrupted attempt at the floor, one recorded at cost.
    assert!(
        groq > 2.0 * FAILED_ATTEMPT_FLOOR && groq < 2.0 * FAILED_ATTEMPT_FLOOR + 0.001,
        "{groq}"
    );
    assert_eq!(per_provider["ollama"], 0.0);
    let fixture = dir.join("groq/cheap.yaml");
    for invalid in [
        "then: [",
        "when: {}\nthen: {body_encoding: base64, body: 'a*'}",
    ] {
        std::fs::write(&fixture, format!("{}---\n{invalid}", cassette("{}", "{}"))).unwrap();
        assert!(spend(&ledger, &dir).is_err_and(|error| error.to_string().contains("cheap.yaml")));
    }
    std::fs::remove_file(fixture).unwrap();
    let (removed, unknown) = spend(&ledger, &dir).unwrap();
    assert_eq!(removed["groq"], 2.0 * FAILED_ATTEMPT_FLOOR);
    assert_eq!(unknown, 0);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_one_hour_cache_write_costs_twice_an_input_token() {
    // Anthropic's list price: a five-minute write is 1.25 input tokens, a
    // one-hour write 2.
    assert_eq!(
        usage(
            r#"{"usage":{"cache_creation":{"ephemeral_1h_input_tokens":4,"ephemeral_5m_input_tokens":8},"cache_creation_input_tokens":12,"input_tokens":3,"output_tokens":6}}"#
        ),
        Some((3 + 4 * 2 + 10, 6))
    );
}

#[test]
fn a_cache_write_reported_only_in_the_breakdown_is_counted() {
    assert_eq!(
        usage(
            r#"{"usage":{"cache_creation":{"ephemeral_1h_input_tokens":4,"ephemeral_5m_input_tokens":8},"input_tokens":3,"output_tokens":6}}"#
        ),
        Some((3 + 4 * 2 + 10, 6))
    );
}

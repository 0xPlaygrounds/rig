use super::*;

#[test]
fn keeps_usage_even_after_long_response_text() -> Result<(), Box<dyn std::error::Error>> {
    let dir = rig_harness_test_support::scratch_dir("voice-long-trace");
    let path = dir.join("trace.jsonl");
    let trace = Trace::open(&path);
    let frame = json!({"type":"response.done", "response":{
        "id":"reply", "output":"a".repeat(FIELD + 1), "usage":{"input_tokens":200}
    }})
    .to_string();
    assert!(frame.find("input_tokens").is_some_and(|at| at > FIELD));
    trace.observe(LinkObservation::Received { frame: &frame });
    trace.observe(LinkObservation::Received {
        frame: r#"{"usageMetadata":{"responseTokenCount":12}}"#,
    });
    drop(trace);
    let lines = std::fs::read_to_string(path)?;
    std::fs::remove_dir_all(dir)?;
    let records = lines
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    let mut usage = records.iter().filter(|row| row["t"] == "usage");
    let first = usage.next().ok_or("no response usage")?;
    assert_eq!(first["usage"]["input_tokens"], 200);
    assert_eq!(first["response_id"], "reply");
    assert_eq!(
        usage.next().ok_or("no Gemini usage")?["usage"]["responseTokenCount"],
        12
    );
    let wire = records
        .iter()
        .find(|row| row["t"] == "wire_received")
        .ok_or("no wire record")?;
    assert_eq!(wire["frame"].as_str().map(str::len), Some(FIELD));
    Ok(())
}

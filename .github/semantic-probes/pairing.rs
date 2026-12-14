#[test]
fn semantic_pairing() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::{Value, json};
    use std::io::Write;

    fn errors(repairs: &[PairingError]) -> Vec<Value> {
        repairs
            .iter()
            .map(|why| match why {
                PairingError::ConsecutiveAssistant { index } => json!(["adjacent", index]),
                PairingError::UnansweredToolCall { index, call_id } => {
                    json!(["missing", index, call_id])
                }
                PairingError::OrphanToolResult { index, call_id } => {
                    json!(["orphan", index, call_id])
                }
            })
            .collect()
    }

    fn paired(output: Paired) -> Value {
        json!({"messages": output.messages, "repairs": errors(&output.repairs)})
    }

    let target = std::path::PathBuf::from(std::env::var("CARGO_TARGET_DIR")?);
    let mut out = std::io::BufWriter::new(std::fs::File::create(target.join("pairing.jsonl"))?);
    let temp = std::path::PathBuf::from(std::env::var("RUNNER_TEMP")?);
    let cases = std::fs::read_to_string(temp.join("pairing.inputs"))?;
    for case in cases.lines() {
        let mut history = Vec::new();
        for (at, token) in case.chars().enumerate() {
            let answer = |name| {
                let mut part = result(name);
                if let UserContent::ToolResult(reply) = &mut part {
                    reply.content = vec![ToolResultContent::text(format!("reply-{at}"))];
                }
                part
            };
            let message = match token {
                '-' => None,
                'U' => Some(Message::user(format!("user-{at}"))),
                'S' => Some(Message::system(format!("system-{at}"))),
                'A' => Some(Message::assistant(format!("assistant-{at}"))),
                'E' => Some(assistant(Vec::new())),
                'Z' => Some(results(&[])),
                'C' => Some(assistant(vec![call("a")])),
                'D' => Some(assistant(vec![call("a"), call("b"), call("a")])),
                'a' | 'b' => Some(Message::User {
                    content: vec![answer(if token == 'a' { "a" } else { "b" })],
                }),
                'M' => Some(Message::User {
                    content: vec![UserContent::text(format!("mixed-{at}")), answer("a")],
                }),
                _ => return Err(format!("unknown pairing input {case}").into()),
            };
            history.push(message);
        }
        let mut row = json!({"case": case});
        for stored in [false, true] {
            for answers in [false, true] {
                let output = pair(history.clone(), Pairing { stored, answers });
                row[format!("pair:{stored}:{answers}")] = paired(output);
            }
        }
        if !case.contains('-') {
            let messages: Vec<_> = history.into_iter().flatten().collect();
            row["repair"] = paired(repair(messages.clone()));
            let entries = (1_u64..).zip(messages).map(|(n, message)| Entry {
                message: Arc::new(message),
                author: Some(Author::plugin(format!("author-{n}"))),
                id: Some(MessageId(n)),
                made: Some(1000 + n),
                facts: ResultFacts::default(),
            });
            let output = normalize(entries.collect());
            row["normalize"] = json!({
                "entries": output.entries, "repairs": errors(&output.repairs),
                "merged": output.merged, "dropped": output.dropped,
            });
        }
        writeln!(out, "{row}")?;
    }
    out.flush()?;
    Ok(())
}

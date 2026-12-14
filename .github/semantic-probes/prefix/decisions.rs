#[tokio::test]
async fn rejected_probability_leaves_evidence_only_with_the_caller() -> Result<()> {
    use rig_core::wire::{FramePrefix, Mode, WireFrame, decode_reply};

    let body = br#"{ "answers":[{"type":"predicate","probability":1.20,"vendor":"private-17"}]}"#;
    let http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from_static(body),
        location: None,
    });
    let model = OpenAIConfig::new("sk-test")
        .connect(http)
        .decisions("gpt-6-luna");
    let request = DecisionRequest::new("yes", vec![Question::predicate(None, "agrees")]);
    let frame = WireFrame::Bytes(body.to_vec());
    let baseline = decode_reply(&model.wire, &request, Mode::Unary, [frame.clone()]);
    let expected = baseline.err().ok_or_else(|| anyhow::anyhow!("accepted 1.2"))?;
    ensure!(expected.to_string().contains("probability"));
    let frames = [frame.clone(), frame];
    let (offline, prefix) =
        FramePrefix::decode(&model.wire, &request, Mode::Unary, frames, 1, body.len());
    for (entries, bytes) in [(2, usize::MAX), (3, 2 * body.len())] {
        let (scoped, seal) = model.clone().capture_frames(entries, bytes);
        for _ in 0..3 {
            let result = scoped.call(request.clone()).await;
            ensure!(result.is_err_and(|err| err.to_string() == expected.to_string()));
        }
        let evidence = seal();
        ensure!(evidence.limited());
        ensure!(matches!(evidence.frames(), [(0, _), (1, _)]));
    }
    let (model, seal) = model.capture_frames(1, body.len());
    let live = model.call(request).await;
    let captured = seal();
    for (result, evidence) in [(offline, prefix), (live, captured)] {
        let err = result.err().ok_or_else(|| anyhow::anyhow!("accepted 1.2"))?;
        ensure!(err.to_string() == expected.to_string());
        ensure!(!format!("{err:?} {evidence:?}").contains("private-17"));
        ensure!(!evidence.limited());
        let [(0, frame)] = evidence.frames() else {
            anyhow::bail!("expected just the rejected frame");
        };
        ensure!(frame.as_bytes() == body);
        let raw: serde_json::Value = serde_json::from_slice(frame.as_bytes())?;
        ensure!(raw.pointer("/answers/0/vendor") == Some(&json!("private-17")));
    }
    Ok(())
}

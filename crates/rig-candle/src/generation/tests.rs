use super::*;
use rig_core::message::Message;

/// Pure parse/emission regression: no model artifact or provider call is needed.
#[test]
fn parsed_missing_ids_keep_their_identity_and_provenance_through_stream_emission() {
    let request = CompletionRequest::from(vec![Message::user("tools")]);
    let raw = r#"<tool_call>{"name":"same","arguments":{"n":1}}</tool_call><tool_call>{"id":"tool-0","name":"same","arguments":{"n":2}}</tool_call><tool_call>{"name":"same","arguments":{"n":3}}</tool_call>"#;
    let parsed = crate::protocol::parse_assistant(raw, &request, ConversationProtocol::Qwen3)
        .expect("valid parsed tool event");
    let expected = parsed.items.clone();
    let mut emitted = Vec::new();
    emit_parsed_items(parsed.items, |event| {
        let GenerationEvent::ToolCall(call) = event else {
            return Err(CandleFault::Inference.because("expected only tool calls"));
        };
        emitted.push(rig_core::message::AssistantContent::ToolCall(call));
        Ok(())
    })
    .expect("valid parsed tool event");
    assert_eq!(emitted.len(), 3);
    // The call that named its id keeps it; the others keep the ids rig
    // issued when parsing.
    let ids: Vec<_> = emitted
        .iter()
        .filter_map(|content| match content {
            rig_core::message::AssistantContent::ToolCall(call) => Some(call.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 3, "{ids:?}");
    assert_eq!(
        ids.get(1).map(ToString::to_string).as_deref(),
        Some("tool-0")
    );
    assert!(
        [ids.first(), ids.get(2)]
            .iter()
            .all(|id| id.is_some_and(|id| id.provider().is_none()))
    );
    assert_eq!(
        serde_json::to_value(emitted).expect("valid parsed tool event"),
        serde_json::to_value(expected).expect("valid parsed tool event")
    );
}

#[test]
fn sampler_respects_repeat_penalty_cutoffs_and_same_seed_determinism() {
    use candle_core::Device;

    let logits =
        Tensor::new(&[1.0_f32, 3.0, -2.0, 2.5, 0.0, -1.0], &Device::Cpu).expect("logits tensor");

    // Greedy picks argmax (token 1); heavy repeat penalty on duplicate token 1
    // drops logit 1 from 3.0 to 1.5, so token 3 (2.5) wins.
    let mut greedy = Sampler::new(GenerationConfig {
        temperature: 0.0,
        repeat_penalty: 2.0,
        ..Default::default()
    });
    assert_eq!(greedy.sample(&logits, &[]).expect("argmax"), 1);
    assert_eq!(greedy.sample(&logits, &[1, 1, 1]).expect("penalized"), 3);

    // Top-K = 2 must only draw from the top 2 tokens ({1, 3}).
    let mut top_k = Sampler::new(GenerationConfig {
        seed: 42,
        top_k: Some(2),
        top_p: None,
        temperature: 1.0,
        ..Default::default()
    });
    for _ in 0..64 {
        let tok = top_k.sample(&logits, &[]).expect("top_k");
        assert!(tok == 1 || tok == 3, "unexpected token {tok}");
    }

    // Top-P with peaked distribution must never draw low-probability tail tokens.
    let peaked =
        Tensor::new(&[20.0_f32, 0.0, -20.0, -20.0, -20.0, -20.0], &Device::Cpu).expect("peaked");
    let mut top_p = Sampler::new(GenerationConfig {
        seed: 99,
        top_p: Some(0.9),
        temperature: 1.0,
        ..Default::default()
    });
    for _ in 0..32 {
        assert_eq!(top_p.sample(&peaked, &[]).expect("top_p"), 0);
    }

    // Same seed produces identical draw sequences for TopKThenTopP.
    let config = GenerationConfig {
        seed: 123,
        top_k: Some(4),
        top_p: Some(0.85),
        ..Default::default()
    };
    let mut a = Sampler::new(config.clone());
    let mut b = Sampler::new(config);
    let seq_a: Vec<u32> = (0..32)
        .map(|_| a.sample(&logits, &[0, 2]).expect("a"))
        .collect();
    let seq_b: Vec<u32> = (0..32)
        .map(|_| b.sample(&logits, &[0, 2]).expect("b"))
        .collect();
    assert_eq!(seq_a, seq_b);

    // Non-contiguous tensor fallback matches contiguous greedy output.
    let matrix = Tensor::new(&[[1.0_f32, 5.0], [3.0, 2.0]], &Device::Cpu).expect("mat");
    let strided = matrix
        .t()
        .expect("t")
        .narrow(0, 1, 1)
        .expect("narrow")
        .squeeze(0)
        .expect("sq");
    assert_eq!(greedy.sample(&strided, &[]).expect("strided"), 0);
}

#[test]
fn truncating_prompt_history_preserves_each_draw_as_the_window_moves() {
    let logits =
        Tensor::new(&[1.0_f32, 1.5, 1.6, -1.0], &candle_core::Device::Cpu).expect("logits");
    for (repeat_penalty, repeat_last_n) in [(1.0, 4), (2.0, 0), (2.0, 3), (2.0, 64)] {
        let mut full = vec![1, 0, 2, 1, 2, 3];
        let config = GenerationConfig {
            repeat_penalty,
            repeat_last_n,
            ..Default::default()
        };
        let mut a = Sampler::new(config.clone());
        let mut b = Sampler::new(config);
        let mut trimmed = recent_tokens(&full, b.config.repeat_last_n).to_vec();
        for _ in 0..12 {
            let token = a.sample(&logits, &full).expect("full");
            assert_eq!(b.sample(&logits, &trimmed).expect("trimmed"), token);
            full.push(token);
            trimmed.push(token);
        }
    }
}

#[test]
fn effective_cutoffs_match_uncut_and_single_winner_draws() {
    let logits = Tensor::new(&[0.0_f32, 0.1, 0.2, 0.3], &candle_core::Device::Cpu).expect("logits");
    let draws = |top_k, top_p| {
        let mut sampler = Sampler::new(GenerationConfig {
            top_k,
            top_p,
            ..Default::default()
        });
        (0..32)
            .map(|_| sampler.sample(&logits, &[]).expect("draw"))
            .collect::<Vec<_>>()
    };
    assert_eq!(draws(Some(4), Some(1.0)), draws(None, None));
    assert_eq!(draws(Some(4), Some(0.8)), draws(None, Some(0.8)));
    assert_eq!(draws(Some(3), Some(0.1)), vec![3; 32]);
    assert_eq!(draws(None, Some(0.1)), vec![3; 32]);
    assert_eq!(draws(Some(1), None), vec![3; 32]);
}

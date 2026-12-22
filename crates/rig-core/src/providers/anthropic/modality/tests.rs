use super::*;

/// The entry is Anthropic's, as recorded in
/// `crates/rig-cassette/fixtures/cassettes/anthropic/models/list_models_smoke.yaml`,
/// with the fields Rig reads. A gateway's may state less.
#[test]
fn a_listed_model_keeps_its_name_and_limits() {
    let page: ModelsPage = serde_json::from_value(serde_json::json!({
        "data": [
            {"id": "claude-a", "display_name": "Claude A", "type": "model",
             "max_input_tokens": 1_000_000, "max_tokens": 128_000},
            {"id": "gateway-model"},
        ],
        "has_more": false,
    }))
    .expect("a page");
    let models: Vec<ModelInfo> = page.data.into_iter().map(ModelInfo::from).collect();
    let read = |model: &ModelInfo| {
        let limits = (model.context_length, model.max_output_tokens);
        (model.display_name().to_owned(), limits)
    };
    let expected = [
        ("Claude A".to_owned(), (Some(1_000_000), Some(128_000))),
        ("gateway-model".to_owned(), (None, None)),
    ];
    assert_eq!(models.iter().map(read).collect::<Vec<_>>(), expected);
}

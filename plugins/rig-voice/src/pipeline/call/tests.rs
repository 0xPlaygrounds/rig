use serde_json::json;

use super::usable;
use crate::VoiceSettings;

#[test]
fn only_the_pipeline_is_used_and_anything_else_is_named() {
    let of = |settings| serde_json::from_value::<VoiceSettings>(settings).expect("settings");
    let local = json!({"base_url": "http://127.0.0.1:8000/v1"});
    for fits in [json!({"provider": "pipeline"}), json!({"stt": local})] {
        assert_eq!(usable(&of(fits)), Ok(()));
    }
    for live in ["openai", "gemini", "xai"] {
        let why = usable(&of(json!({"provider": live, "stt": local}))).unwrap_err();
        assert!(why.contains(live) && why.contains("pipeline"), "{why}");
    }
    let why = usable(&of(json!({}))).unwrap_err();
    assert!(why.contains("none is set up"), "{why}");
}

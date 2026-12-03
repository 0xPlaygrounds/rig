use http::{StatusCode, header};
use serde_json::{Value, json};

use crate::{
    providers::ark::{ArkConfig, SEED_AUDIO_1_5},
    test_utils::{MockHttpResponse, SequencedHttpClient},
};

use super::SeedAudioRequest;

const AUDIO: &str = "https://files.invalid/reference.wav";
const VIDEO: &str = "tos://bucket/clip.mp4";

#[tokio::test]
async fn audio_sends_each_task_to_the_native_route_and_decodes_artifacts() {
    let response = json!({
        "id":"cg-test","model":SEED_AUDIO_1_5,
        "content":{
            "audios":[
                {"url":"https://result.invalid/voice.mp3","type":"speaker","description":"Dialogue"},
                {"url":"https://result.invalid/music.mp3","type":"bgm"}
            ],
            "video_url":"https://result.invalid/dubbed.mp4",
            "subtitles":[{"format":"srt","url":"https://result.invalid/translated.srt"}],
            "subtitles_source":[{"format":"jsonl","url":"https://result.invalid/original.jsonl"}]
        },
        "output_format":"mp3","usage":{"duration_ms":5000,"final_duration_ms":5010}
    });
    let http =
        SequencedHttpClient::new((0..5).map(|_| MockHttpResponse::success(response.to_string())));
    let mut config = ArkConfig::new("test-ark-key");
    config.audio_base_url = "https://audio-relay.invalid/ark/api/v3/".into();
    let ark = config.connect(http.clone());
    let model = ark.audio(None);
    let mut dubbed = SeedAudioRequest::dub(VIDEO, "fr");
    dubbed.include = vec![
        "video_url".into(),
        "subtitles.srt".into(),
        "subtitles_source.jsonl".into(),
    ];
    dubbed.output_format = Some("mp3".into());
    dubbed.audio_config = Some(json!({"sample_rate":44100}));

    let cases = [
        (
            SeedAudioRequest::text("Rain"),
            json!([{"type":"text","text":"Rain"}]),
        ),
        (
            SeedAudioRequest::text("Moonlight").with_reference_image("data:image/png;base64,YQ=="),
            json!([{"type":"text","text":"Moonlight"},{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="},"role":"reference_image"}]),
        ),
        (
            SeedAudioRequest::text("Rain")
                .with_reference_audio(AUDIO)
                .with_reference_video(VIDEO),
            json!([{"type":"text","text":"Rain"},{"type":"audio_url","audio_url":{"url":AUDIO},"role":"reference_audio"},{"type":"video_url","video_url":{"url":VIDEO},"role":"reference_video"}]),
        ),
        (
            SeedAudioRequest::separate("Split the voice and music", AUDIO),
            json!([{"type":"text","text":"Split the voice and music"},{"type":"audio_url","audio_url":{"url":AUDIO},"role":"separate_audio"}]),
        ),
        (
            dubbed,
            json!([{"type":"video_url","video_url":{"url":VIDEO},"role":"dubbing_video"}]),
        ),
    ];
    for (request, _) in &cases {
        let reply = model
            .call(request.clone())
            .await
            .expect("native audio result");
        assert_eq!(reply.id, "cg-test");
        let track = reply.content.audios.first().expect("voice track");
        assert_eq!(track.kind.as_deref(), Some("speaker"));
        assert_eq!(track.url, "https://result.invalid/voice.mp3");
        assert_eq!(reply.content.audios.len(), 2);
        assert_eq!(
            reply.content.video_url.as_deref(),
            Some("https://result.invalid/dubbed.mp4")
        );
        assert_eq!(
            reply
                .content
                .subtitles
                .first()
                .map(|subtitle| subtitle.format.as_str()),
            Some("srt")
        );
        assert_eq!(
            reply
                .content
                .subtitles_source
                .first()
                .map(|subtitle| subtitle.format.as_str()),
            Some("jsonl")
        );
        assert_eq!(
            reply.usage.and_then(|usage| usage.final_duration_ms),
            Some(5010)
        );
    }
    for (request, (input, content)) in http.requests().iter().zip(cases) {
        assert_eq!(
            request.uri,
            "https://audio-relay.invalid/ark/api/v3/contents/generations"
        );
        assert_eq!(
            request.headers[header::AUTHORIZATION],
            "Bearer test-ark-key"
        );
        assert!(request.headers[header::AUTHORIZATION].is_sensitive());
        let mut body = serde_json::to_value(input).expect("request JSON");
        body["model"] = json!(SEED_AUDIO_1_5);
        body["content"] = content;
        assert_eq!(
            serde_json::from_slice::<Value>(&request.body).expect("sent JSON"),
            body
        );
    }
    assert_eq!(http.remaining_responses(), 0);
}

#[tokio::test]
async fn audio_keeps_custom_model_id_and_surfaces_provider_errors() {
    let error = r#"{"error":{"code":"InvalidParameter","message":"audio not available"}}"#;
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(error),
        MockHttpResponse::error(StatusCode::TOO_MANY_REQUESTS, error),
    ]);
    let ark = ArkConfig::new("test-ark-key").connect(http.clone());
    let model = ark.audio(Some("ep-audio-custom"));
    let rejected = model
        .call(SeedAudioRequest::text("Rain"))
        .await
        .expect_err("error envelope");
    assert_eq!(rejected.report().code.as_deref(), Some("InvalidParameter"));
    let throttled = model
        .call(SeedAudioRequest::text("Rain"))
        .await
        .expect_err("HTTP rejection");
    assert_eq!(
        throttled.provider_response_status(),
        Some(StatusCode::TOO_MANY_REQUESTS)
    );

    let requests = http.requests();
    assert_eq!(requests.len(), 2);
    let sent = requests.first().expect("first request");
    assert_eq!(
        sent.uri,
        "https://ark.cn-beijing.volces.com/api/v3/contents/generations"
    );
    let body = serde_json::from_slice::<Value>(&sent.body).expect("sent JSON");
    assert_eq!(body["model"], "ep-audio-custom");
}

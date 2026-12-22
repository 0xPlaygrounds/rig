use serde_json::json;

use crate::driver::Model;
use crate::error::ErrorKind;
use crate::http_client::multipart::PartContent;
use crate::providers::minimax::voice_clone::{
    CloneAudio, VoiceClone, VoiceCloneRequest, VoiceClones,
};
use crate::providers::openai::wire::{MINIMAX, MINIMAX_CHINA, OPENAI, OpenAIConfig};
use crate::test_utils::{RecordingHttpClient, json_body};
use crate::wire::{Body, Mode, Wire};

fn minimax() -> OpenAIConfig {
    OpenAIConfig::with_key(&MINIMAX, "key")
}

#[test]
fn the_longer_family_prefix_wins_in_any_ascii_case() {
    use super::{Family, family};
    assert!(matches!(family("mINimAx-M3.1-Flash"), Family::M31Flash));
    assert!(matches!(family("MINIMAX-m3.2"), Family::M3));
    assert!(matches!(family("minimax-M4-highspeed"), Family::M31Flash));
    assert!(matches!(family("MiniMax-M"), Family::Other));
    assert!(matches!(family("MiniMax-M３"), Family::Other));
}

/// Only the families with two tiers are sent one.
#[test]
fn a_single_tier_family_is_sent_no_service_tier() {
    use super::{Family, service_tier};
    use crate::completion::{ServiceTier, options::Mapping};
    let sends = |family, tier| match service_tier(family, &tier, "no") {
        Mapping::Send(body) => body["service_tier"].as_str().map(str::to_owned),
        Mapping::Omit(_) => Some(String::new()),
        _ => None,
    };
    for (family, default, priority) in [
        (Family::M3, "standard", Some("priority")),
        (Family::Other, "standard", Some("priority")),
        (Family::M31Flash, "", None),
    ] {
        assert_eq!(
            sends(family, ServiceTier::Default).as_deref(),
            Some(default)
        );
        assert_eq!(sends(family, ServiceTier::Priority).as_deref(), priority);
        assert_eq!(sends(family, ServiceTier::Auto), None);
        assert_eq!(sends(family, ServiceTier::Flex), None);
    }
}

#[tokio::test]
async fn image_requests_validation_and_decoding() {
    use crate::image_generation::ImageGenerationRequest;
    use crate::providers::minimax::{IMAGE_01, IMAGE_01_LIVE};

    let wire = || minimax().image_generation(IMAGE_01);
    let request = || {
        ImageGenerationRequest::new("a lighthouse")
            .width(1024)
            .height(768)
    };
    let encoded = OpenAIConfig::with_key(&MINIMAX_CHINA, "key")
        .image_generation(IMAGE_01)
        .encode(request(), Mode::Unary)
        .expect("encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "https://api.minimax.cn/v1/image_generation"
    );
    assert_eq!(
        json_body(&encoded.request),
        json!({"model": "image-01", "prompt": "a lighthouse", "width": 1024, "height": 768, "response_format": "base64"})
    );

    let ratio = ImageGenerationRequest::new("a lighthouse")
        .additional_params(json!({"aspect_ratio": "16:9"}));
    assert_eq!(
        json_body(&wire().encode(ratio, Mode::Unary).expect("encodes").request),
        json!({"model": "image-01", "prompt": "a lighthouse", "response_format": "base64", "aspect_ratio": "16:9"})
    );

    for (req, expected) in [
        (ImageGenerationRequest::new("a lighthouse"), "256x256"),
        (
            request().additional_params(json!({"width": 100})),
            "100x768",
        ),
        (
            request().additional_params(json!({"width": "wide"})),
            "\"wide\"x768",
        ),
    ] {
        let err = wire().encode(req, Mode::Unary).expect_err("refused");
        assert!(err.to_string().contains(expected), "{err}");
    }
    wire()
        .encode(
            ImageGenerationRequest::new("a lighthouse")
                .additional_params(json!({"width": 1024, "height": 1024})),
            Mode::Unary,
        )
        .expect("in range");
    let live = minimax()
        .image_generation(IMAGE_01_LIVE)
        .encode(ImageGenerationRequest::new("a lighthouse"), Mode::Unary)
        .expect("live");
    assert!(json_body(&live.request).get("width").is_none());

    let reply = json!({
        "id": "03ff3cd0820949eb8a410056b5f21d38",
        "data": {"image_base64": ["aGk=", "aGk="]},
        "metadata": {"success_count": 2, "failed_count": 0},
        "base_resp": {"status_code": 0, "status_msg": "success"},
    });
    let response = Model::new(wire(), RecordingHttpClient::new(reply.to_string()))
        .call(request())
        .await
        .expect("decodes");
    assert_eq!(response.image, b"hi");
    assert_eq!(response.provider, "minimax");
    assert_eq!(
        response.response_id.as_deref(),
        Some("03ff3cd0820949eb8a410056b5f21d38")
    );

    let failed = json!({"id": "trace", "data": null, "base_resp": {"status_code": 1026, "status_msg": "input new_sensitive"}});
    let err = Model::new(wire(), RecordingHttpClient::new(failed.to_string()))
        .call(ImageGenerationRequest::new("x").width(1024).height(1024))
        .await
        .expect_err("fails");
    assert_eq!(err.kind(), ErrorKind::ProviderResponse);
    assert!(
        !err.to_string().contains("1026")
            && err
                .provider_response_body()
                .is_some_and(|body| body.contains("1026")),
        "{err}"
    );
}

#[tokio::test]
async fn a_speech_request_nests_the_voice_and_decodes_hex_audio() {
    use crate::audio_generation::AudioGenerationRequest;
    use crate::providers::minimax::SPEECH_2_8_HD;

    let wire = || minimax().audio_generation(SPEECH_2_8_HD);
    let request = || {
        AudioGenerationRequest::new("Hello", "English_Graceful_Lady")
            .speed(1.25)
            .additional_params(
                json!({"voice_setting": {"vol": 2}, "audio_setting": {"format": "wav"}}),
            )
    };
    let encoded = wire().encode(request(), Mode::Unary).expect("encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "https://api.minimax.io/v1/t2a_v2"
    );
    assert_eq!(
        json_body(&encoded.request),
        json!({
            "model": "speech-2.8-hd", "text": "Hello", "stream": false, "output_format": "hex",
            "voice_setting": {"voice_id": "English_Graceful_Lady", "speed": 1.25, "vol": 2},
            "audio_setting": {"format": "wav"},
        })
    );
    for params in [None, Some(json!({"language_boost": "auto"}))] {
        let req =
            AudioGenerationRequest::new("Hello", "English_Graceful_Lady").additional_params(params);
        assert_eq!(
            json_body(&wire().encode(req, Mode::Unary).expect("encodes").request)["voice_setting"],
            json!({"voice_id": "English_Graceful_Lady", "speed": 1.0})
        );
    }

    let reply = json!({
        "data": {"audio": "52494646ff00", "status": 2},
        "extra_info": {"audio_format": "wav", "usage_characters": 5},
        "trace_id": "01b8bf9bb7433cc75c18eee6cfa8fe21",
        "base_resp": {"status_code": 0, "status_msg": "success"},
    });
    let response = Model::new(wire(), RecordingHttpClient::new(reply.to_string()))
        .call(request())
        .await
        .expect("decodes");
    assert_eq!(response.audio, b"RIFF\xff\x00");
    assert_eq!(
        response.response_id.as_deref(),
        Some("01b8bf9bb7433cc75c18eee6cfa8fe21")
    );

    let url_reply = json!({"data": {"audio": "https://cdn.example/a.mp3", "status": 2}});
    let err = Model::new(wire(), RecordingHttpClient::new(url_reply.to_string()))
        .call(request())
        .await
        .expect_err("not hex");
    assert!(err.to_string().contains("hex"), "{err}");
}

#[tokio::test]
async fn voice_cloning_requests_and_replies() {
    let wire = || VoiceClones::new(minimax());
    let upload = wire()
        .encode(
            VoiceCloneRequest::Upload(CloneAudio::prompt("clip.wav", b"RIFF".to_vec())),
            Mode::Unary,
        )
        .expect("encodes");
    assert_eq!(
        upload.request.uri().to_string(),
        "https://api.minimax.io/v1/files/upload"
    );
    let Body::Multipart(form) = upload.request.body() else {
        panic!("multipart");
    };
    let parts: Vec<_> = form
        .parts()
        .iter()
        .map(|p| {
            let content = match p.content() {
                PartContent::Text(t) => t.clone(),
                PartContent::Binary(b) => String::from_utf8_lossy(b).into_owned(),
            };
            (
                p.name().to_owned(),
                p.get_filename().map(str::to_owned),
                content,
            )
        })
        .collect();
    assert_eq!(
        parts,
        vec![
            ("purpose".into(), None, "prompt_audio".into()),
            ("file".into(), Some("clip.wav".into()), "RIFF".into())
        ]
    );

    let err = wire()
        .encode(
            VoiceCloneRequest::Upload(CloneAudio::sample("sample.ogg", b"OggS".to_vec())),
            Mode::Unary,
        )
        .expect_err("no ogg");
    assert!(err.to_string().contains("sample.ogg"), "{err}");

    let clone = VoiceClone::new(123_456_789_012_345_680, "MyVoice001")
        .prompt(987_654_321, "This voice sounds natural.")
        .preview("Hello there.", "speech-2.8-hd")
        .additional_params(json!({"need_noise_reduction": true}));
    let encoded = wire()
        .encode(VoiceCloneRequest::Clone(clone), Mode::Unary)
        .expect("encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "https://api.minimax.io/v1/voice_clone"
    );
    assert_eq!(
        json_body(&encoded.request),
        json!({
            "file_id": 123_456_789_012_345_680_i64, "voice_id": "MyVoice001",
            "clone_prompt": {"prompt_audio": 987_654_321, "prompt_text": "This voice sounds natural."},
            "text": "Hello there.", "model": "speech-2.8-hd", "need_noise_reduction": true,
        })
    );
    let err = VoiceClones::new(OpenAIConfig::with_key(&OPENAI, "key"))
        .encode(
            VoiceCloneRequest::Clone(VoiceClone::new(1, "MyVoice001")),
            Mode::Unary,
        )
        .expect_err("OpenAI serves no voice cloning");
    assert!(err.to_string().contains("MiniMax"), "{err}");

    let upload_reply = json!({"file": {"file_id": 123_456_789_012_345_680_i64, "bytes": 5_896_337, "created_at": 1_700_469_398, "filename": "sample.mp3", "purpose": "voice_clone"}, "base_resp": {"status_code": 0, "status_msg": "success"}});
    let file = Model::new(wire(), RecordingHttpClient::new(upload_reply.to_string()))
        .upload(CloneAudio::sample("sample.mp3", b"ID3".to_vec()))
        .await
        .expect("decodes");
    assert_eq!(file.file_id, 123_456_789_012_345_680);

    let clone_reply = json!({"input_sensitive": false, "demo_audio": "https://cdn.example/preview.mp3", "extra_info": {"usage_characters": 12}, "base_resp": {"status_code": 0, "status_msg": "success"}});
    let voice = Model::new(wire(), RecordingHttpClient::new(clone_reply.to_string()))
        .clone_voice(
            VoiceClone::new(file.file_id, "MyVoice001")
                .additional_params(json!({"voice_id": "MyVoice002"})),
        )
        .await
        .expect("decodes");
    assert_eq!(voice.voice_id, "MyVoice002");
    assert_eq!(
        voice.demo_audio.as_deref(),
        Some("https://cdn.example/preview.mp3")
    );

    let refused =
        json!({"base_resp": {"status_code": 2038, "status_msg": "no cloning permission"}});
    let err = Model::new(wire(), RecordingHttpClient::new(refused.to_string()))
        .clone_voice(VoiceClone::new(file.file_id, "MyVoice001"))
        .await
        .expect_err("fails");
    assert_eq!(err.kind(), ErrorKind::ProviderResponse);
}

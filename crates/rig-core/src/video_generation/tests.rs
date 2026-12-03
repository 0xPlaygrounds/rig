use serde_json::{Value, json};

use crate::{
    http_client::StatusCode,
    test_utils::{MockHttpResponse, SequencedHttpClient},
};

use super::*;

const PROMPT: &str = "A kite rises over a lake";
const IMAGE: &str = "https://assets.example/first.png";
const VIDEO: &str = "https://assets.example/output.mp4";

fn request(image: Option<&str>) -> VideoRequest {
    VideoRequest {
        prompt: PROMPT.into(),
        first_frame_url: image.map(str::to_owned),
        duration_seconds: Some(5),
        aspect_ratio: None,
    }
}

fn setup(replies: &[Value]) -> (VideoClient, SequencedHttpClient) {
    let http = SequencedHttpClient::new(
        replies
            .iter()
            .map(|reply| MockHttpResponse::success(reply.to_string())),
    );
    let client = VideoClient::connect(http.clone())
        .with_jimeng("test-access", "test-secret")
        .with_kling("test-access", "test-secret")
        .with_wan("ws-example", "test-token")
        .expect("valid workspace ID");
    (client, http)
}

#[tokio::test]
async fn jimeng_submits_a_first_frame_and_queries_to_completion() {
    let (client, http) = setup(&[
        json!({"code":10000,"data":{"task_id":"12345"}}),
        json!({"code":10000,"data":{"status":"in_queue"}}),
        json!({"code":10000,"data":{"status":"generating"}}),
        json!({"code":10000,"data":{"status":"done","video_url":VIDEO}}),
    ]);
    let task = client
        .submit(VideoProvider::Jimeng, request(Some(IMAGE)))
        .await
        .expect("submitted");
    assert!(task.image_to_video);
    assert_eq!(
        client.status(&task).await.expect("queued"),
        VideoStatus::Queued
    );
    assert_eq!(
        client.status(&task).await.expect("running"),
        VideoStatus::Running
    );
    assert_eq!(
        client.status(&task).await.expect("complete"),
        VideoStatus::Succeeded {
            video_urls: vec![VIDEO.into()]
        }
    );

    let calls = http.requests();
    let submit = calls.first().expect("submit call");
    assert!(
        submit
            .uri
            .ends_with("/?Action=CVSync2AsyncSubmitTask&Version=2022-08-31")
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&submit.body).expect("request JSON"),
        json!({"req_key":"jimeng_ti2v_v30_pro","prompt":PROMPT,"image_urls":[IMAGE],"frames":121})
    );
    assert!(submit.headers[http::header::AUTHORIZATION].is_sensitive());
    let query = calls.get(1).expect("query call");
    assert!(
        query
            .uri
            .ends_with("/?Action=CVSync2AsyncGetResult&Version=2022-08-31")
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&query.body).expect("request JSON"),
        json!({"req_key":"jimeng_ti2v_v30_pro","task_id":"12345"})
    );
}

#[tokio::test]
async fn kling_uses_separate_routes_for_each_input_mode() {
    for (image, route) in [(None, "text2video"), (Some(IMAGE), "image2video")] {
        let (client, http) = setup(&[
            json!({"code":0,"data":{"task_id":"Kling-123"}}),
            json!({"code":0,"data":{"task_status":"succeed","task_result":{"videos":[{"url":VIDEO}]}}}),
        ]);
        let task = client
            .submit(VideoProvider::Kling, request(image))
            .await
            .expect("submitted");
        assert_eq!(task.image_to_video, image.is_some());
        let saved = serde_json::to_string(&task).expect("serialized task");
        let restored = serde_json::from_str(&saved).expect("restored task");
        assert_eq!(
            client.status(&restored).await.expect("complete"),
            VideoStatus::Succeeded {
                video_urls: vec![VIDEO.into()]
            }
        );

        let calls = http.requests();
        let submit = calls.first().expect("submit call");
        let body: Value = serde_json::from_slice(&submit.body).expect("request JSON");
        assert_eq!(
            submit.uri,
            format!("https://api-beijing.klingai.com/v1/videos/{route}")
        );
        assert_eq!(body["model_name"], "kling-v3");
        assert_eq!(body["duration"], "5");
        assert_eq!(body["image"].as_str(), image);
        let query = calls.get(1).expect("query call");
        assert_eq!(query.uri, format!("{}/Kling-123", submit.uri));
        assert!(query.body.is_empty());
    }
}

#[tokio::test]
async fn wan_uses_workspace_async_api_and_preserves_failure() {
    let (client, http) = setup(&[
        json!({"output":{"task_id":"wan-123","task_status":"PENDING"}}),
        json!({"output":{"task_id":"wan-123","task_status":"FAILED","code":"InvalidParameter","message":"image invalid"}}),
    ]);
    let task = client
        .submit(VideoProvider::Wan, request(Some(IMAGE)))
        .await
        .expect("submitted");
    assert_eq!(
        client.status(&task).await.expect("failed status"),
        VideoStatus::Failed {
            code: "InvalidParameter".into(),
            message: Some("image invalid".into()),
        }
    );
    let calls = http.requests();
    let submit = calls.first().expect("submit call");
    let base = "https://ws-example.cn-beijing.maas.aliyuncs.com/api/v1";
    assert_eq!(
        submit.uri,
        format!("{base}/services/aigc/video-generation/video-synthesis")
    );
    assert_eq!(submit.headers["X-DashScope-Async"], "enable");
    assert_eq!(
        serde_json::from_slice::<Value>(&submit.body).expect("request JSON"),
        json!({
            "model":"wan3.0-video","input":{"prompt":PROMPT,"media":[{"type":"first_frame","url":IMAGE}]},"parameters":{"duration":5}
        })
    );
    assert_eq!(
        calls.get(1).expect("query call").uri,
        format!("{base}/tasks/wan-123")
    );
}

#[tokio::test]
async fn validation_happens_before_any_request_and_rejection_surfaces() {
    let http = SequencedHttpClient::new([MockHttpResponse::error(
        StatusCode::UNAUTHORIZED,
        r#"{"code":"InvalidApiKey","message":"invalid key"}"#,
    )]);
    let client = VideoClient::connect(http.clone())
        .with_wan("ws-example", "test-token")
        .expect("valid workspace");
    assert!(matches!(
        client
            .submit(VideoProvider::Wan, request(Some("file:///frame.png")))
            .await,
        Err(VideoError::Invalid(_))
    ));
    assert!(matches!(
        client.submit(VideoProvider::Kling, request(None)).await,
        Err(VideoError::Unconfigured(VideoProvider::Kling))
    ));
    assert!(http.requests().is_empty());
    assert!(matches!(
        client.submit(VideoProvider::Wan, request(None)).await,
        Err(VideoError::Provider(_))
    ));
}

#[tokio::test]
async fn tools_submit_text_and_return_video_link() {
    use crate::tool::{Tool, ToolContext};

    let (client, http) = setup(&[
        json!({"output":{"task_id":"wan-123","task_status":"PENDING"}}),
        json!({"output":{"task_id":"wan-123","task_status":"SUCCEEDED","video_url":VIDEO}}),
    ]);
    let mut context = ToolContext::default();
    let task = client
        .generate_tool()
        .call(
            &mut context,
            GenerateVideoArgs {
                provider: VideoProvider::Wan,
                request: request(None),
            },
        )
        .await
        .expect("task handle");
    assert!(!task.image_to_video);
    let result = client
        .status_tool()
        .call(&mut context, task)
        .await
        .expect("tool result");
    assert_eq!(
        serde_json::to_value(result).expect("result JSON"),
        json!({"status":"succeeded","video_urls":[VIDEO]})
    );
    let requests = http.requests();
    let submit = requests.first().expect("submit request");
    assert_eq!(
        serde_json::from_slice::<Value>(&submit.body).expect("request JSON")["input"],
        json!({"prompt":PROMPT})
    );
}

#[tokio::test]
async fn custom_relays_receive_the_selected_model_and_credentials() {
    let cases = [
        (
            VideoProvider::Jimeng,
            "https://relay.example/team/jimeng",
            "https://relay.example/team/jimeng?Action=CVSync2AsyncSubmitTask&Version=2022-08-31",
            "https://relay.example/team/jimeng?Action=CVSync2AsyncGetResult&Version=2022-08-31",
            json!({"code":10000,"data":{"task_id":"abc-123"}}),
            json!({"code":10000,"data":{"status":"done","video_url":VIDEO}}),
            json!({"req_key":"new-model","prompt":PROMPT,"frames":481,"aspect_ratio":"3:2"}),
        ),
        (
            VideoProvider::Kling,
            "https://relay.example/team/kling/v1/videos/",
            "https://relay.example/team/kling/v1/videos/text2video",
            "https://relay.example/team/kling/v1/videos/text2video/abc-123",
            json!({"code":0,"data":{"task_id":"abc-123"}}),
            json!({"code":0,"data":{"task_status":"succeed","task_result":{"videos":[{"url":VIDEO}]}}}),
            json!({"model_name":"new-model","prompt":PROMPT,"duration":"20","aspect_ratio":"3:2"}),
        ),
        (
            VideoProvider::Wan,
            "https://relay.example/team/wan/api/v1",
            "https://relay.example/team/wan/api/v1/services/aigc/video-generation/video-synthesis",
            "https://relay.example/team/wan/api/v1/tasks/abc-123",
            json!({"output":{"task_id":"abc-123"}}),
            json!({"output":{"task_status":"SUCCEEDED","video_url":VIDEO}}),
            json!({"model":"new-model","input":{"prompt":PROMPT},"parameters":{"duration":20,"ratio":"3:2"}}),
        ),
    ];
    for (provider, base, submit_url, query_url, submit_reply, query_reply, expected_body) in cases {
        let http = SequencedHttpClient::new(
            [submit_reply, query_reply].map(|reply| MockHttpResponse::success(reply.to_string())),
        );
        let client = VideoClient::connect(http.clone())
            .with_endpoint(
                provider,
                base,
                Some("new-model"),
                VideoCredentials::Bearer("relay-secret".into()),
            )
            .expect("valid relay configuration");

        let mut input = request(None);
        input.duration_seconds = Some(20);
        input.aspect_ratio = Some("3:2".into());
        let task = client
            .submit(provider, input)
            .await
            .expect("submitted via relay");
        assert_eq!(
            client.status(&task).await.expect("queried via relay"),
            VideoStatus::Succeeded {
                video_urls: vec![VIDEO.into()]
            }
        );

        let calls = http.requests();
        let submit = calls.first().expect("submit call");
        let query = calls.get(1).expect("query call");
        for call in [submit, query] {
            let auth = &call.headers[http::header::AUTHORIZATION];
            assert_eq!(auth, "Bearer relay-secret");
            assert!(auth.is_sensitive());
        }
        assert_eq!(submit.uri, submit_url);
        assert_eq!(query.uri, query_url);
        assert_eq!(
            serde_json::from_slice::<Value>(&submit.body).expect("request JSON"),
            expected_body
        );
        if provider == VideoProvider::Jimeng {
            assert_eq!(
                serde_json::from_slice::<Value>(&query.body).expect("query JSON"),
                json!({"req_key":"new-model","task_id":"abc-123"})
            );
        }
    }
}

#[test]
fn invalid_endpoint_settings_fail_before_sending() {
    let http = SequencedHttpClient::default();
    let client = VideoClient::connect(http.clone());
    for url in [
        "ftp://relay.example",
        "https://user:secret@relay.example",
        "https://relay.example?key=secret",
        "https://relay.example#fragment",
    ] {
        assert!(matches!(
            client.clone().with_endpoint(
                VideoProvider::Kling,
                url,
                None,
                VideoCredentials::Bearer("secret".into())
            ),
            Err(VideoError::Invalid(_))
        ));
    }
    assert!(matches!(
        client.clone().with_endpoint(
            VideoProvider::Wan,
            "https://relay.example",
            None,
            VideoCredentials::access_key("access", "secret")
        ),
        Err(VideoError::Invalid(_))
    ));
    assert!(matches!(
        client.with_endpoint(
            VideoProvider::Jimeng,
            "https://relay.example",
            Some(" "),
            VideoCredentials::Bearer("secret".into())
        ),
        Err(VideoError::Invalid(_))
    ));
    assert!(http.requests().is_empty());
}

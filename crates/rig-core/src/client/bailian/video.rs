use serde_json::{Map, Value, json};

use crate::{
    ProviderError,
    http_client::Request,
    video_generation::{
        VideoError, VideoProvider, VideoRequest, VideoStatus,
        providers::{Config, get, post, videos},
    },
    wire::Body,
};

pub(crate) fn submit(config: &Config, request: VideoRequest) -> Result<Request<Body>, VideoError> {
    let path = config.route("services/aigc/video-generation/video-synthesis");
    let builder = config
        .with_bearer(Request::post(path))?
        .header("X-DashScope-Async", "enable");
    post(builder, &payload(&config.model_id, request)?)
}

pub(crate) fn query(config: &Config, id: &str) -> Result<Request<Body>, VideoError> {
    let path = config.route(&format!("tasks/{id}"));
    get(config.with_bearer(Request::get(path))?)
}

pub(crate) fn output(reply: &Value) -> Result<&Value, VideoError> {
    if reply.get("code").is_some_and(|code| !code.is_null()) {
        return Err(ProviderError::from_provider_body(reply.to_string()).into());
    }
    reply
        .get("output")
        .filter(|data| data.is_object())
        .ok_or(VideoError::Unexpected("missing task data"))
}

pub(crate) fn status(reply: &Value) -> Result<VideoStatus, VideoError> {
    let output = output(reply)?;
    let status = output
        .get("task_status")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match status {
        "PENDING" => Ok(VideoStatus::Queued),
        "RUNNING" => Ok(VideoStatus::Running),
        "SUCCEEDED" => videos(output.get("video_url").and_then(Value::as_str).into_iter()),
        "FAILED" | "CANCELED" | "UNKNOWN" => Ok(VideoStatus::Failed {
            code: output
                .get("code")
                .and_then(Value::as_str)
                .unwrap_or(status)
                .into(),
            message: output
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned),
        }),
        _ => Err(VideoError::Unexpected("unrecognized task status")),
    }
}

fn payload(model_id: &str, request: VideoRequest) -> Result<Value, VideoError> {
    let is_default = model_id == VideoProvider::Wan.default_model_id();
    let mut input = Map::from_iter([("prompt".into(), json!(request.prompt))]);
    if let Some(image) = request.first_frame_url {
        input.insert(
            "media".into(),
            json!([{"type": "first_frame", "url": image}]),
        );
    }
    let mut parameters = Map::new();
    if let Some(seconds) = request.duration_seconds {
        if is_default && !(2..=30).contains(&seconds) {
            return Err(VideoError::Invalid("Wan duration must be 2 to 30 seconds"));
        }
        parameters.insert("duration".into(), json!(seconds));
    }
    if let Some(ratio) = request.aspect_ratio {
        if is_default
            && !matches!(
                ratio.as_str(),
                "21:9" | "16:9" | "4:3" | "1:1" | "3:4" | "9:16" | "adaptive"
            )
        {
            return Err(VideoError::Invalid("unsupported Wan aspect ratio"));
        }
        parameters.insert("ratio".into(), json!(ratio));
    }
    let mut body = Map::from_iter([
        ("model".into(), json!(model_id)),
        ("input".into(), input.into()),
    ]);
    if !parameters.is_empty() {
        body.insert("parameters".into(), Value::Object(parameters));
    }
    Ok(Value::Object(body))
}

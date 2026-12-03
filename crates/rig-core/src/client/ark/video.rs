use serde_json::{Map, Value, json};

use crate::{
    ProviderError,
    http_client::Request,
    providers::ark::SEEDANCE_2_5,
    video_generation::{
        VideoError, VideoRequest, VideoStatus,
        providers::{Config, get, post, videos},
    },
    wire::Body,
};

const TASKS_PATH: &str = "contents/generations/tasks";

pub(crate) fn submit(config: &Config, request: VideoRequest) -> Result<Request<Body>, VideoError> {
    let mut content = vec![json!({"type": "text", "text": request.prompt})];
    let mut ratio = request.aspect_ratio;
    if let Some(image) = request.first_frame_url {
        content.push(json!({
            "type": "image_url", "role": "first_frame", "image_url": {"url": image}
        }));
        if config.model_id == SEEDANCE_2_5 {
            if ratio.as_deref().is_some_and(|ratio| ratio != "adaptive") {
                return Err(VideoError::Invalid(
                    "Seedance 2.5 first-frame video requires an adaptive ratio",
                ));
            }
            ratio.get_or_insert_with(|| "adaptive".into());
        }
    }
    let mut body = Map::from_iter([
        ("model".into(), json!(config.model_id)),
        ("content".into(), json!(content)),
    ]);
    if let Some(duration) = request.duration_seconds {
        body.insert("duration".into(), json!(duration));
    }
    if let Some(ratio) = ratio {
        body.insert("ratio".into(), json!(ratio));
    }

    let builder = config.with_bearer(Request::post(config.route(TASKS_PATH)))?;
    post(builder, &Value::Object(body))
}

pub(crate) fn query(config: &Config, id: &str) -> Result<Request<Body>, VideoError> {
    let path = config.route(&format!("{TASKS_PATH}/{id}"));
    get(config.with_bearer(Request::get(path))?)
}

pub(crate) fn output(reply: &Value) -> Result<&Value, VideoError> {
    if reply.get("error").is_some_and(|error| !error.is_null()) {
        return Err(ProviderError::from_provider_body(reply.to_string()).into());
    }
    Ok(reply)
}

pub(crate) fn status(reply: &Value) -> Result<VideoStatus, VideoError> {
    let status = reply
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match status {
        "queued" => Ok(VideoStatus::Queued),
        "running" => Ok(VideoStatus::Running),
        "succeeded" => videos(
            reply
                .pointer("/content/video_url")
                .and_then(Value::as_str)
                .into_iter(),
        ),
        "failed" | "expired" | "cancelled" | "canceled" => Ok(VideoStatus::Failed {
            code: reply
                .pointer("/error/code")
                .and_then(Value::as_str)
                .unwrap_or(status)
                .into(),
            message: reply
                .pointer("/error/message")
                .and_then(Value::as_str)
                .map(str::to_owned),
        }),
        _ => {
            output(reply)?;
            Err(VideoError::Unexpected("unrecognized task status"))
        }
    }
}

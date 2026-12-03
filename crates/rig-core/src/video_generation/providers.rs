use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use chrono::{DateTime, Utc};
use hmac::{Hmac, KeyInit, Mac};
use http::header;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::{
    ProviderError,
    client::{ark, bailian},
    http_client::Request,
    wire::Body,
};

use super::{
    VideoCredentials, VideoError, VideoProvider, VideoRequest, VideoStatus, VideoTask,
    authorization, bearer,
};

pub(super) const JIMENG_BASE: &str = "https://visual.volcengineapi.com/";
pub(super) const KLING_BASE: &str = "https://api-beijing.klingai.com/v1/videos";

pub(crate) struct Config {
    base_url: String,
    pub(crate) model_id: String,
    credentials: VideoCredentials,
}

impl Config {
    pub(super) fn new(model_id: &str, base_url: String, credentials: VideoCredentials) -> Self {
        Self {
            base_url,
            model_id: model_id.into(),
            credentials,
        }
    }

    pub(crate) fn route(&self, path: &str) -> String {
        format!("{}/{path}", self.base_url.trim_end_matches('/'))
    }

    pub(crate) fn with_bearer(
        &self,
        builder: http::request::Builder,
    ) -> Result<http::request::Builder, VideoError> {
        match &self.credentials {
            VideoCredentials::Bearer(token) => bearer(builder, token),
            VideoCredentials::AccessKey { .. } => Err(VideoError::Invalid(
                "video endpoint requires Bearer credentials",
            )),
        }
    }

    fn with_kling_auth(
        &self,
        builder: http::request::Builder,
    ) -> Result<http::request::Builder, VideoError> {
        match &self.credentials {
            VideoCredentials::AccessKey {
                access_key,
                secret_key,
            } => bearer(
                builder,
                &kling_token(access_key, secret_key, utc_now()?.timestamp())?,
            ),
            VideoCredentials::Bearer(token) => bearer(builder, token),
        }
    }

    fn send_jimeng(&self, action: &str, body: &Value) -> Result<Request<Body>, VideoError> {
        let mut url = Url::parse(&self.base_url).map_err(ProviderError::from)?;
        url.set_query(Some(&format!("Action={action}&Version=2022-08-31")));
        match &self.credentials {
            VideoCredentials::AccessKey {
                access_key,
                secret_key,
            } => jimeng_request(&url, access_key, secret_key, body, utc_now()?),
            VideoCredentials::Bearer(token) => {
                post(bearer(Request::post(url.as_str()), token)?, body)
            }
        }
    }
}

pub(super) enum Endpoint<'a> {
    Ark(&'a Config),
    Jimeng(&'a Config),
    Kling(&'a Config),
    Wan(&'a Config),
}

impl Endpoint<'_> {
    pub(super) fn submit(&self, request: VideoRequest) -> Result<Request<Body>, VideoError> {
        match self {
            Self::Ark(config) => ark::video::submit(config, request),
            Self::Jimeng(config) => config.send_jimeng(
                "CVSync2AsyncSubmitTask",
                &jimeng_payload(&config.model_id, request)?,
            ),
            Self::Kling(config) => {
                let path = config.route(kling_route(request.first_frame_url.is_some()));
                post(
                    config.with_kling_auth(Request::post(path))?,
                    &kling_payload(&config.model_id, request)?,
                )
            }
            Self::Wan(config) => bailian::video::submit(config, request),
        }
    }

    pub(super) fn query(&self, task: &VideoTask) -> Result<Request<Body>, VideoError> {
        let builder = match self {
            Self::Ark(config) => return ark::video::query(config, &task.id),
            Self::Wan(config) => return bailian::video::query(config, &task.id),
            Self::Jimeng(config) => {
                return config.send_jimeng(
                    "CVSync2AsyncGetResult",
                    &json!({"req_key": config.model_id, "task_id": task.id}),
                );
            }
            Self::Kling(config) => {
                let route = kling_route(task.image_to_video);
                let path = config.route(&format!("{route}/{}", task.id));
                config.with_kling_auth(Request::get(path))?
            }
        };
        get(builder)
    }

    pub(super) fn task_id(&self, reply: &Value) -> Result<String, VideoError> {
        let (output, field) = match self {
            Self::Ark(_) => (ark::video::output(reply)?, "id"),
            Self::Wan(_) => (bailian::video::output(reply)?, "task_id"),
            Self::Jimeng(_) | Self::Kling(_) => (self.output(reply)?, "task_id"),
        };
        output
            .get(field)
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .ok_or(VideoError::Unexpected("missing task ID"))
    }

    fn output<'a>(&self, reply: &'a Value) -> Result<&'a Value, VideoError> {
        let code = reply.get("code").filter(|value| !value.is_null());
        let container = match self {
            Self::Jimeng(_) if code.and_then(Value::as_i64) == Some(10000) => "data",
            Self::Kling(_) if code.and_then(Value::as_i64) == Some(0) => "data",
            _ => {
                if code.is_none() {
                    return Err(VideoError::Unexpected("missing response code"));
                }
                return Err(ProviderError::from_provider_body(reply.to_string()).into());
            }
        };
        reply
            .get(container)
            .filter(|data| data.is_object())
            .ok_or(VideoError::Unexpected("missing task data"))
    }

    pub(super) fn status(&self, reply: &Value) -> Result<VideoStatus, VideoError> {
        let output = match self {
            Self::Ark(_) => return ark::video::status(reply),
            Self::Wan(_) => return bailian::video::status(reply),
            Self::Jimeng(_) | Self::Kling(_) => self.output(reply)?,
        };
        let status_field = match self {
            Self::Jimeng(_) => "status",
            _ => "task_status",
        };
        let status = output
            .get(status_field)
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(match (self, status) {
            (Self::Jimeng(_), "in_queue") | (Self::Kling(_), "submitted") => VideoStatus::Queued,
            (Self::Jimeng(_), "generating" | "processing") | (Self::Kling(_), "processing") => {
                VideoStatus::Running
            }
            (Self::Jimeng(_), "done") => {
                videos(output.get("video_url").and_then(Value::as_str).into_iter())?
            }
            (Self::Kling(_), "succeed") => {
                let urls = output
                    .pointer("/task_result/videos")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|video| video.get("url").and_then(Value::as_str));
                videos(urls)?
            }
            (Self::Jimeng(_), "expired" | "not_found") | (Self::Kling(_), "failed") => {
                VideoStatus::Failed {
                    code: output
                        .get("code")
                        .and_then(Value::as_str)
                        .unwrap_or(status)
                        .into(),
                    message: output
                        .get("task_status_msg")
                        .and_then(Value::as_str)
                        .or_else(|| output.get("message").and_then(Value::as_str))
                        .map(str::to_owned),
                }
            }
            _ => return Err(VideoError::Unexpected("unrecognized task status")),
        })
    }
}

pub(crate) fn videos<'a>(urls: impl Iterator<Item = &'a str>) -> Result<VideoStatus, VideoError> {
    let video_urls: Vec<_> = urls
        .filter(|url| !url.trim().is_empty())
        .map(str::to_owned)
        .collect();
    if video_urls.is_empty() {
        return Err(VideoError::Unexpected("completed task has no video URL"));
    }
    Ok(VideoStatus::Succeeded { video_urls })
}

fn jimeng_payload(model_id: &str, request: VideoRequest) -> Result<Value, VideoError> {
    let is_default = model_id == VideoProvider::Jimeng.default_model_id();
    let mut body = Map::from_iter([
        ("req_key".into(), json!(model_id)),
        ("prompt".into(), json!(request.prompt)),
    ]);
    if let Some(seconds) = request.duration_seconds {
        if is_default && !matches!(seconds, 5 | 10) {
            return Err(VideoError::Invalid(
                "Jimeng duration must be 5 or 10 seconds",
            ));
        }
        body.insert("frames".into(), json!(24 * u16::from(seconds) + 1));
    }
    if let Some(ratio) = request.aspect_ratio {
        if is_default && request.first_frame_url.is_some() {
            return Err(VideoError::Invalid(
                "Jimeng derives the aspect ratio from the first frame",
            ));
        }
        if is_default
            && !matches!(
                ratio.as_str(),
                "16:9" | "4:3" | "1:1" | "3:4" | "9:16" | "21:9"
            )
        {
            return Err(VideoError::Invalid("unsupported Jimeng aspect ratio"));
        }
        body.insert("aspect_ratio".into(), json!(ratio));
    }
    if let Some(image) = request.first_frame_url {
        body.insert("image_urls".into(), json!([image]));
    }
    Ok(Value::Object(body))
}

fn kling_payload(model_id: &str, request: VideoRequest) -> Result<Value, VideoError> {
    let is_default = model_id == VideoProvider::Kling.default_model_id();
    let mut body = Map::from_iter([
        ("model_name".into(), json!(model_id)),
        ("prompt".into(), json!(request.prompt)),
    ]);
    if let Some(seconds) = request.duration_seconds {
        if is_default && !(3..=15).contains(&seconds) {
            return Err(VideoError::Invalid(
                "Kling duration must be 3 to 15 seconds",
            ));
        }
        body.insert("duration".into(), json!(seconds.to_string()));
    }
    if let Some(ratio) = request.aspect_ratio {
        if is_default && request.first_frame_url.is_some() {
            return Err(VideoError::Invalid(
                "Kling derives the aspect ratio from the first frame",
            ));
        }
        if is_default && !matches!(ratio.as_str(), "16:9" | "9:16" | "1:1") {
            return Err(VideoError::Invalid("unsupported Kling aspect ratio"));
        }
        body.insert("aspect_ratio".into(), json!(ratio));
    }
    if let Some(image) = request.first_frame_url {
        body.insert("image".into(), json!(image));
    }
    Ok(Value::Object(body))
}

pub(crate) fn get(builder: http::request::Builder) -> Result<Request<Body>, VideoError> {
    Ok(builder
        .body(Body::empty())
        .map_err(|error| ProviderError::from_transport_error(error.into()))?)
}

pub(crate) fn post(
    builder: http::request::Builder,
    body: &Value,
) -> Result<Request<Body>, VideoError> {
    Ok(builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::Bytes(serde_json::to_vec(body)?))
        .map_err(|error| ProviderError::from_transport_error(error.into()))?)
}

fn kling_route(image_to_video: bool) -> &'static str {
    if image_to_video {
        "image2video"
    } else {
        "text2video"
    }
}

fn utc_now() -> Result<DateTime<Utc>, VideoError> {
    let seconds = i64::try_from(crate::now_ms() / 1000)
        .map_err(|_| VideoError::Invalid("invalid system clock"))?;
    DateTime::from_timestamp(seconds, 0).ok_or(VideoError::Invalid("invalid system clock"))
}

fn kling_token(access_key: &str, secret_key: &str, now: i64) -> Result<String, VideoError> {
    validate_key_pair(access_key, secret_key)?;
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    let claims = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&json!({
        "exp": now + 1800,
        "iss": access_key,
        "nbf": now - 5
    }))?);
    let input = format!("{header}.{claims}");
    let signature = URL_SAFE_NO_PAD.encode(hmac(secret_key.as_bytes(), &input)?);
    Ok(format!("{input}.{signature}"))
}

fn jimeng_request(
    url: &Url,
    access_key: &str,
    secret_key: &str,
    body: &Value,
    now: DateTime<Utc>,
) -> Result<Request<Body>, VideoError> {
    validate_key_pair(access_key, secret_key)?;
    let body = serde_json::to_vec(body)?;
    let query = url.query().unwrap_or_default();
    let path = url.path();
    let host = url.authority();
    let date = now.format("%Y%m%d").to_string();
    let timestamp = now.format("%Y%m%dT%H%M%SZ").to_string();
    let hash = hex(&Sha256::digest(&body));
    let signed_headers = "content-type;host;x-content-sha256;x-date";
    let canonical = format!(
        "POST\n{path}\n{query}\ncontent-type:application/json\nhost:{host}\nx-content-sha256:{hash}\nx-date:{timestamp}\n\n{signed_headers}\n{hash}"
    );
    let scope = format!("{date}/cn-north-1/cv/request");
    let canonical_hash = hex(&Sha256::digest(canonical));
    let to_sign = format!("HMAC-SHA256\n{timestamp}\n{scope}\n{canonical_hash}");
    let date_key = hmac(secret_key.as_bytes(), &date)?;
    let region_key = hmac(&date_key, "cn-north-1")?;
    let service_key = hmac(&region_key, "cv")?;
    let signing_key = hmac(&service_key, "request")?;
    let signature = hex(&hmac(&signing_key, &to_sign)?);
    let builder = Request::post(url.as_str())
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::HOST, host)
        .header("x-content-sha256", hash)
        .header("x-date", timestamp);
    let builder = authorization(
        builder,
        &format!(
            "HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        ),
    )?;
    Ok(builder
        .body(Body::Bytes(body))
        .map_err(|error| ProviderError::from_transport_error(error.into()))?)
}

fn validate_key_pair(access_key: &str, secret_key: &str) -> Result<(), VideoError> {
    if access_key.trim().is_empty() || secret_key.trim().is_empty() {
        return Err(VideoError::Invalid(
            "empty video provider access or secret key",
        ));
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn hmac(key: &[u8], input: &str) -> Result<sha2::digest::Output<Sha256>, VideoError> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key)
        .map_err(|_| VideoError::Invalid("invalid video provider signing key"))?;
    mac.update(input.as_bytes());
    Ok(mac.finalize().into_bytes())
}

#[cfg(test)]
mod tests;

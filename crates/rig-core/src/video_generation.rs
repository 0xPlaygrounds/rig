//! Submit and query hosted video jobs from Ark, Jimeng, Kling, and Model Studio.
//!
//! ```no_run
//! use rig_core::video_generation::{VideoClient, VideoProvider, VideoRequest};
//!
//! async fn submit(client: &VideoClient) -> Result<(), Box<dyn std::error::Error>> {
//!     let task = client.submit(VideoProvider::Kling, VideoRequest {
//!         prompt: "A red kite rises over a lake".into(),
//!         first_frame_url: None,
//!         duration_seconds: Some(5),
//!         aspect_ratio: None,
//!     }).await?;
//!     println!("{}", task.id);
//!     Ok(())
//! }
//! ```

use std::sync::Arc;

use http::HeaderValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::{
    ProviderError,
    driver::http_transport::send_buffered,
    http_client::{DynHttpClient, HttpClientExt, Request},
    providers::internal::credential_header,
    wire::Body,
};

pub(crate) mod providers;
mod tools;

pub use tools::{CheckVideo, GenerateVideo, GenerateVideoArgs};

/// A supported video generation provider.
#[derive(Clone, Copy, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoProvider {
    /// Volcengine Ark Seedance video API.
    Ark,
    /// Volcengine Jimeng CV API.
    Jimeng,
    /// Kuaishou Kling Video API.
    Kling,
    /// Alibaba Cloud Model Studio Wan video API.
    #[serde(alias = "bailian")]
    Wan,
}

impl VideoProvider {
    /// The model ID used when an endpoint is configured without an override.
    pub fn default_model_id(self) -> &'static str {
        match self {
            Self::Ark => crate::providers::ark::SEEDANCE_2_5,
            Self::Jimeng => "jimeng_ti2v_v30_pro",
            Self::Kling => "kling-v3",
            Self::Wan => crate::providers::bailian::WAN_3_0,
        }
    }

    /// The official base URL. Wan's official URL uses a workspace ID.
    pub fn default_base_url(self) -> Option<&'static str> {
        match self {
            Self::Ark => Some(crate::providers::ark::OPENAI_BASE_URL),
            Self::Jimeng => Some(providers::JIMENG_BASE),
            Self::Kling => Some(providers::KLING_BASE),
            Self::Wan => None,
        }
    }
}

/// Credentials for an official video API or a compatible relay.
pub enum VideoCredentials {
    /// Use Volcengine request signing or a Kling JWT, according to the provider.
    AccessKey {
        /// Provider-issued access key.
        access_key: String,
        /// Secret used to sign each request or JWT.
        secret_key: String,
    },
    /// Send this key or token as `Authorization: Bearer …`.
    Bearer(String),
}

impl VideoCredentials {
    /// Create an access key and secret pair.
    pub fn access_key(access_key: impl Into<String>, secret_key: impl Into<String>) -> Self {
        Self::AccessKey {
            access_key: access_key.into(),
            secret_key: secret_key.into(),
        }
    }
}

/// A text-to-video or first-frame-to-video request.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
pub struct VideoRequest {
    /// Description of the scene and motion.
    pub prompt: String,
    /// Public HTTP(S) URL of the first frame. Omit for text-to-video.
    #[serde(default)]
    pub first_frame_url: Option<String>,
    /// Desired duration. Omit to use the provider's default.
    #[serde(default)]
    pub duration_seconds: Option<u8>,
    /// Desired aspect ratio such as `9:16`. Omit to use the provider's default.
    #[serde(default)]
    pub aspect_ratio: Option<String>,
}

/// A resumable task handle. Save the whole handle to query a job later.
#[derive(Clone, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
pub struct VideoTask {
    /// Provider that accepted the job.
    pub provider: VideoProvider,
    /// Provider-issued task ID.
    pub id: String,
    /// Whether the job used a first frame. Kling uses a separate query path.
    pub image_to_video: bool,
}

/// The provider's latest view of a video task.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VideoStatus {
    /// The task has been accepted and is waiting to run.
    Queued,
    /// The task is running.
    Running,
    /// The task completed and produced one or more videos.
    Succeeded {
        /// Provider-hosted video URLs, which may expire.
        video_urls: Vec<String>,
    },
    /// The task ended without producing a usable result.
    Failed {
        /// Status or error code from the provider.
        code: String,
        /// Provider message when available.
        message: Option<String>,
    },
}

/// An error submitting or querying a video task.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VideoError {
    /// The selected provider has no credentials configured.
    #[error("video provider {0:?} is not configured")]
    Unconfigured(VideoProvider),
    /// A request field or provider setting is invalid.
    #[error("{0}")]
    Invalid(&'static str),
    /// The transport failed or the provider rejected the request.
    #[error(transparent)]
    Provider(#[from] ProviderError),
    /// The request or response could not be encoded or decoded as JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// The provider omitted a field or returned an unrecognized status.
    #[error("unexpected video provider response: {0}")]
    Unexpected(&'static str),
}

/// Credentials and transport for submitting and resuming hosted video jobs.
#[derive(Clone)]
pub struct VideoClient {
    http: DynHttpClient,
    ark: Option<Arc<providers::Config>>,
    jimeng: Option<Arc<providers::Config>>,
    kling: Option<Arc<providers::Config>>,
    wan: Option<Arc<providers::Config>>,
}

impl VideoClient {
    /// Use Rig's shared reqwest transport.
    #[cfg(feature = "reqwest")]
    pub fn new() -> Self {
        Self::connect(rig_reqwest::shared())
    }

    /// Use a custom Rig HTTP transport.
    pub fn connect(http: impl HttpClientExt + 'static) -> Self {
        Self {
            http: DynHttpClient::new(http),
            ark: None,
            jimeng: None,
            kling: None,
            wan: None,
        }
    }

    /// Configure Jimeng Video 3.0 Pro with Volcengine CV credentials.
    pub fn with_jimeng(self, access_key: impl Into<String>, secret_key: impl Into<String>) -> Self {
        self.set_endpoint(
            VideoProvider::Jimeng,
            providers::Config::new(
                VideoProvider::Jimeng.default_model_id(),
                providers::JIMENG_BASE.into(),
                VideoCredentials::access_key(access_key, secret_key),
            ),
        )
    }

    /// Configure Kling 3.0 with Kling AI API credentials.
    pub fn with_kling(self, access_key: impl Into<String>, secret_key: impl Into<String>) -> Self {
        self.set_endpoint(
            VideoProvider::Kling,
            providers::Config::new(
                VideoProvider::Kling.default_model_id(),
                providers::KLING_BASE.into(),
                VideoCredentials::access_key(access_key, secret_key),
            ),
        )
    }

    /// Configure Wan 3.0 with a Beijing Model Studio workspace ID and API key.
    pub fn with_wan(
        self,
        workspace_id: &str,
        api_key: impl Into<String>,
    ) -> Result<Self, VideoError> {
        self.with_endpoint(
            VideoProvider::Wan,
            &Self::wan_base_url(workspace_id)?,
            None,
            VideoCredentials::Bearer(api_key.into()),
        )
    }

    /// Construct the official Beijing Model Studio base URL for a workspace.
    pub fn wan_base_url(workspace_id: &str) -> Result<String, VideoError> {
        let root = crate::client::bailian::workspace_root(workspace_id)?;
        Ok(format!("{root}/api/v1"))
    }

    /// Configure the model ID, base URL, and credentials for a provider protocol.
    ///
    /// Ark appends `/contents/generations/tasks`. Jimeng uses the URL's path directly and adds its action query. Kling
    /// appends `/text2video` or `/image2video` to the base path. Wan appends
    /// its video synthesis and task routes. A relay needs to serve those
    /// routes and respond using the selected provider's protocol.
    pub fn with_endpoint(
        self,
        provider: VideoProvider,
        base_url: &str,
        model_id: Option<&str>,
        credentials: VideoCredentials,
    ) -> Result<Self, VideoError> {
        let url = Url::parse(base_url)
            .ok()
            .filter(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.has_host()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.query().is_none()
                    && url.fragment().is_none()
            })
            .ok_or(VideoError::Invalid(
                "video base URL must be HTTP(S) without embedded credentials, query, or fragment",
            ))?;
        let model_id = model_id
            .unwrap_or_else(|| provider.default_model_id())
            .trim();
        if model_id.is_empty() {
            return Err(VideoError::Invalid("video model ID must not be empty"));
        }
        if matches!(provider, VideoProvider::Ark | VideoProvider::Wan)
            && matches!(&credentials, VideoCredentials::AccessKey { .. })
        {
            return Err(VideoError::Invalid(
                "Ark and Wan require Bearer credentials",
            ));
        }
        Ok(self.set_endpoint(
            provider,
            providers::Config::new(model_id, url.into(), credentials),
        ))
    }

    fn set_endpoint(mut self, provider: VideoProvider, config: providers::Config) -> Self {
        let slot = match provider {
            VideoProvider::Ark => &mut self.ark,
            VideoProvider::Jimeng => &mut self.jimeng,
            VideoProvider::Kling => &mut self.kling,
            VideoProvider::Wan => &mut self.wan,
        };
        *slot = Some(Arc::new(config));
        self
    }

    /// Submit one job. Successful submission does not wait for the video.
    pub async fn submit(
        &self,
        provider: VideoProvider,
        request: VideoRequest,
    ) -> Result<VideoTask, VideoError> {
        request.validate()?;
        let endpoint = self.endpoint(provider)?;
        let image_to_video = request.first_frame_url.is_some();
        let reply = self.send(endpoint.submit(request)?).await?;
        Ok(VideoTask {
            provider,
            id: endpoint.task_id(&reply)?,
            image_to_video,
        })
    }

    /// Query a task once using the endpoint and account that submitted it.
    /// Jimeng also uses the configured model ID when querying.
    pub async fn status(&self, task: &VideoTask) -> Result<VideoStatus, VideoError> {
        if task.id.is_empty()
            || !task
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(VideoError::Invalid("invalid video task ID"));
        }
        let endpoint = self.endpoint(task.provider)?;
        endpoint.status(&self.send(endpoint.query(task)?).await?)
    }

    /// Build the tool that submits video generation tasks.
    pub fn generate_tool(&self) -> GenerateVideo {
        GenerateVideo(self.clone())
    }

    /// Build the tool that checks a video task and returns its result.
    pub fn status_tool(&self) -> CheckVideo {
        CheckVideo(self.clone())
    }

    fn endpoint(&self, provider: VideoProvider) -> Result<providers::Endpoint<'_>, VideoError> {
        use providers::Endpoint;
        let endpoint = match provider {
            VideoProvider::Ark => self.ark.as_deref().map(Endpoint::Ark),
            VideoProvider::Jimeng => self.jimeng.as_deref().map(Endpoint::Jimeng),
            VideoProvider::Kling => self.kling.as_deref().map(Endpoint::Kling),
            VideoProvider::Wan => self.wan.as_deref().map(Endpoint::Wan),
        };
        endpoint.ok_or(VideoError::Unconfigured(provider))
    }

    async fn send(&self, request: Request<Body>) -> Result<Value, VideoError> {
        let response = send_buffered(&self.http, request, None).await?;
        Ok(serde_json::from_slice(&response.body)?)
    }
}

#[cfg(feature = "reqwest")]
impl Default for VideoClient {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoRequest {
    fn validate(&self) -> Result<(), VideoError> {
        if self.prompt.trim().is_empty() {
            return Err(VideoError::Invalid("video prompt must not be empty"));
        }
        if self.duration_seconds == Some(0) {
            return Err(VideoError::Invalid(
                "video duration must be greater than zero",
            ));
        }
        if let Some(image) = &self.first_frame_url {
            let parsed = Url::parse(image).ok();
            if !parsed.is_some_and(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
            {
                return Err(VideoError::Invalid(
                    "first_frame_url must be an HTTP(S) URL",
                ));
            }
        }
        Ok(())
    }
}

fn authorization(
    builder: http::request::Builder,
    value: &str,
) -> Result<http::request::Builder, VideoError> {
    let value = HeaderValue::from_str(value)
        .map_err(|_| VideoError::Invalid("invalid video provider credentials"))?;
    Ok(credential_header(builder, "authorization", value))
}

fn bearer(
    builder: http::request::Builder,
    token: &str,
) -> Result<http::request::Builder, VideoError> {
    if token.trim().is_empty() {
        return Err(VideoError::Invalid("empty video provider API key"));
    }
    authorization(builder, &format!("Bearer {token}"))
}

#[cfg(test)]
mod tests;

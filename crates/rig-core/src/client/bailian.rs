//! The Alibaba Cloud Model Studio client on a shared transport.

use crate::{
    client::{env, macros::http_client},
    driver::Model,
    providers::{anthropic, bailian, openai},
    video_generation::{VideoClient, VideoCredentials, VideoError, VideoProvider},
    wire::Secret,
};

pub(crate) mod video;

/// Configures the Model Studio API key and the root of each API protocol.
#[derive(Clone, Debug)]
pub struct BailianConfig {
    /// DashScope API key.
    pub api_key: Secret,
    /// OpenAI Chat Completions API root.
    pub openai_base_url: String,
    /// Anthropic Messages API root, without `/v1`.
    pub anthropic_base_url: String,
    /// Native video API root, normally the workspace URL ending in `/api/v1`.
    pub video_base_url: Option<String>,
}

impl BailianConfig {
    /// Use the official shared Beijing text endpoints with this API key.
    pub fn new(api_key: impl Into<Secret>) -> Self {
        Self {
            api_key: api_key.into(),
            openai_base_url: bailian::OPENAI_BASE_URL.into(),
            anthropic_base_url: bailian::ANTHROPIC_BASE_URL.into(),
            video_base_url: None,
        }
    }

    /// Use the workspace-specific Beijing endpoints for text and video.
    pub fn with_workspace(mut self, workspace_id: &str) -> Result<Self, VideoError> {
        let root = workspace_root(workspace_id)?;
        self.openai_base_url = format!("{root}/compatible-mode/v1");
        self.anthropic_base_url = format!("{root}/apps/anthropic");
        self.video_base_url = Some(format!("{root}/api/v1"));
        Ok(self)
    }

    /// Read `DASHSCOPE_API_KEY` and optional `DASHSCOPE_WORKSPACE_ID`.
    /// Each API root can then be overridden with `DASHSCOPE_OPENAI_BASE_URL`,
    /// `DASHSCOPE_ANTHROPIC_BASE_URL`, or `DASHSCOPE_BASE_URL` for video.
    pub fn from_env() -> Result<Self, env::EnvError> {
        let mut config = Self::new(env::required("DASHSCOPE_API_KEY")?);
        if let Some(workspace) = env::optional("DASHSCOPE_WORKSPACE_ID")? {
            config = config
                .with_workspace(&workspace)
                .map_err(|error| env::EnvError::Invalid {
                    name: "DASHSCOPE_WORKSPACE_ID",
                    detail: error.to_string(),
                })?;
        }
        config.openai_base_url =
            env::optional("DASHSCOPE_OPENAI_BASE_URL")?.unwrap_or(config.openai_base_url);
        config.anthropic_base_url =
            env::optional("DASHSCOPE_ANTHROPIC_BASE_URL")?.unwrap_or(config.anthropic_base_url);
        config.video_base_url = env::optional("DASHSCOPE_BASE_URL")?.or(config.video_base_url);
        Ok(config)
    }
}

pub(crate) fn workspace_root(workspace_id: &str) -> Result<String, VideoError> {
    if workspace_id.is_empty()
        || !workspace_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err(VideoError::Invalid("invalid DashScope workspace ID"));
    }
    Ok(format!(
        "https://{workspace_id}.cn-beijing.maas.aliyuncs.com"
    ))
}

http_client!(
    /// A Model Studio client for language models and video jobs.
    Bailian,
    BailianConfig
);

impl Bailian {
    /// Build a model using OpenAI Chat Completions.
    pub fn chat(&self, model: impl Into<String>) -> Model<openai::wire::Chat> {
        let config =
            openai::OpenAIConfig::with_key(&openai::wire::BAILIAN, self.config.api_key.clone())
                .with_base_url(&self.config.openai_base_url);
        self.model(config.chat(model))
    }

    /// Build a model using Anthropic Messages.
    pub fn messages(&self, model: impl Into<String>) -> Model<anthropic::wire::Messages> {
        let config = anthropic::AnthropicConfig::with_key(
            &anthropic::wire::BAILIAN,
            self.config.api_key.clone(),
        )
        .with_base_url(&self.config.anthropic_base_url);
        self.model(config.completion(model))
    }

    /// Configure native Wan video jobs with the selected or default model.
    /// Requires a video API root or a workspace.
    pub fn video(&self, model_id: Option<&str>) -> Result<VideoClient, VideoError> {
        let base = self
            .config
            .video_base_url
            .as_deref()
            .ok_or(VideoError::Invalid(
                "configure a DashScope workspace or a video base URL",
            ))?;
        VideoClient::connect(self.http.clone()).with_endpoint(
            VideoProvider::Wan,
            base,
            model_id,
            VideoCredentials::Bearer(self.config.api_key.expose().into()),
        )
    }
}

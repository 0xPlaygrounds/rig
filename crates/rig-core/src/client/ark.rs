//! The Volcengine Ark client on a shared transport.

use crate::{
    client::{env, macros::http_client},
    driver::Model,
    providers::{anthropic, ark, openai},
    video_generation::{VideoClient, VideoCredentials, VideoError, VideoProvider},
    wire::Secret,
};

pub mod audio;
pub(crate) mod video;

/// Configures the Ark API key and the root of each API protocol.
#[derive(Clone, Debug)]
pub struct ArkConfig {
    /// Ark API key.
    pub api_key: Secret,
    /// OpenAI Chat Completions API root.
    pub openai_base_url: String,
    /// Anthropic Messages API root, without `/v1`.
    pub anthropic_base_url: String,
    /// Native Ark video API root, normally ending in `/api/v3`.
    pub video_base_url: String,
    /// Native Ark audio API root, normally ending in `/api/v3`.
    pub audio_base_url: String,
}

impl ArkConfig {
    /// Use the official Beijing endpoints with this API key.
    pub fn new(api_key: impl Into<Secret>) -> Self {
        Self {
            api_key: api_key.into(),
            openai_base_url: ark::OPENAI_BASE_URL.into(),
            anthropic_base_url: ark::ANTHROPIC_BASE_URL.into(),
            video_base_url: ark::OPENAI_BASE_URL.into(),
            audio_base_url: ark::OPENAI_BASE_URL.into(),
        }
    }

    /// Read `ARK_API_KEY` and optional `ARK_OPENAI_BASE_URL`,
    /// `ARK_ANTHROPIC_BASE_URL`, `ARK_VIDEO_BASE_URL`, and
    /// `ARK_AUDIO_BASE_URL` overrides.
    pub fn from_env() -> Result<Self, env::EnvError> {
        let mut config = Self::new(env::required("ARK_API_KEY")?);
        config.openai_base_url =
            env::optional("ARK_OPENAI_BASE_URL")?.unwrap_or(config.openai_base_url);
        config.anthropic_base_url =
            env::optional("ARK_ANTHROPIC_BASE_URL")?.unwrap_or(config.anthropic_base_url);
        config.video_base_url =
            env::optional("ARK_VIDEO_BASE_URL")?.unwrap_or(config.video_base_url);
        config.audio_base_url =
            env::optional("ARK_AUDIO_BASE_URL")?.unwrap_or(config.audio_base_url);
        Ok(config)
    }
}

http_client!(
    /// A Volcengine Ark client for language models, audio, and video jobs.
    Ark,
    ArkConfig
);

impl Ark {
    /// Build a model using OpenAI Chat Completions.
    pub fn chat(&self, model: impl Into<String>) -> Model<openai::wire::Chat> {
        let config =
            openai::OpenAIConfig::with_key(&openai::wire::ARK, self.config.api_key.clone())
                .with_base_url(&self.config.openai_base_url);
        self.model(config.chat(model))
    }

    /// Build a model using Anthropic Messages.
    pub fn messages(&self, model: impl Into<String>) -> Model<anthropic::wire::Messages> {
        let config = anthropic::AnthropicConfig::with_key(
            &anthropic::wire::ARK,
            self.config.api_key.clone(),
        )
        .with_base_url(&self.config.anthropic_base_url);
        self.model(config.completion(model))
    }

    /// Build a native Seed Audio model. Pass `None` to use Seed Audio 1.5.
    pub fn audio(&self, model_id: Option<&str>) -> Model<audio::SeedAudio> {
        let config =
            openai::OpenAIConfig::with_key(&openai::wire::ARK, self.config.api_key.clone())
                .with_base_url(&self.config.audio_base_url);
        self.model(audio::SeedAudio::new(
            config,
            model_id.unwrap_or(ark::SEED_AUDIO_1_5),
        ))
    }

    /// Configure native Seedance video jobs with the selected model or endpoint ID.
    /// Pass `None` to use the default model.
    pub fn video(&self, model_id: Option<&str>) -> Result<VideoClient, VideoError> {
        VideoClient::connect(self.http.clone()).with_endpoint(
            VideoProvider::Ark,
            &self.config.video_base_url,
            model_id,
            VideoCredentials::Bearer(self.config.api_key.expose().into()),
        )
    }
}

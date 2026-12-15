//! The Gemini client: a [`GeminiConfig`] on a transport, and the models it
//! builds.

use crate::client::macros::http_client;
use crate::driver::Model;
use crate::error::ProviderError;
use crate::model::ModelList;

use crate::providers::gemini::audio_generation::Speech;
use crate::providers::gemini::cached_content::CachedContents;
use crate::providers::gemini::completion::GenerateContent;
use crate::providers::gemini::embedding::Embeddings;
use crate::providers::gemini::image_generation::Images;
use crate::providers::gemini::interactions_api::{InteractionResume, Interactions};
use crate::providers::gemini::transcription::Transcriptions;
use crate::providers::gemini::{GeminiConfig, Models, VerifyKey};

http_client!(
    /// Gemini: its [`GeminiConfig`] on a transport. Every model it builds
    /// sends through that transport.
    Gemini,
    GeminiConfig
);

impl Gemini {
    /// Gemini with `api_key` and the public base URL, on the shared reqwest
    /// client.
    #[cfg(feature = "reqwest")]
    #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
    pub fn new(api_key: impl Into<crate::wire::Secret>) -> Self {
        GeminiConfig::new(api_key).client()
    }

    /// Gemini from `GEMINI_API_KEY`, on the shared reqwest client.
    #[cfg(feature = "reqwest")]
    #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
    pub fn from_env() -> Result<Self, crate::client::env::EnvError> {
        Ok(GeminiConfig::from_env()?.client())
    }

    /// The `generateContent` / `streamGenerateContent` model for `model`.
    pub fn completion(&self, model: impl Into<String>) -> Model<GenerateContent> {
        self.model(GenerateContent::new(self.config.clone(), model))
    }

    /// The Interactions API model for `model`.
    pub fn interactions(&self, model: impl Into<String>) -> Model<Interactions> {
        self.model(Interactions::new(self.config.clone(), model))
    }

    /// The `batchEmbedContents` embedding model for `model`. `ndims`
    /// defaults from the model identifier.
    pub fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Model<Embeddings> {
        self.model(Embeddings::new(self.config.clone(), model, ndims))
    }

    /// The audio transcription model for `model`.
    pub fn transcription(&self, model: impl Into<String>) -> Model<Transcriptions> {
        self.model(Transcriptions {
            provider: self.config.clone(),
            model: model.into(),
        })
    }

    /// The image-generation model for `model`.
    pub fn image_generation(&self, model: impl Into<String>) -> Model<Images> {
        self.model(Images {
            provider: self.config.clone(),
            model: model.into(),
        })
    }

    /// The text-to-speech model for `model`.
    pub fn audio_generation(&self, model: impl Into<String>) -> Model<Speech> {
        self.model(Speech {
            provider: self.config.clone(),
            model: model.into(),
        })
    }

    /// Gemini's explicit context cache (`cachedContents`).
    pub fn cached_contents(&self) -> Model<CachedContents> {
        self.model(CachedContents::new(self.config.clone()))
    }

    /// The model that retrieves the interaction `interaction_id`, or resumes
    /// its stream. A unary call fetches the current resource; the caller
    /// controls repeated polling.
    pub fn interaction(&self, interaction_id: impl Into<String>) -> Model<InteractionResume> {
        self.interaction_resumed(interaction_id, None)
    }

    /// [`Self::interaction`], resuming a streamed read after the last event
    /// the consumer saw.
    pub fn interaction_resumed(
        &self,
        interaction_id: impl Into<String>,
        last_event_id: Option<&str>,
    ) -> Model<InteractionResume> {
        let wire = InteractionResume::new(self.config.clone(), interaction_id);
        self.model(match last_event_id {
            Some(last_event_id) => wire.after_event(last_event_id),
            None => wire,
        })
    }

    /// The models this API key can use, every page followed.
    pub async fn list_models(&self) -> Result<ModelList, ProviderError> {
        let provider = self.config.clone();
        self.model(Models { provider }).list().await
    }

    /// Check that the provider accepts the configured key. A 401 or 403
    /// reply is [`ProviderError::InvalidAuthentication`].
    pub async fn verify(&self) -> Result<(), ProviderError> {
        let provider = self.config.clone();
        self.model(VerifyKey { provider }).verify().await
    }
}

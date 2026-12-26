//! The OpenAI client: an [`OpenAIConfig`] on a transport, and the models it
//! builds.

use futures::TryStreamExt;

use crate::client::macros::http_client;
use crate::driver::{Model, http_transport::scrubbed};
use crate::error::ProviderError;
use crate::http_client::{HttpClientExt, ResponseBody};
use crate::model::ModelList;
use crate::providers::openai::decisions::{Decisions, post_request};
use crate::providers::openai::responses_api::wire::Responses;
use crate::providers::openai::wire::{
    Chat, Embeddings, Images, Models, OpenAIConfig, OpenAiWire, Rerank, Speech, Transcriptions,
    Verify,
};

http_client!(
    /// An OpenAI-shaped provider: its [`OpenAIConfig`] on a transport. Every
    /// model it builds sends through that transport.
    ///
    /// ```no_run
    /// use rig_core::completion::CompletionRequest;
    /// use rig_core::providers::openai::{self, OpenAIConfig};
    ///
    /// # async fn run(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
    /// let openai = OpenAIConfig::from_env()?.connect(http);
    /// let model = openai.completion(openai::GPT_5_2);
    /// let response = model.call(CompletionRequest::new("Capital of France?")).await?;
    /// # let _ = response;
    /// # Ok(())
    /// # }
    /// ```
    OpenAI,
    OpenAIConfig,
    api_key
);

impl OpenAI {
    /// The completion model for `model` on the configuration's
    /// [`completion_route`](OpenAIConfig::completion_route).
    pub fn completion(&self, model: impl Into<String>) -> Model<OpenAiWire> {
        self.model(self.config.completion(model))
    }

    /// The Responses model for `model`: `POST /responses`.
    pub fn responses(&self, model: impl Into<String>) -> Model<Responses> {
        self.model(self.config.responses(model))
    }

    /// The Chat Completions model for `model`.
    pub fn chat(&self, model: impl Into<String>) -> Model<Chat> {
        self.model(self.config.chat(model))
    }

    /// The embedding model for `model`, `ndims` wide when set.
    pub fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Model<Embeddings> {
        self.model(Embeddings::new(self.config.clone(), model, ndims))
    }

    /// The rerank model for `model`.
    pub fn rerank(&self, model: impl Into<String>) -> Model<Rerank> {
        self.model(Rerank::new(self.config.clone(), model))
    }

    /// The transcription model for `model`.
    pub fn transcription(&self, model: impl Into<String>) -> Model<Transcriptions> {
        self.model(Transcriptions::new(self.config.clone(), model))
    }

    /// The image-generation model for `model`.
    pub fn image_generation(&self, model: impl Into<String>) -> Model<Images> {
        self.model(Images::new(self.config.clone(), model))
    }

    /// The speech model for `model`.
    pub fn audio_generation(&self, model: impl Into<String>) -> Model<Speech> {
        self.model(Speech::new(self.config.clone(), model))
    }

    /// The Decisions model for `model`: `POST .../decisions`.
    pub fn decisions(&self, model: impl Into<String>) -> Model<Decisions> {
        self.model(self.config.decisions(model))
    }

    /// Send a caller-encoded Decisions document once, without following
    /// redirects, and return the reply before reading its body. Every status is
    /// a reply. Nothing is validated or retried, and the caller owns deadlines.
    /// Never log either body.
    ///
    /// # Errors
    /// [`ProviderError::Request`] when nothing was sent. Any other error, also
    /// one from the body, is a scrubbed transport failure and does not prove
    /// that the provider did nothing.
    pub async fn post_decisions_once(
        &self,
        body: impl Into<bytes::Bytes>,
    ) -> Result<http::Response<ResponseBody>, ProviderError> {
        let scrub = |error| scrubbed(ProviderError::from_transport_error(error).failure_class());
        let request = post_request(&self.config, body.into())?;
        let reply = self.http.send(request).await.map_err(scrub)?;
        Ok(reply.map(|body| ResponseBody::stream(body.map_err(scrub))))
    }

    /// The models this provider serves, every page followed.
    pub async fn list_models(&self) -> Result<ModelList, ProviderError> {
        self.model(Models::new(self.config.clone())).list().await
    }

    /// Check that the provider accepts the configured credential. A 401 or
    /// 403 reply is [`ProviderError::InvalidAuthentication`].
    pub async fn verify(&self) -> Result<(), ProviderError> {
        self.model(Verify::new(self.config.clone())).verify().await
    }
}

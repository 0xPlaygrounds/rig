//! The Cohere client: a [`CohereConfig`] on a transport, and the models it
//! builds.

use crate::client::macros::http_client;
use crate::driver::Model;

use crate::providers::cohere::{CohereConfig, Embeddings, ImageEmbeddings, NativeChat};
use crate::providers::openai::wire::Chat;

http_client!(
    /// Cohere: its [`CohereConfig`] on a transport. Every model it builds
    /// sends through that transport.
    Cohere,
    CohereConfig,
    api_key
);

impl Cohere {
    /// The chat model for `model`, on Cohere's OpenAI Compatibility API. It
    /// sends a request's documents as text in the history.
    pub fn completion(&self, model: impl Into<String>) -> Model<Chat> {
        self.model(self.config.completion(model))
    }

    /// The chat model for `model`, on Cohere's native chat API, which
    /// grounds the answer in a request's documents and cites them.
    pub fn native_completion(&self, model: impl Into<String>) -> Model<NativeChat> {
        self.model(self.config.native_completion(model))
    }

    /// The text-embedding model for `model`. `ndims` is the width it
    /// reports, defaulting to the model's known width.
    pub fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Model<Embeddings> {
        self.model(self.config.embedding(model, ndims))
    }

    /// The image-embedding model. Cohere embeds images with one fixed model,
    /// so it names none.
    pub fn image_embedding(&self) -> Model<ImageEmbeddings> {
        self.model(self.config.image_embedding())
    }
}

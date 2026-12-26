//! The Voyage AI client: a [`VoyageAiConfig`] on a transport, and the models
//! it builds.

use crate::client::macros::http_client;
use crate::driver::Model;

use crate::providers::voyageai::wire::{Embeddings, Rerank, VoyageAiConfig};

http_client!(
    /// Voyage AI: its [`VoyageAiConfig`] on a transport. Every model it
    /// builds sends through that transport.
    VoyageAi,
    VoyageAiConfig,
    api_key
);

impl VoyageAi {
    /// The embedding model for `model`. `ndims` is the width it reports,
    /// defaulting to the model's known width; see
    /// [`Embeddings::with_output_dimension`] to request another.
    pub fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Model<Embeddings> {
        self.model(self.config.embedding(model, ndims))
    }

    /// The rerank model for `model`.
    pub fn rerank(&self, model: impl Into<String>) -> Model<Rerank> {
        self.model(self.config.rerank(model))
    }
}

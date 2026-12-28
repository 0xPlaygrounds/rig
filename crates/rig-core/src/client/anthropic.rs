//! The Anthropic client: an [`AnthropicConfig`] on a transport, and the
//! models it builds.

use crate::client::macros::http_client;
use crate::driver::Model;
use crate::error::ProviderError;
use crate::model::ModelList;

use crate::providers::anthropic::{AnthropicConfig, Messages, Models, Verify};

http_client!(
    /// A Messages-format provider: its [`AnthropicConfig`] on a transport.
    /// Every model it builds sends through that transport.
    Anthropic,
    AnthropicConfig,
    api_key
);

impl Anthropic {
    /// The Messages model for `model`.
    pub fn completion(&self, model: impl Into<String>) -> Model<Messages> {
        self.model(self.config.completion(model))
    }

    /// The models this provider serves, every page followed.
    pub async fn list_models(&self) -> Result<ModelList, ProviderError> {
        let provider = self.config.clone();
        self.model(Models { provider }).list().await
    }

    /// Check that the provider accepts the configured credential. A 401 or
    /// 403 reply is [`ProviderError::InvalidAuthentication`].
    pub async fn verify(&self) -> Result<(), ProviderError> {
        let provider = self.config.clone();
        self.model(Verify { provider }).verify().await
    }
}

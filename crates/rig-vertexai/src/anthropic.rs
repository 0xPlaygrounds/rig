//! Claude on Vertex AI: Anthropic's Messages wire, sent to the `anthropic`
//! publisher's `rawPredict` endpoint (`streamRawPredict` when streamed) with
//! Google credentials. Requests and replies are the Messages API's, so the
//! Anthropic typed options, reply keys and history rules apply unchanged; the
//! model is named in the URL and `anthropic_version` travels in the body.
//!
//! ```no_run
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::anthropic::CLAUDE_SONNET_4_6;
//! use rig_vertexai::VertexAi;
//!
//! # async fn example() -> anyhow::Result<()> {
//! let claude = VertexAi::from_env()?.anthropic(CLAUDE_SONNET_4_6);
//! let reply = claude.call(CompletionRequest::new("Hello, Claude")).await?;
//! # let _ = reply;
//! # Ok(())
//! # }
//! ```

use rig_core::catalog::{Catalog, ModelFacts};
use rig_core::completion::CompletionRequest;
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::error::EncodeError;
use rig_core::operation::Completion;
use rig_core::providers::anthropic::streaming::{MessagesDecoder, MessagesDocument};
use rig_core::providers::anthropic::{ANTHROPIC, Addressing, AnthropicConfig, Messages, Prepared};
use rig_core::providers::registry::ProviderId;
use rig_core::wire::{Descriptor, Encoded, Mode, Secret, Wire, WireFrame};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

use crate::VertexAi;
use crate::client::{
    VertexAiClientError, regional_origin, validate_https_or_loopback_origin, validate_location,
    validate_resource_segment,
};

/// The `anthropic_version` Vertex AI takes in the request body.
pub const ANTHROPIC_VERSION_VERTEX: &str = "vertex-2023-10-16";

/// The `rawPredict` endpoint of one Claude model on Vertex AI.
///
/// [`messages`](Self::messages) is the Messages wire this encodes with. Its
/// provider's `base_url` is the publisher's models collection
/// (`https://{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models`),
/// its `version` the body's `anthropic_version`, and its `betas` the
/// `anthropic-beta` header. Its API key is never sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawPredict {
    /// The Messages wire, on Anthropic's own dialect.
    pub messages: Messages,
}

impl RawPredict {
    /// `model` in `project` at `location`. `global` and the `us` and `eu`
    /// multi-regions have endpoints of their own; any other location is a
    /// region (`us-east5`).
    pub fn new(project: &str, location: &str, model: impl Into<String>) -> Self {
        let origin = (validate_resource_segment("project", project).is_ok()
            && validate_location(location).is_ok())
        .then(|| regional_origin(location));
        Self::at(project, location, model.into(), origin)
    }

    /// An invalid resource has no origin and fails at encoding.
    pub(crate) fn at(project: &str, location: &str, model: String, origin: Option<String>) -> Self {
        let mut provider =
            AnthropicConfig::new(Secret::default()).with_version(ANTHROPIC_VERSION_VERTEX);
        provider.addressing = Addressing::Url;
        provider.base_url = origin.map_or_else(String::new, |origin| {
            format!(
                "{origin}/v1/projects/{project}/locations/{location}/publishers/anthropic/models"
            )
        });
        let mut messages = provider.completion(model);
        if let Some(facts) = claude_facts(&messages.model) {
            messages = messages.with_facts(facts);
        }
        Self { messages }
    }
}

/// Anthropic facts for `model`, including dated Vertex AI ids such as
/// `claude-haiku-4-5@20251001`. Keep every alias in the catalog so request
/// overrides also inherit the base model's limits and reasoning modes. What
/// Vertex AI offers and charges, its own entry says.
fn claude_facts(model: &str) -> Option<ModelFacts> {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    let anthropic = ProviderId::catalog(ANTHROPIC.name)?;
    let catalog = CATALOG.get_or_init(|| {
        let builtin = Catalog::builtin();
        let mut catalog = builtin.clone();
        for spec in builtin.iter() {
            if spec.provider.vendor() == crate::types::completion_response::PROVIDER_NAME
                && let Some((base, _)) = spec.id.split_once('@')
                && let Some(claude) = builtin.get_exact(anthropic, base)
            {
                let mut dated = claude.clone();
                dated.details.modes = spec.details.modes.clone();
                dated.pricing = spec.pricing.clone();
                catalog.insert(dated.clone());
                dated.id = spec.id.clone();
                catalog.insert(dated);
            }
        }
        catalog
    });
    Some(catalog.facts(anthropic, model))
}

impl Wire for RawPredict {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Decoder = MessagesDecoder;
    type Reassembler = MessagesDocument;

    fn describe(&self) -> Descriptor<'_> {
        self.messages.describe()
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let provider = &self.messages.provider;
        let base_url = validate_https_or_loopback_origin(&provider.base_url)
            .map_err(VertexAiClientError::encode)?;
        self.messages.encode_with(request, mode, |prepared| {
            let Prepared {
                model, body, betas, ..
            } = prepared;
            validate_resource_segment("model", &model).map_err(VertexAiClientError::encode)?;
            let method = match mode {
                Mode::Unary => "rawPredict",
                Mode::Streaming => "streamRawPredict",
            };
            let mut builder = http::Request::post(format!("{base_url}/{model}:{method}"))
                .header(http::header::CONTENT_TYPE, "application/json");
            if !betas.is_empty() {
                builder = builder.header("anthropic-beta", betas.join(","));
            }
            Ok(builder.body(body.into_body())?)
        })
    }

    fn decoder(&self) -> Self::Decoder {
        self.messages.decoder()
    }

    fn reassembler(&self) -> Self::Reassembler {
        self.messages.reassembler()
    }
}

/// Sends through the client's HTTP transport with extra headers and Google
/// credentials. A client built on a supplied prediction service holds no
/// credentials and fails every request.
impl Transport<RawPredict> for VertexAi {
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        self.send_signed_http::<RawPredict>(payload, exchange)
    }
}

#[cfg(test)]
mod tests;

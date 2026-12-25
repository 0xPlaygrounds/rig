//! The Vertex AI `GenerateContent` completion wire and model identifiers:
//! `GenerateContent` for unary calls and `StreamGenerateContent` for streamed
//! calls.
//!
//! Credentialed clients stream over Vertex AI REST
//! (`:streamGenerateContent?alt=sse`) and use REST when HTTP options
//! (`with_headers`, `with_http_client`, `with_base_url`) are configured.
//! Unconfigured unary calls and clients built around a host-supplied SDK
//! `PredictionService` (`with_prediction_service`) call the SDK service
//! directly (`generate_content` / `stream_generate_content`).
//!
//! ```no_run
//! use rig_core::Model;
//! use rig_vertexai::{VertexAi, completion::{GEMINI_3_8_FLASH, GenerateContent}};
//!
//! # async fn example() -> Result<(), rig_vertexai::client::VertexAiClientError> {
//! let model = VertexAi::from_env()?.completion(GEMINI_3_8_FLASH);
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

use super::VertexAi;
use crate::types::completion_response::PROVIDER_NAME;
pub use crate::types::completion_response::rest_chunk;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64, URL_SAFE};
use google_cloud_aiplatform_v1 as vertexai;
use rig_core::completion::CompletionRequest;
use rig_core::driver::{Exchange, Opened, Opening, Transport};
use rig_core::error::{EncodeError, ProviderError};
use rig_core::operation::Completion;
use rig_core::providers::gemini::completion as rest;
use rig_core::providers::gemini::streaming::document::GenerateContentResponse;
use rig_core::providers::gemini::streaming::{GenerateContentChunk, GenerateContentDecoder};
use rig_core::wire::{Descriptor, Mode, Reader, Wire};
use serde_json::{Map, Value};

pub use rig_core::providers::gemini::completion::GEMINI_3_8_FLASH;

/// The `GenerateContent` endpoint for one model.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateContent {
    pub model: String,
    /// The model facts the encoder reads and replies are priced by.
    pub facts: rig_core::catalog::ModelFacts,
}

impl GenerateContent {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            facts: rig_core::catalog::ModelFacts::default(),
        }
    }

    /// The same wire, encoding with `facts` and pricing its replies by
    /// them.
    pub fn with_facts(mut self, facts: rig_core::catalog::ModelFacts) -> Self {
        self.facts = facts;
        self
    }
}

impl Wire for GenerateContent {
    type Op = Completion;
    /// The SDK request. Its `model` is the model id the request addresses;
    /// the transport qualifies it with the project and location.
    type Payload = vertexai::model::GenerateContentRequest;
    /// Each reply's REST chunk, transcoded once by the transport
    /// ([`rest_chunk`]) and read by the Gemini API's decoder.
    type Frame = GenerateContentChunk;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(rig_core::providers::gemini::bare_model(&self.model))
            .facts(&self.facts)
            .replay(self)
    }

    /// The REST wire's request, read into the SDK's types: every field the
    /// shared encoder builds reaches Vertex AI. The SDK's spellings of the
    /// contents and its `model` key are part of the wire's own encoding, so
    /// `additional_params` merges over them.
    fn encode(
        &self,
        request: CompletionRequest,
        _mode: Mode,
    ) -> Result<vertexai::model::GenerateContentRequest, EncodeError> {
        let model = rig_core::providers::gemini::bare_model(&self.model);
        crate::client::validate_resource_segment("model", model)
            .map_err(|err| EncodeError::request(err.to_string()))?;
        let body = rest::request_body(&request, self, model, None, |body| {
            if let Some(contents) = body.get_mut("contents").and_then(Value::as_array_mut) {
                vertex_parts(contents);
            }
            body.insert("model".to_owned(), model.into());
        })?;
        Ok(body.deserialize()?)
    }

    fn decoder(&self) -> Reader<Self::Op, Self::Frame> {
        Reader::new(
            GenerateContentDecoder::default(),
            GenerateContentResponse::default,
        )
    }
}

/// Adapt each Gemini part to the SDK, numbering media across the request.
fn vertex_parts(contents: &mut [Value]) {
    let field = |key: &str, value| Value::Object(Map::from_iter([(key.to_owned(), value)]));
    let mut images = 0usize;
    let parts = contents
        .iter_mut()
        .filter_map(|content| content.get_mut("parts")?.as_array_mut());
    for part in parts.flatten() {
        // Google's placeholder signature uses URL-safe base64. The SDK requires standard base64.
        if let Some(Value::String(signature)) = part.get_mut("thoughtSignature")
            && signature.contains(['-', '_'])
            && let Ok(bytes) = URL_SAFE.decode(signature.as_bytes())
        {
            signature.clear();
            BASE64.encode_string(bytes, signature);
        }
        // A media-only function result needs a response referring to each blob by display name.
        let Some(Value::Object(response)) = part.get_mut("functionResponse") else {
            continue;
        };
        if response.contains_key("response") {
            continue;
        }
        let mut refs = Vec::new();
        let media = response.get_mut("parts").and_then(Value::as_array_mut);
        for media in media.into_iter().flatten() {
            let key = if media.get("inlineData").is_some() {
                "inlineData"
            } else {
                "fileData"
            };
            if let Some(Value::Object(blob)) = media.get_mut(key) {
                let name = format!("rig_tool_result_image_{images}");
                images += 1;
                blob.insert("displayName".to_owned(), name.clone().into());
                refs.push(field("$ref", name.into()));
            }
        }
        let output = match refs.len() {
            1 => refs.pop().unwrap_or_default(),
            _ => Value::Array(refs),
        };
        response.insert("response".to_owned(), field("output", output));
    }
}

impl rest::GenerateContentWire for GenerateContent {
    const ROUTE: rest::Route = rest::Route::Vertex;

    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }

    fn wire_model(&self) -> &str {
        rig_core::providers::gemini::bare_model(&self.model)
    }

    fn wire_facts(&self) -> &rig_core::catalog::ModelFacts {
        &self.facts
    }
}

/// Sends `GenerateContent` over Vertex AI REST (`:generateContent` unary and
/// `:streamGenerateContent?alt=sse` streaming) when streaming or when HTTP
/// options are configured on a credential-owning client, or via the SDK
/// `PredictionService` otherwise.
impl Transport<GenerateContent> for VertexAi {
    fn send(
        &self,
        mut request: vertexai::model::GenerateContentRequest,
        exchange: Exchange,
    ) -> Opening<GenerateContentChunk> {
        if self.credentials().is_some()
            && (matches!(exchange.mode, Mode::Streaming) || self.prefers_rest())
        {
            return self.send_generate_content_rest(request, exchange);
        }

        let mode = exchange.mode;
        request.model = format!(
            "projects/{}/locations/{}/publishers/google/models/{}",
            self.project(),
            self.location(),
            request.model,
        );
        let client = self.clone();
        Opening::new(async move {
            let service = client.inner().await.map_err(ProviderError::request)?;
            match mode {
                Mode::Unary => match service
                    .generate_content()
                    .with_request(request)
                    .send()
                    .await
                {
                    Ok(response) => {
                        let chunk = rest_chunk(&response)?;
                        let document = Value::Object(chunk.0.clone());
                        Ok(Opened::once(Ok(chunk)).with_document(document))
                    }
                    Err(error) => Ok(Opened::failed(rpc_error(&error))),
                },
                Mode::Streaming => match service
                    .stream_generate_content()
                    .with_request(request)
                    .send()
                    .await
                {
                    Ok(stream) => Ok(Opened::new(futures::stream::try_unfold(
                        stream,
                        |mut chunks| async move {
                            let Some(response) = chunks.next().await else {
                                return Ok(None);
                            };
                            let response = response.map_err(|error| rpc_error(&error))?;
                            Ok(Some((rest_chunk(&response)?, chunks)))
                        },
                    ))),
                    Err(error) => Ok(Opened::failed(rpc_error(&error))),
                },
            }
        })
    }
}

/// Preserves SDK error display text, HTTP status, RPC code, and retry hints.
/// Transport errors also use the provider-body representation.
fn rpc_error(error: &google_cloud_aiplatform_v1::Error) -> ProviderError {
    let status = error
        .http_status_code()
        .and_then(|code| rig_core::http_client::StatusCode::from_u16(code).ok());
    let code = error.status().map(|status| status.code.name());
    // SDK transport classifications supply retry hints when no RPC code
    // exists; an RPC code decides through the one provider code table.
    let transient = (code.is_none()
        && (error.is_transport() || error.is_io() || error.is_timeout() || error.is_connect()))
    .then_some(true);
    ProviderError::from_provider_body(error.to_string())
        .with_provider_status(status)
        .with_provider_code(code.map(str::to_owned))
        .with_transient(transient)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

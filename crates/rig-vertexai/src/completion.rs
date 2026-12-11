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
use rig_core::wire::{Descriptor, Mode, Wire};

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
    type Event = GenerateContentChunk;
    type Decoder = GenerateContentDecoder;
    type Reassembler = GenerateContentResponse;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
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
        let model = request.model.clone().unwrap_or_else(|| self.model.clone());
        let body = rest::request_body(&request, self, &model, None, |body| {
            let contents = body
                .get_mut("contents")
                .and_then(serde_json::Value::as_array_mut);
            let mut images = 0;
            for content in contents.into_iter().flatten() {
                standard_signatures(content);
                referenced_media(content, &mut images);
            }
            body.insert("model".to_owned(), model.clone().into());
        })?;
        Ok(body.deserialize()?)
    }

    fn decoder(&self) -> Self::Decoder {
        GenerateContentDecoder::default()
    }
}

/// Respell every thought signature in `content` in standard base64, the
/// only alphabet the SDK's byte fields read. Google's placeholder signature
/// is URL-safe base64; Vertex AI reads the bytes either spelling decodes
/// to, so both name the same signature.
fn standard_signatures(content: &mut serde_json::Value) {
    let parts = content
        .get_mut("parts")
        .and_then(serde_json::Value::as_array_mut);
    for part in parts.into_iter().flatten() {
        if let Some(signature) = part.get_mut("thoughtSignature")
            && let Some(text) = signature.as_str()
            && BASE64.decode(text).is_err()
            && let Ok(bytes) = URL_SAFE.decode(text)
        {
            *signature = serde_json::Value::String(BASE64.encode(bytes));
        }
    }
}

/// Give every function response in `content` that states no `response` one
/// naming its media parts, which Vertex AI requires: each part gets a
/// `displayName` and the response refers to it by `$ref`, as Google's
/// multimodal function responses spell it. `images` numbers the names
/// across the request.
fn referenced_media(content: &mut serde_json::Value, images: &mut usize) {
    let parts = content
        .get_mut("parts")
        .and_then(serde_json::Value::as_array_mut);
    for part in parts.into_iter().flatten() {
        let Some(response) = part
            .get_mut("functionResponse")
            .and_then(serde_json::Value::as_object_mut)
        else {
            continue;
        };
        if response.contains_key("response") {
            continue;
        }
        let mut refs = Vec::new();
        let media = response
            .get_mut("parts")
            .and_then(serde_json::Value::as_array_mut);
        for media in media.into_iter().flatten() {
            let key = ["inlineData", "fileData"]
                .into_iter()
                .find(|key| media.get(*key).is_some());
            let blob = key
                .and_then(|key| media.get_mut(key))
                .and_then(serde_json::Value::as_object_mut);
            if let Some(blob) = blob {
                let name = format!("rig_tool_result_image_{images}");
                *images += 1;
                blob.insert("displayName".to_owned(), name.clone().into());
                refs.push(serde_json::json!({ "$ref": name }));
            }
        }
        let output = match refs.len() {
            1 => refs.pop().unwrap_or_default(),
            _ => serde_json::Value::Array(refs),
        };
        response.insert(
            "response".to_owned(),
            serde_json::json!({ "output": output }),
        );
    }
}

impl rest::GenerateContentWire for GenerateContent {
    const ROUTE: rest::Route = rest::Route::Vertex;

    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }

    fn wire_model(&self) -> &str {
        &self.model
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
        let model_id = request.model.clone();
        request.model = format!(
            "projects/{}/locations/{}/publishers/google/models/{model_id}",
            self.project(),
            self.location(),
        );
        let client = self.clone();
        Opening::new(async move {
            let service = match client.inner().await {
                Ok(service) => service,
                Err(error) => return Err(ProviderError::request(error)),
            };
            match mode {
                Mode::Unary => match service
                    .generate_content()
                    .with_request(request)
                    .send()
                    .await
                {
                    Ok(response) => {
                        let chunk = rest_chunk(&response)?;
                        let document = serde_json::Value::Object(chunk.0.clone());
                        Ok(Opened::new(futures::stream::iter([Ok(chunk)])).with_document(document))
                    }
                    Err(error) => Ok(Opened::failed(rpc_error(&error))),
                },
                Mode::Streaming => match service
                    .stream_generate_content()
                    .with_request(request)
                    .send()
                    .await
                {
                    Ok(stream) => Ok(Opened::new(futures::stream::unfold(
                        Some(stream),
                        |chunks| async move {
                            let mut chunks = chunks?;
                            let chunk = match chunks.next().await? {
                                Ok(response) => rest_chunk(&response),
                                Err(error) => Err(rpc_error(&error)),
                            };
                            let rest = chunk.is_ok().then_some(chunks);
                            Some((chunk, rest))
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

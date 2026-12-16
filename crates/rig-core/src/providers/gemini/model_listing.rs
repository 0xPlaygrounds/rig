use crate::error::EncodeError;
use crate::error::ProviderError;
use crate::json_utils::Lenient;
use crate::{
    model::{ModelInfo, ModelList, listing},
    operation::{ModelListing, Verify, VerifyDecoder},
    providers::internal::{chat, wire::classify_marker_keyed_frame},
    wire::{Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const MAX_PAGE_SIZE: usize = 1000;

/// The model a listing entry names: its `baseModelId`, else its `name`
/// without the `models/` prefix, with the limits it reports.
fn model_of(mut entry: Value) -> Option<ModelInfo> {
    let id = entry
        .str("baseModelId")
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let name = entry.str("name").map(str::trim).unwrap_or_default();
    let name = name.strip_prefix("models/").unwrap_or(name);
    let id = id.or((!name.is_empty()).then_some(name))?;
    let limit = |key: &str| entry.u64(key).and_then(|limit| u32::try_from(limit).ok());
    let mut model = ModelInfo::from_id(id);
    model.context_length = limit("inputTokenLimit");
    model.max_output_tokens = limit("outputTokenLimit");
    model.name = super::take_string(&mut entry, "displayName");
    model.description = super::take_string(&mut entry, "description");
    Some(model)
}

fn list_models_path(page_token: Option<&str>) -> String {
    super::page_path("/v1beta/models", MAX_PAGE_SIZE, page_token)
}

/// A decoded model page with an optional nonempty continuation cursor.
fn models_page(mut page: Value, body: &str) -> Result<ModelList, ProviderError> {
    // Report the original bytes, but never a previous page's cursor.
    let error = |details: &str| {
        listing::parse_error("Gemini", &list_models_path(None), details, body.as_bytes())
    };
    if page.get("models").is_some_and(|models| !models.is_array()) {
        return Err(error("parse_error=`models` is not a list"));
    }
    let models = chat::take_array(&mut page, "models")
        .map(|entry| {
            model_of(entry).ok_or_else(|| {
                error("parse_error=model entry missing usable `baseModelId` and `name` values")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Sending an empty cursor would repeatedly fetch the same page.
    Ok(ModelList {
        data: models,
        next: super::take_string(&mut page, "nextPageToken").filter(|token| !token.is_empty()),
    })
}

#[cfg(test)]
mod tests;

/// The top-level keys a genuine `GET /v1beta/models` reply carries.
///
/// A frame naming either must decode fully or it is corrupt; JSON naming
/// neither is some other endpoint's reply rather than a page of this one.
const MODEL_PAGE_MARKERS: &[&str] = &["models", "nextPageToken"];

/// The GenerateContent model-listing wire: `GET /v1beta/models`, paged on
/// `nextPageToken`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Models {
    /// The provider this wire speaks to.
    pub provider: super::GeminiConfig,
}

impl Wire for Models {
    type Op = ModelListing;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = DocumentDecoder<ModelListing, Result<ModelList, ProviderError>>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::PROVIDER_NAME)
    }

    /// A listing never streams, so both modes send the one request.
    fn encode(&self, cursor: Option<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        let path = list_models_path(cursor.as_deref());
        let request = self.provider.get(&path)?;
        Ok(Encoded::new(request, Framing::Whole))
    }

    fn decoder(&self) -> Self::Decoder {
        models_decoder()
    }
}

/// Classify once, while the original page is still available for diagnostics.
fn models_decoder() -> DocumentDecoder<ModelListing, Result<ModelList, ProviderError>> {
    DocumentDecoder::new(
        |body| {
            classify_marker_keyed_frame::<Value>(body, MODEL_PAGE_MARKERS)
                .map(|page| models_page(page, body))
        },
        std::convert::identity,
    )
}

/// Check credentials with `GET /v1beta/models`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifyKey {
    /// The provider this wire speaks to.
    pub provider: super::GeminiConfig,
}

impl Wire for VerifyKey {
    type Op = Verify;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = VerifyDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::PROVIDER_NAME)
    }

    fn encode(&self, _request: (), _mode: Mode) -> Result<Encoded, EncodeError> {
        let request = self.provider.get("/v1beta/models")?;
        Ok(Encoded::new(request, Framing::Whole))
    }

    fn decoder(&self) -> Self::Decoder {
        VerifyDecoder
    }
}

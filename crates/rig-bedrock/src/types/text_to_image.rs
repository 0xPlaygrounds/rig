use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use rig_core::error::{ProviderError, ResponseFault};
use rig_core::image_generation;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TextToImageResponse {
    pub images: Option<Vec<String>>,
    pub error: Option<String>,
}

impl TextToImageResponse {
    /// The image response this payload states. The driver writes the
    /// provider, request id and `raw` afterwards.
    pub fn normalize(self) -> Result<image_generation::ImageGenerationResponse, ProviderError> {
        if let Some(error) = self.error {
            return Err(ResponseFault::Refused.because(error));
        }

        if let Some(images) = self.images {
            let image = images.first().ok_or_else(|| {
                ResponseFault::Missing.because("Bedrock image response was empty")
            })?;
            let data = BASE64_STANDARD.decode(image).map_err(|err| {
                ResponseFault::Malformed.found("Bedrock image is not base64", err)
            })?;

            return Ok(image_generation::ImageGenerationResponse::new(data));
        }

        Err(ResponseFault::Malformed.because("Malformed response from model"))
    }
}

//! The Bedrock text-to-image wire over `InvokeModel`.
//!
//! ```no_run
//! use rig_bedrock::{client::BedrockRuntime, image::{AMAZON_NOVA_CANVAS, Images}};
//! use rig_core::Model;
//!
//! let model = BedrockRuntime::from_env().image_generation(AMAZON_NOVA_CANVAS);
//! # let _ = model;
//! ```

use crate::client::BedrockRuntime;
use crate::completion::PROVIDER_NAME;
use crate::types::text_to_image::TextToImageResponse;
use aws_sdk_bedrockruntime::operation::RequestId;
use rig_core::Model;
use rig_core::driver::{Exchange, Opened, Opening, Transport};
use rig_core::error::{EncodeError, ProviderError};
use rig_core::image_generation::ImageGenerationRequest;
use rig_core::operation::ImageGeneration;
use rig_core::wire::{Decoder, Descriptor, Flow, Mode, Out, Wire, WireEvent};
use serde::Serialize;

/// `amazon.nova-canvas-v1:0`
pub const AMAZON_NOVA_CANVAS: &str = "amazon.nova-canvas-v1:0";
/// `stability.sd3-5-large-v1:0`
pub const STABILITY_SD3_5_LARGE: &str = "stability.sd3-5-large-v1:0";
/// `stability.stable-image-core-v1:1`
pub const STABILITY_STABLE_IMAGE_CORE_1_0: &str = "stability.stable-image-core-v1:1";
/// `stability.stable-image-ultra-v1:1`
pub const STABILITY_STABLE_IMAGE_ULTRA_1_0: &str = "stability.stable-image-ultra-v1:1";

/// The image-generation endpoint for one model.
#[derive(Clone, Debug, PartialEq)]
pub struct Images {
    pub model: String,
}

impl BedrockRuntime {
    /// The image-generation model for `model`.
    pub fn image_generation(&self, model: impl Into<String>) -> Model<Images, Self> {
        Model::new(Images::new(model), self.clone())
    }
}

impl Images {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TextToImageRequest<'a> {
    task_type: &'static str,
    text_to_image_params: TextToImageParams<'a>,
    image_generation_config: ImageGenerationConfig,
}

#[derive(Serialize)]
struct TextToImageParams<'a> {
    text: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImageGenerationConfig {
    quality: &'static str,
    number_of_images: u32,
    height: u32,
    width: u32,
}

/// One `InvokeModel` request: the model and its JSON body.
pub struct InvokeModel {
    model: String,
    body: String,
}

impl Wire for Images {
    type Op = ImageGeneration;
    type Payload = InvokeModel;
    type Frame = Vec<u8>;
    type Decoder = ImagesDecoder;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME).model(self.model.as_str())
    }

    fn encode(
        &self,
        request: ImageGenerationRequest,
        _mode: Mode,
    ) -> Result<InvokeModel, EncodeError> {
        if !request.images.is_empty() {
            return Err(EncodeError::request(
                "Bedrock text-to-image takes no reference images",
            ));
        }
        let body = TextToImageRequest {
            task_type: "TEXT_IMAGE",
            text_to_image_params: TextToImageParams {
                text: &request.prompt,
            },
            image_generation_config: ImageGenerationConfig {
                quality: "standard",
                number_of_images: 1,
                height: request.height,
                width: request.width,
            },
        };
        Ok(InvokeModel {
            model: self.model.clone(),
            body: serde_json::to_string(&body)?,
        })
    }

    fn decoder(&self) -> Self::Decoder {
        ImagesDecoder
    }
}

impl Transport<Images> for BedrockRuntime {
    fn send(&self, payload: InvokeModel, _exchange: Exchange) -> Opening<Vec<u8>> {
        let runtime = self.clone();
        Opening::new(async move {
            let sent =
                crate::client::invoke(runtime.inner().await, &payload.model, payload.body).await;
            Ok(match sent {
                Ok(response) => {
                    let request_id = response.request_id().map(str::to_owned);
                    Opened::once(Ok(response.body.into_inner())).with_request_id(request_id)
                }
                Err(error) => Opened::failed(error),
            })
        })
    }
}

/// Decodes the one `TextToImageResponse` an image request returns.
pub struct ImagesDecoder;

impl Decoder<ImageGeneration, Vec<u8>> for ImagesDecoder {
    type Event = Vec<u8>;

    fn classify(&self, body: Vec<u8>) -> WireEvent<Vec<u8>> {
        WireEvent::Known(body)
    }

    fn decode(
        &mut self,
        body: Vec<u8>,
        mut out: Out<'_, ImageGeneration>,
    ) -> Result<Flow, ProviderError> {
        let body =
            String::from_utf8(body).map_err(|error| ProviderError::Response(error.to_string()))?;
        let response = serde_json::from_str::<TextToImageResponse>(&body)
            .map_err(|error| ProviderError::Response(error.to_string()))?;
        out.raw(serde_json::to_value(&response)?);
        Ok(out.end(response.normalize()?))
    }
}

#[cfg(test)]
mod tests;

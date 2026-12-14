//! Image generation through Gemini's `generateContent` endpoint. The
//! request's width and height pick the aspect ratio, its images are
//! references the model draws from, and [`ImageOptions`] sets the size and
//! asks for text beside the images. [`parts_of`] reads every image and text
//! part of a reply.
//!
//! ```no_run
//! use rig_core::image_generation::ImageGenerationRequest;
//! use rig_core::providers::gemini::{Gemini, ImageSize};
//! use rig_core::providers::gemini::image_generation::{GEMINI_3_1_FLASH_IMAGE, ImageOptions};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Gemini::from_env()?.image_generation(GEMINI_3_1_FLASH_IMAGE);
//! let request = ImageGenerationRequest::new("A banana in a tuxedo")
//!     .width(16)
//!     .height(9)
//!     .additional_params(ImageOptions::new().image_size(ImageSize::TwoK).params());
//! let image = model.call(request).await?.image;
//! # let _ = image;
//! # Ok(())
//! # }
//! ```

use super::ImageSize;
use super::completion::usage_of;
use crate::error::{EncodeError, ProviderError};
use crate::image_generation;
use crate::image_generation::ImageGenerationRequest;
use crate::json_utils::Lenient;
use crate::message::{DocumentSourceKind, Image, MimeType};
use crate::operation::ImageGeneration;
use crate::providers::internal::object;
use crate::wire::{Body, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire};
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use serde_json::{Value, json};

/// `gemini-nano-banana-2.1`, Nano Banana 2.1: the general image model.
pub const GEMINI_NANO_BANANA_2_1: &str = "gemini-nano-banana-2.1";
/// `gemini-3.1-flash-image`, Nano Banana 2.
pub const GEMINI_3_1_FLASH_IMAGE: &str = "gemini-3.1-flash-image";
/// `gemini-3.1-flash-lite-image`, Nano Banana 2 Lite: 1K images only.
pub const GEMINI_3_1_FLASH_LITE_IMAGE: &str = "gemini-3.1-flash-lite-image";
/// `gemini-3-pro-image`, Nano Banana Pro.
pub const GEMINI_3_PRO_IMAGE: &str = "gemini-3-pro-image";
/// `gemini-2.5-flash-image`, Nano Banana.
pub const GEMINI_2_5_FLASH_IMAGE: &str = "gemini-2.5-flash-image";

/// The aspect ratios the API takes, as `(width, height)`.
const ASPECT_RATIOS: [(u32, u32); 14] = [
    (1, 1),
    (1, 4),
    (4, 1),
    (1, 8),
    (8, 1),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 3),
    (4, 5),
    (5, 4),
    (9, 16),
    (16, 9),
    (21, 9),
];

/// How generated images are shaped.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageConfig {
    /// `aspectRatio`, such as `"16:9"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    /// `imageSize`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_size: Option<ImageSize>,
}

impl ImageConfig {
    /// No entry set.
    pub fn new() -> Self {
        Self::default()
    }

    /// `aspectRatio`.
    pub fn aspect_ratio(mut self, ratio: impl Into<String>) -> Self {
        self.aspect_ratio = Some(ratio.into());
        self
    }

    /// `imageSize`.
    pub fn image_size(mut self, size: ImageSize) -> Self {
        self.image_size = Some(size);
        self
    }
}

/// Gemini's image options, sent as the request's `additional_params`
/// through [`params`](Self::params).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(transparent)]
pub struct ImageOptions {
    config: ImageConfig,
    #[serde(skip)]
    text: bool,
}

impl ImageOptions {
    /// No option set: the aspect ratio follows the request's width and
    /// height, the size is the model's default, and the reply is images
    /// only.
    pub fn new() -> Self {
        Self::default()
    }

    /// `imageConfig.aspectRatio`, such as `"21:9"`, in place of the one the
    /// width and height pick.
    pub fn aspect_ratio(mut self, ratio: impl Into<String>) -> Self {
        self.config = self.config.aspect_ratio(ratio);
        self
    }

    /// `imageConfig.imageSize`.
    pub fn image_size(mut self, size: ImageSize) -> Self {
        self.config = self.config.image_size(size);
        self
    }

    /// Ask for text parts beside the images, which [`parts_of`] reads.
    pub fn with_text(mut self) -> Self {
        self.text = true;
        self
    }

    /// The options as `additional_params`: a `generationConfig` the wire
    /// merges over its own.
    pub fn params(self) -> Value {
        let modalities = self.text.then(|| json!(["TEXT", "IMAGE"]));
        let mut config = json!({ "imageConfig": self });
        if let (Some(modalities), Some(config)) = (modalities, config.as_object_mut()) {
            config.insert("responseModalities".to_owned(), modalities);
        }
        object! { "generationConfig": config }
    }
}

/// One part of an image reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImagePart {
    /// Text the model wrote.
    Text(String),
    /// An image, decoded from base64.
    Image {
        /// Its media type, such as `image/png`.
        mime_type: String,
        /// Its bytes.
        data: Vec<u8>,
    },
}

/// Every text and image part of the first candidate in `reply`, in reply
/// order. Thoughts, interim images included, and images without data are
/// left out.
///
/// # Errors
///
/// When an image's data is not base64.
pub fn parts_of(reply: &Value) -> Result<Vec<ImagePart>, ProviderError> {
    let mut out = Vec::new();
    for part in super::completion::visible_parts(reply) {
        if let Some(text) = part.str("text") {
            out.push(ImagePart::Text(text.to_owned()));
        }
        if let Some((mime_type, data)) = inline_image(part)? {
            out.push(ImagePart::Image {
                mime_type: mime_type.to_owned(),
                data,
            });
        }
    }
    Ok(out)
}

fn inline_image(part: &Value) -> Result<Option<(&str, Vec<u8>)>, ProviderError> {
    let Some(blob) = part.get("inlineData") else {
        return Ok(None);
    };
    let mime = blob.str("mimeType").unwrap_or_default();
    blob.str("data")
        .filter(|_| mime.starts_with("image/"))
        .map(|data| BASE64_STANDARD.decode(data).map(|data| (mime, data)))
        .transpose()
        .map_err(|err| {
            ProviderError::Response(format!("Gemini image data was not valid base64: {err}"))
        })
}

/// The first image in `reply`, with its usage and identity.
///
/// # Errors
///
/// When `reply` holds no image, or data that is not base64.
pub fn image_of(reply: &Value) -> Result<image_generation::ImageGenerationResponse, ProviderError> {
    // Validate later images too, but retain only the requested one.
    let mut first = None;
    for part in super::completion::visible_parts(reply) {
        if let Some((_, data)) = inline_image(part)? {
            first.get_or_insert(data);
        }
    }
    let image = first.ok_or_else(|| {
        ProviderError::Response(
            "Gemini image generation response did not include image data".into(),
        )
    })?;
    Ok(image_generation::ImageGenerationResponse {
        model: reply.str("modelVersion").map(str::to_owned),
        response_id: reply.str("responseId").map(str::to_owned),
        usage: reply.get("usageMetadata").map(usage_of).unwrap_or_default(),
        ..image_generation::ImageGenerationResponse::new(image)
    })
}

fn create_request_body(request: ImageGenerationRequest) -> Result<Value, EncodeError> {
    let mut parts = vec![object! { "text": request.prompt }];
    for image in request.images {
        parts.push(reference(image)?);
    }
    let mut config = ImageConfig::new();
    config.aspect_ratio = aspect_ratio(request.width, request.height);
    let mut body = object! {
        "contents": vec![object! { "role": "user", "parts": parts }],
        "toolConfig": Value::Null,
        "generationConfig": json!({ "responseModalities": ["IMAGE"], "imageConfig": config }),
        "safetySettings": Value::Null,
        "systemInstruction": Value::Null,
    };
    super::apply_params(&mut body, request.additional_params);
    Ok(body)
}

/// A reference image as a part: a URL by reference, and data inline.
fn reference(image: Image) -> Result<Value, EncodeError> {
    let mime = image.media_type.as_ref();
    let data = match image.data {
        DocumentSourceKind::Raw(bytes) => BASE64_STANDARD.encode(bytes),
        DocumentSourceKind::Base64(data) => data,
        source => return super::completion::media(mime, &source, false),
    };
    super::completion::inline_data(mime.map(|kind| kind.to_mime_type().to_owned()), data, false)
}

/// The aspect ratio the API takes that `width` by `height` has; `None` for
/// a zero side or a ratio it does not take, which leaves the choice to the
/// model.
fn aspect_ratio(width: u32, height: u32) -> Option<String> {
    let (width, height) = (u64::from(width), u64::from(height));
    ASPECT_RATIOS
        .iter()
        .find(|&&(w, h)| width > 0 && width * u64::from(h) == height * u64::from(w))
        .map(|(w, h)| format!("{w}:{h}"))
}

/// The image generation wire: `POST /v1beta/models/{model}:generateContent`.
///
/// Both [`Mode`]s request image output and decode a whole response document.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Images {
    /// The provider this wire speaks to.
    pub provider: super::GeminiConfig,
    /// Name of the model, for example [`GEMINI_3_1_FLASH_IMAGE`].
    pub model: String,
}

impl Wire for Images {
    type Op = ImageGeneration;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = DocumentDecoder<ImageGeneration, Value>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::PROVIDER_NAME).model(self.model.as_str())
    }

    fn encode(&self, request: ImageGenerationRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        let body = serde_json::to_vec(&create_request_body(request)?)?;
        let path = format!("/v1beta/models/{}:generateContent", self.model);
        let request = self.provider.post_json(&path, Body::Bytes(body))?;
        // Gemini reports no transport request-id header.
        Ok(Encoded::new(request, Framing::Whole))
    }

    /// The first non-thought image; missing image data and invalid base64
    /// are response errors.
    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(super::completion::classify_reply, |reply| image_of(&reply))
    }
}

#[cfg(test)]
mod tests;

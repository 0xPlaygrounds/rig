use std::path::Path;

use base64::{Engine, prelude::BASE64_STANDARD};
#[cfg(test)]
use serde_json::json;
use serde_json::{Map, Value};

use super::completion::{content, generate_content, text_part, usage_of};
use crate::error::{EncodeError, ProviderError, ResponseFault};
use crate::json_utils::Lenient;
use crate::operation::Transcription;
use crate::providers::internal::object;
use crate::transcription;
use crate::wire::{Body, Descriptor, DocumentDecoder, Encoded, Mode, Reader, Wire};

const TRANSCRIPTION_PREAMBLE: &str =
    "Transcribe the provided audio exactly. Do not add additional information.";

/// Encode audio as inline base64, followed by the request's prompt, with a
/// transcription system instruction naming the output language when one is
/// set. Reject invalid generation parameters or JSON serialization failures.
fn transcription_body(
    request: transcription::TranscriptionRequest,
) -> Result<Vec<u8>, EncodeError> {
    let mut generation_config = match request.additional_params {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(config)) => config,
        Some(other) => {
            return Err(EncodeError::request(format!(
                "Gemini transcription `additional_params` should be an object, got {other}"
            )));
        }
    };
    // A temperature named on the request outranks one carried inside
    // `additional_params`.
    if let Some(temp) = request.temperature {
        generation_config.insert("temperature".to_owned(), Value::from(temp));
    }
    // The caller's own type, else the one the filename names.
    let guessed = || mime_guess::from_path(Path::new(&request.filename)).first();
    let mime_type = request
        .content_type
        .or_else(|| guessed().map(|mime| mime.to_string()))
        .unwrap_or_else(|| "audio/mpeg".to_owned());
    let mut parts = vec![super::completion::inline_data(
        Some(mime_type),
        BASE64_STANDARD.encode(request.data),
        true,
    )?];
    parts.extend(request.prompt.map(text_part));
    let mut instruction = vec![text_part(TRANSCRIPTION_PREAMBLE)];
    if let Some(language) = request.language {
        instruction.push(text_part(format!("Use {language} as the output language.")));
    }
    let body = object! {
        "contents": vec![content(parts, "user")],
        "generationConfig": generation_config,
        "safetySettings": Value::Null,
        "toolConfig": Value::Null,
        "systemInstruction": content(instruction, "model"),
    };
    Ok(serde_json::to_vec(&body)?)
}

/// The transcription wire: `POST /v1beta/models/{model}:generateContent`.
///
/// Both [`Mode`]s send inline audio in JSON and read a whole response.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Transcriptions {
    /// The provider this wire speaks to.
    pub provider: super::GeminiConfig,
    /// The model transcribing, for example
    /// [`GEMINI_2_0_FLASH`](super::completion::GEMINI_2_0_FLASH).
    pub model: String,
}

impl Wire for Transcriptions {
    crate::wire::http_wire!(Transcription);

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::PROVIDER_NAME).model(super::bare_model(&self.model))
    }

    fn encode(
        &self,
        request: transcription::TranscriptionRequest,
        _mode: Mode,
    ) -> Result<Encoded, EncodeError> {
        let body = transcription_body(request)?;
        generate_content(&self.provider, &self.model, Mode::Unary, Body::Bytes(body))
    }

    /// The first candidate's visible text; missing candidates or text are
    /// response errors.
    fn decoder(&self) -> Reader<Self::Op, Self::Frame> {
        Reader::free(DocumentDecoder::new(
            super::completion::classify_reply,
            |reply| transcript_of(&reply),
        ))
    }
}

/// The first candidate's visible text parts, those not marked `thought`, as
/// a transcript of `reply`. Errors when there is no candidate or no visible
/// text part.
pub fn transcript_of(reply: &Value) -> Result<transcription::TranscriptionResponse, ProviderError> {
    if reply.arr("candidates").is_empty() {
        return Err(ProviderError::response(
            ResponseFault::Missing,
            "No response candidates in response",
        ));
    }
    let mut parts = super::completion::visible_parts(reply).filter_map(|part| part.str("text"));
    let mut text = parts
        .next()
        .ok_or_else(|| {
            ProviderError::response(ResponseFault::Missing, "Response content contains no text")
        })?
        .to_owned();
    text.extend(parts);
    Ok(transcription::TranscriptionResponse {
        model: reply.str("modelVersion").map(str::to_owned),
        response_id: reply.str("responseId").map(str::to_owned),
        usage: reply.get("usageMetadata").map(usage_of).unwrap_or_default(),
        ..transcription::TranscriptionResponse::new(text)
    })
}

#[cfg(test)]
mod tests;

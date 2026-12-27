//! The decoder of GenerateContent replies, a whole `generateContent` body or
//! a stream of `streamGenerateContent` chunks, read as REST JSON. The REST,
//! Vertex AI and gRPC wires share it: each part becomes a block whose
//! provider item is the part as Gemini sent it.
//!
//! ```
//! use rig_core::providers::gemini::streaming::GenerateContentDecoder;
//!
//! let decoder = GenerateContentDecoder::default();
//! # let _ = decoder;
//! ```

use serde_json::{Map, Value};

use super::completion::blocked_prompt_error;
use super::completion::{map_google_finish_reason, usage_of};
use crate::error::{ProviderError, ResponseFault};
use crate::json_utils::Lenient;
use crate::message::{DocumentSourceKind, Image, ImageMediaType, MimeType, ToolName};
use crate::operation::{Block, Completion, Finish};
use crate::providers::internal::wire;
use crate::wire::reply::Note;
use crate::wire::{Decoder, Flow, Out, WireCitation, WireEvent, WireFrame};

/// The recognizability markers of a `streamGenerateContent` chunk: every
/// genuine frame carries `candidates`, `usageMetadata` and/or
/// `promptFeedback` (a blocked prompt's only chunk may carry nothing but
/// the feedback), and the service's in-band abort carries only `error`. A
/// frame with any of them is a chunk. A valid ID-only frame is recognized
/// separately as metadata; other JSON is `Unknown`.
const RECOGNIZABLE_CHUNK_KEYS: &[&str] =
    &["candidates", "usageMetadata", "promptFeedback", "error"];

/// A GenerateContent reply document in REST JSON: the whole
/// `generateContent` body or one `streamGenerateContent` chunk.
#[derive(Debug, Default, serde::Deserialize)]
#[serde(transparent)]
pub struct GenerateContentChunk(pub Map<String, Value>);

/// Decode GenerateContent replies. A text or thought part continues the
/// block of the part before it while the kind stays the same, and a part
/// that carries only a thought signature joins that block; any other part is
/// a block of its own. The provider's end is held until EOF because
/// hosted-tool rounds can report intermediate finish reasons. The
/// candidate's grounding and recitation metadata cite the text blocks when
/// the reply ends.
#[derive(Debug, Default)]
pub struct GenerateContentDecoder {
    /// Last reported metadata, including intermediate hosted-tool stops.
    finish: Finish,
    /// Whether the open run holds a signature.
    signed: bool,
    /// The index of the block written last.
    last: Option<usize>,
    /// A signature sent alone before any block, which the next block takes.
    signature: Option<String>,
    /// Wire indices of the answer blocks, in the order the fold holds them.
    answer: Vec<usize>,
    /// Bytes already written to the open text block.
    offset: usize,
    /// The text block and byte offset in it of each part of the latest
    /// chunk; `None` for a part that is not answer text.
    placed: Vec<Option<(usize, usize)>>,
    /// The latest `groundingMetadata`'s citations, by block.
    grounding: Vec<(usize, WireCitation)>,
    /// How many chunks carried parts: a reply over more than one counts a
    /// grounding segment's bytes in the whole answer, not in a part.
    chunks: usize,
    /// Recitations may name bytes that arrive in a later chunk.
    recitations: Vec<grounding::Recitation>,
}

impl Decoder<Completion> for GenerateContentDecoder {
    type Event = GenerateContentChunk;

    fn classify(&self, frame: WireFrame) -> WireEvent<GenerateContentChunk> {
        match wire::classify_marker_keyed_map(&frame.as_str(), RECOGNIZABLE_CHUNK_KEYS, 8)
            .map(GenerateContentChunk)
        {
            chunk @ WireEvent::Known(_) => chunk,
            // ID-only metadata must not create an unknown-content truncation tail.
            _ if Self::is_analysis_only(&frame) => {
                wire::classify_untyped_line(frame.as_str().as_bytes())
            }
            event => event,
        }
    }

    fn decode(
        &mut self,
        GenerateContentChunk(mut data): GenerateContentChunk,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        // Gemini repeats both on every chunk. Record a value when it changes:
        // every span record counts against the exporter's attribute limit.
        for (field, note, held) in [
            (
                "responseId",
                "gen_ai.response.id",
                &mut self.finish.response_id,
            ),
            (
                "modelVersion",
                "gen_ai.response.model",
                &mut self.finish.model,
            ),
        ] {
            if let Some(Value::String(value)) = data.get_mut(field)
                && !value.is_empty()
                && held.as_deref() != Some(value.as_str())
            {
                out.note(Note::Record(note, value.clone()));
                *held = Some(std::mem::take(value));
            }
        }
        if let Some(usage) = data.get("usageMetadata").filter(|value| value.is_object()) {
            self.finish.usage = usage_of(usage);
            out.usage(self.finish.usage);
        }
        if let Some(error) = data.get("error").filter(|error| !error.is_null()) {
            // An in-band failure is a provider error, not a truncation.
            let body = serde_json::json!({ "error": error }).to_string();
            return Err(ProviderError::from_provider_body(body));
        }
        if let Some(blocked) = data.get("promptFeedback").and_then(blocked_prompt_error) {
            return Err(blocked);
        }
        // The candidates, their content and its parts hold every block and
        // the finish, so a wrongly typed one fails the reply.
        let candidate = match data.get_mut("candidates") {
            None | Some(Value::Null) => return Ok(Flow::More),
            Some(Value::Array(candidates)) => match candidates.first_mut() {
                None => return Ok(Flow::More),
                Some(Value::Object(candidate)) => candidate,
                Some(_) => return Err(malformed("a candidate that is not an object")),
            },
            Some(_) => return Err(malformed("candidates that are not a list")),
        };
        // Last one wins: an intermediate `finishReason` is superseded by the
        // reason the turn actually ended on. Proto3 JSON spells an enum
        // value its schema does not know as its number.
        match candidate.get("finishReason") {
            Some(Value::String(name)) => self.finish.reason = Some(map_google_finish_reason(name)),
            Some(Value::Number(number)) => {
                self.finish.reason = Some(crate::completion::FinishReason::Other(format!(
                    "FINISH_REASON_{number}"
                )))
            }
            _ => {}
        }
        let parts = match candidate.get_mut("content") {
            None | Some(Value::Null) => None,
            Some(Value::Object(content)) => content.get_mut("parts").map(Value::take),
            Some(_) => return Err(malformed("candidate content that is not an object")),
        };
        match parts {
            None | Some(Value::Null) => {}
            Some(Value::Array(parts)) => {
                self.chunks += 1;
                self.placed.clear();
                for part in parts {
                    let placement = self.part(part, &mut out)?;
                    self.placed.push(placement);
                }
            }
            Some(_) => return Err(malformed("candidate parts that are not a list")),
        }
        // Each chunk restates the grounding whole; recitation sources add up.
        if let Some(metadata) = candidate.get("groundingMetadata") {
            let answer = grounding::AnswerText {
                indices: &self.answer,
                out: &out,
            };
            self.grounding = grounding::grounding(metadata, &self.placed, &answer, self.chunks > 1);
        }
        if let Some(metadata) = candidate.get("citationMetadata") {
            self.recitations.extend(grounding::recitations(metadata));
        }
        // A failure is final: nothing after it is read.
        use crate::completion::FinishReason::{Length, Stop};
        match (&self.finish.reason, candidate.get("finishReason")) {
            (None | Some(Stop | Length), _) | (_, None) => Ok(Flow::More),
            _ => self.end(out),
        }
    }

    /// Gemini ends a reply at EOF, not at its first finish reason: a
    /// hosted-tool round can report one before more content arrives.
    fn eof(&mut self, out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        self.end(out)
    }
}

/// A transport that delivers each reply message as its REST chunk, such as
/// an SDK's reply transcoded once, hands the decoder the chunk itself.
impl Decoder<Completion, GenerateContentChunk> for GenerateContentDecoder {
    type Event = GenerateContentChunk;

    fn classify(&self, chunk: GenerateContentChunk) -> WireEvent<GenerateContentChunk> {
        WireEvent::Known(chunk)
    }

    fn decode(
        &mut self,
        chunk: GenerateContentChunk,
        out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        Decoder::<Completion>::decode(self, chunk, out)
    }

    fn eof(&mut self, out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        self.end(out)
    }
}

impl GenerateContentDecoder {
    /// End the reply on the finish reason the candidate holds. Without one
    /// the reply did not end.
    fn end(&mut self, mut out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        if self.finish.reason.is_none() {
            return Err(ProviderError::Truncated);
        }
        out.end_run()?;
        for (index, citation) in self.grounding.drain(..) {
            out.cite(index, citation);
        }
        // Reuse the grounding buffer for one source's fragments at a time.
        let mut fragments = std::mem::take(&mut self.grounding);
        for recitation in std::mem::take(&mut self.recitations) {
            let answer = grounding::AnswerText {
                indices: &self.answer,
                out: &out,
            };
            let last = answer.place(recitation, &mut fragments);
            for (index, citation) in fragments.drain(..).chain(last) {
                out.cite(index, citation);
            }
        }
        Ok(out.end(std::mem::take(&mut self.finish)))
    }

    /// A non-text part closes the run and is itself complete.
    fn whole(
        &mut self,
        block: Block,
        mut item: Value,
        text: &str,
        out: &mut Out<'_, Completion>,
    ) -> Result<Option<(usize, usize)>, ProviderError> {
        out.end_run()?;
        let index = out.fresh_index();
        self.last = Some(index);
        self.signed = false;
        self.sign(&mut item);
        out.whole(index, block, item, text)?;
        Ok(None)
    }

    fn sign(&mut self, item: &mut Value) {
        if let (Some(signature), Some(fields)) = (self.signature.take(), item.as_object_mut()) {
            fields
                .entry("thoughtSignature")
                .or_insert(Value::String(signature));
        }
    }

    /// Write one part of the candidate's content. A part this decoder does
    /// not model is an opaque item that replays; one with no data, or that
    /// is not an object, is kept as one that does not. A signature alone
    /// joins the block before it, as Gemini attaches it to the part before,
    /// or the next block when it comes first.
    fn part(
        &mut self,
        mut part: Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<Option<(usize, usize)>, ProviderError> {
        let Value::Object(fields) = &part else {
            return self.whole(Block::Opaque { replay: false }, part, "", out);
        };
        let thought = part.bool("thought") == Some(true);
        if let Some(text) = part.str("text") {
            let signed = signature(&part).is_some();
            // An empty part without a signature carries nothing.
            if text.is_empty() && !signed {
                return Ok(None);
            }
            // A second signed part starts a block of its own, so each
            // signature stays with the part that carried it.
            if self.signed && signed {
                out.end_run()?;
            }
            let block = if thought {
                Block::Reasoning { redacted: false }
            } else {
                Block::Text
            };
            let index = out.run(block, text)?;
            let len = text.len();
            if self.last == Some(index) {
                self.signed |= signed;
                out.edit(index, |item| merge_part(item, &part))?;
            } else {
                let mut item = part;
                self.sign(&mut item);
                self.signed = signature(&item).is_some();
                out.edit(index, |slot| *slot = item)?;
                self.last = Some(index);
                self.offset = 0;
                if !thought {
                    self.answer.push(index);
                }
            }
            return Ok((!thought).then(|| {
                let start = self.offset;
                self.offset += len;
                (index, start)
            }));
        }
        if let Some(call) = part.obj("functionCall") {
            let Ok(name) =
                ToolName::new(call.get("name").and_then(Value::as_str).unwrap_or_default())
            else {
                out.note(Note::Warn(
                    "Gemini sent a function call without a name; nothing can answer it",
                ));
                return Ok(None);
            };
            // Proto3 JSON leaves out an empty `args` Struct.
            let args = call
                .get("args")
                .map_or_else(|| "{}".to_owned(), Value::to_string);
            let id = out.call_id(call.get("id").and_then(Value::as_str).unwrap_or_default());
            return self.whole(Block::Call { id, name }, part, &args, out);
        }
        if !thought
            && let Some(blob) = part.get("inlineData")
            && let Some(data) = blob.str("data")
            && let Some(media_type) = blob
                .str("mimeType")
                .and_then(ImageMediaType::from_mime_type)
        {
            let image = Image {
                data: DocumentSourceKind::Base64(data.to_owned()),
                media_type: Some(media_type),
                detail: None,
                native: None,
            };
            return self.whole(Block::Image(image), part, "", out);
        }
        let data = !is_bare(fields);
        if !data
            && let Some(Value::String(signature)) = part.get_mut("thoughtSignature")
            && !signature.is_empty()
        {
            let signature = std::mem::take(signature);
            let Some(index) = self.last else {
                self.signature = Some(signature);
                return Ok(None);
            };
            out.edit(index, |item| {
                if let Some(item) = item.as_object_mut() {
                    item.insert("thoughtSignature".to_owned(), Value::from(signature));
                }
            })?;
            self.signed = true;
            return Ok(None);
        }
        self.whole(Block::Opaque { replay: data }, part, "", out)
    }

    /// Whether `frame` carries a response id and nothing else, a repeated
    /// key included.
    fn is_analysis_only(frame: &WireFrame) -> bool {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ResponseIdOnly {
            #[serde(rename = "responseId")]
            _id: String,
        }
        matches!(
            wire::classify_untyped_line::<ResponseIdOnly>(frame.as_str().as_bytes()),
            WireEvent::Known(_)
        )
    }
}

/// A part's thought signature, when it is not empty.
fn signature(part: &Value) -> Option<&str> {
    part.str("thoughtSignature")
        .filter(|signature| !signature.is_empty())
}

/// Whether a part holds nothing but its thought flag, signature and
/// metadata.
fn is_bare(part: &Map<String, Value>) -> bool {
    let bare = ["thought", "thoughtSignature", "partMetadata"];
    part.keys().all(|key| bare.contains(&key.as_str()))
}

fn malformed(what: &str) -> ProviderError {
    ProviderError::response(ResponseFault::Malformed, format!("Gemini sent {what}"))
}

/// Merge a streamed part into the part its block holds so far: the text
/// appends, a non-empty `thoughtSignature` replaces the one held, and any
/// other field replaces its namesake.
fn merge_part(item: &mut Value, part: &Value) {
    let (Value::Object(held), Value::Object(part)) = (&mut *item, part) else {
        *item = part.clone();
        return;
    };
    for (key, value) in part {
        if key == "text"
            && let (Some(Value::String(text)), Value::String(more)) = (held.get_mut("text"), value)
        {
            text.push_str(more);
        } else if key != "thoughtSignature" || value.as_str() != Some("") {
            match held.get_mut(key) {
                Some(existing) if existing == value => {}
                Some(existing) => *existing = value.clone(),
                None => {
                    held.insert(key.clone(), value.clone());
                }
            }
        }
    }
}

pub mod document;
mod grounding;

#[cfg(test)]
mod tests;

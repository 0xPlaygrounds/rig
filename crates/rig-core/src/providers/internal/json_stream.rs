//! Zero-copy JSON streaming helpers for completion request encoders.

use std::borrow::{Borrow, Cow};
use std::fmt;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::error::EncodeError;
use crate::message::{
    AssistantContent, DocumentData, DocumentSourceKind, Message, ToolResultContent, UserContent,
};

/// Estimate the encoded JSON byte length of `history` so streaming array
/// writers allocate once without repeated reallocations.
pub(crate) fn estimate_history_json_bytes(history: &[impl Borrow<Message>]) -> usize {
    let mut bytes = 64usize;
    for message in history {
        bytes = bytes.saturating_add(64);
        match message.borrow() {
            Message::System { content } => {
                bytes = bytes.saturating_add(content.len());
            }
            Message::User { content } => {
                for part in content {
                    bytes = bytes.saturating_add(64);
                    match part {
                        UserContent::Text(text) => {
                            bytes = bytes.saturating_add(text.text.len());
                        }
                        UserContent::ToolResult(result) => {
                            for item in &result.content {
                                bytes = bytes.saturating_add(48);
                                match item {
                                    ToolResultContent::Text(text) => {
                                        bytes = bytes.saturating_add(text.text.len());
                                    }
                                    ToolResultContent::Image(image) => {
                                        bytes = bytes.saturating_add(source_len(&image.data));
                                    }
                                    ToolResultContent::Json { .. } => {
                                        bytes = bytes.saturating_add(128);
                                    }
                                }
                            }
                        }
                        UserContent::Image(image) => {
                            bytes = bytes.saturating_add(source_len(&image.data));
                        }
                        UserContent::Document(document) => match &document.data {
                            DocumentData::Text(text) => {
                                bytes = bytes.saturating_add(text.len());
                            }
                            DocumentData::File(source) => {
                                bytes = bytes.saturating_add(source_len(source));
                            }
                        },
                        UserContent::Audio(audio) => {
                            bytes = bytes.saturating_add(source_len(&audio.data));
                        }
                        UserContent::Video(video) => {
                            bytes = bytes.saturating_add(source_len(&video.data));
                        }
                    }
                }
            }
            Message::Assistant(turn) => {
                for block in &turn.content {
                    bytes = bytes.saturating_add(128);
                    match block {
                        AssistantContent::Text(text) => {
                            bytes = bytes.saturating_add(text.text.len());
                        }
                        AssistantContent::Reasoning(reasoning) => {
                            bytes = bytes.saturating_add(
                                reasoning.text.len() + block.estimated_native_bytes(),
                            );
                        }
                        AssistantContent::ToolCall(call) => {
                            bytes = bytes.saturating_add(
                                call.function.name.len() + 256 + block.estimated_native_bytes(),
                            );
                        }
                        AssistantContent::Image(image) => {
                            bytes = bytes.saturating_add(source_len(&image.data));
                        }
                        AssistantContent::Opaque(_) => {
                            bytes = bytes.saturating_add(256);
                        }
                    }
                }
            }
        }
    }
    // Leave ~30% headroom for JSON escaping (newlines, tabs, quotes in source
    // code) and FinalBody's in-place envelope splice.
    bytes.saturating_add(bytes / 3).saturating_add(4096)
}

fn source_len(source: &DocumentSourceKind) -> usize {
    match source {
        DocumentSourceKind::Base64(s)
        | DocumentSourceKind::Url(s)
        | DocumentSourceKind::FileId(s) => s.len(),
        DocumentSourceKind::Raw(b) => (b.len() / 3).saturating_mul(4).saturating_add(4),
        DocumentSourceKind::Unknown => 0,
    }
}

/// Streams JSON array elements directly into a pre-sized byte buffer without
/// building an intermediate `Vec<serde_json::Value>`.
pub(crate) struct JsonArrayWriter {
    buf: Vec<u8>,
    count: usize,
}

impl JsonArrayWriter {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        let mut buf = Vec::with_capacity(capacity);
        buf.push(b'[');
        Self { buf, count: 0 }
    }

    pub(crate) fn push(&mut self, value: &impl Serialize) -> Result<(), EncodeError> {
        if self.count > 0 {
            self.buf.push(b',');
        }
        serde_json::to_writer(&mut self.buf, value)?;
        self.count += 1;
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.buf.push(b']');
        self.buf
    }
}

/// Serializes `data:<mime>;base64,<data>` as a JSON string without allocating
/// an intermediate concatenated `String`.
pub(crate) struct DataUrl<'a> {
    pub(crate) mime: &'a str,
    pub(crate) data: &'a str,
}

impl Serialize for DataUrl<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("data:{};base64,{}", self.mime, self.data))
    }
}

/// Either a borrowed URL or a streamed data URI, serialized with zero clones.
pub(crate) enum MediaUrl<'a> {
    Url(&'a str),
    Data { mime: &'a str, data: &'a str },
}

impl Serialize for MediaUrl<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Url(url) => serializer.serialize_str(url),
            Self::Data { mime, data } => DataUrl { mime, data }.serialize(serializer),
        }
    }
}

/// Serializes a slice of strings joined by `sep` as one JSON string without
/// allocating an intermediate joined `String`.
pub(crate) struct JoinedCows<'a> {
    pub(crate) parts: &'a [Cow<'a, str>],
    pub(crate) sep: &'static str,
}

impl fmt::Display for JoinedCows<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, part) in self.parts.iter().enumerate() {
            if i > 0 {
                f.write_str(self.sep)?;
            }
            f.write_str(part)?;
        }
        Ok(())
    }
}

impl Serialize for JoinedCows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.parts {
            [] => serializer.serialize_str(""),
            [one] => serializer.serialize_str(one),
            _ => serializer.collect_str(self),
        }
    }
}

/// Serializes a slice of `&str` joined by `sep` without allocating.
pub(crate) struct JoinedStrs<'a> {
    pub(crate) parts: &'a [&'a str],
    pub(crate) sep: &'static str,
}

impl fmt::Display for JoinedStrs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, part) in self.parts.iter().enumerate() {
            if i > 0 {
                f.write_str(self.sep)?;
            }
            f.write_str(part)?;
        }
        Ok(())
    }
}

impl Serialize for JoinedStrs<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.parts {
            [] => serializer.serialize_str(""),
            [one] => serializer.serialize_str(one),
            _ => serializer.collect_str(self),
        }
    }
}

/// Serializes a `serde_json::Map` while skipping one key, without cloning the map.
pub(crate) struct MapWithout<'a> {
    pub(crate) map: &'a Map<String, Value>,
    pub(crate) skip: &'static str,
}

impl Serialize for MapWithout<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in self.map {
            if key != self.skip {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

/// Zero-allocation canonical RFC 4648 standard base64 validator matching
/// `base64::prelude::BASE64_STANDARD.decode(s).is_ok()`.
pub(crate) fn is_valid_standard_base64(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return true;
    }
    if !bytes.len().is_multiple_of(4) {
        return false;
    }
    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };
    let data_len = bytes.len() - pad;
    let Some(data) = bytes.get(..data_len) else {
        return false;
    };
    for &b in data {
        if base64_val(b).is_none() {
            return false;
        }
    }
    if pad == 1 {
        let Some(&last) = data.last() else {
            return false;
        };
        if base64_val(last).is_none_or(|v| (v & 0x03) != 0) {
            return false;
        }
    } else if pad == 2 {
        let Some(&last) = data.last() else {
            return false;
        };
        if base64_val(last).is_none_or(|v| (v & 0x0f) != 0) {
            return false;
        }
    }
    true
}

#[inline]
fn base64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
mod tests;

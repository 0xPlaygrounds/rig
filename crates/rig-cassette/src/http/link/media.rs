//! Audio inside a recorded message: the descriptor that is held in place of
//! a payload, the payload replay rebuilds from it, and the test that no
//! payload is held undeclared. No clock, no socket and no provider's name.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Rule, Unplayable, broken};

/// The most bytes one media field may decode to.
pub(crate) const MAX_MEDIA: usize = 1_048_576;

/// A run of base64 alphabet this long, anywhere in a string, is a payload.
const PAYLOAD: usize = 512;

/// What a media field of a message held. The entry's `text` holds `""` there.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Media {
    /// The JSON pointer of the field in the entry's `text`.
    pub(crate) at: String,
    /// The decoded length.
    pub(crate) bytes: usize,
    /// Every decoded byte was zero: digital silence.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) zero: bool,
}

impl Media {
    /// Describe the base64 `field`, or name the rule that refuses it.
    pub(crate) fn describe(at: &str, field: &str) -> Result<Self, Rule> {
        let decoded = STANDARD.decode(field).map_err(|_| Rule::Media)?;
        if decoded.len() > MAX_MEDIA {
            return Err(Rule::MediaTooLarge);
        }
        Ok(Self {
            at: at.to_owned(),
            bytes: decoded.len(),
            zero: decoded.iter().all(|byte| *byte == 0),
        })
    }

    /// Why this descriptor cannot be committed or replayed for `message`: its
    /// field, its ceiling, or no bytes that are not silence, which no recorder writes.
    pub(crate) fn check(&self, message: &Value) -> Result<(), Unplayable> {
        let placed = message.pointer(&self.at) == Some(&Value::String(String::new()));
        match placed && self.bytes <= MAX_MEDIA && (self.zero || self.bytes > 0) {
            true => Ok(()),
            false => Err(broken(format!(
                "the media descriptor at `{}` has no empty field there, is over {MAX_MEDIA} bytes, or holds none that are not silence",
                self.at
            ))),
        }
    }

    /// The payload replay delivers: `bytes` bytes, zeros for silence and a
    /// constant otherwise, as base64.
    fn rebuilt(&self) -> String {
        let fill = if self.zero { 0 } else { 1 };
        STANDARD.encode(vec![fill; self.bytes])
    }
}

/// `text` with each media field rebuilt from its descriptor, to its length.
pub(crate) fn rebuild(text: &str, media: &[Media]) -> Result<String, Unplayable> {
    if media.is_empty() {
        return Ok(text.to_owned());
    }
    let mut message: Value = serde_json::from_str(text)?;
    for item in media {
        let field = message.pointer_mut(&item.at);
        let field = field.ok_or_else(|| broken(format!("no field at `{}`", item.at)))?;
        *field = Value::String(item.rebuilt());
    }
    let held = |at: &str| Some(STANDARD.decode(message.pointer(at)?.as_str()?).ok()?.len());
    match media.iter().find(|item| held(&item.at) != Some(item.bytes)) {
        Some(item) => Err(broken(format!("`{}` is rebuilt off its length", item.at))),
        None => Ok(message.to_string()),
    }
}

/// Whether `value` holds a string or a key that is a payload nobody declared.
pub(crate) fn undeclared(value: &Value) -> bool {
    match value {
        Value::String(text) => payload(text),
        Value::Array(items) => items.iter().any(undeclared),
        Value::Object(fields) => {
            let mut fields = fields.iter();
            fields.any(|(key, value)| payload(key) || undeclared(value))
        }
        _ => false,
    }
}

/// Whether `text` holds a long run of base64 alphabet, standard or
/// URL-safe, wherever in it and however it is wrapped into lines.
pub(crate) fn payload(text: &str) -> bool {
    let alphabet =
        |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_');
    let unwrapped = text.bytes().filter(|byte| !matches!(byte, b'\r' | b'\n'));
    let mut runs = unwrapped.scan(0_usize, |run, byte| {
        *run = if alphabet(byte) { *run + 1 } else { 0 };
        Some(*run)
    });
    runs.any(|run| run >= PAYLOAD)
}

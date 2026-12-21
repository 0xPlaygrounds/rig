//! Opt-in non-speech sound-tag stripping for live transcript fragments (`L16`).
//!
//! [`TranscriptFilter`] operates strictly within a single fragment and never
//! buffers text across fragments. [`FilterTranscript`] takes any other rule.

use crate::wasm_compat::WasmCompatSend;

/// Filter applied to inbound (`Heard`) or outbound (`Said`) transcript
/// fragments on a live voice machine.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TranscriptFilter {
    /// Pass fragments through unchanged (default).
    #[default]
    None,
    /// Remove inline bracketed sound tags such as `[lip smack]` whose `[` and
    /// `]` occur in the same fragment with 1..=`max_len` letters and spaces
    /// between them.
    SoundTags {
        /// Maximum inner character length of a removed tag (typically `31`).
        max_len: usize,
        /// When `true`, emit a privacy-safe [`LinkObservation::Decision`](super::LinkObservation::Decision)
        /// carrying only the count of removed sound tags and the count of other
        /// bracket tags (never any transcript or bracket text).
        report: bool,
    },
}

/// One transcript fragment as an app is to see it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FilteredFragment {
    /// The text to show. Nothing is shown when it is empty.
    pub text: String,
    /// Whether somebody spoke words in it. Without them a caption interrupts no
    /// reply and begins no utterance, but it still counts as the person's sound:
    /// an utterance waits for what may follow it.
    pub spoken: bool,
    /// How many sound tags were removed, for observers.
    pub removed_sounds: usize,
    /// How many other bracket tags were seen, for observers.
    pub other_tags: usize,
}

/// Decides what one direction's transcript shows, a fragment at a time.
///
/// It is given each fragment the machine admits, in order, so it can keep what
/// it needs from one to the next. [`TranscriptFilter`] is the built-in one.
pub trait FilterTranscript: WasmCompatSend {
    /// The fragment as the app is to see it.
    fn filter(&mut self, fragment: &str) -> FilteredFragment;
}

impl FilterTranscript for TranscriptFilter {
    fn filter(&mut self, fragment: &str) -> FilteredFragment {
        let mut filtered = filter_fragment(*self, fragment);
        if !matches!(self, Self::SoundTags { report: true, .. }) {
            (filtered.removed_sounds, filtered.other_tags) = (0, 0);
        }
        filtered
    }
}

/// Apply `filter` within one fragment.
#[must_use]
pub(crate) fn filter_fragment(filter: TranscriptFilter, fragment: &str) -> FilteredFragment {
    // Punctuation and stripped sounds are not words.
    let words = |text: &str| text.chars().any(char::is_alphanumeric);
    let TranscriptFilter::SoundTags { max_len, .. } = filter else {
        return FilteredFragment {
            text: fragment.to_owned(),
            spoken: words(fragment),
            ..Default::default()
        };
    };
    let mut out = FilteredFragment {
        text: String::with_capacity(fragment.len()),
        ..Default::default()
    };
    // Each opening bracket supersedes the last unclosed one. A stray
    // closing bracket belongs to the text, not to the next tag.
    let mut parts = fragment.split('[');
    out.text.push_str(parts.next().unwrap_or_default());
    for part in parts {
        if let Some((inner, tail)) = part.split_once(']') {
            if is_sound_tag(inner, max_len) {
                out.removed_sounds += 1;
                push_after_tag(&mut out.text, tail);
                continue;
            }
            out.other_tags += 1;
        }
        out.text.push('[');
        out.text.push_str(part);
    }
    if out.removed_sounds > 0 && out.text.trim().is_empty() {
        out.text.clear();
    }
    out.spoken = words(&out.text);
    out
}

fn push_after_tag(out: &mut String, segment: &str) {
    let prev = out.chars().next_back();
    let next = segment.chars().next();
    match (prev, next) {
        // Never merge adjacent words across one or more removed tags (`Thr[gasp][cough]oat` -> `Thr oat`).
        (Some(p), Some(n)) if p.is_alphabetic() && n.is_alphabetic() => {
            out.push(' ');
        }
        // Collapse whitespace left around removed tags (`I said [gasp] yes` -> `I said yes`).
        (Some(p), Some(n)) if p.is_whitespace() && n.is_whitespace() => {
            out.pop();
        }
        _ => {}
    }
    out.push_str(segment);
}

fn is_sound_tag(inner: &str, max_len: usize) -> bool {
    let mut has_letter = false;
    for (index, ch) in inner.chars().enumerate() {
        if index >= max_len || (ch != ' ' && !ch.is_alphabetic()) {
            return false;
        }
        has_letter |= ch != ' ';
    }
    has_letter
}

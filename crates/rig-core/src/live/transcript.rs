//! Opt-in non-speech sound-tag stripping for live transcript fragments (`L16`).
//!
//! Operates strictly within a single fragment and never buffers text across
//! fragments.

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

/// Filtered text and privacy-safe counts of complete bracket spans.
#[derive(Default)]
pub(crate) struct FilteredFragment {
    pub(crate) text: String,
    pub(crate) removed_sounds: usize,
    pub(crate) other_tags: usize,
}

impl FilteredFragment {
    /// Punctuation and stripped sounds cannot interrupt a reply.
    pub(crate) fn has_spoken_words(&self) -> bool {
        self.text.chars().any(char::is_alphanumeric)
    }
}

/// Apply `filter` within one fragment, reusing decoded text on pass-through.
#[must_use]
pub(crate) fn filter_fragment<'a>(
    filter: TranscriptFilter,
    fragment: impl Into<std::borrow::Cow<'a, str>>,
) -> FilteredFragment {
    let fragment = fragment.into();
    let TranscriptFilter::SoundTags { max_len, .. } = filter else {
        return FilteredFragment {
            text: fragment.into_owned(),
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

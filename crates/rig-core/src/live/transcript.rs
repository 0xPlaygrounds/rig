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

/// Output of filtering one transcript fragment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct FilteredFragment<'a> {
    /// Filtered fragment text (empty when the fragment held only sound tags).
    pub(crate) text: String,
    /// Inner text of each removed sound tag (for optional observer reporting).
    pub(crate) removed_sounds: Vec<&'a str>,
    /// Count of complete `[...]` bracket spans left untouched (e.g. digits or
    /// over `max_len`).
    pub(crate) other_tags: usize,
    /// Whether the remaining text contains at least one spoken letter or digit
    /// (pure punctuation or sound tags cannot interrupt a reply).
    pub(crate) has_spoken_words: bool,
}

/// Apply `filter` to a single transcript `fragment` without buffering across
/// fragments.
#[must_use]
pub(crate) fn filter_fragment(filter: TranscriptFilter, fragment: &str) -> FilteredFragment<'_> {
    let TranscriptFilter::SoundTags { max_len, .. } = filter else {
        return FilteredFragment {
            text: fragment.to_owned(),
            removed_sounds: Vec::new(),
            other_tags: 0,
            has_spoken_words: fragment.chars().any(char::is_alphanumeric),
        };
    };

    let mut out = String::with_capacity(fragment.len());
    let mut removed_sounds = Vec::new();
    let mut other_tags = 0_usize;
    // Each opening bracket supersedes the last unclosed one. A stray
    // closing bracket belongs to the text, not to the next tag.
    let mut parts = fragment.split('[');
    out.push_str(parts.next().unwrap_or_default());
    for part in parts {
        if let Some((inner, tail)) = part.split_once(']') {
            if is_sound_tag(inner, max_len) {
                removed_sounds.push(inner.trim());
                push_after_tag(&mut out, tail);
                continue;
            }
            other_tags = other_tags.saturating_add(1);
        }
        out.push('[');
        out.push_str(part);
    }

    // If sound tags were removed and only whitespace remains, treat as empty.
    if !removed_sounds.is_empty() && out.trim().is_empty() {
        out.clear();
    }

    let has_spoken_words = out.chars().any(char::is_alphanumeric);
    FilteredFragment {
        text: out,
        removed_sounds,
        other_tags,
        has_spoken_words,
    }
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
    if max_len == 0 || inner.is_empty() {
        return false;
    }
    let mut len = 0_usize;
    let mut has_letter = false;
    for ch in inner.chars() {
        len = len.saturating_add(1);
        if len > max_len {
            return false;
        }
        if ch.is_alphabetic() {
            has_letter = true;
        } else if ch != ' ' {
            return false;
        }
    }
    has_letter
}

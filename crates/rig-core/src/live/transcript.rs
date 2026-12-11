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
        /// naming only the removed sound words and the count of other bracket
        /// tags (never surrounding transcript text).
        report: bool,
    },
}

/// Output of filtering one transcript fragment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FilteredFragment {
    /// Filtered fragment text (empty when the fragment held only sound tags).
    pub text: String,
    /// Inner text of each removed sound tag (for optional observer reporting).
    pub removed_sounds: Vec<String>,
    /// Count of complete `[...]` bracket spans left untouched (e.g. digits or
    /// over `max_len`).
    pub other_tags: usize,
    /// Whether the remaining text contains at least one spoken letter or digit
    /// (pure punctuation or sound tags cannot interrupt a reply).
    pub has_spoken_words: bool,
}

/// Apply `filter` to a single transcript `fragment` without buffering across
/// fragments.
#[must_use]
pub fn filter_fragment(filter: TranscriptFilter, fragment: &str) -> FilteredFragment {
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
    let mut cursor = 0_usize;

    while let Some(rel_open) = fragment.get(cursor..).and_then(|s| s.find('[')) {
        let open = cursor.saturating_add(rel_open);
        if let Some(before) = fragment.get(cursor..open) {
            out.push_str(before);
        }
        let after_open = open.saturating_add(1);
        let Some(rest) = fragment.get(after_open..) else {
            out.push('[');
            cursor = fragment.len();
            break;
        };
        let Some(rel_close) = rest.find(']') else {
            // Unclosed `[` (possibly split across fragments): pass through verbatim.
            if let Some(tail) = fragment.get(open..) {
                out.push_str(tail);
            }
            cursor = fragment.len();
            break;
        };
        let close = after_open.saturating_add(rel_close);
        let inner = fragment.get(after_open..close).unwrap_or("");

        // If another `[` sits before this `]`, emit up to that `[` verbatim and retry from it.
        if let Some(nested) = inner.find('[') {
            let next_open = after_open.saturating_add(nested);
            if let Some(chunk) = fragment.get(open..next_open) {
                out.push_str(chunk);
            }
            cursor = next_open;
            continue;
        }

        if is_sound_tag(inner, max_len) {
            removed_sounds.push(inner.trim().to_owned());
            let after_close = close.saturating_add(1);
            let next_char = fragment.get(after_close..).and_then(|s| s.chars().next());
            let prev_char = out.chars().next_back();
            match (prev_char, next_char) {
                // Two words separated only by the tag must not merge (`Thr[gasp]oat` -> `Thr oat`).
                (Some(prev), Some(next)) if prev.is_alphabetic() && next.is_alphabetic() => {
                    out.push(' ');
                }
                // Collapse double spaces left around a removed tag (`I said [gasp] yes` -> `I said yes`).
                (Some(' '), Some(' ')) => {
                    out.pop();
                }
                _ => {}
            }
            cursor = after_close;
        } else {
            other_tags = other_tags.saturating_add(1);
            let after_close = close.saturating_add(1);
            if let Some(raw_tag) = fragment.get(open..after_close) {
                out.push_str(raw_tag);
            }
            cursor = after_close;
        }
    }

    if let Some(tail) = fragment.get(cursor..) {
        out.push_str(tail);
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

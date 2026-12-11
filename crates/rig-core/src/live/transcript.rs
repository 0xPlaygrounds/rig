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
pub(crate) struct FilteredFragment {
    /// Filtered fragment text (empty when the fragment held only sound tags).
    pub(crate) text: String,
    /// Inner text of each removed sound tag (for optional observer reporting).
    pub(crate) removed_sounds: Vec<String>,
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
pub(crate) fn filter_fragment(filter: TranscriptFilter, fragment: &str) -> FilteredFragment {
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
    // Tracks whether a consecutive run of removed sound tags immediately
    // precedes `cursor`, so `Thr[gasp][cough]oat` becomes `Thr oat` and
    // `I said [gasp][cough] yes` collapses double spaces cleanly.
    let mut after_removed_tag = false;

    while let Some(tail) = fragment.get(cursor..) {
        let Some(rel_delim) = tail.find(['[', ']']) else {
            push_segment(&mut out, tail, &mut after_removed_tag);
            break;
        };
        let pos = cursor.saturating_add(rel_delim);
        if let Some(before) = fragment.get(cursor..pos)
            && !before.is_empty()
        {
            push_segment(&mut out, before, &mut after_removed_tag);
        }
        let delim = tail.as_bytes().get(rel_delim).copied();
        if delim != Some(b'[') {
            // Stray `]` with no matching `[`: emit verbatim.
            push_segment(&mut out, "]", &mut after_removed_tag);
            cursor = pos.saturating_add(1);
            continue;
        }
        let after_open = pos.saturating_add(1);
        let Some(rest) = fragment.get(after_open..) else {
            push_segment(&mut out, "[", &mut after_removed_tag);
            break;
        };
        let Some(rel_next) = rest.find(['[', ']']) else {
            // Unclosed `[` (possibly split across fragments): pass through verbatim.
            if let Some(unclosed) = fragment.get(pos..) {
                push_segment(&mut out, unclosed, &mut after_removed_tag);
            }
            break;
        };
        let next_pos = after_open.saturating_add(rel_next);
        if rest.as_bytes().get(rel_next).copied() == Some(b'[') {
            // Nested `[` before `]`: emit `[...` up to the inner `[` in O(1)
            // per character without re-scanning past `]`.
            if let Some(chunk) = fragment.get(pos..next_pos) {
                push_segment(&mut out, chunk, &mut after_removed_tag);
            }
            cursor = next_pos;
            continue;
        }
        let inner = fragment.get(after_open..next_pos).unwrap_or("");
        let after_close = next_pos.saturating_add(1);
        if is_sound_tag(inner, max_len) {
            removed_sounds.push(inner.trim().to_owned());
            after_removed_tag = true;
            cursor = after_close;
        } else {
            other_tags = other_tags.saturating_add(1);
            if let Some(raw_tag) = fragment.get(pos..after_close) {
                push_segment(&mut out, raw_tag, &mut after_removed_tag);
            }
            cursor = after_close;
        }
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

fn push_segment(out: &mut String, segment: &str, after_removed_tag: &mut bool) {
    if segment.is_empty() {
        return;
    }
    if *after_removed_tag {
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
        *after_removed_tag = false;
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

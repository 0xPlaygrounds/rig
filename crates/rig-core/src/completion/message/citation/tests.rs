use serde_json::json;

use super::{Citation, Source, SourceLocation, Span, attach, attach_in_place, resolve};
use crate::message::{AssistantContent, Text};
use crate::wire::{SpanUnit, WireCitation, WireSpan};

fn url(url: &str) -> Source {
    Source::new(SourceLocation::Url {
        url: url.to_owned(),
    })
}

fn span(start: u64, end: u64, unit: SpanUnit) -> WireSpan {
    WireSpan::new(start, end, unit)
}

/// "é" is two UTF-8 bytes and one UTF-16 unit; "𝄞" is four bytes and two
/// UTF-16 units.
const TEXT: &str = "é 𝄞 Dock Seven";

#[test]
fn each_unit_resolves_to_the_same_bytes() {
    let bytes = TEXT.find("Dock").expect("the text holds it");
    let expected = Span {
        start: bytes,
        end: bytes + "Dock Seven".len(),
    };
    for wire in [
        span(8, 18, SpanUnit::Bytes),
        span(4, 14, SpanUnit::Chars),
        span(5, 15, SpanUnit::Utf16),
    ] {
        assert_eq!(
            resolve(TEXT, &wire.clone().quoted("Dock Seven")),
            Ok(expected),
            "{wire:?}"
        );
    }
}

#[test]
fn a_span_that_splits_a_character_or_overruns_does_not_resolve() {
    for wire in [
        span(1, 3, SpanUnit::Bytes),
        span(3, 4, SpanUnit::Utf16),
        span(0, 99, SpanUnit::Chars),
        span(0, 99, SpanUnit::Utf16),
        span(4, 2, SpanUnit::Chars),
        span(0, u64::MAX, SpanUnit::Bytes),
    ] {
        assert!(resolve(TEXT, &wire).is_err(), "{wire:?}");
    }
}

#[test]
fn a_span_must_cover_the_text_the_provider_quoted() {
    // Character offsets read as bytes land elsewhere: the quote catches it.
    let read_as_bytes = span(4, 14, SpanUnit::Bytes).quoted("Dock Seven");
    assert!(resolve(TEXT, &read_as_bytes).is_err());
}

#[test]
fn attach_keeps_whole_block_citations_and_drops_unresolved_ones() {
    let mut text = Text::new(TEXT);
    let dropped = attach(
        &mut text,
        Vec::new(),
        vec![
            WireCitation::new(None, vec![url("https://a.example")]),
            WireCitation::new(
                Some(span(4, 14, SpanUnit::Chars).quoted("Dock Seven")),
                vec![url("https://b.example")],
            ),
            WireCitation::new(
                Some(span(4, 14, SpanUnit::Chars).quoted("Dock Eight")),
                vec![url("https://c.example")],
            ),
        ],
    );
    let cited: Vec<_> = text
        .citations()
        .iter()
        .map(|citation| text.cited(citation))
        .collect();
    assert_eq!(cited, [Some(TEXT), Some("Dock Seven")]);
    assert_eq!(dropped.len(), 1, "the unresolved one is reported");
}

#[test]
fn an_edited_text_reads_no_citations() {
    let text = Text::new("Dock Seven");
    let citation = Citation::new([url("https://a.example")]);
    let mut text = text.with_citations([citation]);
    assert_eq!(text.citations().len(), 1);
    text.text.push('!');
    assert!(text.citations().is_empty());
    text.text.pop();
    assert_eq!(
        text.citations().len(),
        1,
        "the original text reads them again"
    );
    text = text.with_citations([]);
    assert!(text.citations().is_empty());
}

#[test]
fn a_span_is_made_only_on_character_boundaries() {
    let text = Text::new(TEXT);
    assert!(text.span(0..2).is_some());
    assert!(text.span(0..1).is_none());
    let (start, end) = (2, 0);
    assert!(text.span(start..end).is_none());
    assert!(text.span(0..99).is_none());

    // A span made for another text is dropped when it does not fit.
    let other = Text::new("a longer text than the first").span(20..28);
    let mut citation = Citation::new([url("https://a.example")]);
    citation.span = other;
    assert!(
        Text::new("short")
            .with_citations([citation])
            .citations()
            .is_empty()
    );
}

#[test]
fn citations_never_enter_the_fingerprint() {
    let plain = AssistantContent::Text(Text::new("Dock Seven"));
    let cited = AssistantContent::Text(
        Text::new("Dock Seven").with_citations([Citation::new([url("https://a.example")])]),
    );
    assert_eq!(plain.fingerprint(), cited.fingerprint());
}

#[test]
fn text_without_citations_serializes_as_before() {
    let block = AssistantContent::Text(Text::new("hi"));
    assert_eq!(
        serde_json::to_value(&block).expect("serializes"),
        json!({"type": "text", "text": "hi"})
    );
}

#[test]
fn citations_round_trip_and_unreadable_ones_load_as_none() {
    let text = Text::new("Dock Seven");
    let mut citation = Citation::new([url("https://a.example").title("Docks")]);
    citation.span = text.span(0..4);
    let text = text.with_citations([citation]);
    let stored = serde_json::to_value(&text).expect("serializes");
    let loaded: Text = serde_json::from_value(stored.clone()).expect("loads");
    assert_eq!(loaded, text);
    assert_eq!(loaded.citations().len(), 1);

    let mut malformed = stored.clone();
    malformed["citations"] = json!({"list": "not a list"});
    let loaded: Text = serde_json::from_value(malformed).expect("loads");
    assert!(loaded.citations().is_empty());
    assert_eq!(loaded.text, "Dock Seven");

    // A stored span that does not fit its text is dropped on load.
    let mut overrun = stored;
    overrun["citations"]["list"][0]["span"] = json!({"start": 0, "end": 99});
    let loaded: Text = serde_json::from_value(overrun).expect("loads");
    assert!(loaded.citations().is_empty());
}

#[test]
fn multi_citation_unicode_checkpoints_match_exact_slices() {
    // Mix 1-, 2-, 3-, and 4-byte UTF-8 characters (including surrogate pairs
    // crossing the 64-unit UTF-16 checkpoint stride).
    let mut body = String::new();
    let mut char_offsets = Vec::new();
    let mut utf16_offsets = Vec::new();
    let mut chars_seen = 0u64;
    let mut utf16_seen = 0u64;

    for i in 0..40 {
        let piece = match i % 4 {
            0 => "Dock é ",
            1 => "𝄞 clef ",
            2 => "中文 ",
            _ => "Seven! ",
        };
        let byte_start = body.len();
        let char_start = chars_seen;
        let utf16_start = utf16_seen;
        body.push_str(piece);
        for ch in piece.chars() {
            chars_seen += 1;
            utf16_seen += ch.len_utf16() as u64;
        }
        char_offsets.push((char_start, chars_seen, byte_start..body.len(), piece));
        utf16_offsets.push((utf16_start, utf16_seen, byte_start..body.len(), piece));
    }

    // Build a batch of Chars + Utf16 + Bytes + invalid citations covering
    // start, checkpoint boundaries, end == len, surrogate splits, and overruns.
    let mut wire = Vec::new();
    let mut expected_quotes = Vec::new();

    for &(cs, ce, _, quote) in &char_offsets {
        wire.push(WireCitation::new(
            Some(span(cs, ce, SpanUnit::Chars).quoted(quote)),
            vec![url("https://chars.example")],
        ));
        expected_quotes.push(quote);
    }
    for &(us, ue, _, quote) in &utf16_offsets {
        wire.push(WireCitation::new(
            Some(span(us, ue, SpanUnit::Utf16).quoted(quote)),
            vec![url("https://utf16.example")],
        ));
        expected_quotes.push(quote);
    }
    // Empty span at the very end in both Chars and Utf16.
    wire.push(WireCitation::new(
        Some(span(chars_seen, chars_seen, SpanUnit::Chars).quoted("")),
        vec![url("https://end-char.example")],
    ));
    expected_quotes.push("");
    wire.push(WireCitation::new(
        Some(span(utf16_seen, utf16_seen, SpanUnit::Utf16).quoted("")),
        vec![url("https://end-utf16.example")],
    ));
    expected_quotes.push("");

    // Surrogate-pair splits (on the first "𝄞" at utf16_offsets[1].0) and overruns.
    let surrogate_unit = utf16_offsets.get(1).map_or(0, |&(start, _, _, _)| start) + 1;
    wire.push(WireCitation::new(
        Some(span(surrogate_unit, surrogate_unit + 2, SpanUnit::Utf16)),
        vec![url("https://split-start.example")],
    ));
    wire.push(WireCitation::new(
        Some(span(surrogate_unit - 1, surrogate_unit, SpanUnit::Utf16)),
        vec![url("https://split-end.example")],
    ));
    wire.push(WireCitation::new(
        Some(span(10, 5, SpanUnit::Chars)),
        vec![url("https://reversed.example")],
    ));
    wire.push(WireCitation::new(
        Some(span(0, chars_seen + 1, SpanUnit::Chars)),
        vec![url("https://overrun.example")],
    ));

    let mut text = Text::new(body);
    let dropped = attach_in_place(&mut text, true, wire);
    assert_eq!(dropped.len(), 4);
    let cited: Vec<Option<&str>> = text.citations().iter().map(|c| text.cited(c)).collect();
    let expected: Vec<Option<&str>> = expected_quotes.into_iter().map(Some).collect();
    assert_eq!(cited, expected);
}

#[test]
fn attach_in_place_appends_and_replaces() {
    let mut text = Text::new(TEXT);

    // Appending empty wire to empty leaves none.
    assert!(attach_in_place(&mut text, false, Vec::new()).is_empty());
    assert!(text.citations().is_empty());

    // First append binds fingerprint.
    let dropped = attach_in_place(
        &mut text,
        false,
        vec![WireCitation::new(
            Some(span(4, 14, SpanUnit::Chars).quoted("Dock Seven")),
            vec![url("https://first.example")],
        )],
    );
    assert!(dropped.is_empty());
    assert_eq!(text.citations().len(), 1);

    // Subsequent append extends in place without dropping prior entries.
    let dropped = attach_in_place(
        &mut text,
        false,
        vec![WireCitation::new(None, vec![url("https://second.example")])],
    );
    assert!(dropped.is_empty());
    assert_eq!(text.citations().len(), 2);
    let cited: Vec<_> = text.citations().iter().map(|c| text.cited(c)).collect();
    assert_eq!(cited, [Some("Dock Seven"), Some(TEXT)]);

    // Empty append keeps existing citations.
    assert!(attach_in_place(&mut text, false, Vec::new()).is_empty());
    assert_eq!(text.citations().len(), 2);

    // Replace with empty clears citations.
    assert!(attach_in_place(&mut text, true, Vec::new()).is_empty());
    assert!(text.citations().is_empty());
}

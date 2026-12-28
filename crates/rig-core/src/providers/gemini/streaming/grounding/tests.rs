use serde_json::{Value, json};

use super::super::tests::{frame, model_chunk, replayed as replayed_for, wire as wire_for};
use crate::completion::CompletionResponse;
use crate::json_utils::remove_preserving_order;
use crate::message::{AssistantContent, Source, SourceLocation, Text};
use crate::test_utils::history::{assert_restated_agrees, decode};
use crate::wire::Mode;

const MODEL: &str = "gemini-2.5-flash";
const ANSWER: &str = "Spain won \u{2014} 2\u{2013}1. Nico Williams scored first. Oyarzabal won it.";

fn wire() -> crate::providers::gemini::completion::GenerateContent {
    wire_for(MODEL)
}

fn chunk(parts: Value, extra: Value) -> Value {
    model_chunk(parts, None, extra)
}

fn finished(parts: Value, extra: Value) -> Value {
    model_chunk(parts, Some("STOP"), extra)
}

fn bytes_of(text: &str) -> usize {
    ANSWER.find(text).expect("the answer holds the text")
}

fn support(part: usize, offset: usize, text: &str, indices: &[u32], scores: &[f32]) -> Value {
    let start = bytes_of(text) - offset;
    json!({
        "segment": {"partIndex": part, "startIndex": start, "endIndex": start + text.len(), "text": text},
        "groundingChunkIndices": indices,
        "confidenceScores": scores,
    })
}

fn grounding(supports: Vec<Value>) -> Value {
    json!({"groundingMetadata": {
        "webSearchQueries": ["euro 2024 final"],
        "groundingChunks": [
            {"web": {"uri": "https://example.com/final", "title": "example.com"}},
            {"web": {"uri": "https://example.org/report", "title": "example.org"}},
        ],
        "groundingSupports": supports,
    }})
}

fn texts(response: &CompletionResponse) -> Vec<&Text> {
    response
        .choice
        .iter()
        .filter_map(|b| match b {
            AssistantContent::Text(t) => Some(t),
            _ => None,
        })
        .collect()
}

fn cited(text: &Text) -> Vec<(Option<String>, Vec<Source>)> {
    text.citations()
        .iter()
        .map(|c| {
            (
                c.span
                    .as_ref()
                    .map(|_| text.cited(c).map(str::to_owned).unwrap_or_default()),
                c.sources.clone(),
            )
        })
        .collect()
}

fn web(url: &str, title: &str, confidence: f32) -> Source {
    Source::new(SourceLocation::Url {
        url: url.to_owned(),
    })
    .title(title)
    .confidence(confidence)
}

fn expected_grounding() -> Vec<(Option<String>, Vec<Source>)> {
    vec![
        (
            Some("Nico Williams scored first.".to_owned()),
            vec![web("https://example.com/final", "example.com", 0.75)],
        ),
        (
            Some("Oyarzabal won it.".to_owned()),
            vec![
                web("https://example.com/final", "example.com", 0.5),
                web("https://example.org/report", "example.org", 0.25),
            ],
        ),
    ]
}

fn supports(part: usize, offset: usize) -> Vec<Value> {
    vec![
        support(part, offset, "Nico Williams scored first.", &[0], &[0.75]),
        support(part, offset, "Oyarzabal won it.", &[0, 1], &[0.5, 0.25]),
    ]
}

fn decode_unary(reply: Value) -> CompletionResponse {
    decode(&wire(), Mode::Unary, [frame(reply)]).expect("the reply decodes")
}

#[test]
fn unary_later_part_thought_and_streamed_grounding_cite_in_bytes() {
    let unary = finished(json!([{"text": ANSWER}]), grounding(supports(0, 0)));
    let response = decode_unary(unary.clone());
    let [text] = texts(&response)[..] else {
        panic!("one text block: {:?}", response.choice);
    };
    assert_eq!(cited(text), expected_grounding());
    let span = text
        .citations()
        .first()
        .and_then(|c| c.span.as_ref())
        .expect("a span");
    assert_eq!(span.range(), bytes_of("Nico")..bytes_of("Nico") + 27);

    // Segment of a later part counts from that part's start.
    let split = bytes_of("Nico");
    let later = decode_unary(finished(
        json!([{"text": &ANSWER[..split]}, {"text": &ANSWER[split..]}]),
        grounding(supports(1, split)),
    ));
    let [text] = texts(&later)[..] else {
        panic!("one text block: {:?}", later.choice);
    };
    assert_eq!(cited(text), expected_grounding());

    // Thought text is not cited; segment counts bytes of the answer part after it.
    let thought = decode_unary(finished(
        json!([{"text": "Spain won, I recall.", "thought": true}, {"text": ANSWER}]),
        grounding(supports(1, 0)),
    ));
    let [text] = texts(&thought)[..] else {
        panic!("one text block: {:?}", thought.choice);
    };
    assert_eq!(cited(text), expected_grounding());

    // Streamed reply agrees with unary.
    let (first, rest) = ANSWER.split_at(split);
    let (second, last) = rest.split_at(10);
    let streamed = [
        chunk(json!([{"text": first}]), json!({})),
        chunk(json!([{"text": second}]), json!({})),
        finished(json!([{"text": last}]), grounding(supports(0, 0))),
    ];
    let response =
        decode(&wire(), Mode::Streaming, streamed.clone().map(frame)).expect("stream decodes");
    let [text] = texts(&response)[..] else {
        panic!("one text block: {:?}", response.choice);
    };
    assert_eq!(cited(text), expected_grounding());
    assert_restated_agrees(&wire(), [frame(unary)], streamed.map(frame));
}

#[test]
fn grounding_borrows_closed_queued_and_open_answer_blocks() {
    let (first, rest) = ANSWER.split_at(bytes_of("Nico"));
    let (middle, last) = rest.split_at(bytes_of("Oyarzabal") - first.len());
    let mut claims = supports(0, 0);
    claims.insert(0, support(0, 0, "Spain won", &[0], &[0.75]));
    let streamed = [
        chunk(
            json!([{"text": first}, {"text": "checking", "thought": true}]),
            json!({}),
        ),
        finished(
            json!([{"text": middle}, {"text": "checking", "thought": true}, {"text": last}]),
            grounding(claims),
        ),
    ];
    let reply = decode(&wire(), Mode::Streaming, streamed.map(frame)).expect("stream decodes");
    let [first, middle, last] = texts(&reply)[..] else {
        panic!("three text blocks");
    };
    assert_eq!(
        cited(first).first().and_then(|(s, _)| s.as_deref()),
        Some("Spain won")
    );
    assert_eq!([cited(middle), cited(last)].concat(), expected_grounding());
}

#[test]
fn every_grounding_chunk_kind_names_its_source() {
    let text = "Nico Williams scored first.";
    let metadata = json!({"groundingMetadata": {
        "groundingChunks": [
            {"retrievedContext": {"documentName": "corpora/c/documents/d", "title": "Report", "text": "Williams scored in the 47th minute."}},
            {"maps": {"uri": "https://maps.example/p", "title": "Olympiastadion", "placeId": "places/p"}},
            {"x_rig_invented": {"uri": "https://example.net"}},
        ],
        "groundingSupports": [support(0, 0, text, &[0, 1, 2, 9], &[])],
    }});
    let response = decode_unary(finished(json!([{"text": ANSWER}]), metadata));
    let [block] = texts(&response)[..] else {
        panic!("one text block: {:?}", response.choice);
    };
    let document = Source::new(SourceLocation::Document {
        index: None,
        id: Some("corpora/c/documents/d".to_owned()),
        within: None,
    })
    .title("Report")
    .cited_text("Williams scored in the 47th minute.");
    let place = Source::new(SourceLocation::Url {
        url: "https://maps.example/p".to_owned(),
    })
    .title("Olympiastadion");
    assert_eq!(
        cited(block),
        vec![(Some(text.to_owned()), vec![document, place])]
    );
}

#[test]
fn a_segment_that_does_not_place_is_dropped() {
    let mut wrong = support(0, 0, "Oyarzabal won it.", &[0], &[0.5]);
    wrong["segment"]["text"] = json!("Morata won it.");
    let sourceless = support(0, 0, "Nico Williams scored first.", &[], &[]);
    let response = decode_unary(finished(
        json!([{"text": ANSWER}]),
        grounding(vec![wrong, sourceless]),
    ));
    assert!(
        texts(&response)
            .first()
            .is_some_and(|t| t.citations().is_empty())
    );
}

#[test]
fn recitation_sources_bad_endpoints_and_later_chunks() {
    let split = bytes_of("Nico");
    let quoted = "Oyarzabal won it.";
    let response = decode_unary(finished(
        json!([{"text": &ANSWER[..split]}, {"functionCall": {"name": "lookup", "args": {}}}, {"text": &ANSWER[split..]}]),
        json!({"citationMetadata": {
            "citationSources": [{"startIndex": bytes_of(quoted), "endIndex": bytes_of(quoted) + quoted.len(), "uri": "https://example.com/final", "license": "mit"}],
            "citations": [{"startIndex": 3, "endIndex": 9, "uri": "https://example.org/report", "title": "Report"}],
        }}),
    ));
    let [head, tail] = texts(&response)[..] else {
        panic!("two text blocks: {:?}", response.choice);
    };
    assert_eq!(
        cited(head),
        vec![(
            None,
            vec![
                Source::new(SourceLocation::Url {
                    url: "https://example.org/report".to_owned()
                })
                .title("Report")
            ]
        )]
    );
    assert_eq!(
        cited(tail),
        vec![(
            Some(quoted.to_owned()),
            vec![Source::new(SourceLocation::Url {
                url: "https://example.com/final".to_owned()
            })]
        )]
    );

    let uri = "https://example.org/report";
    let bad_ep = decode_unary(finished(
        json!([{"text": "xé", "thoughtSignature": "YQ=="}, {"text": "βy", "thoughtSignature": "Yg=="}]),
        json!({"citationMetadata": {"citationSources": [
            {"startIndex": 1, "endIndex": 7, "uri": uri},
            {"startIndex": 1, "endIndex": 4, "uri": uri},
            {"startIndex": 2, "endIndex": 5, "uri": uri},
            {"startIndex": -1, "endIndex": 5, "uri": uri},
            {"endIndex": 3, "uri": uri},
            {"startIndex": 3, "endIndex": 3, "uri": uri},
            {"startIndex": 6, "endIndex": 6, "uri": uri},
        ]}}),
    ));
    let [head, tail] = texts(&bad_ep)[..] else {
        panic!("two text blocks: {:?}", bad_ep.choice);
    };
    let source = Source::new(SourceLocation::Url { url: uri.into() });
    assert_eq!(cited(head), vec![(Some("xé".into()), vec![source.clone()])]);
    assert_eq!(
        cited(tail),
        vec![(Some(String::new()), vec![source.clone()])]
    );

    let streamed = [
        chunk(
            json!([{"text": "xé"}]),
            json!({"citationMetadata": {"citationSources": [
                {"startIndex": 1, "endIndex": 6, "uri": uri, "title": "Report"},
                {"startIndex": 5, "endIndex": 7, "uri": uri, "title": "Detail"},
            ]}}),
        ),
        chunk(
            json!([{"text": "checking", "thought": true}, {"text": "β"}, {"functionCall": {"name": "lookup", "args": {}}}]),
            json!({}),
        ),
        finished(json!([{"text": "z!"}]), json!({})),
    ];
    let later = decode(&wire(), Mode::Streaming, streamed.map(frame)).expect("stream decodes");
    let [first, middle, last] = texts(&later)[..] else {
        panic!("three text blocks: {:?}", later.choice);
    };
    let report = source.clone().title("Report");
    assert_eq!(cited(first), vec![(Some("é".into()), vec![report.clone()])]);
    assert_eq!(
        cited(middle),
        vec![(Some("β".into()), vec![report.clone()])]
    );
    assert_eq!(
        cited(last),
        vec![
            (Some("z".into()), vec![report]),
            (Some("z!".into()), vec![source.title("Detail")])
        ]
    );
}

#[test]
fn a_cited_turn_replays_its_parts_unchanged() {
    let parts = json!([{"text": ANSWER, "thoughtSignature": "c2ln"}]);
    let cited_reply = decode_unary(finished(parts.clone(), grounding(supports(0, 0))));
    let plain_reply = decode_unary(finished(parts.clone(), json!({})));
    assert_eq!(
        texts(&cited_reply).first().map(|t| t.citations().len()),
        Some(2)
    );
    assert_eq!(
        replayed_for(MODEL, &cited_reply),
        replayed_for(MODEL, &plain_reply)
    );
    assert_eq!(
        replayed_for(MODEL, &cited_reply).pointer("/contents/1/parts"),
        Some(&parts)
    );
}

#[test]
fn a_reversed_or_huge_range_is_dropped_without_panicking() {
    let huge = u64::MAX - 1;
    let ranges = [
        (
            json!({"partIndex": 0, "startIndex": 10, "endIndex": 5, "text": "Nico"}),
            json!({"startIndex": 10, "endIndex": 5, "uri": "https://example.com/final"}),
        ),
        (
            json!({"partIndex": 0, "startIndex": huge, "endIndex": u64::MAX, "text": "Nico"}),
            json!({"startIndex": 3, "endIndex": u64::MAX, "uri": "https://example.com/final"}),
        ),
        (
            json!({"partIndex": 0, "startIndex": 3, "endIndex": u64::MAX, "text": "Nico"}),
            json!({"startIndex": 0, "endIndex": u64::MAX, "uri": "https://example.com/final"}),
        ),
    ];
    for (segment, recitation) in ranges {
        for quoted in [true, false] {
            let mut segment = segment.clone();
            if !quoted {
                remove_preserving_order(segment.as_object_mut().expect("segment object"), "text");
            }
            let metadata = json!({
                "groundingMetadata": {
                    "groundingChunks": [{"web": {"uri": "https://example.com/final"}}],
                    "groundingSupports": [{"segment": segment, "groundingChunkIndices": [0]}],
                },
                "citationMetadata": {"citationSources": [recitation]},
            });
            for mode in [Mode::Unary, Mode::Streaming] {
                let response = decode(
                    &wire(),
                    mode,
                    [frame(finished(json!([{"text": ANSWER}]), metadata.clone()))],
                )
                .expect("decodes");
                for citation in texts(&response).first().expect("text").citations() {
                    let span = citation.span.as_ref().expect("a span");
                    assert!(span.range().end <= ANSWER.len(), "{segment} {span:?}");
                }
            }
        }
    }
}

#[test]
fn an_unquoted_streamed_segment_cites_the_whole_answers_bytes() {
    let segment = |text: &str| {
        let start = bytes_of(text);
        json!({"groundingMetadata": {
            "groundingChunks": [{"web": {"uri": "https://example.com/final", "title": "example.com"}}],
            "groundingSupports": [{"segment": {"partIndex": 0, "startIndex": start, "endIndex": start + text.len()}, "groundingChunkIndices": [0]}],
        }})
    };
    let quoted = "Spain won";
    let unary = finished(json!([{"text": ANSWER}]), segment(quoted));
    let (first, last) = ANSWER.split_at(bytes_of("Nico"));
    let streamed = [
        chunk(json!([{"text": first}]), json!({})),
        finished(json!([{"text": last}]), segment(quoted)),
    ];
    let response =
        decode(&wire(), Mode::Streaming, streamed.clone().map(frame)).expect("stream decodes");
    let [text] = texts(&response)[..] else {
        panic!("one text block: {:?}", response.choice);
    };
    let spans: Vec<_> = cited(text).into_iter().map(|(s, _)| s).collect();
    assert_eq!(spans, [Some(quoted.to_owned())]);
    assert_restated_agrees(&wire(), [frame(unary)], streamed.map(frame));
}

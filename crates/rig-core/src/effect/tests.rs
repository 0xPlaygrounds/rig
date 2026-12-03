use serde_json::json;

use super::*;
use crate::{
    completion::{AssistantContent, Usage},
    embeddings::Embedding,
    error::ErrorKind,
    tool::{ToolExecutionError, ToolOutput},
    vector_store::request::VectorSearchRequest,
};

fn round_trip<T>(value: &T) -> T
where
    T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_value(value).expect("serializes");
    let back: T = serde_json::from_value(json.clone()).expect("deserializes");
    assert_eq!(&back, value, "round trip through {json}");
    back
}

fn request() -> CompletionRequest {
    CompletionRequest::new("hi")
}

#[test]
fn effect_id_is_transparent_and_ordered() {
    let id = EffectId::from_raw(7);
    assert_eq!(serde_json::to_value(id).expect("serializes"), json!(7));
    assert!(EffectId::from_raw(1) < EffectId::from_raw(2));
    assert_eq!(id.to_string(), "effect:7");
}

#[test]
fn handler_key_is_a_transparent_string() {
    let key = HandlerKey::from("tool:add");
    assert_eq!(
        serde_json::to_value(&key).expect("serializes"),
        json!("tool:add")
    );
    assert_eq!(round_trip(&key).as_str(), "tool:add");
    assert_eq!(format!("{key:?}"), "HandlerKey(\"tool:add\")");
}

#[test]
fn a_key_is_read_by_its_grammar_and_written_back() {
    for (raw, owner, kind, label, generation) in [
        (
            "golden/tool:add#2",
            Some("golden"),
            Some("tool"),
            "add",
            Some(2),
        ),
        (
            "golden/model:default",
            Some("golden"),
            Some("model"),
            "default",
            None,
        ),
        (
            "golden/retrieve:tools#0",
            Some("golden"),
            Some("retrieve"),
            "tools",
            Some(0),
        ),
        ("host/note", Some("host"), None, "note", None),
        ("model:fast", None, Some("model"), "fast", None),
        ("tool:lookup#7", None, Some("tool"), "lookup", Some(7)),
        ("retrieve", None, None, "retrieve", None),
        ("not-a-model", None, None, "not-a-model", None),
    ] {
        let key = HandlerKey::from(raw);
        assert_eq!(key.owner(), owner, "{raw}: owner");
        assert_eq!(key.kind(), kind, "{raw}: kind");
        assert_eq!(key.label(), label, "{raw}: label");
        assert_eq!(key.generation(), generation, "{raw}: generation");
        let rebuilt =
            HandlerKey::from_parts(key.owner(), key.kind(), key.label(), key.generation());
        assert_eq!(rebuilt, key, "{raw}: round trip");
        assert_eq!(rebuilt.as_str(), raw);
    }
    // A generation is digits after the last `#`; anything else is label.
    let odd = HandlerKey::from("host/tool:a#b");
    assert_eq!(odd.label(), "a#b");
    assert_eq!(odd.generation(), None);
}

#[test]
fn a_built_key_reports_the_parts_of_its_text_not_of_its_inputs() {
    // Parts holding the grammar's own separators build a key whose text
    // reads differently: the accessors answer for the text, the only form a
    // key has once built, serialized or logged.
    let key = HandlerKey::from_parts(Some("a/b"), Some("c:d"), "e#1", None);
    assert_eq!(key.as_str(), "a/b/c:d:e#1");
    assert_eq!(key.owner(), Some("a"));
    assert_eq!(key.kind(), Some("b/c"));
    assert_eq!(key.label(), "d:e");
    assert_eq!(key.generation(), Some(1));
    let reread: HandlerKey = serde_json::from_value(serde_json::to_value(&key).unwrap()).unwrap();
    assert_eq!(
        (
            reread.owner(),
            reread.kind(),
            reread.label(),
            reread.generation()
        ),
        (key.owner(), key.kind(), key.label(), key.generation())
    );
    // A separator splits only between nonempty sides.
    let edge = HandlerKey::from("tool:#1");
    assert_eq!(
        (edge.kind(), edge.label(), edge.generation()),
        (None, "tool:", Some(1))
    );
    // Empty parts around a separator are not parts.
    for raw in ["/x", "x/", ":x", "x:"] {
        let key = HandlerKey::from(raw);
        assert_eq!(
            (key.owner(), key.kind(), key.label()),
            (None, None, raw),
            "{raw}"
        );
    }
}

#[test]
fn noncanonical_numeric_generations_preserve_the_key() {
    for suffix in ["00", "01", "0009", "18446744073709551616", "+1", "-1"] {
        let raw = format!("host/tool:a#{suffix}");
        let key = HandlerKey::from(raw.as_str());
        let rebuilt =
            HandlerKey::from_parts(key.owner(), key.kind(), key.label(), key.generation());
        assert_eq!(
            rebuilt.as_str(),
            raw,
            "a literal suffix must survive parsing"
        );
        assert_eq!(key.generation(), None);
        assert_eq!(key.label(), format!("a#{suffix}"));
    }
    let maximum = HandlerKey::from("tool:a#18446744073709551615");
    assert_eq!(maximum.generation(), Some(u64::MAX));
    assert_eq!(
        HandlerKey::from_parts(
            maximum.owner(),
            maximum.kind(),
            maximum.label(),
            maximum.generation()
        ),
        maximum
    );
}

#[test]
fn family_markers_name_their_family() {
    assert_eq!(family::Completion::FAMILY, EffectFamily::Completion);
    assert_eq!(family::Tool::FAMILY, EffectFamily::Tool);
    assert_eq!(family::Embed::FAMILY, EffectFamily::Embed);
    assert_eq!(family::Retrieve::FAMILY, EffectFamily::Retrieve);
}

#[test]
fn every_kind_round_trips_and_names_itself() {
    let kinds = vec![
        (
            EffectKind::Completion {
                request: request().into(),
                stream: true,
            },
            "completion",
            EffectFamily::Completion,
            true,
        ),
        (
            EffectKind::ToolCall {
                name: "add".into(),
                args: r#"{"a":1}"#.into(),
            },
            "tool_call",
            EffectFamily::Tool,
            false,
        ),
        (
            EffectKind::Embed {
                inputs: EmbedInputs::Texts(vec!["a".into()]),
            },
            "embed",
            EffectFamily::Embed,
            false,
        ),
        (
            EffectKind::Embed {
                inputs: EmbedInputs::Images(vec![vec![1, 2, 3]]),
            },
            "embed",
            EffectFamily::Embed,
            false,
        ),
        (
            EffectKind::Custom {
                kind: Arc::from("host:tick"),
                payload: json!({"frame": 3}),
            },
            "host:tick",
            EffectFamily::Custom,
            false,
        ),
    ];
    for (kind, name, family, streams) in kinds {
        assert_eq!(kind.name(), name);
        assert_eq!(kind.family(), family);
        assert_eq!(kind.streams(), streams);
        let json = serde_json::to_value(&kind).expect("serializes");
        let back: EffectKind = serde_json::from_value(json.clone()).expect("deserializes");
        assert_eq!(
            serde_json::to_value(&back).expect("serializes"),
            json,
            "kind round trip"
        );
    }
}

#[test]
fn retrieve_queries_round_trip() {
    let req = VectorSearchRequest::builder()
        .query("cats")
        .samples(3)
        .build();
    for query in [
        RetrieveQuery::TopN { req: req.clone() },
        RetrieveQuery::TopNIds { req },
    ] {
        let kind = EffectKind::Retrieve { query };
        let json = serde_json::to_value(&kind).expect("serializes");
        let back: EffectKind = serde_json::from_value(json.clone()).expect("deserializes");
        assert_eq!(
            serde_json::to_value(&back).expect("serializes"),
            json,
            "retrieve query round trip"
        );
        assert_eq!(back.family(), EffectFamily::Retrieve);
    }
}

#[test]
fn every_outcome_round_trips() {
    let tool_error = ToolExecutionError::new(crate::tool::ToolErrorKind::Timeout, "slow")
        .with_code("T1")
        .with_http_status(504)
        .with_model_feedback("try again");
    let outcomes = vec![
        (
            Answered::Completion(
                CompletionResponse::new(
                    vec![AssistantContent::text("hi")],
                    Usage::default(),
                    crate::message::Origin::new("test.api", "mock", ""),
                    serde_json::json!({}),
                )
                .into(),
            ),
            EffectFamily::Completion,
        ),
        (
            Answered::ToolResult {
                result: ToolResult::success(ToolOutput::json(json!({"sum": 3}))),
            },
            EffectFamily::Tool,
        ),
        (
            Answered::ToolResult {
                result: ToolResult::failed(tool_error),
            },
            EffectFamily::Tool,
        ),
        (
            Answered::ToolResult {
                result: ToolResult::failed(ToolExecutionError::refused("no")),
            },
            EffectFamily::Tool,
        ),
        (
            Answered::ToolResult {
                result: ToolResult::skipped("policy"),
            },
            EffectFamily::Tool,
        ),
        (
            Answered::Embeddings(EmbedOutputs::Texts(EmbeddingResponse {
                provider: "mock".into(),
                ..EmbeddingResponse::new(vec![Embedding {
                    document: "a".into(),
                    vec: vec![0.5, 0.25],
                }])
            })),
            EffectFamily::Embed,
        ),
        (
            Answered::Documents(RetrievedDocuments::Scored(vec![(
                0.9,
                "d1".into(),
                json!({"text": "cat"}),
            )])),
            EffectFamily::Retrieve,
        ),
        (
            Answered::Documents(RetrievedDocuments::Ids(vec![(0.9, "d1".into())])),
            EffectFamily::Retrieve,
        ),
        (
            Answered::Custom {
                payload: json!({"ok": true}),
            },
            EffectFamily::Custom,
        ),
    ];
    for (outcome, family) in outcomes {
        assert_eq!(outcome.family(), family);
        let json = serde_json::to_value(&outcome).expect("serializes");
        let back: Answered = serde_json::from_value(json.clone()).expect("deserializes");
        assert_eq!(
            serde_json::to_value(&back).expect("serializes"),
            json,
            "outcome round trip"
        );
    }
}

#[test]
fn tool_result_wire_form_keeps_status_and_error_fields_but_not_source() {
    let error = ToolExecutionError::new(crate::tool::ToolErrorKind::Provider, "boom")
        .with_source(std::io::Error::other("disk"))
        .with_retryable(true);
    let result = ToolResult::failed(error);
    let json = serde_json::to_value(&result).expect("serializes");
    assert_eq!(json["status"], json!("error"));
    assert_eq!(json["value"]["kind"], json!("provider"));
    assert_eq!(json["value"]["retryable"], json!(true));
    assert!(json["value"].get("source").is_none());
    let back: ToolResult = serde_json::from_value(json).expect("deserializes");
    let back_error = back.error().expect("still an error");
    assert_eq!(back_error.message(), "boom");
    assert_eq!(back_error.retryable(), Some(true));
    assert!(std::error::Error::source(back_error).is_none());
}

#[test]
fn tool_output_rejects_an_empty_wire_list() {
    let error = serde_json::from_value::<ToolOutput>(json!([])).expect_err("empty is rejected");
    assert!(error.to_string().contains("no content blocks"));
}

// ---- families know their shapes ----

#[test]
fn a_family_reports_another_familys_outcome_as_a_mismatch() {
    let report =
        family::Completion::unwrap(Answered::Documents(RetrievedDocuments::Ids(Vec::new())))
            .expect_err("not a completion");
    assert_eq!(report.kind, ErrorKind::Internal);
    assert!(
        report.message.contains("expected a completion outcome")
            && report.message.contains("retrieve"),
        "{}",
        report.message
    );
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AskUser {
    prompt: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Reply {
    text: String,
}

impl CustomEffect for AskUser {
    const KIND: &'static str = "test:ask_user";
    type Answer = Reply;
}

#[test]
fn a_custom_effect_travels_as_its_declared_kind_and_answer() {
    let kind = family::Custom::<AskUser>::wrap(AskUser {
        prompt: "name?".into(),
    })
    .expect("a request has a wire form");
    match &kind {
        EffectKind::Custom { kind, payload } => {
            assert_eq!(&**kind, AskUser::KIND);
            assert_eq!(payload, &json!({"prompt": "name?"}));
        }
        other => panic!("expected a custom kind, got {other:?}"),
    }
    let answer = family::Custom::<AskUser>::unwrap(Answered::Custom {
        payload: json!({"text": "Ada"}),
    })
    .expect("the declared answer");
    assert_eq!(answer, Reply { text: "Ada".into() });

    let report = family::Custom::<AskUser>::unwrap(Answered::Custom {
        payload: json!({"nope": 1}),
    })
    .expect_err("not a Reply");
    assert_eq!(report.kind, ErrorKind::Internal);
    assert!(report.message.contains(AskUser::KIND), "{}", report.message);

    let report =
        family::Custom::<AskUser>::unwrap(Answered::Documents(RetrievedDocuments::Ids(Vec::new())))
            .expect_err("another family");
    assert!(
        report.message.contains("expected a custom outcome"),
        "{}",
        report.message
    );

    // The marker is `Copy` for any `E`.
    fn copy<T: Copy>() {}
    copy::<family::Custom<AskUser>>();
}

/// A custom effect whose `Serialize` fails.
#[derive(Debug, Deserialize)]
struct Unserializable;

impl Serialize for Unserializable {
    fn serialize<S: serde::Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("no wire form"))
    }
}

impl CustomEffect for Unserializable {
    const KIND: &'static str = "test:unserializable";
    type Answer = serde_json::Value;
}

/// A custom effect that does not serialize has no wire form: the wrap is
/// a `Request` report naming the kind and the serde error, never a
/// dispatch carrying the error as its payload.
#[test]
fn a_custom_effect_that_does_not_serialize_is_refused_at_wrap() {
    let report = family::Custom::<Unserializable>::wrap(Unserializable).expect_err("no wire form");
    assert_eq!(report.kind, ErrorKind::Request);
    assert!(
        report.message.contains("test:unserializable") && report.message.contains("no wire form"),
        "{report:?}"
    );
}

// ---- the effect row ----

fn descriptor(key: &str, family: FamilyDescriptor) -> HandlerDescriptor {
    HandlerDescriptor {
        key: HandlerKey::from(key),
        family,
        layers: Vec::new(),
    }
}

/// A row is a subset of a handler table when every key it names is served
/// as the family it needs; the first gap names the key, the family needed
/// and what serves it instead.
#[test]
fn a_row_is_checked_against_a_handler_table_and_names_its_first_gap() {
    let row: EffectRow = [
        (
            HandlerKey::from("a/model:default"),
            EffectFamily::Completion,
        ),
        (HandlerKey::from("a/tool:add#0"), EffectFamily::Tool),
    ]
    .into_iter()
    .collect();
    let served = vec![
        descriptor(
            "a/model:default",
            FamilyDescriptor::Completion {
                model: ModelRef::new("m"),
                capabilities: ProviderCapabilities::default(),
            },
        ),
        descriptor(
            "a/tool:add#0",
            FamilyDescriptor::Tool {
                name: "add".into(),
                description: String::new(),
                parameters: json!({}),
                embedding: None,
            },
        ),
        descriptor("host/note", FamilyDescriptor::Custom { kind: "n".into() }),
    ];
    assert_eq!(row.is_subset_of(&served), Ok(()));
    let gap = row
        .is_subset_of(&served[..1])
        .expect_err("the tool is not served");
    assert_eq!(gap.key, HandlerKey::from("a/tool:add#0"));
    assert_eq!(gap.needed, EffectFamily::Tool);
    assert_eq!(gap.served, None);
    assert_eq!(gap.to_string(), "`a/tool:add#0` (tool_call) is not served");
    let wrong = vec![descriptor("a/model:default", FamilyDescriptor::Retrieve {})];
    let gap = row
        .is_subset_of(&wrong)
        .expect_err("served as another family");
    assert_eq!(gap.served, Some(EffectFamily::Retrieve));
    assert_eq!(
        gap.to_string(),
        "`a/model:default` is needed as completion but served as retrieve"
    );
}

/// A diff names what the other row lacks, what it has extra, and the keys
/// both name as different families, in key order.
#[test]
fn a_row_diff_names_every_difference() {
    let this: EffectRow = [
        (HandlerKey::from("a"), EffectFamily::Completion),
        (HandlerKey::from("b"), EffectFamily::Tool),
    ]
    .into_iter()
    .collect();
    let other: EffectRow = [
        (HandlerKey::from("b"), EffectFamily::Retrieve),
        (HandlerKey::from("c"), EffectFamily::Retrieve),
    ]
    .into_iter()
    .collect();
    let diffs: Vec<String> = this.diff(&other).iter().map(ToString::to_string).collect();
    assert_eq!(
        diffs,
        [
            "`a` (completion) is missing",
            "`b` is tool_call here and retrieve there",
            "`c` (retrieve) is extra",
        ]
    );
    assert!(this.diff(&this).is_empty());
    let wire = serde_json::to_value(&this).expect("serializes");
    assert_eq!(wire, json!({ "a": "completion", "b": "tool" }));
}

/// A record leaves out what it does not know, so one from before the times,
/// purpose, turn, review, disposition and decider reads back as a plain
/// handler run; set, they travel.
#[test]
fn a_record_carries_its_purpose_turn_times_review_disposition_and_decider_when_set() {
    let outcome = Ok(Answered::ToolResult {
        result: ToolResult::success(ToolOutput::text("raw")),
    });
    let mut record = EffectRecord::new(
        EffectId::from_raw(1),
        tool_key("add"),
        EffectKind::ToolCall {
            name: "add".into(),
            args: "{}".into(),
        },
        outcome,
    );
    let plain = serde_json::to_value(&record).expect("serializes");
    for left_out in [
        "purpose",
        "turn",
        "started_ms",
        "first_item_ms",
        "finished_ms",
        "reviewed",
        "disposition",
        "decided_by",
    ] {
        assert!(plain.get(left_out).is_none(), "{left_out} in {plain}");
    }
    let read: EffectRecord = serde_json::from_value(plain).expect("reads back");
    assert_eq!(read.disposition, Disposition::Ran);
    assert_eq!(read.decided_by, None);

    record.purpose = Some("summary".into());
    record.turn = Some(3);
    (record.started_ms, record.finished_ms) = (Some(1), Some(2));
    record.reviewed = Some(Err(ErrorReport::new(ErrorKind::Internal, "redacted")));
    record.disposition = Disposition::AnsweredWhileRunning;
    record.decided_by = Some(Decider::plugin("protected-paths"));
    let wire = serde_json::to_value(&record).expect("serializes");
    let disposition = wire.get("disposition");
    assert_eq!(disposition, Some(&json!("answered_while_running")));
    let read: EffectRecord = serde_json::from_value(wire.clone()).expect("reads back");
    assert_eq!(serde_json::to_value(&read).expect("serializes"), wire);
    assert_eq!(read.purpose.as_deref(), Some("summary"));
    assert_eq!((wire.get("turn"), read.turn), (Some(&json!(3)), Some(3)));
    let decider = wire.get("decided_by");
    assert_eq!(decider, Some(&json!({ "plugin": "protected-paths" })));
    let person = serde_json::to_value(Decider::Person).expect("serializes");
    assert_eq!(person, json!("person"));
}

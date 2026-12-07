//! The provider-options layer and typed reply extras, through a test-only
//! extension for a fake provider with two routes, `fake.chat` and
//! `fake.responses`.

use super::*;
use crate::completion::options::{
    BaseInput, Mapping, OptionFields, OptionMap, RawAt, check, param, request_params,
};
use crate::completion::{
    CompletionRequest, CompletionResponse, OnUnsupported, ReplayTarget, Usage, message::Origin,
};
use serde_json::json;

/// The fake provider's marker.
struct Fake;

/// Another provider, whose entry the fake wire never reads.
struct Other;

#[derive(Clone, Debug, Default, Serialize)]
struct Shared {
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<bool>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct Chat {
    #[serde(skip_serializing_if = "Option::is_none")]
    logit_bias: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct Responses {
    #[serde(skip_serializing_if = "Option::is_none")]
    truncation: Option<String>,
}

/// The fake provider's options: one shared section and one per route. The
/// chat route cannot store a conversation.
#[derive(Clone, Debug, Default, Serialize)]
struct FakeOptions {
    #[serde(rename = "*")]
    shared: Shared,
    #[serde(rename = "fake.chat")]
    chat: Chat,
    #[serde(rename = "fake.responses")]
    responses: Responses,
}

#[derive(Debug, Default, PartialEq, Deserialize)]
struct FakeExtras {
    route: String,
    cost: Option<f64>,
}

impl ReplyExtras for FakeExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            route: api.as_str().to_owned(),
            cost: Option::<f64>::deserialize(raw.get("cost").unwrap_or(&Value::Null))?,
        })
    }
}

impl ProviderExtension for Fake {
    const PROVIDER: &'static str = "fake";
    type Options = FakeOptions;
    type Extras = FakeExtras;
}

impl ProviderExtension for Other {
    const PROVIDER: &'static str = "other";
    type Options = FakeOptions;
    type Extras = FakeExtras;
}

/// A fake wire on `api`: `top_p` sent under `sampling`, every other option
/// refused. The chat route cannot store a conversation or take a bias.
#[derive(Debug)]
struct Wire(&'static str);

impl ReplayTarget for Wire {
    fn api(&self) -> Api {
        Api::from_static(self.0)
    }

    fn provider(&self) -> &str {
        "fake"
    }

    fn model(&self) -> &str {
        "fake-1"
    }

    fn accepts(&self, _model: &str) -> crate::completion::Accepts {
        crate::completion::Accepts::ALL
    }

    fn refused_fields(
        &self,
        _request: &CompletionRequest,
        _fields: &Map<String, Value>,
    ) -> Vec<(&'static str, String)> {
        match self.0 {
            "fake.chat" => vec![
                ("store", "the chat route stores nothing".to_owned()),
                ("logit_bias", "the chat model takes no bias".to_owned()),
            ],
            _ => Vec::new(),
        }
    }

    fn map_options(&self, _request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
        let OptionFields {
            reasoning,
            cache,
            service_tier,
            verbosity,
            parallel_tool_calls,
            top_p,
            seed,
            stop,
            cache_key,
        } = fields;
        OptionMap {
            reasoning: Mapping::of(reasoning, |_| no()),
            cache: Mapping::of(cache, |_| no()),
            service_tier: Mapping::of(service_tier, |_| no()),
            verbosity: Mapping::of(verbosity, |_| no()),
            parallel_tool_calls: Mapping::of(parallel_tool_calls, |_| no()),
            top_p: Mapping::of(top_p, |p| Mapping::Send(json!({"sampling": {"top_p": p}}))),
            seed: Mapping::of(seed, |_| no()),
            stop: Mapping::of_stop(stop, |_| no()),
            cache_key: Mapping::unrouted(cache_key),
        }
    }
}

fn no() -> Mapping {
    Mapping::unsupported("not on the fake wire")
}

const CHAT: Wire = Wire("fake.chat");
const RESPONSES: Wire = Wire("fake.responses");

fn base(_: &mut BaseInput<'_>) -> Result<Map<String, Value>, crate::error::EncodeError> {
    Ok(Map::from_iter([(
        "sampling".to_owned(),
        json!({"temperature": 0.5}),
    )]))
}

fn options(top_k: u32) -> FakeOptions {
    FakeOptions {
        shared: Shared {
            top_k: Some(top_k),
            ..Shared::default()
        },
        ..FakeOptions::default()
    }
}

fn provider_options(options: &FakeOptions) -> ProviderOptions {
    ProviderOptions::new()
        .with::<Fake>(options)
        .unwrap_or_else(|error| panic!("{error}"))
}

fn request(options: &FakeOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(provider_options(options))
}

/// `value`, an object, as a map.
fn sections(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        other => panic!("an object: {other}"),
    }
}

fn body(target: &Wire, request: &CompletionRequest, raw_at: RawAt) -> Map<String, Value> {
    let body = request_params(target, request, base, raw_at, &[])
        .unwrap_or_else(|error| panic!("{error}"));
    sections(serde_json::to_value(&body).unwrap_or_default())
}

#[test]
fn an_entry_is_keyed_by_the_provider_and_holds_its_sections() {
    let set = provider_options(&options(4));
    assert!(set.contains::<Fake>());
    assert!(!set.contains::<Other>());
    assert_eq!(
        set.get::<Fake>(),
        Some(&sections(json!({"*": {"top_k": 4}})))
    );
    assert_eq!(set.get::<Other>(), None);
    let mut set = set;
    set.remove::<Fake>();
    assert!(set.is_empty());
}

#[test]
fn options_that_write_nothing_leave_no_entry() {
    let set = provider_options(&FakeOptions::default());
    assert!(set.is_empty());
    // Nor do they take a section out of an entry.
    let mut kept = provider_options(&options(4));
    kept.insert::<Fake>(&FakeOptions::default())
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(kept, provider_options(&options(4)));
    let request = CompletionRequest::new("hi").provider_options(set);
    let value = serde_json::to_value(&request).unwrap_or_default();
    assert!(value.get("provider_options").is_none(), "{value}");
}

#[test]
fn options_must_be_an_object_of_object_sections() {
    #[derive(Default, Serialize)]
    struct Flat {
        top_k: u32,
    }
    struct Bad;
    impl ProviderExtension for Bad {
        const PROVIDER: &'static str = "bad";
        type Options = Flat;
        type Extras = FakeExtras;
    }
    let error = ProviderOptions::new().with::<Bad>(&Flat { top_k: 1 });
    assert!(
        matches!(error, Err(OptionsError::NotSections { provider: "bad" })),
        "{error:?}"
    );
    let parsed = serde_json::from_value::<ProviderOptions>(json!({"fake": {"*": 1}}));
    assert!(parsed.is_err());
}

#[test]
fn the_serialized_form_is_the_sections_and_reads_back() {
    let request = request(&options(4));
    let value = serde_json::to_value(&request).unwrap_or_default();
    assert_eq!(
        value.get("provider_options"),
        Some(&json!({"fake": {"*": {"top_k": 4}}}))
    );
    let back = serde_json::from_value::<CompletionRequest>(value)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(back.provider_options, request.provider_options);
}

#[test]
fn the_layer_sits_between_the_mapped_options_and_additional_params() {
    let mut request = request(&FakeOptions {
        shared: Shared {
            sampling: Some(json!({"top_p": 0.7, "top_k": 3, "min_p": 0.1})),
            ..Shared::default()
        },
        ..FakeOptions::default()
    })
    .top_p(0.5);
    request.additional_params = Some(json!({"sampling": {"top_k": 9}}));
    let body = body(&RESPONSES, &request, RawAt::Top);
    assert_eq!(
        body.get("sampling"),
        Some(&json!({"temperature": 0.5, "top_p": 0.7, "top_k": 9, "min_p": 0.1}))
    );
}

#[test]
fn the_layer_is_top_level_wherever_the_raw_layer_goes() {
    let mut request = request(&options(4));
    request.additional_params = Some(json!({"top_k": 9}));
    let body = body(
        &RESPONSES,
        &request,
        RawAt::Under("/additionalModelRequestFields"),
    );
    assert_eq!(body.get("top_k"), Some(&json!(4)));
    assert_eq!(
        body.get("additionalModelRequestFields"),
        Some(&json!({"top_k": 9}))
    );
}

#[test]
fn the_route_section_beats_the_shared_one_and_another_route_is_skipped() {
    let request = request(&FakeOptions {
        shared: Shared {
            top_k: Some(4),
            ..Shared::default()
        },
        chat: Chat {
            top_k: Some(8),
            ..Chat::default()
        },
        responses: Responses {
            truncation: Some("auto".to_owned()),
        },
    });
    let chat = body(&CHAT, &request, RawAt::Top);
    assert_eq!(chat.get("top_k"), Some(&json!(8)));
    assert_eq!(chat.get("truncation"), None);

    let capture = crate::test_utils::TraceCapture::default();
    let responses = tracing::subscriber::with_default(capture.subscriber(), || {
        body(&RESPONSES, &request, RawAt::Top)
    });
    assert_eq!(responses.get("top_k"), Some(&json!(4)));
    assert_eq!(responses.get("truncation"), Some(&json!("auto")));
    let skipped = capture
        .events()
        .into_iter()
        .filter(|event| event.level == tracing::Level::DEBUG)
        .filter(|event| event.fields.get("section") == Some(&json!("fake.chat")))
        .count();
    assert_eq!(skipped, 1);
    assert!(capture.warnings().is_empty(), "{:?}", capture.warnings());
}

#[test]
fn a_wire_reads_only_its_own_providers_entry() {
    let request = CompletionRequest::new("hi").provider_options(
        ProviderOptions::new()
            .with::<Other>(&options(4))
            .unwrap_or_else(|error| panic!("{error}")),
    );
    let body = body(&RESPONSES, &request, RawAt::Top);
    assert_eq!(body.get("top_k"), None);
}

#[test]
fn a_refused_field_is_named_by_provider_section_and_field() {
    let request = request(&FakeOptions {
        shared: Shared {
            store: Some(true),
            ..Shared::default()
        },
        ..FakeOptions::default()
    });
    let error = request_params(&CHAT, &request, base, RawAt::Top, &[])
        .expect_err("the chat route refuses store");
    let refused = error.unsupported_option().cloned();
    assert_eq!(
        refused.as_ref().map(|refused| refused.option.as_ref()),
        Some("fake.*.store")
    );
    assert_eq!(
        refused.as_ref().map(|refused| refused.provider.as_str()),
        Some("fake")
    );
    assert_eq!(
        refused.map(|refused| refused.reason),
        Some("the chat route stores nothing".to_owned())
    );
    // The other route sends it.
    assert_eq!(
        body(&RESPONSES, &request, RawAt::Top).get("store"),
        Some(&json!(true))
    );
    // A refusal of a field that is not set reports nothing.
    assert!(body(&CHAT, &self::request(&options(4)), RawAt::Top).contains_key("top_k"));
}

#[test]
fn a_refused_route_field_names_its_route_section() {
    let request = request(&FakeOptions {
        chat: Chat {
            logit_bias: Some(json!({"42": 1})),
            ..Chat::default()
        },
        ..FakeOptions::default()
    });
    let error = request_params(&CHAT, &request, base, RawAt::Top, &[])
        .expect_err("the chat model refuses logit_bias");
    assert_eq!(
        error
            .unsupported_option()
            .map(|refused| refused.option.to_string()),
        Some("fake.fake.chat.logit_bias".to_owned())
    );
}

#[test]
fn under_ignore_a_refused_field_is_warned_once_and_not_sent() {
    let mut request = request(&FakeOptions {
        shared: Shared {
            store: Some(true),
            top_k: Some(4),
            ..Shared::default()
        },
        ..FakeOptions::default()
    })
    .on_unsupported(OnUnsupported::Ignore);
    let capture = crate::test_utils::TraceCapture::default();
    let body = tracing::subscriber::with_default(capture.subscriber(), || {
        check(&CHAT, &mut request).unwrap_or_else(|error| panic!("{error}"));
        body(&CHAT, &request, RawAt::Top)
    });
    assert_eq!(body.get("store"), None);
    assert_eq!(body.get("top_k"), Some(&json!(4)));
    let warnings = capture.warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("option=fake.*.store"), "{warnings:?}");
    // `check` took it out of the request, so the encode reports nothing.
    assert_eq!(
        request.provider_options.get::<Fake>(),
        Some(&sections(json!({"*": {"top_k": 4}})))
    );

    // `request_params` alone skips it too.
    let unchecked = self::request(&FakeOptions {
        shared: Shared {
            store: Some(true),
            ..Shared::default()
        },
        ..FakeOptions::default()
    })
    .on_unsupported(OnUnsupported::Ignore);
    assert_eq!(self::body(&CHAT, &unchecked, RawAt::Top).get("store"), None);
}

/// `request` after a serde round trip.
fn round_trip(request: &CompletionRequest) -> CompletionRequest {
    let value = serde_json::to_value(request).unwrap_or_else(|error| panic!("{error}"));
    serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
}

/// The entries are plain data, so the wire refuses the same fields of a
/// request that went through serde, under either policy.
#[test]
fn a_deserialized_entry_is_refused_as_the_original_is() {
    let request = request(&FakeOptions {
        shared: Shared {
            store: Some(true),
            top_k: Some(4),
            ..Shared::default()
        },
        ..FakeOptions::default()
    });
    let back = round_trip(&request);
    let refusal = |request: &CompletionRequest| {
        request_params(&CHAT, request, base, RawAt::Top, &[])
            .err()
            .and_then(|error| error.unsupported_option().cloned())
    };
    assert_eq!(
        refusal(&back).map(|refused| (refused.option.into_owned(), refused.reason)),
        Some((
            "fake.*.store".to_owned(),
            "the chat route stores nothing".to_owned()
        ))
    );
    assert_eq!(refusal(&back), refusal(&request));

    let mut ignored = [request, back].map(|request| request.on_unsupported(OnUnsupported::Ignore));
    for request in &mut ignored {
        check(&CHAT, request).unwrap_or_else(|error| panic!("{error}"));
    }
    let [request, back] = ignored;
    assert_eq!(back.provider_options, request.provider_options);
    let sent = body(&CHAT, &back, RawAt::Top);
    assert_eq!(sent.get("store"), None);
    assert_eq!(sent, body(&CHAT, &request, RawAt::Top));
}

/// `check` under `Ignore` leaves no empty section and no empty entry
/// behind, so what it leaves reads back from serde as itself.
#[test]
fn a_check_that_strips_the_last_field_leaves_what_serde_reads_back() {
    let stored = FakeOptions {
        shared: Shared {
            store: Some(true),
            ..Shared::default()
        },
        ..FakeOptions::default()
    };
    let mut only = request(&stored).on_unsupported(OnUnsupported::Ignore);
    check(&CHAT, &mut only).unwrap_or_else(|error| panic!("{error}"));
    assert!(!only.provider_options.contains::<Fake>());
    assert!(only.provider_options.is_empty());
    assert_eq!(round_trip(&only).provider_options, only.provider_options);

    // The emptied section goes and its sibling stays.
    let mut sibling = request(&FakeOptions {
        responses: Responses {
            truncation: Some("auto".to_owned()),
        },
        ..stored
    })
    .on_unsupported(OnUnsupported::Ignore);
    check(&CHAT, &mut sibling).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        sibling.provider_options.get::<Fake>(),
        Some(&sections(json!({"fake.responses": {"truncation": "auto"}})))
    );
    assert_eq!(
        round_trip(&sibling).provider_options,
        sibling.provider_options
    );
}

#[test]
fn param_reads_the_provider_layer_under_the_raw_one() {
    let mut request = request(&FakeOptions {
        shared: Shared {
            store: Some(true),
            top_k: Some(4),
            ..Shared::default()
        },
        ..FakeOptions::default()
    })
    .top_p(0.5);
    assert_eq!(param(&RESPONSES, &request, "top_k"), Some(json!(4)));
    assert_eq!(param(&RESPONSES, &request, "store"), Some(json!(true)));
    assert_eq!(
        param(&RESPONSES, &request, "sampling"),
        Some(json!({"top_p": 0.5}))
    );
    // A field the route refuses adds nothing.
    assert_eq!(param(&CHAT, &request, "store"), None);
    request.additional_params = Some(json!({"top_k": 9}));
    assert_eq!(param(&RESPONSES, &request, "top_k"), Some(json!(9)));
}

#[test]
fn the_base_builder_sees_the_provider_layer() {
    let request = request(&options(4));
    let body = request_params(
        &RESPONSES,
        &request,
        |input| {
            Ok(Map::from_iter([(
                "seen".to_owned(),
                input.param("top_k").cloned().unwrap_or(Value::Null),
            )]))
        },
        RawAt::Top,
        &[],
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body.get("seen"), Some(&json!(4)));
}

#[test]
fn a_runs_section_replaces_the_agents_and_keeps_its_other_sections() {
    let agent = ProviderOptions::new()
        .with::<Fake>(&FakeOptions {
            shared: Shared {
                store: Some(true),
                top_k: Some(4),
                ..Shared::default()
            },
            ..FakeOptions::default()
        })
        .and_then(|set| set.with::<Other>(&options(5)))
        .unwrap_or_else(|error| panic!("{error}"));
    let truncation = ProviderOptions::new().set::<Fake>(|mut o| {
        o.responses.truncation = Some("auto".to_owned());
        o
    });
    // A section the run does not name survives beside the one it adds.
    let resolved = agent.clone().overlay(&truncation);
    assert_eq!(
        resolved.get::<Fake>(),
        Some(&sections(json!({
            "*": {"top_k": 4, "store": true},
            "fake.responses": {"truncation": "auto"},
        })))
    );
    assert_eq!(resolved.get::<Other>(), agent.get::<Other>());
    // The wire's refusal reads the overlaid data.
    let request = CompletionRequest::new("hi").provider_options(resolved.clone());
    assert!(request_params(&CHAT, &request, base, RawAt::Top, &[]).is_err());
    // A section the run names replaces the agent's whole, not field by field.
    let run = provider_options(&options(9));
    assert_eq!(
        resolved.overlay(&run).get::<Fake>(),
        Some(&sections(json!({
            "*": {"top_k": 9},
            "fake.responses": {"truncation": "auto"},
        })))
    );
}

/// Overlaying is a monoid: the empty options are its identity and grouping
/// does not matter, a failed entry included, and it commutes with serde.
#[test]
fn overlay_is_associative_with_the_empty_options_as_identity() {
    let shared = provider_options(&options(4));
    let route = ProviderOptions::new().set::<Fake>(|mut o| {
        o.chat.top_k = Some(8);
        o
    });
    let other = ProviderOptions::new()
        .with::<Other>(&options(5))
        .unwrap_or_else(|error| panic!("{error}"));
    let replaced = provider_options(&options(9));
    let failed = ProviderOptions::new().set::<BrokenExt>(|o| o);
    let scalar = ProviderOptions::new().set::<ScalarExt>(|o| o);
    let empty = ProviderOptions::new();
    let all = [&shared, &route, &other, &replaced, &failed, &scalar, &empty];
    for a in all {
        assert_eq!(&a.clone().overlay(&empty), a);
        assert_eq!(&empty.clone().overlay(a), a);
        for b in all {
            for c in all {
                assert_eq!(
                    a.clone().overlay(b).overlay(c),
                    a.clone().overlay(&b.clone().overlay(c)),
                    "{a:?} {b:?} {c:?}"
                );
            }
        }
    }
    // A failed entry stays whichever side it is on.
    let message = failed.failure().map(ToString::to_string);
    assert!(message.is_some());
    for sticky in [
        shared.clone().overlay(&failed).overlay(&route),
        failed.clone().overlay(&shared),
    ] {
        assert_eq!(sticky.failure().map(ToString::to_string), message);
        assert_eq!(sticky.get::<Fake>(), None);
    }
    // Of two failures for one provider, the earlier is kept.
    assert_ne!(failed, scalar);
    assert_eq!(failed.clone().overlay(&scalar), failed);
    assert_eq!(scalar.clone().overlay(&failed), scalar);

    let through_serde = |options: &ProviderOptions| -> ProviderOptions {
        let value = serde_json::to_value(options).unwrap_or_else(|error| panic!("{error}"));
        serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
    };
    assert_eq!(
        through_serde(&shared.clone().overlay(&route)),
        through_serde(&shared).overlay(&through_serde(&route))
    );
}

fn reply(provider: &str, raw: Value) -> CompletionResponse {
    CompletionResponse::new(
        Vec::new(),
        Usage::new(),
        Origin::new("fake.responses", provider, "fake-1"),
        raw,
    )
}

#[test]
fn extras_are_read_only_from_the_providers_own_reply() {
    let reply = reply("fake", json!({"cost": 0.25}));
    let extras = reply
        .extras::<Fake>()
        .map(|extras| extras.unwrap_or_else(|error| panic!("{error}")));
    assert_eq!(
        extras,
        Some(FakeExtras {
            route: "fake.responses".to_owned(),
            cost: Some(0.25),
        })
    );
    assert!(reply.extras::<Other>().is_none());
}

#[test]
fn extras_of_the_wrong_shape_are_an_error() {
    let reply = reply("fake", json!({"cost": "free"}));
    assert!(matches!(reply.extras::<Fake>(), Some(Err(_))));
}

#[test]
fn lossy_extras_are_the_view_or_the_empty_one() {
    let own = reply("fake", json!({"cost": 0.25}));
    assert_eq!(
        own.extras_lossy::<Fake>(),
        FakeExtras {
            route: "fake.responses".to_owned(),
            cost: Some(0.25),
        }
    );
    assert_eq!(own.extras_lossy::<Other>(), FakeExtras::default());

    let capture = crate::test_utils::TraceCapture::default();
    let wrong = reply("fake", json!({"cost": "free"}));
    let extras =
        tracing::subscriber::with_default(capture.subscriber(), || wrong.extras_lossy::<Fake>());
    assert_eq!(extras, FakeExtras::default());
    let logged = capture
        .events()
        .into_iter()
        .filter(|event| event.level == tracing::Level::DEBUG)
        .filter(|event| event.fields.get("provider") == Some(&json!("fake")))
        .count();
    assert_eq!(logged, 1);
}

/// A request and what carries one stay unwind safe with provider options
/// in them, a failed entry's error included.
#[test]
fn requests_stay_unwind_safe() {
    fn unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
    unwind_safe::<ProviderOptions>();
    unwind_safe::<CompletionRequest>();
    unwind_safe::<crate::effect::EffectKind>();
    unwind_safe::<crate::serve::BeforeServe>();
}

/// `FakeOptions` with `top_k` in the shared section.
fn top_k(top_k: u32) -> impl FnOnce(FakeOptions) -> FakeOptions {
    move |mut o| {
        o.shared.top_k = Some(top_k);
        o
    }
}

#[test]
fn set_stores_the_sections_under_the_named_provider_as_with_does() {
    let typed = FakeOptions {
        shared: Shared {
            store: Some(true),
            ..Shared::default()
        },
        ..options(4)
    };
    let set = ProviderOptions::new().set::<Fake>(|_| typed.clone());
    assert_eq!(set, provider_options(&typed));
    assert_eq!(
        serde_json::to_value(&set).unwrap_or_else(|error| panic!("{error}")),
        serde_json::to_value(provider_options(&typed)).unwrap_or_else(|error| panic!("{error}"))
    );
    // The same options type stored for another provider lands under its key.
    let other = ProviderOptions::new().set::<Other>(top_k(1));
    assert!(other.contains::<Other>());
    assert!(!other.contains::<Fake>());
    // Another provider's entry is kept; a section set again is replaced,
    // and one set beside it is kept.
    let set = other
        .set::<Fake>(top_k(2))
        .set::<Fake>(top_k(3))
        .set::<Fake>(|mut o| {
            o.responses.truncation = Some("auto".to_owned());
            o
        });
    assert_eq!(
        set.get::<Other>(),
        Some(&sections(json!({"*": {"top_k": 1}})))
    );
    assert_eq!(
        set.get::<Fake>(),
        Some(&sections(json!({
            "*": {"top_k": 3},
            "fake.responses": {"truncation": "auto"},
        })))
    );
    // Options that write nothing change nothing.
    assert_eq!(set.clone().set::<Fake>(|o| o), set);
}

#[test]
fn provider_option_on_a_request_equals_the_long_form() {
    let short = CompletionRequest::new("hi")
        .provider_option::<Fake>(top_k(7))
        .provider_option::<Fake>(top_k(4));
    let long = request(&options(4));
    assert_eq!(short.provider_options, long.provider_options);
    assert_eq!(
        serde_json::to_value(&short).unwrap_or_else(|error| panic!("{error}")),
        serde_json::to_value(&long).unwrap_or_else(|error| panic!("{error}"))
    );
    assert_eq!(
        body(&RESPONSES, &short, RawAt::Top),
        body(&RESPONSES, &long, RawAt::Top)
    );
}

/// On a request `provider_options` replaces every entry, so it drops an
/// earlier `provider_option`; a later `provider_option` adds its entry on top.
#[test]
fn provider_option_and_provider_options_apply_in_order() {
    let other = ProviderOptions::new()
        .with::<Other>(&options(1))
        .unwrap_or_else(|error| panic!("{error}"));
    let before = CompletionRequest::new("hi")
        .provider_option::<Fake>(top_k(4))
        .provider_options(other.clone());
    assert_eq!(before.provider_options, other);
    assert!(!before.provider_options.contains::<Fake>());
    let after = CompletionRequest::new("hi")
        .provider_options(other.clone())
        .provider_option::<Fake>(top_k(4));
    assert_eq!(after.provider_options, other.set::<Fake>(top_k(4)));
    assert!(after.provider_options.contains::<Fake>());
    assert!(after.provider_options.contains::<Other>());
}

/// Options whose `Serialize` fails.
#[derive(Default)]
struct Broken;

impl Serialize for Broken {
    fn serialize<S: Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("broken on purpose"))
    }
}

struct BrokenExt;

impl ProviderExtension for BrokenExt {
    const PROVIDER: &'static str = "fake";
    type Options = Broken;
    type Extras = FakeExtras;
}

/// Options that serialize to a number, not to sections: another failure
/// for the provider [`BrokenExt`] fails.
#[derive(Default, Serialize)]
struct Scalar(u32);

struct ScalarExt;

impl ProviderExtension for ScalarExt {
    const PROVIDER: &'static str = "fake";
    type Options = Scalar;
    type Extras = FakeExtras;
}

#[test]
fn options_that_do_not_serialize_fail_the_encode_not_the_setter() {
    assert!(matches!(
        ProviderOptions::new().with::<BrokenExt>(&Broken),
        Err(OptionsError::Serialize {
            provider: "fake",
            ..
        })
    ));
    let mut request = CompletionRequest::new("hi").provider_option::<BrokenExt>(|o| o);
    assert!(!request.provider_options.is_empty());
    assert!(request.provider_options.contains::<BrokenExt>());
    assert_eq!(request.provider_options.get::<BrokenExt>(), None);
    let message = "fake options do not serialize: broken on purpose";
    let encode = format!("RequestError: {message}");
    // Every encode reports it, whichever route it takes.
    for target in [&CHAT, &RESPONSES] {
        let error = request_params(target, &request, base, RawAt::Top, &[]).err();
        assert_eq!(error.map(|error| error.to_string()), Some(encode.clone()));
    }
    let error = check(&CHAT, &mut request).err();
    assert_eq!(error.map(|error| error.to_string()), Some(encode));
    // Serializing the request reports it too, rather than dropping the entry.
    let error = serde_json::to_value(&request).err();
    assert_eq!(
        error.map(|error| error.to_string()),
        Some(message.to_owned())
    );
    // Equal to another failed entry with the same error; not to a good one.
    assert_eq!(
        request.provider_options,
        ProviderOptions::new().set::<BrokenExt>(|o| o)
    );
    assert_ne!(request.provider_options, provider_options(&options(1)));
    // It goes when removed.
    request.provider_options.remove::<Fake>();
    assert!(request.provider_options.is_empty());
    assert!(request_params(&CHAT, &request, base, RawAt::Top, &[]).is_ok());
}

/// Options that serialize, stored for a provider whose entry failed, take
/// the failed entry's place: no write returns `Ok` over a failure it left.
#[test]
fn a_write_that_serializes_replaces_a_failed_entry() {
    let failed = ProviderOptions::new()
        .set::<Other>(top_k(5))
        .set::<BrokenExt>(|o| o);
    assert!(failed.failure().is_some());
    let good = sections(json!({"*": {"top_k": 1}}));

    let mut inserted = failed.clone();
    assert!(inserted.insert::<Fake>(&options(1)).is_ok());
    let with = failed.clone().with::<Fake>(&options(1));
    let with = with.unwrap_or_else(|error| panic!("{error}"));
    let set = failed.clone().set::<Fake>(top_k(1));
    for written in [&inserted, &with, &set] {
        assert!(written.failure().is_none());
        assert!(written.contains::<Fake>());
        assert_eq!(written.get::<Fake>(), Some(&good));
        assert_eq!(written.get::<Other>(), failed.get::<Other>());
        let request = CompletionRequest::new("hi").provider_options(written.clone());
        assert_eq!(
            body(&CHAT, &request, RawAt::Top).get("top_k"),
            Some(&json!(1))
        );
    }
    // A later write lands beside the recovered section.
    let beside = set.set::<Fake>(|mut o| {
        o.responses.truncation = Some("auto".to_owned());
        o
    });
    assert_eq!(
        beside.get::<Fake>(),
        Some(&sections(json!({
            "*": {"top_k": 1},
            "fake.responses": {"truncation": "auto"},
        })))
    );

    // Options that write no field clear the failure and leave no entry.
    let mut cleared = failed.clone();
    assert!(cleared.insert::<Fake>(&FakeOptions::default()).is_ok());
    assert_eq!(cleared, failed.clone().set::<Fake>(|o| o));
    assert!(cleared.failure().is_none());
    assert!(!cleared.contains::<Fake>());
    assert!(cleared.contains::<Other>());

    // A write that fails leaves `insert`'s entry as it was, and is the
    // entry `set` stores, over sections too.
    let mut kept = provider_options(&options(4));
    assert!(kept.insert::<BrokenExt>(&Broken).is_err());
    assert_eq!(kept, provider_options(&options(4)));
    let poisoned = kept.set::<BrokenExt>(|o| o);
    assert!(poisoned.failure().is_some());
    assert_eq!(poisoned.get::<Fake>(), None);
}

/// Overlaying, unlike a write, keeps a failed entry on either side, so it
/// stays associative with one in any position.
#[test]
fn overlay_keeps_a_failed_entry_where_a_write_replaces_it() {
    let failed = ProviderOptions::new().set::<BrokenExt>(|o| o);
    let good = provider_options(&options(1));
    let route = ProviderOptions::new().set::<Fake>(|mut o| {
        o.chat.top_k = Some(8);
        o
    });
    let message = failed.failure().map(ToString::to_string);
    for (a, b, c) in [
        (&failed, &good, &route),
        (&good, &failed, &route),
        (&good, &route, &failed),
    ] {
        let left = a.clone().overlay(b).overlay(c);
        assert_eq!(left, a.clone().overlay(&b.clone().overlay(c)));
        assert_eq!(left.failure().map(ToString::to_string), message);
        assert_eq!(left.get::<Fake>(), None);
    }
    // Of two failures for one provider, the earlier is kept, whichever
    // error it holds.
    let scalar = ProviderOptions::new().set::<ScalarExt>(|o| o);
    let not_sections = scalar.failure().map(ToString::to_string);
    assert_eq!(
        message.as_deref(),
        Some("fake options do not serialize: broken on purpose")
    );
    assert_eq!(
        not_sections.as_deref(),
        Some("fake options must serialize to an object of sections, each an object")
    );
    let earlier = failed.clone().overlay(&scalar);
    assert_eq!(earlier.failure().map(ToString::to_string), message);
    let later = scalar.clone().overlay(&failed);
    assert_eq!(later.failure().map(ToString::to_string), not_sections);
    assert_eq!(
        failed.clone().overlay(&good).overlay(&scalar),
        failed.clone().overlay(&good.clone().overlay(&scalar))
    );
    // The write that recovers does not make the overlay forget.
    let recovered = failed.clone().set::<Fake>(top_k(1));
    assert_eq!(recovered, good);
    assert_eq!(recovered.overlay(&failed), failed);
}

#[test]
fn options_of_the_wrong_shape_fail_the_encode() {
    #[derive(Default, Serialize)]
    struct Flat {
        top_k: u32,
    }
    struct FlatExt;
    impl ProviderExtension for FlatExt {
        const PROVIDER: &'static str = "other";
        type Options = Flat;
        type Extras = FakeExtras;
    }
    // An entry for a provider the request does not go to fails it all the same.
    let request = request(&options(1)).provider_option::<FlatExt>(|_| Flat { top_k: 1 });
    let error = request_params(&CHAT, &request, base, RawAt::Top, &[]).err();
    assert_eq!(
        error.map(|error| error.to_string()),
        Some(
            "RequestError: other options must serialize to an object of sections, each an object"
                .to_owned()
        )
    );
}

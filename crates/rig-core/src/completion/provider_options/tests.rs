//! The provider-options layer and typed reply keys, through test-only
//! keys for a fake provider with two routes, `fake.chat` and
//! `fake.responses`, and the typed keys of real providers.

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

/// Another provider, which takes the fake's shared keys and whose entry
/// the fake wire never reads.
struct Other;

/// The keys both fake routes read.
#[derive(Clone, Copy)]
struct FakeShared(());
const KEYS: Schema<FakeShared> = Schema::new(FakeShared(()));
/// The keys only `fake.chat` reads.
#[derive(Clone, Copy)]
struct FakeChat(());
const CHAT_KEYS: Schema<FakeChat> = Schema::new(FakeChat(()));
/// The keys only `fake.responses` reads.
#[derive(Clone, Copy)]
struct FakeResponses(());
const RESPONSE_KEYS: Schema<FakeResponses> = Schema::new(FakeResponses(()));

impl Supports<FakeShared> for Fake {
    const SECTION: &'static str = SHARED;
}
impl Supports<FakeChat> for Fake {
    const SECTION: &'static str = "fake.chat";
}
impl Supports<FakeResponses> for Fake {
    const SECTION: &'static str = "fake.responses";
}
impl Supports<FakeShared> for Other {
    const SECTION: &'static str = SHARED;
}
impl Supports<FakeChat> for Other {
    const SECTION: &'static str = "other.chat";
}
impl OptionSchema for FakeShared {
    type Provider = Fake;
}
impl OptionSchema for FakeChat {
    type Provider = Fake;
}
impl OptionSchema for FakeResponses {
    type Provider = Fake;
}

const TOP_K: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["top_k"]);
const SAMPLING: OptionKey<Schema<FakeShared>, Value> = KEYS.option(&["sampling"]);
const STORE: OptionKey<Schema<FakeShared>, bool> = KEYS.option(&["store"]);
const TAGS: OptionKey<Schema<FakeShared>, Vec<String>> = KEYS.option(&["tags"]);
const LABELS: MapOptionKey<Schema<FakeShared>, String, String> = KEYS.map(&["labels"]);
const BROKEN: OptionKey<Schema<FakeShared>, Broken> = KEYS.option(&["broken"]);
const CHAT_STORE: OptionKey<Schema<FakeChat>, bool> = CHAT_KEYS.option(&["store"]);
const CHAT_TOP_K: OptionKey<Schema<FakeChat>, u32> = CHAT_KEYS.option(&["top_k"]);
const LOGIT_BIAS: MapOptionKey<Schema<FakeChat>, u32, i32> = CHAT_KEYS.map(&["logit_bias"]);
const TRUNCATION: OptionKey<Schema<FakeResponses>, String> = RESPONSE_KEYS.option(&["truncation"]);
const SUMMARY: OptionKey<Schema<FakeResponses>, String> =
    RESPONSE_KEYS.option(&["reasoning", "summary"]);
const MODE: OptionKey<Schema<FakeResponses>, String> = RESPONSE_KEYS.option(&["reasoning", "mode"]);

impl ProviderExtension for Fake {
    const PROVIDER: &'static str = "fake";
}

impl ProviderExtension for Other {
    const PROVIDER: &'static str = "other";
}

/// A value whose `Serialize` fails.
struct Broken;

impl Serialize for Broken {
    fn serialize<S: Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("broken on purpose"))
    }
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
            cache_mode,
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
            cache_mode: Mapping::of(cache_mode, |_| no()),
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

fn request(options: ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(options)
}

fn top_k(top_k: u32) -> ProviderOptions {
    ProviderOptions::new().set(TOP_K, top_k)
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

/// `options` after a serde round trip.
fn through_serde(options: &ProviderOptions) -> ProviderOptions {
    let value = serde_json::to_value(options).unwrap_or_else(|error| panic!("{error}"));
    serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn an_entry_is_keyed_by_the_provider_and_holds_its_sections() {
    let set = top_k(4);
    assert!(set.contains::<Fake>());
    assert!(!set.contains::<Other>());
    assert_eq!(
        set.get::<Fake>(),
        Some(sections(json!({"*": {"top_k": 4}})))
    );
    assert_eq!(set.get::<Other>(), None);
    let mut set = set;
    set.remove::<Fake>();
    assert!(set.is_empty());
    let request = request(set);
    let value = serde_json::to_value(&request).unwrap_or_default();
    assert!(value.get("provider_options").is_none(), "{value}");
}

#[test]
fn keys_need_no_copy_or_debug_bounds_on_their_parameters() {
    struct Marker;
    fn key<T: Copy + fmt::Debug>() {}

    key::<OptionKey<Schema<Marker>, Marker>>();
    key::<MapOptionKey<Schema<Marker>, Marker, Marker>>();
    key::<ExtraKey<Schema<Marker>, Marker>>();
    key::<OptionKey<On<Marker>, Marker>>();
    key::<MapOptionKey<On<Marker>, Marker, Marker>>();
    key::<ExtraKey<On<Marker>, Marker>>();
}

#[test]
fn binding_preserves_the_codec_and_selects_the_providers_section() {
    #[derive(Clone, Copy)]
    struct Explicit(());
    impl Supports<Explicit> for Other {
        const SECTION: &'static str = "other.chat";
    }
    const DOUBLE: OptionKey<Schema<Explicit>, u32> =
        Schema::new(Explicit(())).option_with(&["count"], |value| Ok(json!(value * 2)));
    let keys = [TOP_K.on::<Other>(), DOUBLE.on()];
    let set = keys
        .into_iter()
        .fold(ProviderOptions::new(), |set, key| set.set(key, 3));
    assert_eq!(
        set.get::<Other>(),
        Some(sections(
            json!({"*": {"top_k": 3}, "other.chat": {"count": 6}})
        ))
    );
}

#[test]
fn a_bound_key_writes_the_other_providers_entry() {
    let set = ProviderOptions::new().set(TOP_K.on::<Other>(), 5);
    assert!(!set.contains::<Fake>());
    assert_eq!(
        set.get::<Other>(),
        Some(sections(json!({"*": {"top_k": 5}})))
    );
    // Bound to its own provider, a key writes what the unbound key writes.
    assert_eq!(ProviderOptions::new().set(TOP_K.on::<Fake>(), 5), top_k(5));
}

#[test]
fn bound_map_and_list_keys_write_the_other_providers_sections() {
    let set = ProviderOptions::new()
        .insert(LOGIT_BIAS.on::<Other>(), 42, -1)
        .push(TAGS.on::<Other>(), "a")
        .push(TAGS.on::<Other>(), "b");
    assert!(!set.contains::<Fake>());
    assert_eq!(
        set.get::<Other>(),
        Some(sections(json!({
            "other.chat": {"logit_bias": {"42": -1}},
            "*": {"tags": ["a", "b"]}
        })))
    );
}

#[test]
fn the_serialized_form_is_the_pointers_and_reads_back() {
    let options = ProviderOptions::new()
        .set(SUMMARY, "auto")
        .set(TOP_K, 4)
        .insert(LABELS, "team/a", "rig");
    let value = serde_json::to_value(&options).unwrap_or_default();
    assert_eq!(
        value,
        json!({"fake": {
            "*": {"/labels/team~1a": "rig", "/top_k": 4},
            "fake.responses": {"/reasoning/summary": "auto"},
        }})
    );
    assert_eq!(through_serde(&options), options);
    assert_eq!(
        options.get::<Fake>(),
        Some(sections(json!({
            "*": {"labels": {"team/a": "rig"}, "top_k": 4},
            "fake.responses": {"reasoning": {"summary": "auto"}},
        })))
    );
    for bad in [
        json!({"fake": {"*": 1}}),
        json!({"fake": {"*": {"top_k": 1}}}),
    ] {
        assert!(serde_json::from_value::<ProviderOptions>(bad).is_err());
    }
}

#[test]
fn the_layer_sits_between_the_mapped_options_and_additional_params() {
    let mut request = request(
        ProviderOptions::new().set(SAMPLING, json!({"top_p": 0.7, "top_k": 3, "min_p": 0.1})),
    )
    .top_p(0.5);
    request.additional_params = Some(json!({"sampling": {"top_k": 9}}));
    let body = body(&RESPONSES, &request, RawAt::Top);
    assert_eq!(
        body.get("sampling"),
        Some(&json!({"temperature": 0.5, "top_p": 0.7, "top_k": 9, "min_p": 0.1}))
    );
}

#[test]
fn a_scalar_provider_field_erases_lower_objects_before_raw_merges() {
    let mut request = request(ProviderOptions::new().set(SAMPLING, json!(false))).top_p(0.5);
    request.additional_params = Some(json!({"sampling": {"top_k": 9}}));
    let expected = json!({"top_k": 9});
    let sent = body(&RESPONSES, &request, RawAt::Top);
    assert_eq!(sent.get("sampling"), Some(&expected));
    assert_eq!(param(&RESPONSES, &request, "sampling"), Some(expected));
}

#[test]
fn a_deeper_pointer_replaces_a_scalar_without_erasing_its_siblings() {
    const LIMIT: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["sampling", "mode", "limit"]);
    let options = ProviderOptions::new()
        .set(LIMIT, 3)
        .set(SAMPLING, json!({"mode": false, "min_p": 0.1}));
    let mut request = request(through_serde(&options)).top_p(0.5);
    request.additional_params = Some(json!({"sampling": {"mode": {"seed": null}}}));
    let expected = json!({"top_p": 0.5, "min_p": 0.1, "mode": {"limit": 3, "seed": null}});
    assert_eq!(param(&RESPONSES, &request, "sampling"), Some(expected));
}

#[test]
fn the_layer_is_top_level_wherever_the_raw_layer_goes() {
    let mut request = request(top_k(4));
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
    let request = request(top_k(4).set(CHAT_TOP_K, 8).set(TRUNCATION, "auto"));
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
    let request = request(ProviderOptions::new().set(TOP_K.on::<Other>(), 4));
    let body = body(&RESPONSES, &request, RawAt::Top);
    assert_eq!(body.get("top_k"), None);
}

#[test]
fn a_refused_field_is_named_by_provider_section_and_field() {
    let request = request(ProviderOptions::new().set(STORE, true));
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
    assert!(body(&CHAT, &self::request(top_k(4)), RawAt::Top).contains_key("top_k"));
}

#[test]
fn a_refused_route_field_names_its_route_section() {
    let request = request(ProviderOptions::new().insert(LOGIT_BIAS, 42, 1));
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
fn a_dry_run_reports_the_winning_section_only_once() {
    let mut request = request(top_k(4).set(STORE, true).set(CHAT_STORE, false));
    let (result, refused) = crate::completion::options::collect_refusals(|| {
        check(&CHAT, &mut request)?;
        request_params(&CHAT, &request, base, RawAt::Top, &[])
    });
    let sent = result.unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(sent.get("store"), None);
    assert_eq!(request.provider_options, top_k(4));
    assert_eq!(refused.len(), 1);
    assert_eq!(
        refused.first().map(|refusal| refusal.option.as_ref()),
        Some("fake.fake.chat.store")
    );
}

#[test]
fn under_ignore_a_refused_field_is_warned_once_and_not_sent() {
    let shared = top_k(4).set(STORE, true);
    for (options, name) in [
        (shared.clone(), "option=fake.*.store"),
        (shared.set(CHAT_STORE, false), "option=fake.fake.chat.store"),
    ] {
        let mut request = request(options).on_unsupported(OnUnsupported::Ignore);
        let capture = crate::test_utils::TraceCapture::default();
        let sent = tracing::subscriber::with_default(capture.subscriber(), || {
            check(&CHAT, &mut request).unwrap_or_else(|error| panic!("{error}"));
            body(&CHAT, &request, RawAt::Top)
        });
        assert_eq!(sent.get("store"), None);
        assert_eq!(sent.get("top_k"), Some(&json!(4)));
        let warnings = capture.warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains(name)), "{warnings:?}");
        assert_eq!(request.provider_options, top_k(4));
    }

    // `request_params` alone skips it too.
    let unchecked = self::request(ProviderOptions::new().set(STORE, true))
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
    let request = request(top_k(4).set(STORE, true));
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
    let stored = ProviderOptions::new().set(STORE, true);
    let mut only = request(stored.clone()).on_unsupported(OnUnsupported::Ignore);
    check(&CHAT, &mut only).unwrap_or_else(|error| panic!("{error}"));
    assert!(only.provider_options.is_empty());
    assert_eq!(round_trip(&only).provider_options, only.provider_options);

    // The emptied section goes and its sibling stays.
    let mut sibling = request(stored.set(TRUNCATION, "auto")).on_unsupported(OnUnsupported::Ignore);
    check(&CHAT, &mut sibling).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        sibling.provider_options,
        ProviderOptions::new().set(TRUNCATION, "auto")
    );
    assert_eq!(
        round_trip(&sibling).provider_options,
        sibling.provider_options
    );
}

#[test]
fn param_reads_the_provider_layer_under_the_raw_one() {
    let mut request = request(top_k(4).set(STORE, true)).top_p(0.5);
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
fn presence_tracks_the_last_write_to_each_key_after_route_refusals() {
    use crate::completion::options::any_param;

    let mut request = request(ProviderOptions::new().set(STORE, false)).top_p(0.5);
    let keys = ["store", "input", "sampling"];
    for (raw, chat, responses) in [
        (json!({}), true, true),
        (json!({"sampling": null}), false, true),
        (json!({"sampling": null, "store": null}), false, false),
        (
            json!({"sampling": null, "store": null, "input": []}),
            true,
            true,
        ),
        (json!({"sampling": {"top_p": null}}), true, true),
    ] {
        request.additional_params = Some(raw);
        for (wire, expected) in [(&CHAT, chat), (&RESPONSES, responses)] {
            assert_eq!(any_param(wire, &request, keys), expected);
            assert_eq!(
                keys.into_iter()
                    .any(|key| param(wire, &request, key).is_some_and(|v| !v.is_null())),
                expected
            );
        }
    }
}

#[test]
fn the_base_builder_sees_the_provider_layer() {
    let request = request(top_k(4));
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

/// An agent's value survives a run that sets another key of the same
/// section, at any depth; a run's value at the same pointer wins.
#[test]
fn a_runs_value_replaces_the_agents_and_keeps_its_siblings() {
    let agent = top_k(4)
        .set(STORE, true)
        .set(SUMMARY, "detailed")
        .set(TOP_K.on::<Other>(), 5);
    let run = ProviderOptions::new()
        .set(MODE, "pro")
        .set(TRUNCATION, "auto");
    let resolved = agent.clone().overlay(&run);
    assert_eq!(
        resolved.get::<Fake>(),
        Some(sections(json!({
            "*": {"top_k": 4, "store": true},
            "fake.responses": {
                "reasoning": {"summary": "detailed", "mode": "pro"},
                "truncation": "auto",
            },
        })))
    );
    assert_eq!(resolved.get::<Other>(), agent.get::<Other>());
    // The wire's refusal reads the overlaid data.
    let request = request(resolved.clone());
    assert!(request_params(&CHAT, &request, base, RawAt::Top, &[]).is_err());
    // The run's value at a pointer the agent set wins.
    assert_eq!(
        resolved
            .overlay(&top_k(9))
            .get::<Fake>()
            .and_then(|s| s.get("*").cloned()),
        Some(json!({"top_k": 9, "store": true}))
    );
}

/// Unset, a list or a map is not sent; each push adds one item in order,
/// an overlay replaces a list whole and a map entry by entry.
#[test]
fn push_and_insert_accumulate_and_compose() {
    assert_eq!(
        body(&RESPONSES, &request(ProviderOptions::new()), RawAt::Top).get("tags"),
        None
    );
    assert_eq!(
        body(&RESPONSES, &request(top_k(1)), RawAt::Top).get("labels"),
        None
    );
    let pushed = ProviderOptions::new()
        .push(TAGS, "a")
        .push(TAGS, "b")
        .push(TAGS, "c");
    assert_eq!(
        pushed,
        ProviderOptions::new().set(TAGS, ["a".to_owned(), "b".to_owned(), "c".to_owned()])
    );
    let sent = body(&RESPONSES, &request(pushed.clone()), RawAt::Top);
    assert_eq!(sent.get("tags"), Some(&json!(["a", "b", "c"])));
    let run = ProviderOptions::new().push(TAGS, "z");
    assert_eq!(pushed.clone().overlay(&run), run);

    let agent = ProviderOptions::new()
        .insert(LABELS, "team", "rig")
        .insert(LABELS, "env", "dev");
    let run = ProviderOptions::new()
        .insert(LABELS, "env", "prod")
        .insert(LABELS, "run", "7");
    let labels = |options: ProviderOptions| {
        body(&RESPONSES, &request(options), RawAt::Top)
            .get("labels")
            .cloned()
    };
    assert_eq!(
        labels(agent.clone().overlay(&run)),
        Some(json!({"team": "rig", "env": "prod", "run": "7"}))
    );
    assert_eq!(
        through_serde(&agent).overlay(&through_serde(&run)),
        agent.overlay(&run)
    );
}

/// Unsuffixed literals, `&str`, arrays and slices infer the key's own type.
#[test]
fn literals_infer_the_keys_type() {
    use crate::providers::anthropic::extension as anthropic;
    use crate::providers::gemini::extension as gemini;
    use crate::providers::openai::extension as openai;

    let modalities = [gemini::ResponseModality::Text];
    let request = CompletionRequest::new("hi")
        .opt(gemini::TOP_K, 40)
        .opt(gemini::LOGPROBS, 5)
        .opt(gemini::PRESENCE_PENALTY, 0.5)
        .opt(openai::responses::TOP_LOGPROBS, 5)
        .opt(openai::FREQUENCY_PENALTY, -1.5)
        .opt(openai::CONVERSATION, "conv_1")
        .opt(
            openai::INCLUDE,
            [openai::Include::ReasoningEncryptedContent],
        )
        .opt(gemini::RESPONSE_MODALITIES, &modalities[..])
        .opt(anthropic::CONTAINER, "container_1")
        .opt(anthropic::DIAGNOSTICS_PREVIOUS_MESSAGE_ID, None)
        .insert_opt(openai::LOGIT_BIAS, 50256, -100)
        .push_opt(openai::INPUT, json!({"type": "message"}));
    let value = serde_json::to_value(&request.provider_options).unwrap_or_default();
    assert_eq!(
        value.pointer("/gcp.gemini/gemini.generate_content/~1generationConfig~1topK"),
        Some(&json!(40))
    );
    assert_eq!(
        value.pointer("/anthropic/*/~1diagnostics~1previous_message_id"),
        Some(&Value::Null)
    );
    assert_eq!(
        value.pointer("/openai/openai.chat/~1logit_bias~150256"),
        Some(&json!(-100))
    );
}

/// Overlaying is a monoid: the empty options are its identity and grouping
/// does not matter, a failed entry and a value that changes shape included,
/// and it commutes with serde.
#[test]
fn overlay_is_associative_with_the_empty_options_as_identity() {
    let shared = top_k(4).set(SUMMARY, "auto");
    let route = ProviderOptions::new().set(CHAT_TOP_K, 8).set(MODE, "pro");
    let other = ProviderOptions::new().set(TOP_K.on::<Other>(), 5);
    let replaced = top_k(9).insert(LABELS, "a", "1");
    let object = ProviderOptions::new().set(SAMPLING, json!({"top_p": 1}));
    let scalar = ProviderOptions::new().set(SAMPLING, json!("greedy"));
    let failed = ProviderOptions::new().set(BROKEN, Broken);
    let empty = ProviderOptions::new();
    let all = [
        &shared, &route, &other, &replaced, &object, &scalar, &failed, &empty,
    ];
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

const COST: ExtraKey<Schema<FakeShared>, f64> = KEYS.extra(&["usage", "cost"]);
const FIRST_TAG: ExtraKey<Schema<FakeShared>, String> = KEYS.extra(&["tags", "0"]);
const ALL_TAGS: ExtraKey<Schema<FakeShared>, Vec<String>> = KEYS.extra(&["tags"]);
const CHAT_ONLY: ExtraKey<Schema<FakeChat>, String> = CHAT_KEYS.extra(&["other"]);
const TAG_COUNT: ExtraKey<Schema<FakeShared>, usize> =
    KEYS.extra_with(&["tags"], |tags| Ok(tags.as_array().map(Vec::len)));

/// A reply key reads its one field of its own provider's reply on its own
/// routes: `None` for another provider, another route, or an absent,
/// `null` or empty value, and an error for a value of another type.
#[test]
fn a_reply_key_reads_its_field_of_its_providers_reply_on_its_routes() {
    let own = reply(
        "fake",
        json!({"usage": {"cost": 0.25}, "tags": ["a", "b"], "other": "broken"}),
    );
    assert_eq!(own.extra(COST).ok().flatten(), Some(0.25));
    assert_eq!(own.extra(COST.on::<Fake>()).ok().flatten(), Some(0.25));
    assert_eq!(own.extra(FIRST_TAG).ok().flatten().as_deref(), Some("a"));
    assert_eq!(own.extra(TAG_COUNT).ok().flatten(), Some(2));
    assert!(matches!(own.extra(CHAT_ONLY), Ok(None)));
    assert!(matches!(own.extra(COST.on::<Other>()), Ok(None)));
    assert_eq!(
        reply("other", json!({"usage": {"cost": 0.5}}))
            .extra(COST.on::<Other>())
            .ok()
            .flatten(),
        Some(0.5)
    );

    for raw in [
        json!({}),
        json!({"usage": null}),
        json!({"usage": {"cost": null}}),
    ] {
        assert!(matches!(reply("fake", raw).extra(COST), Ok(None)));
    }
    let empty = reply("fake", json!({"tags": []}));
    assert!(matches!(empty.extra(ALL_TAGS), Ok(None)));
    assert!(matches!(empty.extra(FIRST_TAG), Ok(None)));
    assert!(matches!(empty.extra(TAG_COUNT), Ok(None)));
    assert!(matches!(
        reply("fake", json!({"usage": "bad"})).extra(COST),
        Ok(None)
    ));
    assert!(
        reply("fake", json!({"usage": {"cost": "free"}}))
            .extra(COST)
            .is_err()
    );
}

#[test]
fn a_bound_reply_key_uses_the_other_providers_route() {
    let key = CHAT_ONLY.on::<Other>();
    let raw = json!({"other": "value"});
    let chat = CompletionResponse::new(
        Vec::new(),
        Usage::new(),
        Origin::new("other.chat", "other", "fake-1"),
        raw.clone(),
    );
    assert_eq!(chat.extra(key).ok().flatten().as_deref(), Some("value"));
    assert!(matches!(reply("other", raw).extra(key), Ok(None)));
}

const ODD_KEY: ExtraKey<Schema<FakeShared>, String> = KEYS.extra(&["a~b", "c/d"]);
const LEADING_ZERO: ExtraKey<Schema<FakeShared>, String> = KEYS.extra(&["tags", "01"]);
const SIGNED: ExtraKey<Schema<FakeShared>, String> = KEYS.extra(&["tags", "+1"]);
const SECOND_TAG: ExtraKey<Schema<FakeShared>, String> = KEYS.extra(&["tags", "1"]);

/// A path segment is an object key as written, `~` and `/` included, and
/// indexes a list only as an RFC 6901 array index.
#[test]
fn a_reply_key_reads_literal_keys_and_only_canonical_indices() {
    let odd = reply("fake", json!({"a~b": {"c/d": "found"}}));
    assert_eq!(odd.extra(ODD_KEY).ok().flatten().as_deref(), Some("found"));
    let tags = reply("fake", json!({"tags": ["a", "b"]}));
    assert_eq!(tags.extra(SECOND_TAG).ok().flatten().as_deref(), Some("b"));
    assert!(matches!(tags.extra(LEADING_ZERO), Ok(None)));
    assert!(matches!(tags.extra(SIGNED), Ok(None)));
    let keyed = reply("fake", json!({"tags": {"01": "x", "+1": "y"}}));
    assert_eq!(
        keyed.extra(LEADING_ZERO).ok().flatten().as_deref(),
        Some("x")
    );
    assert_eq!(keyed.extra(SIGNED).ok().flatten().as_deref(), Some("y"));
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

#[test]
fn opt_on_a_request_equals_the_long_form() {
    let short = CompletionRequest::new("hi")
        .opt(TOP_K, 7)
        .opt(TOP_K, 4)
        .push_opt(TAGS, "a")
        .insert_opt(LABELS, "k", "v");
    let long = request(top_k(4).push(TAGS, "a").insert(LABELS, "k", "v"));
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
/// earlier `opt`; a later `opt` adds its value on top.
#[test]
fn opt_and_provider_options_apply_in_order() {
    let other = ProviderOptions::new().set(TOP_K.on::<Other>(), 1);
    let before = CompletionRequest::new("hi")
        .opt(TOP_K, 4)
        .provider_options(other.clone());
    assert_eq!(before.provider_options, other);
    let after = CompletionRequest::new("hi")
        .provider_options(other.clone())
        .opt(TOP_K, 4);
    assert_eq!(after.provider_options, other.set(TOP_K, 4));
}

#[test]
fn a_value_that_does_not_serialize_fails_the_encode_not_the_setter() {
    let mut request = CompletionRequest::new("hi")
        .opt(TOP_K, 1)
        .opt(BROKEN, Broken);
    assert!(request.provider_options.contains::<Fake>());
    assert_eq!(request.provider_options.get::<Fake>(), None);
    let message = "fake option `/broken` does not serialize: broken on purpose";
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
    // A later write keeps the failure; removing the entry clears it.
    let later = request.provider_options.clone().set(TOP_K, 2);
    assert_eq!(later, request.provider_options);
    assert_ne!(request.provider_options, top_k(1));
    request.provider_options.remove::<Fake>();
    assert!(request.provider_options.is_empty());
    assert!(request_params(&CHAT, &request, base, RawAt::Top, &[]).is_ok());
}

/// One set of options for a coding agent that switches providers: each
/// wire sends its own provider's keys and none of the others'.
#[test]
fn a_multi_provider_request_sends_only_the_active_providers_keys() {
    use crate::providers::anthropic::extension::{self as anthropic, Speed};
    use crate::providers::anthropic::wire::AnthropicConfig;
    use crate::providers::gemini::GeminiConfig;
    use crate::providers::gemini::completion::GenerateContent;
    use crate::providers::gemini::extension as gemini;
    use crate::providers::openai::extension::{self as openai, ReasoningSummary};
    use crate::providers::openai::wire::OpenAIConfig;
    use crate::test_utils::provider_extensions::body_of;

    let options = ProviderOptions::new()
        .set(openai::STORE, false)
        .set(openai::REASONING_SUMMARY, ReasoningSummary::Detailed)
        .set(gemini::STORE, false)
        .set(gemini::TOP_K, 40)
        .set(gemini::INCLUDE_THOUGHTS, true)
        .set(anthropic::TOP_K, 20)
        .set(anthropic::SPEED, Speed::Standard);
    let openai = body_of(
        &OpenAIConfig::new("k").responses("gpt-5.4"),
        options.clone(),
    );
    let gemini = body_of(
        &GenerateContent::new(GeminiConfig::new("k"), "gemini-2.5-flash"),
        options.clone(),
    );
    let anthropic = body_of(
        &AnthropicConfig::new("k").completion("claude-haiku-4-5"),
        options,
    );
    assert_eq!(openai["store"], json!(false));
    assert_eq!(openai["reasoning"]["summary"], json!("detailed"));
    assert!(
        openai.get("top_k").is_none() && openai.get("speed").is_none(),
        "{openai}"
    );
    assert_eq!(gemini["store"], json!(false));
    assert_eq!(
        gemini["generationConfig"],
        json!({"topK": 40, "thinkingConfig": {"includeThoughts": true}})
    );
    assert!(
        gemini.get("reasoning").is_none() && gemini.get("top_k").is_none(),
        "{gemini}"
    );
    assert_eq!(anthropic["top_k"], json!(20));
    assert_eq!(anthropic["speed"], json!("standard"));
    assert!(
        anthropic.get("store").is_none() && anthropic.get("reasoning").is_none(),
        "{anthropic}"
    );
    assert!(anthropic.get("generationConfig").is_none(), "{anthropic}");
}

/// An encoder that writes a number whatever the value.
fn not_a_list<V>(_: &V) -> Result<Value, serde_json::Error> {
    Ok(json!(1))
}

/// The error `options`' failed entry reads, when one failed.
fn failure_of(options: &ProviderOptions) -> Option<String> {
    options.failure().map(|error| error.to_string())
}

/// `options` read back from `value`, or the error doing so.
fn from_json(value: Value) -> Result<ProviderOptions, String> {
    serde_json::from_value(value).map_err(|error| error.to_string())
}

/// `1` inside `depth` nested lists.
fn nested(depth: usize) -> Value {
    (0..depth).fold(json!(1), |value, _| json!([value]))
}

#[test]
fn a_key_with_no_path_fails_its_entry() {
    const ROOT: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&[]);
    let options = ProviderOptions::new().set(TOP_K, 1).set(ROOT, 2);
    assert_eq!(options.get::<Fake>(), None);
    assert_eq!(
        failure_of(&options).as_deref(),
        Some("fake option `` is not a JSON pointer of 1 to 32 body keys")
    );
}

#[test]
fn deserializing_rejects_what_is_not_a_strict_pointer() {
    for at in ["", "plain", "/a~2", "/a~", "a/b"] {
        let error = from_json(json!({"fake": {"*": {at: 1}}})).err();
        assert_eq!(
            error,
            Some(format!(
                "fake option `{at}` is not a JSON pointer of 1 to 32 body keys"
            ))
        );
    }
}

/// Escaped and empty member names read and write alike through typed keys
/// and serde.
#[test]
fn escaped_and_empty_names_round_trip() {
    const EMPTY: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&[""]);
    const TILDE: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["a~b"]);
    const SLASH: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["a/b"]);
    const BOTH: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["a~1b"]);
    const NAMES: MapOptionKey<Schema<FakeChat>, String, u32> = CHAT_KEYS.map(&[]);
    let typed = ProviderOptions::new()
        .set(EMPTY, 1)
        .set(TILDE, 2)
        .set(SLASH, 3)
        .set(BOTH, 4)
        .insert(NAMES, "", 5)
        .insert(NAMES, "a~1b", 6);
    let pointers = json!({"fake": {
        "*": {"/": 1, "/a~0b": 2, "/a~1b": 3, "/a~01b": 4},
        "fake.chat": {"/": 5, "/a~01b": 6},
    }});
    assert_eq!(serde_json::to_value(&typed).ok(), Some(pointers.clone()));
    assert_eq!(from_json(pointers), Ok(typed.clone()));
    assert!(typed.has_field("fake", "fake.chat", ""));
    assert!(typed.has_field("fake", "fake.chat", "a~1b"));
    assert!(!typed.has_field("fake", "fake.chat", "a/b"));
    assert!(typed.has_field("fake", SHARED, "a/b"));
    assert_eq!(through_serde(&typed), typed);
    assert_eq!(
        typed.get::<Fake>(),
        Some(sections(json!({
            "*": {"": 1, "a~b": 2, "a/b": 3, "a~1b": 4},
            "fake.chat": {"": 5, "a~1b": 6},
        })))
    );
}

#[test]
fn pointer_depth_is_bounded_on_write_and_read() {
    const AT_LIMIT: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["k"; 32]);
    const OVER: OptionKey<Schema<FakeShared>, u32> = KEYS.option(&["k"; 33]);
    assert_eq!(failure_of(&ProviderOptions::new().set(AT_LIMIT, 1)), None);
    let over = ProviderOptions::new().set(OVER, 1);
    let message = format!(
        "fake option `{}` is not a JSON pointer of 1 to 32 body keys",
        "/k".repeat(33)
    );
    assert_eq!(failure_of(&over), Some(message.clone()));

    assert!(from_json(json!({"fake": {"*": {"/k".repeat(32): 1}}})).is_ok());
    let error = from_json(json!({"fake": {"*": {"/k".repeat(33): 1}}})).err();
    assert_eq!(error, Some(message));
}

#[test]
fn expanded_depth_is_bounded_on_write_and_read() {
    const DEEP: OptionKey<Schema<FakeShared>, Value> = KEYS.option(&["k"; 32]);
    assert_eq!(
        failure_of(&ProviderOptions::new().set(DEEP, nested(32))),
        None
    );
    let message = format!(
        "fake option `{}` nests deeper than 64 levels",
        "/k".repeat(32)
    );
    let over = ProviderOptions::new().set(DEEP, nested(33));
    assert_eq!(failure_of(&over), Some(message));

    assert!(from_json(json!({"fake": {"*": {"/k": nested(63)}}})).is_ok());
    let error = from_json(json!({"fake": {"*": {"/k": nested(64)}}})).err();
    assert_eq!(
        error,
        Some("fake option `/k` nests deeper than 64 levels".to_owned())
    );
}

#[test]
fn a_list_encoder_that_writes_no_list_fails_push() {
    const NOT_A_LIST: OptionKey<Schema<FakeShared>, Vec<u32>> =
        KEYS.option_with(&["not_a_list"], not_a_list::<Vec<u32>>);
    let options = ProviderOptions::new().push(TAGS, "a").push(NOT_A_LIST, 1);
    assert_eq!(options.get::<Fake>(), None);
    assert_eq!(
        failure_of(&options).as_deref(),
        Some("fake list option `/not_a_list` did not encode to a list")
    );
}

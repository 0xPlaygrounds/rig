use rig::http_client::DynHttpClient;
use rig::providers::openai::{OpenAIConfig, Route};
use rig_test_support::cassette_models::OpenAiModels;
use std::future::Future;
use std::panic::AssertUnwindSafe;

use crate::cassettes::{CassetteSpec, ProviderCassette};
use futures::FutureExt;
use rig_cassette::http::link::{Dir, Kind, Layout, Like, LinkRules, Links, Message};

/// The one OpenAI configuration a recorded endpoint serves, bound — twice.
///
/// `openai::Client` was `Client<OpenAIResponses, H>` — the Responses API —
/// and the client layer swapped a marker type to reach `/chat/completions`
/// on the same credential and base URL. In the wire model the endpoint is
/// configuration: [`OpenAI`] routes every completion it is asked for to
/// the dialect's flagship, `POST /responses`, unless
/// [`OpenAI::with_route`] chose `/chat/completions` once, and the modality
/// wires serve every other OpenAI REST route (embeddings, transcriptions,
/// images, speech, model listing, verification). So the same credential is
/// held here on both routes, and a cell spells the route it drives by the
/// field it reads: `rig::AgentBuilder::new(client.openai.completion(model))` beside
/// `rig::AgentBuilder::new(client.chat.completion(model))`, with `.chat(model)` / `.responses(model)`
/// still naming a typed wire when a cell reads the native reply.
pub(super) struct OpenAiCassette {
    /// The models of the configuration on its flagship route.
    pub(super) openai: OpenAiModels,
    /// The models of the same configuration routed to Chat Completions.
    pub(super) chat: OpenAiModels,
}

impl OpenAiCassette {
    /// The configuration for `api_key` at `base_url`, over `http`.
    fn new(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        http: impl rig::http_client::HttpClientExt + 'static,
    ) -> Self {
        let http = DynHttpClient::new(http);
        let openai = OpenAIConfig::new(api_key).with_base_url(base_url);
        let chat = openai.clone().with_route(Route::Chat);
        Self {
            openai: OpenAiModels::new(openai, http.clone()),
            chat: OpenAiModels::new(chat, http),
        }
    }
}

async fn openai_cassette(spec: impl Into<CassetteSpec>) -> (ProviderCassette, OpenAiCassette) {
    let cassette = ProviderCassette::start(
        &crate::cassettes::cassette_root(),
        "openai",
        spec,
        "https://api.openai.com/v1",
    )
    .await;
    let openai = OpenAiCassette::new(
        cassette.api_key("OPENAI_API_KEY"),
        cassette.base_url(),
        rig_test_support::cassettes::local_http(),
    );

    (cassette, openai)
}

async fn openai_completions_cassette(
    spec: impl Into<CassetteSpec>,
) -> (ProviderCassette, OpenAiModels) {
    let (cassette, openai) = openai_cassette(spec).await;
    (cassette, openai.chat)
}

pub(super) async fn with_openai_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let spec = spec.into();
    let (cassette, openai) = openai_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(openai)).catch_unwind().await;
    crate::cassettes::checkpoint_attempt(&cassette, "openai", spec.scenario()).await;
    cassette.finish_after_test(result).await;
}

/// Long-run caching recordings
/// (`crates/rig-cassette/fixtures/cassettes/openai/long_run_caching/`). The
/// body gets both routes' models and the session's clock, whose record-only
use rig::providers::openai::extension::OpenAiExt;
/// pause spaces a retried turn; it returns whatever the test asserts on after
/// the session is finished.
pub(super) async fn with_openai_long_run_cassette<F, Fut, R>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> R
where
    F: FnOnce(OpenAiCassette, crate::cassettes::CassetteClock) -> Fut,
    Fut: Future<Output = R>,
{
    let spec = spec.into();
    let (cassette, openai) = openai_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(openai, cassette.clock()))
        .catch_unwind()
        .await;
    crate::cassettes::checkpoint_attempt(&cassette, "openai", spec.scenario()).await;
    match result {
        Ok(value) => {
            cassette.finish_after_test(Ok(())).await;
            value
        }
        Err(payload) => {
            cassette.finish_after_test(Err(payload)).await;
            unreachable!("finishing a failed session resumes its panic")
        }
    }
}

/// One model's recorded session
/// (`crates/rig-cassette/fixtures/cassettes/openai/models/<model>/`): both
/// routes' models and the session's clock.
pub(super) async fn with_openai_model_session_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> rig_test_support::model_session::Session
where
    F: FnOnce(OpenAiCassette, crate::cassettes::CassetteClock) -> Fut,
    Fut: Future<Output = rig_test_support::model_session::Session>,
{
    let spec = spec.into();
    let (cassette, openai) = openai_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(openai, cassette.clock()))
        .catch_unwind()
        .await;
    crate::cassettes::checkpoint_attempt(&cassette, "openai", spec.scenario()).await;
    match result {
        Ok(session) => {
            cassette.finish_after_test(Ok(())).await;
            session
        }
        Err(payload) => {
            cassette.finish_after_test(Err(payload)).await;
            unreachable!("finishing a failed session resumes its panic")
        }
    }
}

pub(super) async fn with_openai_completions_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let (cassette, chat) = openai_completions_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(chat)).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

pub(super) async fn with_openai_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let (cassette, openai) = openai_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(openai)).catch_unwind().await;
    cassette.finish_after_test_result(result).await
}

pub(super) async fn with_openai_completions_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let (cassette, chat) = openai_completions_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(chat)).catch_unwind().await;
    cassette.finish_after_test_result(result).await
}

/// Per-bug wrapper for the audio-generation `additional_params` matrix
/// (`crates/rig-cassette/fixtures/cassettes/openai/audio_params_matrix/`).
///
/// Records through `direct_http`. This endpoint answers with raw audio, which
/// the cassette stores as base64; the proxy would record it the same way, as
/// both modes share one transport and recorder.
pub(super) async fn with_openai_audio_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = ProviderCassette::start_via(
        rig_cassette::http::RecordVia::Direct,
        &crate::cassettes::cassette_root(),
        "openai",
        spec,
        "https://api.openai.com/v1",
    )
    .await;
    let openai = OpenAiCassette::new(
        cassette.api_key("OPENAI_API_KEY"),
        cassette.base_url(),
        cassette.direct_http(),
    );

    let result = AssertUnwindSafe(test_body(openai)).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

/// Per-bug wrapper for the websocket error-identity matrix
/// (`crates/rig-cassette/fixtures/cassettes/openai/websocket_error_identity_matrix/`).
///
/// Uses a deliberately invalid key in **both** modes, like
/// [`with_openai_cassette_bogus_key`]: the only websocket failure the provider
/// answers with an HTTP response is the auth rejection, so that is what these
/// cells record. The upgrade is a plain HTTP GET until the provider accepts
/// it, which is why a rejected one can be recorded and replayed at all.
pub(super) async fn with_openai_websocket_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = ProviderCassette::start(
        &crate::cassettes::cassette_root(),
        "openai",
        spec,
        "https://api.openai.com/v1",
    )
    .await;
    // The rejected credential is this wrapper's subject.
    cassette.expect_account_failure(crate::cassettes::AccountFailure::Auth);
    let openai = OpenAiCassette::new(
        "sk-invalid-websocket-edge-matrix-key",
        cassette.base_url(),
        rig_test_support::cassettes::local_http(),
    );
    let result = AssertUnwindSafe(test_body(openai)).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

/// Like [`with_openai_cassette`], but authenticating with a deliberately
/// invalid API key — for recording real 401s with no secret near the fixture.
pub(super) async fn with_openai_cassette_bogus_key<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = ProviderCassette::start(
        &crate::cassettes::cassette_root(),
        "openai",
        spec,
        "https://api.openai.com/v1",
    )
    .await;
    // The rejected credential is this wrapper's subject.
    cassette.expect_account_failure(crate::cassettes::AccountFailure::Auth);
    let openai = OpenAiCassette::new(
        "sk-invalid-edge-matrix-key",
        cassette.base_url(),
        rig_test_support::cassettes::local_http(),
    );
    let result = AssertUnwindSafe(test_body(openai)).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

/// The `x-request-id` response header each interaction of an OpenAI cassette
/// recorded, in wire order — one entry per interaction, `None` for an
/// interaction whose response carried no such header.
///
/// The header is the transport id OpenAI support asks for, and the harness
/// keeps it (placeholder-scrubbed) precisely so a cell can prove the wire
/// reported one. Reading it back from the fixture is how the raw-capture and
/// parity matrices assert that premise instead of assuming it. Parsed with
/// the same YAML decoder the harness writes with, so a layout change in the
/// fixture format fails here loudly rather than silently reading `None`.
pub(super) fn recorded_request_id_headers(scenario: &str) -> Vec<Option<String>> {
    crate::cassettes::recorded_response_header_pairs("openai", scenario)
        .into_iter()
        .map(|headers| {
            headers
                .into_iter()
                .find(|(name, _)| name == "x-request-id")
                .map(|(_, value)| value)
        })
        .collect()
}

/// JSON `data:` frames of one recorded SSE body, excluding `[DONE]`.
///
/// `crate::cassettes::recorded_sse_json_frames` reads only a scenario's first
/// interaction; multi-interaction streamed cells (agent tool runs) need the
/// frames of *each* interaction, which they get by pairing this with
/// `crate::cassettes::recorded_interaction_bodies`.
pub(super) fn sse_json_frames(body: &str) -> Vec<serde_json::Value> {
    body.lines()
        .filter_map(|line| line.trim().strip_prefix("data:"))
        .map(str::trim)
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| {
            serde_json::from_str(payload)
                .unwrap_or_else(|err| panic!("recorded SSE frame should be JSON: {err}"))
        })
        .collect()
}

/// `options` as OpenAI's typed provider options.
pub(super) fn openai_options(
    options: rig::providers::openai::extension::OpenAiOptions,
) -> rig::completion::ProviderOptions {
    rig::completion::ProviderOptions::new().set::<OpenAiExt>(|_| options)
}

/// OpenAI's shared provider options: `store`, and `prompt_cache_key` when
/// given.
pub(super) fn shared_options(
    store: Option<bool>,
    prompt_cache_key: Option<&str>,
) -> rig::completion::ProviderOptions {
    let mut shared = rig::providers::openai::extension::OpenAiShared::default();
    if let Some(store) = store {
        shared = shared.store(store);
    }
    if let Some(key) = prompt_cache_key {
        shared = shared.prompt_cache_key(key);
    }
    openai_options(rig::providers::openai::extension::OpenAiOptions::new().shared(|_| shared))
}

/// `store: false` as a typed provider option.
pub(super) fn stateless() -> rig::completion::ProviderOptions {
    shared_options(Some(false), None)
}

/// A reasoning effort as typed generation options.
pub(super) fn effort(effort: rig::completion::Effort) -> rig::completion::GenerationOptions {
    rig::completion::GenerationOptions::default().reasoning(effort)
}

/// A `response.create`, by the `type` it carries.
const CREATE: Like = Like {
    pointer: "/type",
    values: &["response.create"],
};

/// The events that end a turn in this cell's recordings: with one kind
/// missing, a turn that ended in it would tie the next create to an older
/// turn. A turn ended by a bare `response.done` refuses the recording.
const TERMINAL: Like = Like {
    pointer: "/type",
    values: &[
        "response.completed",
        "response.incomplete",
        "response.failed",
        "error",
    ],
};

/// The events of a turn of text.
const TEXT_TURN: &[&str] = &[
    "response.created",
    "response.in_progress",
    "response.output_item.added",
    "response.content_part.added",
    "response.output_text.delta",
    "response.output_text.done",
    "response.content_part.done",
    "response.output_item.done",
];

/// The rules of a Responses WebSocket link. A create leaves only with an
/// explicit `store: false`. A create and the
/// events of a turn of text are kept whole, any other kind refuses the
/// recording, and the peer's close reason is not kept. A create causes the
/// events after it, and needs the terminal event of the turn before it.
pub(super) const RESPONSES_SOCKET_RULES: LinkRules = LinkRules {
    before_send: |message| match message {
        Message::Json(create) => create.get("store") == Some(&serde_json::Value::Bool(false)),
        _ => true,
    },
    classify: |dir, message| {
        let kind = |message: &serde_json::Value| {
            let kind = message.get("type").and_then(serde_json::Value::as_str);
            kind.map(str::to_owned).unwrap_or_default()
        };
        match (dir, message) {
            (Dir::Up, Message::Json(create)) if kind(create) == "response.create" => {
                Some(Layout::Whole)
            }
            (Dir::Down, Message::Json(event))
                if TEXT_TURN.contains(&kind(event).as_str())
                    || TERMINAL.values.contains(&kind(event).as_str()) =>
            {
                Some(Layout::Whole)
            }
            (Dir::Up, Message::Close(None)) => Some(Layout::Whole),
            (Dir::Down, Message::Close(_)) => Some(Layout::Fields(&[])),
            _ => None,
        }
    },
    causes: &[CREATE],
    needs: &[(CREATE, TERMINAL)],
};

/// A cell that holds Responses WebSocket sessions on the cassette's links.
/// The body gets the client and the links: it opens its sessions on
/// the links, which are their backend and their clock, and makes no HTTP call.
/// The body sets `store: false` on its model: the rules refuse a create without it.
pub(super) async fn with_openai_links_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiCassette, Links) -> Fut,
    Fut: Future<Output = ()>,
{
    let (cassette, openai) = openai_cassette(spec).await;
    let live = rig::rig_tungstenite::TungsteniteClient::new();
    let links = cassette.links(RESPONSES_SOCKET_RULES, live);
    let body = links.drive(test_body(openai, links.clone()));
    let result = AssertUnwindSafe(body).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

const fn typed(values: &'static [&'static str]) -> Like {
    Like {
        pointer: "/type",
        values,
    }
}

/// The kinds a voice session sends that are kept whole, and the kinds it reads that are.
const REALTIME_KEPT: (&str, &str) = (
    "session.update conversation.item.truncate response.create response.cancel output_audio_buffer.clear",
    "session.created session.updated input_audio_buffer.speech_started input_audio_buffer.speech_stopped \
     output_audio_buffer.started output_audio_buffer.stopped output_audio_buffer.cleared \
     input_audio_buffer.committed conversation.item.truncated \
     conversation.item.input_audio_transcription.delta conversation.item.input_audio_transcription.completed \
     response.created response.output_item.added response.output_item.done response.content_part.added \
     response.content_part.done response.output_audio.done response.output_audio_transcript.delta \
     response.output_audio_transcript.done response.function_call_arguments.delta \
     response.function_call_arguments.done response.done rate_limits.updated",
);

const GPT_LIVE_KEPT: (&str, &str) = (
    "session.start session.commentary.append session.close",
    "session.started session.input_transcript.delta session.output_transcript.delta session.delegation.created \
     session.commentary.appended session.usage.updated session.closed",
);

/// The layout of a voice message. A kind of `fields`, which lists every
/// kind that can hold audio, keeps its listed fields and no payload. A kind
/// of `kept` is whole, unless it holds what [`kept_whole`] refuses. Any
/// other refuses the recording. This side closes with no status, and the
/// peer's close reason is not kept.
fn voice_layout(
    dir: Dir,
    message: &Message<'_>,
    kept: (&str, &str),
    fields: &[(Dir, &str, Layout)],
) -> Option<Layout> {
    let json = match (dir, message) {
        (_, Message::Json(json)) => json,
        (Dir::Up, Message::Close(None)) => return Some(Layout::Whole),
        (Dir::Down, Message::Close(_)) => return Some(Layout::Fields(&[])),
        _ => return None,
    };
    let kind = json.get("type").and_then(serde_json::Value::as_str);
    let listed = |kinds: &str| kinds.split_whitespace().any(|listed| Some(listed) == kind);
    let mut fields = fields.iter();
    if let Some((_, _, layout)) = fields.find(|(of, kinds, _)| *of == dir && listed(kinds)) {
        return Some(*layout);
    }
    let whole = if dir == Dir::Up { kept.0 } else { kept.1 };
    (listed(whole) && crate::voice::kept_whole(json)).then_some(Layout::Whole)
}

/// The layout of a Realtime message, on a socket or on a call's channel.
fn realtime_layout(dir: Dir, message: &Message<'_>) -> Option<Layout> {
    let append = Layout::Fields(&[("/type", Kind::String), ("/audio", Kind::Media)]);
    let delta = Layout::Fields(&[
        ("/type", Kind::String),
        ("/event_id", Kind::String),
        ("/response_id", Kind::String),
        ("/item_id", Kind::String),
        ("/output_index", Kind::Number),
        ("/content_index", Kind::Number),
        ("/delta", Kind::Media),
    ]);
    // An item's content may hold audio: only its text and its transcript are kept.
    let asked = Layout::Fields(&[
        ("/type", Kind::String),
        ("/item/type", Kind::String),
        ("/item/role", Kind::String),
        ("/item/call_id", Kind::String),
        ("/item/output", Kind::String),
        ("/item/content/*/type", Kind::String),
        ("/item/content/*/text", Kind::String),
    ]);
    let item = Layout::Fields(&[
        ("/type", Kind::String),
        ("/event_id", Kind::String),
        ("/previous_item_id", Kind::String),
        ("/previous_item_id", Kind::Null),
        ("/item/id", Kind::String),
        ("/item/type", Kind::String),
        ("/item/status", Kind::String),
        ("/item/role", Kind::String),
        ("/item/name", Kind::String),
        ("/item/call_id", Kind::String),
        ("/item/arguments", Kind::String),
        ("/item/output", Kind::String),
        ("/item/content/*/type", Kind::String),
        ("/item/content/*/text", Kind::String),
        ("/item/content/*/transcript", Kind::String),
        ("/item/content/*/transcript", Kind::Null),
    ]);
    let fields = [
        (Dir::Up, "input_audio_buffer.append", append),
        (Dir::Down, "response.output_audio.delta", delta),
        (Dir::Up, "conversation.item.create", asked),
        (
            Dir::Down,
            "conversation.item.added conversation.item.done",
            item,
        ),
    ];
    voice_layout(dir, message, REALTIME_KEPT, &fields)
}

/// The rules of a Realtime voice socket. The setup, the microphone, a cut
/// and a request to reply cause what follows them. The setup needs the
/// session, the microphone needs the setup's answer, and a tool result needs
/// the reply that made the call to have ended. A cause or a need is declared
/// when a recording pins it.
pub(super) const REALTIME_SOCKET_RULES: LinkRules = LinkRules {
    before_send: |_| true,
    classify: realtime_layout,
    causes: &[typed(&[
        "session.update",
        "input_audio_buffer.append",
        "conversation.item.truncate",
        "response.create",
    ])],
    needs: &[
        (typed(&["session.update"]), typed(&["session.created"])),
        (
            typed(&["input_audio_buffer.append"]),
            typed(&["session.updated"]),
        ),
        (
            typed(&["conversation.item.create"]),
            typed(&["response.done"]),
        ),
    ],
};

fn gpt_live_layout(dir: Dir, message: &Message<'_>) -> Option<Layout> {
    if matches!((dir, message), (Dir::Down, Message::End)) {
        return Some(Layout::Whole);
    }
    let append = Layout::Fields(&[("/type", Kind::String), ("/audio", Kind::Media)]);
    let delta = Layout::Fields(&[("/type", Kind::String), ("/delta", Kind::Media)]);
    let fields = [
        (Dir::Up, "session.input_audio.append", append),
        (Dir::Down, "session.output_audio.delta", delta),
    ];
    voice_layout(dir, message, GPT_LIVE_KEPT, &fields)
}

/// The rules of a Realtime call: its channel's messages are a socket's,
/// its tracks' are runs, and a socket attached to it may end with no close
/// frame after this side's close. On the channel and on an attached socket
/// a setup, a clearing and a request to reply cause what follows them, and
/// a tool result needs the reply that made the call to have ended. A
/// track's run names no kind: no cause or need is its.
pub(super) const REALTIME_CALL_RULES: LinkRules = LinkRules {
    before_send: |_| true,
    classify: |dir, message| {
        let end = matches!((dir, message), (Dir::Down, Message::End)).then_some(Layout::Whole);
        let track = end.or_else(|| crate::peer::track_layout(message));
        track.or_else(|| realtime_layout(dir, message))
    },
    causes: &[typed(&[
        "session.update",
        "output_audio_buffer.clear",
        "response.create",
    ])],
    needs: &[(
        typed(&["conversation.item.create"]),
        typed(&["response.done"]),
    )],
};

/// The rules of a GPT Live session on a peer connection: its tracks' are
/// runs, and on the channel a tool's result and the close cause what
/// follows them, and the result needs the delegation.
pub(super) const GPT_LIVE_CALL_RULES: LinkRules = LinkRules {
    before_send: |_| true,
    classify: |dir, message| {
        crate::peer::track_layout(message).or_else(|| gpt_live_layout(dir, message))
    },
    causes: &[typed(&["session.commentary.append", "session.close"])],
    needs: &[(
        typed(&["session.commentary.append"]),
        typed(&["session.delegation.created"]),
    )],
};

/// The rules of a GPT Live voice socket. The provider sends no close frame:
/// the stream's end after this side's close is kept as the link's end.
pub(super) const GPT_LIVE_SOCKET_RULES: LinkRules = LinkRules {
    before_send: |_| true,
    classify: gpt_live_layout,
    causes: &[typed(&[
        "session.start",
        "session.input_audio.append",
        "session.commentary.append",
        "session.close",
    ])],
    needs: &[
        (
            typed(&["session.input_audio.append"]),
            typed(&["session.started"]),
        ),
        (
            typed(&["session.commentary.append"]),
            typed(&["session.delegation.created"]),
        ),
    ],
};

/// A cell that holds a live voice session on the cassette's links, under a
/// voice wire's `rules`. The body gets the configuration and the links: it
/// opens its session on the links, which are its backend and its clock, and
/// makes no HTTP call.
pub(super) async fn with_openai_voice_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    rules: LinkRules,
    test_body: F,
) where
    F: FnOnce(OpenAIConfig, Links) -> Fut,
    Fut: Future<Output = ()>,
{
    let mode = rig_cassette::http::CassetteMode::current();
    let (cassette, config, links) = openai_voice(spec.into(), rules, mode).await;
    let body = links.drive(test_body(config, links.clone()));
    let result = AssertUnwindSafe(body).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

/// The cassette, the configuration and the links of a voice cell in `mode`.
/// A session that is wrong on purpose takes them in replay, whatever the run records.
pub(super) async fn openai_voice(
    spec: CassetteSpec,
    rules: LinkRules,
    mode: rig_cassette::http::CassetteMode,
) -> (ProviderCassette, OpenAIConfig, Links) {
    let path = crate::cassettes::cassette_path("openai", spec.scenario());
    let (via, origin) = (
        rig_cassette::http::RecordVia::Proxy,
        "https://api.openai.com/v1",
    );
    let cassette = ProviderCassette::start_at(via, "openai", spec, origin, mode, path).await;
    let config =
        OpenAIConfig::new(cassette.api_key("OPENAI_API_KEY")).with_base_url(cassette.base_url());
    let links = cassette.links(rules, rig::rig_tungstenite::TungsteniteClient::new());
    (cassette, config, links)
}

/// How a call's offer is exchanged while recording: with the real origin's
/// configuration and a client of its own, outside the cassette.
pub(super) type Exchange =
    fn(
        OpenAIConfig,
        rig::rig_reqwest::ReqwestClient,
        String,
    ) -> futures::future::BoxFuture<'static, Result<rig::live::Answer, rig::ProviderError>>;

/// [`openai_voice`] for a cell that holds a call on a peer connection. A
/// recording makes the real connection and offers it through `exchange`.
pub(super) async fn openai_call(
    spec: CassetteSpec,
    rules: LinkRules,
    mode: rig_cassette::http::CassetteMode,
    exchange: Exchange,
) -> (ProviderCassette, OpenAIConfig, Links) {
    let path = crate::cassettes::cassette_path("openai", spec.scenario());
    let (via, origin) = (
        rig_cassette::http::RecordVia::Proxy,
        "https://api.openai.com/v1",
    );
    let cassette = ProviderCassette::start_at(via, "openai", spec, origin, mode, path).await;
    let key = cassette.api_key("OPENAI_API_KEY");
    let config = OpenAIConfig::new(key.clone()).with_base_url(cassette.base_url());
    let sockets = rig::rig_tungstenite::TungsteniteClient::new();
    let live = crate::peer::Peers::new(sockets, "oai-events", move |offer| {
        let upstream = OpenAIConfig::new(key.clone()).with_base_url(origin);
        exchange(upstream, rig::rig_reqwest::ReqwestClient::default(), offer)
    });
    let links = cassette.links(rules, live);
    (cassette, config, links)
}

/// [`with_openai_voice_cassette`] for a call on a peer connection.
pub(super) async fn with_openai_call_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    rules: LinkRules,
    exchange: Exchange,
    test_body: F,
) where
    F: FnOnce(OpenAIConfig, Links) -> Fut,
    Fut: Future<Output = ()>,
{
    let mode = rig_cassette::http::CassetteMode::current();
    let (cassette, config, links) = openai_call(spec.into(), rules, mode, exchange).await;
    let body = links.drive(test_body(config, links.clone()));
    let result = AssertUnwindSafe(body).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

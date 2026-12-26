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

const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

fn openai_from_cassette(c: &ProviderCassette) -> OpenAiCassette {
    OpenAiCassette::new(
        c.api_key("OPENAI_API_KEY"),
        c.base_url(),
        rig_test_support::cassettes::local_http(),
    )
}

pub(super) async fn with_openai_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    crate::provider_support::run_cassette(
        "openai",
        spec,
        OPENAI_BASE_URL,
        true,
        openai_from_cassette,
        test_body,
    )
    .await;
}

pub(super) async fn with_openai_long_run_cassette<F, Fut, R>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> R
where
    F: FnOnce(OpenAiCassette, crate::cassettes::CassetteClock) -> Fut,
    Fut: Future<Output = R>,
{
    crate::provider_support::run_cassette_returning(
        "openai",
        spec,
        OPENAI_BASE_URL,
        true,
        openai_from_cassette,
        test_body,
    )
    .await
}

pub(super) async fn with_openai_model_session_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> rig_test_support::model_session::Session
where
    F: FnOnce(OpenAiCassette, crate::cassettes::CassetteClock) -> Fut,
    Fut: Future<Output = rig_test_support::model_session::Session>,
{
    crate::provider_support::run_cassette_returning(
        "openai",
        spec,
        OPENAI_BASE_URL,
        true,
        openai_from_cassette,
        test_body,
    )
    .await
}

/// Runs `test_body` on `route` against `app`, a server on this machine that
/// stands in for a reply shape no configured endpoint sends. Only recording
/// reaches the server, and it stops with the test's runtime.
pub(super) async fn with_openai_local_server_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    route: Route,
    app: axum::Router,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the local OpenAI-compatible server should bind");
    let addr = listener
        .local_addr()
        .expect("the local OpenAI-compatible server should have an address");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("the local OpenAI-compatible server should run");
    });
    crate::provider_support::run_cassette(
        "openai",
        spec,
        &format!("http://{addr}/v1"),
        false,
        |cassette| {
            OpenAiModels::new(
                OpenAIConfig::new("dummy-openai-compatible-key")
                    .with_base_url(cassette.base_url())
                    .with_route(route),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}

pub(super) async fn with_openai_completions_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    crate::provider_support::run_cassette(
        "openai",
        spec,
        OPENAI_BASE_URL,
        false,
        |c| openai_from_cassette(c).chat,
        test_body,
    )
    .await;
}

pub(super) async fn with_openai_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    crate::provider_support::run_cassette_result(
        "openai",
        spec,
        OPENAI_BASE_URL,
        false,
        openai_from_cassette,
        test_body,
    )
    .await
}

pub(super) async fn with_openai_completions_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    crate::provider_support::run_cassette_result(
        "openai",
        spec,
        OPENAI_BASE_URL,
        false,
        |c| openai_from_cassette(c).chat,
        test_body,
    )
    .await
}

pub(super) async fn with_openai_audio_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    crate::provider_support::run_direct_cassette(
        "openai",
        spec,
        OPENAI_BASE_URL,
        |c| OpenAiCassette::new(c.api_key("OPENAI_API_KEY"), c.base_url(), c.direct_http()),
        test_body,
    )
    .await;
}

pub(super) async fn with_openai_websocket_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = crate::provider_support::start_cassette("openai", spec, OPENAI_BASE_URL).await;
    cassette.expect_account_failure(crate::cassettes::AccountFailure::Auth);
    let openai = OpenAiCassette::new(
        "sk-invalid-websocket-edge-matrix-key",
        cassette.base_url(),
        rig_test_support::cassettes::local_http(),
    );
    crate::provider_support::finish_started(cassette, openai, test_body).await;
}

pub(super) async fn with_openai_cassette_bogus_key<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiCassette) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = crate::provider_support::start_cassette("openai", spec, OPENAI_BASE_URL).await;
    cassette.expect_account_failure(crate::cassettes::AccountFailure::Auth);
    let openai = OpenAiCassette::new(
        "sk-invalid-edge-matrix-key",
        cassette.base_url(),
        rig_test_support::cassettes::local_http(),
    );
    crate::provider_support::finish_started(cassette, openai, test_body).await;
}

pub(super) fn recorded_request_id_headers(scenario: &str) -> Vec<Option<String>> {
    crate::provider_support::recorded_request_id_headers("openai", scenario, "x-request-id")
}

pub(super) use crate::provider_support::sse_json_frames;

/// OpenAI's shared provider options: `store`, and `prompt_cache_key` when
/// given.
pub(super) fn shared_options(
    store: Option<bool>,
    prompt_cache_key: Option<&str>,
) -> rig::completion::ProviderOptions {
    use rig::providers::openai::extension::{PROMPT_CACHE_KEY, STORE};
    let mut options = rig::completion::ProviderOptions::new();
    if let Some(store) = store {
        options = options.set(STORE, store);
    }
    if let Some(key) = prompt_cache_key {
        options = options.set(PROMPT_CACHE_KEY, key);
    }
    options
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
    let cassette = crate::provider_support::start_cassette("openai", spec, OPENAI_BASE_URL).await;
    let openai = openai_from_cassette(&cassette);
    let live = rig::tungstenite::TungsteniteClient::new();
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
        ("/event_id", Kind::String),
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
/// when a recording pins it; an earlier one pinned the cut.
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
    let links = cassette.links(rules, rig::tungstenite::TungsteniteClient::new());
    (cassette, config, links)
}

/// [`openai_voice`] for a cell that holds a call on a peer connection. A
/// recording makes the real connection and offers it through `exchange`.
pub(super) async fn openai_call(
    spec: CassetteSpec,
    rules: LinkRules,
    mode: rig_cassette::http::CassetteMode,
    exchange: fn(
        OpenAIConfig,
        rig::rig_reqwest::ReqwestClient,
        String,
    ) -> futures::future::BoxFuture<
        'static,
        Result<rig::live::Answer, rig::ProviderError>,
    >,
) -> (ProviderCassette, OpenAIConfig, Links) {
    let path = crate::cassettes::cassette_path("openai", spec.scenario());
    let (via, origin) = (
        rig_cassette::http::RecordVia::Proxy,
        "https://api.openai.com/v1",
    );
    let cassette = ProviderCassette::start_at(via, "openai", spec, origin, mode, path).await;
    let key = cassette.api_key("OPENAI_API_KEY");
    let config = OpenAIConfig::new(key.clone()).with_base_url(cassette.base_url());
    let sockets = rig::tungstenite::TungsteniteClient::new();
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
    exchange: fn(
        OpenAIConfig,
        rig::rig_reqwest::ReqwestClient,
        String,
    ) -> futures::future::BoxFuture<
        'static,
        Result<rig::live::Answer, rig::ProviderError>,
    >,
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

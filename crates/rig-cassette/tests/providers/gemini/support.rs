use futures::FutureExt;
use rig::providers::gemini::GeminiConfig;
use rig_test_support::cassette_models::GeminiModels;
use std::future::Future;
use std::panic::{AssertUnwindSafe, resume_unwind};

use crate::cassettes::{CassetteSpec, ProviderCassette};

/// Every `generationConfig` object in a recorded scenario's **request** bodies,
/// one per recorded turn. A turn that sent no `generationConfig` at all yields
/// [`serde_json::Value::Null`].
///
/// Per `tests/README.md`'s "assert on the request boundary too": a frozen
/// cassette replays the provider's responses and cannot by itself catch
/// outbound drift. Reading the recorded request back lets a test state its
/// guarantee explicitly instead of leaving it implied by mock body matching,
/// which a future harness change could relax.
///
/// Parses the YAML and indexes into the decoded JSON rather than substring
/// matching the raw file, so an incidental occurrence of a field name elsewhere
/// in the cassette (a response body, a JSON schema property) cannot make an
/// absence assertion silently pass or fail.
pub(super) fn recorded_request_generation_configs(scenario: &str) -> Vec<serde_json::Value> {
    recorded_request_bodies(scenario)
        .into_iter()
        .map(|body| {
            body.get("generationConfig")
                .cloned()
                .unwrap_or(serde_json::Value::Null)
        })
        .collect()
}

/// Every recorded **request** body of a scenario, parsed, in recorded order.
///
/// The general form of [`recorded_request_generation_configs`]. A cell whose
/// claim is about what rig *sent* — a handle present, a field absent — can only
/// prove it here: the response says nothing about which of them the request
/// carried, and a cassette replays regardless.
///
/// Bodyless interactions are skipped rather than treated as an error, because a
/// `cachedContents` scenario records its own `GET` and `DELETE` alongside the
/// completion, and those carry no body by construction. The non-empty assert
/// still catches a scenario that recorded nothing to read.
pub(super) fn recorded_request_bodies(scenario: &str) -> Vec<serde_json::Value> {
    let bodies: Vec<serde_json::Value> =
        crate::cassettes::recorded_interaction_bodies("gemini", scenario)
            .into_iter()
            .filter(|(request, _)| !request.is_empty())
            .map(|(request, _)| {
                serde_json::from_str(&request)
                    .unwrap_or_else(|error| panic!("recorded request body should be JSON: {error}"))
            })
            .collect();

    assert!(
        !bodies.is_empty(),
        "scenario {scenario} recorded no request bodies, so it asserts nothing"
    );
    bodies
}

/// Assert that every recorded `generateContent` request in `scenario` carried
/// `cachedContent` and none of the three fields a cached content owns.
///
/// The cassette's own body matching would fail a request that changed, but only
/// as an opaque "no recorded interaction matched" — this states the guarantee,
/// so a cell about reading from a cache cannot quietly become a cell about
/// something else.
///
/// `cachedContents` lifecycle calls are skipped, and a top-level `model` is what
/// identifies them rather than the absence of `contents`: a cache created with
/// `NewCachedContent::content(..)` carries `contents` too, and would otherwise
/// be held to a rule written for completions — failing for want of a handle it
/// is in the middle of minting. `generateContent` never carries `model` in the
/// body; the model is in the path.
pub(super) fn assert_recorded_requests_read_from_a_cache(scenario: &str) {
    let mut generate_requests = 0;
    for (turn, body) in recorded_request_bodies(scenario).iter().enumerate() {
        let is_completion = body.get("contents").is_some_and(|c| !c.is_null())
            && body.get("model").is_none_or(serde_json::Value::is_null);
        if !is_completion {
            continue;
        }
        generate_requests += 1;
        assert!(
            body.get("cachedContent")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|handle| handle.starts_with("cachedContents/")),
            "{scenario} turn {turn}: this cell is about reading from a cache, so every \
             generateContent request has to carry the handle: {body}"
        );
        for field in ["systemInstruction", "tools", "toolConfig"] {
            assert!(
                body.get(field).is_none_or(serde_json::Value::is_null),
                "{scenario} turn {turn}: the cache owns {field}, so the request must not carry \
                 its own — and the provider would reject it: {body}"
            );
        }
    }
    assert!(
        generate_requests > 0,
        "{scenario} recorded no generateContent request, so it proves nothing about caching"
    );
}

/// Assert that no recorded request for `scenario` carried a `generationConfig`
/// field the caller never set.
///
/// `expected` lists the fields the test *did* ask for, as
/// `(field, Some(json_value))`; every other sampling field must be absent from
/// the wire so Gemini applies the model's own documented default.
pub(super) fn assert_recorded_sampling_fields(
    scenario: &str,
    expected: &[(&str, serde_json::Value)],
) {
    // The fields a non-`None` `Default` would inject.
    const SAMPLING_FIELDS: &[&str] = &["maxOutputTokens", "temperature"];

    for (turn, config) in recorded_request_generation_configs(scenario)
        .iter()
        .enumerate()
    {
        for field in SAMPLING_FIELDS {
            let recorded = config.get(*field);
            match expected.iter().find(|(name, _)| name == field) {
                Some((_, want)) => assert_eq!(
                    recorded,
                    Some(want),
                    "{scenario} turn {turn}: generationConfig.{field} must reach Gemini as the \
                     caller set it; a dropped value silently hands the turn back to the model's \
                     own default"
                ),
                None => assert_eq!(
                    recorded, None,
                    "{scenario} turn {turn}: generationConfig.{field} must stay off the wire when \
                     the caller never set it — rig#2322 injected a hardcoded \
                     maxOutputTokens=4096/temperature=1.0 here, capping the turn far below the \
                     caller's budget"
                ),
            }
        }
    }
}

/// Every recorded **response** body of a scenario, in recorded order.
///
/// The response side of [`recorded_request_generation_configs`]. Returned raw
/// rather than parsed because the two Gemini transports disagree on the
/// envelope — `generateContent` answers with one JSON object, and
/// `streamGenerateContent` with an SSE stream of them — while the question a
/// matrix cell asks of the bytes ("did the provider actually send the part
/// kind this cell is about?") is the same either way.
pub(super) fn recorded_response_bodies(scenario: &str) -> Vec<String> {
    let bodies: Vec<String> = crate::cassettes::recorded_interaction_bodies("gemini", scenario)
        .into_iter()
        .map(|(_, response)| response)
        .collect();

    assert!(
        !bodies.is_empty(),
        "scenario {scenario} recorded no interactions, so it asserts nothing"
    );
    bodies
}

/// Assert that `scenario` actually recorded the Gemini part kinds it is about.
///
/// A matrix cell whose provider turn silently stopped producing the shape
/// under test would keep passing while covering nothing; asserting against the
/// recorded bytes makes the cell's premise part of the test rather than an
/// assumption about what the model chose to do on recording day.
pub(super) fn assert_recorded_response_contains(scenario: &str, needles: &[&str]) {
    let bodies = recorded_response_bodies(scenario);
    for needle in needles {
        assert!(
            bodies.iter().any(|body| body.contains(needle)),
            "{scenario}: no recorded response body carries {needle:?}, so this cell does not \
             exercise the shape it claims to cover"
        );
    }
}

/// The mirror of [`assert_recorded_response_contains`]: a cell whose premise
/// is the *absence* of a wire shape has to prove that too, or it silently
/// becomes a duplicate of the cell next to it.
pub(super) fn assert_recorded_response_excludes(scenario: &str, needles: &[&str]) {
    let bodies = recorded_response_bodies(scenario);
    for needle in needles {
        assert!(
            bodies.iter().all(|body| !body.contains(needle)),
            "{scenario}: a recorded response body carries {needle:?}, which this cell exists to \
             show is absent"
        );
    }
}

async fn gemini_cassette(spec: impl Into<CassetteSpec>) -> (ProviderCassette, GeminiConfig) {
    let cassette = ProviderCassette::start(
        &crate::cassettes::cassette_root(),
        "gemini",
        spec,
        "https://generativelanguage.googleapis.com",
    )
    .await;
    let gemini =
        GeminiConfig::new(cassette.api_key("GEMINI_API_KEY")).with_base_url(cassette.base_url());

    (cassette, gemini)
}

/// Automatic-caching long runs
/// (`crates/rig-cassette/fixtures/cassettes/gemini/auto_caching/`). The body
/// gets the client and the session's recorded clock, which the cache book
/// reads so its time-dependent decisions replay; it returns whatever the
/// test wants to assert on after the session is finished.
pub(super) async fn with_gemini_auto_caching_cassette<F, Fut, R>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> R
where
    F: FnOnce(rig::providers::gemini::Gemini, crate::cassettes::CassetteClock) -> Fut,
    Fut: Future<Output = R>,
{
    let spec = spec.into();
    let (cassette, config) = gemini_cassette(spec).await;
    let client = config.connect(rig_test_support::cassettes::local_http());
    let clock = cassette.clock();
    let result = AssertUnwindSafe(test_body(client, clock))
        .catch_unwind()
        .await;
    crate::cassettes::checkpoint_attempt(&cassette, "gemini", spec.scenario()).await;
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

pub(super) async fn with_gemini_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(GeminiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let spec = spec.into();
    let (cassette, client) = gemini_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(GeminiModels::new(
        client,
        rig_test_support::cassettes::local_http(),
    )))
    .catch_unwind()
    .await;
    crate::cassettes::checkpoint_attempt(&cassette, "gemini", spec.scenario()).await;
    cassette.finish_after_test(result).await;
}

/// [`with_gemini_cassette`], with `check` run on what the session
/// recorded before the recording is written (`cassettes::finish_checked`).
pub(super) async fn with_gemini_checked_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
    check: impl FnOnce(&std::path::Path, &str),
) where
    F: FnOnce(GeminiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let spec = spec.into();
    let (cassette, bound) = gemini_cassette(spec).await;
    let result = AssertUnwindSafe(test_body(GeminiModels::new(
        bound,
        rig_test_support::cassettes::local_http(),
    )))
    .catch_unwind()
    .await;
    crate::cassettes::checkpoint_attempt(&cassette, "gemini", spec.scenario()).await;
    crate::cassettes::finish_checked(cassette, "gemini", spec.scenario(), result, check).await;
}

/// Bogus-key variant for recording real 401/403s for the error matrix.
pub(super) async fn with_gemini_cassette_bogus_key<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(GeminiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = ProviderCassette::start(
        &crate::cassettes::cassette_root(),
        "gemini",
        spec,
        "https://generativelanguage.googleapis.com",
    )
    .await;
    // The rejected credential is this wrapper's subject.
    cassette.expect_account_failure(crate::cassettes::AccountFailure::Auth);
    let client = GeminiConfig::new(cassette.bogus_api_key()).with_base_url(cassette.base_url());
    let result = AssertUnwindSafe(test_body(GeminiModels::new(
        client,
        rig_test_support::cassettes::local_http(),
    )))
    .catch_unwind()
    .await;
    cassette.finish_after_test(result).await;
}

/// Run `body`, then delete `handles` — including when `body` panics.
///
/// Gemini bills `cachedContents` storage per token-hour from the moment
/// `create` returns until the delete lands, so an assertion that takes a cell
/// down between the two leaks a billed cache until its TTL lapses. That only
/// costs money under `RIG_PROVIDER_TEST_MODE=record` — which is exactly when a
/// newly written assertion is most likely to be the one that fails.
///
/// The failure is *caught* rather than threaded back as a `Result` because the
/// checks these cells run are not all this suite's to reshape: `run_cache_probe`
/// and `assert_cache_conformance` (`test-support/rig-test-support/src/cache_conformance.rs`) are
/// shared by every provider's cache suite and panic from the inside, as does
/// every `.expect()` on an intermediate `get`/`list`/`update_expiry`.
///
/// Delete failures are treated differently on the two paths, and the asymmetry
/// is the point:
///
/// * the body panicked — the body's panic wins, because a cleanup that also
///   failed must never overwrite the assertion actually under test;
/// * the body passed — a delete that failed *is* the leak this exists to
///   prevent, so it fails the cell.
///
/// Every handle is attempted regardless of the ones before it failing, so a
/// cell holding three caches cannot leak two because the first delete 500'd.
pub(super) async fn always_deleting_cached_contents<Fut>(
    client: &GeminiModels,
    handles: &[String],
    body: Fut,
) where
    Fut: Future<Output = ()>,
{
    always_deleting_cached_contents_reporting(client, handles, body, |warning| {
        // libtest prints captured stderr under the failing test, which is
        // exactly when someone needs this.
        eprintln!("{warning}");
    })
    .await;
}

/// [`always_deleting_cached_contents`] with the leak warning routed somewhere a
/// test can read it.
///
/// The warning only fires when the body panicked *and* the cleanup failed, and
/// on that path the body's panic is re-raised — so from the outside the guard is
/// indistinguishable from one that never warned at all. Left on `eprintln!`, the
/// whole block could be deleted with all four cells still green, and the one
/// path that names a still-billing handle would be gone silently.
async fn always_deleting_cached_contents_reporting<Fut, R>(
    client: &GeminiModels,
    handles: &[String],
    body: Fut,
    report: R,
) where
    Fut: Future<Output = ()>,
    R: FnOnce(String),
{
    let outcome = AssertUnwindSafe(body).catch_unwind().await;

    let caches = client.cached_contents();
    let mut failures = Vec::new();
    for handle in handles {
        if let Err(error) = caches.delete(handle).await {
            failures.push(format!("{handle}: {error}"));
        }
    }

    if let Err(payload) = outcome {
        if !failures.is_empty() {
            // The body's panic wins the cell, but a cleanup that also failed
            // leaves a billed cache behind, and this is the only place its
            // handle is ever named.
            report(format!(
                "WARNING: cached contents left billing after a failed cell — delete by hand: {}",
                failures.join("; ")
            ));
        }
        resume_unwind(payload);
    }
    assert!(
        failures.is_empty(),
        "every cached content a cell creates must be deleted — storage bills until it lands: {}",
        failures.join("; ")
    );
}

const fn holds(pointer: &'static str) -> rig_cassette::http::link::Like {
    rig_cassette::http::link::Like {
        pointer,
        values: &[],
    }
}

/// The rules of a Gemini Live voice socket. A message is named by its one
/// key, and holds no other but the usage beside server content. The
/// microphone and a model turn's audio keep their listed fields and no
/// payload. The setup, a tool call and its answer, and server content with
/// no audio are whole, unless one holds what `kept_whole` refuses, as a
/// setup with a handle to resume a session does. Any other message refuses
/// the recording. The setup and the microphone cause what follows them, the
/// microphone needs the setup to be complete, and a tool's answer needs its
/// call. A cause or a need is declared when a recording pins it.
pub(super) const GEMINI_LIVE_SOCKET_RULES: rig_cassette::http::link::LinkRules = {
    use rig_cassette::http::link::{Dir, Kind, Layout, LinkRules, Message};
    LinkRules {
        before_send: |_| true,
        classify: |dir, message| {
            let has =
                |message: &serde_json::Value, pointer: &str| message.pointer(pointer).is_some();
            // The message is the one named `key`, with at most `beside` beside it.
            let only = |message: &serde_json::Value, key: &str, beside: &str| {
                let mut keys = message.as_object().into_iter().flatten();
                has(message, &format!("/{key}"))
                    && keys.all(|(found, _)| found == key || found == beside)
                    && crate::voice::kept_whole(message)
            };
            match (dir, message) {
                (Dir::Up, Message::Json(sent)) if has(sent, "/realtimeInput") => {
                    Some(Layout::Fields(&[
                        ("/realtimeInput/audio/data", Kind::Media),
                        ("/realtimeInput/audio/mimeType", Kind::String),
                    ]))
                }
                (Dir::Up, Message::Json(sent))
                    if only(sent, "setup", "") || only(sent, "toolResponse", "") =>
                {
                    Some(Layout::Whole)
                }
                (Dir::Down, Message::Json(read)) if has(read, "/serverContent/modelTurn") => {
                    Some(Layout::Fields(&[
                        (
                            "/serverContent/modelTurn/parts/*/inlineData/data",
                            Kind::Media,
                        ),
                        (
                            "/serverContent/modelTurn/parts/*/inlineData/mimeType",
                            Kind::String,
                        ),
                    ]))
                }
                (Dir::Down, Message::Json(read))
                    if only(read, "serverContent", "usageMetadata")
                        || only(read, "setupComplete", "")
                        || only(read, "toolCall", "") =>
                {
                    Some(Layout::Whole)
                }
                (Dir::Up, Message::Close(None)) => Some(Layout::Whole),
                (Dir::Down, Message::Close(_)) => Some(Layout::Fields(&[])),
                _ => None,
            }
        },
        causes: &[holds("/setup"), holds("/realtimeInput")],
        needs: &[
            (holds("/realtimeInput"), holds("/setupComplete")),
            (holds("/toolResponse"), holds("/toolCall")),
        ],
    }
};

/// A cell that holds a Gemini Live session on the cassette's links. The
/// body gets the configuration and the links: it opens its session on
/// the links, which are its backend and its clock, and makes no HTTP call.
pub(super) async fn with_gemini_voice_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(GeminiConfig, rig_cassette::http::link::Links) -> Fut,
    Fut: Future<Output = ()>,
{
    let mode = rig_cassette::http::CassetteMode::current();
    let (cassette, config, links) = gemini_voice(spec.into(), mode).await;
    let body = links.drive(test_body(config, links.clone()));
    let result = std::panic::AssertUnwindSafe(body).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

/// The cassette, the configuration and the links of a voice cell in `mode`.
/// A session that is wrong on purpose takes them in replay, whatever the run records.
pub(super) async fn gemini_voice(
    spec: CassetteSpec,
    mode: rig_cassette::http::CassetteMode,
) -> (
    ProviderCassette,
    GeminiConfig,
    rig_cassette::http::link::Links,
) {
    let path = crate::cassettes::cassette_path("gemini", spec.scenario());
    let via = rig_cassette::http::RecordVia::Proxy;
    let origin = "https://generativelanguage.googleapis.com";
    let cassette = ProviderCassette::start_at(via, "gemini", spec, origin, mode, path).await;
    let config =
        GeminiConfig::new(cassette.api_key("GEMINI_API_KEY")).with_base_url(cassette.base_url());
    let live = rig::rig_tungstenite::TungsteniteClient::new();
    let links = cassette.links(GEMINI_LIVE_SOCKET_RULES, live);
    (cassette, config, links)
}

#[cfg(test)]
mod always_deleting_cached_contents_tests {
    use super::*;
    use axum::http::StatusCode;
    use std::sync::{Arc, Mutex};

    /// A `cachedContents` endpoint that logs every request it sees and answers
    /// `status` with `{}` — enough for `delete`, which discards its body.
    ///
    /// Local rather than a cassette because the behaviour under test is the
    /// *failure* path, and a fixture only ever records a passing run.
    async fn stub_cached_contents(
        seen: Arc<Mutex<Vec<String>>>,
        status: StatusCode,
    ) -> (GeminiModels, tokio::task::JoinHandle<()>) {
        let app = axum::Router::new().fallback(axum::routing::any(
            move |method: axum::http::Method, uri: axum::http::Uri| {
                let seen = Arc::clone(&seen);
                async move {
                    seen.lock()
                        .expect("stub log should not be poisoned")
                        .push(format!("{method} {}", uri.path()));
                    (status, "{}")
                }
            },
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("stub should bind");
        let addr = listener.local_addr().expect("stub should have an address");
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub should serve");
        });
        let client = GeminiModels::new(
            GeminiConfig::new("stub-key").with_base_url(format!("http://{addr}")),
            rig_test_support::cassettes::local_http(),
        );

        (client, server)
    }

    /// The guard must issue the delete when the body panics, and must let the
    /// *body's* panic be what the runner reports.
    ///
    /// This is the whole reason the guard exists and the one path no fixture
    /// covers: a regression that dropped the cleanup would keep every recorded
    /// cell green while leaking a billed cache on every failed recording run,
    /// and one that reported the cleanup's failure instead would hide the
    /// assertion the cell was written to make.
    #[tokio::test]
    async fn a_panicking_body_still_deletes_and_still_reports_its_own_failure() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (client, _stub) = stub_cached_contents(Arc::clone(&seen), StatusCode::OK).await;

        let panicked = AssertUnwindSafe(always_deleting_cached_contents(
            &client,
            &["cachedContents/leaky".to_owned()],
            async { panic!("the assertion under test failed") },
        ))
        .catch_unwind()
        .await
        .expect_err("the body's panic should propagate");

        assert_eq!(
            panicked.downcast_ref::<&str>().copied(),
            Some("the assertion under test failed"),
            "the guard must surface the body's failure, not the cleanup's"
        );
        assert_eq!(
            seen.lock()
                .expect("stub log should not be poisoned")
                .as_slice(),
            ["DELETE /v1beta/cachedContents/leaky"],
            "the cache must be deleted even though the body panicked"
        );
    }

    /// A cleanup delete that fails after a *passing* body is itself the leak,
    /// so it has to fail the cell rather than pass quietly — and the failure has
    /// to name the handle, because that is the string someone needs to delete
    /// the cache by hand.
    #[tokio::test]
    async fn a_cleanup_delete_that_fails_after_a_passing_body_fails_the_cell() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (client, _stub) =
            stub_cached_contents(Arc::clone(&seen), StatusCode::INTERNAL_SERVER_ERROR).await;

        let panicked = AssertUnwindSafe(always_deleting_cached_contents(
            &client,
            &["cachedContents/undeletable".to_owned()],
            async {},
        ))
        .catch_unwind()
        .await
        .expect_err("a cleanup delete that fails should fail the cell");

        let message = panicked
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(
            message.contains("cachedContents/undeletable"),
            "the failure should name the handle that is still being billed: {message}"
        );
    }

    /// One handle failing to delete must not strand the handles after it.
    ///
    /// The pagination cell creates three caches; an early 500 that aborted the
    /// loop would leak two of them, which is the same bug as no cleanup at all
    /// for two thirds of the cost.
    #[tokio::test]
    async fn every_handle_is_deleted_even_when_an_earlier_delete_fails() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (client, _stub) =
            stub_cached_contents(Arc::clone(&seen), StatusCode::INTERNAL_SERVER_ERROR).await;

        let _ = AssertUnwindSafe(always_deleting_cached_contents(
            &client,
            &[
                "cachedContents/one".to_owned(),
                "cachedContents/two".to_owned(),
                "cachedContents/three".to_owned(),
            ],
            async {},
        ))
        .catch_unwind()
        .await;

        assert_eq!(
            seen.lock()
                .expect("stub log should not be poisoned")
                .as_slice(),
            [
                "DELETE /v1beta/cachedContents/one",
                "DELETE /v1beta/cachedContents/two",
                "DELETE /v1beta/cachedContents/three",
            ],
            "a failed delete must not abandon the handles behind it"
        );
    }

    /// The cell that decides the asymmetry: a body that panicked *and* a
    /// cleanup that failed.
    ///
    /// Neither test above can see the ordering — the panicking-body case stubs
    /// `OK`, so there is no cleanup failure to lose to, and the two 500 cases
    /// pass a body that never panics. Swap the `resume_unwind` and the
    /// `failures` assert and all three stay green while the assertion the cell
    /// was written to make is replaced by the delete's 500. That is exactly
    /// what a failed recording run looks like: the new assertion fails, and the
    /// delete that follows it answers 403 because the cache is already gone.
    #[tokio::test]
    async fn a_failing_cleanup_never_overwrites_a_panicking_body() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (client, _stub) =
            stub_cached_contents(Arc::clone(&seen), StatusCode::INTERNAL_SERVER_ERROR).await;

        let warnings = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&warnings);
        let panicked = AssertUnwindSafe(always_deleting_cached_contents_reporting(
            &client,
            &["cachedContents/leaky".to_owned()],
            async { panic!("the assertion under test failed") },
            move |warning| {
                collected
                    .lock()
                    .expect("warning sink should not be poisoned")
                    .push(warning);
            },
        ))
        .catch_unwind()
        .await
        .expect_err("the body's panic should propagate");

        assert_eq!(
            panicked.downcast_ref::<&str>().copied(),
            Some("the assertion under test failed"),
            "a cleanup that also failed must not overwrite the assertion under test"
        );
        assert_eq!(
            seen.lock()
                .expect("stub log should not be poisoned")
                .as_slice(),
            ["DELETE /v1beta/cachedContents/leaky"],
            "the delete must still be attempted, even though its failure is discarded"
        );

        // The panic is re-raised either way, so this warning is the *only*
        // trace the still-billing cache leaves. Without this assertion the
        // whole block can be deleted with every cell still green.
        let warnings = warnings
            .lock()
            .expect("warning sink should not be poisoned");
        let [warning] = warnings.as_slice() else {
            panic!("a discarded cleanup failure must still be reported: {warnings:?}");
        };
        assert!(
            warning.contains("cachedContents/leaky"),
            "the warning has to name the handle — it is what someone types to delete it by hand: \
             {warning}"
        );
    }

    /// The converse: a cleanup that *succeeded* after a panicking body has
    /// nothing to report, so a reader is not sent hunting for a cache that is
    /// already gone.
    #[tokio::test]
    async fn a_clean_cleanup_after_a_panicking_body_reports_no_leak() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (client, _stub) = stub_cached_contents(Arc::clone(&seen), StatusCode::OK).await;

        let warnings = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&warnings);
        let _ = AssertUnwindSafe(always_deleting_cached_contents_reporting(
            &client,
            &["cachedContents/tidy".to_owned()],
            async { panic!("the assertion under test failed") },
            move |warning| {
                collected
                    .lock()
                    .expect("warning sink should not be poisoned")
                    .push(warning);
            },
        ))
        .catch_unwind()
        .await;

        assert!(
            warnings
                .lock()
                .expect("warning sink should not be poisoned")
                .is_empty(),
            "the cache was deleted; there is no leak to warn about"
        );
    }
}

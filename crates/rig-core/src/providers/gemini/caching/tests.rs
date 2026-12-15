use super::*;
use crate::http_client::{self, Error, RequestBody, ResponseBody};
use crate::wasm_compat::WasmCompatSend;
use http::Response;

/// A spec's cached-read ratio comes from its pricing; a spec with no price
/// keeps the default, as does every other parameter.
#[test]
fn a_policy_for_a_spec_reads_its_cached_ratio_from_its_pricing() {
    let gemini = crate::providers::registry::ProviderId::catalog(super::super::PROVIDER_NAME)
        .expect("a catalog vendor");
    let spec = crate::catalog::Catalog::builtin()
        .get_exact(gemini, "gemini-4-neon")
        .expect("listed");
    let neon = AutoCache::for_spec(spec);
    assert!((neon.cached_ratio - 0.05).abs() < 1e-9, "{neon:?}");
    assert_eq!(
        AutoCache {
            cached_ratio: AutoCache::default().cached_ratio,
            ..neon
        },
        AutoCache::default()
    );
    let unpriced = crate::catalog::ModelSpec::new(gemini, "x-rig-unlisted");
    assert_eq!(AutoCache::for_spec(&unpriced), AutoCache::default());
}

/// Prices the ratio cannot come from keep the default ratio: no cached-read
/// price, a negative one, and an input price of zero to divide by. A
/// positive pair gives their quotient.
#[test]
fn a_policy_keeps_the_default_ratio_for_prices_it_cannot_divide() {
    let pricing = |input, cache_read| {
        let mut pricing = crate::catalog::Pricing::new(input, 1.0);
        pricing.cache_read = cache_read;
        pricing
    };
    for unusable in [
        pricing(1.0, None),
        pricing(1.0, Some(-0.1)),
        pricing(0.0, Some(0.0)),
    ] {
        assert_eq!(
            AutoCache::priced(Some(&unusable)),
            AutoCache::default(),
            "{unusable:?}"
        );
    }
    assert_eq!(AutoCache::priced(None), AutoCache::default());
    let priced = AutoCache::priced(Some(&pricing(2.0, Some(0.5))));
    assert!((priced.cached_ratio - 0.25).abs() < 1e-9, "{priced:?}");
}

/// A body's digests and token estimates, pinned: a saved [`Lease`] names its
/// prefix by digest, so a change to how bodies are read must not move them,
/// and the estimates steer when a cache is made.
#[test]
fn digests_and_estimates_are_pinned() {
    let body = br#"{"contents":[{"parts":[{"text":"Hi","thought":false}],"role":"user"},{"parts":[{"thoughtSignature":"c2lnbmF0dXJl","functionCall":{"args":{"b":1.5,"a":[1,2.0]},"name":"read"}}],"role":"model"},{"parts":[{"functionResponse":{"name":"read","response":{"result":"fn main() {}\n"}},"thought":false}],"role":"user"}],"generationConfig":{"temperature":0.0},"safetySettings":null,"toolConfig":null,"systemInstruction":{"parts":[{"text":"Be brief.","thought":false}],"role":"model"},"tools":[{"functionDeclarations":[{"name":"read","description":"Read a file.","parametersJsonSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],"codeExecution":null}]}"#;
    let parsed = parse(body).expect("the body parses");
    let Digested {
        d,
        prefix,
        contents: estimates,
    } = digests("gemini-3.8-flash", &parsed);
    assert_eq!(
        d,
        [
            "ea4a272c8066da518a40f5600614c38b178580e5cb4e9056d6554ad49d7c5172",
            "497aa92d0d210ddfe4842f186746d1f2e845ff8197a2ede95749ef8795282d6e",
            "452fe3da26f9e23d58e6ef98f94ff2de85b4c1d90de7909f145275b42b4feaa7",
            "ce7230db1669c2c1c1e10ad42765296121cee0375336be07f438d04d526b50f7",
        ]
    );
    assert_eq!((prefix, estimates), (63, vec![13, 22, 29]));
}

/// A body's repeated key keeps its first place and its last value, as a
/// map does, and a `cachedContent` that is not null marks the body cached.
#[test]
fn a_parsed_body_reads_a_repeated_key_as_a_map_does() {
    let parsed =
        parse(br#"{"model":"a","contents":[],"cachedContent":"cachedContents/c","model":"b"}"#)
            .expect("the body parses");
    assert!(parsed.has_cached_content);
    let rest: Vec<(&str, &str)> = parsed
        .rest
        .iter()
        .map(|(key, value)| (key.as_str(), value.get()))
        .collect();
    assert_eq!(
        rest,
        [
            ("model", r#""b""#),
            ("cachedContent", r#""cachedContents/c""#)
        ]
    );
    let uncached = parse(br#"{"contents":[],"cachedContent":null}"#).expect("the body parses");
    assert!(!uncached.has_cached_content);
}

/// A book shows its policy and cache-name prefix, not the caches it holds.
#[test]
fn a_book_shows_its_policy_and_prefix() {
    let book = CacheBook::new(AutoCache::default()).with_display_prefix("run-");
    assert_eq!(book.policy(), AutoCache::default());
    let shown = format!("{book:?}");
    assert!(
        shown.starts_with("CacheBook { policy: AutoCache {")
            && shown.ends_with(r#"display_prefix: "run-", .. }"#),
        "{shown}"
    );
}

/// Answers `cachedContents` creates with `cachedContents/cache-<n>`, extends
/// with a 403 and every other request with a short reply, recording the cache
/// each one read. A create waits for `.1`. A cache named in `.2` answers a
/// read with 403. `.3` keeps the last inline body.
#[derive(Clone, Default)]
struct CacheServer(
    Arc<Mutex<(usize, Vec<Option<String>>)>>,
    Arc<futures::lock::Mutex<()>>,
    Arc<Mutex<HashSet<String>>>,
    Arc<Mutex<Vec<u8>>>,
);

impl crate::driver::Transport<super::super::completion::GenerateContent> for CacheServer {
    fn send(
        &self,
        payload: crate::wire::Encoded,
        _: crate::driver::Exchange,
    ) -> crate::driver::Opening<crate::wire::WireFrame> {
        use crate::driver::{Opened, Opening};
        use crate::error::ProviderError;
        use crate::wire::WireFrame;

        let refused =
            |status| Opening::failed(ProviderError::from_http_response(status, "refused"));
        let reply = |text: String| Opened::new(futures::stream::iter([Ok(WireFrame::Text(text))]));
        let path = payload.request.uri().path();
        if payload.request.method() == http::Method::PATCH {
            return refused(http::StatusCode::FORBIDDEN);
        }
        if path.ends_with("/cachedContents") {
            let (seen, gate) = (self.0.clone(), self.1.clone());
            return Opening::new(async move {
                drop(gate.lock().await);
                let mut seen = crate::lock(&seen);
                seen.0 += 1;
                let cache = serde_json::json!({
                    "name": format!("cachedContents/cache-{}", seen.0),
                    "usageMetadata": {"totalTokenCount": 2048}
                });
                Ok(reply(cache.to_string()))
            });
        }
        let body = crate::test_utils::json_body(&payload.request);
        let read = body.get("cachedContent").and_then(|name| name.as_str());
        if read.is_none()
            && let crate::wire::Body::Bytes(bytes) = payload.request.into_body()
        {
            *crate::lock(&self.3) = bytes;
        }
        let mut seen = crate::lock(&self.0);
        seen.1.push(read.map(str::to_owned));
        if read.is_some_and(|name| self.2.lock().expect("refused").contains(name)) {
            let error = ProviderError::from_http_response(http::StatusCode::FORBIDDEN, "refused");
            return Opening::ready(Opened::new(futures::stream::iter([Err(error)])));
        }
        Opening::ready(reply(
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "ok"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {"promptTokenCount": 2050, "candidatesTokenCount": 1}
            })
            .to_string(),
        ))
    }
}

/// Answers every `cachedContents` delete once `.1` is free, recording the
/// names. While `.2` is set it answers 500.
#[derive(Clone, Default)]
struct DeleteServer(
    Arc<Mutex<Vec<String>>>,
    Arc<futures::lock::Mutex<()>>,
    Arc<std::sync::atomic::AtomicBool>,
);

impl crate::driver::Transport<super::super::cached_content::CachedContents> for DeleteServer {
    fn send(
        &self,
        payload: crate::wire::Encoded,
        _: crate::driver::Exchange,
    ) -> crate::driver::Opening<crate::wire::WireFrame> {
        let path = payload.request.uri().path().trim_start_matches("/v1beta/");
        crate::lock(&self.0).push(path.to_owned());
        let (gate, refused) = (self.1.clone(), self.2.clone());
        crate::driver::Opening::new(async move {
            drop(gate.lock().await);
            if refused.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(crate::error::ProviderError::from_http_response(
                    http::StatusCode::INTERNAL_SERVER_ERROR,
                    "refused",
                ));
            }
            Ok(crate::driver::Opened::new(futures::stream::iter([Ok(
                crate::wire::WireFrame::Text("{}".to_owned()),
            )])))
        })
    }
}

/// A shared-prefix cache that a later call read is replaced by the next call
/// after it expires, and that call reads the replacement. One nobody read
/// again is replaced only after a run of calls shows a read would pay, so no
/// spacing of calls keeps making caches nobody reads. A cache that would not
/// live to its line's next call is never made, and a request whose extend
/// found its cache gone goes inline.
#[tokio::test]
async fn an_expired_shared_prefix_cache_is_replaced() {
    use crate::completion::CompletionRequest;
    use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};
    use std::sync::atomic::{AtomicU64, Ordering};

    let clock = Arc::new(AtomicU64::new(1000));
    let clocked = |policy| {
        let reading = clock.clone();
        CacheBook::new(policy).with_clock(move || reading.load(Ordering::SeqCst))
    };
    let book = clocked(AutoCache::default());
    let server = CacheServer::default();
    let caching = |book: &CacheBook, server: &CacheServer| {
        crate::driver::Model::new(
            GenerateContent::new(GeminiConfig::new("test-key"), "gemini-2.5-flash"),
            server.clone(),
        )
        .caching(book)
    };
    let model = caching(&book, &server);
    let ask = |n: u64| CompletionRequest::new(format!("question {n}")).preamble("x".repeat(8192));

    // The second conversation on the prefix shares it, so it is cached.
    for n in 0..3 {
        model.call(ask(n)).await.expect("the call answers");
    }
    clock.store(1000 + 3600, Ordering::SeqCst);
    model.call(ask(3)).await.expect("the call answers");
    clock.fetch_add(2 * MAX_TTL_SECS, Ordering::SeqCst);
    for _ in 0..3 {
        model.call(ask(3)).await.expect("the call answers");
    }

    assert_eq!(
        crate::lock(&server.0).1,
        [
            None,
            Some("cachedContents/cache-1".to_owned()),
            Some("cachedContents/cache-1".to_owned()),
            Some("cachedContents/cache-2".to_owned()),
            None,
            None,
            Some("cachedContents/cache-3".to_owned())
        ]
    );

    // Two questions taking turns raise a 5 second TTL to twice their gap,
    // which still ends before each one's next call.
    let short = clocked(AutoCache {
        ttl: Duration::from_secs(EXPIRY_MARGIN_SECS),
        ..AutoCache::default()
    });
    let server = CacheServer::default();
    let model = caching(&short, &server);
    for n in 0..8 {
        model.call(ask(n % 2)).await.expect("the call answers");
        clock.fetch_add(2, Ordering::SeqCst);
    }
    assert_eq!(*crate::lock(&server.0), (0, vec![None; 8]));

    // A new conversation each TTL: every call is on a line of its own, and
    // none would read what the one before it made.
    let hourly = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&hourly, &server);
    for n in 0..8 {
        model.call(ask(n)).await.expect("the call answers");
        clock.fetch_add(3600, Ordering::SeqCst);
    }
    assert_eq!(*crate::lock(&server.0), (0, vec![None; 8]));

    // Two questions, then a pause past the TTL: the first pair's cache is
    // read by no other request, so no later pair replaces it.
    let bursts = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&bursts, &server);
    for n in 0..16 {
        model.call(ask(n)).await.expect("the call answers");
        clock.fetch_add(if n % 2 == 0 { 1 } else { 3700 }, Ordering::SeqCst);
    }
    assert_eq!(server.0.lock().expect("seen").0, 1);

    // Reading a cache close to expiry extends it first; the 403 means gone.
    let extending = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&extending, &server);
    for n in [0, 1] {
        model.call(ask(n)).await.expect("the call answers");
    }
    clock.fetch_add(3000, Ordering::SeqCst);
    model.call(ask(1)).await.expect("the call answers");
    assert_eq!(
        server.0.lock().expect("seen").1,
        [None, Some("cachedContents/cache-1".to_owned()), None]
    );
    assert!(extending.leases().is_empty());

    // A read the server refuses is resent inline, once.
    let lost = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&lost, &server);
    for n in [0, 1] {
        model.call(ask(n)).await.expect("the call answers");
    }
    let name = "cachedContents/cache-1".to_owned();
    server.2.lock().expect("refused").insert(name.clone());
    model.call(ask(1)).await.expect("the call answers");
    assert_eq!(
        server.0.lock().expect("seen").1,
        [None, Some(name.clone()), Some(name), None]
    );

    // A close waits for the create in flight and deletes its cache; the one
    // queued behind it never makes one.
    let closing = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&closing, &server);
    model.call(ask(0)).await.expect("the call answers");
    let held = server.1.lock().await;
    let (mut first, mut second) = (Box::pin(model.call(ask(1))), Box::pin(model.call(ask(2))));
    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(futures::poll!(second.as_mut()).is_pending());
    let deletes = crate::driver::Model::new(
        super::super::cached_content::CachedContents::new(GeminiConfig::new("test-key")),
        DeleteServer::default(),
    );
    let mut closed = Box::pin(closing.close(&deletes));
    assert!(futures::poll!(closed.as_mut()).is_pending());
    drop(held);
    first.await.expect("the call answers");
    second.await.expect("the call answers");
    closed.await;
    assert_eq!(server.0.lock().expect("seen").0, 1);
    assert_eq!(
        *deletes.transport.0.lock().expect("deleted"),
        ["cachedContents/cache-1"]
    );
    assert!(closing.leases().is_empty());

    // A close gives up on a stuck create in time, and on a stuck or refused
    // delete. Each cache stays the book's until a close confirms its delete.
    let stuck = clocked(AutoCache::default());
    let server = CacheServer::default();
    let model = caching(&stuck, &server);
    model.call(ask(0)).await.expect("the call answers");
    let held = server.1.lock().await;
    let mut landing = Box::pin(model.call(ask(1)));
    assert!(futures::poll!(landing.as_mut()).is_pending());
    stuck.close(&deletes).await;
    drop(held);
    landing.await.expect("the call answers");
    assert_eq!(stuck.leases().len(), 1);
    let held = deletes.transport.1.lock().await;
    stuck.close(&deletes).await;
    assert_eq!(stuck.leases().len(), 1);
    drop(held);
    deletes.transport.2.store(true, Ordering::SeqCst);
    stuck.close(&deletes).await;
    assert_eq!(stuck.leases().len(), 1);
    deletes.transport.2.store(false, Ordering::SeqCst);
    stuck.close(&deletes).await;
    assert!(stuck.leases().is_empty());
}

#[tokio::test]
async fn cancelling_a_create_releases_the_next_request_to_create_and_replay_inline() {
    use crate::driver::{Exchange, Model, Transport};
    use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};
    use crate::wire::{Body, Mode, Wire};

    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let server = CacheServer::default();
    let wire = GenerateContent::new(GeminiConfig::new("test-key"), "gemini-2.5-flash");
    let model = Model::new(wire, server.clone()).caching(&book);
    model.call(ask(0)).await.expect("the call answers");

    let gate = server.1.lock().await;
    let mut first = Box::pin(model.call(ask(1)));
    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(book.create.try_lock().is_none());

    let mut payload = model.wire.encode(ask(2), Mode::Unary).expect("encodes");
    let Body::Bytes(bytes) = payload.request.body_mut() else {
        panic!("expected JSON");
    };
    // Reserializing a parsed request would lose this whitespace.
    bytes.extend_from_slice(b" \n");
    let original = bytes.clone();
    let mut next = Box::pin(model.transport.send(payload, Exchange::new(Mode::Unary)));
    assert!(futures::poll!(next.as_mut()).is_pending());
    drop(first);
    assert!(futures::poll!(next.as_mut()).is_pending());
    assert!(book.create.try_lock().is_none());
    let name = "cachedContents/cache-1".to_owned();
    crate::lock(&server.2).insert(name.clone());
    drop(gate);
    let opened = tokio::time::timeout(Duration::from_secs(2), next)
        .await
        .expect("the cancelled creation released the lock");
    assert!(opened.is_ok());
    assert_eq!(*crate::lock(&server.0), (1, vec![None, Some(name), None]));
    assert_eq!(*crate::lock(&server.3), original);
    assert!(book.leases().is_empty());
}

/// A request extension a test puts on a request to find it again.
#[derive(Clone)]
struct Marker;

/// Lets its [`CacheServer`] answer, keeping each request's HTTP version and
/// whether it carried a [`Marker`]. With a `refusal`, a cache create fails
/// while opening with that body under a 400. With `at_opening`, an error a
/// reply would yield as its first frame fails the opening instead.
#[derive(Clone, Default)]
struct Phased {
    server: CacheServer,
    refusal: Option<&'static str>,
    at_opening: bool,
    seen: Arc<Mutex<Vec<(http::Version, bool)>>>,
}

impl Phased {
    /// A caching model over this transport, two calls in: the second made
    /// `cachedContents/cache-1`, unless creates are refused, and read it.
    async fn warmed(
        &self,
        book: &CacheBook,
    ) -> crate::driver::Model<
        super::super::completion::GenerateContent,
        crate::client::gemini_caching::Caching<Self>,
    > {
        use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};

        let wire = GenerateContent::new(GeminiConfig::new("test-key"), "gemini-2.5-flash");
        let model = crate::driver::Model::new(wire, self.clone()).caching(book);
        for n in [0, 1] {
            model.call(ask(n)).await.expect("the call answers");
        }
        model
    }
}

/// A question on a preamble long enough to cache.
fn ask(n: u64) -> crate::completion::CompletionRequest {
    crate::completion::CompletionRequest::new(format!("question {n}")).preamble("x".repeat(8192))
}

impl crate::driver::Transport<super::super::completion::GenerateContent> for Phased {
    fn send(
        &self,
        payload: crate::wire::Encoded,
        exchange: crate::driver::Exchange,
    ) -> crate::driver::Opening<crate::wire::WireFrame> {
        use crate::driver::Opening;
        use crate::error::ProviderError;
        use futures::StreamExt;

        let request = &payload.request;
        let marked = request.extensions().get::<Marker>().is_some();
        crate::lock(&self.seen).push((request.version(), marked));
        if let Some(body) = self.refusal
            && request.uri().path().ends_with("/cachedContents")
        {
            let status = http::StatusCode::BAD_REQUEST;
            return Opening::failed(ProviderError::from_http_response(status, body));
        }
        let opening = self.server.send(payload, exchange);
        if !self.at_opening {
            return opening;
        }
        Opening::new(async move {
            let mut opened = opening.await?;
            match opened.frames.next_frame().await {
                Some(Err(error)) => Err(error),
                first => Ok(opened.map_frames(|rest| futures::stream::iter(first).chain(rest))),
            }
        })
    }
}

/// A cached read the server refuses with a 403 is resent inline, once, and
/// its cache forgotten, whether the transport reports the 403 as the reply's
/// first frame or while opening.
#[tokio::test]
async fn a_read_refused_while_opening_is_resent_inline() {
    for at_opening in [false, true] {
        let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
        let transport = Phased {
            at_opening,
            ..Phased::default()
        };
        let model = transport.warmed(&book).await;
        let name = "cachedContents/cache-1".to_owned();
        crate::lock(&transport.server.2).insert(name.clone());

        model.call(ask(1)).await.expect("the call answers");

        assert_eq!(
            crate::lock(&transport.server.0).1,
            [None, Some(name.clone()), Some(name), None],
            "at opening: {at_opening}"
        );
        assert!(book.leases().is_empty(), "at opening: {at_opening}");
    }
}

#[derive(Clone)]
struct ReadRefusal {
    status: http::StatusCode,
    delayed: bool,
    tail: Option<&'static [u8]>,
    sends: Arc<Mutex<usize>>,
}

impl http_client::HttpClientExt for ReadRefusal {
    fn send(
        &self,
        _: http::Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        use bytes::Bytes;
        use futures::{StreamExt, stream};

        *crate::lock(&self.sends) += 1;
        let (status, delayed, tail) = (self.status, self.delayed, self.tail);
        let prefix = stream::iter([Ok(Bytes::from_static(b"abc"))]);
        let rest = stream::once(async move {
            if delayed {
                tokio::task::yield_now().await;
            }
            match tail {
                Some(bytes) => Ok(Bytes::from_static(bytes)),
                None => std::future::pending().await,
            }
        });
        let body = ResponseBody::stream(prefix.chain(rest));
        async move { Ok(Response::builder().status(status).body(body)?) }
    }
}

#[tokio::test]
async fn cached_refusals_respect_the_limit_before_inline_recovery() {
    use crate::driver::{Limits, Model, StallPolicy};
    use crate::error::ProviderError;
    use crate::wire::Mode;
    use http::StatusCode;

    for mode in [Mode::Unary, Mode::Streaming] {
        for delayed in [false, true] {
            for (status, tail) in [
                (StatusCode::FORBIDDEN, Some(b"de".as_slice())),
                (StatusCode::FORBIDDEN, Some(b"d".as_slice())),
                (StatusCode::UNAUTHORIZED, Some(b"de".as_slice())),
                (StatusCode::UNAUTHORIZED, Some(b"d".as_slice())),
                (StatusCode::UNAUTHORIZED, None),
                (StatusCode::FORBIDDEN, None),
            ] {
                if tail.is_none() && mode == Mode::Unary {
                    continue;
                }
                let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
                let wire = Phased::default().warmed(&book).await.wire;
                let sends = Arc::new(Mutex::new(0));
                let http = ReadRefusal {
                    status,
                    delayed,
                    tail,
                    sends: sends.clone(),
                };
                let mut model = Model::new(wire, http)
                    .with_limits(Limits::max_response_bytes(4))
                    .caching(&book);
                if tail.is_none() {
                    let stall = StallPolicy::new(Duration::from_millis(10));
                    model = model.layer(stall.with_resend_before_output(1));
                }
                let reply = match mode {
                    Mode::Unary => model.call_routed(ask(1)).await,
                    Mode::Streaming => model.stream(ask(1)).expect("encodes").finish_routed().await,
                };
                let (error, route) = reply.expect_err("all sends are refused");
                if status == StatusCode::UNAUTHORIZED {
                    assert!(!route.is_empty(), "lost the refused request's route");
                }
                let recovered = status == StatusCode::FORBIDDEN && tail == Some(b"d".as_slice());
                assert_eq!(*crate::lock(&sends), 1 + usize::from(recovered));
                assert_eq!(book.leases().is_empty(), recovered);
                if tail.is_some_and(|bytes| bytes.len() > 1) {
                    assert!(matches!(error, ProviderError::TooLarge { limit: 4 }));
                } else {
                    assert_eq!(error.provider_response_status(), Some(status));
                    let body = if tail.is_some() { "abcd" } else { "" };
                    assert_eq!(error.provider_response_body(), Some(body));
                }
            }
        }
    }
}

/// A refused create records the provider's own message, also when the
/// transport reports the refusal while opening.
#[tokio::test]
async fn a_create_refused_while_opening_keeps_the_providers_message() {
    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let transport = Phased {
        refusal: Some(r#"{"error":{"code":400,"message":"the content is too small"}}"#),
        ..Phased::default()
    };
    transport.warmed(&book).await;

    let failures: Vec<_> = (book.events().into_iter())
        .filter_map(|event| match event {
            CacheEvent::CreateFailed {
                status, message, ..
            } => Some((status, message)),
            _ => None,
        })
        .collect();
    assert_eq!(
        failures,
        [(Some(400), "the content is too small".to_owned())]
    );
}

/// A request that reads a cache differs from the encoded one in its body
/// alone: it keeps the HTTP version and the request extensions.
#[tokio::test]
async fn a_cached_send_keeps_its_http_version_and_extensions() {
    use crate::driver::{Exchange, Transport};
    use crate::wire::{Mode, Wire};

    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let transport = Phased::default();
    let model = transport.warmed(&book).await;
    let mut payload = model.wire.encode(ask(1), Mode::Unary).expect("encodes");
    *payload.request.version_mut() = http::Version::HTTP_2;
    payload.request.extensions_mut().insert(Marker);
    let exchange = Exchange::new(Mode::Unary);
    let sent = model.transport.send(payload, exchange).await;

    assert!(sent.is_ok());
    assert_eq!(
        crate::lock(&transport.server.0).1.last(),
        Some(&Some("cachedContents/cache-1".to_owned()))
    );
    assert_eq!(
        crate::lock(&transport.seen).last(),
        Some(&(http::Version::HTTP_2, true))
    );
}

/// A late 403, retire or extend for an old cache leaves the replacement
/// that took its digest as it is. The old cache stays the book's to delete:
/// it may still be alive on the server, so closing the book deletes it too.
/// In any restore order the later expiry holds the digest, and a live cache
/// takes over when the one held is lost.
#[tokio::test]
async fn a_late_callback_for_an_old_cache_spares_its_replacement() {
    let old = Lease {
        name: "cachedContents/old".to_owned(),
        digest: "prefix".to_owned(),
        covers: 0,
        tokens: 2048,
        expires_at: 999,
        model: "gemini-2.5-flash".to_owned(),
    };
    let replacement = Lease {
        name: "cachedContents/new".to_owned(),
        expires_at: 4600,
        ..old.clone()
    };
    let callbacks: [fn(&CacheBook, &Lease); 3] =
        [CacheBook::lost, CacheBook::retired, |book, lease| {
            book.extended(lease, 100);
        }];
    for callback in callbacks {
        let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
        book.restore(vec![old.clone(), replacement.clone()]);
        callback(&book, &old);
        assert_eq!(book.report().live, std::slice::from_ref(&replacement));
    }

    let earlier = Lease {
        name: "cachedContents/earlier".to_owned(),
        expires_at: 4000,
        ..old.clone()
    };
    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    book.restore(vec![replacement.clone(), old.clone(), earlier.clone()]);
    assert_eq!(book.report().live, std::slice::from_ref(&replacement));
    book.extended(&earlier, 200);
    book.lost(&replacement);
    let extended = Lease {
        expires_at: 1200,
        ..earlier
    };
    assert_eq!(book.report().live, std::slice::from_ref(&extended));

    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    book.restore(vec![replacement.clone(), old.clone()]);
    let server = DeleteServer::default();
    let config = crate::providers::gemini::GeminiConfig::new("test-key");
    book.close(&crate::driver::Model::new(
        super::super::cached_content::CachedContents::new(config),
        server.clone(),
    ))
    .await;
    let mut deleted = server.0.lock().expect("deleted").clone();
    deleted.sort_unstable();
    assert_eq!(deleted, [replacement.name, old.name]);
}

/// A transport that keeps each request's URL and key header, then lets
/// [`CacheServer`] answer it.
#[derive(Clone, Default)]
struct KeySpy(Arc<Mutex<Vec<(http::Uri, Option<String>)>>>, CacheServer);

impl crate::driver::Transport<super::super::completion::GenerateContent> for KeySpy {
    fn send(
        &self,
        payload: crate::wire::Encoded,
        exchange: crate::driver::Exchange,
    ) -> crate::driver::Opening<crate::wire::WireFrame> {
        let header = payload
            .request
            .headers()
            .get("x-goog-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        crate::lock(&self.0).push((payload.request.uri().clone(), header));
        self.1.send(payload, exchange)
    }
}

/// A URL ends up in proxy and server logs, traces and error messages, so the
/// key travels only in the header: on every wire, and on the requests the
/// caching transport builds itself.
#[tokio::test]
async fn no_gemini_wire_puts_the_key_in_its_url() {
    use crate::completion::CompletionRequest;
    use crate::providers::gemini::cached_content::{
        CacheExpiry, CachedContentRequest, NewCachedContent,
    };
    use crate::providers::gemini::{
        CachedContents, GeminiConfig, Models, VerifyKey, completion::GenerateContent,
        embedding::Embeddings, image_generation::Images, interactions_api::Interactions,
        transcription::Transcriptions,
    };
    use crate::transcription::TranscriptionRequest;
    use crate::wire::{Mode, Wire};

    const KEY: &str = "not-a-real-gemini-key";
    const MODEL: &str = "gemini-2.5-flash";
    let check = |wire: &str, uri: &http::Uri, header: Option<&str>| {
        assert!(
            !uri.to_string().contains(KEY),
            "{wire} put the key in its URL"
        );
        assert_eq!(header, Some(KEY), "{wire} sent no key header");
    };
    let provider = || GeminiConfig::new(KEY);
    let generate = GenerateContent::new(provider(), MODEL);
    let completion = |mode| generate.encode(CompletionRequest::new("probe"), mode);
    let cached = CachedContents::new(provider());
    let cache = |request| cached.encode(request, Mode::Unary);
    let name = || "cachedContents/abc".to_owned();
    let encoded = [
        ("completion", completion(Mode::Unary)),
        ("streaming completion", completion(Mode::Streaming)),
        (
            "interactions",
            Interactions::new(provider(), MODEL)
                .encode(CompletionRequest::new("probe"), Mode::Unary),
        ),
        (
            "embedding",
            Embeddings::new(provider(), "gemini-embedding-001", None)
                .encode(vec!["probe".to_owned()], Mode::Unary),
        ),
        (
            "transcription",
            Transcriptions {
                provider: provider(),
                model: MODEL.into(),
            }
            .encode(TranscriptionRequest::new(b"audio".to_vec()), Mode::Unary),
        ),
        (
            "cache create",
            cache(CachedContentRequest::Create(
                NewCachedContent::new(MODEL).content("corpus"),
            )),
        ),
        ("cache get", cache(CachedContentRequest::Get(name()))),
        (
            "cache list",
            cache(CachedContentRequest::List { page_token: None }),
        ),
        (
            "cache update",
            cache(CachedContentRequest::UpdateExpiry {
                name: name(),
                expiry: CacheExpiry::ttl(Duration::from_secs(60)),
            }),
        ),
        ("cache delete", cache(CachedContentRequest::Delete(name()))),
        (
            "model listing",
            Models {
                provider: provider(),
            }
            .encode(None, Mode::Unary),
        ),
        (
            "image generation",
            Images {
                provider: provider(),
                model: MODEL.into(),
            }
            .encode(
                crate::image_generation::ImageGenerationRequest::new("probe"),
                Mode::Unary,
            ),
        ),
        (
            "credential check",
            VerifyKey {
                provider: provider(),
            }
            .encode((), Mode::Unary),
        ),
    ];
    for (wire, encoded) in encoded {
        let request = encoded.expect("the request encodes").request;
        let header = request
            .headers()
            .get("x-goog-api-key")
            .and_then(|value| value.to_str().ok());
        check(wire, request.uri(), header);
    }

    // The second conversation on a prefix makes a cache, on a request the
    // caching transport builds without a wire.
    let spy = KeySpy::default();
    let model = crate::driver::Model::new(generate, spy.clone())
        .caching(&CacheBook::new(AutoCache::default()));
    for n in 0..2 {
        let request = CompletionRequest::new(format!("question {n}")).preamble("x".repeat(8192));
        model.call(request).await.expect("the call answers");
    }
    let sent = std::mem::take(&mut *crate::lock(&spy.0));
    assert!(
        sent.iter()
            .any(|(uri, _)| uri.path().ends_with("/cachedContents")),
        "no cache was made: {sent:?}"
    );
    for (uri, header) in &sent {
        check("caching transport", uri, header.as_deref());
    }
}

/// A restored lease whose name would retarget the delete or extend path is
/// reported lost instead of held.
#[test]
fn restore_reports_a_lease_with_a_retargeting_name_lost() {
    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let good = Lease {
        name: "cachedContents/abc".to_owned(),
        digest: "prefix".to_owned(),
        covers: 0,
        tokens: 2048,
        expires_at: 4600,
        model: "gemini-2.5-flash".to_owned(),
    };
    let bad: Vec<Lease> = ["cachedContents/../files/x", "files/x", "cachedContents/a?b"]
        .into_iter()
        .map(|name| Lease {
            name: name.to_owned(),
            digest: name.to_owned(),
            ..good.clone()
        })
        .collect();
    book.restore(bad.iter().cloned().chain([good.clone()]).collect());
    assert_eq!(book.leases(), vec![good]);
    let lost: Vec<String> = bad.into_iter().map(|lease| lease.name).collect();
    assert_eq!(book.report().lost, lost);
}

const CAMEL_PREFIX: &[u8] = br#"{"contents":[{"parts":[{"text":"Hi"}],"role":"user"},{"parts":[{"text":"Yo"}],"role":"model"}],"generationConfig":{"temperature":0.0},"systemInstruction":{"parts":[{"text":"Be brief."}]},"tools":[{"functionDeclarations":[{"name":"read"}]}],"toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}}"#;
const SNAKE_PREFIX: &[u8] = br#"{"contents":[{"parts":[{"text":"Hi"}],"role":"user"},{"parts":[{"text":"Yo"}],"role":"model"}],"generationConfig":{"temperature":0.0},"system_instruction":{"parts":[{"text":"Be brief."}]},"tools":[{"functionDeclarations":[{"name":"read"}]}],"tool_config":{"functionCallingConfig":{"mode":"AUTO"}}}"#;

fn lease(name: &str, digest: &str, covers: usize, expires_at: u64) -> Lease {
    Lease {
        name: name.to_owned(),
        digest: digest.to_owned(),
        covers,
        tokens: 4096,
        expires_at,
        model: "gemini-2.5-flash".to_owned(),
    }
}

#[test]
fn signatures_affect_the_digest_but_not_the_estimate() {
    use serde_json::json;

    for signature in [json!("a\"b"), json!([null, {"thoughtSignature": 3}])] {
        for siblings in [
            json!({}),
            json!({"a": 0}),
            json!({"z": 1}),
            json!({"a": 0, "z": 1}),
        ] {
            let mut signed = siblings.clone();
            signed
                .as_object_mut()
                .expect("an object")
                .insert("thoughtSignature".into(), signature.clone());
            let with = json!([{"nested": signed}, 0]);
            let without = json!([{"nested": siblings}, 0]);
            let mut hash = Sha256::new();
            let estimate = digest(&mut hash, &with.to_string());
            let canonical = serde_json::to_vec(&crate::json_utils::canonical(with.clone()))
                .expect("canonical JSON");
            let unsigned = without.to_string().len();
            assert_eq!(hash.finalize(), Sha256::digest(&canonical));
            assert_eq!(signature_bytes(&with), canonical.len() - unsigned);
            assert_eq!(estimate, (unsigned / 4) as u64);
        }
    }
}

#[test]
fn cache_projections_retain_each_raw_content_at_every_split() {
    let items = [
        r#"{ "x":1, "x":2 }"#,
        r#"{"text":"\u0062"}"#,
        r#"{"value":1e-2}"#,
    ];
    let instruction = r#"{ "text":"\u0061" }"#;
    let bytes = format!(
        r#"{{"contents":false,"x":0,"y":null,"x":1e-2,"system_instruction":{instruction},"contents":[{}]}}"#,
        items.join(", ")
    );
    let parsed = parse(bytes.as_bytes()).expect("last contents wins");
    for split in 0..=items.len() {
        let held = lease("cachedContents/c", "d", split, 4600);
        let prefix = cache_body("m", &parsed, split, "desk", 60).expect("prefix");
        let suffix = stripped(&parsed, &held).expect("suffix");
        let prefix = parse(&prefix).expect("created cache");
        let suffix = parse(&suffix).expect("read request");
        assert_eq!(
            prefix.prefix.first().copied().flatten().map(RawValue::get),
            Some(instruction)
        );
        assert!(
            suffix
                .rest
                .iter()
                .filter(|(k, _)| k != "cachedContent")
                .map(|(k, v)| (k.as_str(), v.get()))
                .eq([("x", "1e-2"), ("y", "null")])
        );
        assert_eq!(prefix.contents.len(), split);
        assert!(
            prefix
                .contents
                .iter()
                .chain(&suffix.contents)
                .map(|v| v.get())
                .eq(items)
        );
    }
}

#[test]
fn raw_values_borrow_the_body_even_when_escaped_keys_replace_earlier_values() {
    let bytes = std::str::from_utf8(CAMEL_PREFIX)
        .expect("UTF-8")
        .replace(r#""contents":"#, r#""contents":null,"cont\u0065nts":"#)
        .replace(r#""tools":"#, r#""tools":[],"to\u006fls":"#)
        .into_bytes();
    let parsed = parse(&bytes).expect("last value wins");
    let request = bytes.as_ptr_range();
    let values = parsed
        .contents
        .iter()
        .chain(parsed.prefix.iter().flatten())
        .chain(parsed.rest.iter().map(|(_, value)| value));
    assert_eq!(parsed.contents.len(), 2);
    assert!(parsed.prefix.iter().all(Option::is_some));
    assert_eq!(parsed.rest.len(), 1);
    for raw in values {
        let span = raw.get().as_bytes().as_ptr_range();
        assert!(request.start <= span.start && span.end <= request.end);
    }

    let model = "gemini-2.5-flash";
    let expected = digests(model, &parse(CAMEL_PREFIX).expect("the body parses"));
    let actual = digests(model, &parsed);
    assert_eq!(actual.d, expected.d);
    assert_eq!(actual.prefix, expected.prefix);
    assert_eq!(actual.contents, expected.contents);
}

/// A prefix field in its proto spelling is the prefix its camelCase one is:
/// it is hashed, moves to the cache under the camelCase key, and leaves the
/// request that reads the cache.
#[test]
fn a_snake_case_prefix_field_is_the_prefix_its_camel_case_one_is() {
    let camel = parse(CAMEL_PREFIX).expect("the body parses");
    let snake = parse(SNAKE_PREFIX).expect("the body parses");
    let model = "gemini-2.5-flash";
    let unprefixed = parse(br#"{"contents":[{"parts":[{"text":"Hi"}],"role":"user"},{"parts":[{"text":"Yo"}],"role":"model"}],"generationConfig":{"temperature":0.0}}"#)
        .expect("the body parses");
    let digest = |parsed: &Parsed<'_>| digests(model, parsed).d;
    assert_eq!(digest(&snake), digest(&camel));
    assert_ne!(digest(&snake), digest(&unprefixed));
    assert_eq!(digests(model, &snake).prefix, digests(model, &camel).prefix);

    let body = |parsed: &Parsed<'_>| cache_body(model, parsed, 1, "rig", 300).expect("cache body");
    assert_eq!(body(&snake), body(&camel));
    let cache = String::from_utf8(body(&snake)).expect("utf-8");
    assert!(
        cache.contains(r#""systemInstruction":{"parts":[{"text":"Be brief."}]}"#)
            && cache.contains(r#""toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}"#)
            && !cache.contains("system_instruction")
            && !cache.contains("tool_config"),
        "{cache}"
    );

    let held = lease("cachedContents/c", "d", 1, 4600);
    let read = stripped(&snake, &held).expect("a stripped body");
    assert_eq!(read, stripped(&camel, &held).expect("a stripped body"));
    assert_eq!(
        String::from_utf8(read).expect("utf-8"),
        r#"{"cachedContent":"cachedContents/c","contents":[{"parts":[{"text":"Yo"}],"role":"model"}],"generationConfig":{"temperature":0.0}}"#
    );
}

/// A `cached_content` handle marks the body cached as `cachedContent` does,
/// and a null one of either spelling never goes beside the cache a request reads.
#[test]
fn a_snake_case_cache_handle_marks_the_body_cached() {
    let explicit =
        parse(br#"{"contents":[],"cached_content":"cachedContents/c"}"#).expect("the body parses");
    assert!(explicit.has_cached_content);
    let null = parse(br#"{"contents":[],"cached_content":null,"cachedContent":null}"#)
        .expect("the body parses");
    assert!(!null.has_cached_content);
    let read = stripped(&null, &lease("cachedContents/c", "d", 0, 4600)).expect("a stripped body");
    assert_eq!(
        String::from_utf8(read).expect("utf-8"),
        r#"{"cachedContent":"cachedContents/c","contents":[]}"#
    );
}

/// A body that sets one prefix field in both spellings is not read: which
/// one the provider takes is its to say, so the request goes as it is. A
/// null spelling sets nothing.
#[test]
fn conflicting_prefix_spellings_are_not_cached() {
    for body in [
        r#"{"contents":[],"systemInstruction":{"parts":[{"text":"a"}]},"system_instruction":{"parts":[{"text":"b"}]}}"#,
        r#"{"contents":[],"tool_config":{"functionCallingConfig":{"mode":"ANY"}},"toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}}"#,
    ] {
        assert!(parse(body.as_bytes()).is_none(), "{body}");
    }
    let one = parse(
        br#"{"contents":[],"systemInstruction":null,"system_instruction":{"parts":[{"text":"b"}]}}"#,
    )
    .expect("a null spelling sets nothing");
    let alone = parse(br#"{"contents":[],"systemInstruction":{"parts":[{"text":"b"}]}}"#)
        .expect("the body parses");
    let model = "gemini-2.5-flash";
    assert_eq!(digests(model, &one).d, digests(model, &alone).d);
    assert!(one.rest.is_empty());
}

/// A conversation cache that is live but idle is retired, and the request
/// reads the shorter live cache it also starts with, not nothing.
#[test]
fn an_idle_longest_cache_falls_back_to_a_shorter_live_one() {
    let now = Arc::new(std::sync::atomic::AtomicU64::new(1000));
    let clock = now.clone();
    let book = CacheBook::new(AutoCache::default())
        .with_clock(move || clock.load(std::sync::atomic::Ordering::Relaxed));
    let parsed = parse(CAMEL_PREFIX).expect("the body parses");
    let model = "gemini-2.5-flash";
    let digested = digests(model, &parsed);
    let at = |k: usize| digested.d.get(k).expect("a digest").as_str();
    let prefix = lease("cachedContents/prefix", at(0), 0, 100_000);
    let conversation = lease("cachedContents/conversation", at(1), 1, 100_000);
    book.restore(vec![prefix.clone(), conversation.clone()]);
    assert_eq!(
        book.plan(model, &digested, false).read,
        Some(conversation.clone()),
        "the longest live cache is read while it is not idle"
    );
    now.store(
        1000 + MIN_IDLE_SECS + 1,
        std::sync::atomic::Ordering::Relaxed,
    );
    let plan = book.plan(model, &digested, false);
    assert_eq!(plan.retire, vec![conversation]);
    assert_eq!(plan.read, Some(prefix));
}

/// Restoring a checkpoint twice holds each of two caches on one digest once.
#[test]
fn restoring_a_checkpoint_twice_holds_each_cache_once() {
    let book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let checkpoint = vec![
        lease("cachedContents/a", "prefix", 0, 4600),
        lease("cachedContents/b", "prefix", 0, 4600),
    ];
    book.restore(checkpoint.clone());
    book.restore(checkpoint.clone());
    assert_eq!(book.leases(), checkpoint);
}

/// No lease is live at the last second a clock can read.
#[test]
fn no_lease_is_live_at_the_end_of_time() {
    let expired = lease("cachedContents/a", "prefix", 0, 4600);
    assert!(!expired.live_at(u64::MAX));
    assert!(!lease("cachedContents/b", "prefix", 0, u64::MAX).live_at(u64::MAX));
    assert!(expired.live_at(1000));
}

/// A deadline past the last second a clock can read is planned for neither a
/// create nor an extend, and recording one that succeeded anyway saturates.
#[test]
fn an_unrepresentable_deadline_is_neither_planned_nor_a_panic() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let model = "gemini-2.5-flash";
    let conversation = |question: &str| {
        let body = serde_json::json!({
            "contents": [{"parts": [{"text": question}], "role": "user"}],
            "systemInstruction": {"parts": [{"text": "x".repeat(8192)}]},
        });
        let bytes = body.to_string();
        let parsed = parse(bytes.as_bytes()).expect("the body parses");
        digests(model, &parsed)
    };
    // The second conversation on a prefix shares it, which plans its cache.
    let planned = |start: u64| {
        let book = CacheBook::new(AutoCache::default()).with_clock(move || start);
        book.plan(model, &conversation("one"), false);
        (book.plan(model, &conversation("two"), false), book)
    };
    let (plan, _) = planned(1000);
    let create = plan.create.expect("a shared prefix is cached");
    let (plan, book) = planned(u64::MAX - 10);
    assert!(plan.create.is_none(), "no cache can outlive the clock");
    let created = book.created(
        &plan.line,
        &create,
        "cachedContents/a".to_owned(),
        2048,
        model,
    );
    assert_eq!(created.expires_at, u64::MAX);

    // A cache about to expire before its line's next call is extended.
    let now = Arc::new(AtomicU64::new(u64::MAX - 20));
    let clock = now.clone();
    let book =
        CacheBook::new(AutoCache::default()).with_clock(move || clock.load(Ordering::Relaxed));
    let digested = conversation("one");
    let prefix = lease(
        "cachedContents/prefix",
        digested.d.first().expect("a digest"),
        0,
        u64::MAX - 1,
    );
    book.restore(vec![prefix.clone()]);
    assert_eq!(
        book.plan(model, &digested, false).read,
        Some(prefix.clone())
    );
    now.store(u64::MAX - 10, Ordering::Relaxed);
    let plan = book.plan(model, &digested, false);
    assert_eq!(plan.read, Some(prefix.clone()));
    assert!(plan.extend.is_none(), "no extension can outlive the clock");
    assert!(book.extended(&prefix, 3600));
    let mut updated = prefix;
    updated.expires_at = u64::MAX;
    assert_eq!(book.leases(), vec![updated]);

    // A lease holding u64::MAX tokens plus a positive tail saturates without overflow.
    let two_turn_body = serde_json::json!({
        "contents": [
            {"parts": [{"text": "a".repeat(2048)}], "role": "user"},
            {"parts": [{"text": "two"}], "role": "user"}
        ],
        "systemInstruction": {"parts": [{"text": "x".repeat(8192)}]},
    });
    let two_turn = digests(
        model,
        &parse(two_turn_body.to_string().as_bytes()).expect("two-turn parses"),
    );
    let huge_book = CacheBook::new(AutoCache::default()).with_clock(|| 1000);
    let mut huge = lease(
        "cachedContents/huge",
        two_turn.d.first().expect("a digest"),
        0,
        5000,
    );
    huge.tokens = u64::MAX;
    huge_book.restore(vec![huge]);
    let plan = huge_book.plan(model, &two_turn, false);
    assert_eq!(plan.coverable, u64::MAX);
}

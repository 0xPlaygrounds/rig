use super::*;
use crate::test_utils::RecordingHttpClient;
use bytes::Bytes;
use futures::executor::block_on;

fn request(body: &'static str) -> Request<RequestBody> {
    Request::builder()
        .method(http::Method::POST)
        .uri("https://example.test/v1/echo?x=1")
        .header("x-probe", "yes")
        .body(RequestBody::Bytes(Bytes::from_static(body.as_bytes())))
        .expect("valid request")
}

#[test]
fn unary_request_and_reply_pass_through_unchanged() {
    let inner = RecordingHttpClient::new(r#"{"ok":true}"#);
    let erased = DynHttpClient::new(inner.clone());

    let response = block_on(erased.send(request("hello"))).expect("send");
    let body = block_on(response.into_body().read_all()).expect("body");
    assert_eq!(body, Bytes::from_static(br#"{"ok":true}"#));

    let captured = inner.requests();
    assert_eq!(captured.len(), 1);
    let req = &captured[0];
    assert_eq!(req.uri, "https://example.test/v1/echo?x=1");
    assert_eq!(req.body, Bytes::from_static(b"hello"));
    assert_eq!(
        req.headers.get("x-probe").and_then(|v| v.to_str().ok()),
        Some("yes")
    );
}

#[test]
fn erasing_an_erased_client_is_a_clone_not_a_second_layer() {
    let erased = DynHttpClient::new(RecordingHttpClient::new(""));
    let again = DynHttpClient::new(erased.clone());
    assert!(erased.ptr_eq(&again));
    assert!(erased.ptr_eq(&erased.clone()));
}

#[test]
fn debug_never_prints_the_inner_transport() {
    let erased = DynHttpClient::new(RecordingHttpClient::new("secret-bearing config"));
    assert_eq!(format!("{erased:?}"), "DynHttpClient");
}

mod middleware {
    use super::*;
    use crate::http_client::middleware::{Exchange, HttpMiddleware};
    use crate::test_utils::MockStreamingClient;
    use crate::wasm_compat::WasmBoxedFuture;
    use http::{HeaderMap, HeaderValue, StatusCode};
    use std::sync::{Arc, Mutex};

    /// Appends its tag to a header, to the body, and to a shared log —
    /// making phase ordering across a stack observable.
    struct Tagger {
        tag: &'static str,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl Tagger {
        fn log(&self, phase: &str) {
            self.log
                .lock()
                .expect("log")
                .push(format!("{}:{}", self.tag, phase));
        }
    }

    impl HttpMiddleware for Tagger {
        fn before_request_headers<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            headers: &'a mut HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            Box::pin(async move {
                self.log("headers");
                headers.append("x-tag", HeaderValue::from_static(self.tag));
                Ok(())
            })
        }

        fn before_request_body<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            headers: &'a HeaderMap,
            body: Bytes,
        ) -> WasmBoxedFuture<'a, Result<Bytes, Error>> {
            Box::pin(async move {
                self.log("body");
                // Every body hook sees the fully mutated headers: its own
                // tag was already appended by the headers phase.
                assert!(
                    headers
                        .get_all("x-tag")
                        .iter()
                        .any(|v| v.as_bytes() == self.tag.as_bytes()),
                    "body hooks run after all header hooks"
                );
                let mut bytes = body.to_vec();
                bytes.extend_from_slice(self.tag.as_bytes());
                Ok(Bytes::from(bytes))
            })
        }

        fn after_response<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            status: StatusCode,
            _headers: &'a HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            Box::pin(async move {
                self.log(&format!("response:{}", status.as_u16()));
                Ok(())
            })
        }
    }

    #[test]
    fn phases_run_in_attachment_order_and_mutations_chain() {
        let inner = RecordingHttpClient::new("ok");
        let log = Arc::new(Mutex::new(Vec::new()));
        let erased = DynHttpClient::new(inner.clone())
            .with_middleware(Tagger {
                tag: "a",
                log: log.clone(),
            })
            .with_middleware(Tagger {
                tag: "b",
                log: log.clone(),
            });

        block_on(erased.send(request("body-"))).expect("send");

        let captured = inner.requests();
        assert_eq!(captured.len(), 1);
        // Header mutations chain in attachment order.
        let tags: Vec<_> = captured[0]
            .headers
            .get_all("x-tag")
            .iter()
            .map(|v| v.to_str().expect("ascii"))
            .collect();
        assert_eq!(tags, ["a", "b"]);
        // Body replacements chain in attachment order.
        assert_eq!(captured[0].body, Bytes::from_static(b"body-ab"));
        // All header hooks run before any body hook; response hooks last.
        assert_eq!(
            log.lock().expect("log").as_slice(),
            [
                "a:headers",
                "b:headers",
                "a:body",
                "b:body",
                "a:response:200",
                "b:response:200"
            ]
        );
    }

    /// A middleware that fails the given phase.
    struct FailAt(&'static str);

    impl HttpMiddleware for FailAt {
        fn before_request_headers<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            _headers: &'a mut HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            let fail = self.0 == "headers";
            Box::pin(async move {
                if fail {
                    return Err(crate::http_client::Error::non_success_with_details(
                        StatusCode::BAD_REQUEST,
                        http::HeaderMap::new(),
                        "rejected headers".into(),
                    ));
                }
                Ok(())
            })
        }

        fn after_response<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            _status: StatusCode,
            _headers: &'a HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            let fail = self.0 == "response";
            Box::pin(async move {
                if fail {
                    return Err(crate::http_client::Error::non_success_with_details(
                        StatusCode::TOO_MANY_REQUESTS,
                        http::HeaderMap::new(),
                        "rejected response".into(),
                    ));
                }
                Ok(())
            })
        }
    }

    #[test]
    fn extending_a_stack_leaves_clones_and_pending_sends_alone() {
        let inner = RecordingHttpClient::new("ok");
        let original = DynHttpClient::new(inner.clone()).with_middleware(Tagger {
            tag: "a",
            log: Arc::default(),
        });
        let pending = original.send(request("before"));
        let extended = original.clone().with_middleware(FailAt("headers"));
        assert!(original.ptr_eq(&extended));
        assert!(block_on(extended.send(request("blocked"))).is_err());
        block_on(pending).expect("existing send");
        block_on(original.send(request("after"))).expect("sibling send");
        let sent = inner.requests();
        let bodies = sent.iter().map(|req| req.body.as_ref());
        assert!(bodies.eq([b"beforea".as_slice(), b"aftera".as_slice()]));
    }

    #[test]
    fn request_side_failure_aborts_before_sending() {
        let inner = RecordingHttpClient::new("ok");
        let erased = DynHttpClient::new(inner.clone()).with_middleware(FailAt("headers"));
        let Err(err) = block_on(erased.send(request("hello"))) else {
            panic!("must abort")
        };
        assert_eq!(err.non_success_status(), Some(StatusCode::BAD_REQUEST));
        assert!(inner.requests().is_empty(), "nothing reached the transport");
    }

    #[test]
    fn response_hook_failure_surfaces_as_the_request_error() {
        let inner = RecordingHttpClient::new("ok");
        let erased = DynHttpClient::new(inner.clone()).with_middleware(FailAt("response"));
        let Err(err) = block_on(erased.send(request("hello"))) else {
            panic!("must fail")
        };
        assert_eq!(
            err.non_success_status(),
            Some(StatusCode::TOO_MANY_REQUESTS)
        );
        // The request itself was sent; only acceptance was refused.
        assert_eq!(inner.requests().len(), 1);
    }

    #[test]
    fn streaming_response_hook_sees_status_and_headers_before_consumption() {
        let seen = Arc::new(Mutex::new(None));

        struct CaptureContentType(Arc<Mutex<Option<String>>>);
        impl HttpMiddleware for CaptureContentType {
            fn after_response<'a>(
                &'a self,
                _exchange: Exchange<'a>,
                status: StatusCode,
                headers: &'a HeaderMap,
            ) -> WasmBoxedFuture<'a, Result<(), Error>> {
                Box::pin(async move {
                    let content_type = headers
                        .get(http::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    *self.0.lock().expect("seen") = Some(format!(
                        "{}:{}",
                        status.as_u16(),
                        content_type.unwrap_or_default()
                    ));
                    Ok(())
                })
            }
        }

        let inner = MockStreamingClient {
            sse_bytes: Bytes::from_static(b"data: hi\n\n"),
        };
        let erased = DynHttpClient::new(inner).with_middleware(CaptureContentType(seen.clone()));
        // The hook has run by the time `send` resolves, before any of the
        // body stream is polled.
        let response = block_on(erased.send(request(""))).expect("stream");
        assert_eq!(
            seen.lock().expect("seen").as_deref(),
            Some("200:text/event-stream")
        );
        drop(response);
    }

    /// Records each reply's status and `retry-after` header.
    struct SeeReplies(Arc<Mutex<Vec<String>>>);

    impl HttpMiddleware for SeeReplies {
        fn after_response<'a>(
            &'a self,
            _exchange: Exchange<'a>,
            status: StatusCode,
            headers: &'a HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            Box::pin(async move {
                let wait = headers
                    .get(http::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("-");
                self.0
                    .lock()
                    .expect("seen")
                    .push(format!("{}:{wait}", status.as_u16()));
                Ok(())
            })
        }
    }

    #[test]
    fn an_error_reply_reaches_the_response_hooks_as_a_response() {
        let mut headers = HeaderMap::new();
        headers.insert(http::header::RETRY_AFTER, HeaderValue::from_static("7"));
        let inner =
            RecordingHttpClient::with_error_headers(StatusCode::TOO_MANY_REQUESTS, "slow", headers);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let erased = DynHttpClient::new(inner).with_middleware(SeeReplies(seen.clone()));
        let response = block_on(erased.send(request("hello"))).expect("a reply");
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(seen.lock().expect("seen").as_slice(), ["429:7"]);
    }

    #[test]
    fn a_response_hook_error_supersedes_an_error_reply() {
        let inner = RecordingHttpClient::with_error(StatusCode::INTERNAL_SERVER_ERROR, "boom");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let erased = DynHttpClient::new(inner)
            .with_middleware(SeeReplies(seen.clone()))
            .with_middleware(FailAt("response"));
        let Err(err) = block_on(erased.send(request("hello"))) else {
            panic!("the hook error fails the request")
        };
        assert_eq!(seen.lock().expect("seen").as_slice(), ["500:-"]);
        assert_eq!(
            err.non_success_status(),
            Some(StatusCode::TOO_MANY_REQUESTS)
        );
        assert_eq!(err.non_success_body(), Some("rejected response"));
    }

    /// A transport that fails with no reply.
    struct Reset;

    impl HttpClientExt for Reset {
        fn send(
            &self,
            _req: Request<RequestBody>,
        ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
        {
            std::future::ready(Err(crate::http_client::Error::transient(
                std::io::Error::other("connection reset"),
            )))
        }
    }

    /// A transport error that kept no reply, such as a reset connection, has
    /// nothing to show a response hook, so none runs and the request fails
    /// with that error.
    #[test]
    fn a_transport_error_without_a_reply_runs_no_response_hook() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let erased = DynHttpClient::new(Reset).with_middleware(SeeReplies(seen.clone()));
        let err = block_on(erased.send(request("hello")))
            .err()
            .map(|err| err.to_string());
        assert!(
            err.is_some_and(|err| err.contains("connection reset")),
            "the transport's error"
        );
        assert!(seen.lock().expect("seen").is_empty());
    }

    /// What a caller attached to a request, such as the call it serves.
    #[derive(Clone, Debug, PartialEq)]
    struct Serves(u64);

    /// Records the [`Serves`] each phase's exchange carries.
    struct SeeServes(Arc<Mutex<Vec<String>>>);

    impl SeeServes {
        fn note(&self, phase: &str, exchange: Exchange<'_>) {
            let serves = exchange.extensions.get::<Serves>().map(|serves| serves.0);
            self.0
                .lock()
                .expect("seen")
                .push(format!("{phase}:{} {serves:?}", exchange.method));
        }
    }

    impl HttpMiddleware for SeeServes {
        fn before_request_headers<'a>(
            &'a self,
            exchange: Exchange<'a>,
            _headers: &'a mut HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            self.note("headers", exchange);
            Box::pin(async { Ok(()) })
        }

        fn before_request_body<'a>(
            &'a self,
            exchange: Exchange<'a>,
            _headers: &'a HeaderMap,
            body: Bytes,
        ) -> WasmBoxedFuture<'a, Result<Bytes, Error>> {
            self.note("body", exchange);
            Box::pin(async move { Ok(body) })
        }

        fn after_response<'a>(
            &'a self,
            exchange: Exchange<'a>,
            _status: StatusCode,
            _headers: &'a HeaderMap,
        ) -> WasmBoxedFuture<'a, Result<(), Error>> {
            self.note("response", exchange);
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn every_hook_reads_what_the_request_carries() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let inner = RecordingHttpClient::with_error(StatusCode::TOO_MANY_REQUESTS, "slow");
        let erased = DynHttpClient::new(inner).with_middleware(SeeServes(seen.clone()));
        let mut marked = request("hello");
        marked.extensions_mut().insert(Serves(7));
        let _ = block_on(erased.send(marked));
        assert_eq!(
            seen.lock().expect("seen").as_slice(),
            [
                "headers:POST Some(7)",
                "body:POST Some(7)",
                "response:POST Some(7)"
            ]
        );
    }

    #[test]
    fn erasing_preserves_middleware_and_ptr_eq_ignores_it() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let plain = DynHttpClient::new(RecordingHttpClient::new("ok"));
        let layered = plain.clone().with_middleware(Tagger {
            tag: "a",
            log: log.clone(),
        });
        // Same transport, so ptr_eq holds despite differing middleware.
        assert!(plain.ptr_eq(&layered));
        // Re-erasing clones the handle, middleware included.
        let reerased = DynHttpClient::new(layered);
        block_on(reerased.send(request("x"))).expect("send");
        assert!(!log.lock().expect("log").is_empty());
    }
}

#[test]
fn non_success_replies_pass_through_as_responses() {
    let inner = RecordingHttpClient::with_error(http::StatusCode::TOO_MANY_REQUESTS, "slow");
    let erased = DynHttpClient::new(inner);
    let response = block_on(erased.send(request(""))).expect("a reply");
    assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
    let body = block_on(response.into_body().read_all()).expect("body");
    assert_eq!(body, Bytes::from_static(b"slow"));
}

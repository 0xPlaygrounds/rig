
mod semantic_refusal {
    use super::*;
    use futures::StreamExt as _;
    use rig_core::driver::{Backoff, RetryPolicy};
    use rig_reqwest::{ReqwestClient, reqwest};
    use std::sync::atomic::{AtomicU16, Ordering};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Notify;

    const IDLE: Duration = Duration::from_secs(6);

    #[derive(Clone)]
    struct Tap {
        client: ReqwestClient,
        first_status: Arc<AtomicU16>,
        prefix_len: Option<usize>,
        ready: Arc<Notify>,
    }

    impl HttpClientExt for Tap {
        fn send(
            &self,
            req: Request<RequestBody>,
        ) -> impl std::future::Future<Output = rig_core::http_client::Result<Response<BoxedStream>>>
        + Send
        + 'static {
            let tap = self.clone();
            async move {
                let reply = tap.client.send(req).await?;
                let _ = tap.first_status.compare_exchange(
                    0, reply.status().as_u16(), Ordering::Relaxed, Ordering::Relaxed,
                );
                // Wait for the consumer to read the prefix, not just for the server to write it.
                Ok(reply.map(|body| {
                    let mut remaining = tap.prefix_len;
                    Box::pin(body.inspect(move |chunk| {
                        if let (Some(left), Ok(bytes)) = (remaining, chunk) {
                            if bytes.len() >= left {
                                remaining = None;
                                tap.ready.notify_one();
                            } else {
                                remaining = Some(left.saturating_sub(bytes.len()));
                            }
                        }
                    })) as BoxedStream
                }))
            }
        }
    }

    async fn read_post(socket: &mut TcpStream) -> Result<()> {
        let mut reader = BufReader::new(socket.take(32 * 1024));
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        ensure!(line.starts_with("POST "));
        let mut length = None;
        loop {
            line.clear();
            ensure!(reader.read_line(&mut line).await? > 0);
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                length = Some(value.trim().parse::<usize>()?);
            }
        }
        let Some(size @ 1..=16384) = length else {
            anyhow::bail!("expected a small POST body");
        };
        let mut body = vec![0; size];
        reader.read_exact(&mut body).await?;
        let request: serde_json::Value = serde_json::from_slice(&body)?;
        ensure!(request.get("stream").and_then(serde_json::Value::as_bool) == Some(true));
        Ok(())
    }

    async fn observe(
        client: &ReqwestClient,
        case: &str,
        status: Option<StatusCode>,
        body: &[u8],
        partial: bool,
        resends: u8,
        retries: u32,
    ) -> Result<bool> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let clock = ManualClock::default();
        let ready = Arc::new(Notify::new());
        let first_status = Arc::new(AtomicU16::new(0));
        let tap = Tap {
            client: client.clone(),
            first_status: Arc::clone(&first_status),
            prefix_len: partial.then_some(body.len()),
            ready: Arc::clone(&ready),
        };
        let model = OpenAIConfig::new("synthetic")
            .with_base_url(format!("http://{}/v1", listener.local_addr()?))
            .connect(DynHttpClient::new(tap))
            .chat("gpt-4o-mini")
            .with_clock(Arc::new(clock.clone()))
            .layer(StallPolicy::new(IDLE).with_resend_before_output(resends))
            .layer(RetryPolicy::new(retries).with_backoff(Backoff::fixed(Duration::ZERO)));
        let finish = model.stream(CompletionRequest::new("probe"))?.finish();
        tokio::pin!(finish);
        let mut posts = 0_u32;
        let mut ticks = 0_u32;
        let run = async {
            // The client must keep polling while the server waits for the POST bytes.
            let server = async {
                let mut held = Vec::new();
                let recovered = sse_delta("ok", Some("stop"));
                while posts < 8 {
                    let (mut socket, _) = listener.accept().await?;
                    read_post(&mut socket).await?;
                    posts = posts.saturating_add(1);
                    let Some(code) = status else {
                        held.push(socket);
                        ready.notify_one();
                        continue;
                    };
                    let (code, body) = if case == "temporary_429" && posts == 2 {
                        (StatusCode::OK, recovered.as_ref())
                    } else {
                        (code, body)
                    };
                    let mime = if code.is_success() {
                        "text/event-stream"
                    } else {
                        "application/json"
                    };
                    let length = body.len().saturating_add(usize::from(partial));
                    let head = format!(
                        "HTTP/1.1 {code}\r\nContent-Type: {mime}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
                    );
                    let mut response = head.into_bytes();
                    response.extend_from_slice(body);
                    socket.write_all(&response).await?;
                    if partial {
                        held.push(socket);
                    }
                }
                Ok::<_, anyhow::Error>(())
            };
            tokio::pin!(server);
            loop {
                tokio::select! {
                    biased;
                    result = &mut finish => break Ok::<_, anyhow::Error>(Some(result)),
                    result = &mut server => break result.map(|()| None),
                    () = ready.notified() => {
                        ticks = ticks.saturating_add(1);
                        clock.advance(IDLE);
                    }
                }
            }
        };
        let outcome = tokio::time::timeout(Duration::from_secs(3), run).await;
        let (kind, class, returned, ok) = match outcome {
            Err(_) => ("watchdog".to_owned(), None, None, false),
            Ok(result) => match result? {
                None => ("post_cap".to_owned(), None, None, false),
                Some(Ok(reply)) => ("success".to_owned(), None, None, reply.text() == "ok"),
                Some(Err(error)) => (
                    if matches!(error, ProviderError::Stalled(_)) {
                        "stalled".to_owned()
                    } else {
                        format!("{:?}", error.kind())
                    },
                    Some(format!("{:?}", error.failure_class())),
                    error.provider_response_status().map(|code| code.as_u16()),
                    false,
                ),
            },
        };
        let original = StatusCode::from_u16(first_status.load(Ordering::Relaxed)).ok();
        let inconclusive = matches!(kind.as_str(), "watchdog" | "post_cap");
        let observation = serde_json::json!({
            "outcome": if inconclusive { "inconclusive" } else { "observed" },
            "probe": "semantic_refusal", "case": case, "resends": resends, "retries": retries,
            "posts": posts, "ticks": ticks, "original_status": original.map(|s| s.as_u16()),
            "returned_status": returned, "kind": kind, "class": class,
        });
        println!("SEMANTIC {observation}");
        if inconclusive {
            return Ok(false);
        }
        ensure!(posts > 0, "no loopback POST for {case}");
        if case == "complete_200" {
            ensure!(ok && posts == 1 && original == status, "SSE control failed");
        }
        if case == "temporary_429" {
            ensure!(ok && posts == 2 && original == status, "429 retry control failed");
        }
        Ok(true)
    }

    #[tokio::test]
    async fn semantic_refusal_streaming_post_matrix() -> Result<()> {
        let client = ReqwestClient::from(reqwest::Client::builder().no_proxy().build()?);
        let success = sse_delta("ok", Some("stop"));
        let mut conclusive =
            observe(&client, "complete_200", Some(StatusCode::OK), &success, false, 0, 0).await?;
        // No Retry-After: zero backoff starts the retry without a clock tick.
        conclusive &= observe(
            &client,
            "temporary_429",
            Some(StatusCode::TOO_MANY_REQUESTS),
            br#"{"error":{"code":"rate_limit_exceeded","message":"try again"}}"#,
            false,
            0,
            1,
        )
        .await?;
        let auth = br#"{"error":{"message":"denied"}}"#;
        let quota = br#"{"error":{"code":"insufficient_quota","message":"spent"}}"#;
        let prefix: &[u8] = br#"{"error":{"message":"partial"#;
        let cases: [(&str, Option<StatusCode>, &[u8], bool); 7] = [
            ("partial_401", Some(StatusCode::UNAUTHORIZED), prefix, true),
            ("partial_403", Some(StatusCode::FORBIDDEN), prefix, true),
            ("partial_429", Some(StatusCode::TOO_MANY_REQUESTS), prefix, true),
            ("complete_401", Some(StatusCode::UNAUTHORIZED), auth, false),
            ("quota_429", Some(StatusCode::TOO_MANY_REQUESTS), quota, false),
            ("no_response", None, b"", false),
            ("partial_200", Some(StatusCode::OK), b": keepalive\n\n", true),
        ];
        for (case, status, body, partial) in cases {
            for resends in 0..=1 {
                for retries in 0..=1 {
                    conclusive &= observe(&client, case, status, body, partial, resends, retries).await?;
                }
            }
        }
        ensure!(conclusive, "inconclusive loopback probe: watchdog or POST cap reached");
        Ok(())
    }
}

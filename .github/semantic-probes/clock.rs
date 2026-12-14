
mod semantic_clock {
    use super::*;
    use std::task::Poll;
    use std::time::{SystemTime, UNIX_EPOCH};

    const DATE: &str = "Sun, 06 Nov 1994 08:49:37 GMT";

    #[derive(Clone, Default)]
    struct Injected(ManualClock);

    impl PolicyClock for Injected {
        fn now(&self) -> Duration {
            self.0.now()
        }

        fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
            self.0.sleep_until(at)
        }

        fn system_time(&self) -> SystemTime {
            UNIX_EPOCH + Duration::from_secs(784_111_772) + self.now()
        }
    }

    #[derive(Clone)]
    struct WithHint {
        script: ClockedHttp,
        hint: &'static str,
    }

    impl HttpClientExt for WithHint {
        fn send(
            &self,
            req: Request<RequestBody>,
        ) -> impl std::future::Future<Output = rig_core::http_client::Result<Response<BoxedStream>>>
        + Send
        + 'static {
            let reply = self.script.send(req);
            let hint = self.hint;
            async move {
                let mut response = reply.await?;
                if response.status() == StatusCode::TOO_MANY_REQUESTS {
                    let headers = response.headers_mut();
                    headers.insert("retry-after", http::HeaderValue::from_static(hint));
                    headers.insert("x-request-id", http::HeaderValue::from_static("CLOCK_ID"));
                    headers.insert("x-probe", http::HeaderValue::from_static("CLOCK_HEADER"));
                }
                Ok(response)
            }
        }
    }

    async fn scenario(
        lane: &str,
        case: &str,
        hint: &'static str,
        retries: u32,
        budget_ms: u64,
    ) -> Result<()> {
        let clock = Injected::default();
        let start = clock.system_time();
        let ambient = SystemTime::now();
        let (form, injected_ms, ambient_ms) = if case == "control" {
            ("none", None, None)
        } else if hint == DATE {
            let date = httpdate::parse_http_date(hint)?;
            let wait = |now| date.duration_since(now).unwrap_or_default().as_millis();
            ("date", Some(wait(start)), Some(wait(ambient)))
        } else {
            let ms = Duration::from_secs(hint.parse()?).as_millis();
            ("seconds", Some(ms), Some(ms))
        };
        let mut steps = Vec::new();
        if case != "control" {
            let code = if case == "refusal" {
                "content_filter"
            } else {
                "rate_limit_exceeded"
            };
            let body = serde_json::json!({"error": {"message": "CLOCK_BODY", "code": code}});
            steps.push(ScriptStep::Immediate(
                StatusCode::TOO_MANY_REQUESTS,
                Bytes::from(body.to_string()),
            ));
        }
        let ok = if lane == "chat" {
            chat_ok("ok")
        } else {
            decide_ok(0.9)
        };
        steps.push(ScriptStep::Immediate(StatusCode::OK, ok));
        let script = ClockedHttp::new(clock.0.clone(), steps);
        let client = OpenAIConfig::new("synthetic")
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(WithHint {
                script: script.clone(),
                hint,
            }));
        let budget = Duration::from_millis(budget_ms);
        let retry = RetryPolicy::new(retries).with_backoff(Backoff::fixed(Duration::from_millis(50)));
        let call = async {
            if lane == "chat" {
                client
                    .chat("gpt-4o-mini")
                    .with_clock(Arc::new(clock.clone()))
                    .layer(Deadline::total(budget))
                    .layer(retry)
                    .call(CompletionRequest::new("probe"))
                    .await
                    .map(|_| ())
            } else {
                client
                    .decisions("gpt-6-luna")
                    .with_clock(Arc::new(clock.clone()))
                    .layer(Deadline::total(budget))
                    .layer(retry)
                    .call(DecisionRequest::new(
                        "probe",
                        vec![Question::predicate(Some("ok".into()), "ok?")],
                    ))
                    .await
                    .map(|_| ())
            }
        };
        tokio::pin!(call);
        // Jump only to requested wakeups. Never await a stalled call or advance past its budget.
        let mut outcome = "pending";
        let mut failure = None;
        for _ in 0..8 {
            match futures::poll!(call.as_mut()) {
                Poll::Ready(Ok(())) => {
                    outcome = "ok";
                    break;
                }
                Poll::Ready(Err(error)) => {
                    outcome = "error";
                    let report = error.report();
                    let serialized = serde_json::to_string(&report)?;
                    let exposed = format!("{error} {error:?} {report:?} {serialized}");
                    failure = Some(serde_json::json!({
                        "class": error.failure_class().to_string(),
                        "report_class": report.failure_class().to_string(),
                        "status": report.http_status,
                        "retryable": report.is_retryable(),
                        "refusal": report.refusal,
                        "hint_injected_ms": report.retry_after(start).map(|d| d.as_millis()),
                        "hint_ambient_ms": report.retry_after(ambient).map(|d| d.as_millis()),
                        "body_visible": exposed.contains("CLOCK_BODY"),
                        "header_visible": exposed.contains("CLOCK_HEADER"),
                        "id_visible": exposed.contains("CLOCK_ID"),
                        "headers_present": report.provider_response_headers().is_some(),
                        "code_present": report.code.is_some(),
                    }));
                    break;
                }
                Poll::Pending => {
                    let now = clock.now();
                    let next = clock.0.inner.lock().ok().and_then(|state| {
                        state
                            .waiters
                            .iter()
                            .map(|(at, _)| *at)
                            .filter(|at| *at > now && *at <= budget)
                            .min()
                    });
                    if let Some(at) = next {
                        clock.0.advance(at.saturating_sub(now));
                    }
                }
            }
        }
        let sends: Vec<_> = script
            .seen()
            .into_iter()
            .map(|(at, _, _)| at.as_millis())
            .collect();
        let row = serde_json::json!({
            "lane": lane, "case": case, "form": form,
            "injected_ms": injected_ms, "ambient_ms": ambient_ms, "budget_ms": budget_ms,
            "retries": retries, "sends_ms": sends, "end_ms": clock.now().as_millis(),
            "outcome": outcome, "failure": failure,
        });
        println!("SEMANTIC clock {row}");
        ensure!(sends.first() == Some(&0), "missing initial synthetic send");
        if case == "control" {
            ensure!(outcome == "ok" && sends.len() == 1, "invalid {lane} success control");
        }
        Ok(())
    }

    #[tokio::test]
    async fn semantic_retry_after_clock_budget_and_refusal() -> Result<()> {
        let date = httpdate::parse_http_date(DATE)?;
        ensure!(date.duration_since(Injected::default().system_time())? == Duration::from_secs(5));
        for lane in ["chat", "decisions"] {
            scenario(lane, "control", "5", 0, 6000).await?;
            for hint in ["5", DATE] {
                scenario(lane, "report", hint, 0, 6000).await?;
                for budget in [4000, 5000, 6000] {
                    scenario(lane, "retry", hint, 1, budget).await?;
                }
                scenario(lane, "refusal", hint, 1, 6000).await?;
            }
        }
        Ok(())
    }
}

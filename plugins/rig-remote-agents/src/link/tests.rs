use super::*;

#[tokio::test(start_paused = true)]
async fn blocked_work_still_reads_a_receipt_then_wakes_on_silence() {
    let result: io::Result<()> = async {
        let (client, mut peer) = UnixStream::pair()?;
        peer.write_all(b"{\"id\":2,\"agents\":[]}\n").await?;
        client.readable().await?;
        let mut lines = BufReader::new(client.into_split().0).lines();
        let (tx, mut events) = unbounded_channel();
        let inbox = Inbox(tx, Wake::default());
        let caller = Caller {
            agent: Entity::PLACEHOLDER,
            call: None,
        };
        let mut requests = Outstanding::default();
        let now = Instant::now();
        let (_, deadline) = requests.issue(caller, now);
        requests.issue(caller, now);

        // Separate task: the watchdog must not poll drive and mask a missing timer wake.
        let driver = tokio::spawn(async move {
            let blocked = std::future::pending::<()>();
            requests.drive("box", &mut lines, &inbox, blocked).await
        });
        let watchdog = deadline + Duration::from_secs(1);
        let receipt = timeout_at(watchdog, events.recv()).await?;
        assert!(matches!(receipt, Some(Event::Answer(_, Ok(_)))));
        assert!(Instant::now() < deadline);
        let expired = timeout_at(watchdog, events.recv()).await?;
        assert!(matches!(expired, Some(Event::Answer(_, Err(error)))
            if error.kind() == io::ErrorKind::TimedOut));
        assert!(Instant::now() >= deadline);
        driver.abort();
        Ok(())
    }
    .await;
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn a_silent_request_expires_without_losing_other_replies_or_reports() {
    let (tx, mut events) = unbounded_channel();
    let inbox = Inbox(tx, Wake::default());
    let caller = Caller {
        agent: Entity::PLACEHOLDER,
        call: None,
    };
    let mut requests = Outstanding::default();
    let start = Instant::now();
    let (silent, first) = requests.issue(caller, start);
    let (accepted, _) = requests.issue(caller, start);
    let (list, last) = requests.issue(caller, start + Duration::from_secs(1));
    let receipt = |id, request: &str| json!({"id":id,"sent":true,"request":request});
    let report = |request: &str| json!({"report":{"request":request,"from":1,"name":"worker","text":request}});

    assert!(
        requests
            .reply("box", receipt(accepted, "live"), &inbox)
            .is_ok()
    );
    assert!(matches!(events.try_recv(), Ok(Event::Answer(_, Ok(_)))));
    assert_eq!(requests.expire(start, "box", &inbox), Some(first));
    assert_eq!(requests.expire(first, "box", &inbox), Some(last));
    assert!(matches!(events.try_recv(), Ok(Event::Answer(_, Err(error)))
        if error.kind() == io::ErrorKind::TimedOut));

    assert!(
        requests
            .reply("box", receipt(silent, "late"), &inbox)
            .is_ok()
    );
    for request in ["late", "live", "live"] {
        assert!(requests.reply("box", report(request), &inbox).is_ok());
    }
    assert!(matches!(events.try_recv(), Ok(Event::Message(delivery))
        if delivery.message.text() == "live"));
    assert!(
        requests
            .reply("box", json!({"id":list,"agents":[]}), &inbox)
            .is_ok()
    );
    assert!(matches!(events.try_recv(), Ok(Event::Answer(_, Ok(_)))));
    assert_eq!(requests.expire(last, "box", &inbox), None);
    assert!(events.try_recv().is_err());
    for id in [0, list + 1] {
        assert!(
            requests
                .reply("box", receipt(id, "unknown"), &inbox)
                .is_err()
        );
    }
}

#[test]
fn two_receipts_cannot_share_one_report_address() {
    let (tx, mut events) = unbounded_channel();
    let inbox = Inbox(tx, Wake::default());
    let mut requests = Outstanding::default();
    let caller = Caller {
        agent: Entity::PLACEHOLDER,
        call: None,
    };
    let receipt = |id| json!({"id":id, "sent":true, "request":"same"});
    let (first, _) = requests.issue(caller, Instant::now());
    let (second, _) = requests.issue(caller, Instant::now());
    assert!(requests.reply("box", receipt(first), &inbox).is_ok());
    assert!(matches!(events.try_recv(), Ok(Event::Answer(_, Ok(_)))));
    assert!(requests.reply("box", receipt(second), &inbox).is_err());
    // Disconnect handling owes a loss note for the first and an error for the second.
    assert!(requests.reports.contains_key("same"));
    assert!(requests.pending.contains_key(&second));
    assert!(events.try_recv().is_err());
}

#[tokio::test(start_paused = true)]
async fn stalled_reply_allows_reads_and_releases_routes_on_timeout_or_cancellation() {
    let result: io::Result<()> = async {
        for cancel in [false, true] {
            let (service, mut peer) = UnixStream::pair()?;
            // Fill the socket before the first response, without relying on kernel buffer sizes.
            service.writable().await?;
            loop {
                match service.try_write(&[0; 8192]) {
                    Ok(_) => (),
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => return Err(err),
                }
            }
            let (tx, mut events) = unbounded_channel();
            let task = tokio::spawn(connection(service, Inbox(tx, Wake::default())));
            peer.write_all(b"{\"id\":1,\"send\":{}}\n").await?;
            let Some(Event::Request(Request::Call {
                receipt: Some(ack),
                report: Some(report),
                ..
            })) = timeout(RESPONSE_TIMEOUT, events.recv()).await?
            else {
                return Err(io::Error::other("missing reply slots"));
            };
            let stream = ack.send(json!({"id":1,"sent":true,"request":"one"}));
            // Wait for the writer to dequeue and start the blocked reply.
            tokio::time::sleep(Duration::from_millis(1)).await;
            assert_eq!(stream.capacity(), REPLY_WINDOW - 1);
            peer.write_all(b"{\"id\":2,\"list\":{}}\n").await?;
            assert!(matches!(
                timeout(RESPONSE_TIMEOUT, events.recv()).await?,
                Some(Event::Request(Request::Call { .. }))
            ));
            if cancel {
                task.abort();
                assert!(task.await.is_err_and(|err| err.is_cancelled()));
            } else {
                let done = timeout(RESPONSE_TIMEOUT + Duration::from_secs(1), task).await?;
                assert!(matches!(done, Ok(Err(err)) if err.kind() == io::ErrorKind::TimedOut));
            }
            assert!(
                matches!(events.try_recv(), Ok(Event::Request(Request::Closed(sender)))
                if sender.same_channel(&stream))
            );
            drop(report);
        }
        Ok(())
    }
    .await;
    assert!(result.is_ok(), "{result:?}");
}

fn open(peer: &str) -> Control<'_> {
    Control::Open {
        peer,
        service: "agents",
    }
}

#[tokio::test]
async fn only_control_lines_are_bounded_including_the_newline() {
    let result: io::Result<()> = async {
        let path = rig_harness_test_support::scratch_dir("ra-ctl").join("c");
        let limit = 65_536;
        let empty = serde_json::to_vec(&open(""))?.len() + 1;
        let peer = "a".repeat(limit - empty);
        // A quote expands by one byte. The oversize line must not reach connect.
        let escaped = peer.replacen('a', "\"", 1);
        assert!(
            control(&path, open(&escaped))
                .await
                .is_err_and(|e| e.kind() == io::ErrorKind::InvalidInput)
        );

        let daemon = UnixListener::bind(&path)?;
        let report = json!({"report":{"text":"a".repeat(limit+1)}});
        for (len, newline) in [
            (2, true),
            (limit - 1, true),
            (limit, true),
            (limit, false),
            (2, false),
        ] {
            let accepted = len < limit && newline;
            let serve = async {
                let (mut stream, _) = daemon.accept().await?;
                let n = BufReader::new(&mut stream)
                    .read_line(&mut String::new())
                    .await?;
                assert_eq!(n, limit);
                let mut line = b"{}".to_vec();
                line.resize(len, b' ');
                if newline {
                    line.push(b'\n');
                }
                if accepted {
                    line.extend_from_slice(format!("{report}\n").as_bytes());
                    line.extend([255, 0]);
                }
                stream.write_all(&line).await?;
                if !newline && len == limit {
                    // A full line without LF must be rejected even before EOF.
                    assert_eq!(stream.read(&mut [0]).await?, 0);
                }
                Ok::<_, io::Error>(())
            };
            let client = async {
                let reply = control(&path, open(&peer)).await;
                if accepted {
                    let (_, reader, _) = reply?;
                    let mut lines = reader.lines();
                    assert_eq!(read(&mut lines).await?, report);
                    let mut tail = [0; 2];
                    lines.into_inner().read_exact(&mut tail).await?;
                    assert_eq!(tail, [255, 0]);
                } else {
                    assert!(
                        reply.is_err_and(|e| e.kind() == io::ErrorKind::InvalidData),
                        "len={len}, newline={newline}"
                    );
                }
                Ok::<_, io::Error>(())
            };
            tokio::try_join!(serve, client)?;
        }
        Ok(())
    }
    .await;
    assert!(result.is_ok(), "{result:?}");
}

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

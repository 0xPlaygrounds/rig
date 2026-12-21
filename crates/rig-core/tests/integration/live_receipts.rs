//! Proof `P-L5`: Command identities, out-of-order receipt correlation by
//! `client_event_id`, receipt deadlines (`None`, `500ms`, `2s`), bounded
//! pending receipt table, and prefix isolation across connections.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    CommandId, LiveControl, LiveError, LiveEvent, LiveSetup, MAX_PENDING_RECEIPTS, Receipt,
};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{GptLive, ItemReceipts};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;

#[derive(Clone)]
struct FakeClock(Clock);

impl SessionClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> impl std::future::Future<Output = ()> + Send + 'static {
        let clock = self.0.clone();
        async move {
            clock.reach(at).await;
        }
    }
}

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

#[tokio::test]
async fn receipts_correlate_out_of_order_by_id_and_timeout_on_deadline() -> Result<()> {
    for deadline in [
        Some(Duration::from_millis(500)),
        Some(Duration::from_secs(2)),
        None,
    ] {
        let script = Script::new()
            .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
            .expect(json!({"type": "session.start"}))
            .send([json!({
                "type": "session.started",
                "session": {"id": "live_rcpt", "model": "gpt-live-1"}
            })])
            .expect(json!({
                "type": "response.item.create",
                "client_event_id": "c-1"
            }))
            .expect(json!({
                "type": "response.item.create",
                "client_event_id": "c-2"
            }))
            .expect(json!({
                "type": "response.item.create",
                "client_event_id": "c-3"
            }))
            // Answer second command FIRST, then first command, and NEVER answer third.
            .send([
                json!({
                    "type": "session.thinking.appended",
                    "event_id": "evt_second",
                    "client_event_id": "c-2",
                    "start_ms": 1200,
                    "end_ms": 1500
                }),
                json!({
                    "type": "session.thinking.appended",
                    "event_id": "evt_first",
                    "client_event_id": "c-1",
                    "start_ms": 100,
                    "end_ms": 400
                }),
            ])
            .expect(json!({"type": "session.close"}))
            .send([json!({"type": "session.closed", "reason": "done"})])
            .close(1000, "");

        let clock = Clock::new();
        let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
        let session_clock = FakeClock(clock.clone());
        let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
        let mut session = LinkSession::open(
            GptLive::new(setup())
                .with_item_receipts(ItemReceipts::Tagged)
                .with_receipt_deadline(deadline),
            &Sockets::new(TungsteniteClient::new()),
            config.live_socket()?,
        );

        // Wait until session is ready.
        let mut ready = false;
        while !ready {
            let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock))
                .await??;
            while let Some(ev) = session.event() {
                if matches!(ev, LiveEvent::Ready { .. }) {
                    ready = true;
                }
            }
        }

        // Send 3 commands back-to-back at t = 0.
        let ControlFlow::Continue(id1) =
            session.control(session_clock.now(), LiveControl::Text("first".into()))?
        else {
            anyhow::bail!("session ended early on first command");
        };
        let ControlFlow::Continue(id2) =
            session.control(session_clock.now(), LiveControl::Text("second".into()))?
        else {
            anyhow::bail!("session ended early on second command");
        };
        let ControlFlow::Continue(id3) =
            session.control(session_clock.now(), LiveControl::Text("third".into()))?
        else {
            anyhow::bail!("session ended early on third command");
        };
        ensure!(
            id1 != id2 && id2 != id3 && id1 != id3,
            "expected 3 distinct CommandIds"
        );

        // Collect the two out-of-order receipts.
        let mut accepted: Vec<(CommandId, Receipt)> = Vec::new();
        while accepted.len() < 2 {
            let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock))
                .await??;
            while let Some(ev) = session.event() {
                if let LiveEvent::Accepted { command, receipt } = ev {
                    accepted.push((command, receipt));
                }
            }
        }

        // Receipts must match by id, NOT arrival order.
        ensure!(
            accepted.first()
                == Some(&(
                    id2,
                    Receipt {
                        event_id: Some("evt_second".into()),
                        start_ms: Some(1200),
                        end_ms: Some(1500),
                    }
                )),
            "expected second command receipt first: {accepted:?}"
        );
        ensure!(
            accepted.get(1)
                == Some(&(
                    id1,
                    Receipt {
                        event_id: Some("evt_first".into()),
                        start_ms: Some(100),
                        end_ms: Some(400),
                    }
                )),
            "expected first command receipt second: {accepted:?}"
        );

        // Check deadline behavior for the unacknowledged third command.
        match deadline {
            Some(limit) => {
                // 1 ms before deadline: no timeout yet.
                clock.advance(limit.saturating_sub(Duration::from_millis(1)));
                let _ =
                    tokio::time::timeout(Duration::from_millis(20), session.turn(&session_clock))
                        .await;
                let mut timed_out = Vec::new();
                while let Some(ev) = session.event() {
                    if let LiveEvent::Refused {
                        command,
                        error: LiveError::ReceiptTimedOut,
                    } = ev
                    {
                        timed_out.push(command);
                    }
                }
                ensure!(
                    timed_out.is_empty(),
                    "receipt must not time out before deadline ({limit:?}): {timed_out:?}"
                );

                // At exact deadline: third command times out.
                clock.advance(Duration::from_millis(1));
                let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock))
                    .await??;
                while let Some(ev) = session.event() {
                    if let LiveEvent::Refused {
                        command,
                        error: LiveError::ReceiptTimedOut,
                    } = ev
                    {
                        timed_out.push(command);
                    }
                }
                ensure!(
                    timed_out == vec![id3],
                    "expected timeout for id3 at {limit:?}, got {timed_out:?}"
                );
            }
            None => {
                // With receipt_deadline: None, advancing well past 10s never fires ReceiptTimedOut.
                clock.advance(Duration::from_secs(60));
                let _ =
                    tokio::time::timeout(Duration::from_millis(20), session.turn(&session_clock))
                        .await;
                while let Some(ev) = session.event() {
                    ensure!(
                        !matches!(
                            ev,
                            LiveEvent::Refused {
                                error: LiveError::ReceiptTimedOut,
                                ..
                            } | LiveEvent::Error(LiveError::ReceiptTimedOut)
                        ),
                        "receipt_deadline: None must never time out: {ev:?}"
                    );
                }
            }
        }

        // Clean close.
        let _ = session.control(session_clock.now(), LiveControl::Close)?;
        loop {
            let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock))
                .await??;
            if matches!(turn, ControlFlow::Break(())) {
                break;
            }
        }
        session.close(&session_clock).await?;
        fake.finish().await?;
    }

    Ok(())
}

#[tokio::test]
async fn pending_receipts_are_bounded_and_custom_prefix_isolates_wire_ids() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([json!({
            "type": "session.started",
            "session": {"id": "live_cap", "model": "gpt-live-1"}
        })])
        .expect(json!({
            "type": "response.item.create",
            "client_event_id": "sb-1"
        }))
        .send([json!({
            "type": "response.item.created",
            "event_id": "evt_sb1",
            "client_event_id": "sb-1"
        })])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup())
            .with_item_receipts(ItemReceipts::Tagged)
            .with_command_prefix("sb"),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut ready = false;
    while !ready {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    let ControlFlow::Continue(sb1) = session.control(
        session_clock.now(),
        LiveControl::Text("from sideband".into()),
    )?
    else {
        anyhow::bail!("session ended early");
    };
    let mut got_sb1 = false;
    while !got_sb1 {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Accepted { command, .. } if command == sb1) {
                got_sb1 = true;
            }
        }
    }

    let _ = session.control(session_clock.now(), LiveControl::Close)?;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    // Pure machine check: filling MAX_PENDING_RECEIPTS with a finite deadline
    // refuses the next command with a typed error.
    let mut machine = GptLive::new(setup())
        .with_item_receipts(ItemReceipts::Tagged)
        .with_receipt_deadline(Some(Duration::from_secs(5)));
    let mut tx = rig_core::session::Tx::<
        rig_core::live::LiveSocket,
        LiveEvent<rig_core::providers::openai::gpt_live::GptLiveEvent>,
    >::default();
    let _ = rig_core::session::Machine::step(
        &mut machine,
        Duration::ZERO,
        rig_core::session::Input::Frame(
            rig_core::live::LiveLane::Control,
            r#"{"type":"session.started","session":{"id":"s","model":"gpt-live-1"}}"#.into(),
        ),
        &mut tx,
    )?;
    while tx.take().is_some() {}
    let mut first_id = None;
    for _ in 0..MAX_PENDING_RECEIPTS {
        let id = rig_core::live::LiveMachine::next_command_id(&machine);
        if first_id.is_none() {
            first_id = Some(id);
        }
        let _ = rig_core::session::Machine::step(
            &mut machine,
            Duration::ZERO,
            rig_core::session::Input::Command(rig_core::live::LiveInput::Control(
                id,
                LiveControl::Text("x".into()),
            )),
            &mut tx,
        )?;
    }
    let overflow_id = rig_core::live::LiveMachine::next_command_id(&machine);
    let _ = rig_core::session::Machine::step(
        &mut machine,
        Duration::ZERO,
        rig_core::session::Input::Command(rig_core::live::LiveInput::Control(
            overflow_id,
            LiveControl::Text("overflow".into()),
        )),
        &mut tx,
    )?;
    ensure!(
        tx.take()
            == Some(LiveEvent::Refused {
                command: overflow_id,
                error: LiveError::TooManyPendingCommands {
                    limit: MAX_PENDING_RECEIPTS,
                },
            })
    );

    // Duplicate registration of an already-pending CommandId is rejected.
    let dup_id = first_id.ok_or_else(|| anyhow::anyhow!("missing first_id"))?;
    let _ = rig_core::session::Machine::step(
        &mut machine,
        Duration::ZERO,
        rig_core::session::Input::Command(rig_core::live::LiveInput::Control(
            dup_id,
            LiveControl::Text("dup".into()),
        )),
        &mut tx,
    )?;
    ensure!(matches!(
        tx.take(),
        Some(LiveEvent::Refused {
            command,
            error: LiveError::Invalid(_),
        }) if command == dup_id
    ));

    // With receipt_deadline: None, sending past MAX_PENDING_RECEIPTS evicts the
    // oldest untimed entry instead of wedging the session permanently.
    let mut untimed = GptLive::new(setup()).with_item_receipts(ItemReceipts::Tagged);
    let mut untimed_tx = rig_core::session::Tx::<
        rig_core::live::LiveSocket,
        LiveEvent<rig_core::providers::openai::gpt_live::GptLiveEvent>,
    >::default();
    let _ = rig_core::session::Machine::step(
        &mut untimed,
        Duration::ZERO,
        rig_core::session::Input::Frame(
            rig_core::live::LiveLane::Control,
            r#"{"type":"session.started","session":{"id":"s","model":"gpt-live-1"}}"#.into(),
        ),
        &mut untimed_tx,
    )?;
    while untimed_tx.take().is_some() {}
    for _ in 0..(MAX_PENDING_RECEIPTS + 5) {
        let id = rig_core::live::LiveMachine::next_command_id(&untimed);
        let _ = rig_core::session::Machine::step(
            &mut untimed,
            Duration::ZERO,
            rig_core::session::Input::Command(rig_core::live::LiveInput::Control(
                id,
                LiveControl::Text("untimed".into()),
            )),
            &mut untimed_tx,
        )?;
        ensure!(
            untimed_tx.take().is_none(),
            "untimed session must not refuse commands after MAX_PENDING_RECEIPTS"
        );
    }

    Ok(())
}

#[tokio::test]
async fn staggered_receipt_deadlines_rearm_and_noncanonical_ids_never_correlate() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([json!({
            "type": "session.started",
            "session": {"id": "live_stagger", "model": "gpt-live-1"}
        })])
        .expect(json!({"type": "response.item.create", "client_event_id": "c-1"}))
        // Non-canonical and foreign-prefix acks must NOT settle c-1.
        .send([
            json!({"type": "response.item.created", "event_id": "e0", "client_event_id": "c-01"}),
            json!({"type": "response.item.created", "event_id": "e1", "client_event_id": "c-+1"}),
            json!({"type": "response.item.created", "event_id": "e2", "client_event_id": "sb-1"}),
            // Error naming an unissued id must NOT emit Refused, only Error.
            json!({"type": "error", "client_event_id": "c-999", "error": {"code": "content_filter", "message": "unmatched"}}),
        ])
        .expect(json!({"type": "response.item.create", "client_event_id": "c-2"}))
        .expect(json!({"type": "response.item.create", "client_event_id": "c-3"}))
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock.clone());
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup())
            .with_item_receipts(ItemReceipts::Tagged)
            .with_receipt_deadline(Some(Duration::from_millis(500))),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut ready = false;
    while !ready {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    // Issue 3 commands at t = 0ms, t = 100ms, t = 200ms (due at 500ms, 600ms, 700ms).
    let ControlFlow::Continue(id1) =
        session.control(session_clock.now(), LiveControl::Text("one".into()))?
    else {
        anyhow::bail!("session ended early");
    };
    let mut saw_unmatched_error = false;
    while !saw_unmatched_error {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            ensure!(
                !matches!(ev, LiveEvent::Accepted { .. } | LiveEvent::Refused { .. }),
                "non-canonical/foreign/unissued ids must never correlate: {ev:?}"
            );
            if matches!(
                ev,
                LiveEvent::Error(LiveError::Provider {
                    code: Some(ref c),
                    ..
                }) if c == "content_filter"
            ) {
                saw_unmatched_error = true;
            }
        }
    }

    clock.advance(Duration::from_millis(100));
    let ControlFlow::Continue(id2) =
        session.control(session_clock.now(), LiveControl::Text("two".into()))?
    else {
        anyhow::bail!("session ended early");
    };
    clock.advance(Duration::from_millis(100));
    let ControlFlow::Continue(id3) =
        session.control(session_clock.now(), LiveControl::Text("three".into()))?
    else {
        anyhow::bail!("session ended early");
    };

    // Advance to 500ms -> only id1 expires.
    clock.advance(Duration::from_millis(300));
    let mut expired = Vec::new();
    while expired.is_empty() {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if let LiveEvent::Refused {
                command,
                error: LiveError::ReceiptTimedOut,
            } = ev
            {
                expired.push(command);
            }
        }
    }
    ensure!(expired == vec![id1], "at 500ms expected [id1]: {expired:?}");

    // Advance to 600ms -> id2 expires (proving timer re-armed).
    clock.advance(Duration::from_millis(100));
    while expired.len() < 2 {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if let LiveEvent::Refused {
                command,
                error: LiveError::ReceiptTimedOut,
            } = ev
            {
                expired.push(command);
            }
        }
    }
    ensure!(
        expired == vec![id1, id2],
        "at 600ms expected [id1, id2]: {expired:?}"
    );

    // Advance to 700ms -> id3 expires.
    clock.advance(Duration::from_millis(100));
    while expired.len() < 3 {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if let LiveEvent::Refused {
                command,
                error: LiveError::ReceiptTimedOut,
            } = ev
            {
                expired.push(command);
            }
        }
    }
    ensure!(
        expired == vec![id1, id2, id3],
        "at 700ms expected [id1, id2, id3]: {expired:?}"
    );

    let _ = session.control(session_clock.now(), LiveControl::Close)?;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;
    Ok(())
}

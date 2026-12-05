use super::*;

#[test]
fn the_undeliverable_notice_is_taken_once_only_and_only_for_steered_runs() {
    let quiet = SteeringQueue::new();
    assert!(
        !quiet.take_undeliverable_notice(),
        "a queue no sender holds a handle of gives no notice"
    );

    let queue = SteeringQueue::new();
    let handle = queue.handle();
    assert!(
        queue.take_undeliverable_notice(),
        "a queue a sender can steer through gives the notice once"
    );
    assert!(
        !queue.take_undeliverable_notice(),
        "the notice is not repeated for the same queue"
    );

    // A typed run's retry attempts share their queue: the notice they
    // inherit is already taken, so the attempt that retries stays quiet.
    let shared = queue.shared();
    assert!(!shared.take_undeliverable_notice());
    drop(handle);
}

#[test]
fn steering_accepts_messages_until_the_queue_closes() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();

    handle.steer("first").expect("an open queue accepts");
    handle.steer("second").expect("an open queue accepts");
    assert_eq!(
        queue.drain(),
        vec![Message::user("first"), Message::user("second")],
        "drain takes every queued message in submission order"
    );
    assert!(queue.drain().is_empty(), "drain leaves the queue open");
    handle.steer("third").expect("drain does not close");
    assert_eq!(queue.drain(), vec![Message::user("third")]);
}

#[test]
fn queued_messages_are_user_messages_of_one_part() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();

    handle.steer("text").expect("an open queue accepts");
    handle
        .steer(rig_core::message::UserContent::Image(
            rig_core::message::Image::default(),
        ))
        .expect("any user content part queues");
    let queued = queue.drain();
    assert!(
        queued.iter().all(|message| matches!(
            message,
            Message::User { content } if content.len() == 1
        )),
        "each queued message is a user message of one part: {queued:?}"
    );
}

/// A user part a run may never commit: it answers no tool call, so the
/// user message it would build is an orphan no provider request accepts
/// and no canonical-history resume validates.
fn orphan_tool_result() -> rig_core::message::UserContent {
    rig_core::message::UserContent::tool_result(
        rig_core::message::CallId::from_wire("call_1"),
        rig_core::message::ToolName::new("add").expect("tool name"),
        vec![rig_core::message::ToolResultContent::text("3")],
    )
}

#[test]
fn a_tool_result_is_refused_without_queueing() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();

    assert_eq!(
        handle.steer(orphan_tool_result()),
        Err(SteeringError::InvalidContent),
        "a tool result answers no call of the run, so it never queues"
    );
    assert!(queue.drain().is_empty(), "nothing was queued");
    assert!(
        handle.take_receipts().is_empty(),
        "a refused steer gets no receipt: it was never accepted"
    );

    // The refusal leaves the queue open and the run unharmed: good input
    // still queues, delivers and retracts as before.
    let ticket = handle
        .steer("still steerable")
        .expect("the queue is unaffected");
    assert_eq!(handle.retract(ticket), RetractOutcome::Retracted);
    assert!(
        queue.drain().is_empty(),
        "the retracted message is gone from the queue"
    );
}

#[test]
fn closing_an_idle_queue_refuses_late_input() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();

    assert_eq!(queue.drain_or_close(), None);
    assert_eq!(
        handle.steer("too late"),
        Err(SteeringError::RunClosed),
        "a settled run refuses late steering"
    );
    assert!(handle.is_closed());
}

#[test]
fn drain_or_close_delivers_what_raced_the_settlement() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    handle.steer("raced").expect("an open queue accepts");

    assert_eq!(queue.drain_or_close(), Some(vec![Message::user("raced")]));
    assert!(
        !handle.is_closed(),
        "a raced message is delivered, not refused"
    );
}

#[test]
fn a_failing_sole_queue_drops_what_it_holds() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle
        .steer("never answered")
        .expect("an open queue accepts");

    queue.fail(&[], SteerOutcome::DroppedRunFailed);
    assert_eq!(
        handle.steer("after the failure"),
        Err(SteeringError::RunClosed)
    );
    assert!(queue.drain().is_empty());
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedRunFailed,
        }],
        "the failed run resolves everything a sole queue holds"
    );
    assert_eq!(
        handle.retract(ticket),
        RetractOutcome::Resolved,
        "a resolved ticket cannot be retracted"
    );
}

#[test]
fn a_cancelled_run_receipts_what_it_never_answered() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle
        .steer("never answered")
        .expect("an open queue accepts");
    let cancelled = crate::run::AgentRun::new("start").cancel_error("the user stopped the run");

    queue.fail(&[], SteerOutcome::for_run_error(&cancelled));
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedRunCancelled,
        }],
        "a cancelled run names cancellation, not failure"
    );
}

#[test]
fn only_a_cancellation_receipts_cancelled() {
    let cancelled = crate::run::AgentRun::new("start").cancel_error("the user stopped the run");
    assert_eq!(
        SteerOutcome::for_run_error(&cancelled),
        SteerOutcome::DroppedRunCancelled
    );
    let failed = PromptError::Provider(rig_core::error::ProviderError::Response(
        "the provider is unavailable".to_owned(),
    ));
    assert_eq!(
        SteerOutcome::for_run_error(&failed),
        SteerOutcome::DroppedRunFailed
    );
}

#[test]
fn an_in_flight_message_of_an_abandoned_queue_resolves_abandoned() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle
        .steer("drained, never answered")
        .expect("an open queue accepts");

    assert_eq!(
        queue.drain(),
        vec![Message::user("drained, never answered")],
        "the run took it, and never issued the call that answers it"
    );
    drop(queue);

    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAbandoned,
        }],
        "an abandoned driver resolves what it took but never answered"
    );
}

#[test]
fn a_failing_shared_queue_returns_what_the_run_holds_undelivered() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let shared = queue.shared();
    let ticket = handle.steer("still queued").expect("an open queue accepts");

    queue.fail(
        &[Message::user("took but not answered")],
        SteerOutcome::DroppedRunFailed,
    );
    assert!(!handle.is_closed());
    assert_eq!(
        handle.take_receipts(),
        Vec::<SteerReceipt>::new(),
        "the shared queue resolves nothing the retry may still answer"
    );
    assert_eq!(
        queue.drain(),
        vec![
            Message::user("took but not answered"),
            Message::user("still queued"),
        ],
        "the undelivered steering waits ahead of what was queued"
    );

    drop(shared);
    drop(queue);
    assert!(handle.is_closed());
    let receipts = handle.take_receipts();
    assert_eq!(
        receipts.len(),
        2,
        "both re-queued entries resolve: {receipts:?}"
    );
    assert!(
        receipts
            .iter()
            .any(|receipt| receipt.ticket == ticket
                && receipt.outcome == SteerOutcome::DroppedAbandoned),
        "the abandoned queue resolves what it still holds: {receipts:?}"
    );
}

#[test]
fn the_last_dropped_runner_half_closes_the_queue() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let shared = queue.shared();

    drop(queue);
    handle
        .steer("the shared half still drives")
        .expect("accepted");
    drop(shared);

    assert_eq!(
        handle.steer("no driver is left"),
        Err(SteeringError::RunClosed)
    );
    assert!(handle.is_closed());
}

#[test]
fn dropping_the_runner_closes_the_queue_despite_a_live_handle() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle.steer("queued").expect("an open queue accepts");
    drop(queue);

    assert_eq!(
        handle.steer("abandoned"),
        Err(SteeringError::RunClosed),
        "dropping the runner closes the queue"
    );
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAbandoned,
        }],
        "the abandoned run resolves what it never answered"
    );
}

#[test]
fn debug_does_not_expose_queued_messages() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    handle
        .steer("secret steering input")
        .expect("an open queue accepts");

    let handle_debug = format!("{handle:?}");
    assert!(handle_debug.contains("pending: 1"));
    assert!(!handle_debug.contains("secret steering input"));

    let queue_debug = format!("{queue:?}");
    assert!(queue_debug.contains("pending: 1"));
    assert!(!queue_debug.contains("secret steering input"));
}

#[test]
fn steer_mints_a_distinct_ticket_per_message() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();

    let first = handle.steer("first").expect("an open queue accepts");
    let second = handle.steer("second").expect("an open queue accepts");
    assert_ne!(first, second, "each steered message has its own ticket");
}

#[test]
fn retract_takes_a_queued_message_back_and_receipts_it() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let kept = handle.steer("kept").expect("an open queue accepts");
    let taken_back = handle.steer("taken back").expect("an open queue accepts");

    assert_eq!(
        handle.retract(taken_back),
        RetractOutcome::Retracted,
        "a queued message retracts by its ticket"
    );
    assert_eq!(
        queue.drain(),
        vec![Message::user("kept")],
        "the retracted message never reaches the run"
    );
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket: taken_back,
            outcome: SteerOutcome::Retracted,
        }],
        "the retraction is receipted"
    );
    assert_eq!(
        handle.retract(taken_back),
        RetractOutcome::Resolved,
        "a retracted ticket is resolved, not retracted twice"
    );
    assert_eq!(
        handle.retract(kept),
        RetractOutcome::InFlight,
        "the drained message is in flight: too late to retract"
    );
    assert_eq!(
        handle.retract(SteerTicket(u64::MAX)),
        RetractOutcome::Resolved,
        "a ticket the queue never minted reads as resolved"
    );
}

#[test]
fn retract_keeps_the_order_of_what_stays_queued() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    handle.steer("first").expect("an open queue accepts");
    let middle = handle.steer("middle").expect("an open queue accepts");
    handle.steer("last").expect("an open queue accepts");

    assert_eq!(handle.retract(middle), RetractOutcome::Retracted);
    assert_eq!(
        queue.drain(),
        vec![Message::user("first"), Message::user("last")],
        "retracting from the middle keeps the rest in order"
    );
}

#[test]
fn ack_delivered_receipts_each_in_flight_message_at_its_turn() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let first = handle.steer("first update").expect("an open queue accepts");
    let second = handle
        .steer("second update")
        .expect("an open queue accepts");

    queue.drain();
    queue.ack_delivered(2);
    assert_eq!(
        handle.take_receipts(),
        vec![
            SteerReceipt {
                ticket: first,
                outcome: SteerOutcome::Delivered { turn: 2 },
            },
            SteerReceipt {
                ticket: second,
                outcome: SteerOutcome::Delivered { turn: 2 },
            },
        ],
        "every in-flight message resolves, in send order, at the delivering turn"
    );
}

#[test]
fn the_budget_refusal_receipts_what_was_never_answered() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle
        .steer("never answered")
        .expect("an open queue accepts");

    queue.drain();
    queue.ack_budget_refused();
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAtBudget,
        }],
        "a run settling at its budget resolves what it accepted but never answered"
    );
}

#[test]
fn a_failed_shared_queue_keeps_the_undelivered_tickets_for_the_retry() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let _shared = queue.shared();
    let ticket = handle
        .steer("queued mid-run")
        .expect("an open queue accepts");

    queue.drain();
    queue.fail(
        &[Message::user("queued mid-run")],
        SteerOutcome::DroppedRunFailed,
    );
    assert_eq!(
        handle.take_receipts(),
        Vec::<SteerReceipt>::new(),
        "the undelivered message keeps its fate pending for the retry"
    );
    assert_eq!(
        queue.drain(),
        vec![Message::user("queued mid-run")],
        "the retry finds it re-queued"
    );
    queue.ack_delivered(2);
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "the retrying attempt resolves it under the ticket its sender holds"
    );
}

#[test]
fn a_failed_shared_queue_receipts_what_no_retry_delivers() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let _shared = queue.shared();
    let committed = handle
        .steer("committed, never answered")
        .expect("an open queue accepts");

    queue.drain();
    // The failed run committed the message and holds nothing undelivered.
    queue.fail(&[], SteerOutcome::DroppedRunFailed);
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket: committed,
            outcome: SteerOutcome::DroppedRunFailed,
        }],
        "a committed but unanswered message resolves: no retry delivers it"
    );
}

#[test]
fn take_receipts_drains_what_it_returns() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle.steer("once").expect("an open queue accepts");

    assert_eq!(handle.retract(ticket), RetractOutcome::Retracted);
    assert_eq!(handle.take_receipts().len(), 1);
    assert_eq!(
        handle.take_receipts(),
        Vec::<SteerReceipt>::new(),
        "receipts are taken, not read: each is handed back once"
    );
}

#[test]
fn the_ledger_outlives_the_runner_for_its_reader() {
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let ticket = handle
        .steer("read after the run")
        .expect("an open queue accepts");

    drop(queue);
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAbandoned,
        }],
        "a handle outliving its runner still reads every receipt"
    );
}

#[test]
fn a_closed_queue_takes_nothing_back_on_failure() {
    // A run that settled and then failed its memory save hands its inbox
    // back: the queue is closed by then, and the budget refusal it
    // resolved stays resolved, with nothing re-queued for a retry to
    // deliver under fresh tickets.
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let shared = queue.shared();
    let ticket = handle
        .steer("settled with it waiting")
        .expect("an open queue accepts");

    queue.drain();
    assert_eq!(queue.drain_or_close(), None, "the settlement closes");
    queue.ack_budget_refused();
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAtBudget,
        }],
        "the sender already learned the budget refused the message"
    );

    queue.fail(
        &[Message::user("settled with it waiting")],
        SteerOutcome::DroppedRunFailed,
    );
    assert_eq!(
        handle.take_receipts(),
        Vec::<SteerReceipt>::new(),
        "a closed queue resolves nothing new"
    );
    assert!(queue.drain().is_empty(), "and re-queues nothing");

    drop(shared);
    drop(queue);
    assert!(handle.is_closed());
}

#[test]
fn a_final_failure_leaves_a_settled_queue_s_receipts_alone() {
    // A typed run whose attempt settled (closing the queue) and then
    // failed to parse its output: giving up must not resolve what the
    // settlement already resolved.
    let queue = SteeringQueue::new();
    let handle = queue.handle();
    let _shared = queue.shared();
    let ticket = handle
        .steer("settled with it waiting")
        .expect("an open queue accepts");

    queue.drain();
    assert_eq!(queue.drain_or_close(), None, "the settlement closes");
    queue.ack_budget_refused();
    queue.fail_final(SteerOutcome::DroppedRunFailed);
    assert_eq!(
        handle.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAtBudget,
        }],
        "the final failure resolves nothing the settlement already had"
    );
    assert!(handle.is_closed());
}

#[test]
fn tickets_never_collide_across_queues() {
    // Every run's first steer cannot mint the same ticket: the counter is
    // process-wide, so a foreign ticket never matches a queue's own.
    let first = SteeringQueue::new();
    let second = SteeringQueue::new();
    let first_handle = first.handle();
    let second_handle = second.handle();
    let first_ticket = first_handle
        .steer("first run")
        .expect("an open queue accepts");
    let second_ticket = second_handle
        .steer("second run")
        .expect("an open queue accepts");
    assert_ne!(
        first_ticket, second_ticket,
        "concurrent runs steer through their own queues"
    );

    assert_eq!(
        second_handle.retract(first_ticket),
        RetractOutcome::Resolved,
        "a foreign ticket never touches another queue's message"
    );
    assert_eq!(
        second_handle.retract(second_ticket),
        RetractOutcome::Retracted,
        "the queue's own ticket still works"
    );
    assert_eq!(
        first.drain(),
        vec![Message::user("first run")],
        "the foreign retract left the first queue's message queued"
    );
}

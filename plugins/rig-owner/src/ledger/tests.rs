use super::*;

fn key(client: &str, id: &str) -> Key {
    Key {
        client: client.into(),
        id: id.into(),
    }
}

fn stop(agent: &str) -> Op {
    Op::Stop {
        agent: agent.into(),
        turn: None,
    }
}

#[test]
fn a_request_is_new_once_for_its_client_and_conflicts_with_another_operation() {
    let mut ledger = Ledger::default();
    assert_eq!(ledger.admit(&key("a", "1"), &stop("x")), Admission::New);
    assert!(matches!(
        ledger.admit(&key("a", "1"), &stop("x")),
        Admission::Known(outcome) if outcome.status == Status::Accepted
    ));
    assert_eq!(
        ledger.admit(&key("a", "1"), &stop("y")),
        Admission::Conflict
    );
    assert_eq!(ledger.admit(&key("b", "1"), &stop("y")), Admission::New);
}

#[test]
fn a_final_outcome_stays_and_only_what_changed_is_sent_again() {
    let mut ledger = Ledger::default();
    let request = key("a", "1");
    ledger.admit(&request, &stop("x"));
    let (seen, first) = ledger.since("a", 0);
    assert_eq!(first.len(), 1);
    assert!(ledger.since("a", seen).1.is_empty());
    ledger.update(&request, |outcome| outcome.status = Status::Completed);
    ledger.update(&request, |outcome| outcome.status = Status::Failed);
    let (_, changed) = ledger.since("a", seen);
    let statuses: Vec<_> = changed.iter().map(|outcome| outcome.status).collect();
    assert_eq!(statuses, [Status::Completed]);
    assert!(ledger.since("b", 0).1.is_empty());
}

#[test]
fn a_request_whose_outcome_was_dropped_is_still_never_new() {
    let mut ledger = Ledger::default();
    let open = key("a", "open");
    ledger.admit(&open, &stop("x"));
    for id in 0..KEPT + 10 {
        let request = key("a", &id.to_string());
        assert_eq!(ledger.admit(&request, &stop("x")), Admission::New);
        ledger.update(&request, |outcome| outcome.status = Status::Completed);
    }
    assert!(ledger.since("a", 0).1.len() <= KEPT);
    assert!(matches!(
        ledger.admit(&key("a", "0"), &stop("x")),
        Admission::Known(outcome) if outcome.status == Status::Unknown
    ));
    assert_eq!(ledger.outcome(&open).status, Status::Accepted);
}

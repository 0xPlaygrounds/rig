use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

use bevy_tasks::futures_lite::future::zip;
use serde_json::json;

use super::script::scripted;
use super::*;

fn answer(role: &str, text: &str) -> Reply {
    Reply::Complete {
        role: role.into(),
        text: text.into(),
    }
}

fn malformed(role: &str, raw: &str) -> Reply {
    Reply::Malformed {
        role: role.into(),
        malformed: raw.into(),
    }
}

fn blocked(role: &str) -> Reply {
    Reply::Blocked {
        role: role.into(),
        blocked: "missing source".into(),
    }
}

#[test]
fn reject_ambiguous_examples_before_compilation() {
    for invalid in [
        json!({"role":"east"}),
        json!({"role":"east", "text":"yes", "blocked":"no"}),
        json!({"role":"east", "text":"yes", "extra":true}),
    ] {
        assert!(serde_json::from_value::<Reply>(invalid).is_err());
    }
    for valid in [
        answer("east", "yes"),
        blocked("west"),
        malformed("north", "raw"),
    ] {
        let encoded = serde_json::to_value(valid);
        assert!(encoded.and_then(serde_json::from_value::<Reply>).is_ok());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Marker {
    Blue,
    Orange,
}

#[derive(Debug)]
enum FindingError {
    Join(JoinError),
    UnknownMarker(AcceptedReport),
}

#[derive(Debug)]
struct Finding {
    marker: Marker,
    report: AcceptedReport,
}

fn marker(result: Result<AcceptedReport, JoinError>) -> Result<Finding, FindingError> {
    let report = result.map_err(FindingError::Join)?;
    let marker = match report.text().trim() {
        "blue" => Marker::Blue,
        "orange" => Marker::Orange,
        _ => return Err(FindingError::UnknownMarker(report)),
    };
    Ok(Finding { marker, report })
}

#[derive(Debug)]
enum Resolution {
    Agreement(Marker),
    Escalated(Result<Finding, FindingError>),
    Incomplete,
}

#[derive(Debug)]
struct SignCheck {
    west: Result<Finding, FindingError>,
    east: Result<Finding, FindingError>,
    resolution: Resolution,
}

// Observer agreement is about the answers, not proof about the actual sign.
async fn check_signs(run: Workflow, junction: &str) -> SignCheck {
    let west = run.join(
        "west",
        "Read only west.txt. Report the marker color as blue or orange.",
        junction,
        &[],
    );
    let east = run.join(
        "east",
        "Read only east.txt. Report the marker color as blue or orange.",
        junction,
        &[],
    );
    let (west, east) = zip(west, east).await;
    let (west, east) = (marker(west), marker(east));
    let resolution = match (&west, &east) {
        (Ok(west), Ok(east)) if west.marker == east.marker => Resolution::Agreement(west.marker),
        (Ok(west), Ok(east)) => Resolution::Escalated(marker(
            run.join(
                "tie-break",
                "Read only the latest posted map in map.txt. Report the marker color as blue or orange.",
                junction,
                &[&west.report, &east.report],
            )
            .await,
        )),
        _ => Resolution::Incomplete,
    };
    SignCheck {
        west,
        east,
        resolution,
    }
}

fn tick<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

#[test]
fn disagreement_escalates_once_and_evidence_order_is_not_completion_order() {
    for east_first in [false, true] {
        let (workflow, script) = scripted(Limits::new(3, 2));
        let mut policy = pin!(check_signs(workflow, "south fork"));
        assert!(tick(policy.as_mut()).is_pending());
        let observations: Vec<_> = script.requests();
        assert_eq!(observations.len(), 2);
        for role in ["west", "east"] {
            let observed = observations.iter().find(|request| request.role == role);
            assert!(observed.is_some_and(|request| {
                request.brief == json!("south fork")
                    && request.evidence.is_empty()
                    && request.assignment.contains(&format!("{role}.txt"))
            }));
        }
        let roles = if east_first {
            [("east", "orange"), ("west", "blue")]
        } else {
            [("west", "blue"), ("east", "orange")]
        };
        let [(first, first_color), (second, second_color)] = roles;
        assert!(script.respond(answer(first, first_color)).is_ok());
        assert!(tick(policy.as_mut()).is_pending());
        assert!(script.requests().is_empty());
        assert!(script.respond(malformed(first, "not a report")).is_err());
        assert!(script.respond(answer(second, second_color)).is_ok());
        assert!(tick(policy.as_mut()).is_pending());
        let request = script.requests().pop();
        assert!(request.is_some_and(|request| {
            request.role == "tie-break"
                && request
                    .evidence
                    .iter()
                    .map(|e| (e.role.as_str(), e.text.as_str(), e.request.as_str()))
                    .eq([
                        ("west", "blue", "script:west"),
                        ("east", "orange", "script:east"),
                    ])
        }));
        assert!(script.respond(answer("tie-break", "blue")).is_ok());
        let done = tick(policy.as_mut());
        assert!(
            matches!(
                done,
                Poll::Ready(SignCheck {
                    resolution: Resolution::Escalated(Ok(Finding {
                        marker: Marker::Blue,
                        ..
                    })),
                    ..
                })
            ),
            "{done:?}"
        );
        assert!(script.requests().is_empty());
    }
}

#[test]
fn agreement_does_not_need_a_tie_break() {
    let (workflow, script) = scripted(Limits::new(3, 2));
    let mut policy = pin!(check_signs(workflow, "south fork"));
    assert!(tick(policy.as_mut()).is_pending());
    for role in ["west", "east"] {
        assert!(script.respond(answer(role, "blue")).is_ok());
    }
    let done = tick(policy.as_mut());
    assert!(
        matches!(
            done,
            Poll::Ready(SignCheck {
                resolution: Resolution::Agreement(Marker::Blue),
                ..
            })
        ),
        "{done:?}"
    );
    assert_eq!(script.requests().len(), 2);
}

#[test]
fn unusable_observations_keep_the_sibling_and_do_not_escalate() {
    for (outcome, expected) in [
        (malformed("west", "not a report"), "invalid_report"),
        (answer("west", " "), "invalid_report"),
        (blocked("west"), "blocked"),
        (
            Reply::Failed {
                role: "west".into(),
                failed: "worker stopped".into(),
            },
            "error",
        ),
        (answer("west", r#"{"status":"complete"}"#), "domain"),
    ] {
        let (workflow, script) = scripted(Limits::new(3, 2));
        let mut policy = pin!(check_signs(workflow, "south fork"));
        assert!(tick(policy.as_mut()).is_pending());
        assert!(script.respond(answer("east", "orange")).is_ok());
        assert!(script.respond(outcome).is_ok());
        let done = tick(policy.as_mut());
        assert!(
            matches!(
                &done,
                Poll::Ready(SignCheck {
                    east: Ok(Finding {
                        marker: Marker::Orange,
                        ..
                    }),
                    resolution: Resolution::Incomplete,
                    ..
                })
            ),
            "{done:?}"
        );
        let Poll::Ready(check) = done else { return };
        assert!(check.west.is_err());
        match check.west {
            Err(FindingError::Join(error)) => assert_eq!(error.kind(), expected),
            Err(FindingError::UnknownMarker(report)) => {
                assert_eq!(expected, "domain");
                assert_eq!(report.role(), "west");
            }
            Ok(_) => {}
        }
        assert_eq!(script.requests().len(), 2);
    }
}

#[test]
fn ceiling_reserves_before_dispatch_and_only_finished_joins_free_capacity() {
    let (workflow, script) = scripted(Limits::new(2, 1));
    let mut first = pin!(workflow.join("one", "", (), &[]));
    assert!(tick(first.as_mut()).is_pending());
    assert!(matches!(
        tick(pin!(workflow.join("one", "", (), &[])).as_mut()),
        Poll::Ready(Err(JoinError::DuplicateRole(_)))
    ));
    assert!(matches!(
        tick(pin!(workflow.join("two", "", (), &[])).as_mut()),
        Poll::Ready(Err(JoinError::ConcurrentLimit))
    ));
    assert_eq!(script.requests().len(), 1);
    assert!(script.respond(malformed("one", "not a report")).is_ok());
    assert!(matches!(
        tick(first.as_mut()),
        Poll::Ready(Err(JoinError::InvalidReport))
    ));
    let mut second = pin!(workflow.join("two", "", (), &[]));
    assert!(tick(second.as_mut()).is_pending());
    assert!(script.respond(answer("two", "report")).is_ok());
    assert!(matches!(tick(second.as_mut()), Poll::Ready(Ok(_))));
    assert!(matches!(
        tick(pin!(workflow.join("three", "", (), &[])).as_mut()),
        Poll::Ready(Err(JoinError::CallLimit))
    ));
    assert_eq!(script.requests().len(), 1);
}

#[test]
fn abandoned_joins_cannot_be_used_to_oversubscribe_workers() {
    let (workflow, script) = scripted(Limits::new(2, 1));
    {
        let mut abandoned = pin!(workflow.join("one", "", (), &[]));
        assert!(tick(abandoned.as_mut()).is_pending());
    }
    assert!(script.respond(malformed("one", "not a report")).is_err());
    assert!(matches!(
        tick(pin!(workflow.join("two", "", (), &[])).as_mut()),
        Poll::Ready(Err(JoinError::ConcurrentLimit))
    ));
    assert_eq!(script.requests().len(), 1);
}

#[test]
fn reports_are_not_transferable_even_when_scripts_use_identical_roles() {
    let (first, first_script) = scripted(Limits::new(2, 1));
    let (second, second_script) = scripted(Limits::new(2, 1));
    let mut get_report = pin!(first.join("same role", "", (), &[]));
    assert!(tick(get_report.as_mut()).is_pending());
    assert!(first_script.respond(answer("same role", "report")).is_ok());
    let report = tick(get_report.as_mut());
    assert!(matches!(&report, Poll::Ready(Ok(_))));
    let Poll::Ready(Ok(report)) = report else {
        return;
    };
    assert!(matches!(
        tick(pin!(second.join("same role", "", (), &[&report])).as_mut()),
        Poll::Ready(Err(JoinError::ForeignEvidence(_)))
    ));
    assert!(second_script.requests().is_empty());
    assert!(matches!(
        tick(pin!(first.join("duplicate", "", (), &[&report, &report])).as_mut()),
        Poll::Ready(Err(JoinError::DuplicateEvidence(_)))
    ));
    assert_eq!(first_script.requests().len(), 1);
}

#[test]
fn a_valid_report_still_needs_a_nonblank_public_handle() {
    for handle in ["", "  "] {
        let text = json!({"review_desk": "complete", "text": "found"}).to_string();
        let receipt = json!({"handle": handle, "text": text}).to_string();
        assert!(matches!(
            live::decode("witness".into(), &receipt),
            Err(JoinError::InvalidReport)
        ));
    }
}

#[test]
fn arbitrary_status_json_is_not_a_live_or_probe_report() {
    for text in [
        r#"{"status":"complete","text":"assertion"}"#,
        r#"{"review_desk":"complete","text":"assertion","status":"complete"}"#,
        r#"{"review_desk":"complete","text":42}"#,
    ] {
        let receipt = json!({"handle": "request", "text": text}).to_string();
        assert!(matches!(
            live::decode("witness".into(), &receipt),
            Err(JoinError::InvalidReport)
        ));
        let case = Example {
            incomplete: true,
            expect_error: Some(JoinError::InvalidReport.to_string()),
            ..example(vec![malformed("witness", text)], Value::Null)
        };
        let trace = probe(Limits::new(1, 1), vec![case], inspect);
        assert_eq!(trace.get("passed"), Some(&json!(true)), "{trace}");
    }
}

#[test]
fn probes_require_all_details_even_when_the_decision_matches() {
    let result = json!({"decision":"same", "consulted":false});
    let cases = [
        json!("same"),
        result.clone(),
        json!({"decision":"same", "consulted":true}),
        json!("other"),
    ];
    let examples = cases
        .into_iter()
        .map(|expect| Example {
            input: result.clone(),
            answers: Vec::new(),
            expect,
            expect_error: None,
            incomplete: false,
        })
        .collect();
    let trace = probe(Limits::new(1, 1), examples, |_, value| async {
        Ok::<_, JoinError>(value)
    });

    assert_eq!(verdicts(&trace), [false, true, false, false]);
    assert_eq!(trace.get("passed"), Some(&json!(false)));
}

fn verdicts(trace: &Value) -> Vec<bool> {
    trace
        .get("cases")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|row| row.get("passed").and_then(Value::as_bool))
        .collect()
}

fn example(answers: Vec<Reply>, expect: Value) -> Example {
    Example {
        input: Value::Null,
        answers,
        expect,
        expect_error: None,
        incomplete: false,
    }
}

async fn inspect(team: Workflow, propagate: Value) -> Result<Value, JoinError> {
    let witness = team
        .join("witness", "Return exactly one token.", (), &[])
        .await?;
    let check = team.join("check", "Check it.", (), &[&witness]).await;
    if propagate.as_bool() == Some(true) {
        check?;
    }
    Ok(json!({"decision":"partial"}))
}

#[test]
fn a_swallowed_blocker_still_fails_the_tool_and_keeps_witness_and_output() {
    let (team, script) = scripted(Limits::new(2, 1));
    let record = team.record();
    let mut policy = pin!(inspect(team, Value::Null));
    assert!(tick(policy.as_mut()).is_pending());
    assert!(script.respond(answer("witness", "found")).is_ok());
    assert!(tick(policy.as_mut()).is_pending());
    assert!(script.respond(blocked("check")).is_ok());
    let done = tick(policy.as_mut());
    assert!(matches!(&done, Poll::Ready(Ok(_))));
    let Poll::Ready(Ok(value)) = done else { return };
    let result = record.finish(Some("inspect"), Ok(value));
    assert!(!result.is_success());
    let output = result.output().as_json();
    assert_eq!(
        output.and_then(|o| o.pointer("/output/decision")),
        Some(&json!("partial"))
    );
    assert_eq!(
        output.and_then(|o| o.pointer("/reports/0/text")),
        Some(&json!("found"))
    );
    assert_eq!(
        output.and_then(|o| o.pointer("/blockers/0/detail")),
        Some(&json!("missing source"))
    );
    assert_eq!(
        output.and_then(|o| o.pointer("/blockers/0/role")),
        Some(&json!("check"))
    );
}

#[test]
fn incomplete_must_be_explicit_and_policy_errors_are_not_null() {
    let answers = vec![answer("witness", "found"), blocked("check")];
    let complete = example(answers.clone(), json!({"decision":"partial"}));
    let partial = Example {
        incomplete: true,
        ..complete.clone()
    };
    let null = Example {
        input: json!(true),
        incomplete: true,
        ..example(answers, Value::Null)
    };
    let wrong = Example {
        expect_error: Some("different error".into()),
        ..null.clone()
    };
    let error = Example {
        expect_error: Some("missing source".into()),
        ..null.clone()
    };
    let trace = probe(
        Limits::new(2, 1),
        vec![complete, partial, null, wrong, error],
        inspect,
    );

    assert_eq!(verdicts(&trace), [false, true, false, false, true]);
    assert_eq!(
        trace.pointer("/cases/4/reports/0/text"),
        Some(&json!("found"))
    );
    assert_eq!(
        trace.pointer("/cases/4/blockers/0/kind"),
        Some(&json!("blocked"))
    );
    assert_eq!(
        trace.pointer("/cases/4/requests/1/inputs"),
        Some(&json!(["witness"]))
    );
}

#[test]
fn reverse_completion_preserves_dispatch_order_and_decodes_the_live_envelope() {
    let raw = r#"{"review_desk":"complete","text":"east token"}"#;
    let case = example(
        vec![malformed("east", raw), answer("west", "west token")],
        Value::Null,
    );
    let trace = probe(Limits::new(2, 2), vec![case], |team, _| async move {
        let (west, east) = zip(
            team.join("west", "", (), &[]),
            team.join("east", "", (), &[]),
        )
        .await;
        west?;
        east?;
        Ok::<_, JoinError>(Value::Null)
    });
    assert_eq!(trace.get("passed"), Some(&json!(true)), "{trace}");
    assert_eq!(
        trace.pointer("/cases/0/completed"),
        Some(&json!(["east", "west"]))
    );
    assert_eq!(
        trace.pointer("/cases/0/reports/0/text"),
        Some(&json!("west token"))
    );
    assert_eq!(
        trace.pointer("/cases/0/reports/1/text"),
        Some(&json!("east token"))
    );
}

#[test]
fn a_pending_join_at_return_is_an_abandoned_blocker() {
    let case = example(vec![], json!("partial"));
    let trace = probe(Limits::new(1, 1), vec![case], |team, _| async move {
        let mut abandoned = pin!(team.join("pending", "", (), &[]));
        let _ = tick(abandoned.as_mut());
        Ok::<_, JoinError>(json!("partial"))
    });
    assert_eq!(trace.get("passed"), Some(&json!(false)));
    assert_eq!(trace.pointer("/cases/0/incomplete"), Some(&json!(true)));
    assert_eq!(trace.pointer("/cases/0/output"), Some(&json!("partial")));
    assert_eq!(
        trace.pointer("/cases/0/blockers/0/kind"),
        Some(&json!("abandoned"))
    );
}

#[test]
fn even_an_undispatched_rejection_cannot_pass_as_complete_by_default() {
    let examples = serde_json::from_value(json!([
        {"input":null, "answers":[], "expect":null},
        {"input":null, "answers":[], "expect":null, "incomplete":true}
    ]));
    assert!(examples.is_ok());
    let trace = probe(
        Limits::new(0, 1),
        examples.unwrap_or_default(),
        |team, _| async move {
            let _ = team.join("ignored", "", (), &[]).await;
            Ok::<_, JoinError>(Value::Null)
        },
    );
    assert_eq!(verdicts(&trace), [false, true]);
    assert_eq!(
        trace.pointer("/cases/0/blockers/0/kind"),
        Some(&json!("call_limit"))
    );
    assert_eq!(trace.pointer("/cases/0/requests"), Some(&json!([])));
}

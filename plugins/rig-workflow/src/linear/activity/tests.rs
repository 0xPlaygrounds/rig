use super::*;
use crate::linear::SessionLink;
use rig_core::completion::Usage;
use rig_core::message::Reasoning;
use rig_core::tool::{ToolErrorKind, ToolExecutionError, ToolOutput, ToolResult};

fn ok(text: &str) -> Result<Answered, ErrorReport> {
    Ok(Answered::ToolResult {
        result: ToolResult::success(ToolOutput::text(text)),
    })
}

fn timed_out(text: &str) -> Result<Answered, ErrorReport> {
    Ok(Answered::ToolResult {
        result: ToolResult::failed(ToolExecutionError::new(ToolErrorKind::Timeout, text)),
    })
}

fn call<'a>(name: &'a str, args: &'a str, outcome: &'a Result<Answered, ErrorReport>) -> Call<'a> {
    Call::new(name, args, outcome, None)
}

#[test]
fn redacted_reasoning_is_omitted_and_truncation_respects_char_boundaries() {
    let response = CompletionResponse::new(
        vec![
            AssistantContent::Reasoning(Reasoning::new("first")),
            AssistantContent::Reasoning(Reasoning {
                text: "hidden".into(),
                redacted: true,
                ..Reasoning::default()
            }),
            AssistantContent::Reasoning(Reasoning::new("second")),
            AssistantContent::text("  answer\n"),
        ],
        Usage::default(),
        rig_core::message::Origin::new("messages", "anthropic", "claude"),
        Value::Null,
    );
    assert_eq!(
        notes(&response, &response.text(), &Redactor::default()).collect::<Vec<_>>(),
        [
            Activity::Note("first\n\nsecond".into()),
            Activity::Note("answer".into())
        ]
    );
    assert_eq!(head("日本語のテキスト", 3), "日本語…");
    assert_eq!(tail("日本語のテキスト", 3), "…キスト");
    assert_eq!(tail("あb", 2), "あb");
    assert_eq!(tail("あb", 0), "");
}

#[test]
fn pull_request_only_matches_numeric_pr_urls_from_gh_pr_create() {
    let multiple =
        "https://github.com/acme/widgets/pull/1 and https://github.com/acme/other/pull/7.";
    assert_eq!(
        pull_request("gh pr create", multiple),
        Some(SessionLink::new(
            "Pull request #7",
            "https://github.com/acme/other/pull/7"
        ))
    );
    assert_eq!(
        pull_request("gh pr view 42", "https://github.com/acme/widgets/pull/42"),
        None
    );
    assert_eq!(
        pull_request("gh pr create", "https://github.com/acme/widgets/issues/42"),
        None
    );
    assert_eq!(
        pull_request("gh pr create", "https://github.com/acme/widgets/pull/new"),
        None
    );
}

#[test]
fn secrets_straddling_truncation_cutoffs_are_scrubbed_before_cutting() {
    let secret = "lin_api_SUPER_SECRET_TOKEN_VALUE";
    let redactor = Redactor::new([secret.to_owned()]);

    // Action parameter crossing 300 chars.
    let cmd = format!("{}{secret}", "a".repeat(290));
    let outcome = ok("");
    let args = json!({ "command": cmd }).to_string();
    let act = call("shell", &args, &outcome).activity(&redactor);
    assert!(
        matches!(
            &act,
            Activity::Action { parameter, .. }
                if !parameter.contains("lin_api_") && parameter.contains("[REDACTED]")
        ),
        "{act:?}"
    );

    // Failure tail crossing 300 chars.
    let err_out = format!("{secret}{}", "b".repeat(290));
    let fail = timed_out(&err_out);
    let act = call("shell", r#"{"command":"x"}"#, &fail).activity(&redactor);
    assert!(
        matches!(
            &act,
            Activity::Action { result: Some(res), .. }
                if !res.contains("TOKEN_VALUE") && res.contains("[REDACTED]")
        ),
        "{act:?}"
    );

    // Reply text and reasoning crossing 2,000 chars.
    let response = CompletionResponse::new(
        vec![
            AssistantContent::Reasoning(Reasoning::new(format!("{}{secret}", "d".repeat(1990)))),
            AssistantContent::text(format!("{}{secret}", "c".repeat(1990))),
        ],
        Usage::default(),
        rig_core::message::Origin::new("messages", "anthropic", "claude"),
        Value::Null,
    );
    let activities = notes(&response, &response.text(), &redactor).collect::<Vec<_>>();
    assert_eq!(activities.len(), 2);
    assert!(!act.ephemeral());
    for activity in activities {
        assert!(!activity.ephemeral());
        assert!(
            matches!(
                &activity,
                Activity::Note(body) | Activity::Passing(body)
                    if !body.contains("lin_api_") && body.contains("[REDACTED]")
            ),
            "{activity:?}"
        );
    }
}

#[test]
fn ephemerality_and_outcome_per_activity() {
    use OutcomeKind::{Done, GaveUp, NeedsInput};
    let action = Activity::Action {
        action: "Ran".into(),
        parameter: "cargo test".into(),
        result: None,
    };
    let question = Activity::Elicitation {
        body: "which?".into(),
        options: vec!["a".into()],
    };
    for (activity, expected) in [
        (Activity::Passing("thinking".into()), (true, None)),
        (action, (false, None)),
        (Activity::Note("note".into()), (false, None)),
        (question, (false, Some(NeedsInput))),
        (Activity::Response("done".into()), (false, Some(Done))),
        (Activity::Error("failed".into()), (false, Some(GaveUp))),
    ] {
        assert_eq!((activity.ephemeral(), activity.outcome()), expected);
    }
}

#[test]
fn opens_ready_pull_request_reads_the_draft_flags_of_each_gh_pr_create() {
    for ready in [
        "gh pr create --fill",
        "gh pr create --draft=false --fill",
        "gh pr create --draft --draft=false",
        "gh pr create --title \"Add --draft support\" --fill",
        "gh pr create --title '--draft' --fill",
        "gh pr create -t -d --fill",
        "gh pr create --body=-d --fill",
        "gh pr create --fill -- --draft",
        "gh pr create --fill; gh pr list --draft",
        "gh pr create --body-file draft.md",
        "gh pr create --draft --head wip --fill && gh pr create --head fix --fill",
    ] {
        assert!(opens_ready_pull_request(ready), "{ready}");
    }
    for not_ready in [
        "gh pr create --draft --fill",
        "gh pr create -d --fill",
        "gh pr create -fd",
        "git push && gh pr create --base main --draft=true",
        "gh pr create --title 'Fix' \\\n  --draft",
        "gh pr create --title '' --draft",
        "gh pr ready --draft",
        "gh pr list",
    ] {
        assert!(!opens_ready_pull_request(not_ready), "{not_ready}");
    }
}

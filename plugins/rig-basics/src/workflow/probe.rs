//! Drive an async workflow with ordered synthetic replies. This substitutes the
//! joined workers, not the workflow's own native Rust or its dependencies.

use std::fmt::Display;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use rig_harness::prelude::ToolExecutionError;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Limits, Workflow, script::scripted};

/// One example in an authored workflow's test suite.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// Argument to the policy.
    pub input: Value,
    /// Completion order. The corresponding join must already be pending.
    pub answers: Vec<Reply>,
    /// Exact whole policy JSON. Use null for a policy error.
    pub expect: Value,
    /// Exact error string for a policy returning Err, including via `?`.
    pub expect_error: Option<String>,
    /// True for a policy error or any rejected, failed or abandoned join.
    #[serde(default)]
    pub incomplete: bool,
}

/// One worker reply. Set exactly one of `text`, `blocked`, `failed` or `malformed`.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Reply {
    Complete { role: String, text: String },
    Blocked { role: String, blocked: String },
    Failed { role: String, failed: String },
    Malformed { role: String, malformed: String },
}

/// Runs each example with the same limits as a live call. Returns the dispatched
/// requests, completion order, return value and verdict for every example.
/// A pending policy must be waiting for one of its joins, not an external timer.
/// For a typed action, adapt the policy input here and the output at registration.
/// A custom action owns its own `ToolResult`, including partial failure handling.
///
/// ```
/// use rig_basics::workflow::{Example, JoinError, Limits, Reply, Workflow, probe, register_read_only};
/// use rig_harness::prelude::{App, ToolExecutionError, ToolResult};
/// use serde_json::{Value, json};
///
/// #[derive(Clone, serde::Deserialize, schemars::JsonSchema)]
/// struct Title { path: String }
/// async fn inspect(team: Workflow, args: Title) -> Result<Value, JoinError> {
///     let report = team.join("reader", "Read only this path. Return its title.", args.path, &[]).await?;
///     Ok(json!(report.text()))
/// }
/// let limits = Limits::new(1, 1);
/// let mut app = App::new();
/// register_read_only(&mut app, "title", "Read a title", limits, |team, args: Title| async move {
///     match inspect(team, args).await {
///         Ok(value) => ToolResult::success(value.to_string().into()),
///         Err(error) => ToolResult::failed(ToolExecutionError::other(error.to_string())),
///     }
/// });
/// let example = Example {
///     input: json!({"path":"guide.md"}),
///     answers: vec![Reply::Complete { role: "reader".into(), text: "Guide".into() }],
///     expect: json!("Guide"), expect_error: None, incomplete: false,
/// };
/// let trace = probe(limits, vec![example], |team, input| async move {
///     let args = serde_json::from_value(input).map_err(JoinError::InvalidBrief)?;
///     inspect(team, args).await
/// });
/// assert_eq!(trace.get("passed"), Some(&json!(true)));
/// ```
pub fn probe<F, E>(
    limits: Limits,
    examples: Vec<Example>,
    run: impl Fn(Workflow, Value) -> F,
) -> Value
where
    F: Future<Output = Result<Value, E>>,
    E: Display,
{
    let cases: Vec<_> = examples
        .into_iter()
        .map(|case| check(limits, case, &run))
        .collect();
    let passed = !cases.is_empty()
        && cases
            .iter()
            .all(|case| case.get("passed") == Some(&Value::Bool(true)));
    json!({"passed":passed, "cases":cases})
}

fn check<F, E>(limits: Limits, case: Example, run: impl Fn(Workflow, Value) -> F) -> Value
where
    F: Future<Output = Result<Value, E>>,
    E: Display,
{
    let (team, script) = scripted(limits);
    let record = team.record();
    let mut policy = pin!(run(team, case.input));
    let mut answers = case.answers.into_iter();
    let mut completed = Vec::new();
    let mut driver_error = None;
    let result = loop {
        let state = policy
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()));
        if let Poll::Ready(result) = state {
            if answers.len() != 0 {
                driver_error = Some("unused replies".to_owned());
            }
            break result.map_err(|error| ToolExecutionError::other(error.to_string()));
        }
        let Some(answer) = answers.next() else {
            driver_error = Some("policy still pending after final reply".to_owned());
            break Err(ToolExecutionError::other("Policy did not finish"));
        };
        match script.respond(answer) {
            Ok(role) => completed.push(role),
            Err(error) => {
                driver_error = Some(error.to_string());
                break Err(ToolExecutionError::other("Policy did not finish"));
            }
        }
    };
    let requests: Vec<_> = script.requests().into_iter().map(|request| {
        json!({"role": request.role, "prompt": request.prompt(), "inputs": request.evidence.iter().map(|r| &r.role).collect::<Vec<_>>()})
    }).collect();
    let matches = match &result {
        Ok(value) => case.expect_error.is_none() && *value == case.expect,
        Err(error) => {
            case.expect.is_null() && case.expect_error.as_deref() == Some(error.message())
        }
    };
    let result = record.finish(None, result);
    let passed = driver_error.is_none() && matches && result.is_success() != case.incomplete;
    let mut row = json!({
        "requests":requests, "completed":completed, "driver_error":driver_error,
        "expected":case.expect, "expected_error":case.expect_error,
        "expected_incomplete":case.incomplete, "passed":passed,
    });
    if let (Some(row), Some(Value::Object(fields))) =
        (row.as_object_mut(), result.output().as_json())
    {
        row.extend(fields.clone());
    }
    row
}

use bevy_tasks::{AsyncComputeTaskPool, ConditionalSendFuture, TaskPool};
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::json;

use super::{Evidence, JoinError, Limits, Port, Report, Request, Workflow};
use crate::subagents::{Awaits, Lifecycle, SubagentsPlugin, TASK};

const READ_TOOLS: [&str; 1] = ["read"];

/// Registers a main-agent-only program tool that runs a fresh policy on each
/// call. Joined workers inherit no tools except `read` if the caller has it.
/// All work is scoped to the tool call and unfinished workers stop when it ends.
pub fn register_read_only<A, F>(
    app: &mut App,
    name: &'static str,
    description: &str,
    limits: Limits,
    run: impl Fn(Workflow, A) -> F + Send + Sync + 'static,
) where
    A: Clone + DeserializeOwned + JsonSchema + Send + Sync + 'static,
    F: ConditionalSendFuture<Output = ToolResult> + 'static,
{
    runtime(app);
    app.add_program_tool(
        name,
        description,
        ToolOptions {
            footprint: Some(Touches::Independent),
        },
        move |called: On<ToolCalled<A>>,
              caller: Res<AgentCaller>,
              wake: Res<Wake>,
              agents: MainAgentQuery,
              mut decisions: Query<&mut Decision>,
              mut commands: Commands| {
            let call = called.call;
            if main_agent(&agents) != Some(called.agent) {
                if let Ok(mut decision) = decisions.get_mut(call) {
                    decision.decide(
                        Decider::plugin(name),
                        Outcome::refused("Only the main agent can use this action"),
                    );
                }
                return;
            }
            let workflow = Workflow::new(
                Port::Live {
                    caller: caller.within(call),
                    agent: called.agent_id.clone(),
                },
                limits,
            );
            commands.entity(call).insert((
                WorkflowCall(name),
                Running::answering(
                    AsyncComputeTaskPool::get_or_init(TaskPool::default),
                    &wake,
                    run(workflow, called.args.clone()),
                ),
            ));
        },
    );
}

pub(crate) fn runtime(app: &mut App) {
    rig_harness::load::<SubagentsPlugin>(app, "rig-basics", "");
    app.ensure_plugin(Runtime);
}

struct Runtime;

impl Plugin for Runtime {
    fn build(&self, app: &mut App) {
        app.add_observer(limit_worker).add_observer(stop_unfinished);
    }
}

#[derive(Component)]
struct WorkflowCall(&'static str);

// Native task can add message and wait even when the request lists only read.
fn limit_worker(
    added: On<Add<Awaits>>,
    tasks: Query<(&ChildOf, &Awaits)>,
    workflows: Query<&WorkflowCall>,
    mut access: Query<&mut ToolAccess>,
) {
    if let Ok((of, awaits)) = tasks.get(added.entity)
        && workflows.contains(of.parent())
        && let Ok(mut access) = access.get_mut(awaits.0)
    {
        *access = access.narrow(READ_TOOLS);
    }
}

// Scoped task calls are children of the action; the workers themselves are not.
fn stop_unfinished(
    ended: On<Add<Settled>>,
    workflows: Query<(&WorkflowCall, &Children)>,
    tasks: Query<&Awaits>,
    workers: Query<&Lifecycle>,
    mut commands: Commands,
) {
    if let Ok((workflow, children)) = workflows.get(ended.entity) {
        for &child in children {
            if let Ok(worker) = tasks.get(child)
                && workers
                    .get(worker.0)
                    .is_ok_and(|state| !matches!(state, Lifecycle::Finished(_)))
            {
                commands.trigger(StopTurn::plugin(
                    worker.0,
                    workflow.0,
                    "The workflow action ended",
                ));
            }
        }
    }
}

impl Port {
    pub(super) async fn deliver(&self, request: Request) -> Result<Evidence, JoinError> {
        let (caller, agent) = match self {
            Self::Script(script) => return script.deliver(request).await,
            Self::Live { caller, agent } => (caller, agent),
        };
        let prompt = request.prompt();
        let inputs: Vec<_> = request.evidence.iter().map(|r| &r.request).collect();
        let result = caller
            .call_tool(
                agent.clone(),
                TASK,
                json!({
                    "description": request.role,
                    "prompt": prompt,
                    "join": true,
                    "tools": READ_TOOLS,
                    "environment": "Use only the supplied brief and permitted source.",
                    "public_inputs": inputs
                }),
            )
            .await
            .map_err(JoinError::Dispatch)?;
        if !result.is_success() {
            return Err(JoinError::Task {
                status: result.status_name(),
                detail: result.output().render(),
            });
        }
        let envelope = result.output().as_text().ok_or(JoinError::InvalidReport)?;
        decode(request.role, envelope)
    }
}

#[derive(Deserialize)]
struct Receipt {
    handle: String,
    text: String,
}

pub(super) fn decode(role: String, envelope: &str) -> Result<Evidence, JoinError> {
    let receipt: Receipt = serde_json::from_str(envelope).map_err(|_| JoinError::InvalidReport)?;
    if receipt.handle.trim().is_empty() {
        return Err(JoinError::InvalidReport);
    }
    match serde_json::from_str(&receipt.text).map_err(|_| JoinError::InvalidReport)? {
        Report::Complete { text } if !text.trim().is_empty() => Ok(Evidence {
            role,
            request: receipt.handle,
            text,
        }),
        Report::Blocked { text } if !text.trim().is_empty() => Err(JoinError::Blocked(text)),
        _ => Err(JoinError::InvalidReport),
    }
}

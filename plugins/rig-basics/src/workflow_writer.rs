//! Native Rust policies saved as ordinary Rig plugins. Only workflows registered
//! by loaded plugins are callable. Drafts cannot be invoked as live workflows.
//!
//! ```
//! use rig_basics::workflow_writer::WorkflowWriterPlugin;
//! use rig_harness::prelude::*;
//! let mut app = App::new();
//! app.add_plugins(WorkflowWriterPlugin);
//! ```

mod activation;
mod author;
mod build;
mod draft;

pub(crate) use activation::{Outgoing, request_reload};

use std::fmt::Display;
use std::sync::Arc;

use rig_core::wasm_compat::{WasmBoxedFuture, timeout};
use rig_harness::harness_protocol::{Home, SessionId, config, workflow as versions};
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::workflow::{self, Limits, Workflow};

/// The maximum joined calls and concurrent workers of a writer-generated policy.
pub const LIMITS: Limits = Limits::new(6, 2);
const RUN: &str = "run_workflow";
const REQUIRED_TOOLS: [&str; 3] = [RUN, crate::subagents::TASK, "read"];

/// Adds the main agent's workflow tools. Requires explicit trust for native builds.
#[derive(Default)]
pub struct WorkflowWriterPlugin;

impl Plugin for WorkflowWriterPlugin {
    fn build(&self, app: &mut App) {
        workflow::runtime(app);
        app.init_resource::<RigHome>();
        author::add(app);
        build::add(app);
        activation::add(app);
        #[cfg(feature = "tui")]
        workflow::presentation::add(app, &[RUN]);
    }

    fn finish(&self, app: &mut App) {
        let world = app.world_mut();
        let home = world.resource::<RigHome>().0.clone();
        let mut entries: Vec<_> = world.query::<&Installed>().iter(world).cloned().collect();
        entries.sort_by_key(|item| item.name);
        let mut description = String::from(
            "Run a reviewed Rust workflow by name with JSON input. Each run is fresh and may request up to six read-only workers, two at once. After reload, check the revision here against the staged tool result. Rig verifies the active selection again before dispatch. Use only for work the user requested. Loaded workflows:",
        );
        for entry in &entries {
            description.push_str(&format!(
                "\n{} revision {}: {}",
                entry.name, entry.revision, entry.description
            ));
        }
        if entries.is_empty() {
            description.push_str(" none");
        }
        workflow::register_read_only(app, RUN, &description, LIMITS, move |team, args: Run| {
            let selected = unique(entries.iter(), &args.name).cloned();
            let home = home.clone();
            async move {
                let Some(ready) = selected else {
                    return ToolResult::failed(ToolExecutionError::invalid_args(format!(
                        "Unknown or ambiguous workflow {:?}",
                        args.name
                    )));
                };
                if !ready.enabled(&home) {
                    return ToolResult::failed(ToolExecutionError::refused(format!(
                        "{} is not the active revision. Check the settings and reload.",
                        ready.name
                    )));
                }
                let record = team.record();
                let future = (ready.invoke)(team, args.input);
                let result = timeout(Duration::from_secs(300), future)
                    .await
                    .unwrap_or_else(|_| {
                        Err(ToolExecutionError::timeout(
                            "Workflow exceeded five minutes",
                        ))
                    });
                record.finish(Some(ready.name), result)
            }
        });
    }
}

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Run {
    /// The installed workflow name, not a file or tool.
    name: String,
    /// The workflow's runtime data.
    input: Value,
}

#[derive(Component, Clone)]
struct Installed {
    name: &'static str,
    revision: &'static str,
    description: &'static str,
    invoke: Arc<
        dyn Fn(Workflow, Value) -> WasmBoxedFuture<'static, Result<Value, ToolExecutionError>>
            + Send
            + Sync,
    >,
}

// A restored trial and the live dispatcher must agree on exactly one policy.
fn unique<'a>(entries: impl Iterator<Item = &'a Installed>, name: &str) -> Option<&'a Installed> {
    let mut matching = entries.filter(|entry| entry.name == name);
    let one = matching.next()?;
    matching.next().is_none().then_some(one)
}

impl Installed {
    fn enabled(&self, home: &Home) -> bool {
        let Ok(revision) = self.revision.parse::<SessionId>() else {
            return false;
        };
        let Ok(dir) = versions::directory(home, self.name, &revision) else {
            return false;
        };
        config::chosen(home).is_ok_and(|plugins| {
            plugins.extras_on().any(|extra| {
                extra.plugin == versions::plugin(self.name)
                    && matches!(&extra.source, config::Source::Path(path) if *path == dir)
            })
        })
    }
}

/// Publishes one compiled policy in its versioned plugin's `build` method.
/// `run_workflow` checks that the selected version is enabled before dispatch.
/// Register a custom typed action with [`workflow::register_read_only`] instead
/// when it needs a distinct tool grant or argument schema.
pub fn install<F, E>(
    app: &mut App,
    name: &'static str,
    revision: &'static str,
    description: &'static str,
    run: impl Fn(Workflow, Value) -> F + Send + Sync + 'static,
) where
    F: Future<Output = Result<Value, E>> + rig_core::wasm_compat::WasmCompatSend + 'static,
    E: Display,
{
    app.world_mut().spawn(Installed {
        name,
        revision,
        description,
        invoke: Arc::new(move |team, input| {
            let result = run(team, input);
            Box::pin(async move {
                result
                    .await
                    .map_err(|error| ToolExecutionError::other(error.to_string()))
            })
        }),
    });
}

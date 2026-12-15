//! Separate native execution consent from persistent activation. A successful
//! check belongs to its original main agent and cannot be supplied by a tool argument.

use rig_harness::harness_protocol::{self, config};
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

use super::REQUIRED_TOOLS;
use super::build::{Checked, Work};
use super::draft::{Draft, base};
use crate::reload::ReloadStatus;

const WRITE: &str = "write_workflow";
const ACTIVATE: &str = "activate_workflow";
const INSTRUCTIONS: &str = "Draft and test a reusable native Rust workflow for this main agent. \
    This tool supplies the plugin crate. Writing the function body is not manual plugin development: \
    the writing-rig-plugins guide is for hand-written crates, not this tool. Respect read restrictions. \
    Prefer an installed action or direct work for one-off jobs. You write the code, repair diagnostics \
    and verify the trace. Never include private conversation or credentials in reusable source. \
    Native code is not sandboxed. This checks an unregistered revision, not live workers. \
    Supply only an async function body returning Result<Value, Box<dyn std::error::Error + Send + Sync>>. \
    Available: input: serde_json::Value, team: Workflow, Value, json!, AcceptedReport and zip(a,b).await. \
    team.join(\"unique role\", \"assignment and allowed paths\", json!({\"data\":input}), &[]).await? \
    returns a report. Read report.text(); pass &[&report] to forward its text AND declare its link. \
    Workers receive instructions to return a complete or blocked envelope with nonempty text; \
    specify the content of that text, not the envelope. Blockers need a reason. Do not assume \
    files are bare tokens when a reader needs to extract a fact. Test assumptions against actual \
    input formats where permitted. At most six read-only joins, two concurrent. Preserve partial failures. \
    Return Ok(value) for any JSON value. No particular field is required. Each example gives input, \
    answers in completion order [{\"role\":\"unique role\",\"text\":\"example\"}] and expect equal to the entire returned JSON. \
    Set incomplete:true for blocked or failed joins, even if handled. For a policy Err, use \
    incomplete:true, expect:null and expect_error equal to its exact error string. \
    Include a negative case. Check the actual prompts and decisions before proposing activation.";

#[derive(Default, Resource, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Trust {
    /// Permits running native probes, never promoting a workflow.
    trust_native_checks: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Activate {
    /// The revision returned by this agent's latest passing check.
    revision: String,
}

#[derive(Component)]
struct Consent {
    request: Ask,
    work: Work,
}

pub(super) fn add(app: &mut App) {
    let options = || ToolOptions {
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    app.init_resource::<Processes>()
        .add_setting::<Trust>("workflow_writer")
        .add_program_tool(WRITE, INSTRUCTIONS, options(), write)
        .add_program_tool(ACTIVATE,
            "Propose this main agent's checked workflow for persistent installation. Requires a person to approve the exact native revision. After successful staging, end the turn so Rig can reload and continue. Do not retry a refusal.",
            options(), activate)
        .add_observer(answered);
}

fn fail(commands: &mut Commands, call: Entity, error: impl Into<String>) {
    commands
        .entity(call)
        .try_insert_if_new(Outcome::refused(error));
}

fn ask(commands: &mut Commands, agent: Entity, call: Entity, work: Work) {
    let (package, title, body) = match &work {
        Work::Check(package, examples) => (
            package,
            "Compile and test native Rust",
            format!(
                "This executes native code with synthetic worker replies. It does not install the workflow.\n{}\nSynthetic inputs and replies:\n{examples}",
                package.preview()
            ),
        ),
        Work::Stage(checked) => (
            &checked.package,
            "Install and reload",
            format!(
                "{} synthetic examples passed. Select this version in [plugins] for this home after a successful reload, replacing any previous version of this workflow. It will be available to the main agent via run_workflow. Resume the current request after reload.\n{}",
                checked.examples,
                checked.package.preview()
            ),
        ),
    };
    let request = Ask::new(format!("{title} `{}`?", package.name))
        .body(body)
        .choice("deny", "Deny")
        .choice("approve", title);
    commands.spawn((
        request.clone(),
        Consent { request, work },
        ChildOf(call),
        ForAgent(agent),
    ));
}

fn write(
    called: On<ToolCalled<Draft>>,
    main: MainAgentQuery,
    answerers: Answerers,
    trust: Res<Trust>,
    home: Res<RigHome>,
    processes: Res<Processes>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let (call, agent) = (called.call, called.agent);
    let mut refuse = |why: String| fail(&mut commands, call, why);
    if main_agent(&main) != Some(agent) || harness_protocol::launcher().is_none() {
        return refuse("Only the main agent under the Rig launcher may author workflows".into());
    }
    let package = match called.args.package(&home.0) {
        Ok(value) => value,
        Err(error) => return refuse(error.to_string()),
    };
    let examples = match serde_json::to_string(&called.args.examples) {
        Ok(text) if text.len() <= 128 * 1024 => text,
        Ok(_) => return refuse("Examples exceed 128 KiB".into()),
        Err(error) => return refuse(error.to_string()),
    };
    let work = Work::Check(package, examples);
    if trust.trust_native_checks {
        work.start(call, &home.0, &processes, &wake, &mut commands);
    } else if answerers.can_answer(Some(agent)) {
        ask(&mut commands, agent, call, work);
    } else {
        refuse("Native execution needs a person to approve this revision".into());
    }
}

fn activate(
    called: On<ToolCalled<Activate>>,
    main: MainAgentQuery,
    answerers: Answerers,
    checked: Query<(&Checked, &ToolAccess)>,
    status: Option<Res<ReloadStatus>>,
    home: Res<RigHome>,
    mut commands: Commands,
) {
    let (agent, call) = (called.agent, called.call);
    let mut refuse = |why: String| fail(&mut commands, call, why);
    if main_agent(&main) != Some(agent) || !answerers.can_answer(Some(agent)) {
        return refuse("Activation needs the main agent and a person to approve it".into());
    }
    if !matches!(
        status.as_deref(),
        Some(ReloadStatus::Idle | ReloadStatus::Failed)
    ) {
        return refuse("Reload is unavailable or already pending".into());
    }
    let Ok((checked, access)) = checked.get(agent) else {
        return refuse("No passing check in this conversation".into());
    };
    if let Some(tool) = REQUIRED_TOOLS.into_iter().find(|name| !access.allows(name)) {
        return refuse(format!("Activation requires `{tool}` access"));
    }
    let package = &checked.package;
    if called.args.revision != package.revision.as_str() {
        return refuse("Not the latest checked revision".into());
    }
    if let Err(error) = package.verify(&home.0) {
        return refuse(error.to_string());
    }
    let Ok(settings) = config::SettingsFile::read(&home.0.settings()) else {
        return refuse("Could not check active settings".into());
    };
    if base(&settings) != checked.settings {
        return refuse("Settings changed. Check the workflow again.".into());
    }
    ask(&mut commands, agent, call, Work::Stage(checked.clone()));
}

fn answered(
    settled: On<Add<Settled>>,
    asks: Query<(&Consent, &Ask, &Decision, &Outcome, &ChildOf, &ForAgent)>,
    open: Query<&ForAgent, (With<ToolRequest>, Without<Outcome>, Without<Settled>)>,
    main: MainAgentQuery,
    home: Res<RigHome>,
    processes: Res<Processes>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let Ok((consent, shown, decision, outcome, parent, agent)) = asks.get(settled.entity) else {
        return;
    };
    let call = parent.parent();
    if !open.get(call).is_ok_and(|owner| owner.0 == agent.0) {
        return;
    }
    if main_agent(&main) != Some(agent.0)
        || decision.by() != Some(&Decider::Person)
        || *shown != consent.request
        || Answer::of(outcome) != Some(Answer::choice("approve"))
    {
        return fail(
            &mut commands,
            call,
            "Workflow approval refused or no longer valid. Do not retry.",
        );
    }
    consent
        .work
        .start(call, &home.0, &processes, &wake, &mut commands);
}

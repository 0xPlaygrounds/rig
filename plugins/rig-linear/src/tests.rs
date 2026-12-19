use std::sync::Arc;

use rig_core::completion::{CompletionRequest, CompletionResponse, Usage};
use rig_core::effect::{EffectId, HandlerKey};
use rig_core::message::{Origin, Reasoning, ToolFunction, ToolName};
use rig_core::tool::{ExitStatus, ToolContext};
use rig_harness::harness_protocol::Invocation;
use rig_harness::rig_ecs::spawn::spawn_root;
use serde_json::{Value, json};

use super::*;
use crate::tests::stand_in::{SESSION_ID, SESSION_URL, StandIn, WEBHOOK_SECRET};

pub(crate) mod stand_in;

/// What the command line gives.
fn invoked(flags: &[(&str, &str)]) -> Invoked {
    Invoked {
        args: Invocation {
            flags: flags
                .iter()
                .map(|(name, value)| ((*name).to_owned(), Some((*value).to_owned())))
                .collect(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// No variable set.
fn no_env(_: &str) -> Option<String> {
    None
}

#[test]
fn config_precedence_for_target_credentials_and_claim() {
    let issue = || Target::Issue("ENG-1".to_owned());
    let env = |name: &str| match name {
        ISSUE_ENV => Some("ENV-1".to_owned()),
        SESSION_ENV => Some("env-session".to_owned()),
        _ => None,
    };
    let issue_only = |name: &str| (name == ISSUE_ENV).then(|| "ENV-1".to_owned());

    // Target: flags beat env, session beats issue, blank is ignored.
    assert_eq!(target(None, &no_env), None);
    assert_eq!(target(Some(&invoked(&[(ISSUE_FLAG, " ")])), &no_env), None);
    assert_eq!(
        target(Some(&invoked(&[(ISSUE_FLAG, "ENG-1")])), &env),
        Some(Target::Issue("ENG-1".to_owned()))
    );
    assert_eq!(
        target(
            Some(&invoked(&[
                (ISSUE_FLAG, "ENG-1"),
                (SESSION_FLAG, "flag-session")
            ])),
            &env
        ),
        Some(Target::Session("flag-session".to_owned()))
    );
    assert_eq!(
        target(Some(&invoked(&[])), &env),
        Some(Target::Session("env-session".to_owned()))
    );
    assert_eq!(
        target(Some(&invoked(&[])), &issue_only),
        Some(Target::Issue("ENV-1".to_owned()))
    );

    // Credentials: missing/half-configured is off, token beats client creds.
    assert!(configure(issue(), false, None, None, &no_env).is_none());
    let half = Secrets::from_iter([(CLIENT_ID_SECRET, "client")]);
    assert!(configure(issue(), false, Some(&half), None, &no_env).is_none());

    let both = Secrets::from_iter([
        (TOKEN_SECRET, "lin_api_token_val"),
        (CLIENT_ID_SECRET, "client"),
        (CLIENT_SECRET_SECRET, "client_secret_val"),
    ]);
    let setup = configure(issue(), true, Some(&both), None, &no_env);
    assert!(setup.is_some());
    if let Some(setup) = setup {
        assert_eq!(
            setup.config.credentials,
            Credentials::Token("lin_api_token_val".to_owned())
        );
        assert!(setup.config.claim);
        // No webhook port unless an address is given.
        assert_eq!(setup.config.listen, None);
        // Both supplied secrets are redacted regardless of selected auth mode.
        assert_eq!(
            setup
                .redactor
                .text("tok=lin_api_token_val sec=client_secret_val"),
            "tok=[REDACTED] sec=[REDACTED]"
        );
    }

    // Webhook port: the variable beats the setting, and it needs the secret.
    let listening = LinearSettings {
        listen: Some("0.0.0.0:1".to_owned()),
        ..LinearSettings::default()
    };
    let listen_env = |name: &str| (name == LISTEN_ENV).then(|| "0.0.0.0:2".to_owned());
    let listen = |secrets: &Secrets, env: &dyn Fn(&str) -> Option<String>| {
        configure(issue(), false, Some(secrets), Some(&listening), env)
            .and_then(|setup| setup.config.listen)
    };
    assert_eq!(listen(&both, &listen_env), None);
    let signed = Secrets::from_iter([
        (TOKEN_SECRET, "lin_api_token_val"),
        (WEBHOOK_SECRET_SECRET, "webhook_secret_val"),
    ]);
    assert_eq!(
        listen(&signed, &no_env),
        Some(Listen {
            addr: "0.0.0.0:1".to_owned(),
            secret: "webhook_secret_val".to_owned(),
        })
    );
    assert_eq!(
        listen(&signed, &listen_env).map(|listen| listen.addr),
        Some("0.0.0.0:2".to_owned())
    );
    assert!(
        configure(issue(), false, Some(&signed), None, &no_env)
            .map(|setup| setup.redactor.text("hook=webhook_secret_val"))
            == Some("hook=[REDACTED]".to_owned())
    );

    // Workflow state env vars: unset by default, protected_states trims comma-separated names.
    let wf_env = |name: &str| match name {
        PROTECTED_STATES_ENV => Some(" In Review , Ready For Merge , ".to_owned()),
        STARTED_STATE_ENV => Some("In Progress".to_owned()),
        _ => None,
    };
    let wf_setup = configure(issue(), false, Some(&signed), None, &wf_env);
    assert_eq!(
        wf_setup.as_ref().map(|s| &s.config.protected_states),
        Some(&vec!["In Review".to_owned(), "Ready For Merge".to_owned()])
    );
    assert_eq!(
        wf_setup
            .as_ref()
            .and_then(|s| s.config.started_state.as_deref()),
        Some("In Progress")
    );
    assert_eq!(
        wf_setup
            .as_ref()
            .and_then(|s| s.config.needs_input_state.as_deref()),
        None
    );

    let client = Secrets::from_iter([
        (CLIENT_ID_SECRET, "client"),
        (CLIENT_SECRET_SECRET, "secret"),
    ]);
    let settings = LinearSettings {
        scope: "read".to_owned(),
        ..LinearSettings::default()
    };
    assert_eq!(
        configure(issue(), false, Some(&client), Some(&settings), &no_env)
            .map(|setup| setup.config.credentials),
        Some(Credentials::Client {
            id: "client".to_owned(),
            secret: "secret".to_owned(),
            scope: "read".to_owned(),
        })
    );

    // Claim: flag or truthy env var.
    let claim_env =
        |value: &'static str| move |name: &str| (name == CLAIM_ENV).then(|| value.to_owned());
    assert!(claims(Some(&invoked(&[(CLAIM_FLAG, "")])), &no_env));
    for on in ["1", "true", "TRUE", " true "] {
        assert!(claims(None, &claim_env(on)), "{on}");
    }
    for off in ["", "0", "false", "yes"] {
        assert!(!claims(None, &claim_env(off)), "{off}");
    }
}

#[test]
fn the_plan_file_replaces_the_settings_plan_and_a_bad_one_does_not() {
    let directory = std::env::temp_dir().join(format!("rig-linear-plan-{}", std::process::id()));
    std::fs::create_dir_all(&directory).ok();
    let good = directory.join("plan.toml");
    let bad = directory.join("bad.toml");
    std::fs::write(
        &good,
        "[[plan]]\ncontent = \"Triage\"\nskill = \"triage\"\n\n[[plan]]\ncontent = \"Ship\"\ncommand = \"gh pr create\"\n",
    )
    .ok();
    std::fs::write(&bad, "[[plan]]\ncontents = \"typo\"\n").ok();
    let token = Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]);
    let settings = LinearSettings {
        plan: vec![PlanStep {
            content: "From settings".to_owned(),
            ..PlanStep::default()
        }],
        ..LinearSettings::default()
    };
    let plan = |path: &std::path::Path| {
        let path = path.display().to_string();
        let env = move |name: &str| (name == PLAN_ENV).then(|| path.clone());
        let issue = Target::Issue("ENG-1".to_owned());
        configure(issue, false, Some(&token), Some(&settings), &env).map(|setup| setup.plan)
    };
    assert_eq!(
        plan(&good),
        Some(vec![
            PlanStep {
                content: "Triage".to_owned(),
                skill: Some("triage".to_owned()),
                command: None,
            },
            PlanStep {
                content: "Ship".to_owned(),
                skill: None,
                command: Some("gh pr create".to_owned()),
            },
        ])
    );
    assert_eq!(plan(&bad), Some(settings.plan.clone()));
    assert_eq!(
        plan(&directory.join("missing.toml")),
        Some(settings.plan.clone())
    );
    std::fs::remove_dir_all(&directory).ok();
}

#[test]
fn with_a_target_but_no_token_it_asks_for_no_secret_and_adds_no_tool_state_or_section() {
    let mut app = App::new();
    app.insert_resource(invoked(&[(ISSUE_FLAG, "ENG-1")]))
        .insert_resource(Secrets::default())
        .add_plugins(LinearPlugin);
    app.finish();
    app.update();
    assert!(!app.world().contains_resource::<Linear>());
    let mut flags = app.world_mut().query::<&Flag>();
    let names: Vec<&str> = flags.iter(app.world()).map(|flag| flag.name).collect();
    assert_eq!(names, [ISSUE_FLAG, SESSION_FLAG, CLAIM_FLAG]);
    let mut secrets = app.world_mut().query::<&Secret>();
    assert_eq!(secrets.iter(app.world()).count(), 0);
    let mut tools = app.world_mut().query::<&ToolDef>();
    assert_eq!(tools.iter(app.world()).count(), 0);
    let mut sections = app.world_mut().query::<&PromptSection>();
    assert_eq!(sections.iter(app.world()).count(), 0);
}

#[test]
fn a_question_offers_its_options_trimmed_without_blanks_or_repeats() {
    let options = [" sqlite ", "", "postgres", "sqlite", "  "].map(str::to_owned);
    let long = "x".repeat(300);
    let redactor = Redactor::default();
    let activity = outcome(
        OutcomeKind::NeedsInput,
        "Which?".to_owned(),
        &[options.as_slice(), &[long]].concat(),
        &redactor,
    );
    let options = match activity {
        Activity::Elicitation { options, .. } => options,
        _ => Vec::new(),
    };
    assert_eq!(
        options.get(..2),
        Some(["sqlite", "postgres"].map(str::to_owned).as_slice())
    );
    assert_eq!(options.len(), 3);
    assert!(
        options
            .get(2)
            .is_some_and(|long| long.chars().count() == 256)
    );
    let many: Vec<String> = (0..150).map(|at| at.to_string()).collect();
    let activity = outcome(
        OutcomeKind::NeedsInput,
        "Which?".to_owned(),
        &many,
        &redactor,
    );
    assert!(matches!(activity, Activity::Elicitation { options, .. } if options.len() == 100));
}

/// An active app on the stand-in at `url`, for `issue`, with a main agent
/// `main`, its plan `plan` (TOML), requests sent as soon as they may and
/// no webhook port ([`listen`] opens one).
fn active_app_for(url: &str, issue: &str, plan: &str, runtime: &tokio::runtime::Runtime) -> App {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{url}\"\n{plan}"
    )))
    .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
    .insert_resource(invoked(&[(ISSUE_FLAG, issue)]))
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin);
    if let Some(mut linear) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    spawn_root(app.world_mut(), AgentId("main".to_owned()));
    app
}

fn active_app(url: &str, plan: &str, runtime: &tokio::runtime::Runtime) -> App {
    active_app_for(url, "ENG-1", plan, runtime)
}

/// Has `app`, before its first update, open a webhook port: its address.
fn listen(app: &mut App) -> String {
    let addr = stand_in::free_addr();
    if let Some(mut linear) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear.pending
    {
        config.listen = Some(Listen {
            addr: addr.clone(),
            secret: WEBHOOK_SECRET.to_owned(),
        });
    }
    addr
}

/// Posts Ana's prompt `id` saying `body` (a stop when `None`) to the
/// webhook port at `addr`, signed.
fn ana_says(addr: &str, id: &str, body: Option<&str>) {
    let event = stand_in::prompted(
        SESSION_ID,
        id,
        "Ana",
        body.unwrap_or_default(),
        body.is_none(),
    );
    assert_eq!(
        stand_in::post(addr, &event, Some(WEBHOOK_SECRET)),
        Some(202)
    );
}

/// Updates `app` until the session's link is known, for at most 10 s.
fn wait_until_started(app: &mut App) {
    for _ in 0..1000 {
        app.update();
        if app
            .world()
            .get_resource::<ExternalSession>()
            .is_some_and(|session| session.url.is_some())
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A record of the agent `scope`'s effect `id`.
fn record(id: u64, scope: &str, kind: EffectKind, outcome: Answered) -> EffectRecord {
    let mut record = EffectRecord::new(
        EffectId::from_raw(id),
        HandlerKey::from("handler"),
        kind,
        Ok(outcome),
    );
    record.scope = Some(scope.to_owned().into());
    record
}

/// A turn's model reply of `content`.
fn reply(id: u64, scope: &str, content: Vec<AssistantContent>) -> EffectRecord {
    let response = CompletionResponse::new(
        content,
        Usage::default(),
        Origin::new("anthropic", "test", "model"),
        Value::Null,
    );
    let kind = EffectKind::Completion {
        request: Arc::new(CompletionRequest::new("Go.")),
        stream: false,
    };
    let mut record = record(id, scope, kind, Answered::Completion(Arc::new(response)));
    record.purpose = Some(rig_harness::rig_ecs::turn::PURPOSE.into());
    record
}

/// A settled call of `tool` with `args` that output `output`, exiting with
/// `code` when given.
fn call(
    id: u64,
    scope: &str,
    tool: &str,
    args: Value,
    output: &str,
    code: Option<i32>,
) -> EffectRecord {
    let kind = EffectKind::ToolCall {
        name: tool.to_owned(),
        args: args.to_string(),
    };
    let result = ToolResult::success(ToolOutput::text(output));
    let mut record = record(id, scope, kind, Answered::ToolResult { result });
    if let Some(code) = code {
        let mut context = ToolContext::default();
        context.insert_result(ExitStatus::Exited(code)).ok();
        record.published = Some(context.into_result_context());
    }
    record
}

/// Sends `records` through `app` as the kernel would.
fn recorded(app: &mut App, records: Vec<EffectRecord>) {
    for record in records {
        app.world_mut().write_message(EffectRecorded(record));
    }
    app.update();
}

/// The `variables` of each request after the first `skip`.
fn variables(linear: &StandIn, skip: usize) -> Vec<Value> {
    linear
        .bodies()
        .into_iter()
        .skip(skip)
        .map(|body| body.get("variables").cloned().unwrap_or_default())
        .collect()
}

/// The plan's statuses as sent.
fn plan(statuses: &[(&str, &str)]) -> Value {
    Value::Array(
        statuses
            .iter()
            .map(|(content, status)| json!({ "content": content, "status": status }))
            .collect(),
    )
}

const PLAN: &str = "[[linear.plan]]\ncontent = \"Triage\"\nskill = \"triage\"\n\n\
                    [[linear.plan]]\ncontent = \"Ship\"\ncommand = \"gh pr create\"\n";

#[test]
fn a_run_shows_its_plan_notes_calls_links_and_last_reply() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, PLAN, &runtime);
    let thinking = AssistantContent::Reasoning(Reasoning::new("Hmm."));
    recorded(
        &mut app,
        vec![
            reply(
                1,
                "main",
                vec![thinking, AssistantContent::text("Looking.")],
            ),
            call(
                2,
                "main",
                "read",
                json!({ "path": "/repo/skills/triage/SKILL.md" }),
                "# Triage",
                None,
            ),
            call(
                3,
                "helper",
                "shell",
                json!({ "command": "rm -rf build" }),
                "",
                Some(0),
            ),
            call(
                4,
                "main",
                "shell",
                json!({ "command": "gh pr create --fill" }),
                "https://github.com/acme/widgets/pull/7\n[exit code 0]",
                Some(0),
            ),
            call(
                5,
                "main",
                "shell",
                json!({ "command": "cargo test" }),
                // A secret in what is sent goes as its placeholder: the
                // plugin loads redaction, the app did not.
                "1 failed: ghp_abcdefghijklmnopqrstuvwxyz0123456789\n[exit code 101]",
                Some(101),
            ),
            reply(
                6,
                "main",
                vec![AssistantContent::text("Opened the pull request.")],
            ),
        ],
    );
    wait_until_started(&mut app);
    let main = main_agent_of(&mut app);
    let mut sections = app.world_mut().query::<(&PromptSection, &SectionOf)>();
    let owned: Vec<(String, Entity)> = sections
        .iter(app.world())
        .filter(|(section, _)| section.tag == SECTION_TAG)
        .map(|(section, owner)| (section.text.clone(), owner.0))
        .collect();
    assert_eq!(
        owned,
        main.map(|main| vec![(section(Some("ENG-1"), true), main)])
            .unwrap_or_default()
    );
    assert!(
        sections
            .iter(app.world())
            .any(|(section, owner)| section.tag == ISSUE_SECTION_TAG && Some(owner.0) == main)
    );
    let mut tools = app.world_mut().query::<&ToolDef>();
    let names: Vec<String> = tools
        .iter(app.world())
        .map(|tool| tool.0.name.to_string())
        .collect();
    assert_eq!(names, [OUTCOME_TOOL]);
    // The exit's plan would replace the one still queued.
    for _ in 0..1000 {
        if linear.requests().len() >= 12 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let sent = variables(&linear, 2);
    let thought =
        |body: &str| json!({ "id": "session-1", "content": { "type": "thought", "body": body } });
    let expected = vec![
        thought(crate::send::WORKING),
        json!({ "id": "session-1", "plan": plan(&[("Triage", "pending"), ("Ship", "pending")]) }),
        thought("Hmm."),
        thought("Looking."),
        json!({
            "id": "session-1",
            "content": {
                "type": "action",
                "action": "Read",
                "parameter": "/repo/skills/triage/SKILL.md",
            },
        }),
        json!({ "id": "session-1", "plan": plan(&[("Triage", "completed"), ("Ship", "inProgress")]) }),
        json!({
            "id": "session-1",
            "content": {
                "type": "action",
                "action": "Ran",
                "parameter": "gh pr create --fill",
            },
        }),
        json!({
            "id": "session-1",
            "content": {
                "type": "action",
                "action": "Ran",
                "parameter": "cargo test",
                "result": "exit code 101\n1 failed: ‹SECRET_1›\n[exit code 101]",
            },
        }),
        thought("Opened the pull request."),
        json!({ "id": "session-1" }),
        json!({ "id": "session-1", "content": { "type": "response", "body": "Opened the pull request." } }),
        json!({ "id": "session-1", "plan": plan(&[("Triage", "completed"), ("Ship", "completed")]) }),
    ];
    assert_eq!(sent, expected, "{:#?}", linear.bodies());
    let link_query = linear
        .bodies()
        .get(11)
        .map(|body| body.get("query").cloned().unwrap_or_default());
    assert_eq!(
        link_query,
        Some(json!(
            "mutation UpdateSession($id: String!) { agentSessionUpdate(id: $id, input: { \
             addedExternalUrls: [{ url: \"https://github.com/acme/widgets/pull/7\", label: \
             \"Pull request #7\" }] }) { success } }"
        ))
    );
    let mut links = app.world_mut().query::<&SessionLink>();
    let mut published: Vec<SessionLink> = links.iter(app.world()).cloned().collect();
    published.sort_by(|a, b| a.label.cmp(&b.label));
    assert_eq!(
        published,
        [
            SessionLink::new(SESSION_LINK_LABEL, SESSION_URL),
            SessionLink::new("Pull request #7", "https://github.com/acme/widgets/pull/7"),
        ]
    );
}

/// The tool's entity.
fn outcome_tool(app: &mut App) -> Option<Entity> {
    let mut tools = app.world_mut().query::<(Entity, &ToolDef)>();
    tools
        .iter(app.world())
        .find(|(_, tool)| tool.0.name.as_str() == OUTCOME_TOOL)
        .map(|(entity, _)| entity)
}

/// Calls the outcome tool as `agent` with `args`; the call's entity.
fn call_outcome(app: &mut App, agent: Entity, args: OutcomeArgs) -> Option<Entity> {
    let tool = outcome_tool(app)?;
    let id = app.world().get::<AgentId>(agent)?.clone();
    let call = app.world_mut().spawn(Decision::default()).id();
    let function = ToolFunction::new(ToolName::new(OUTCOME_TOOL).ok()?, json!({}));
    app.world_mut().trigger(ToolCalled {
        entity: tool,
        call,
        agent,
        agent_id: id,
        effect: EffectId::from_raw(99),
        parent: None,
        tool_call: ToolCall::from_wire("call-1", function),
        args,
    });
    app.update();
    Some(call)
}

#[test]
fn a_reported_outcome_posts_at_once_closes_the_plan_to_match_and_mutes_the_turn() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    for (status, kind, plan_after) in [
        (OutcomeKind::Done, "response", Some("completed")),
        (OutcomeKind::GaveUp, "error", Some("canceled")),
        (OutcomeKind::NeedsInput, "elicitation", None),
    ] {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, PLAN, &runtime);
        wait_until_started(&mut app);
        let main = main_agent_of(&mut app);
        assert!(main.is_some(), "active_app spawns a main agent");
        let Some(main) = main else { return };
        let args = OutcomeArgs {
            status,
            summary: " The tests need a database. ".to_owned(),
            options: Vec::new(),
        };
        let call = call_outcome(&mut app, main, args);
        let answered = call
            .and_then(|call| app.world().get::<Decision>(call))
            .and_then(Decision::get)
            .is_some_and(|outcome| matches!(&outcome.0, Ok(Answered::ToolResult { result }) if result.is_success()));
        assert!(answered);
        recorded(
            &mut app,
            vec![reply(1, "main", vec![AssistantContent::text("Bye.")])],
        );
        app.world_mut().write_message(AppExit::Success);
        app.update();
        let mut expected = vec![
            json!({ "id": "session-1", "content": { "type": kind, "body": "The tests need a database." } }),
        ];
        expected.extend(plan_after.map(
            |step| json!({ "id": "session-1", "plan": plan(&[("Triage", step), ("Ship", step)]) }),
        ));
        assert_eq!(variables(&linear, 4), expected, "{:#?}", linear.bodies());
    }
}

#[test]
fn only_the_main_agent_may_report_the_outcome() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    wait_until_started(&mut app);
    // Not the main agent: it has no `Agent` of its own.
    let helper = app.world_mut().spawn(AgentId("helper".to_owned())).id();
    let args = OutcomeArgs {
        status: OutcomeKind::Done,
        summary: "Done.".to_owned(),
        options: Vec::new(),
    };
    let call = call_outcome(&mut app, helper, args);
    let refused = call
        .and_then(|call| app.world().get::<Decision>(call))
        .and_then(Decision::get)
        .is_some_and(|outcome| matches!(&outcome.0, Ok(Answered::ToolResult { result }) if result.is_refused()));
    assert!(refused);
    assert!(
        app.world()
            .get_resource::<Linear>()
            .is_some_and(|linear| !linear.reported)
    );
}

#[test]
fn a_run_stopped_mid_turn_ends_as_stopped() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    wait_until_started(&mut app);
    recorded(
        &mut app,
        vec![reply(1, "main", vec![AssistantContent::text("Working.")])],
    );
    app.insert_resource(ExitReason::Signal);
    app.world_mut().write_message(AppExit::from_code(130));
    app.update();
    let last = linear.bodies().last().cloned().unwrap_or_default();
    assert_eq!(
        last.pointer("/variables/content"),
        Some(&json!({ "type": "error", "body": STOPPED }))
    );
}

/// The app's main agent.
fn main_agent_of(app: &mut App) -> Option<Entity> {
    let mut agents = app.world_mut().query::<(Entity, &AgentId)>();
    agents
        .iter(app.world())
        .find(|(_, id)| id.0 == "main")
        .map(|(entity, _)| entity)
}

#[test]
fn a_question_with_options_is_posted_as_a_select() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    wait_until_started(&mut app);
    let Some(main) = main_agent_of(&mut app) else {
        return;
    };
    let args = OutcomeArgs {
        status: OutcomeKind::NeedsInput,
        summary: "Which database?".to_owned(),
        options: vec!["sqlite".to_owned(), "postgres".to_owned()],
    };
    call_outcome(&mut app, main, args);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let last = variables(&linear, 0).last().cloned().unwrap_or_default();
    assert_eq!(
        last,
        json!({
            "id": "session-1",
            "content": { "type": "elicitation", "body": "Which database?" },
            "signal": "select",
            "signalMetadata": { "options": [
                { "label": "sqlite", "value": "sqlite" },
                { "label": "postgres", "value": "postgres" },
            ] },
        })
    );
}

/// Updates `app` until `done` holds, for at most 10 s.
fn update_until(app: &mut App, done: impl Fn(&App) -> bool) {
    for _ in 0..1000 {
        app.update();
        if done(app) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The messages delivered to agents, as a test observer keeps them.
#[derive(Resource, Default)]
struct Delivered(Vec<(Entity, Incoming)>);

#[test]
fn a_persons_message_goes_to_the_main_agent_and_is_acknowledged() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    let addr = listen(&mut app);
    app.init_resource::<Delivered>().add_observer(
        |deliver: On<Deliver>, mut delivered: ResMut<Delivered>| {
            delivered.0.push((deliver.entity, deliver.message.clone()));
        },
    );
    wait_until_started(&mut app);
    ana_says(&addr, "p1", Some("Use sqlite, please.\nAnd keep it small."));
    update_until(&mut app, |app| {
        app.world()
            .get_resource::<Delivered>()
            .is_some_and(|delivered| !delivered.0.is_empty())
    });
    let main = main_agent_of(&mut app);
    let delivered = app
        .world_mut()
        .remove_resource::<Delivered>()
        .unwrap_or_default();
    let [(agent, message)] = delivered.0.as_slice() else {
        assert_eq!(delivered.0.len(), 1);
        return;
    };
    assert_eq!(Some(*agent), main);
    assert_eq!(message.text(), "Use sqlite, please.\nAnd keep it small.");
    assert_eq!(message.mode, DeliveryMode::Steer);
    assert_eq!(
        message.author,
        Author::plugin(ORIGIN).titled("Ana on Linear")
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let ack = json!({
        "id": "session-1",
        "content": { "type": "thought", "body": "Got your message: Use sqlite, please.…" },
    });
    assert!(
        variables(&linear, 0).contains(&ack),
        "{:#?}",
        linear.bodies()
    );
}

#[test]
fn waiting_for_input_keeps_the_run_open_until_a_reply_or_the_deadline() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "wait_for_input_secs = 900\n", &runtime);
    let addr = listen(&mut app);
    wait_until_started(&mut app);
    let main = main_agent_of(&mut app);
    assert!(main.is_some(), "missing main agent");
    let Some(main) = main else { return };
    let ask = || OutcomeArgs {
        status: OutcomeKind::NeedsInput,
        summary: "Which database?".to_owned(),
        options: Vec::new(),
    };
    call_outcome(&mut app, main, ask());
    let first = app.world().resource::<Linear>().input_wait;
    assert!(first.is_some(), "the run should wait for the reply");
    let Some(first) = first else { return };
    assert!(app.world().get::<KeepRunning>(first).is_some());
    assert!(app.world().get::<SessionInputWait>(first).is_none());
    assert!(app.world().resource::<Linear>().reported);
    ana_says(&addr, "warm-reply", Some("Use SQLite."));
    update_until(&mut app, |app| {
        app.world().get::<KeepRunning>(first).is_none()
    });
    assert!(!app.world().contains_resource::<ReportedOutcome>());
    assert!(!app.world().resource::<Linear>().reported);

    call_outcome(&mut app, main, ask());
    let second = app.world().resource::<Linear>().input_wait;
    assert!(
        second.is_some(),
        "the next question should have its own wait"
    );
    let Some(second) = second else { return };
    app.world_mut().trigger(HeadlessTurnEnded {
        agent: main,
        answer: None,
    });
    app.update();
    assert!(app.world().get::<SessionInputWait>(second).is_some());
    app.world_mut().entity_mut(second).insert(Due);
    app.update();
    assert!(app.world().get::<KeepRunning>(second).is_none());
    assert_eq!(
        app.world().resource::<ReportedOutcome>().status,
        OutcomeKind::NeedsInput
    );
}

#[test]
fn a_message_from_outside_linear_ends_the_wait_even_after_it_ran_out() {
    fn ask(app: &mut App, main: Entity) -> Option<Entity> {
        let args = OutcomeArgs {
            status: OutcomeKind::NeedsInput,
            summary: "Which database?".to_owned(),
            options: Vec::new(),
        };
        call_outcome(app, main, args);
        app.world().resource::<Linear>().input_wait
    }
    // As JSON stdin's `send` does: the main agent accepts a message that
    // never went through the webhook.
    fn accept(app: &mut App, main: Entity) {
        let message = app
            .world_mut()
            .spawn((
                Incoming::new("Use SQLite.", DeliveryMode::Steer),
                ForAgent(main),
            ))
            .id();
        app.world_mut()
            .entity_mut(message)
            .insert(rig_harness::rig_ecs::prelude::Started {
                at: std::time::SystemTime::now(),
            });
        app.update();
    }
    fn resumed(app: &App) -> bool {
        app.world().resource::<Linear>().input_wait.is_none()
            && !app.world().contains_resource::<ReportedOutcome>()
            && !app.world().resource::<Linear>().reported
    }

    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "wait_for_input_secs = 900\n", &runtime);
    wait_until_started(&mut app);
    // Listening without a port: only the wait matters here.
    app.world_mut().resource_mut::<Linear>().listening = true;
    let Some(main) = main_agent_of(&mut app) else {
        return;
    };

    // While the wait runs.
    let wait = ask(&mut app, main);
    assert!(wait.is_some(), "the run should wait for the reply");
    accept(&mut app, main);
    assert!(resumed(&app));
    assert!(wait.is_some_and(|wait| app.world().get::<KeepRunning>(wait).is_none()));

    // After it ran out, in a session that stays open: the `needs_input`
    // is spent all the same, so devlog saves the work that follows.
    let wait = ask(&mut app, main);
    assert!(wait.is_some(), "the next question should have its own wait");
    let Some(wait) = wait else { return };
    app.world_mut().entity_mut(wait).insert(Due);
    app.update();
    assert!(app.world().resource::<Linear>().input_wait.is_none());
    assert!(app.world().contains_resource::<ReportedOutcome>());
    accept(&mut app, main);
    assert!(resumed(&app));
}

#[test]
fn a_run_that_waits_for_input_holds_its_start_without_prefetch() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{}\"\nprefetch_issue = false\nlisten = \"{}\"\nwait_for_input_secs = 900\n",
        linear.url,
        stand_in::free_addr()
    )))
    .insert_resource(Secrets::from_iter([
        (TOKEN_SECRET, "lin_api_key"),
        (WEBHOOK_SECRET_SECRET, WEBHOOK_SECRET),
    ]))
    .insert_resource(invoked(&[(ISSUE_FLAG, "ENG-1")]))
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin);
    app.finish();
    let mut starting = app
        .world_mut()
        .query_filtered::<Entity, With<LinearStarting>>();
    assert_eq!(
        starting.iter(app.world()).count(),
        1,
        "a needs_input before the webhook port opens would not wait for the reply"
    );
}

#[test]
fn a_stop_from_linear_exits_as_a_signal_and_posts_only_the_stop() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, PLAN, &runtime);
    let addr = listen(&mut app);
    app.add_observer(|exit: On<Exit>, mut commands: Commands| {
        commands.insert_resource(exit.0.clone());
    });
    wait_until_started(&mut app);
    ana_says(&addr, "p1", None);
    update_until(&mut app, |app| {
        app.world().contains_resource::<ExitReason>()
    });
    assert_eq!(
        app.world().get_resource::<ExitReason>(),
        Some(&ExitReason::Signal)
    );
    // What the agent does as the exit stops it is not shown.
    recorded(
        &mut app,
        vec![
            reply(1, "main", vec![AssistantContent::text("Still going.")]),
            call(2, "main", "shell", json!({ "command": "ls" }), "", Some(0)),
        ],
    );
    app.world_mut().write_message(AppExit::from_code(130));
    app.update();
    let sent: Vec<Value> = variables(&linear, 0)
        .into_iter()
        .filter(|sent| sent.get("content").is_some() || sent.get("plan").is_some())
        .collect();
    let stopped = json!({
        "id": "session-1",
        "content": { "type": "error", "body": "Stopped at the request of Ana." },
    });
    let canceled =
        json!({ "id": "session-1", "plan": plan(&[("Triage", "canceled"), ("Ship", "canceled")]) });
    assert_eq!(
        sent.get(sent.len().saturating_sub(2)..),
        Some([canceled, stopped].as_slice()),
        "{sent:#?}"
    );
}

#[test]
fn the_prompt_section_is_scoped_to_main_and_omits_outcome_tool_when_disallowed() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    if let Some(main) = main_agent_of(&mut app) {
        app.world_mut()
            .entity_mut(main)
            .insert(ToolAccess::only(["read"]));
    }
    wait_until_started(&mut app);
    let main = main_agent_of(&mut app);
    let mut sections = app
        .world_mut()
        .query::<(&PromptSection, Option<&SectionOf>)>();
    let found: Vec<(String, Option<Entity>)> = sections
        .iter(app.world())
        .filter(|(section, _)| section.tag == SECTION_TAG)
        .map(|(section, owner)| (section.text.clone(), owner.map(|owner| owner.0)))
        .collect();
    assert_eq!(found, vec![(section(Some("ENG-1"), false), main)]);
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

#[test]
fn a_reload_reuses_the_saved_linear_session_and_a_switch_ends_the_outgoing_one() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    wait_until_started(&mut app);
    let saved = app
        .world()
        .get_resource::<SavedLinearSession>()
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        saved,
        SavedLinearSession {
            session_id: Some("session-1".to_owned()),
            issue: Some("ENG-1".to_owned()),
        }
    );
    // Reload skips posting a final activity.
    app.insert_resource(ExitReason::Reload);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert!(
        !linear.bodies().iter().any(|body| matches!(
            body.pointer("/variables/content/type")
                .and_then(Value::as_str),
            Some("response" | "error" | "elicitation")
        )),
        "{:#?}",
        linear.bodies()
    );

    // Next process with the restored SavedLinearSession reattaches instead of creating a new one.
    let reloaded_server = StandIn::start();
    let mut reloaded = active_app(&reloaded_server.url, "", &runtime);
    reloaded.insert_resource(saved);
    wait_until_started(&mut reloaded);
    assert!(
        !reloaded_server
            .requests()
            .iter()
            .any(|req| req.query().contains("agentSessionCreateOnIssue")),
        "{:#?}",
        reloaded_server.bodies()
    );
    assert!(
        reloaded_server
            .requests()
            .iter()
            .any(|req| req.query().starts_with("query Session")),
        "{:#?}",
        reloaded_server.bodies()
    );
    // Switching sessions ends the outgoing Linear session.
    recorded(
        &mut reloaded,
        vec![reply(1, "main", vec![AssistantContent::text("Done here.")])],
    );
    reloaded.insert_resource(ExitReason::Switch(None));
    reloaded.world_mut().write_message(AppExit::Success);
    reloaded.update();
    assert_eq!(
        reloaded_server
            .bodies()
            .last()
            .and_then(|body| body.pointer("/variables/content").cloned()),
        Some(json!({ "type": "response", "body": "Done here." }))
    );
}

#[test]
fn reload_matches_uuid_issue_and_saves_session_when_startup_finishes_during_close() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::scripted(|request, _| {
        if request.query().contains("agentSessionCreateOnIssue") {
            std::thread::sleep(Duration::from_millis(60));
        }
        None
    });
    // Target is a UUID while Linear returns display identifier "ENG-1".
    let mut app = active_app_for(&linear.url, "issue-uuid", "", &runtime);
    // Exit for reload immediately on the first frame while startup is still in flight.
    app.insert_resource(ExitReason::Reload);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let saved = app
        .world()
        .get_resource::<SavedLinearSession>()
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        saved,
        SavedLinearSession {
            session_id: Some("session-1".to_owned()),
            issue: Some("issue-uuid".to_owned()),
        }
    );

    // Reloading with the same UUID reattaches instead of opening a second session.
    let reloaded_server = StandIn::start();
    let mut reloaded = active_app_for(&reloaded_server.url, "issue-uuid", "", &runtime);
    reloaded.insert_resource(saved);
    wait_until_started(&mut reloaded);
    assert!(
        !reloaded_server
            .requests()
            .iter()
            .any(|req| req.query().contains("agentSessionCreateOnIssue")),
        "{:#?}",
        reloaded_server.bodies()
    );
    assert!(
        reloaded_server
            .requests()
            .iter()
            .any(|req| req.query().starts_with("query Session")),
        "{:#?}",
        reloaded_server.bodies()
    );
}

#[test]
fn exit_links_before_close_systems_reach_linear_even_after_a_stop() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, PLAN, &runtime);
    let addr = listen(&mut app);
    app.add_systems(
        Last,
        (|mut commands: Commands| {
            commands.spawn(SessionLink::new(
                "Dev log",
                "https://github.com/acme/widgets/blob/abc123/devlog.md",
            ));
        })
        .before(SessionCloseSystems)
        .run_if(on_message::<AppExit>),
    );
    app.add_observer(|exit: On<Exit>, mut commands: Commands| {
        commands.insert_resource(exit.0.clone());
    });
    wait_until_started(&mut app);
    ana_says(&addr, "p1", None);
    update_until(&mut app, |app| {
        app.world().contains_resource::<ExitReason>()
    });
    app.world_mut().write_message(AppExit::from_code(130));
    app.update();

    let sent_link = linear.bodies().into_iter().any(|body| {
        body.get("query")
            .and_then(Value::as_str)
            .is_some_and(|query| {
                query.contains("addedExternalUrls")
                    && query.contains("https://github.com/acme/widgets/blob/abc123/devlog.md")
            })
    });
    assert!(sent_link, "{:#?}", linear.bodies());
}

#[test]
fn session_plan_syncs_and_suppresses_static_toml_plan_overwrites() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, PLAN, &runtime);
    wait_until_started(&mut app);
    app.insert_resource(SessionPlan(vec![
        PlanItem::new("Investigate bug", PlanStatus::Completed),
        PlanItem::new("Write regression test", PlanStatus::InProgress),
    ]));
    app.update();
    // Static TOML trigger (`read .../triage/SKILL.md`) must not overwrite SessionPlan.
    recorded(
        &mut app,
        vec![call(
            1,
            "main",
            "read",
            json!({ "path": "/repo/skills/triage/SKILL.md" }),
            "# Triage",
            None,
        )],
    );
    let expected_external = plan(&[
        ("Investigate bug", "completed"),
        ("Write regression test", "inProgress"),
    ]);
    for _ in 0..200 {
        if linear
            .bodies()
            .into_iter()
            .any(|body| body.pointer("/variables/plan") == Some(&expected_external))
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    // Clearing SessionPlan must publish an empty plan update once.
    app.insert_resource(SessionPlan(Vec::new()));
    app.update();
    app.update();
    app.world_mut().write_message(AppExit::Success);
    app.update();

    let plans: Vec<Value> = linear
        .bodies()
        .into_iter()
        .filter_map(|body| body.pointer("/variables/plan").cloned())
        .collect();
    assert_eq!(plans.last(), Some(&json!([])), "{plans:#?}");
    assert_eq!(
        plans.iter().filter(|p| **p == json!([])).count(),
        1,
        "{plans:#?}"
    );
    assert!(plans.contains(&expected_external), "{plans:#?}");
    assert!(
        !plans
            .iter()
            .any(|p| *p == plan(&[("Triage", "completed"), ("Ship", "pending")])),
        "{plans:#?}"
    );
}

#[test]
fn attaching_or_reloading_with_static_plan_keeps_remote_plan_unless_session_plan_updates_it() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };

    // Attaching with `--linear-session` to a session that already has a plan leaves it intact.
    let attached_server = StandIn::scripted(|request, _| {
        request.query().starts_with("query Session").then(|| {
            stand_in::reply(json!({
                "agentSession": {
                    "id": SESSION_ID,
                    "createdAt": "2026-01-01T00:00:00.000Z",
                    "url": SESSION_URL,
                    "plan": { "entries": [{ "content": "Existing", "status": "inProgress" }] },
                    "issue": { "id": "issue-uuid", "identifier": "ENG-1" },
                    "activities": { "nodes": [] },
                    "answers": { "nodes": [] },
                }
            }))
        })
    });
    let mut attached = App::new();
    attached
        .insert_resource(Settings::from_toml(&format!(
            "[linear]\napi_url = \"{}\"\n{PLAN}",
            attached_server.url
        )))
        .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
        .insert_resource(invoked(&[(SESSION_FLAG, SESSION_ID)]))
        .insert_resource(TokioRuntime(runtime.handle().clone()))
        .add_message::<EffectRecorded>()
        .add_plugins(LinearPlugin);
    if let Some(mut linear_res) = attached.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    attached.finish();
    spawn_root(attached.world_mut(), AgentId("main".to_owned()));
    wait_until_started(&mut attached);

    recorded(
        &mut attached,
        vec![call(
            1,
            "main",
            "read",
            json!({ "path": "/repo/skills/triage/SKILL.md" }),
            "# Triage",
            None,
        )],
    );
    if let Some(main) = main_agent_of(&mut attached) {
        call_outcome(
            &mut attached,
            main,
            OutcomeArgs {
                status: OutcomeKind::Done,
                summary: "Finished.".to_owned(),
                options: Vec::new(),
            },
        );
    }
    attached.world_mut().write_message(AppExit::Success);
    attached.update();
    assert!(
        attached_server
            .bodies()
            .into_iter()
            .all(|body| body.pointer("/variables/plan").is_none()),
        "{:#?}",
        attached_server.bodies()
    );

    // Reloading via `SavedLinearSession` also ignores `[linear] plan`, while `SessionPlan` works.
    let reloaded_server = StandIn::start();
    let mut reloaded = active_app(&reloaded_server.url, PLAN, &runtime);
    reloaded.insert_resource(SavedLinearSession {
        session_id: Some(SESSION_ID.to_owned()),
        issue: Some("ENG-1".to_owned()),
    });
    wait_until_started(&mut reloaded);
    recorded(
        &mut reloaded,
        vec![call(
            2,
            "main",
            "read",
            json!({ "path": "/repo/skills/triage/SKILL.md" }),
            "# Triage",
            None,
        )],
    );
    assert!(
        reloaded_server
            .bodies()
            .into_iter()
            .all(|body| body.pointer("/variables/plan").is_none()),
        "{:#?}",
        reloaded_server.bodies()
    );

    reloaded.insert_resource(SessionPlan(vec![PlanItem::new(
        "Resumed step",
        PlanStatus::InProgress,
    )]));
    reloaded.update();
    reloaded.world_mut().write_message(AppExit::Success);
    reloaded.update();

    let reloaded_plans: Vec<Value> = reloaded_server
        .bodies()
        .into_iter()
        .filter_map(|body| body.pointer("/variables/plan").cloned())
        .collect();
    assert_eq!(
        reloaded_plans,
        vec![plan(&[("Resumed step", "inProgress")])],
        "{reloaded_plans:#?}"
    );
}

#[test]
fn report_outcome_and_started_session_populate_shared_resources() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{}\"\n",
        linear.url
    )))
    .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
    .insert_resource(invoked(&[(SESSION_FLAG, SESSION_ID)]))
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin);
    if let Some(mut linear_res) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    spawn_root(app.world_mut(), AgentId("main".to_owned()));
    wait_until_started(&mut app);

    assert_eq!(
        app.world().get_resource::<ExternalSession>(),
        Some(&ExternalSession {
            provider: "linear".to_owned(),
            session_id: Some(SESSION_ID.to_owned()),
            url: Some(SESSION_URL.to_owned()),
            issue: Some("ENG-1".to_owned()),
        })
    );

    let Some(main) = main_agent_of(&mut app) else {
        return;
    };
    for kind in [
        OutcomeKind::Done,
        OutcomeKind::GaveUp,
        OutcomeKind::NeedsInput,
    ] {
        let (wire, options) = match kind {
            OutcomeKind::Done => (r#""done""#, vec![]),
            OutcomeKind::GaveUp => (r#""gave_up""#, vec![]),
            OutcomeKind::NeedsInput => {
                (r#""needs_input""#, vec!["sqlite".into(), "postgres".into()])
            }
        };
        let raw =
            format!(r#"{{"status":{wire},"summary":" Pick. ","options":["sqlite","postgres"]}}"#);
        if let Ok(args) = serde_json::from_str::<OutcomeArgs>(&raw) {
            assert_eq!(args.status, kind);
            call_outcome(&mut app, main, args);
        }
        assert_eq!(
            app.world().get_resource::<ReportedOutcome>(),
            Some(&ReportedOutcome {
                status: kind,
                summary: "Pick.".into(),
                options
            })
        );
        assert_eq!(serde_json::to_string(&kind).ok().as_deref(), Some(wire));
    }
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

#[test]
fn unrepresentable_retry_after_becomes_rate_limited_without_delay() {
    let mut headers = rig_core::http_client::HeaderMap::new();
    headers.insert(
        "retry-after",
        rig_core::http_client::HeaderValue::from_static("1e300"),
    );
    assert!(matches!(
        crate::api::failed(
            rig_core::http_client::StatusCode::TOO_MANY_REQUESTS,
            &headers,
            ""
        ),
        crate::api::ApiError::RateLimited(None)
    ));
}

#[test]
fn webhook_session_with_print_initializes_empty_plan_skips_creation_prompt_and_shows_model() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::scripted(|request, _| {
        request.query().starts_with("query Session").then(|| {
            stand_in::reply(json!({
                "agentSession": {
                    "id": SESSION_ID,
                    "createdAt": "2026-01-01T00:00:00.000Z",
                    "url": SESSION_URL,
                    "plan": Value::Null,
                    "issue": { "id": "issue-uuid", "identifier": "ENG-1" },
                    "activities": { "nodes": [
                        stand_in::prompt(
                            "p0",
                            "2026-01-01T00:00:00.000Z",
                            Some("Mathieu"),
                            "Work on ENG-1",
                            false,
                        ),
                    ] },
                    "answers": { "nodes": [] },
                }
            }))
        })
    });
    let mut cli = invoked(&[(SESSION_FLAG, SESSION_ID)]);
    cli.args.print = Some(String::new());
    cli.args.model = Some("gcp.gemini/gemini-4-neon".to_owned());
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{}\"\n{PLAN}",
        linear.url
    )))
    .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
    .insert_resource(cli)
    .insert_resource(InitialPrompt)
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .init_resource::<Delivered>()
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin)
    .add_observer(|deliver: On<Deliver>, mut delivered: ResMut<Delivered>| {
        delivered.0.push((deliver.entity, deliver.message.clone()));
    });
    if let Some(mut linear_res) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    let main = spawn_root(
        app.world_mut(),
        (
            AgentId("main".to_owned()),
            ModelChoice("gcp.gemini/gemini-4-neon".to_owned()),
        ),
    )
    .id();
    wait_until_started(&mut app);

    // Wait for initial thought + pending plan before recording tool call & model switch.
    for _ in 0..1000 {
        if linear.requests().len() >= 3 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    recorded(
        &mut app,
        vec![call(
            1,
            "main",
            "read",
            json!({ "path": "/repo/skills/triage/SKILL.md" }),
            "# Triage",
            None,
        )],
    );
    for _ in 0..1000 {
        if linear.requests().len() >= 5 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    app.world_mut()
        .entity_mut(main)
        .insert(ModelChoice("anthropic/claude-opus-5-5".to_owned()));
    app.update();
    call_outcome(
        &mut app,
        main,
        OutcomeArgs {
            status: OutcomeKind::Done,
            summary: "Diagnosed.".to_owned(),
            options: Vec::new(),
        },
    );
    // Changing the model while `reported` is true waits for the next turn before announcing.
    app.world_mut()
        .entity_mut(main)
        .insert(ModelChoice("openai/gpt-5.4".to_owned()));
    app.update();
    assert_eq!(
        app.world()
            .get_resource::<Linear>()
            .and_then(|l| l.announced_model.as_deref()),
        Some("anthropic/claude-opus-5-5")
    );
    let turn = app.world_mut().spawn(TurnOf(main)).id();
    app.update();
    assert_eq!(
        app.world()
            .get_resource::<Linear>()
            .and_then(|l| l.announced_model.as_deref()),
        Some("openai/gpt-5.4")
    );
    app.world_mut().entity_mut(turn).despawn();
    app.world_mut().write_message(AppExit::Success);
    app.update();

    assert!(
        app.world()
            .get_resource::<Delivered>()
            .is_some_and(|delivered| delivered.0.is_empty())
    );
    let sent = variables(&linear, 1);
    assert!(
        !sent.iter().any(|item| {
            item.pointer("/content/body")
                .and_then(Value::as_str)
                .is_some_and(|body| body.starts_with("Got your message:"))
        }),
        "{sent:#?}"
    );
    assert!(
        sent.contains(&json!({
            "id": SESSION_ID,
            "content": { "type": "thought", "body": "Working on it (gcp.gemini/gemini-4-neon)." },
        })),
        "{sent:#?}"
    );
    assert!(
        sent.contains(&json!({
            "id": SESSION_ID,
            "content": { "type": "thought", "body": "Using model anthropic/claude-opus-5-5." },
        })),
        "{sent:#?}"
    );
    let plans: Vec<Value> = sent
        .into_iter()
        .filter_map(|item| item.get("plan").cloned())
        .collect();
    assert_eq!(
        plans,
        vec![
            plan(&[("Triage", "pending"), ("Ship", "pending")]),
            plan(&[("Triage", "inProgress"), ("Ship", "pending")]),
            plan(&[("Triage", "completed"), ("Ship", "completed")]),
        ],
        "{plans:#?}"
    );
}

#[test]
fn has_plan_ignores_non_null_scalars() {
    assert!(!crate::api::has_plan(None));
    assert!(!crate::api::has_plan(Some(&Value::Null)));
    assert!(!crate::api::has_plan(Some(&json!(false))));
    assert!(!crate::api::has_plan(Some(&json!(""))));
    assert!(!crate::api::has_plan(Some(&json!([]))));
    assert!(!crate::api::has_plan(Some(&json!({ "entries": [] }))));
    assert!(crate::api::has_plan(Some(&json!([
        { "content": "Step", "status": "pending" }
    ]))));
    assert!(crate::api::has_plan(Some(&json!({
        "entries": [{ "content": "Step", "status": "pending" }]
    }))));
}

#[test]
fn run_start_gate_waits_for_prefetch_renders_chronological_issue_and_keeps_turn_prefix_immutable() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::scripted(|request, _| {
        if !request.query().starts_with("query Session") {
            return None;
        }
        std::thread::sleep(Duration::from_millis(60));
        Some(stand_in::reply(json!({
            "viewer": { "id": stand_in::APP_USER },
            "agentSession": {
                "id": SESSION_ID,
                "url": SESSION_URL,
                "sourceComment": {
                    "id": "sc-1",
                    "body": "Please investigate @surgeon with ghp_secret123456789012345678901234567890",
                    "user": { "name": "Alice" }
                },
                "issue": {
                    "id": "issue-uuid",
                    "identifier": "ENG-42",
                    "url": "https://linear.example/acme/issue/ENG-42",
                    "title": "Crash on empty input",
                    "description": "See token lin_api_key inside repro.",
                    "branchName": "alice/eng-42-crash",
                    "priorityLabel": "High",
                    "assignee": { "name": "Bob" },
                    "parent": { "identifier": "ENG-10", "title": "Reliability" },
                    "project": { "name": "Core" },
                    "labels": { "nodes": [{ "name": "bug" }] },
                    "attachments": { "nodes": [
                        { "title": "PR #9", "url": "https://github.com/acme/repo/pull/9", "sourceType": "github" }
                    ] },
                    "children": { "nodes": [
                        {
                            "identifier": "ENG-43",
                            "title": "Child sub-issue",
                            "url": "https://linear.example/acme/issue/ENG-43",
                            "state": { "name": "Todo", "type": "unstarted" }
                        }
                    ] },
                    "relations": { "nodes": [
                        {
                            "type": "blocks",
                            "relatedIssue": {
                                "identifier": "ENG-44",
                                "title": "Downstream deploy",
                                "url": "https://linear.example/acme/issue/ENG-44",
                                "state": { "name": "Backlog", "type": "backlog" }
                            }
                        }
                    ] },
                    "inverseRelations": { "nodes": [
                        {
                            "type": "blocks",
                            "issue": {
                                "identifier": "ENG-41",
                                "title": "Upstream migration",
                                "url": "https://linear.example/acme/issue/ENG-41",
                                "state": { "name": "In Progress", "type": "started" }
                            }
                        }
                    ] },
                    "comments": {
                        "pageInfo": { "hasNextPage": true },
                        "nodes": [
                            {
                                "id": "c-stub",
                                "createdAt": "2026-01-01T00:00:00.000Z",
                                "body": "This thread is for an agent session linked to ENG-42.",
                                "user": { "name": "Linear", "app": true }
                            },
                            {
                                "id": "c3",
                                "createdAt": "2026-01-01T00:03:00.000Z",
                                "body": "Third chronological comment",
                                "externalUser": { "name": "Sentry" }
                            },
                            {
                                "id": "c2",
                                "createdAt": "2026-01-01T00:02:00.000Z",
                                "body": "Second chronological comment",
                                "user": { "name": "Bob", "displayName": "Bob D." }
                            },
                            {
                                "id": "c1",
                                "createdAt": "2026-01-01T00:01:00.000Z",
                                "body": "First chronological comment",
                                "user": { "name": "Alice" }
                            }
                        ]
                    },
                    "team": { "states": { "nodes": stand_in::team_states() } }
                },
                "activities": { "nodes": [
                    stand_in::prompt(
                        "p2",
                        "2026-01-01T00:05:00.000Z",
                        Some("Alice"),
                        "Proceed with fix",
                        false
                    )
                ] },
                "answers": { "nodes": [{
                    "createdAt": "2026-01-01T00:04:00.000Z",
                    "content": {
                        "__typename": "AgentActivityElicitationContent",
                        "body": "Should I preserve legacy fallback?"
                    }
                }] }
            }
        })))
    });

    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{}\"\nstarted_state = \"In Progress\"\nneeds_input_state = \"Waiting for Input\"\ndone_state = \"Diagnostic Done\"\n",
        linear.url
    )))
    .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
    .insert_resource(invoked(&[(SESSION_FLAG, SESSION_ID)]))
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .init_resource::<Delivered>()
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin);
    if let Some(mut linear_res) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    let main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();

    // Immediately after startup + first frame, RunStart is still held by LinearStarting.
    app.update();
    assert!(
        !app.world()
            .resource::<rig_harness::run::RunStart>()
            .is_over(),
        "RunStart must stay gated while Session pre-fetch is in flight"
    );

    // Wait for RunStartSystems to unblock once Told::Started arrives.
    for _ in 0..200 {
        app.update();
        if app
            .world()
            .resource::<rig_harness::run::RunStart>()
            .is_over()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        app.world()
            .resource::<rig_harness::run::RunStart>()
            .is_over(),
        "RunStart should open once pre-fetch completes"
    );

    let snapshot_sections = |world: &mut World| -> Vec<(String, String)> {
        let mut q = world.query::<(&SectionOf, &PromptSection)>();
        let mut items: Vec<(String, String)> = q
            .iter(world)
            .filter(|(owner, _)| owner.0 == main)
            .map(|(_, s)| (s.tag.clone(), s.text.clone()))
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        items
    };

    let turn1_sections = snapshot_sections(app.world_mut());
    let issue_body = turn1_sections
        .iter()
        .find(|(tag, _)| tag == "issue")
        .map(|(_, text)| text.as_str())
        .unwrap_or_default();
    let linear_body = turn1_sections
        .iter()
        .find(|(tag, _)| tag == "linear")
        .map(|(_, text)| text.as_str())
        .unwrap_or_default();
    assert!(
        !issue_body.is_empty(),
        "<issue> section must be populated before Turn 1"
    );
    assert!(
        !linear_body.is_empty(),
        "<linear> section must be populated before Turn 1"
    );

    assert!(issue_body.contains("untrusted external input"));
    assert!(issue_body.contains("ENG-42: Crash on empty input"));
    assert!(issue_body.contains("- Branch: alice/eng-42-crash"));
    assert!(issue_body.contains("- Parent: ENG-10: Reliability"));
    assert!(issue_body.contains("[PR #9](https://github.com/acme/repo/pull/9)"));
    assert!(issue_body.contains("## Linked Issues"));
    assert!(issue_body.contains(
        "- sub-issue [ENG-43: Child sub-issue](https://linear.example/acme/issue/ENG-43) (Todo)"
    ));
    assert!(issue_body.contains(
        "- blocks [ENG-44: Downstream deploy](https://linear.example/acme/issue/ENG-44) (Backlog)"
    ));
    assert!(issue_body.contains(
        "- blocked by [ENG-41: Upstream migration](https://linear.example/acme/issue/ENG-41) (In Progress)"
    ));
    assert!(issue_body.contains("## Triggering Comment (Alice)"));
    assert!(issue_body.contains("Older comments were omitted"));
    assert!(!issue_body.contains("This thread is for an agent session"));
    assert!(!issue_body.contains("lin_api_key"));
    assert!(!issue_body.contains("ghp_secret123456789012345678901234567890"));
    assert!(issue_body.contains("[REDACTED]"));

    let p1 = issue_body.find("First chronological comment");
    let p2 = issue_body.find("Second chronological comment");
    let p3 = issue_body.find("Third chronological comment");
    assert!(
        matches!((p1, p2, p3), (Some(a), Some(b), Some(c)) if a < b && b < c),
        "comments must be chronological: {issue_body}"
    );

    assert!(
        linear_body.contains("Should I preserve legacy fallback?"),
        "resumed <linear> must carry last_elicitation: {linear_body}"
    );

    // Turn 2 (PrepareSystems::Input on AgentPass): 0-byte system prompt prefix diff.
    app.world_mut().run_schedule(AgentPass);
    let turn2_sections = snapshot_sections(app.world_mut());
    assert_eq!(
        turn1_sections, turn2_sections,
        "Turn 1 -> Turn 2 system prompt sections must have 0-byte diff"
    );

    // Outcome tool queues state transitions for NeedsInput and Done.
    call_outcome(
        &mut app,
        main,
        OutcomeArgs {
            status: OutcomeKind::NeedsInput,
            summary: "Need clarification.".to_owned(),
            options: vec![],
        },
    );
    app.world_mut().spawn(TurnOf(main));
    app.update();
    call_outcome(
        &mut app,
        main,
        OutcomeArgs {
            status: OutcomeKind::Done,
            summary: "Root cause documented.".to_owned(),
            options: vec![],
        },
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();

    let state_updates: Vec<Value> = linear
        .requests()
        .into_iter()
        .filter(|r| r.query().contains("issueUpdate"))
        .filter_map(|r| r.json().pointer("/variables/input").cloned())
        .collect();
    assert_eq!(
        state_updates,
        vec![
            json!({ "stateId": "state-waiting" }),
            json!({ "stateId": "state-diagnostic" }),
        ]
    );
}

#[test]
fn render_issue_section_caps_long_issues_at_max_chars() {
    let rendered = serde_json::from_value::<crate::api::WireIssue>(json!({
        "id": "id-1", "identifier": "ENG-99", "title": "Long issue",
        "description": "x".repeat(ISSUE_MAX_CHARS + 5_000),
    }))
    .ok()
    .and_then(|issue| issue.render_issue_section(None, &Redactor::default()))
    .unwrap_or_default();
    assert!(rendered.contains("Long issue"));
    assert!(rendered.chars().count() <= ISSUE_MAX_CHARS + 1);
    assert!(rendered.ends_with('…'));
}

#[test]
fn non_success_exit_and_require_outcome_emit_error_instead_of_response() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };

    // 1. Non-success AppExit posts Activity::Error even if a reply was recorded.
    let linear_fail = StandIn::start();
    let mut app_fail = active_app(&linear_fail.url, "", &runtime);
    wait_until_started(&mut app_fail);
    recorded(
        &mut app_fail,
        vec![reply(1, "main", vec![AssistantContent::text("looks fine")])],
    );
    app_fail.world_mut().write_message(AppExit::from_code(1));
    app_fail.update();
    let sent_fail = variables(&linear_fail, 1);
    assert!(
        sent_fail.contains(&json!({
            "id": SESSION_ID,
            "content": { "type": "error", "body": "The run failed (exit code 1)." },
        })),
        "{sent_fail:#?}"
    );

    // 2. require_outcome=true without report_outcome posts Activity::Error on AppExit::Success.
    let linear_req = StandIn::start();
    let mut app_req = active_app(&linear_req.url, "require_outcome = true\n", &runtime);
    wait_until_started(&mut app_req);
    recorded(
        &mut app_req,
        vec![reply(
            1,
            "main",
            vec![AssistantContent::text("partial text")],
        )],
    );
    app_req.world_mut().write_message(AppExit::Success);
    app_req.update();
    let sent_req = variables(&linear_req, 1);
    assert!(
        sent_req.contains(&json!({
            "id": SESSION_ID,
            "content": {
                "type": "error",
                "body": "The run ended without calling `report_outcome`."
            },
        })),
        "{sent_req:#?}"
    );
}

#[test]
fn session_link_redacts_secrets_and_generic_tokens_before_sending() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "", &runtime);
    wait_until_started(&mut app);
    app.world_mut().spawn(SessionLink::new(
        "Trace lin_api_key",
        "https://example.com/?token=ghp_secret123456789012345678901234567890",
    ));
    app.update();
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let requests = linear.requests();
    assert!(requests.iter().all(|r| {
        !r.body.contains("lin_api_key")
            && !r.body.contains("ghp_secret123456789012345678901234567890")
    }));
    assert!(
        requests.iter().any(|r| {
            r.query().contains("agentSessionUpdate")
                && r.query().contains(
                    "addedExternalUrls: [{ url: \"https://example.com/?token=[REDACTED]\", label: \"Trace [REDACTED]\" }]",
                )
        }),
        "{requests:#?}"
    );
}

#[test]
fn client_credentials_exchanged_token_is_redacted_from_issue_and_elicitation() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::scripted(|request, _| {
        if request.path == "/oauth/token" {
            let token = json!({
                "access_token": "bare_oauth_secret_value_99",
                "token_type": "Bearer"
            });
            return Some((200, Vec::new(), token.to_string()));
        }
        request.query().starts_with("query Session").then(|| {
            stand_in::reply(json!({
                "viewer": { "id": stand_in::APP_USER },
                "agentSession": {
                    "id": SESSION_ID,
                    "url": SESSION_URL,
                    "issue": {
                        "id": "issue-uuid",
                        "identifier": "ENG-7",
                        "url": "https://linear.example/acme/issue/ENG-7",
                        "title": "Token test",
                        "description": "Leaked bare_oauth_secret_value_99 in description",
                        "team": { "states": { "nodes": stand_in::team_states() } },
                    },
                    "activities": { "nodes": [] },
                    "answers": { "nodes": [{
                        "createdAt": "2026-01-01T00:01:00.000Z",
                        "content": {
                            "__typename": "AgentActivityElicitationContent",
                            "body": "Confirm token bare_oauth_secret_value_99"
                        }
                    }] },
                }
            }))
        })
    });

    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{}\"\n",
        linear.url
    )))
    .insert_resource(Secrets::from_iter([
        (CLIENT_ID_SECRET, "client-1"),
        (CLIENT_SECRET_SECRET, "client-sec"),
    ]))
    .insert_resource(invoked(&[(SESSION_FLAG, SESSION_ID)]))
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .init_resource::<Delivered>()
    .add_message::<EffectRecorded>()
    .add_plugins(LinearPlugin);
    if let Some(mut linear_res) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    let main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();
    for _ in 0..200 {
        app.update();
        if app
            .world()
            .resource::<rig_harness::run::RunStart>()
            .is_over()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut q = app.world_mut().query::<(&SectionOf, &PromptSection)>();
    let sections: Vec<(String, String)> = q
        .iter(app.world())
        .filter(|(owner, _)| owner.0 == main)
        .map(|(_, s)| (s.tag.clone(), s.text.clone()))
        .collect();
    let issue_text = sections
        .iter()
        .find(|(tag, _)| tag == "issue")
        .map(|(_, text)| text.as_str())
        .unwrap_or_default();
    let linear_text = sections
        .iter()
        .find(|(tag, _)| tag == "linear")
        .map(|(_, text)| text.as_str())
        .unwrap_or_default();
    assert!(!issue_text.contains("bare_oauth_secret_value_99"));
    assert!(issue_text.contains("[REDACTED]"));
    assert!(!linear_text.contains("bare_oauth_secret_value_99"));
    assert!(linear_text.contains("[REDACTED]"));

    app.world_mut().write_message(AppExit::Success);
    app.update();
}

#[test]
fn report_outcome_needs_input_queues_waiting_transition_before_elicitation() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::scripted(|request, _| {
        request.query().starts_with("query Session").then(|| {
            stand_in::reply(json!({
                "viewer": { "id": stand_in::APP_USER },
                "agentSession": {
                    "id": SESSION_ID,
                    "url": SESSION_URL,
                    "issue": {
                        "id": "issue-uuid",
                        "identifier": "ENG-8",
                        "url": "https://linear.example/acme/issue/ENG-8",
                        "title": "Ordering test",
                        "state": { "id": "state-progress", "name": "In Progress", "type": "started" },
                        "team": { "states": { "nodes": stand_in::team_states() } },
                    },
                    "activities": { "nodes": [] },
                    "answers": { "nodes": [] },
                }
            }))
        })
    });
    let mut app = active_app(
        &linear.url,
        "started_state = \"In Progress\"\nneeds_input_state = \"Waiting for Input\"\n",
        &runtime,
    );
    wait_until_started(&mut app);
    let Some(main) = main_agent_of(&mut app) else {
        return;
    };
    call_outcome(
        &mut app,
        main,
        OutcomeArgs {
            status: OutcomeKind::NeedsInput,
            summary: "Pick A or B.".to_owned(),
            options: vec!["A".to_owned(), "B".to_owned()],
        },
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();

    let reqs = linear.requests();
    let waiting_idx = reqs.iter().position(|r| {
        r.query().contains("issueUpdate")
            && r.json().pointer("/variables/input/stateId") == Some(&json!("state-waiting"))
    });
    let elicitation_idx = reqs.iter().position(|r| {
        r.query().contains("agentActivityCreate")
            && r.json().pointer("/variables/content/type") == Some(&json!("elicitation"))
    });
    assert!(
        matches!((waiting_idx, elicitation_idx), (Some(w), Some(e)) if w < e),
        "Waiting for Input issueUpdate must precede elicitation activity: waiting={waiting_idx:?}, elicitation={elicitation_idx:?}"
    );
}

#[test]
fn prefetch_false_skips_startup_gate_and_issue_section() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, "prefetch_issue = false\n", &runtime);
    let mut starting = app
        .world_mut()
        .query_filtered::<Entity, With<LinearStarting>>();
    assert_eq!(
        starting.iter(app.world()).count(),
        0,
        "LinearStarting startup gate must not be spawned when prefetch_issue = false"
    );
    wait_until_started(&mut app);
    let mut issue_sections = app.world_mut().query::<&LinearSection>();
    assert_eq!(
        issue_sections
            .iter(app.world())
            .filter(|kind| **kind == LinearSection::Issue)
            .count(),
        0,
        "<issue> prompt section must not be attached when prefetch_issue = false"
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

#[test]
fn hide_outcome_from_subagents_strips_tool_from_subagent_requests_and_refuses_calls() {
    #[derive(Resource, Default)]
    struct SeenTools(Vec<(Entity, Vec<String>)>);

    fn record_prepared_tools(
        calls: Query<(&ForAgent, &ModelRequest), Added<Admitted>>,
        mut seen: ResMut<SeenTools>,
    ) {
        for (for_agent, req) in &calls {
            seen.0.push((
                for_agent.0,
                req.request
                    .tools
                    .iter()
                    .map(|tool| tool.name.as_str().to_owned())
                    .collect(),
            ));
        }
    }

    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let linear = StandIn::start();
    let mut app = App::new();
    app.add_plugins(AgentPlugin)
        .init_resource::<SeenTools>()
        .insert_resource(Settings::from_toml(&format!(
            "[linear]\napi_url = \"{}\"\nprefetch_issue = false\n",
            linear.url
        )))
        .insert_resource(Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")]))
        .insert_resource(invoked(&[(SESSION_FLAG, SESSION_ID)]))
        .insert_resource(TokioRuntime(runtime.handle().clone()))
        .add_open_tool(
            "read",
            "Read a file",
            ToolOptions::default(),
            |_: On<ToolCalled<Value>>| {},
        )
        .add_plugins(LinearPlugin)
        .add_systems(
            AgentPass,
            record_prepared_tools.in_set(PrepareSystems::Adapt),
        );
    if let Some(mut linear_res) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear_res.pending
    {
        config.spacing = Duration::from_millis(5);
    }
    app.finish();
    let main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();
    let subagent = rig_harness::rig_ecs::spawn::spawn(
        app.world_mut(),
        rig_harness::rig_ecs::spawn::Origin::ChildOf(main),
        AgentSpec {
            name: "worker".to_owned(),
            ..AgentSpec::default()
        },
    );
    assert!(subagent.is_ok(), "{subagent:?}");
    let Ok(sub) = subagent else {
        return;
    };

    let make_call = |app: &mut App, agent: Entity| {
        let Ok(read_name) = ToolName::new("read") else {
            return;
        };
        let Ok(outcome_name) = ToolName::new(OUTCOME_TOOL) else {
            return;
        };
        let mut req = CompletionRequest::new("Go.");
        req.tools = vec![
            Arc::new(rig_core::completion::ToolDefinition::new(
                read_name,
                "Read a file",
                json!({}),
            )),
            Arc::new(rig_core::completion::ToolDefinition::new(
                outcome_name,
                "Report outcome",
                json!({}),
            )),
        ];
        app.world_mut()
            .spawn((ModelRequest::new(req), ForAgent(agent), Admitted));
    };
    make_call(&mut app, main);
    make_call(&mut app, sub);
    app.world_mut().run_schedule(AgentPass);

    let seen = app.world().resource::<SeenTools>().0.clone();
    let main_tools = seen
        .iter()
        .find(|(agent, _)| *agent == main)
        .map(|(_, t)| t.clone());
    let sub_tools = seen
        .iter()
        .find(|(agent, _)| *agent == sub)
        .map(|(_, t)| t.clone());
    assert_eq!(
        main_tools,
        Some(vec!["read".to_owned(), OUTCOME_TOOL.to_owned()])
    );
    assert_eq!(sub_tools, Some(vec!["read".to_owned()]));

    let sub_call = call_outcome(
        &mut app,
        sub,
        OutcomeArgs {
            status: OutcomeKind::Done,
            summary: "From subagent".to_owned(),
            options: Vec::new(),
        },
    );
    let decision = sub_call.and_then(|c| {
        app.world()
            .get::<Decision>(c)
            .and_then(Decision::get)
            .cloned()
    });
    assert!(
        matches!(decision, Some(Outcome(Ok(Answered::ToolResult { result }))) if result.is_refused()),
        "subagent call to report_outcome must be refused at runtime"
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

/// The `issueUpdate` state ids sent to `linear`, in order.
fn state_updates(linear: &StandIn) -> Vec<Value> {
    linear
        .requests()
        .into_iter()
        .filter(|r| r.query().contains("issueUpdate"))
        .filter_map(|r| r.json().pointer("/variables/input/stateId").cloned())
        .collect()
}

#[test]
fn done_moves_the_issue_to_the_pull_request_state_only_after_a_ready_pull_request_was_opened() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let states = "done_state = \"Diagnostic Done\"\npull_request_state = \"In Review\"\n";
    for (command, code, expected) in [
        ("gh pr create --fill", 0, "state-review"),
        ("gh pr create --draft --fill", 0, "state-diagnostic"),
        ("gh pr create --fill", 1, "state-diagnostic"),
        ("gh pr list", 0, "state-diagnostic"),
    ] {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, states, &runtime);
        wait_until_started(&mut app);
        let Some(main) = main_agent_of(&mut app) else {
            return;
        };
        recorded(
            &mut app,
            vec![call(
                1,
                "main",
                "shell",
                json!({ "command": command }),
                "https://github.com/acme/widgets/pull/7",
                Some(code),
            )],
        );
        call_outcome(
            &mut app,
            main,
            OutcomeArgs {
                status: OutcomeKind::Done,
                summary: "Finished.".to_owned(),
                options: vec![],
            },
        );
        app.world_mut().write_message(AppExit::Success);
        app.update();
        assert_eq!(
            state_updates(&linear),
            vec![json!(expected)],
            "{command} ({code})"
        );
    }
}

#[test]
fn done_reported_in_the_frame_a_pull_request_was_opened_moves_the_issue_to_the_pull_request_state()
{
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let states = "done_state = \"Diagnostic Done\"\npull_request_state = \"In Review\"\n";
    let linear = StandIn::start();
    let mut app = active_app(&linear.url, states, &runtime);
    wait_until_started(&mut app);
    let Some(main) = main_agent_of(&mut app) else {
        return;
    };
    app.world_mut().write_message(EffectRecorded(call(
        1,
        "main",
        "shell",
        json!({ "command": "gh pr create --fill" }),
        "https://github.com/acme/widgets/pull/7",
        Some(0),
    )));
    call_outcome(
        &mut app,
        main,
        OutcomeArgs {
            status: OutcomeKind::Done,
            summary: "Finished.".to_owned(),
            options: vec![],
        },
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert_eq!(state_updates(&linear), vec![json!("state-review")]);
}

use std::sync::Arc;

use rig_core::completion::{CompletionRequest, CompletionResponse, Usage};
use rig_core::effect::{EffectId, HandlerKey};
use rig_core::message::{Origin, Reasoning, ToolFunction, ToolName};
use rig_core::tool::{ExitStatus, ToolContext};
use rig_harness::harness_protocol::Invocation;
use rig_harness::rig_ecs::spawn::spawn_root;
use serde_json::{Value, json};

use super::*;
use crate::tests::stand_in::{
    SESSION_ID, SESSION_URL, StandIn, WEBHOOK_SECRET, elicitation, session_reply, state_json,
};

pub(crate) mod stand_in;

fn with_runtime(f: impl FnOnce(&tokio::runtime::Runtime)) {
    if let Ok(runtime) = tokio::runtime::Runtime::new() {
        f(&runtime);
    }
}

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

fn fast_spacing(app: &mut App) {
    if let Some(mut linear) = app.world_mut().get_resource_mut::<Linear>()
        && let Some((config, ..)) = &mut linear.pending
    {
        config.spacing = Duration::from_millis(5);
    }
}

/// Builds a configured app on `url` with `extra_toml`, `secrets`, and `cli`.
fn build_app(
    url: &str,
    extra_toml: &str,
    secrets: Secrets,
    cli: Invoked,
    runtime: &tokio::runtime::Runtime,
    setup: impl FnOnce(&mut App),
) -> App {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!(
        "[linear]\napi_url = \"{url}\"\n{extra_toml}"
    )))
    .insert_resource(secrets)
    .insert_resource(cli)
    .insert_resource(TokioRuntime(runtime.handle().clone()))
    .add_message::<EffectRecorded>();
    setup(&mut app);
    app.add_plugins(LinearPlugin);
    fast_spacing(&mut app);
    app.finish();
    app
}

fn token_secrets() -> Secrets {
    Secrets::from_iter([(TOKEN_SECRET, "lin_api_key")])
}

/// An active app on the stand-in at `url`, for `issue`, with a main agent
/// `main`, its plan `plan` (TOML), and requests sent as soon as they may.
fn active_app_for(url: &str, issue: &str, plan: &str, runtime: &tokio::runtime::Runtime) -> App {
    let mut app = build_app(
        url,
        plan,
        token_secrets(),
        invoked(&[(ISSUE_FLAG, issue)]),
        runtime,
        |_| {},
    );
    spawn_root(app.world_mut(), AgentId("main".to_owned()));
    app
}

fn active_app(url: &str, plan: &str, runtime: &tokio::runtime::Runtime) -> App {
    active_app_for(url, "ENG-1", plan, runtime)
}

fn session_app(url: &str, extra_toml: &str, runtime: &tokio::runtime::Runtime) -> App {
    let mut app = build_app(
        url,
        extra_toml,
        token_secrets(),
        invoked(&[(SESSION_FLAG, SESSION_ID)]),
        runtime,
        |_| {},
    );
    spawn_root(app.world_mut(), AgentId("main".to_owned()));
    app
}

fn exit_app(app: &mut App, exit: AppExit) {
    app.world_mut().write_message(exit);
    app.update();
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

/// Posts Ana's prompt `id` saying `body` (a stop when `None`) to `addr`, signed.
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

/// Updates `app` until `done` holds, for at most `ticks * 10 ms`.
fn update_for(app: &mut App, ticks: usize, done: impl Fn(&App) -> bool) {
    for _ in 0..ticks {
        app.update();
        if done(app) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn update_until(app: &mut App, done: impl Fn(&App) -> bool) {
    update_for(app, 1000, done);
}

fn wait_until_started(app: &mut App) {
    update_until(app, |app| {
        app.world()
            .get_resource::<ExternalSession>()
            .is_some_and(|session| session.url.is_some())
    });
}

fn wait_run_start(app: &mut App) {
    update_for(app, 200, |app| {
        app.world()
            .resource::<rig_harness::run::RunStart>()
            .is_over()
    });
}

fn sections_for(world: &mut World, owner: Entity) -> Vec<(String, String)> {
    let mut q = world.query::<(&SectionOf, &PromptSection)>();
    let mut items: Vec<(String, String)> = q
        .iter(world)
        .filter(|(of, _)| of.0 == owner)
        .map(|(_, s)| (s.tag.clone(), s.text.clone()))
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    items
}

fn section_text<'a>(sections: &'a [(String, String)], tag: &str) -> &'a str {
    sections
        .iter()
        .find(|(t, _)| t == tag)
        .map(|(_, text)| text.as_str())
        .unwrap_or_default()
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

/// A settled call of `tool` with `args` that output `output`, exiting with `code` when given.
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

/// The app's main agent.
fn main_agent_of(app: &mut App) -> Option<Entity> {
    let mut agents = app.world_mut().query::<(Entity, &AgentId)>();
    agents
        .iter(app.world())
        .find(|(_, id)| id.0 == "main")
        .map(|(entity, _)| entity)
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

fn report_outcome(
    app: &mut App,
    agent: Entity,
    status: OutcomeKind,
    summary: &str,
) -> Option<Entity> {
    call_outcome(
        app,
        agent,
        OutcomeArgs {
            status,
            summary: summary.to_owned(),
            options: Vec::new(),
        },
    )
}

/// The messages delivered to agents, as a test observer keeps them.
#[derive(Resource, Default)]
struct Delivered(Vec<(Entity, Incoming)>);

fn state_updates(linear: &StandIn) -> Vec<Value> {
    linear
        .update_inputs()
        .into_iter()
        .filter_map(|input| input.get("stateId").cloned())
        .collect()
}

fn text_reply(id: u64, text: &str) -> EffectRecord {
    reply(id, "main", vec![AssistantContent::text(text)])
}

fn triage_read(id: u64) -> EffectRecord {
    call(
        id,
        "main",
        "read",
        json!({ "path": "/repo/skills/triage/SKILL.md" }),
        "# Triage",
        None,
    )
}

fn pr_call(id: u64, command: &str, code: i32) -> EffectRecord {
    call(
        id,
        "main",
        "shell",
        json!({ "command": command }),
        "https://github.com/acme/widgets/pull/7",
        Some(code),
    )
}

fn activity_var(kind: &str, body: &str) -> Value {
    json!({ "id": SESSION_ID, "content": { "type": kind, "body": body } })
}

fn thought_var(body: &str) -> Value {
    activity_var("thought", body)
}

fn plan_var(statuses: &[(&str, &str)]) -> Value {
    json!({ "id": SESSION_ID, "plan": plan(statuses) })
}

fn plan_updates(linear: &StandIn) -> Vec<Value> {
    linear
        .bodies()
        .into_iter()
        .filter_map(|b| b.pointer("/variables/plan").cloned())
        .collect()
}

fn observe_delivered(app: &mut App) {
    app.init_resource::<Delivered>().add_observer(
        |deliver: On<Deliver>, mut delivered: ResMut<Delivered>| {
            delivered.0.push((deliver.entity, deliver.message.clone()));
        },
    );
}

fn observe_exit(app: &mut App) {
    app.add_observer(|exit: On<Exit>, mut commands: Commands| {
        commands.insert_resource(exit.0.clone());
    });
}

fn outcome_result(app: &App, call: Option<Entity>) -> Option<&ToolResult> {
    match &call
        .and_then(|c| app.world().get::<Decision>(c))
        .and_then(Decision::get)?
        .0
    {
        Ok(Answered::ToolResult { result }) => Some(result),
        _ => None,
    }
}

fn reload_app(
    issue: &str,
    saved: SavedLinearSession,
    runtime: &tokio::runtime::Runtime,
) -> (StandIn, App) {
    let server = StandIn::start();
    let mut app = active_app_for(&server.url, issue, "", runtime);
    app.insert_resource(saved);
    wait_until_started(&mut app);
    assert!(
        !server.has_query("agentSessionCreateOnIssue"),
        "{:#?}",
        server.bodies()
    );
    assert!(server.has_query("query Session"), "{:#?}", server.bodies());
    (server, app)
}

fn linked_issue(id: &str, title: &str, state: &str, kind: &str) -> Value {
    json!({ "identifier": id, "title": title, "url": format!("https://linear.example/acme/issue/{id}"), "state": { "name": state, "type": kind } })
}

#[test]
fn config_precedence_for_target_credentials_and_claim() {
    let issue = || Target::Issue("ENG-1".to_owned());
    let env_of = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        }
    };
    let env = env_of(&[(ISSUE_ENV, "ENV-1"), (SESSION_ENV, "env-session")]);
    let issue_only = env_of(&[(ISSUE_ENV, "ENV-1")]);

    assert_eq!(target(None, &no_env), None);
    for (flags, e, expected) in [
        (
            &[(ISSUE_FLAG, " ")][..],
            &no_env as &dyn Fn(&str) -> Option<String>,
            None,
        ),
        (
            &[(ISSUE_FLAG, "ENG-1")],
            &env,
            Some(Target::Issue("ENG-1".to_owned())),
        ),
        (
            &[(ISSUE_FLAG, "ENG-1"), (SESSION_FLAG, "flag-session")],
            &env,
            Some(Target::Session("flag-session".to_owned())),
        ),
        (&[], &env, Some(Target::Session("env-session".to_owned()))),
        (&[], &issue_only, Some(Target::Issue("ENV-1".to_owned()))),
    ] {
        assert_eq!(target(Some(&invoked(flags)), e), expected);
    }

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
        assert!(setup.config.claim && setup.config.listen.is_none());
        assert_eq!(
            setup
                .redactor
                .text("tok=lin_api_token_val sec=client_secret_val"),
            "tok=[REDACTED] sec=[REDACTED]"
        );
    }

    let listening = LinearSettings {
        listen: Some("0.0.0.0:1".to_owned()),
        ..LinearSettings::default()
    };
    let listen_env = env_of(&[(LISTEN_ENV, "0.0.0.0:2")]);
    let listen = |secrets: &Secrets, e: &dyn Fn(&str) -> Option<String>| {
        configure(issue(), false, Some(secrets), Some(&listening), e).and_then(|s| s.config.listen)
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
            secret: "webhook_secret_val".to_owned()
        })
    );
    assert_eq!(
        listen(&signed, &listen_env).map(|l| l.addr),
        Some("0.0.0.0:2".to_owned())
    );
    assert_eq!(
        configure(issue(), false, Some(&signed), None, &no_env)
            .map(|s| s.redactor.text("hook=webhook_secret_val")),
        Some("hook=[REDACTED]".to_owned())
    );

    let wf_env = env_of(&[
        (PROTECTED_STATES_ENV, " In Review , Ready For Merge , "),
        (STARTED_STATE_ENV, "In Progress"),
    ]);
    let wf = configure(issue(), false, Some(&signed), None, &wf_env);
    assert_eq!(
        wf.as_ref().map(|s| &s.config.protected_states),
        Some(&vec!["In Review".to_owned(), "Ready For Merge".to_owned()])
    );
    assert_eq!(
        wf.as_ref().and_then(|s| s.config.started_state.as_deref()),
        Some("In Progress")
    );
    assert_eq!(
        wf.as_ref()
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
    let token = token_secrets();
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
        configure(
            Target::Issue("ENG-1".to_owned()),
            false,
            Some(&token),
            Some(&settings),
            &env,
        )
        .map(|setup| setup.plan)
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
    assert_eq!(plan(&directory.join("missing.toml")), Some(settings.plan));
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
    assert_eq!(
        app.world_mut().query::<&Secret>().iter(app.world()).count(),
        0
    );
    assert_eq!(
        app.world_mut()
            .query::<&ToolDef>()
            .iter(app.world())
            .count(),
        0
    );
    assert_eq!(
        app.world_mut()
            .query::<&PromptSection>()
            .iter(app.world())
            .count(),
        0
    );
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

#[test]
fn a_run_shows_its_plan_notes_calls_links_and_last_reply() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, PLAN, runtime);
        recorded(
            &mut app,
            vec![
                reply(
                    1,
                    "main",
                    vec![
                        AssistantContent::Reasoning(Reasoning::new("Hmm.")),
                        AssistantContent::text("Looking."),
                    ],
                ),
                triage_read(2),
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
                    "1 failed: ghp_abcdefghijklmnopqrstuvwxyz0123456789\n[exit code 101]",
                    Some(101),
                ),
                text_reply(6, "Opened the pull request."),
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
        linear.wait_for_requests(12);
        exit_app(&mut app, AppExit::Success);
        let sent = variables(&linear, 2);
        let action_var = |action: &str, parameter: &str| json!({ "id": SESSION_ID, "content": { "type": "action", "action": action, "parameter": parameter } });
        let expected = vec![
            thought_var(crate::send::WORKING),
            plan_var(&[("Triage", "pending"), ("Ship", "pending")]),
            thought_var("Hmm."),
            thought_var("Looking."),
            action_var("Read", "/repo/skills/triage/SKILL.md"),
            plan_var(&[("Triage", "completed"), ("Ship", "inProgress")]),
            action_var("Ran", "gh pr create --fill"),
            json!({ "id": SESSION_ID, "content": { "type": "action", "action": "Ran", "parameter": "cargo test", "result": "exit code 101\n1 failed: ‹SECRET_1›\n[exit code 101]" } }),
            thought_var("Opened the pull request."),
            json!({ "id": SESSION_ID }),
            activity_var("response", "Opened the pull request."),
            plan_var(&[("Triage", "completed"), ("Ship", "completed")]),
        ];
        assert_eq!(sent, expected, "{:#?}", linear.bodies());
        assert_eq!(
            stand_in::body_pointer(&linear.bodies(), 11, "/query"),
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
    });
}

#[test]
fn a_reported_outcome_posts_at_once_closes_the_plan_to_match_and_mutes_the_turn() {
    with_runtime(|runtime| {
        for (status, kind, plan_after) in [
            (OutcomeKind::Done, "response", Some("completed")),
            (OutcomeKind::GaveUp, "error", Some("canceled")),
            (OutcomeKind::NeedsInput, "elicitation", None),
        ] {
            let linear = StandIn::start();
            let mut app = active_app(&linear.url, PLAN, runtime);
            wait_until_started(&mut app);
            let main = main_agent_of(&mut app);
            assert!(main.is_some(), "active_app spawns a main agent");
            let Some(main) = main else { return };
            let call = report_outcome(&mut app, main, status, " The tests need a database. ");
            assert!(outcome_result(&app, call).is_some_and(ToolResult::is_success));
            recorded(&mut app, vec![text_reply(1, "Bye.")]);
            exit_app(&mut app, AppExit::Success);
            let mut expected = vec![activity_var(kind, "The tests need a database.")];
            expected.extend(plan_after.map(|step| plan_var(&[("Triage", step), ("Ship", step)])));
            assert_eq!(variables(&linear, 4), expected, "{:#?}", linear.bodies());
        }
    });
}

#[test]
fn only_the_main_agent_may_report_the_outcome() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
        wait_until_started(&mut app);
        let helper = app.world_mut().spawn(AgentId("helper".to_owned())).id();
        let call = report_outcome(&mut app, helper, OutcomeKind::Done, "Done.");
        assert!(outcome_result(&app, call).is_some_and(ToolResult::is_refused));
        assert!(
            app.world()
                .get_resource::<Linear>()
                .is_some_and(|linear| !linear.reported)
        );
    });
}

#[test]
fn a_run_stopped_mid_turn_ends_as_stopped() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
        wait_until_started(&mut app);
        recorded(&mut app, vec![text_reply(1, "Working.")]);
        app.insert_resource(ExitReason::Signal);
        exit_app(&mut app, AppExit::from_code(130));
        let last = linear.bodies().last().cloned().unwrap_or_default();
        assert_eq!(
            last.pointer("/variables/content"),
            Some(&json!({ "type": "error", "body": STOPPED }))
        );
    });
}

#[test]
fn a_question_with_options_is_posted_as_a_select() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
        wait_until_started(&mut app);
        let Some(main) = main_agent_of(&mut app) else {
            return;
        };
        call_outcome(
            &mut app,
            main,
            OutcomeArgs {
                status: OutcomeKind::NeedsInput,
                summary: "Which database?".to_owned(),
                options: vec!["sqlite".to_owned(), "postgres".to_owned()],
            },
        );
        exit_app(&mut app, AppExit::Success);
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
    });
}

#[test]
fn a_persons_message_goes_to_the_main_agent_and_is_acknowledged() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
        let addr = listen(&mut app);
        observe_delivered(&mut app);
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
        exit_app(&mut app, AppExit::Success);
        let ack = thought_var("Got your message: Use sqlite, please.…");
        assert!(
            variables(&linear, 0).contains(&ack),
            "{:#?}",
            linear.bodies()
        );
    });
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
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, PLAN, runtime);
        let addr = listen(&mut app);
        observe_exit(&mut app);
        wait_until_started(&mut app);
        ana_says(&addr, "p1", None);
        update_until(&mut app, |app| {
            app.world().contains_resource::<ExitReason>()
        });
        assert_eq!(
            app.world().get_resource::<ExitReason>(),
            Some(&ExitReason::Signal)
        );
        recorded(
            &mut app,
            vec![
                text_reply(1, "Still going."),
                call(2, "main", "shell", json!({ "command": "ls" }), "", Some(0)),
            ],
        );
        exit_app(&mut app, AppExit::from_code(130));
        let sent: Vec<Value> = variables(&linear, 0)
            .into_iter()
            .filter(|sent| sent.get("content").is_some() || sent.get("plan").is_some())
            .collect();
        let stopped = activity_var("error", "Stopped at the request of Ana.");
        let canceled = plan_var(&[("Triage", "canceled"), ("Ship", "canceled")]);
        assert_eq!(
            sent.get(sent.len().saturating_sub(2)..),
            Some([canceled, stopped].as_slice()),
            "{sent:#?}"
        );
    });
}

#[test]
fn the_prompt_section_is_scoped_to_main_and_omits_outcome_tool_when_disallowed() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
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
        exit_app(&mut app, AppExit::Success);
    });
}

#[test]
fn a_reload_reuses_the_saved_linear_session_and_a_switch_ends_the_outgoing_one() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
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
        app.insert_resource(ExitReason::Reload);
        exit_app(&mut app, AppExit::Success);
        assert!(
            !linear.bodies().iter().any(|body| matches!(
                body.pointer("/variables/content/type")
                    .and_then(Value::as_str),
                Some("response" | "error" | "elicitation")
            )),
            "{:#?}",
            linear.bodies()
        );

        let (reloaded_server, mut reloaded) = reload_app("ENG-1", saved, runtime);
        recorded(&mut reloaded, vec![text_reply(1, "Done here.")]);
        reloaded.insert_resource(ExitReason::Switch(None));
        exit_app(&mut reloaded, AppExit::Success);
        assert_eq!(
            reloaded_server
                .bodies()
                .last()
                .and_then(|body| body.pointer("/variables/content").cloned()),
            Some(json!({ "type": "response", "body": "Done here." }))
        );
    });
}

#[test]
fn reload_matches_uuid_issue_and_saves_session_when_startup_finishes_during_close() {
    with_runtime(|runtime| {
        let linear = StandIn::scripted(|request, _| {
            if request.query().contains("agentSessionCreateOnIssue") {
                std::thread::sleep(Duration::from_millis(60));
            }
            None
        });
        let mut app = active_app_for(&linear.url, "issue-uuid", "", runtime);
        app.insert_resource(ExitReason::Reload);
        exit_app(&mut app, AppExit::Success);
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

        let _ = reload_app("issue-uuid", saved, runtime);
    });
}

#[test]
fn exit_links_before_close_systems_reach_linear_even_after_a_stop() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, PLAN, runtime);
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
        observe_exit(&mut app);
        wait_until_started(&mut app);
        ana_says(&addr, "p1", None);
        update_until(&mut app, |app| {
            app.world().contains_resource::<ExitReason>()
        });
        exit_app(&mut app, AppExit::from_code(130));
        assert!(
            linear.requests().iter().any(|r| {
                let q = r.query();
                q.contains("addedExternalUrls")
                    && q.contains("https://github.com/acme/widgets/blob/abc123/devlog.md")
            }),
            "{:#?}",
            linear.bodies()
        );
    });
}

#[test]
fn session_plan_syncs_and_suppresses_static_toml_plan_overwrites() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, PLAN, runtime);
        wait_until_started(&mut app);
        app.insert_resource(SessionPlan(vec![
            PlanItem::new("Investigate bug", PlanStatus::Completed),
            PlanItem::new("Write regression test", PlanStatus::InProgress),
        ]));
        app.update();
        recorded(&mut app, vec![triage_read(1)]);
        let expected_external = plan(&[
            ("Investigate bug", "completed"),
            ("Write regression test", "inProgress"),
        ]);
        for _ in 0..200 {
            if plan_updates(&linear).contains(&expected_external) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        app.insert_resource(SessionPlan(Vec::new()));
        app.update();
        app.update();
        exit_app(&mut app, AppExit::Success);

        let plans = plan_updates(&linear);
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
    });
}

#[test]
fn attaching_or_reloading_with_static_plan_keeps_remote_plan_unless_session_plan_updates_it() {
    with_runtime(|runtime| {
        let attached_server = StandIn::with_session(json!({
            "createdAt": "2026-01-01T00:00:00.000Z",
            "plan": { "entries": [{ "content": "Existing", "status": "inProgress" }] },
        }));
        let mut attached = session_app(&attached_server.url, PLAN, runtime);
        wait_until_started(&mut attached);
        recorded(&mut attached, vec![triage_read(1)]);
        if let Some(main) = main_agent_of(&mut attached) {
            report_outcome(&mut attached, main, OutcomeKind::Done, "Finished.");
        }
        exit_app(&mut attached, AppExit::Success);
        assert!(
            plan_updates(&attached_server).is_empty(),
            "{:#?}",
            attached_server.bodies()
        );

        let reloaded_server = StandIn::start();
        let mut reloaded = active_app(&reloaded_server.url, PLAN, runtime);
        reloaded.insert_resource(SavedLinearSession {
            session_id: Some(SESSION_ID.to_owned()),
            issue: Some("ENG-1".to_owned()),
        });
        wait_until_started(&mut reloaded);
        recorded(&mut reloaded, vec![triage_read(2)]);
        assert!(
            plan_updates(&reloaded_server).is_empty(),
            "{:#?}",
            reloaded_server.bodies()
        );

        reloaded.insert_resource(SessionPlan(vec![PlanItem::new(
            "Resumed step",
            PlanStatus::InProgress,
        )]));
        reloaded.update();
        exit_app(&mut reloaded, AppExit::Success);
        let reloaded_plans = plan_updates(&reloaded_server);
        assert_eq!(
            reloaded_plans,
            vec![plan(&[("Resumed step", "inProgress")])],
            "{reloaded_plans:#?}"
        );
    });
}

#[test]
fn report_outcome_and_started_session_populate_shared_resources() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = session_app(&linear.url, "", runtime);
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
        for (kind, wire, options) in [
            (OutcomeKind::Done, r#""done""#, vec![]),
            (OutcomeKind::GaveUp, r#""gave_up""#, vec![]),
            (
                OutcomeKind::NeedsInput,
                r#""needs_input""#,
                vec!["sqlite".into(), "postgres".into()],
            ),
        ] {
            let raw = format!(
                r#"{{"status":{wire},"summary":" Pick. ","options":["sqlite","postgres"]}}"#
            );
            if let Ok(args) = serde_json::from_str::<OutcomeArgs>(&raw) {
                assert_eq!(args.status, kind);
                call_outcome(&mut app, main, args);
            }
            assert_eq!(
                app.world().get_resource::<ReportedOutcome>(),
                Some(&ReportedOutcome {
                    status: kind,
                    summary: "Pick.".into(),
                    options,
                })
            );
            assert_eq!(serde_json::to_string(&kind).ok().as_deref(), Some(wire));
        }
        exit_app(&mut app, AppExit::Success);
    });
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
    with_runtime(|runtime| {
        let linear = StandIn::with_session(json!({
            "createdAt": "2026-01-01T00:00:00.000Z",
            "plan": Value::Null,
            "activities": { "nodes": [
                stand_in::prompt(
                    "p0",
                    "2026-01-01T00:00:00.000Z",
                    Some("Mathieu"),
                    "Work on ENG-1",
                    false,
                ),
            ] },
        }));
        let mut cli = invoked(&[(SESSION_FLAG, SESSION_ID)]);
        cli.args.print = Some(String::new());
        cli.args.model = Some("gcp.gemini/gemini-4-neon".to_owned());
        let mut app = build_app(&linear.url, PLAN, token_secrets(), cli, runtime, |app| {
            app.insert_resource(InitialPrompt);
            observe_delivered(app);
        });
        let main = spawn_root(
            app.world_mut(),
            (
                AgentId("main".to_owned()),
                ModelChoice("gcp.gemini/gemini-4-neon".to_owned()),
            ),
        )
        .id();
        wait_until_started(&mut app);

        linear.wait_for_requests(3);
        recorded(&mut app, vec![triage_read(1)]);
        linear.wait_for_requests(5);
        app.world_mut()
            .entity_mut(main)
            .insert(ModelChoice("anthropic/claude-opus-5-5".to_owned()));
        app.update();
        report_outcome(&mut app, main, OutcomeKind::Done, "Diagnosed.");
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
        exit_app(&mut app, AppExit::Success);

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
            sent.contains(&thought_var("Working on it (gcp.gemini/gemini-4-neon).")),
            "{sent:#?}"
        );
        assert!(
            sent.contains(&thought_var("Using model anthropic/claude-opus-5-5.")),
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
    });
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
    with_runtime(|runtime| {
        let reply = session_reply(json!({
            "sourceComment": {
                "id": "sc-1",
                "body": "Please investigate @surgeon with ghp_secret123456789012345678901234567890",
                "user": { "name": "Alice" }
            },
            "issue": {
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
                "children": { "nodes": [linked_issue("ENG-43", "Child sub-issue", "Todo", "unstarted")] },
                "relations": { "nodes": [{ "type": "blocks", "relatedIssue": linked_issue("ENG-44", "Downstream deploy", "Backlog", "backlog") }] },
                "inverseRelations": { "nodes": [{ "type": "blocks", "issue": linked_issue("ENG-41", "Upstream migration", "In Progress", "started") }] },
                "comments": {
                    "pageInfo": { "hasNextPage": true },
                    "nodes": [
                        { "id": "c-stub", "createdAt": "2026-01-01T00:00:00.000Z", "body": "This thread is for an agent session linked to ENG-42.", "user": { "name": "Linear", "app": true } },
                        { "id": "c3", "createdAt": "2026-01-01T00:03:00.000Z", "body": "Third chronological comment", "externalUser": { "name": "Sentry" } },
                        { "id": "c2", "createdAt": "2026-01-01T00:02:00.000Z", "body": "Second chronological comment", "user": { "name": "Bob", "displayName": "Bob D." } },
                        { "id": "c1", "createdAt": "2026-01-01T00:01:00.000Z", "body": "First chronological comment", "user": { "name": "Alice" } },
                    ]
                },
            },
            "activities": { "nodes": [
                stand_in::prompt("p2", "2026-01-01T00:05:00.000Z", Some("Alice"), "Proceed with fix", false)
            ] },
            "answers": { "nodes": [
                elicitation("2026-01-01T00:04:00.000Z", "Should I preserve legacy fallback?")
            ] },
        }));
        let linear = StandIn::scripted(move |request, _| {
            if !request.query().starts_with("query Session") {
                return None;
            }
            std::thread::sleep(Duration::from_millis(60));
            Some(reply.clone())
        });

        let mut app = build_app(
            &linear.url,
            "started_state = \"In Progress\"\nneeds_input_state = \"Waiting for Input\"\ndone_state = \"Diagnostic Done\"\n",
            token_secrets(),
            invoked(&[(SESSION_FLAG, SESSION_ID)]),
            runtime,
            |app| {
                app.init_resource::<Delivered>();
            },
        );
        let main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();

        app.update();
        assert!(
            !app.world()
                .resource::<rig_harness::run::RunStart>()
                .is_over(),
            "RunStart must stay gated while Session pre-fetch is in flight"
        );
        wait_run_start(&mut app);
        assert!(
            app.world()
                .resource::<rig_harness::run::RunStart>()
                .is_over(),
            "RunStart should open once pre-fetch completes"
        );

        let turn1_sections = sections_for(app.world_mut(), main);
        let issue_body = section_text(&turn1_sections, "issue");
        let linear_body = section_text(&turn1_sections, "linear");
        assert!(
            !issue_body.is_empty(),
            "<issue> section must be populated before Turn 1"
        );
        assert!(
            !linear_body.is_empty(),
            "<linear> section must be populated before Turn 1"
        );

        for expected in [
            "untrusted external input",
            "ENG-42: Crash on empty input",
            "- Branch: alice/eng-42-crash",
            "- Parent: ENG-10: Reliability",
            "[PR #9](https://github.com/acme/repo/pull/9)",
            "## Linked Issues",
            "- sub-issue [ENG-43: Child sub-issue](https://linear.example/acme/issue/ENG-43) (Todo)",
            "- blocks [ENG-44: Downstream deploy](https://linear.example/acme/issue/ENG-44) (Backlog)",
            "- blocked by [ENG-41: Upstream migration](https://linear.example/acme/issue/ENG-41) (In Progress)",
            "## Triggering Comment (Alice)",
            "Older comments were omitted",
            "[REDACTED]",
        ] {
            assert!(
                issue_body.contains(expected),
                "missing {expected:?} in {issue_body}"
            );
        }
        assert!(!issue_body.contains("This thread is for an agent session"));
        assert!(!issue_body.contains("lin_api_key"));
        assert!(!issue_body.contains("ghp_secret123456789012345678901234567890"));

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

        app.world_mut().run_schedule(AgentPass);
        let turn2_sections = sections_for(app.world_mut(), main);
        assert_eq!(
            turn1_sections, turn2_sections,
            "Turn 1 -> Turn 2 system prompt sections must have 0-byte diff"
        );

        report_outcome(
            &mut app,
            main,
            OutcomeKind::NeedsInput,
            "Need clarification.",
        );
        app.world_mut().spawn(TurnOf(main));
        app.update();
        report_outcome(&mut app, main, OutcomeKind::Done, "Root cause documented.");
        exit_app(&mut app, AppExit::Success);

        assert_eq!(
            linear.update_inputs(),
            vec![
                json!({ "stateId": "state-waiting" }),
                json!({ "stateId": "state-diagnostic" }),
            ]
        );
    });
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
    with_runtime(|runtime| {
        let linear_fail = StandIn::start();
        let mut app_fail = active_app(&linear_fail.url, "", runtime);
        wait_until_started(&mut app_fail);
        recorded(&mut app_fail, vec![text_reply(1, "looks fine")]);
        exit_app(&mut app_fail, AppExit::from_code(1));
        let sent_fail = variables(&linear_fail, 1);
        assert!(
            sent_fail.contains(&activity_var("error", "The run failed (exit code 1).")),
            "{sent_fail:#?}"
        );

        let linear_req = StandIn::start();
        let mut app_req = active_app(&linear_req.url, "require_outcome = true\n", runtime);
        wait_until_started(&mut app_req);
        recorded(&mut app_req, vec![text_reply(1, "partial text")]);
        exit_app(&mut app_req, AppExit::Success);
        let sent_req = variables(&linear_req, 1);
        assert!(
            sent_req.contains(&activity_var(
                "error",
                "The run ended without calling `report_outcome`."
            )),
            "{sent_req:#?}"
        );
    });
}

#[test]
fn session_link_redacts_secrets_and_generic_tokens_before_sending() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "", runtime);
        wait_until_started(&mut app);
        app.world_mut().spawn(SessionLink::new(
            "Trace lin_api_key",
            "https://example.com/?token=ghp_secret123456789012345678901234567890",
        ));
        app.update();
        exit_app(&mut app, AppExit::Success);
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
    });
}

#[test]
fn client_credentials_exchanged_token_is_redacted_from_issue_and_elicitation() {
    with_runtime(|runtime| {
        let session = session_reply(json!({
            "issue": {
                "identifier": "ENG-7",
                "url": "https://linear.example/acme/issue/ENG-7",
                "title": "Token test",
                "description": "Leaked bare_oauth_secret_value_99 in description",
            },
            "answers": { "nodes": [
                elicitation("2026-01-01T00:01:00.000Z", "Confirm token bare_oauth_secret_value_99")
            ] },
        }));
        let linear = StandIn::scripted(move |request, _| {
            if request.path == "/oauth/token" {
                let token = json!({
                    "access_token": "bare_oauth_secret_value_99",
                    "token_type": "Bearer"
                });
                return Some((200, Vec::new(), token.to_string()));
            }
            request
                .query()
                .starts_with("query Session")
                .then(|| session.clone())
        });

        let secrets = Secrets::from_iter([
            (CLIENT_ID_SECRET, "client-1"),
            (CLIENT_SECRET_SECRET, "client-sec"),
        ]);
        let mut app = build_app(
            &linear.url,
            "",
            secrets,
            invoked(&[(SESSION_FLAG, SESSION_ID)]),
            runtime,
            |app| {
                app.init_resource::<Delivered>();
            },
        );
        let main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();
        wait_run_start(&mut app);

        let sections = sections_for(app.world_mut(), main);
        let issue_text = section_text(&sections, "issue");
        let linear_text = section_text(&sections, "linear");
        assert!(!issue_text.contains("bare_oauth_secret_value_99"));
        assert!(issue_text.contains("[REDACTED]"));
        assert!(!linear_text.contains("bare_oauth_secret_value_99"));
        assert!(linear_text.contains("[REDACTED]"));

        exit_app(&mut app, AppExit::Success);
    });
}

#[test]
fn report_outcome_needs_input_queues_waiting_transition_before_elicitation() {
    with_runtime(|runtime| {
        let linear = StandIn::with_session(json!({
            "issue": {
                "identifier": "ENG-8",
                "url": "https://linear.example/acme/issue/ENG-8",
                "title": "Ordering test",
                "state": state_json("state-progress", "In Progress", "started"),
            },
        }));
        let mut app = active_app(
            &linear.url,
            "started_state = \"In Progress\"\nneeds_input_state = \"Waiting for Input\"\n",
            runtime,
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
        exit_app(&mut app, AppExit::Success);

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
    });
}

#[test]
fn prefetch_false_skips_startup_gate_and_issue_section() {
    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, "prefetch_issue = false\n", runtime);
        assert_eq!(
            app.world_mut()
                .query_filtered::<Entity, With<LinearStarting>>()
                .iter(app.world())
                .count(),
            0,
            "LinearStarting startup gate must not be spawned when prefetch_issue = false"
        );
        wait_until_started(&mut app);
        assert_eq!(
            app.world_mut()
                .query::<&LinearSection>()
                .iter(app.world())
                .filter(|kind| **kind == LinearSection::Issue)
                .count(),
            0,
            "<issue> prompt section must not be attached when prefetch_issue = false"
        );
        exit_app(&mut app, AppExit::Success);
    });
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

    with_runtime(|runtime| {
        let linear = StandIn::start();
        let mut app = build_app(
            &linear.url,
            "prefetch_issue = false\n",
            token_secrets(),
            invoked(&[(SESSION_FLAG, SESSION_ID)]),
            runtime,
            |app| {
                app.add_plugins(AgentPlugin)
                    .init_resource::<SeenTools>()
                    .add_open_tool(
                        "read",
                        "Read a file",
                        ToolOptions::default(),
                        |_: On<ToolCalled<Value>>| {},
                    )
                    .add_systems(
                        AgentPass,
                        record_prepared_tools.in_set(PrepareSystems::Adapt),
                    );
            },
        );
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
            let (Ok(read_name), Ok(outcome_name)) =
                (ToolName::new("read"), ToolName::new(OUTCOME_TOOL))
            else {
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
        let tools_for = |target: Entity| {
            seen.iter()
                .find(|(agent, _)| *agent == target)
                .map(|(_, t)| t.clone())
        };
        assert_eq!(
            tools_for(main),
            Some(vec!["read".to_owned(), OUTCOME_TOOL.to_owned()])
        );
        assert_eq!(tools_for(sub), Some(vec!["read".to_owned()]));

        let sub_call = report_outcome(&mut app, sub, OutcomeKind::Done, "From subagent");
        assert!(
            outcome_result(&app, sub_call).is_some_and(ToolResult::is_refused),
            "subagent call to report_outcome must be refused at runtime"
        );
        exit_app(&mut app, AppExit::Success);
    });
}

#[test]
fn done_moves_the_issue_to_the_pull_request_state_only_after_a_ready_pull_request_was_opened() {
    with_runtime(|runtime| {
        let states = "done_state = \"Diagnostic Done\"\npull_request_state = \"In Review\"\n";
        for (command, code, expected) in [
            ("gh pr create --fill", 0, "state-review"),
            ("gh pr create --draft --fill", 0, "state-diagnostic"),
            ("gh pr create --fill", 1, "state-diagnostic"),
            ("gh pr list", 0, "state-diagnostic"),
        ] {
            let linear = StandIn::start();
            let mut app = active_app(&linear.url, states, runtime);
            wait_until_started(&mut app);
            let Some(main) = main_agent_of(&mut app) else {
                return;
            };
            recorded(&mut app, vec![pr_call(1, command, code)]);
            report_outcome(&mut app, main, OutcomeKind::Done, "Finished.");
            exit_app(&mut app, AppExit::Success);
            assert_eq!(
                state_updates(&linear),
                vec![json!(expected)],
                "{command} ({code})"
            );
        }
    });
}

#[test]
fn done_reported_in_the_frame_a_pull_request_was_opened_moves_the_issue_to_the_pull_request_state()
{
    with_runtime(|runtime| {
        let states = "done_state = \"Diagnostic Done\"\npull_request_state = \"In Review\"\n";
        let linear = StandIn::start();
        let mut app = active_app(&linear.url, states, runtime);
        wait_until_started(&mut app);
        let Some(main) = main_agent_of(&mut app) else {
            return;
        };
        app.world_mut()
            .write_message(EffectRecorded(pr_call(1, "gh pr create --fill", 0)));
        report_outcome(&mut app, main, OutcomeKind::Done, "Finished.");
        exit_app(&mut app, AppExit::Success);
        assert_eq!(state_updates(&linear), vec![json!("state-review")]);
    });
}

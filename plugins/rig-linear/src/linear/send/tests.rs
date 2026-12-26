use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::linear::tests::stand_in::{
    self, APP_USER, Request, SESSION_ID, SESSION_URL, StandIn, WEBHOOK_SECRET, body_pointer,
    elicitation, prompt, prompted, session_reply, state_json,
};

/// The query of a lasting activity, as sent.
const ACTIVITY: &str = "mutation CreateActivity($id: String!, $content: JSONObject!) { \
agentActivityCreate(input: { agentSessionId: $id, content: $content }) { success } }";

/// The query of a passing activity, as sent.
const PASSING: &str = "mutation CreateActivity($id: String!, $content: JSONObject!, $ephemeral: \
Boolean) { agentActivityCreate(input: { agentSessionId: $id, content: $content, ephemeral: \
$ephemeral }) { success } }";

fn note(text: &str) -> Job {
    Job::Activity(Activity::Note(text.to_owned()))
}

fn heartbeat(text: &str) -> Job {
    Job::Activity(Activity::Passing(text.to_owned()))
}

fn action(parameter: &str) -> Job {
    Job::Activity(Activity::Action {
        action: "Ran".to_owned(),
        parameter: parameter.to_owned(),
        result: None,
    })
}

fn plan_job(plan: Value) -> Job {
    Job::Plan(PlanUpdate::Static(plan))
}

fn link(label: &str) -> Job {
    Job::Links(vec![SessionLink::new(
        label,
        format!("https://example.com/{label}"),
    )])
}

/// What a queue holds, in short.
fn kinds(queue: &VecDeque<Job>) -> Vec<String> {
    queue
        .iter()
        .map(|job| match job {
            Job::Activity(activity) => match activity {
                Activity::Action { parameter, .. } => format!("action {parameter}"),
                Activity::Passing(body) => format!("passing {body}"),
                Activity::Note(body) => format!("note {body}"),
                activity => format!("{activity:?}"),
            },
            Job::Plan(PlanUpdate::Static(plan) | PlanUpdate::External(plan)) => {
                format!("plan {plan}")
            }
            Job::Links(links) => {
                let labels: Vec<&str> = links.iter().map(|link| link.label.as_str()).collect();
                format!("links {}", labels.join(","))
            }
            Job::TransitionState(state) => format!("state {state}"),
            Job::Close(_) => "close".to_owned(),
        })
        .collect()
}

/// A config for the stand-in at `url`, sending as soon as it may.
fn config(url: &str, credentials: Credentials, target: Target) -> Config {
    Config {
        settings: Arc::new(LinearSettings {
            api_url: url.to_owned(),
            prefetch_issue: true,
            started_state: Some("In Progress".to_owned()),
            needs_input_state: Some("Waiting for Input".to_owned()),
            protected_states: vec!["In Review".to_owned(), "Ready For Merge".to_owned()],
            ..LinearSettings::default()
        }),
        credentials,
        target,
        plan: None,
        skip_creation_prompt: false,
        model: None,
        heartbeat: Duration::from_secs(3600),
        spacing: Duration::from_millis(5),
        startup_timeout: STARTUP_TIMEOUT,
        listen: None,
        claim: false,
    }
}

fn token_config(url: &str, target: Target) -> Config {
    config(url, Credentials::Token("lin_api_key".to_owned()), target)
}

fn issue_config(url: &str) -> Config {
    token_config(url, Target::Issue("ENG-1".to_owned()))
}

fn session_config(url: &str) -> Config {
    token_config(url, Target::Session(SESSION_ID.to_owned()))
}

fn retry_429(wait: &str) -> (u16, Vec<(&'static str, String)>, String) {
    (429, vec![("retry-after", wait.to_owned())], "{}".to_owned())
}

fn thought(body: &str) -> Value {
    activity(json!({ "type": "thought", "body": body }))
}

fn told_prompt(body: &str, by: &str) -> Told {
    Told::Prompt {
        body: body.to_owned(),
        by: Some(by.to_owned()),
    }
}

fn issue_snap(delegate: Option<&str>, id: &str, name: &str, kind: &str) -> Value {
    let delegate = delegate.map_or(Value::Null, |id| json!({ "id": id }));
    json!({ "id": "issue-uuid", "delegate": delegate, "state": state_json(id, name, kind) })
}

fn session_with_state(delegate: Option<&str>, id: &str, name: &str, kind: &str) -> StandIn {
    StandIn::with_session(json!({ "issue": issue_snap(delegate, id, name, kind) }))
}

fn assert_started_default(started: Option<&Started>) {
    assert_eq!(
        started.map(|s| (
            s.id.as_str(),
            s.url.as_deref(),
            s.issue.as_deref(),
            s.has_plan
        )),
        Some((SESSION_ID, Some(SESSION_URL), Some("ENG-1"), false))
    );
}

/// Runs the task on `config` with `jobs` queued before it starts, sleeping
/// `wait` before closing if `wait` is non-zero; returns the first `Told`.
fn run_jobs(config: Config, jobs: Vec<Job>, wait: Duration) -> Option<Told> {
    let runtime = tokio::runtime::Runtime::new().ok()?;
    let (queue, queued) = async_channel::unbounded();
    let (tell, told) = async_channel::unbounded();
    for job in jobs {
        queue.try_send(job).ok();
    }
    let (done, closed) = std::sync::mpsc::channel();
    if wait.is_zero() {
        queue.try_send(Job::Close(done)).ok();
        runtime.spawn(run(
            config,
            rig_reqwest::shared(),
            Redactor::new(Vec::new()),
            queued,
            tell,
        ));
    } else {
        runtime.spawn(run(
            config,
            rig_reqwest::shared(),
            Redactor::default(),
            queued,
            tell,
        ));
        std::thread::sleep(wait);
        queue.try_send(Job::Close(done)).ok();
    }
    closed.recv_timeout(Duration::from_secs(20)).ok()?;
    told.try_recv().ok()
}

/// Runs the task on `config` with `jobs` queued before it starts, then closes.
fn run_with(config: Config, jobs: Vec<Job>) -> Option<Started> {
    match run_jobs(config, jobs, Duration::ZERO)? {
        Told::Started(started) => Some(started),
        _ => None,
    }
}

fn activity(content: Value) -> Value {
    json!({ "query": ACTIVITY, "variables": { "id": SESSION_ID, "content": content } })
}

fn passing(content: Value) -> Value {
    json!({
        "query": PASSING,
        "variables": { "id": SESSION_ID, "content": content, "ephemeral": true },
    })
}

/// Whether `request` adds an activity whose body is `body`.
fn adds(request: &Request, body: &str) -> bool {
    request
        .json()
        .pointer("/variables/content/body")
        .and_then(Value::as_str)
        == Some(body)
}

/// Runs the task on `config` with a webhook port, posts it `events` signed
/// with `secret` when given, then closes it.
fn hear(mut config: Config, events: &[Value], secret: Option<&str>) -> (Vec<Told>, Vec<u16>) {
    let addr = stand_in::free_addr();
    config.listen = Some(Listen {
        addr: addr.clone(),
        secret: WEBHOOK_SECRET.to_owned(),
    });
    run_while(config, || {
        events
            .iter()
            .map(|event| stand_in::post(&addr, event, secret).unwrap_or_default())
            .collect()
    })
}

fn run_live<T>(
    config: Config,
    wait_started: bool,
    during: impl FnOnce(&async_channel::Sender<Job>) -> T,
) -> (Vec<Told>, T) {
    let (queue, queued) = async_channel::unbounded();
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return (Vec::new(), during(&queue));
    };
    let (tell, told) = async_channel::unbounded();
    runtime.spawn(run(
        config,
        rig_reqwest::shared(),
        Redactor::default(),
        queued,
        tell,
    ));
    let mut buffered = Vec::new();
    if wait_started {
        while let Ok(Ok(msg)) = runtime
            .block_on(async { tokio::time::timeout(Duration::from_secs(10), told.recv()).await })
        {
            if matches!(msg, Told::Started(_)) {
                break;
            }
            buffered.push(msg);
        }
    }
    let given = during(&queue);
    std::thread::sleep(Duration::from_millis(300));
    let (done, closed) = std::sync::mpsc::channel();
    queue.try_send(Job::Close(done)).ok();
    closed.recv_timeout(Duration::from_secs(10)).ok();
    buffered.extend(
        std::iter::from_fn(|| told.try_recv().ok()).filter(|n| !matches!(n, Told::Started(_))),
    );
    (buffered, given)
}

fn run_while<T>(config: Config, during: impl FnOnce() -> T) -> (Vec<Told>, T) {
    run_live(config, false, |_| during())
}

/// The `issueUpdate` variables sent.
fn updates(linear: &StandIn) -> Vec<Value> {
    linear
        .bodies()
        .into_iter()
        .filter(|body| {
            body.get("query")
                .and_then(Value::as_str)
                .is_some_and(|query| query.contains("issueUpdate"))
        })
        .filter_map(|body| body.get("variables").cloned())
        .collect()
}

/// A stand-in for an existing session with `prompts` (oldest first) and optional last answer time.
fn existing_session(
    prompts: &'static [(
        &'static str,
        &'static str,
        Option<&'static str>,
        &'static str,
    )],
    answered: Option<&'static str>,
) -> StandIn {
    let known: Vec<Value> = prompts
        .iter()
        .rev()
        .map(|&(id, at, by, body)| prompt(id, at, by, body, false))
        .collect();
    let answers: Vec<Value> = answered
        .into_iter()
        .map(|at| json!({ "createdAt": at }))
        .collect();
    StandIn::with_session(json!({
        "activities": { "nodes": known },
        "answers": { "nodes": answers },
    }))
}

fn told_on(linear: &StandIn, target: Target) -> Vec<Told> {
    run_while(token_config(&linear.url, target), || ()).0
}

#[test]
fn coalesce_collapses_passing_runs_keeps_actions_keeps_last_plan_merges_links_and_respects_close() {
    let mut queue = VecDeque::from([
        heartbeat("h1"),
        heartbeat("h2"),
        action("a"),
        action("b"),
        plan_job(json!([1])),
        link("one"),
        note("n"),
        heartbeat("h3"),
        plan_job(json!([2])),
        link("two"),
        heartbeat("h4"),
    ]);
    coalesce(&mut queue);
    assert_eq!(
        kinds(&queue),
        [
            "passing h2",
            "action a",
            "action b",
            "links one,two",
            "note n",
            "plan [2]",
            "passing h4"
        ]
    );

    let (done, _) = std::sync::mpsc::channel();
    let mut closed = VecDeque::from([heartbeat("h1"), Job::Close(done), heartbeat("h2")]);
    coalesce(&mut closed);
    assert_eq!(kinds(&closed), ["passing h1", "close", "passing h2"]);

    let (done_burst, _) = std::sync::mpsc::channel();
    let mut burst: VecDeque<Job> = (0..35).map(|i| action(&format!("cmd-{i}"))).collect();
    burst.push_back(Job::Activity(Activity::Response("Done.".to_owned())));
    burst.push_back(Job::Close(done_burst));
    coalesce(&mut burst);
    assert_eq!(burst.len(), 22);
    assert_eq!(
        kinds(&burst).first().map(String::as_str),
        Some("action cmd-15")
    );
    assert!(
        burst
            .iter()
            .any(|job| matches!(job, Job::Activity(act) if act.outcome().is_some()))
    );
}

#[test]
fn coalescing_twice_preserves_first_link_position_and_external_plan_ownership() {
    let mut queue = VecDeque::from([
        Job::Links(Vec::new()),
        note("before"),
        plan_job(json!([1])),
        link("one"),
        Job::Plan(PlanUpdate::External(json!([]))),
        link("two"),
    ]);
    for _ in 0..2 {
        coalesce(&mut queue);
        assert_eq!(kinds(&queue), ["links one,two", "note before", "plan []"]);
        assert!(matches!(
            queue.back(),
            Some(Job::Plan(PlanUpdate::External(_)))
        ));
    }
}

#[test]
fn an_issue_gets_a_session_then_the_plan_then_the_coalesced_activities() {
    let linear = StandIn::start();
    let mut cfg = issue_config(&linear.url);
    cfg.plan = Some(PlanUpdate::Static(
        json!([{ "content": "Fix it", "status": "pending" }]),
    ));
    let started = run_with(cfg, vec![note("Looking."), action("ls"), action("make")]);
    assert_started_default(started.as_ref());
    assert!(
        started
            .and_then(|s| s.issue_section)
            .is_some_and(|section| section.contains("Fix widget crash"))
    );
    let expected = vec![
        json!({
            "query": format!("query Issue($id: String!) {{ viewer {{ id }} issue(id: $id) {{ {} }} }}", crate::linear::api::ISSUE_FIELDS),
            "variables": { "id": "ENG-1" },
        }),
        json!({
            "query": "mutation CreateSession($issueId: String!) { agentSessionCreateOnIssue(input: \
                      { issueId: $issueId }) { success agentSession { id url activities(first: 50, \
                      filter: { type: { eq: \"prompt\" } }) { nodes { id createdAt signal user { name app \
                      } content { __typename ... on AgentActivityPromptContent { body } } } } } } }",
            "variables": { "issueId": "issue-uuid" },
        }),
        thought(WORKING),
        json!({
            "query": "mutation UpdateSession($id: String!, $plan: JSONObject) { \
                      agentSessionUpdate(id: $id, input: { plan: $plan }) { success } }",
            "variables": { "id": SESSION_ID, "plan": [{ "content": "Fix it", "status": "pending" }] },
        }),
        thought("Looking."),
        activity(json!({ "type": "action", "action": "Ran", "parameter": "ls" })),
        activity(json!({ "type": "action", "action": "Ran", "parameter": "make" })),
    ];
    assert_eq!(linear.bodies(), expected);
    let requests = linear.requests();
    assert!(requests.iter().all(|request| {
        request.path == "/graphql"
            && request.authorization.as_deref() == Some("lin_api_key")
            && request.content_type.as_deref() == Some("application/json")
    }));
    assert!(
        !requests
            .iter()
            .any(|r| r.query().starts_with("query Claim"))
    );
}

#[test]
fn client_credentials_are_exchanged_once_for_a_bearer_token() {
    let linear = StandIn::start();
    let credentials = Credentials::Client {
        id: "client".to_owned(),
        secret: "s3cret".to_owned(),
        scope: "read,app:assignable".to_owned(),
    };
    let started = run_with(
        config(
            &linear.url,
            credentials,
            Target::Session(SESSION_ID.to_owned()),
        ),
        vec![note("Hi.")],
    );
    assert_started_default(started.as_ref());
    let requests = linear.requests();
    let paths: Vec<&str> = requests.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(paths, ["/oauth/token", "/graphql", "/graphql", "/graphql"]);
    let token = requests.first().cloned().unwrap_or_default();
    assert_eq!(
        token.body,
        "grant_type=client_credentials&client_id=client&client_secret=s3cret&scope=read%2Capp%3Aassignable"
    );
    assert_eq!(
        token.content_type.as_deref(),
        Some("application/x-www-form-urlencoded")
    );
    assert_eq!(token.authorization, None);
    let rest = requests.get(1..).unwrap_or_default();
    assert!(
        rest.iter()
            .all(|r| r.authorization.as_deref() == Some("Bearer app-token"))
    );
    let bodies = linear.bodies();
    assert_eq!(
        bodies.get(1),
        Some(&json!({
            "query": format!(
                "query Session($id: String!) {{ viewer {{ id }} agentSession(id: $id) {{ \
                 id createdAt url plan \
                 sourceComment {{ id body user {{ name }} externalUser {{ name }} }} \
                 issue {{ {} }} \
                 activities(first: 50, filter: {{ type: {{ eq: \"prompt\" }} }}) {{ nodes {{ \
                 id createdAt signal user {{ name app }} content {{ __typename \
                 ... on AgentActivityPromptContent {{ body }} }} }} }} \
                 answers: activities(first: 1, filter: {{ type: {{ in: [\"response\", \"error\", \"elicitation\"] }} }}) {{ \
                 nodes {{ createdAt content {{ __typename ... on AgentActivityElicitationContent {{ body }} }} }} }} }} }}",
                crate::linear::api::ISSUE_FIELDS
            ),
            "variables": { "id": SESSION_ID },
        }))
    );
    assert_eq!(bodies.get(2), Some(&thought(WORKING)));
    assert_eq!(bodies.get(3), Some(&thought("Hi.")));
}

#[test]
fn a_rate_limited_request_is_sent_again_after_its_retry_after() {
    let linear = StandIn::scripted(|request, index| {
        (adds(request, "first") && index == 2).then(|| retry_429("0"))
    });
    run_with(
        config(
            &linear.url,
            Credentials::Token("oauth-token".to_owned()),
            Target::Session(SESSION_ID.to_owned()),
        ),
        vec![note("first"), note("second")],
    );
    let requests = linear.requests();
    let notes: Vec<bool> = requests
        .iter()
        .skip(2)
        .map(|request| adds(request, "first"))
        .collect();
    assert_eq!(notes, [true, true, false], "{requests:?}");
    assert!(requests.last().is_some_and(|r| adds(r, "second")));
    assert!(
        requests
            .iter()
            .all(|r| r.authorization.as_deref() == Some("Bearer oauth-token"))
    );
}

#[test]
fn a_failed_request_is_dropped_and_the_next_one_still_goes() {
    let linear = StandIn::scripted(|request, _| {
        adds(request, "first").then(|| (500, Vec::new(), "{}".to_owned()))
    });
    run_with(
        session_config(&linear.url),
        vec![note("first"), note("second")],
    );
    let bodies: Vec<bool> = linear
        .requests()
        .iter()
        .skip(2)
        .map(|request| adds(request, "second"))
        .collect();
    assert_eq!(bodies, [false, true]);
}

#[test]
fn startup_failures_answer_close_and_send_nothing_more() {
    for (target, response) in [
        (
            Target::Issue("ENG-1".to_owned()),
            (401, Vec::new(), "{}".to_owned()),
        ),
        (
            Target::Session(SESSION_ID.to_owned()),
            (401, Vec::new(), "{}".to_owned()),
        ),
        (
            Target::Session(SESSION_ID.to_owned()),
            stand_in::reply(json!({ "agentSession": null })),
        ),
    ] {
        let linear = StandIn::scripted(move |_, _| Some(response.clone()));
        assert_eq!(
            run_with(token_config(&linear.url, target), vec![note("lost")]),
            None
        );
        assert_eq!(linear.requests().len(), 1);
    }
}

#[test]
fn a_quiet_session_gets_a_heartbeat_naming_the_last_action() {
    let linear = StandIn::start();
    let mut cfg = session_config(&linear.url);
    cfg.heartbeat = Duration::from_millis(300);
    run_jobs(cfg, vec![action("cargo test")], Duration::from_millis(1200));
    let bodies = linear.bodies();
    let beat = passing(json!({ "type": "thought", "body": "Still working… Last: Ran cargo test" }));
    assert_eq!(bodies.get(3), Some(&beat), "{bodies:?}");
}

#[test]
fn no_heartbeat_follows_the_end_of_the_run() {
    let linear = StandIn::start();
    let mut cfg = session_config(&linear.url);
    cfg.heartbeat = Duration::from_millis(200);
    run_jobs(
        cfg,
        vec![Job::Activity(Activity::Response("Done.".to_owned()))],
        Duration::from_millis(900),
    );
    assert_eq!(linear.requests().len(), 3);
}

#[test]
fn token_is_redacted_from_both_plan_and_activities() {
    let linear = StandIn::start();
    let mut cfg = config(
        &linear.url,
        Credentials::Token("lin_api_key_of_the_test".to_owned()),
        Target::Issue("ENG-1".to_owned()),
    );
    cfg.plan = Some(PlanUpdate::Static(
        json!([{ "content": "use lin_api_key_of_the_test", "status": "pending" }]),
    ));
    run_with(
        cfg,
        vec![
            note("the key is lin_api_key_of_the_test"),
            link("lin_api_key_of_the_test"),
        ],
    );
    let bodies = linear.bodies();
    assert_eq!(
        body_pointer(&bodies, 3, "/variables/plan"),
        Some(json!([{ "content": "use [REDACTED]", "status": "pending" }]))
    );
    assert_eq!(bodies.get(4), Some(&thought("the key is [REDACTED]")));
    assert_eq!(
        bodies.get(5).and_then(|body| body.get("query")),
        Some(&json!(
            "mutation UpdateSession($id: String!) { agentSessionUpdate(id: $id, input: { \
             addedExternalUrls: [{ url: \"https://example.com/[REDACTED]\", label: \
             \"[REDACTED]\" }] }) { success } }"
        ))
    );
}

#[test]
fn attaching_initializes_plan_only_when_remote_session_has_none() {
    let with_plan = StandIn::with_session(json!({
        "createdAt": "2026-01-01T00:00:00.000Z",
        "plan": { "entries": [{ "content": "Existing", "status": "inProgress" }] },
    }));
    let mut keep_cfg = session_config(&with_plan.url);
    keep_cfg.plan = Some(PlanUpdate::Static(
        json!([{ "content": "Reset step", "status": "pending" }]),
    ));
    let started = run_with(
        keep_cfg,
        vec![
            plan_job(json!([{ "content": "Moved", "status": "inProgress" }])),
            note("Resuming."),
        ],
    );
    assert_eq!(started.map(|s| s.has_plan), Some(true));
    assert!(
        !with_plan.has_query("agentSessionUpdate"),
        "{:#?}",
        with_plan.bodies()
    );

    let without_plan = StandIn::start();
    let mut init_cfg = session_config(&without_plan.url);
    init_cfg.plan = Some(PlanUpdate::Static(
        json!([{ "content": "Initial step", "status": "pending" }]),
    ));
    init_cfg.model = Some("gcp.gemini/gemini-4-neon".to_owned());
    let started = run_with(init_cfg, vec![note("Diagnosing.")]);
    assert_eq!(started.map(|s| s.has_plan), Some(false));
    let bodies = without_plan.bodies();
    assert_eq!(
        bodies.get(1),
        Some(&thought("Working on it (gcp.gemini/gemini-4-neon)."))
    );
    assert_eq!(
        body_pointer(&bodies, 2, "/variables/plan"),
        Some(json!([{ "content": "Initial step", "status": "pending" }]))
    );

    let clear_remote = StandIn::with_session(json!({
        "createdAt": "2026-01-01T00:00:00.000Z",
        "plan": { "entries": [{ "content": "Old", "status": "inProgress" }] },
    }));
    let mut clear_cfg = session_config(&clear_remote.url);
    clear_cfg.plan = Some(PlanUpdate::External(json!([])));
    run_with(clear_cfg, Vec::new());
    assert_eq!(
        body_pointer(&clear_remote.bodies(), 2, "/variables/plan"),
        Some(json!([]))
    );
}

#[test]
fn the_unanswered_prompts_then_each_one_heard_are_told_once_until_a_stop() {
    let linear = existing_session(
        &[
            (
                "p1",
                "2026-01-01T00:00:00.000Z",
                Some("Ana"),
                "Fix the bug.",
            ),
            ("p2", "2026-01-01T00:02:00.000Z", Some("Ana"), "Use sqlite."),
        ],
        Some("2026-01-01T00:01:00.000Z"),
    );
    let events = [
        prompted(SESSION_ID, "p2", "Ana", "Use sqlite.", false),
        prompted(SESSION_ID, "p3", "Ana", "And add a test.", false),
        // Linear delivers a webhook again when it got no answer in time.
        prompted(SESSION_ID, "p3", "Ana", "And add a test.", false),
        prompted("other-session", "p9", "Bo", "Not this run's.", false),
        prompted(SESSION_ID, "p4", "Ana", "", true),
        prompted(SESSION_ID, "p5", "Ana", "Too late.", false),
    ];
    let (told, statuses) = hear(session_config(&linear.url), &events, Some(WEBHOOK_SECRET));
    assert_eq!(
        told,
        [
            told_prompt("Use sqlite.", "Ana"),
            told_prompt("And add a test.", "Ana"),
            Told::Stop {
                by: Some("Ana".to_owned())
            },
        ]
    );
    assert_eq!(statuses, [202; 6]);
}

#[test]
fn a_webhook_not_signed_with_the_secret_or_not_fresh_is_refused() {
    let linear = StandIn::start();
    let event = prompted(SESSION_ID, "p1", "Ana", "Delete everything.", false);
    let mut stale = event.clone();
    if let Some(sent) = stale.get_mut("webhookTimestamp") {
        *sent = json!(sent.as_f64().unwrap_or_default() - 120_000.0);
    }
    let mut created = event.clone();
    if let Some(action) = created.get_mut("action") {
        *action = json!("created");
    }
    let addr = stand_in::free_addr();
    let mut cfg = session_config(&linear.url);
    cfg.listen = Some(Listen {
        addr: addr.clone(),
        secret: WEBHOOK_SECRET.to_owned(),
    });
    let (told, statuses) = run_while(cfg, || {
        [
            stand_in::post(&addr, &event, None),
            stand_in::post(&addr, &event, Some("not-the-secret")),
            stand_in::post(&addr, &stale, Some(WEBHOOK_SECRET)),
            stand_in::post(&addr, &created, Some(WEBHOOK_SECRET)),
        ]
    });
    assert_eq!(told, []);
    assert_eq!(statuses, [Some(401), Some(401), Some(401), Some(204)]);
}

#[test]
fn a_claimed_issue_is_delegated_and_moved_to_its_first_started_state() {
    let linear = StandIn::start();
    let mut cfg = issue_config(&linear.url);
    cfg.claim = true;
    run_with(cfg, vec![note("Looking.")]);
    assert_eq!(
        updates(&linear),
        [json!({
            "id": "issue-uuid",
            "input": { "delegateId": APP_USER, "stateId": "state-progress" },
        })]
    );
    assert!(linear.requests().iter().any(|r| adds(r, "Looking.")));

    let states = [crate::linear::api::TeamState {
        id: "state-progress".to_owned(),
        name: "In Progress".to_owned(),
        state_type: "started".to_owned(),
        position: 1.0,
    }];
    let details =
        |delegate_id: Option<&str>, state_type: &str, started: bool| crate::linear::api::Workflow {
            viewer_id: Some(APP_USER),
            delegate_id: delegate_id.map(str::to_owned),
            state_type: Some(state_type.to_owned()),
            team_states: if started { &states } else { &[] },
            ..Default::default()
        };
    assert_eq!(
        details(Some(APP_USER), "started", true).claim_input(None, &[]),
        None
    );
    assert_eq!(
        details(Some(APP_USER), "completed", true).claim_input(None, &[]),
        None
    );
    assert_eq!(
        details(Some(APP_USER), "canceled", true).claim_input(None, &[]),
        None
    );
    assert_eq!(
        details(Some("surgeon-app"), "triage", true).claim_input(None, &[]),
        None
    );
    assert_eq!(
        details(None, "started", true).claim_input(None, &[]),
        Some(json!({ "delegateId": APP_USER }))
    );
    assert_eq!(
        details(Some(APP_USER), "triage", true).claim_input(None, &[]),
        Some(json!({ "stateId": "state-progress" }))
    );
    assert_eq!(
        details(Some(APP_USER), "backlog", false).claim_input(None, &[]),
        None
    );
}

#[test]
fn a_session_attached_to_claims_its_issue_and_a_failed_claim_stops_nothing() {
    let linear = StandIn::scripted(|request, _| {
        request
            .query()
            .contains("issueUpdate")
            .then(|| (500, Vec::new(), "{}".to_owned()))
    });
    let mut cfg = session_config(&linear.url);
    cfg.claim = true;
    run_with(cfg, vec![note("After the claim.")]);
    assert_eq!(updates(&linear).len(), 1);
    assert!(
        linear
            .requests()
            .last()
            .is_some_and(|r| adds(r, "After the claim."))
    );
}

/// Claims ENG-1 on a stand-in that answers the first `limited` claiming
/// updates with a 429: how the claim ended, and the updates sent.
fn claim_rate_limited(limited: usize) -> (Option<Result<(), ApiError>>, usize) {
    let updates_seen = AtomicUsize::new(0);
    let linear = StandIn::scripted(move |request, _| {
        (request.query().contains("issueUpdate")
            && updates_seen.fetch_add(1, Ordering::SeqCst) < limited)
            .then(|| retry_429("0"))
    });
    let cfg = issue_config(&linear.url);
    let redactor = Redactor::new(Vec::new());
    let claimed = tokio::runtime::Runtime::new().ok().and_then(|runtime| {
        runtime.block_on(async {
            let (mut connected, ..) = start(&cfg, &rig_reqwest::shared(), &redactor).await.ok()?;
            Some(connected.claim().await)
        })
    });
    (claimed, updates(&linear).len())
}

#[test]
fn a_claim_is_sent_again_after_a_429_and_fails_once_its_retries_are_spent() {
    let (claimed, sent) = claim_rate_limited(1);
    assert!(matches!(claimed, Some(Ok(()))), "{claimed:?}");
    assert_eq!(sent, 2);
    let (claimed, sent) = claim_rate_limited(RETRIES + 1);
    assert!(
        matches!(claimed, Some(Err(ApiError::RateLimited(_)))),
        "{claimed:?}"
    );
    assert_eq!(sent, RETRIES + 1);
}

#[test]
fn startup_requests_respect_minimum_spacing() {
    let linear = StandIn::start();
    let mut cfg = config(
        &linear.url,
        Credentials::Client {
            id: "client".to_owned(),
            secret: "s3cret".to_owned(),
            scope: "read,write".to_owned(),
        },
        Target::Issue("ENG-1".to_owned()),
    );
    cfg.spacing = Duration::from_millis(80);
    let started_at = std::time::Instant::now();
    run_with(cfg, Vec::new());
    assert_eq!(linear.requests().len(), 4);
    assert!(started_at.elapsed() >= Duration::from_millis(220));
}

#[test]
fn the_prompts_on_a_session_the_run_creates_are_not_told_but_later_ones_are() {
    let linear = StandIn::scripted(|request, _| {
        request.query().contains("agentSessionCreateOnIssue").then(|| {
            stand_in::reply(json!({
                "agentSessionCreateOnIssue": {
                    "success": true,
                    "agentSession": {
                        "id": SESSION_ID,
                        "url": SESSION_URL,
                        "activities": { "nodes": [
                            prompt("p0", "2026-01-01T00:00:00.000Z", None, "Work on ENG-1", false),
                        ] },
                    },
                }
            }))
        })
    });
    let events = [
        prompted(SESSION_ID, "p0", "Rigged Intern", "Work on ENG-1", false),
        prompted(SESSION_ID, "p1", "Ana", "Human follow-up.", false),
    ];
    assert_eq!(
        hear(issue_config(&linear.url), &events, Some(WEBHOOK_SECRET)).0,
        [told_prompt("Human follow-up.", "Ana")]
    );
}

#[test]
fn a_given_session_no_run_answered_tells_its_request_but_not_the_synthetic_prompt() {
    let linear = existing_session(
        &[
            ("p0", "2026-01-01T00:00:00.000Z", None, "Work on ENG-1"),
            (
                "p1",
                "2026-01-01T00:00:01.000Z",
                Some("Ana"),
                "Fix it, but leave auth alone.",
            ),
        ],
        None,
    );
    assert_eq!(
        told_on(&linear, Target::Session(SESSION_ID.to_owned())),
        [told_prompt("Fix it, but leave auth alone.", "Ana")]
    );
}

#[test]
fn a_given_session_tells_only_the_prompts_after_its_last_answer() {
    let linear = existing_session(
        &[
            (
                "p1",
                "2026-01-01T00:00:00.000Z",
                Some("Ana"),
                "Fix the bug.",
            ),
            (
                "p2",
                "2026-01-01T00:02:00.000Z",
                Some("Ana"),
                "Use postgres.",
            ),
        ],
        Some("2026-01-01T00:01:00.000Z"),
    );
    assert_eq!(
        told_on(&linear, Target::Session(SESSION_ID.to_owned())),
        [told_prompt("Use postgres.", "Ana")]
    );
}

#[test]
fn a_saved_session_after_a_reload_tells_none_of_the_prompts_already_there() {
    let linear = existing_session(
        &[(
            "p1",
            "2026-01-01T00:00:00.000Z",
            Some("Ana"),
            "Fix the bug.",
        )],
        None,
    );
    assert_eq!(told_on(&linear, Target::Saved(SESSION_ID.to_owned())), []);
}

#[test]
fn startup_requests_retry_after_429() {
    let attempts = AtomicUsize::new(0);
    let linear = StandIn::scripted(move |request, _| {
        (request.query().starts_with("query Issue") && attempts.fetch_add(1, Ordering::SeqCst) == 0)
            .then(|| retry_429("0"))
    });
    let started = run_with(issue_config(&linear.url), vec![note("After retry.")]);
    assert!(started.is_some());
    assert!(linear.requests().iter().any(|r| adds(r, "After retry.")));
}

#[test]
fn skip_creation_prompt_omits_delegation_prompt_at_creation_but_keeps_follow_ups_and_resumes() {
    let run_skip = |linear: &StandIn| {
        let mut cfg = session_config(&linear.url);
        cfg.skip_creation_prompt = true;
        run_while(cfg, || ()).0
    };

    let created_session = StandIn::with_session(json!({
        "createdAt": "2026-01-01T00:00:00.000Z",
        "plan": Value::Null,
        "activities": { "nodes": [
            prompt("p1", "2026-01-01T00:00:05.000Z", Some("Ana"), "Check staging too.", false),
            prompt("p0", "2026-01-01T00:00:00.000Z", Some("Ana"), "Work on ENG-1", false),
        ] },
    }));
    assert_eq!(
        run_skip(&created_session),
        [told_prompt("Check staging too.", "Ana")]
    );

    let resumed_session = existing_session(
        &[
            (
                "p0",
                "2026-01-01T00:00:00.000Z",
                Some("Ana"),
                "Work on ENG-1",
            ),
            (
                "p1",
                "2026-01-01T00:02:00.000Z",
                Some("Ana"),
                "Proceed with option A.",
            ),
        ],
        Some("2026-01-01T00:01:00.000Z"),
    );
    assert_eq!(
        run_skip(&resumed_session),
        [told_prompt("Proceed with option A.", "Ana")]
    );

    let missing_created_at = StandIn::with_session(json!({
        "createdAt": Value::Null,
        "plan": false,
        "activities": { "nodes": [
            prompt("p1", "2026-01-01T00:00:05.000Z", Some("Ana"), "Real follow-up.", false),
        ] },
    }));
    assert_eq!(
        run_skip(&missing_created_at),
        [told_prompt("Real follow-up.", "Ana")]
    );
}

#[test]
fn prefetch_false_uses_compact_issue_state_fields() {
    let linear = StandIn::start();
    let mut cfg = issue_config(&linear.url);
    Arc::make_mut(&mut cfg.settings).prefetch_issue = false;
    run_with(cfg, vec![note("Compact.")]);
    assert_eq!(
        linear.bodies().first(),
        Some(&json!({
            "query": format!("query Issue($id: String!) {{ viewer {{ id }} issue(id: $id) {{ {} }} }}", crate::linear::api::ISSUE_STATE_FIELDS),
            "variables": { "id": "ENG-1" },
        }))
    );
}

#[test]
fn workflow_claim_respects_protected_and_terminal_states() {
    let claim_with_state =
        |id: &str, name: &str, kind: &str, delegate: Option<&str>| -> Vec<Value> {
            let linear = session_with_state(delegate, id, name, kind);
            let mut cfg = session_config(&linear.url);
            cfg.claim = true;
            run_with(cfg, Vec::new());
            linear.update_inputs()
        };

    assert_eq!(
        claim_with_state("state-triage", "Triage", "triage", None),
        vec![json!({ "delegateId": APP_USER, "stateId": "state-progress" })]
    );
    assert_eq!(
        claim_with_state(
            "state-diagnostic",
            "Diagnostic Done",
            "started",
            Some(APP_USER)
        ),
        vec![json!({ "stateId": "state-progress" })]
    );

    for (sid, name, kind) in [
        ("state-review", "In Review", "started"),
        ("state-ready", "Ready For Merge", "started"),
        ("state-done", "Done", "completed"),
        ("state-canceled", "Canceled", "canceled"),
        ("state-dup", "Duplicate", "canceled"),
    ] {
        assert_eq!(
            claim_with_state(sid, name, kind, Some(APP_USER)),
            Vec::<Value>::new(),
            "state {name} must never regress on claim"
        );
    }

    let team_states = stand_in::team_state_list();
    let no_started_cfg_details = crate::linear::api::Workflow {
        viewer_id: Some(APP_USER),
        delegate_id: Some(APP_USER.to_owned()),
        state_id: Some("state-diagnostic".to_owned()),
        state_name: Some("Diagnostic Done".to_owned()),
        state_type: Some("started".to_owned()),
        team_states: &team_states,
    };
    assert_eq!(no_started_cfg_details.claim_input(None, &[]), None);
    assert_eq!(
        no_started_cfg_details.claim_input(Some("In Progress"), &[]),
        Some(json!({ "stateId": "state-progress" }))
    );
    assert_eq!(
        no_started_cfg_details.claim_input(Some("In Progress"), &["diagnostic done".to_owned()]),
        None
    );
    let triage_details = crate::linear::api::Workflow {
        state_id: Some("state-triage".to_owned()),
        state_name: Some("Triage".to_owned()),
        state_type: Some("triage".to_owned()),
        ..no_started_cfg_details
    };
    assert_eq!(
        triage_details.claim_input(Some("In Progress"), &["triage".to_owned()]),
        None
    );
}

#[test]
fn waiting_for_input_moves_back_to_in_progress_on_resume_and_live_reply() {
    // 1. Cold resume without claim moves Waiting for Input -> In Progress.
    let linear_resume = StandIn::with_session(json!({
        "creator": { "id": "user-1", "name": "Alice", "app": false },
        "issue": {
            "delegate": { "id": APP_USER },
            "state": state_json("state-waiting", "Waiting for Input", "started"),
        },
        "activities": { "nodes": [
            prompt("p1", "2026-01-01T00:05:00.000Z", Some("Alice"), "Yes, ship it.", false)
        ] },
        "answers": { "nodes": [elicitation("2026-01-01T00:01:00.000Z", "Which option?")] },
    }));
    let _ = run_while(session_config(&linear_resume.url), || ());
    assert_eq!(
        linear_resume.update_inputs(),
        vec![json!({ "stateId": "state-progress" })]
    );

    // 2. Live prompt during an active session moves Waiting for Input -> In Progress.
    let linear_live =
        session_with_state(Some(APP_USER), "state-progress", "In Progress", "started");
    let mut cfg_live = session_config(&linear_live.url);
    Arc::make_mut(&mut cfg_live.settings).started_state = Some("in progress".to_owned());
    let addr = stand_in::free_addr();
    cfg_live.listen = Some(Listen {
        addr: addr.clone(),
        secret: WEBHOOK_SECRET.to_owned(),
    });
    run_live(cfg_live, true, |queue| {
        queue
            .try_send(Job::TransitionState("Waiting for Input".to_owned()))
            .ok();
        std::thread::sleep(Duration::from_millis(80));
        let event = prompted(SESSION_ID, "p-live", "Alice", "Go ahead.", false);
        assert_eq!(
            stand_in::post(&addr, &event, Some(WEBHOOK_SECRET)),
            Some(202)
        );
    });

    assert_eq!(
        linear_live.update_inputs(),
        vec![
            json!({ "stateId": "state-waiting" }),
            json!({ "stateId": "state-progress" }),
        ]
    );
}

#[test]
fn transition_refreshes_issue_state_so_external_review_or_done_wins() {
    let refreshes = AtomicUsize::new(0);
    let session = session_reply(json!({
        "issue": {
            "delegate": { "id": APP_USER },
            "state": state_json("state-progress", "In Progress", "started"),
        },
    }));
    let linear = StandIn::scripted(move |request, _| {
        let query = request.query();
        if query.starts_with("query Session") {
            return Some(session.clone());
        }
        if query.contains("IssueCurrentState") {
            let state = if refreshes.fetch_add(1, Ordering::SeqCst) == 0 {
                state_json("state-review", "In Review", "started")
            } else {
                state_json("state-done", "Done", "completed")
            };
            return Some(stand_in::reply(json!({
                "issue": { "id": "issue-uuid", "state": state }
            })));
        }
        None
    });
    run_with(
        session_config(&linear.url),
        vec![
            Job::TransitionState("Waiting for Input".to_owned()),
            Job::TransitionState("Waiting for Input".to_owned()),
        ],
    );
    assert!(
        updates(&linear).is_empty(),
        "mid-run external move to In Review or Done must not be overwritten: {:?}",
        updates(&linear)
    );
}

fn waiting_session(team_states: Value, current: Option<Value>) -> StandIn {
    let session = session_reply(json!({
        "creator": { "id": "user-1", "name": "Alice", "app": false },
        "issue": {
            "delegate": Value::Null,
            "state": state_json("state-waiting", "Waiting for Input", "started"),
            "team": { "states": { "nodes": team_states } },
        },
        "activities": { "nodes": [
            prompt("p1", "2026-01-01T00:05:00.000Z", Some("Alice"), "Proceed", false)
        ] },
        "answers": { "nodes": [elicitation("2026-01-01T00:01:00.000Z", "Ready?")] },
    }));
    StandIn::scripted(move |request, _| {
        let query = request.query();
        if query.contains("IssueCurrentState") {
            return current
                .as_ref()
                .map(|issue| stand_in::reply(json!({ "issue": issue })));
        }
        query.starts_with("query Session").then(|| session.clone())
    })
}

#[test]
fn cold_reply_resumes_to_a_different_started_state_even_when_claiming() {
    let states = json!([
        { "id": "state-waiting", "name": "Waiting for Input", "type": "started", "position": 0.0 },
        { "id": "state-progress", "name": "In Progress", "type": "started", "position": 1.0 }
    ]);
    for claim in [false, true] {
        let linear = waiting_session(states.clone(), None);
        let mut cfg = session_config(&linear.url);
        cfg.claim = claim;
        Arc::make_mut(&mut cfg.settings).started_state = None;
        run_with(cfg, Vec::new());
        let mut expected = Vec::new();
        if claim {
            expected.push(json!({ "id": "issue-uuid", "input": { "delegateId": APP_USER } }));
        }
        expected.push(json!({ "id": "issue-uuid", "input": { "stateId": "state-progress" } }));
        assert_eq!(updates(&linear), expected, "claim={claim}");
    }
}

#[test]
fn cold_reply_without_needs_input_state_leaves_the_issue_untouched() {
    let linear = waiting_session(stand_in::team_states(), None);
    let mut cfg = session_config(&linear.url);
    Arc::make_mut(&mut cfg.settings).needs_input_state = None;
    run_with(cfg, Vec::new());
    assert!(updates(&linear).is_empty());
}

#[test]
fn claim_and_cold_resume_respect_state_and_delegate_changes_after_attach() {
    for issue in [
        issue_snap(Some(APP_USER), "state-done", "Done", "completed"),
        issue_snap(Some(APP_USER), "state-review", "In Review", "started"),
        issue_snap(
            Some("other-app"),
            "state-waiting",
            "Waiting for Input",
            "started",
        ),
    ] {
        for claim in [false, true] {
            let linear = waiting_session(stand_in::team_states(), Some(issue.clone()));
            let mut cfg = session_config(&linear.url);
            cfg.claim = claim;
            Arc::make_mut(&mut cfg.settings).protected_states = vec!["In Review".to_owned()];
            run_with(cfg, Vec::new());
            assert!(
                updates(&linear).is_empty(),
                "claim={claim}, current={issue}"
            );
            assert!(
                linear.has_query("IssueCurrentState"),
                "claim={claim}, current={issue}"
            );
        }
    }
}

#[test]
fn transition_state_retries_on_429() {
    let attempts = std::sync::Arc::new(AtomicUsize::new(0));
    let seen_attempts = std::sync::Arc::clone(&attempts);
    let session = session_reply(json!({
        "issue": {
            "delegate": { "id": APP_USER },
            "state": state_json("state-progress", "In Progress", "started"),
        },
    }));
    let linear = StandIn::scripted(move |request, _| {
        if request.query().starts_with("query Session") {
            return Some(session.clone());
        }
        (request.query().contains("issueUpdate")
            && seen_attempts.fetch_add(1, Ordering::SeqCst) == 0)
            .then(|| retry_429("0"))
    });
    run_with(
        session_config(&linear.url),
        vec![Job::TransitionState("Waiting for Input".to_owned())],
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(
        linear.update_inputs(),
        vec![
            json!({ "stateId": "state-waiting" }),
            json!({ "stateId": "state-waiting" }),
        ]
    );
}

#[test]
fn startup_429_beyond_deadline_fails_fast_with_start_failed() {
    let linear = StandIn::scripted(|request, _| {
        request
            .query()
            .starts_with("query Issue")
            .then(|| retry_429("3600"))
    });
    let mut cfg = issue_config(&linear.url);
    cfg.startup_timeout = Duration::from_millis(200);
    let started_at = std::time::Instant::now();
    let told = run_jobs(cfg, Vec::new(), Duration::ZERO);
    assert!(
        started_at.elapsed() < Duration::from_secs(2),
        "startup 429 Retry-After: 3600 must fail fast within startup_timeout"
    );
    assert_eq!(told, Some(Told::StartFailed));
}

#[test]
fn foreign_delegate_prevents_claim_and_state_transitions() {
    // 1. Claiming when another app already owns delegateId emits no issueUpdate.
    let claim_foreign = session_with_state(
        Some("surgeon-app"),
        "state-diagnostic",
        "Diagnostic Done",
        "started",
    );
    let mut cfg_claim = session_config(&claim_foreign.url);
    cfg_claim.claim = true;
    run_with(cfg_claim, Vec::new());
    assert!(
        updates(&claim_foreign).is_empty(),
        "foreign delegate must prevent claim from overwriting delegateId or stateId"
    );

    // 2. Mid-run handoff to another app prevents regressing state back to Diagnostic Done.
    let session = session_reply(
        json!({ "issue": issue_snap(None, "state-diagnostic", "Diagnostic Done", "started") }),
    );
    let handoff = StandIn::scripted(move |request, _| {
        let query = request.query();
        if query.starts_with("query Session") {
            return Some(session.clone());
        }
        query.contains("IssueCurrentState").then(|| {
            stand_in::reply(json!({ "issue": issue_snap(Some("surgeon-app"), "state-progress", "In Progress", "started") }))
        })
    });
    run_with(
        session_config(&handoff.url),
        vec![Job::TransitionState("Diagnostic Done".to_owned())],
    );
    assert!(
        updates(&handoff).is_empty(),
        "transition must not overwrite state once another app owns delegateId"
    );
}

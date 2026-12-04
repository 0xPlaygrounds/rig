//! The task that talks to Linear, on rig's tokio runtime: it signs in,
//! creates or attaches to the session, says it is working, claims the issue
//! when asked, then sends what the app queues, one request at a time, at
//! most one a second, and tells the app the prompts the webhook port hears
//! of. Consecutive passing activities are coalesced, a 429 is retried after
//! its `Retry-After`, a heartbeat keeps the session from going stale, and
//! every failure is a warning.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use async_channel::{Receiver, Sender};
use bevy_log::warn;
use rig_core::http_client::DynHttpClient;
use serde_json::Value;
use tokio::time::Instant;

use crate::SessionLink;
use crate::activity::{Activity, Redactor, head};
use crate::api::{Api, ApiError, Credentials, Seen, Session, authorization};
use crate::webhook::{Listener, Prompted};

#[cfg(test)]
mod tests;

/// How many times a rate-limited request is sent again.
const RETRIES: usize = 3;

/// The wait after a 429 that names none.
const RETRY_WAIT: Duration = Duration::from_secs(5);

/// Maximum total time Linear startup (token exchange, issue/session lookup)
/// may hold [`crate::LinearStarting`] before releasing `RunStart`.
pub(crate) const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a rate-limited request waits before trying again: honors the
/// server's `Retry-After` in full and never goes below `spacing`.
pub(crate) fn retry_delay(wait: Option<Duration>, spacing: Duration) -> Duration {
    wait.unwrap_or(RETRY_WAIT).max(spacing)
}

/// What the heartbeat says.
const STILL_WORKING: &str = "Still working…";

/// Enforces the minimum delay between two Linear API requests.
struct Pacer {
    spacing: Duration,
    last: Option<Instant>,
}

impl Pacer {
    fn new(spacing: Duration) -> Self {
        Self {
            spacing,
            last: None,
        }
    }

    /// Waits until the next request may go.
    async fn pace(&self) {
        if let Some(last) = self.last {
            tokio::time::sleep_until(last + self.spacing).await;
        }
    }

    /// Notes that a request just finished.
    fn mark(&mut self) {
        self.last = Some(Instant::now());
    }
}

/// The thought that goes as soon as the session is there when no model is
/// named yet.
pub(crate) const WORKING: &str = "Working on it.";

/// The opening thought once the session is there, naming `model` when known.
pub(crate) fn working_note(model: Option<&str>) -> String {
    match model.map(str::trim).filter(|model| !model.is_empty()) {
        Some(model) => format!("Working on it ({model})."),
        None => WORKING.to_owned(),
    }
}

/// One piece of work for the task, in the order queued.
#[derive(Debug)]
pub(crate) enum Job {
    /// Add an activity.
    Activity(Activity),
    /// Replace the plan.
    Plan {
        /// The serialized plan entries.
        plan: Value,
        /// Whether an external [`crate::SessionPlan`] owns this update.
        external: bool,
    },
    /// Add external links.
    Links(Vec<SessionLink>),
    /// Transition the issue to a named workflow state (case-insensitive).
    TransitionState(String),
    /// Send what came before, then end, telling `done`.
    Close(std::sync::mpsc::Sender<()>),
}

/// Who to send to and how.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    /// The GraphQL endpoint.
    pub(crate) api_url: String,
    /// How the requests are signed.
    pub(crate) credentials: Credentials,
    /// The session to create or attach to.
    pub(crate) target: Target,
    /// The plan as it starts, if there is one.
    pub(crate) plan: Option<Value>,
    /// Whether `plan` comes from [`crate::SessionPlan`].
    pub(crate) external_plan: bool,
    /// Whether the caller passed the initial prompt via `-p`, so a
    /// never-answered session's creation prompt is not told again.
    pub(crate) skip_creation_prompt: bool,
    /// The main agent's model at startup, when known.
    pub(crate) model: Option<String>,
    /// The quiet after which a heartbeat goes.
    pub(crate) heartbeat: Duration,
    /// The least time between two requests.
    pub(crate) spacing: Duration,
    /// Overall budget for [`start`] before failing startup.
    pub(crate) startup_timeout: Duration,
    /// The port that hears of the session's new prompts; `None` for none.
    pub(crate) listen: Option<Listen>,
    /// Whether the issue is delegated to the app and moved to started.
    pub(crate) claim: bool,
    /// Workflow state name to transition into on claim or resume (e.g. `"In Progress"`).
    pub(crate) started_state: Option<String>,
    /// Workflow state name to transition into when reporting `needs_input`
    /// (e.g. `"Waiting for Input"`).
    pub(crate) needs_input_state: Option<String>,
}

/// Where the webhooks of the session's prompts come in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Listen {
    /// The address to bind, such as `0.0.0.0:8787`.
    pub(crate) addr: String,
    /// The webhook's signing secret.
    pub(crate) secret: String,
}

/// The session a run shows on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// A new session on this issue (identifier or id).
    Issue(String),
    /// The session with this id, which exists, given to the run: its prompts
    /// that came after the session's last answer (response, error or
    /// question) are the run's request, and are told as it attaches.
    Session(String),
    /// The session with this id, which this rig session showed on before a
    /// reload: every prompt on it at attach time was told already.
    Saved(String),
}

/// What the task tells the app.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Told {
    /// The session is there.
    Started(Started),
    /// Starting or attaching to the session failed; nothing else will arrive.
    StartFailed,
    /// A person wrote `body` in the session.
    Prompt {
        body: String,
        /// The person's name.
        by: Option<String>,
    },
    /// A person asked the agent to stop.
    Stop {
        /// The person's name.
        by: Option<String>,
    },
}

/// What the task tells the app once the session is there.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Started {
    /// The agent session's id.
    pub(crate) id: String,
    /// Where a person sees the session.
    pub(crate) url: Option<String>,
    /// The issue's identifier, when known.
    pub(crate) issue: Option<String>,
    /// Whether the session already had a non-empty plan on Linear.
    pub(crate) has_plan: bool,
    /// Pre-fetched issue details, when returned.
    pub(crate) issue_details: Option<crate::api::IssueDetails>,
    /// Comment that initiated the session, when Linear attached one.
    pub(crate) source_comment: Option<crate::api::SourceComment>,
    /// Frozen prior elicitation body when attaching to a waiting session.
    pub(crate) last_elicitation: Option<String>,
    /// Exchanged client-credentials access token to add to `Linear.redactor`.
    pub(crate) exchanged_token: Option<String>,
}

/// The most non-ending activities kept ahead of [`Job::Close`], so the
/// closing outcome, plan and links always flush within `FLUSH_WAIT`.
const MAX_CLOSING_NOTES: usize = 20;

/// Drops from `queue` each passing activity a later passing activity
/// replaces before any lasting activity or the close comes, caps non-ending
/// activities ahead of [`Job::Close`] to [`MAX_CLOSING_NOTES`], keeps only
/// the last plan, and merges every queued link into the first links job.
pub(crate) fn coalesce(queue: &mut VecDeque<Job>) {
    let mut replaced = false;
    let mut later_plan = false;
    let mut keep = vec![true; queue.len()];
    for (at, job) in queue.iter().enumerate().rev() {
        match job {
            Job::Activity(activity) if activity.ephemeral() => {
                if replaced && let Some(keep) = keep.get_mut(at) {
                    *keep = false;
                }
                replaced = true;
            }
            Job::Activity(_) | Job::Close(_) => replaced = false,
            Job::Plan { .. } => {
                if later_plan && let Some(keep) = keep.get_mut(at) {
                    *keep = false;
                }
                later_plan = true;
            }
            Job::Links(_) | Job::TransitionState(_) => {}
        }
    }
    let mut kept = keep.into_iter();
    queue.retain(|_| kept.next().unwrap_or(true));
    let mut links = Vec::new();
    for job in queue.iter_mut() {
        if let Job::Links(more) = job {
            links.append(more);
        }
    }
    let mut first = true;
    queue.retain_mut(|job| match job {
        Job::Links(empty) if first && !links.is_empty() => {
            first = false;
            empty.append(&mut links);
            true
        }
        Job::Links(_) => false,
        _ => true,
    });
    if let Some(close_at) = queue.iter().position(|job| matches!(job, Job::Close(_))) {
        let non_ending = queue
            .iter()
            .take(close_at)
            .filter(|job| matches!(job, Job::Activity(act) if act.outcome().is_none()))
            .count();
        let mut drop_budget = non_ending.saturating_sub(MAX_CLOSING_NOTES);
        if drop_budget > 0 {
            let mut idx = 0usize;
            queue.retain(|job| {
                let before_close = idx < close_at;
                idx += 1;
                if before_close
                    && drop_budget > 0
                    && matches!(job, Job::Activity(act) if act.outcome().is_none())
                {
                    drop_budget -= 1;
                    false
                } else {
                    true
                }
            });
        }
    }
}

/// Sends `event` on `told` and wakes the headless app runner if present.
async fn tell_app(
    told: &Sender<Told>,
    wake: Option<&rig_harness::rig_ecs::tasks::Wake>,
    event: Told,
) {
    if told.send(event).await.is_ok()
        && let Some(wake) = wake
    {
        wake.wake();
    }
}

/// The task: opens the webhook port when asked, starts the session, tells
/// `told` so and the prompts no run answered yet, says it is working,
/// claims the issue when asked, and sends `jobs` until the close or until
/// the app is gone, telling `told` each new prompt the port hears of.
#[cfg(test)]
pub(crate) async fn run(
    config: Config,
    http: DynHttpClient,
    redactor: Redactor,
    jobs: Receiver<Job>,
    told: Sender<Told>,
) {
    run_with_wake(config, http, redactor, jobs, told, None).await;
}

/// Variant of [`run`] that wakes the headless ECS runner whenever an event is
/// pushed on `told`.
pub(crate) async fn run_with_wake(
    config: Config,
    http: DynHttpClient,
    redactor: Redactor,
    jobs: Receiver<Job>,
    told: Sender<Told>,
    wake: Option<rig_harness::rig_ecs::tasks::Wake>,
) {
    let (heard, prompts) = async_channel::unbounded();
    let listener = match &config.listen {
        Some(listen) => {
            match crate::webhook::listen(&listen.addr, listen.secret.clone(), heard).await {
                Ok(listener) => {
                    eprintln!(
                        "Linear webhooks: http://{}{}",
                        listener.addr,
                        crate::webhook::PATH
                    );
                    Some(listener)
                }
                Err(why) => {
                    warn!(
                        "Linear: the webhook port {} was not opened, so no prompt reaches the run: {why}",
                        listen.addr
                    );
                    None
                }
            }
        }
        None => None,
    };
    let (mut sender, unanswered, exchanged_token) = match start(&config, &http, &redactor).await {
        Ok(started) => started,
        Err(why) => {
            warn!("{}", redactor.text(&refused(&why)));
            tell_app(&told, wake.as_ref(), Told::StartFailed).await;
            // Nothing more is sent this run: answer the close, if one comes,
            // at once.
            while let Ok(job) = jobs.recv().await {
                if let Job::Close(done) = job {
                    done.send(()).ok();
                    return;
                }
            }
            return;
        }
    };
    let link = sender.session.url.clone();
    if let Some(url) = &link {
        eprintln!("Linear agent session: {url}");
    }
    tell_app(
        &told,
        wake.as_ref(),
        Told::Started(Started {
            id: sender.session.id.clone(),
            url: link,
            issue: sender.session.issue.clone(),
            has_plan: sender.session.has_plan,
            issue_details: sender.session.issue_details.clone(),
            source_comment: sender.session.source_comment.clone(),
            last_elicitation: sender.session.last_elicitation.clone(),
            exchanged_token,
        }),
    )
    .await;
    let has_unanswered_prompt = unanswered
        .iter()
        .any(|news| matches!(news, Told::Prompt { .. }));
    for news in unanswered {
        tell_app(&told, wake.as_ref(), news).await;
    }
    sender.pacer.pace().await;
    sender
        .send(Job::Activity(Activity::Note(working_note(
            config.model.as_deref(),
        ))))
        .await;
    if let Some(listener) = listener {
        sender.prompts = Some((listener, prompts));
    }
    let empty_plan = config
        .plan
        .as_ref()
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty);
    let send_initial_plan = match &config.target {
        Target::Issue(_) => !empty_plan,
        Target::Session(_) => match (config.external_plan, empty_plan) {
            (true, true) => sender.session.has_plan,
            (true, false) => true,
            (false, _) => !sender.session.has_plan && !empty_plan,
        },
        Target::Saved(_) => false,
    };
    if let Some(plan) = config.plan.clone()
        && send_initial_plan
    {
        sender.pacer.pace().await;
        sender
            .send(Job::Plan {
                plan,
                external: config.external_plan,
            })
            .await;
    }
    if config.claim {
        sender.claim().await;
    } else if has_unanswered_prompt {
        sender.resume_from_waiting(false).await;
    }
    sender
        .serve(jobs, config.heartbeat, &told, wake.as_ref())
        .await;
}

/// The warning for a session that could not start: Linear's own words when
/// it refused, which name a missing scope or an app not set up for agent
/// sessions.
pub(crate) fn refused(why: &ApiError) -> String {
    match why {
        ApiError::Reply(said) => format!(
            "Linear refused the agent session: {said}. Is the app configured for agent sessions?"
        ),
        why => format!("Linear: the agent session could not start: {why}"),
    }
}

/// Runs `call`, pacing before it and retrying on 429 up to [`RETRIES`] times.
async fn paced_retry<T, F, Fut>(pacer: &mut Pacer, mut call: F) -> Result<T, ApiError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, ApiError>>,
{
    let mut tries = 0;
    loop {
        pacer.pace().await;
        let result = call().await;
        pacer.mark();
        match result {
            Err(ApiError::RateLimited(wait)) if tries < RETRIES => {
                tries += 1;
                tokio::time::sleep(retry_delay(wait, pacer.spacing)).await;
            }
            other => return other,
        }
    }
}

/// Runs `call`, pacing and retrying on 429 only while remaining within
/// `deadline`: if the requested wait would exceed `deadline`, returns the error
/// at once so Linear startup does not stall `Starting` indefinitely.
async fn paced_retry_until<T, F, Fut>(
    pacer: &mut Pacer,
    deadline: Instant,
    mut call: F,
) -> Result<T, ApiError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, ApiError>>,
{
    let mut tries = 0;
    loop {
        if Instant::now() >= deadline {
            return Err(ApiError::Timeout);
        }
        let result = tokio::time::timeout_at(deadline, async {
            pacer.pace().await;
            call().await
        })
        .await;
        pacer.mark();
        let result = match result {
            Ok(inner) => inner,
            Err(_) => return Err(ApiError::Timeout),
        };
        match result {
            Err(ApiError::RateLimited(wait)) if tries < RETRIES => {
                let delay = retry_delay(wait, pacer.spacing);
                if Instant::now() + delay >= deadline {
                    return Err(ApiError::RateLimited(wait));
                }
                tries += 1;
                tokio::time::sleep(delay).await;
            }
            other => return other,
        }
    }
}

/// Signs in and creates or attaches to the session, pacing every request
/// and honoring 429 `Retry-After` up to `config.startup_timeout`: the task,
/// what the session's prompts no run answered yet tell, and any exchanged
/// client-credentials access token.
async fn start(
    config: &Config,
    http: &DynHttpClient,
    redactor: &Redactor,
) -> Result<(Connected, Vec<Told>, Option<String>), ApiError> {
    let mut pacer = Pacer::new(config.spacing);
    let deadline = Instant::now() + config.startup_timeout;
    let (token, exchanged_token) = match &config.credentials {
        Credentials::Token(token) => (token.clone(), None),
        Credentials::Client { id, secret, scope } => {
            let token_url = crate::api::token_url(&config.api_url);
            let token = paced_retry_until(&mut pacer, deadline, || {
                Api::exchange(http, &token_url, id, secret, scope)
            })
            .await?;
            (token.clone(), Some(token))
        }
    };
    let api = Api::new(http.clone(), config.api_url.clone(), authorization(&token));
    let session = match &config.target {
        Target::Issue(issue) => {
            let details = paced_retry_until(&mut pacer, deadline, || api.issue(issue)).await?;
            let identifier = (!details.identifier.is_empty()).then(|| details.identifier.clone());
            let mut created = paced_retry_until(&mut pacer, deadline, || {
                api.create_session_on_issue(&details.id, identifier.clone())
            })
            .await?;
            created.issue_details = Some(details);
            created
        }
        Target::Session(id) | Target::Saved(id) => {
            paced_retry_until(&mut pacer, deadline, || api.session(id)).await?
        }
    };
    let mut redactor = redactor.clone();
    redactor.add(token);
    let catch_up = matches!(config.target, Target::Session(_));
    let keep_existing_plan = matches!(config.target, Target::Session(_)) && session.has_plan;
    let (inbox, unanswered) = Inbox::attach(&session, catch_up, config.skip_creation_prompt);
    let connected = Connected {
        api,
        session,
        keep_existing_plan,
        redactor,
        pacer,
        claim: config.claim,
        started_state: config.started_state.clone(),
        needs_input_state: config.needs_input_state.clone(),
        last_write: None,
        last_action: None,
        ended: false,
        inbox,
        prompts: None,
    };
    Ok((connected, unanswered, exchanged_token))
}

/// What the task knows of the session's prompts, to tell each new one
/// once.
#[derive(Debug)]
struct Inbox {
    /// The session's id.
    session: String,
    /// The ids of the prompts already known (including those present at
    /// attachment).
    seen: HashSet<String>,
    /// Whether prompts are still told: a stop ends that.
    open: bool,
    /// Whether a prompt of another session came, so the next one warns no
    /// more.
    strayed: bool,
}

impl Inbox {
    /// The inbox of `session`, which knows the prompts on it at attach
    /// time, and what those no run answered yet tell when `catch_up`.
    fn attach(session: &Session, catch_up: bool, skip_creation_prompt: bool) -> (Self, Vec<Told>) {
        let mut inbox = Self {
            session: session.id.clone(),
            seen: HashSet::new(),
            open: true,
            strayed: false,
        };
        let told = (session
            .unanswered(catch_up, skip_creation_prompt)
            .into_iter())
        .filter_map(|seen| inbox.take(seen))
        .collect();
        (inbox.seen).extend(session.initial_prompts.iter().map(|seen| seen.id.clone()));
        (inbox, told)
    }

    /// What `prompted` tells, when it is a new prompt of the session.
    fn receive(&mut self, prompted: Prompted) -> Option<Told> {
        if prompted.session != self.session {
            if !std::mem::replace(&mut self.strayed, true) {
                warn!(
                    "Linear: a webhook for the agent session {} reached the run of {}",
                    prompted.session, self.session
                );
            }
            return None;
        }
        self.take(prompted.seen)
    }

    /// What `seen` tells, unless it is known already, it is an app's, it is
    /// blank, or a stop came before it.
    fn take(&mut self, seen: Seen) -> Option<Told> {
        if !self.seen.insert(seen.id.clone()) || !self.open {
            return None;
        }
        let told = match (seen.stop, seen.from_app, seen.prompt) {
            (true, _, _) => Told::Stop { by: seen.by },
            (false, false, Some(body)) if !body.trim().is_empty() => Told::Prompt {
                body: body.trim().to_owned(),
                by: seen.by,
            },
            _ => return None,
        };
        self.open = !matches!(told, Told::Stop { .. });
        Some(told)
    }
}

/// The next prompt `prompts` hears of; never without a port.
async fn next(prompts: Option<&Receiver<Prompted>>) -> Option<Prompted> {
    match prompts {
        Some(prompts) => prompts.recv().await.ok(),
        None => std::future::pending().await,
    }
}

/// Which workflow status a state transition targets.
enum StateTarget<'a> {
    Named(&'a str),
    Started(Option<&'a str>),
}

/// The task once the session is there.
struct Connected {
    api: Api,
    session: Session,
    /// Whether static `[linear] plan` updates must not overwrite an
    /// existing remote plan on the attached session.
    keep_existing_plan: bool,
    redactor: Redactor,
    pacer: Pacer,
    claim: bool,
    started_state: Option<String>,
    needs_input_state: Option<String>,
    /// When the last request that adds to the session went, for the
    /// heartbeat.
    last_write: Option<Instant>,
    /// The last tool call sent, for the heartbeat.
    last_action: Option<String>,
    /// Whether the last activity sent ended the run, so no heartbeat goes.
    ended: bool,
    /// The prompts of the session already known.
    inbox: Inbox,
    /// The webhook port and the prompts it hears of, when it is open.
    prompts: Option<(Listener, Receiver<Prompted>)>,
}

impl Connected {
    /// Sends the jobs as they come, until the close, telling `told` the
    /// new prompts as the webhook port hears of them.
    async fn serve(
        &mut self,
        jobs: Receiver<Job>,
        heartbeat: Duration,
        told: &Sender<Told>,
        wake: Option<&rig_harness::rig_ecs::tasks::Wake>,
    ) {
        let mut queue = VecDeque::new();
        loop {
            while let Ok(job) = jobs.try_recv() {
                queue.push_back(job);
            }
            self.tell_heard(told, wake).await;
            coalesce(&mut queue);
            if matches!(queue.front(), Some(Job::Close(_))) {
                if let Some(Job::Close(done)) = queue.pop_front() {
                    done.send(()).ok();
                }
                return;
            }
            if queue.is_empty() {
                let quiet = self
                    .last_write
                    .map_or(heartbeat, |last| heartbeat.saturating_sub(last.elapsed()));
                let heard = self.prompts.as_ref().map(|(_, prompts)| prompts.clone());
                tokio::select! {
                    waited = tokio::time::timeout(quiet, jobs.recv()) => match waited {
                        Ok(Ok(job)) => queue.push_back(job),
                        Ok(Err(_)) => return,
                        Err(_) if self.ended => self.last_write = Some(Instant::now()),
                        Err(_) => queue.push_back(Job::Activity(self.heartbeat())),
                    },
                    Some(prompted) = next(heard.as_ref()) => {
                        if let Some(news) = self.inbox.receive(prompted) {
                            let is_prompt = matches!(news, Told::Prompt { .. });
                            tell_app(told, wake, news).await;
                            if is_prompt {
                                self.resume_from_waiting(true).await;
                            }
                        }
                    }
                }
                continue;
            }
            self.pacer.pace().await;
            while let Ok(job) = jobs.try_recv() {
                queue.push_back(job);
            }
            coalesce(&mut queue);
            let Some(job) = queue.pop_front() else {
                continue;
            };
            if let Job::Close(done) = job {
                done.send(()).ok();
                return;
            }
            self.send(job).await;
        }
    }

    /// Tells `told` the new prompts the webhook port heard of so far.
    async fn tell_heard(
        &mut self,
        told: &Sender<Told>,
        wake: Option<&rig_harness::rig_ecs::tasks::Wake>,
    ) {
        let Some(prompts) = self.prompts.as_ref().map(|(_, prompts)| prompts.clone()) else {
            return;
        };
        while let Ok(prompted) = prompts.try_recv() {
            if let Some(news) = self.inbox.receive(prompted) {
                let is_prompt = matches!(news, Told::Prompt { .. });
                tell_app(told, wake, news).await;
                if is_prompt {
                    self.resume_from_waiting(true).await;
                }
            }
        }
    }

    /// Delegates the session's issue to the app when it has no delegate,
    /// and moves it to the target started state unless an automation left it in
    /// triage or it is already in a review/terminal state. A failure warns.
    async fn claim(&mut self) {
        let Some(issue) = self.session.issue_id.clone() else {
            return;
        };
        let used_prefetched = self
            .session
            .issue_details
            .as_ref()
            .is_some_and(|d| d.viewer_id.is_some() && !d.team_states.is_empty());
        let input = if used_prefetched {
            self.session.issue_details.as_ref().and_then(|details| {
                details.claim_input(self.started_state.as_deref(), self.session.human_creator)
            })
        } else {
            let state = paced_retry(&mut self.pacer, || self.api.issue_state(&issue)).await;
            match state {
                Ok(state) => state.claim(),
                Err(why) => {
                    warn!(
                        "Linear: the issue was not claimed: {}",
                        self.redactor.text(&why.to_string())
                    );
                    return;
                }
            }
        };
        if let Some(input) = input {
            let updated = paced_retry(&mut self.pacer, || {
                self.api.update_issue(&issue, input.clone())
            })
            .await;
            match updated {
                Ok(()) => {
                    if let Some(details) = &mut self.session.issue_details {
                        if let Some(delegate_id) = input.get("delegateId").and_then(Value::as_str) {
                            details.delegate_id = Some(delegate_id.to_owned());
                        }
                        if let Some(state_id) = input.get("stateId").and_then(Value::as_str) {
                            details.state_id = Some(state_id.to_owned());
                            if let Some(matched) =
                                details.team_states.iter().find(|s| s.id == state_id)
                            {
                                details.state_name = Some(matched.name.clone());
                                details.state_type = (!matched.state_type.is_empty())
                                    .then(|| matched.state_type.clone());
                            } else if let Some(name) = &self.started_state {
                                details.state_name = Some(name.clone());
                                details.state_type = Some("started".to_owned());
                            }
                        }
                    }
                }
                Err(why) => warn!(
                    "Linear: the issue was not claimed: {}",
                    self.redactor.text(&why.to_string())
                ),
            }
        }
    }

    /// Loads missing issue/team metadata or refreshes only the issue's current
    /// mutable workflow state from Linear before evaluating a state change.
    async fn ensure_issue_state(&mut self, issue_id: &str, refresh: bool) -> bool {
        if self
            .session
            .issue_details
            .as_ref()
            .is_none_or(|d| d.team_states.is_empty())
        {
            match paced_retry(&mut self.pacer, || self.api.issue(issue_id)).await {
                Ok(details) => {
                    self.session.issue_details = Some(details);
                    return true;
                }
                Err(why) => {
                    warn!(
                        "Linear: could not fetch team states for state transition: {}",
                        self.redactor.text(&why.to_string())
                    );
                    return false;
                }
            }
        }
        if !refresh {
            return true;
        }
        match paced_retry(&mut self.pacer, || self.api.issue_current_state(issue_id)).await {
            Ok(current) => {
                if let Some(details) = &mut self.session.issue_details {
                    details.state_id = current.id;
                    details.state_name = current.name;
                    details.state_type = current.state_type;
                }
                true
            }
            Err(why) => {
                warn!(
                    "Linear: could not refresh issue state before transition: {}",
                    self.redactor.text(&why.to_string())
                );
                false
            }
        }
    }

    /// Moves the issue out of `"Waiting for Input"` (or configured
    /// `needs_input_state`) back to `started_state` (or the team's first
    /// started state) when a human replies.
    async fn resume_from_waiting(&mut self, refresh: bool) {
        if !self.claim && self.started_state.is_none() && self.needs_input_state.is_none() {
            return;
        }
        let Some(issue_id) = self.session.issue_id.clone() else {
            return;
        };
        if !self.ensure_issue_state(&issue_id, refresh).await {
            return;
        }
        let waiting = self
            .needs_input_state
            .as_deref()
            .unwrap_or("Waiting for Input");
        let is_waiting = self.session.issue_details.as_ref().is_some_and(|details| {
            details
                .state_name
                .as_deref()
                .is_some_and(|name| name.trim().eq_ignore_ascii_case(waiting.trim()))
        });
        if is_waiting {
            let started = self.started_state.clone();
            self.transition_issue_state(StateTarget::Started(started.as_deref()), false)
                .await;
        }
    }

    /// Transitions the issue to `target` unless it is already there or in a
    /// review/terminal workflow status. Refreshes current mutable issue state
    /// when `refresh` is set so concurrent moves to `In Review`/`Done` win.
    async fn transition_issue_state(&mut self, target: StateTarget<'_>, refresh: bool) {
        let Some(issue_id) = self.session.issue_id.clone() else {
            return;
        };
        if !self.ensure_issue_state(&issue_id, refresh).await {
            return;
        }
        let Some(details) = &self.session.issue_details else {
            return;
        };
        if crate::api::is_terminal_or_review(
            details.state_name.as_deref(),
            details.state_type.as_deref(),
        ) {
            return;
        }
        let matched = match target {
            StateTarget::Named(target_name) => {
                let matched = details
                    .team_states
                    .iter()
                    .find(|s| s.name.trim().eq_ignore_ascii_case(target_name.trim()))
                    .cloned();
                if matched.is_none() {
                    warn!("Linear: workflow state {target_name:?} not found on team");
                }
                matched
            }
            StateTarget::Started(wanted) => {
                crate::api::resolve_started_state_id(&details.team_states, wanted).and_then(|id| {
                    details
                        .team_states
                        .iter()
                        .find(|state| state.id == id)
                        .cloned()
                })
            }
        };
        let Some(matched) = matched else {
            return;
        };
        let already = details.state_id.as_deref() == Some(matched.id.as_str())
            || details
                .state_name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(matched.name.trim()));
        if already {
            return;
        }
        let updated = paced_retry(&mut self.pacer, || {
            self.api
                .update_issue(&issue_id, serde_json::json!({ "stateId": matched.id }))
        })
        .await;
        match updated {
            Ok(()) => {
                if let Some(details) = &mut self.session.issue_details {
                    details.state_id = Some(matched.id);
                    details.state_name = Some(matched.name);
                    details.state_type =
                        (!matched.state_type.is_empty()).then_some(matched.state_type);
                }
            }
            Err(why) => warn!(
                "Linear: workflow state transition to {:?} failed: {}",
                matched.name,
                self.redactor.text(&why.to_string())
            ),
        }
    }

    /// The heartbeat: still working, and the last tool call if any.
    fn heartbeat(&self) -> Activity {
        Activity::Passing(match &self.last_action {
            Some(action) => format!("{STILL_WORKING} Last: {action}"),
            None => STILL_WORKING.to_owned(),
        })
    }

    /// Sends `job`, again after each 429 up to [`RETRIES`] times; warns
    /// when it fails.
    async fn send(&mut self, job: Job) {
        if let Job::TransitionState(target_name) = job {
            self.transition_issue_state(StateTarget::Named(&target_name), true)
                .await;
            return;
        }
        let job = match job {
            Job::Activity(activity) => Job::Activity(self.redactor.activity(activity)),
            Job::Links(mut links) => {
                for link in &mut links {
                    let label = self.redactor.text(&link.label);
                    let url = self.redactor.text(&link.url);
                    link.label = rig_basics::redact::scrub(&label).into_owned();
                    link.url = rig_basics::redact::scrub(&url).into_owned();
                }
                Job::Links(links)
            }
            Job::Plan { mut plan, external } => {
                if self.keep_existing_plan && !external {
                    return;
                }
                self.redactor.json(&mut plan);
                Job::Plan { plan, external }
            }
            job => job,
        };
        let mut tries = 0;
        loop {
            let sent = match &job {
                Job::Activity(activity) => {
                    self.api.create_activity(&self.session.id, activity).await
                }
                Job::Plan { plan, .. } => {
                    self.api
                        .update_session(&self.session.id, Some(plan), &[])
                        .await
                }
                Job::Links(links) => self.api.update_session(&self.session.id, None, links).await,
                Job::TransitionState(_) | Job::Close(_) => Ok(()),
            };
            self.pacer.mark();
            self.last_write = self.pacer.last;
            match sent {
                Err(ApiError::RateLimited(wait)) if tries < RETRIES => {
                    tries += 1;
                    tokio::time::sleep(retry_delay(wait, self.pacer.spacing)).await;
                }
                Err(why) => {
                    warn!(
                        "Linear: a request failed: {}",
                        self.redactor.text(&why.to_string())
                    );
                    return;
                }
                Ok(()) => break,
            }
        }
        if let Job::Activity(activity) = &job {
            self.ended = activity.outcome().is_some();
            if let Activity::Action {
                action, parameter, ..
            } = activity
            {
                self.last_action = Some(head(&format!("{action} {parameter}"), 200));
            }
        }
    }
}

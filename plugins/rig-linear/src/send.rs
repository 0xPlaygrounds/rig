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
use rig_harness::rig_ecs::tasks::Wake;
use serde_json::Value;
use tokio::time::Instant;

use crate::SessionLink;
use crate::activity::{Activity, Redactor, head};
use crate::api::{
    Api, ApiError, Credentials, IssueDetails, Mutation, Seen, Session, authorization,
};
use crate::webhook::Prompted;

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
    deadline: Option<Instant>,
}

impl Pacer {
    /// Waits until the next request may go.
    async fn pace(&self) {
        if let Some(last) = self.last {
            tokio::time::sleep_until(last + self.spacing).await;
        }
    }

    async fn write(&mut self, api: &Api, mutation: Mutation) -> Result<(), ApiError> {
        self.request(|| api.mutate(&mutation)).await.map(drop)
    }

    /// Only a 429 permits a retry. Startup covers both pacing and the call.
    async fn request<T, Fut>(&mut self, mut call: impl FnMut() -> Fut) -> Result<T, ApiError>
    where
        Fut: std::future::Future<Output = Result<T, ApiError>>,
    {
        let mut retries = RETRIES;
        loop {
            let attempt = async {
                self.pace().await;
                call().await
            };
            let result = match self.deadline {
                Some(limit) if Instant::now() >= limit => return Err(ApiError::Timeout),
                Some(limit) => tokio::time::timeout_at(limit, attempt)
                    .await
                    .unwrap_or(Err(ApiError::Timeout)),
                None => attempt.await,
            };
            self.last = Some(Instant::now());
            match result {
                Err(ApiError::RateLimited(wait)) if retries > 0 => {
                    let delay = retry_delay(wait, self.spacing);
                    if self
                        .deadline
                        .is_some_and(|limit| Instant::now() + delay >= limit)
                    {
                        return Err(ApiError::RateLimited(wait));
                    }
                    retries -= 1;
                    tokio::time::sleep(delay).await;
                }
                other => return other,
            }
        }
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

/// Initial plan supplied at startup, either static `[linear] plan` or
/// owned by another plugin via [`crate::SessionPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum InitialPlan {
    Static(Value),
    External(Value),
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
    pub(crate) plan: Option<InitialPlan>,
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
    /// Whether to pre-fetch full issue context at startup.
    pub(crate) prefetch_issue: bool,
    /// Whether the issue is delegated to the app and moved to started.
    pub(crate) claim: bool,
    /// Workflow state name to transition into on claim or resume (e.g. `"In Progress"`).
    pub(crate) started_state: Option<String>,
    /// Workflow state name to transition into when reporting `needs_input`
    /// (e.g. `"Needs Input"`).
    pub(crate) needs_input_state: Option<String>,
    /// Workflow state names that automated claim, resume, or outcome
    /// transitions must never overwrite (case-insensitive).
    pub(crate) protected_states: Vec<String>,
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
    let close = queue.iter().position(|job| matches!(job, Job::Close(_)));
    let mut remaining = MAX_CLOSING_NOTES;
    let mut passing = false;
    let mut plan = false;
    let mut links = Vec::new();
    for job in queue.iter_mut() {
        if let Job::Links(more) = job {
            links.append(more);
        }
    }
    // Work backwards so the budget only counts surviving notes. A lasting
    // activity separates passing runs even when it exceeds the budget.
    let mut keep = Vec::with_capacity(queue.len());
    for (index, job) in queue.iter().enumerate().rev() {
        keep.push(match job {
            Job::Activity(activity) => {
                let replaced = passing && activity.ephemeral();
                passing = activity.ephemeral();
                if replaced {
                    false
                } else if close.is_some_and(|end| index < end) && activity.outcome().is_none() {
                    let allowed = remaining > 0;
                    remaining = remaining.saturating_sub(1);
                    allowed
                } else {
                    true
                }
            }
            Job::Close(_) => {
                passing = false;
                true
            }
            Job::Plan { .. } => !std::mem::replace(&mut plan, true),
            Job::Links(_) | Job::TransitionState(_) => true,
        });
    }
    queue.retain_mut(|job| {
        if !keep.pop().unwrap_or(true) {
            return false;
        }
        if let Job::Links(empty) = job {
            empty.append(&mut links);
            return !empty.is_empty();
        }
        true
    });
}

/// Sends `event` on `told` and wakes the headless app runner if present.
async fn tell_app(told: &Sender<Told>, wake: Option<&Wake>, event: Told) {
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
    mut config: Config,
    http: DynHttpClient,
    redactor: Redactor,
    jobs: Receiver<Job>,
    told: Sender<Told>,
    wake: Option<Wake>,
) {
    let (heard, prompts) = async_channel::unbounded();
    let plan = config.plan.take();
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
    let (mut sender, started, unanswered) = match start(&config, &http, &redactor).await {
        Ok(started) => started,
        Err(why) => {
            warn!("{}", redactor.text(&refused(&why)));
            tell_app(&told, wake.as_ref(), Told::StartFailed).await;
            // Nothing more is sent this run: fail pending follow-ups and answer
            // the close, if one comes, at once.
            while let Ok(job) = jobs.recv().await {
                if let Job::Close(done) = job {
                    done.send(()).ok();
                    return;
                }
            }
            return;
        }
    };
    if let Some(url) = &started.url {
        eprintln!("Linear agent session: {url}");
    }
    let has_plan = started.has_plan;
    tell_app(&told, wake.as_ref(), Told::Started(started)).await;
    let has_unanswered_prompt = unanswered
        .iter()
        .any(|news| matches!(news, Told::Prompt { .. }));
    for news in unanswered {
        tell_app(&told, wake.as_ref(), news).await;
    }
    sender
        .send(Job::Activity(Activity::Note(working_note(
            config.model.as_deref(),
        ))))
        .await;
    if let Some(initial) = plan {
        let (plan, external) = match initial {
            InitialPlan::External(plan) => (plan, true),
            InitialPlan::Static(plan) => (plan, false),
        };
        let empty = plan.as_array().is_some_and(Vec::is_empty);
        let send = match config.target {
            Target::Issue(_) => !empty,
            Target::Session(_) if external => !empty || has_plan,
            Target::Session(_) => !empty && !has_plan,
            Target::Saved(_) => false,
        };
        if send {
            sender.send(Job::Plan { plan, external }).await;
        }
    }
    if config.claim
        && let Err(why) = sender.claim().await
    {
        warn!(
            "Linear: the issue was not claimed: {}",
            sender.redactor.text(&why.to_string())
        );
    }
    if has_unanswered_prompt {
        sender.transition_issue_state(StateTarget::Resume).await;
    }
    sender
        .serve(
            jobs,
            listener.as_ref().map(|_| &prompts),
            &told,
            wake.as_ref(),
        )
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

/// Signs in and creates or attaches to the session, pacing every request
/// and honoring 429 `Retry-After` up to `config.startup_timeout`: the task,
/// the opening event and any unanswered prompts, oldest first.
async fn start<'a>(
    config: &'a Config,
    http: &DynHttpClient,
    redactor: &Redactor,
) -> Result<(Connected<'a>, Started, Vec<Told>), ApiError> {
    let mut pacer = Pacer {
        spacing: config.spacing,
        last: None,
        deadline: Some(Instant::now() + config.startup_timeout),
    };
    let (token, exchanged_token) = match &config.credentials {
        Credentials::Token(token) => (token.clone(), None),
        Credentials::Client { id, secret, scope } => {
            let token_url = crate::api::token_url(&config.api_url);
            let token = pacer
                .request(|| Api::exchange(http, &token_url, id, secret, scope))
                .await?;
            (token.clone(), Some(token))
        }
    };
    let api = Api::new(http.clone(), config.api_url.clone(), authorization(&token));
    let mut session = match &config.target {
        Target::Issue(issue) => {
            let details = pacer
                .request(|| api.issue(issue, config.prefetch_issue))
                .await?;
            let identifier = (!details.identifier.is_empty()).then(|| details.identifier.clone());
            let mut created = pacer
                .request(|| api.create_session_on_issue(&details.id, identifier.clone()))
                .await?;
            created.issue_details = Some(details);
            created
        }
        Target::Session(id) | Target::Saved(id) => {
            pacer
                .request(|| api.session(id, config.prefetch_issue))
                .await?
        }
    };
    let mut redactor = redactor.clone();
    redactor.add(token);
    pacer.deadline = None;
    let catch_up = matches!(config.target, Target::Session(_));
    let (inbox, unanswered) = Inbox::attach(&mut session, catch_up, config.skip_creation_prompt);
    // Only these two fields survive a refresh. The prompt snapshot belongs to the app.
    let mut workflow = IssueDetails::default();
    if let Some(details) = &session.issue_details {
        workflow.viewer_id.clone_from(&details.viewer_id);
        workflow.team_states.clone_from(&details.team_states);
    }
    let connected = Connected {
        api,
        config,
        issue_id: session.issue_id,
        workflow,
        keep_existing_plan: catch_up && session.has_plan,
        redactor,
        pacer,
        last_write: None,
        last_action: None,
        ended: false,
        inbox,
    };
    let started = Started {
        id: session.id,
        url: session.url,
        issue: session.issue,
        has_plan: session.has_plan,
        issue_details: session.issue_details,
        source_comment: session.source_comment,
        last_elicitation: session.last_elicitation,
        exchanged_token,
    };
    Ok((connected, started, unanswered))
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
    fn attach(
        session: &mut Session,
        catch_up: bool,
        skip_creation_prompt: bool,
    ) -> (Self, Vec<Told>) {
        let mut inbox = Self {
            session: session.id.clone(),
            seen: HashSet::new(),
            open: true,
            strayed: false,
        };
        let after = session
            .answered_at
            .as_ref()
            .or_else(|| session.created_at.as_ref().filter(|_| skip_creation_prompt));
        // Mark older IDs only after catch-up, so a duplicate outside the
        // window cannot hide an unanswered prompt.
        let (mut prompts, older): (Vec<_>, Vec<_>) = std::mem::take(&mut session.initial_prompts)
            .into_iter()
            .partition(|seen| catch_up && after.is_none_or(|at| seen.created_at > *at));
        prompts.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        let told = prompts
            .into_iter()
            .filter_map(|seen| inbox.take(seen))
            .collect();
        inbox.seen.extend(older.into_iter().map(|seen| seen.id));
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
        if !self.seen.insert(seen.id) || !self.open {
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

/// Which workflow status a state transition targets.
enum StateTarget<'a> {
    Named(&'a str),
    Resume,
}

/// The task once the session is there.
struct Connected<'a> {
    api: Api,
    config: &'a Config,
    issue_id: Option<String>,
    workflow: IssueDetails,
    /// Whether static `[linear] plan` updates must not overwrite an
    /// existing remote plan on the attached session.
    keep_existing_plan: bool,
    redactor: Redactor,
    pacer: Pacer,
    /// When the last request that adds to the session went, for the
    /// heartbeat.
    last_write: Option<Instant>,
    /// The last tool call sent, for the heartbeat.
    last_action: Option<String>,
    /// Whether the last activity sent ended the run, so no heartbeat goes.
    ended: bool,
    /// The prompts of the session already known.
    inbox: Inbox,
}

impl Connected<'_> {
    /// Sends the jobs as they come, until the close, telling `told` the
    /// new prompts as the webhook port hears of them.
    async fn serve(
        &mut self,
        jobs: Receiver<Job>,
        prompts: Option<&Receiver<Prompted>>,
        told: &Sender<Told>,
        wake: Option<&Wake>,
    ) {
        let heartbeat = self.config.heartbeat;
        let mut queue = VecDeque::new();
        loop {
            queue.extend(std::iter::from_fn(|| jobs.try_recv().ok()));
            if let Some(prompts) = prompts {
                while let Ok(prompted) = prompts.try_recv() {
                    self.heard(prompted, told, wake).await;
                }
            }
            coalesce(&mut queue);
            if queue.is_empty() {
                let quiet = self
                    .last_write
                    .map_or(heartbeat, |last| heartbeat.saturating_sub(last.elapsed()));
                tokio::select! {
                    waited = tokio::time::timeout(quiet, jobs.recv()) => match waited {
                        Ok(Ok(job)) => queue.push_back(job),
                        Ok(Err(_)) => return,
                        Err(_) if self.ended => self.last_write = Some(Instant::now()),
                        Err(_) => queue.push_back(Job::Activity(self.heartbeat())),
                    },
                    Some(prompted) = async { prompts?.recv().await.ok() } => self.heard(prompted, told, wake).await,
                }
                continue;
            }
            if !matches!(queue.front(), Some(Job::Close(_))) {
                self.pacer.pace().await;
                queue.extend(std::iter::from_fn(|| jobs.try_recv().ok()));
                coalesce(&mut queue);
            }
            match queue.pop_front() {
                Some(Job::Close(done)) => {
                    done.send(()).ok();
                    return;
                }
                Some(job) => self.send(job).await,
                None => continue,
            }
        }
    }

    async fn heard(&mut self, prompted: Prompted, told: &Sender<Told>, wake: Option<&Wake>) {
        if let Some(news) = self.inbox.receive(prompted) {
            let resume = matches!(news, Told::Prompt { .. });
            tell_app(told, wake, news).await;
            if resume {
                self.transition_issue_state(StateTarget::Resume).await;
            }
        }
    }

    /// Delegates the session's issue to the app when it has no delegate,
    /// and moves it to the target started state unless already in a
    /// protected or terminal state, each request retried after 429 up to
    /// [`RETRIES`] times.
    async fn claim(&mut self) -> Result<(), ApiError> {
        let Some(issue) = self.issue_id.clone() else {
            return Ok(());
        };
        self.refresh_issue_state(&issue).await?;
        let Some(input) = self.workflow.claim_input(
            self.config.started_state.as_deref(),
            &self.config.protected_states,
        ) else {
            return Ok(());
        };
        self.pacer
            .write(&self.api, Mutation::issue(&issue, input))
            .await
    }

    /// Always reread mutable state before a decision. A successful update is
    /// not evidence of the issue's state at the next transition.
    async fn refresh_issue_state(&mut self, issue_id: &str) -> Result<(), ApiError> {
        let details = &mut self.workflow;
        if details.viewer_id.is_none() || details.team_states.is_empty() {
            *details = self
                .pacer
                .request(|| self.api.issue(issue_id, false))
                .await?;
        } else {
            let current = self
                .pacer
                .request(|| self.api.issue_current_state(issue_id))
                .await?;
            details.delegate_id = current.delegate_id;
            details.state_id = current.id;
            details.state_name = current.name;
            details.state_type = current.state_type;
        }
        Ok(())
    }

    /// Refreshes the issue and changes its state if the target and guards allow it.
    async fn transition_issue_state(&mut self, target: StateTarget<'_>) {
        let waiting = self.config.needs_input_state.as_deref().map(str::trim);
        if matches!(target, StateTarget::Resume) && waiting.is_none() {
            return;
        }
        let Some(issue_id) = self.issue_id.clone() else {
            return;
        };
        if let Err(why) = self.refresh_issue_state(&issue_id).await {
            warn!(
                "Linear: could not refresh issue state before transition: {}",
                self.redactor.text(&why.to_string())
            );
            return;
        }
        let details = &self.workflow;
        if let (Some(viewer), Some(delegate)) = (&details.viewer_id, &details.delegate_id)
            && delegate != viewer
        {
            return;
        }
        if crate::api::is_terminal_or_protected(
            details.state_name.as_deref(),
            details.state_type.as_deref(),
            &self.config.protected_states,
        ) {
            return;
        }
        let matched = match target {
            StateTarget::Named(target_name) => {
                let matched = details
                    .team_states
                    .iter()
                    .find(|s| s.name.trim().eq_ignore_ascii_case(target_name.trim()));
                if matched.is_none() {
                    warn!("Linear: workflow state {target_name:?} not found on team");
                }
                matched
            }
            StateTarget::Resume => {
                let Some(waiting) = waiting else {
                    return;
                };
                if !details
                    .state_name
                    .as_deref()
                    .is_some_and(|name| name.trim().eq_ignore_ascii_case(waiting))
                {
                    return;
                }
                crate::api::resolve_started_state_id(
                    &details.team_states,
                    self.config.started_state.as_deref(),
                    &self.config.protected_states,
                    Some(waiting),
                )
                .and_then(|id| details.team_states.iter().find(|state| state.id == id))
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
        let input = serde_json::json!({ "stateId": matched.id });
        if let Err(why) = self
            .pacer
            .write(&self.api, Mutation::issue(&issue_id, input))
            .await
        {
            warn!(
                "Linear: workflow state transition to {:?} failed: {}",
                matched.name,
                self.redactor.text(&why.to_string())
            );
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
        let session = &self.inbox.session;
        let (mutation, activity) = match job {
            Job::Activity(activity) => {
                let activity = self.redactor.activity(activity);
                (Mutation::activity(session, &activity), Some(activity))
            }
            Job::Plan { mut plan, external } => {
                if self.keep_existing_plan && !external {
                    return;
                }
                self.redactor.json(&mut plan);
                (Mutation::plan(session, plan), None)
            }
            Job::Links(mut links) => {
                for link in &mut links {
                    link.label = self.redactor.text(&link.label);
                    link.url = self.redactor.text(&link.url);
                }
                (Mutation::links(session, &links), None)
            }
            Job::TransitionState(name) => {
                self.transition_issue_state(StateTarget::Named(&name)).await;
                return;
            }
            Job::Close(_) => return,
        };
        let sent = self.pacer.write(&self.api, mutation).await;
        self.last_write = self.pacer.last;
        if let Err(why) = sent {
            warn!(
                "Linear: a request failed: {}",
                self.redactor.text(&why.to_string())
            );
        } else if let Some(activity) = activity {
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

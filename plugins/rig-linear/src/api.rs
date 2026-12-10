//! Linear's GraphQL API, as far as the plugin calls it: the client
//! credentials exchange, the issue and its claim, the agent session, the
//! prompts on it at attach time, and the activities it adds.

use std::time::Duration;

use rig_core::http_client::{
    Bytes, DEFAULT_ERROR_BODY_LIMIT, DynHttpClient, HttpClientExt, Request, RequestBody,
    StatusCode, read_all, read_bounded,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::SessionLink;
use crate::activity::Activity;

/// How long one request may take.
pub(crate) const TIMEOUT: Duration = Duration::from_secs(10);

/// Why a request to Linear failed.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ApiError {
    /// The request could not be sent, or its reply not read.
    #[error("{0}")]
    Http(#[from] rig_core::http_client::Error),
    /// No reply within [`TIMEOUT`].
    #[error("no reply within {} s", TIMEOUT.as_secs())]
    Timeout,
    /// Linear limits the rate: wait this long, when it said.
    #[error("rate limited")]
    RateLimited(Option<Duration>),
    /// A reply other than a success.
    #[error("HTTP {status}: {body}")]
    Status {
        /// The status.
        status: StatusCode,
        /// The start of the body.
        body: String,
    },
    /// The reply is not what was asked for, or names GraphQL errors.
    #[error("{0}")]
    Reply(String),
}

/// How the plugin signs its requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Credentials {
    /// An access token: an OAuth token, an app token or a personal API key.
    Token(String),
    /// An OAuth application's client credentials, exchanged for an app
    /// token once.
    Client {
        /// The client id.
        id: String,
        /// The client secret.
        secret: String,
        /// The scopes asked for, comma-separated.
        scope: String,
    },
}

/// The value of the `Authorization` header for `token`: a personal API key
/// (`lin_api_…`) as it is, any other token as a bearer token.
pub(crate) fn authorization(token: &str) -> String {
    match token.starts_with("lin_api_") {
        true => token.to_owned(),
        false => format!("Bearer {token}"),
    }
}

/// The OAuth token endpoint beside the GraphQL endpoint `api_url`: the
/// same origin, at `/oauth/token`.
pub(crate) fn token_url(api_url: &str) -> String {
    let after_scheme = api_url.find("://").map_or(0, |at| at + 3);
    let origin = match api_url.get(after_scheme..).and_then(|rest| rest.find('/')) {
        Some(path) => api_url.get(..after_scheme + path).unwrap_or(api_url),
        None => api_url,
    };
    format!("{origin}/oauth/token")
}

/// Current workflow status and delegate snapshot for an issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CurrentIssueState {
    pub(crate) id: Option<String>,
    pub(crate) name: Option<String>,
    pub(crate) state_type: Option<String>,
    pub(crate) delegate_id: Option<String>,
}

/// One workflow state of the issue's team.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TeamState {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) state_type: String,
    pub(crate) position: f64,
}

/// One issue relation or linked sub-issue on the current Linear issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LinkedIssue {
    pub(crate) relation: String,
    pub(crate) identifier: String,
    pub(crate) title: String,
    pub(crate) url: String,
    pub(crate) state_name: Option<String>,
}

/// An attachment on a Linear issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IssueAttachment {
    pub(crate) title: String,
    pub(crate) url: String,
    pub(crate) source_type: Option<String>,
}

/// A comment on a Linear issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IssueComment {
    pub(crate) id: String,
    pub(crate) created_at: String,
    pub(crate) author: String,
    pub(crate) body: String,
}

/// The comment that triggered an agent session, if any.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SourceComment {
    pub(crate) id: String,
    pub(crate) author: String,
    pub(crate) body: String,
}

/// Pre-fetched Linear issue context and team workflow metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct IssueDetails {
    pub(crate) id: String,
    pub(crate) identifier: String,
    pub(crate) url: String,
    pub(crate) title: String,
    pub(crate) description: Option<String>,
    pub(crate) branch_name: Option<String>,
    pub(crate) state_id: Option<String>,
    pub(crate) state_name: Option<String>,
    pub(crate) state_type: Option<String>,
    pub(crate) priority_label: Option<String>,
    pub(crate) assignee_name: Option<String>,
    pub(crate) parent: Option<(String, String)>,
    pub(crate) project_id: Option<String>,
    pub(crate) project_name: Option<String>,
    pub(crate) labels: Vec<String>,
    pub(crate) attachments: Vec<IssueAttachment>,
    pub(crate) comments: Vec<IssueComment>,
    pub(crate) comments_has_next_page: bool,
    pub(crate) linked_issues: Vec<LinkedIssue>,
    pub(crate) viewer_id: Option<String>,
    pub(crate) delegate_id: Option<String>,
    pub(crate) team_id: Option<String>,
    pub(crate) team_states: Vec<TeamState>,
}

/// Whether a state name or Linear state type represents a completed/canceled
/// state or one of the caller-configured protected workflow states that
/// automated transitions must not overwrite.
pub(crate) fn is_terminal_or_protected(
    state_name: Option<&str>,
    state_type: Option<&str>,
    protected_states: &[String],
) -> bool {
    let terminal_type = state_type.is_some_and(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("completed")
            || t.eq_ignore_ascii_case("canceled")
            || t.eq_ignore_ascii_case("duplicate")
    });
    let protected_name = state_name.is_some_and(|n| {
        let trimmed = n.trim();
        !trimmed.is_empty()
            && protected_states
                .iter()
                .any(|p| p.trim().eq_ignore_ascii_case(trimmed))
    });
    terminal_type || protected_name
}

/// Finds a team state id matching `target` by trimmed ASCII case-insensitive name.
pub(crate) fn resolve_state_id<'a>(states: &'a [TeamState], target: &str) -> Option<&'a str> {
    let target = target.trim();
    if target.is_empty() {
        return None;
    }
    states
        .iter()
        .find(|state| state.name.trim().eq_ignore_ascii_case(target))
        .map(|state| state.id.as_str())
}

/// Resolves the target "started" state id by name first, then falling back to
/// the lowest-position `started` state that is neither protected nor excluded.
pub(crate) fn resolve_started_state_id<'a>(
    states: &'a [TeamState],
    wanted: Option<&str>,
    protected_states: &[String],
    excluded_name: Option<&str>,
) -> Option<&'a str> {
    if let Some(id) = wanted.and_then(|name| resolve_state_id(states, name)) {
        return Some(id);
    }
    states
        .iter()
        .filter(|state| {
            (state.state_type.is_empty() || state.state_type.eq_ignore_ascii_case("started"))
                && !excluded_name.is_some_and(|name| state.name.trim().eq_ignore_ascii_case(name))
                && !is_terminal_or_protected(
                    Some(&state.name),
                    Some(&state.state_type),
                    protected_states,
                )
        })
        .min_by(|a, b| a.position.total_cmp(&b.position))
        .map(|state| state.id.as_str())
}

impl IssueDetails {
    /// Builds the `IssueUpdateInput` to claim this issue, or `None` if nothing
    /// should change. Never steals or transitions an issue already delegated to
    /// a different app/user. When `started_state` is configured, non-terminal,
    /// non-protected issues move to `started_state`; when `started_state` is
    /// unset, issues already in a `started` state type stay untouched.
    pub(crate) fn claim_input(
        &self,
        started_state: Option<&str>,
        protected_states: &[String],
    ) -> Option<Value> {
        let viewer = self.viewer_id.as_deref()?;
        if self.delegate_id.as_deref().is_some_and(|d| d != viewer) {
            return None;
        }
        let mut input = serde_json::Map::new();
        if self.delegate_id.is_none() {
            input.insert("delegateId".to_owned(), Value::from(viewer));
        }
        let terminal_or_protected = is_terminal_or_protected(
            self.state_name.as_deref(),
            self.state_type.as_deref(),
            protected_states,
        );
        let is_started_type = self
            .state_type
            .as_deref()
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("started"));
        let allow_from_current =
            !terminal_or_protected && (started_state.is_some() || !is_started_type);
        if allow_from_current
            && let Some(target_id) =
                resolve_started_state_id(&self.team_states, started_state, protected_states, None)
        {
            let already_target = self.state_id.as_deref() == Some(target_id)
                || started_state.is_some_and(|wanted| {
                    self.state_name
                        .as_deref()
                        .is_some_and(|name| name.trim().eq_ignore_ascii_case(wanted.trim()))
                });
            if !already_target {
                input.insert("stateId".to_owned(), Value::from(target_id));
            }
        }
        (!input.is_empty()).then_some(Value::Object(input))
    }
}

/// A session on an issue, once created or attached to.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Session {
    /// The agent session's id.
    pub(crate) id: String,
    /// When Linear created the session, when Linear said.
    pub(crate) created_at: Option<String>,
    /// Where a person sees it, when Linear said.
    pub(crate) url: Option<String>,
    /// Whether the session already has a non-empty plan on Linear.
    pub(crate) has_plan: bool,
    /// The issue's identifier, such as `ENG-123`, when known.
    pub(crate) issue: Option<String>,
    /// The issue's id, when known.
    pub(crate) issue_id: Option<String>,
    /// Issue details and team workflow states, when returned.
    pub(crate) issue_details: Option<IssueDetails>,
    /// The comment that initiated this session, when Linear attached one.
    pub(crate) source_comment: Option<SourceComment>,
    /// The prompts already on the session at attach time.
    pub(crate) initial_prompts: Vec<Seen>,
    /// When the session last got an answer (a response, an error or a
    /// question), as Linear writes it; `None` when it never did or was just
    /// created.
    pub(crate) answered_at: Option<String>,
    /// Body of the most recent unanswered/latest elicitation if the latest
    /// answer activity was an elicitation.
    pub(crate) last_elicitation: Option<String>,
}

impl Session {
    /// The prompts on the session at attach time that no run answered yet,
    /// oldest first: those after its last answer, such as a follow-up on a
    /// session a webhook created. When `skip_creation_prompt` holds on a
    /// never-answered session (because the front already has the triggering
    /// request from `-p` or stdin), the session's creation prompt is left
    /// out while any later prompt sent while the run started is still told.
    /// None when not `catch_up`.
    pub(crate) fn unanswered(&self, catch_up: bool, skip_creation_prompt: bool) -> Vec<Seen> {
        if !catch_up {
            return Vec::new();
        }
        let mut unanswered: Vec<Seen> = (self.initial_prompts.iter())
            .filter(|seen| {
                (self.answered_at.as_ref()).is_none_or(|answered| seen.created_at > *answered)
            })
            .cloned()
            .collect();
        unanswered.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        if skip_creation_prompt
            && self.answered_at.is_none()
            && let Some(created_at) = &self.created_at
        {
            unanswered.retain(|seen| seen.created_at > *created_at);
        }
        unanswered
    }
}

/// The API at one endpoint, signed one way.
#[derive(Clone)]
pub(crate) struct Api {
    http: DynHttpClient,
    url: String,
    authorization: String,
}

impl Api {
    /// The API at `url`, with `authorization` as the header's value.
    pub(crate) fn new(http: DynHttpClient, url: String, authorization: String) -> Self {
        Self {
            http,
            url,
            authorization,
        }
    }

    /// Exchanges an application's client credentials at `token_url` for an
    /// app token.
    pub(crate) async fn exchange(
        http: &DynHttpClient,
        token_url: &str,
        id: &str,
        secret: &str,
        scope: &str,
    ) -> Result<String, ApiError> {
        let form = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("grant_type", "client_credentials")
            .append_pair("client_id", id)
            .append_pair("client_secret", secret)
            .append_pair("scope", scope)
            .finish();
        let request = Request::post(token_url)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(Bytes::from(form))
            .map_err(rig_core::http_client::Error::from)?;
        let reply = send(http, request).await?;
        #[derive(Deserialize)]
        struct Token {
            access_token: String,
        }
        serde_json::from_slice::<Token>(&reply)
            .map(|token| token.access_token)
            .map_err(|_| ApiError::Reply("the token endpoint sent no access_token".to_owned()))
    }

    /// Runs `query` with `variables` and gives its `data`.
    async fn graphql(&self, query: &str, variables: Value) -> Result<Value, ApiError> {
        let body = json!({ "query": query, "variables": variables });
        let request = Request::post(self.url.as_str())
            .header("content-type", "application/json")
            .header("authorization", self.authorization.as_str())
            .body(Bytes::from(body.to_string()))
            .map_err(rig_core::http_client::Error::from)?;
        let reply = send(&self.http, request).await?;
        let mut reply: Value = serde_json::from_slice(&reply)
            .map_err(|_| ApiError::Reply("the reply is not JSON".to_owned()))?;
        if let Some(errors) = reply.get("errors").and_then(Value::as_array)
            && !errors.is_empty()
        {
            let said: Vec<&str> = errors
                .iter()
                .filter_map(|error| error.get("message").and_then(Value::as_str))
                .collect();
            return Err(ApiError::Reply(said.join("; ")));
        }
        Ok(reply.get_mut("data").map(Value::take).unwrap_or_default())
    }

    /// Runs a mutation `field` and checks its `success`.
    async fn mutate(&self, field: &str, query: &str, variables: Value) -> Result<Value, ApiError> {
        let mut data = self.graphql(query, variables).await?;
        let payload = data.get_mut(field).map(Value::take).unwrap_or_default();
        match payload.get("success").and_then(Value::as_bool) {
            Some(true) => Ok(payload),
            _ => Err(ApiError::Reply(format!("{field} did not succeed"))),
        }
    }

    /// Looks up the issue `issue` (an identifier such as `ENG-123` or its id)
    /// and fetches its workflow states (plus full details when `prefetch` is
    /// true).
    pub(crate) async fn issue(
        &self,
        issue: &str,
        prefetch: bool,
    ) -> Result<IssueDetails, ApiError> {
        let fields = if prefetch {
            ISSUE_FIELDS
        } else {
            ISSUE_STATE_FIELDS
        };
        let data = self
            .graphql(
                &format!(
                    "query Issue($id: String!) {{ viewer {{ id }} issue(id: $id) {{ {fields} }} }}"
                ),
                json!({ "id": issue }),
            )
            .await?;
        let parsed: WireIssueQuery = serde_json::from_value(data)
            .map_err(|why| ApiError::Reply(format!("invalid issue reply: {why}")))?;
        let viewer_id = parsed.viewer.and_then(|v| non_empty(v.id));
        parsed
            .issue
            .and_then(|found| found.into_details(viewer_id.as_deref()))
            .ok_or_else(|| ApiError::Reply(format!("no issue {issue}")))
    }

    /// Refreshes only the issue's current workflow state (`id`, `name`, `type`)
    /// and `delegate` id.
    pub(crate) async fn issue_current_state(
        &self,
        issue: &str,
    ) -> Result<CurrentIssueState, ApiError> {
        let data = self
            .graphql(
                "query IssueCurrentState($id: String!) { issue(id: $id) { id delegate { id } state { id name type } } }",
                json!({ "id": issue }),
            )
            .await?;
        let parsed: WireIssueQuery = serde_json::from_value(data)
            .map_err(|why| ApiError::Reply(format!("invalid issue state reply: {why}")))?;
        let Some(found) = parsed.issue else {
            return Err(ApiError::Reply(format!("no issue {issue}")));
        };
        Ok(CurrentIssueState {
            id: found.state.as_ref().and_then(|s| non_empty(s.id.clone())),
            name: found.state.as_ref().and_then(|s| non_empty(s.name.clone())),
            state_type: found.state.and_then(|s| non_empty(s.kind)),
            delegate_id: found.delegate.and_then(|d| non_empty(d.id)),
        })
    }

    /// Creates an agent session on the issue with id `issue_id`, reading any
    /// synthetic initial prompt Linear creates with it.
    pub(crate) async fn create_session_on_issue(
        &self,
        issue_id: &str,
        identifier: Option<String>,
    ) -> Result<Session, ApiError> {
        let payload = self
            .mutate(
                "agentSessionCreateOnIssue",
                &format!(
                    "mutation CreateSession($issueId: String!) {{ \
                     agentSessionCreateOnIssue(input: {{ issueId: $issueId }}) \
                     {{ success agentSession {{ id url activities(first: {PAGE}, filter: {{ type: \
                     {{ eq: \"prompt\" }} }}) {{ nodes {{ {PROMPT} }} }} }} }} }}"
                ),
                json!({ "issueId": issue_id }),
            )
            .await?;
        let session = payload.get("agentSession").unwrap_or(&Value::Null);
        let Some(id) = session.get("id").and_then(Value::as_str) else {
            return Err(ApiError::Reply("the created session has no id".to_owned()));
        };
        Ok(Session {
            id: id.to_owned(),
            created_at: None,
            url: text(session, "/url"),
            has_plan: false,
            issue: identifier,
            issue_id: Some(issue_id.to_owned()),
            issue_details: None,
            source_comment: None,
            initial_prompts: initial_prompts(session),
            answered_at: None,
            last_elicitation: None,
        })
    }

    /// The agent session `id`, which exists already: its link, its issue's
    /// details/states, the prompts already on it at attach time, and when it
    /// last got an answer.
    pub(crate) async fn session(&self, id: &str, prefetch: bool) -> Result<Session, ApiError> {
        let fields = if prefetch {
            ISSUE_FIELDS
        } else {
            ISSUE_STATE_FIELDS
        };
        let data = self
            .graphql(
                &format!(
                    "query Session($id: String!) {{ viewer {{ id }} agentSession(id: $id) {{ \
                     id createdAt url plan \
                     sourceComment {{ id body user {{ name }} externalUser {{ name }} }} \
                     issue {{ {fields} }} \
                     activities(first: {PAGE}, filter: {{ type: {{ eq: \"prompt\" }} }}) {{ nodes {{ {PROMPT} }} }} \
                     answers: activities(first: 1, filter: {{ type: {{ in: [\"response\", \"error\", \"elicitation\"] }} }}) {{ \
                     nodes {{ createdAt content {{ __typename ... on AgentActivityElicitationContent {{ body }} }} }} }} }} }}"
                ),
                json!({ "id": id }),
            )
            .await?;
        let parsed: WireSessionQuery = serde_json::from_value(data)
            .map_err(|why| ApiError::Reply(format!("invalid agent session reply: {why}")))?;
        let viewer_id = parsed.viewer.and_then(|v| non_empty(v.id));
        let Some(session) = parsed.agent_session else {
            return Err(ApiError::Reply(format!("no agent session {id}")));
        };
        Ok(session.into_session(id, viewer_id.as_deref()))
    }

    /// Replaces the session's plan with `plan`, when given, and adds
    /// `links` to its external links.
    pub(crate) async fn update_session(
        &self,
        session: &str,
        plan: Option<&Value>,
        links: &[SessionLink],
    ) -> Result<(), ApiError> {
        // The links are written into the query as literals: a JSON string is
        // a GraphQL string, so no input type needs naming.
        let added = links
            .iter()
            .map(|link| {
                format!(
                    "{{ url: {}, label: {} }}",
                    Value::from(link.url.as_str()),
                    Value::from(link.label.as_str())
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let mut declared = "$id: String!";
        let mut input = Vec::new();
        if plan.is_some() {
            declared = "$id: String!, $plan: JSONObject";
            input.push("plan: $plan".to_owned());
        }
        if !links.is_empty() {
            input.push(format!("addedExternalUrls: [{added}]"));
        }
        if input.is_empty() {
            return Ok(());
        }
        let query = format!(
            "mutation UpdateSession({declared}) {{ \
             agentSessionUpdate(id: $id, input: {{ {} }}) {{ success }} }}",
            input.join(", ")
        );
        let mut variables = json!({ "id": session });
        if let (Some(plan), Some(variables)) = (plan, variables.as_object_mut()) {
            variables.insert("plan".to_owned(), plan.clone());
        }
        self.mutate("agentSessionUpdate", &query, variables)
            .await
            .map(drop)
    }

    /// Adds `activity` to the session: passing when it is, and a question
    /// that offers answers with the `select` signal.
    pub(crate) async fn create_activity(
        &self,
        session: &str,
        activity: &Activity,
    ) -> Result<(), ApiError> {
        let mut declared = vec!["$id: String!", "$content: JSONObject!"];
        let mut input = vec!["agentSessionId: $id", "content: $content"];
        let mut variables = serde_json::Map::new();
        variables.insert("id".to_owned(), Value::from(session));
        variables.insert("content".to_owned(), activity.json());
        if activity.ephemeral() {
            declared.push("$ephemeral: Boolean");
            input.push("ephemeral: $ephemeral");
            variables.insert("ephemeral".to_owned(), Value::Bool(true));
        }
        if let Some(metadata) = activity.select() {
            declared.push("$signal: AgentActivitySignal, $signalMetadata: JSONObject");
            input.push("signal: $signal, signalMetadata: $signalMetadata");
            variables.insert("signal".to_owned(), Value::from("select"));
            variables.insert("signalMetadata".to_owned(), metadata);
        }
        let query = format!(
            "mutation CreateActivity({}) {{ agentActivityCreate(input: {{ {} }}) {{ success }} }}",
            declared.join(", "),
            input.join(", ")
        );
        self.mutate("agentActivityCreate", &query, Value::Object(variables))
            .await
            .map(drop)
    }

    /// Updates the issue `issue` (its id) with `input`, an
    /// `IssueUpdateInput`.
    pub(crate) async fn update_issue(&self, issue: &str, input: Value) -> Result<(), ApiError> {
        self.mutate(
            "issueUpdate",
            "mutation Claim($id: String!, $input: IssueUpdateInput!) { \
             issueUpdate(id: $id, input: $input) { success } }",
            json!({ "id": issue, "input": input }),
        )
        .await
        .map(drop)
    }
}

/// Whether a session's `plan` field already holds a non-empty plan on Linear.
pub(crate) fn has_plan(plan: Option<&Value>) -> bool {
    match plan {
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => map
            .get("entries")
            .and_then(Value::as_array)
            .map_or(!map.is_empty(), |entries| !entries.is_empty()),
        _ => false,
    }
}

/// The prompts already on `session`.
fn initial_prompts(session: &Value) -> Vec<Seen> {
    initial_prompts_nodes(session.pointer("/activities/nodes"))
}

fn initial_prompts_nodes(nodes: Option<&Value>) -> Vec<Seen> {
    nodes
        .and_then(Value::as_array)
        .map(|nodes| nodes.iter().filter_map(Seen::read).collect())
        .unwrap_or_default()
}

/// How many prompts the attach reads.
const PAGE: usize = 50;

/// Fields selected for pre-fetching an issue in both `query Issue` and
/// `query Session`.
pub(crate) const ISSUE_FIELDS: &str = "id identifier url title description branchName priorityLabel \
    delegate { id } state { id name type } assignee { name } \
    parent { identifier title } project { id name } \
    labels(first: 20) { nodes { name } } \
    attachments(first: 20) { nodes { title url sourceType } } \
    comments(first: 50) { pageInfo { hasNextPage } nodes { id createdAt body \
    user { name displayName app } externalUser { name } } } \
    children(first: 25) { nodes { identifier title url state { name type } } } \
    relations(first: 25) { nodes { type relatedIssue { identifier title url state { name type } } } } \
    inverseRelations(first: 25) { nodes { type issue { identifier title url state { name type } } } } \
    team { id states { nodes { id name type position } } }";

/// Minimal issue fields selected when `prefetch_issue` is disabled.
pub(crate) const ISSUE_STATE_FIELDS: &str = "id identifier delegate { id } state { id name type } \
    team { id states { nodes { id name type position } } }";

fn non_empty(value: Option<String>) -> Option<String> {
    value.filter(|s| !s.is_empty())
}

fn wire_author_name(user: Option<&WireActor>, external_user: Option<&WireActor>) -> String {
    user.and_then(|u| u.display_name.as_deref())
        .or_else(|| user.and_then(|u| u.name.as_deref()))
        .or_else(|| external_user.and_then(|u| u.name.as_deref()))
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("Unknown")
        .to_owned()
}

#[derive(Deserialize, Default)]
struct WireId {
    #[serde(default)]
    id: Option<String>,
}

#[derive(Deserialize, Default)]
struct WireNamed {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireActor {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    display_name: Option<String>,
}

#[derive(Deserialize, Default)]
struct WireState {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    position: Option<f64>,
}

#[derive(Deserialize, Default)]
struct WireParent {
    #[serde(default)]
    identifier: Option<String>,
    #[serde(default)]
    title: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireAttachment {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    source_type: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireComment {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    user: Option<WireActor>,
    #[serde(default)]
    external_user: Option<WireActor>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WirePageInfo {
    #[serde(default)]
    has_next_page: Option<bool>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireComments {
    #[serde(default)]
    page_info: Option<WirePageInfo>,
    #[serde(default)]
    nodes: Option<Vec<WireComment>>,
}

#[derive(Deserialize, Default)]
struct WireNodes<T> {
    #[serde(default)]
    nodes: Option<Vec<T>>,
}

#[derive(Deserialize, Default)]
struct WireLinkedNode {
    #[serde(default)]
    identifier: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    state: Option<WireNamed>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireRelation {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    related_issue: Option<WireLinkedNode>,
    #[serde(default)]
    issue: Option<WireLinkedNode>,
}

#[derive(Deserialize, Default)]
struct WireTeam {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    states: Option<WireNodes<WireState>>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireIssueQuery {
    #[serde(default)]
    viewer: Option<WireId>,
    #[serde(default)]
    issue: Option<WireIssue>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireIssue {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    identifier: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    branch_name: Option<String>,
    #[serde(default)]
    priority_label: Option<String>,
    #[serde(default)]
    delegate: Option<WireId>,
    #[serde(default)]
    state: Option<WireState>,
    #[serde(default)]
    assignee: Option<WireActor>,
    #[serde(default)]
    parent: Option<WireParent>,
    #[serde(default)]
    project: Option<WireNamed>,
    #[serde(default)]
    labels: Option<WireNodes<WireNamed>>,
    #[serde(default)]
    attachments: Option<WireNodes<WireAttachment>>,
    #[serde(default)]
    comments: Option<WireComments>,
    #[serde(default)]
    children: Option<WireNodes<WireLinkedNode>>,
    #[serde(default)]
    relations: Option<WireNodes<WireRelation>>,
    #[serde(default)]
    inverse_relations: Option<WireNodes<WireRelation>>,
    #[serde(default)]
    team: Option<WireTeam>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireSourceComment {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    user: Option<WireActor>,
    #[serde(default)]
    external_user: Option<WireActor>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireAnswer {
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    content: Option<WireAnswerContent>,
}

#[derive(Deserialize, Default)]
struct WireAnswerContent {
    #[serde(rename = "__typename", default)]
    kind: Option<String>,
    #[serde(default)]
    body: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireSessionQuery {
    #[serde(default)]
    viewer: Option<WireId>,
    #[serde(default)]
    agent_session: Option<WireSession>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct WireSession {
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    plan: Option<Value>,
    #[serde(default)]
    source_comment: Option<WireSourceComment>,
    #[serde(default)]
    issue: Option<WireIssue>,
    #[serde(default)]
    activities: Option<Value>,
    #[serde(default)]
    answers: Option<WireNodes<WireAnswer>>,
}

impl WireSession {
    fn into_session(self, id: &str, viewer_id: Option<&str>) -> Session {
        let fallback_issue = self
            .issue
            .as_ref()
            .and_then(|issue| non_empty(issue.identifier.clone()));
        let fallback_issue_id = self.issue.as_ref().and_then(|issue| issue.id.clone());
        let issue_details = self.issue.and_then(|found| found.into_details(viewer_id));
        let source_comment = self.source_comment.and_then(|comment| {
            Some(SourceComment {
                id: comment.id?,
                author: wire_author_name(comment.user.as_ref(), comment.external_user.as_ref()),
                body: comment.body?,
            })
        });
        let latest_answer = self
            .answers
            .as_ref()
            .and_then(|answers| answers.nodes.as_ref())
            .and_then(|nodes| nodes.first());
        let last_elicitation = latest_answer
            .and_then(|node| node.content.as_ref())
            .filter(|content| content.kind.as_deref() == Some("AgentActivityElicitationContent"))
            .and_then(|content| content.body.clone());
        Session {
            id: id.to_owned(),
            created_at: self.created_at,
            url: self.url,
            has_plan: has_plan(self.plan.as_ref()),
            issue: issue_details
                .as_ref()
                .and_then(|d| (!d.identifier.is_empty()).then(|| d.identifier.clone()))
                .or(fallback_issue),
            issue_id: issue_details
                .as_ref()
                .map(|d| d.id.clone())
                .or(fallback_issue_id),
            issue_details,
            source_comment,
            initial_prompts: initial_prompts_nodes(
                self.activities.as_ref().and_then(|a| a.get("nodes")),
            ),
            answered_at: latest_answer.and_then(|node| node.created_at.clone()),
            last_elicitation,
        }
    }
}

impl WireIssue {
    fn into_details(self, viewer_id: Option<&str>) -> Option<IssueDetails> {
        let id = non_empty(self.id)?;
        let parent = self.parent.and_then(|parent| {
            let ident = non_empty(parent.identifier)?;
            Some((ident, non_empty(parent.title).unwrap_or_default()))
        });
        let labels = self
            .labels
            .and_then(|c| c.nodes)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|label| non_empty(label.name))
            .collect();
        let attachments = self
            .attachments
            .and_then(|c| c.nodes)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|att| {
                let url = att.url?;
                let title = non_empty(att.title).unwrap_or_else(|| url.clone());
                Some(IssueAttachment {
                    title,
                    url,
                    source_type: non_empty(att.source_type),
                })
            })
            .collect();
        let comments_has_next_page = self
            .comments
            .as_ref()
            .and_then(|c| c.page_info.as_ref())
            .and_then(|p| p.has_next_page)
            .unwrap_or(false);
        let mut comments: Vec<IssueComment> = self
            .comments
            .and_then(|c| c.nodes)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|comment| {
                let cid = comment.id?;
                let body = comment.body?;
                if body
                    .trim_start()
                    .starts_with("This thread is for an agent session")
                {
                    return None;
                }
                Some(IssueComment {
                    id: cid,
                    created_at: comment.created_at.unwrap_or_default(),
                    author: wire_author_name(comment.user.as_ref(), comment.external_user.as_ref()),
                    body,
                })
            })
            .collect();
        comments.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });

        let linked_issues = collect_linked_issues(
            self.children.and_then(|c| c.nodes),
            self.relations.and_then(|r| r.nodes),
            self.inverse_relations.and_then(|r| r.nodes),
        );

        let (team_id, team_states) = match self.team {
            Some(team) => (
                non_empty(team.id),
                team.states
                    .and_then(|s| s.nodes)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|state| {
                        Some(TeamState {
                            id: state.id?,
                            name: state.name.unwrap_or_default(),
                            state_type: state.kind.unwrap_or_default(),
                            position: state.position.unwrap_or(0.0),
                        })
                    })
                    .collect(),
            ),
            None => (None, Vec::new()),
        };

        Some(IssueDetails {
            id,
            identifier: non_empty(self.identifier).unwrap_or_default(),
            url: non_empty(self.url).unwrap_or_default(),
            title: non_empty(self.title).unwrap_or_default(),
            description: non_empty(self.description),
            branch_name: non_empty(self.branch_name),
            state_id: self.state.as_ref().and_then(|s| non_empty(s.id.clone())),
            state_name: self.state.as_ref().and_then(|s| non_empty(s.name.clone())),
            state_type: self.state.and_then(|s| non_empty(s.kind)),
            priority_label: non_empty(self.priority_label),
            assignee_name: self.assignee.and_then(|a| non_empty(a.name)),
            parent,
            project_id: self.project.as_ref().and_then(|p| non_empty(p.id.clone())),
            project_name: self.project.and_then(|p| non_empty(p.name)),
            labels,
            attachments,
            comments,
            comments_has_next_page,
            linked_issues,
            viewer_id: viewer_id.filter(|v| !v.is_empty()).map(str::to_owned),
            delegate_id: self.delegate.and_then(|d| non_empty(d.id)),
            team_id,
            team_states,
        })
    }
}

fn collect_linked_issues(
    children: Option<Vec<WireLinkedNode>>,
    relations: Option<Vec<WireRelation>>,
    inverse_relations: Option<Vec<WireRelation>>,
) -> Vec<LinkedIssue> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |relation: &str, node: WireLinkedNode| {
        let Some(identifier) = non_empty(node.identifier) else {
            return;
        };
        if !seen.insert(identifier.clone()) {
            return;
        }
        out.push(LinkedIssue {
            relation: relation.to_owned(),
            identifier,
            title: node.title.unwrap_or_default(),
            url: node.url.unwrap_or_default(),
            state_name: node.state.and_then(|s| non_empty(s.name)),
        });
    };
    for child in children.unwrap_or_default() {
        push("sub-issue", child);
    }
    for rel in relations.unwrap_or_default() {
        if let Some(other) = rel.related_issue {
            let kind = match rel.kind.as_deref().unwrap_or("related") {
                "blocks" => "blocks",
                "duplicate" => "duplicate of",
                "related" => "related to",
                other_kind => other_kind,
            };
            push(kind, other);
        }
    }
    for rel in inverse_relations.unwrap_or_default() {
        if let Some(other) = rel.issue {
            let kind = match rel.kind.as_deref().unwrap_or("related") {
                "blocks" => "blocked by",
                "duplicate" => "duplicated by",
                "related" => "related to",
                other_kind => other_kind,
            };
            push(kind, other);
        }
    }
    out
}

/// What the attach reads of each prompt.
const PROMPT: &str = "id createdAt signal user { name app } content { __typename \
... on AgentActivityPromptContent { body } }";

/// One prompt of a session, as far as the plugin reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Seen {
    pub(crate) id: String,
    /// When it was created, as Linear writes it (ISO 8601, UTC).
    pub(crate) created_at: String,
    /// Its body; `None` for any other activity.
    pub(crate) prompt: Option<String>,
    /// Whether it has the `stop` signal.
    pub(crate) stop: bool,
    /// Its author's name.
    pub(crate) by: Option<String>,
    /// Whether the author is an OAuth application (such as Linear's synthetic
    /// `"Work on …"` prompt on proactive session creation).
    pub(crate) from_app: bool,
}

impl Seen {
    /// The activity `node` with the body `prompt`; `None` when it has no id.
    pub(crate) fn of(node: &Value, prompt: Option<String>) -> Option<Self> {
        Some(Self {
            id: text(node, "/id")?,
            created_at: text(node, "/createdAt").unwrap_or_default(),
            prompt,
            stop: text(node, "/signal").as_deref() == Some("stop"),
            by: text(node, "/user/name"),
            from_app: (node.pointer("/user/app").and_then(Value::as_bool)).unwrap_or(false),
        })
    }

    /// A prompt node as the attach query reads it, which names when it was
    /// created.
    fn read(node: &Value) -> Option<Self> {
        node.pointer("/createdAt")?.as_str()?;
        let typename = text(node, "/content/__typename");
        let prompt = typename.as_deref() == Some("AgentActivityPromptContent");
        Self::of(
            node,
            prompt.then(|| text(node, "/content/body").unwrap_or_default()),
        )
    }
}

/// The string at the JSON pointer `at` in `value`.
pub(crate) fn text(value: &Value, at: &str) -> Option<String> {
    value.pointer(at).and_then(Value::as_str).map(str::to_owned)
}

/// Sends `request` within [`TIMEOUT`] and reads its body: a 429 is
/// [`ApiError::RateLimited`] with its `Retry-After` in seconds.
async fn send(http: &DynHttpClient, request: Request<Bytes>) -> Result<Bytes, ApiError> {
    let exchange = async {
        let response = http.send(request.map(RequestBody::Bytes)).await?;
        let (reply, body) = response.into_parts();
        if reply.status.is_success() {
            return Ok(read_all(body).await?);
        }
        let read = read_bounded(body, DEFAULT_ERROR_BODY_LIMIT).await;
        let text = match read.failure {
            Some(error) if read.bytes.is_empty() => {
                format!("failed to read error response body: {error}")
            }
            _ => String::from_utf8_lossy(&read.bytes).into_owned(),
        };
        Err(failed(reply.status, &reply.headers, &text))
    };
    tokio::time::timeout(TIMEOUT, exchange)
        .await
        .unwrap_or(Err(ApiError::Timeout))
}

/// The error a reply of `status` is.
pub(crate) fn failed(
    status: StatusCode,
    headers: &rig_core::http_client::HeaderMap,
    body: &str,
) -> ApiError {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let wait = headers
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
            .and_then(|secs| Duration::try_from_secs_f64(secs).ok());
        return ApiError::RateLimited(wait);
    }
    ApiError::Status {
        status,
        body: crate::activity::head(body, 200),
    }
}

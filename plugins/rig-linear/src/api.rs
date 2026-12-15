//! Linear's GraphQL API, as far as the plugin calls it: the client
//! credentials exchange, the issue and its claim, the agent session, the
//! prompts on it at attach time, and the activities it adds.

use std::time::Duration;

use rig_core::http_client::{
    Bytes, DEFAULT_ERROR_BODY_LIMIT, DynHttpClient, HttpClientExt, Request, RequestBody, StatusCode,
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

/// One workflow state of the issue's team.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TeamState {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) state_type: String,
    pub(crate) position: f64,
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
    pub(crate) project_name: Option<String>,
    pub(crate) labels: Vec<String>,
    /// Markdown fragments. Redaction and truncation apply to the entire section.
    pub(crate) attachments: String,
    pub(crate) comments: String,
    pub(crate) comments_has_next_page: bool,
    pub(crate) linked_issues: String,
    pub(crate) viewer_id: Option<String>,
    pub(crate) delegate_id: Option<String>,
    pub(crate) team_states: Vec<TeamState>,
}

/// Whether a state name or Linear state type represents a completed/canceled
/// state or one of the caller-configured protected workflow states that
/// automated transitions must not overwrite.
fn is_terminal_or_protected(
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

impl IssueDetails {
    pub(crate) fn delegated_elsewhere(&self) -> bool {
        matches!((&self.viewer_id, &self.delegate_id), (Some(viewer), Some(delegate)) if delegate != viewer)
    }

    pub(crate) fn protected(&self, names: &[String]) -> bool {
        is_terminal_or_protected(
            self.state_name.as_deref(),
            self.state_type.as_deref(),
            names,
        )
    }

    pub(crate) fn in_state(&self, name: &str) -> bool {
        self.state_name
            .as_deref()
            .is_some_and(|n| n.trim().eq_ignore_ascii_case(name.trim()))
    }

    pub(crate) fn named_state(&self, name: &str) -> Option<&TeamState> {
        self.team_states
            .iter()
            .find(|state| state.name.trim().eq_ignore_ascii_case(name.trim()))
    }

    /// Prefer an explicit name, then the lowest-position eligible started state.
    pub(crate) fn started_state_id(
        &self,
        wanted: Option<&str>,
        protected: &[String],
        excluded: Option<&str>,
    ) -> Option<&str> {
        if let Some(state) = wanted
            .filter(|name| !name.trim().is_empty())
            .and_then(|name| self.named_state(name))
        {
            return Some(&state.id);
        }
        self.team_states
            .iter()
            .filter(|state| {
                (state.state_type.is_empty() || state.state_type.eq_ignore_ascii_case("started"))
                    && !excluded.is_some_and(|name| state.name.trim().eq_ignore_ascii_case(name))
                    && !is_terminal_or_protected(
                        Some(&state.name),
                        Some(&state.state_type),
                        protected,
                    )
            })
            .min_by(|a, b| a.position.total_cmp(&b.position))
            .map(|state| state.id.as_str())
    }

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
        if self.delegated_elsewhere() {
            return None;
        }
        let mut input = serde_json::Map::new();
        if self.delegate_id.is_none() {
            input.insert("delegateId".to_owned(), Value::from(viewer));
        }
        let started = self
            .state_type
            .as_deref()
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("started"));
        if !self.protected(protected_states)
            && (started_state.is_some() || !started)
            && !started_state.is_some_and(|name| self.in_state(name))
            && let Some(id) = self.started_state_id(started_state, protected_states, None)
            && self.state_id.as_deref() != Some(id)
        {
            input.insert("stateId".to_owned(), Value::from(id));
        }
        (!input.is_empty()).then_some(Value::Object(input))
    }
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
    pub(crate) issue_details: Option<IssueDetails>,
    /// Comment that initiated the session, when Linear attached one.
    pub(crate) source_comment: Option<String>,
    /// Frozen prior elicitation body when attaching to a waiting session.
    pub(crate) last_elicitation: Option<String>,
    /// Exchanged client-credentials access token to add to `Linear.redactor`.
    pub(crate) exchanged_token: Option<String>,
}

/// The opening event and the inputs to the sender's catch-up decision.
#[derive(Default)]
pub(crate) struct Session {
    pub(crate) started: Started,
    pub(crate) issue_id: Option<String>,
    pub(crate) created_at: Option<String>,
    pub(crate) initial_prompts: Vec<Seen>,
    /// Last response, error or question, as Linear writes it.
    pub(crate) answered_at: Option<String>,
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
        self.post(encode(query, variables)).await
    }

    async fn post(&self, body: Bytes) -> Result<Value, ApiError> {
        let request = Request::post(self.url.as_str())
            .header("content-type", "application/json")
            .header("authorization", self.authorization.as_str())
            .body(body)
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

    /// Checks both the GraphQL envelope and the mutation's success flag.
    pub(crate) async fn mutate(&self, mutation: &Mutation) -> Result<Value, ApiError> {
        let field = mutation.field;
        let mut data = self.post(mutation.body.clone()).await?;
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
        let fields = issue_fields(prefetch);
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
            .and_then(|found| found.into_details(viewer_id))
            .ok_or_else(|| ApiError::Reply(format!("no issue {issue}")))
    }

    /// Refreshes only the issue's current workflow state (`id`, `name`, `type`)
    /// and `delegate` id.
    pub(crate) async fn issue_current_state(&self, issue: &str) -> Result<WireIssue, ApiError> {
        let data = self
            .graphql(
                "query IssueCurrentState($id: String!) { issue(id: $id) { id delegate { id } state { id name type } } }",
                json!({ "id": issue }),
            )
            .await?;
        let parsed: WireIssueQuery = serde_json::from_value(data)
            .map_err(|why| ApiError::Reply(format!("invalid issue state reply: {why}")))?;
        parsed
            .issue
            .ok_or_else(|| ApiError::Reply(format!("no issue {issue}")))
    }

    /// Creates an agent session on the issue with id `issue_id`, reading any
    /// synthetic initial prompt Linear creates with it.
    pub(crate) async fn create_session_on_issue(
        &self,
        issue_id: &str,
        identifier: Option<String>,
    ) -> Result<Session, ApiError> {
        let payload = self
            .mutate(&Mutation::new(
                "agentSessionCreateOnIssue",
                &format!(
                    "mutation CreateSession($issueId: String!) {{ \
                     agentSessionCreateOnIssue(input: {{ issueId: $issueId }}) \
                     {{ success agentSession {{ id url activities(first: {PAGE}, filter: {{ type: \
                     {{ eq: \"prompt\" }} }}) {{ nodes {{ {PROMPT} }} }} }} }} }}"
                ),
                json!({ "issueId": issue_id }),
            ))
            .await?;
        let session = payload.get("agentSession").unwrap_or(&Value::Null);
        let Some(id) = session.get("id").and_then(Value::as_str) else {
            return Err(ApiError::Reply("the created session has no id".to_owned()));
        };
        Ok(Session {
            started: Started {
                id: id.to_owned(),
                url: text(session, "/url"),
                issue: identifier,
                ..Default::default()
            },
            issue_id: Some(issue_id.to_owned()),
            initial_prompts: initial_prompts_nodes(session.pointer("/activities/nodes")),
            ..Default::default()
        })
    }

    /// The agent session `id`, which exists already: its link, its issue's
    /// details/states, the prompts already on it at attach time, and when it
    /// last got an answer.
    pub(crate) async fn session(&self, id: &str, prefetch: bool) -> Result<Session, ApiError> {
        let fields = issue_fields(prefetch);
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
        Ok(session.into_session(id, viewer_id))
    }
}

fn encode(query: &str, variables: Value) -> Bytes {
    Bytes::from(json!({ "query": query, "variables": variables }).to_string())
}

/// An encoded write and the field that confirms it. A retry reuses the body.
pub(crate) struct Mutation {
    field: &'static str,
    body: Bytes,
}

impl Mutation {
    fn new(field: &'static str, query: &str, variables: Value) -> Self {
        Self {
            field,
            body: encode(query, variables),
        }
    }

    pub(crate) fn plan(session: &str, plan: Value) -> Self {
        Self::new(
            "agentSessionUpdate",
            "mutation UpdateSession($id: String!, $plan: JSONObject) { agentSessionUpdate(id: $id, input: { plan: $plan }) { success } }",
            json!({ "id": session, "plan": plan }),
        )
    }

    pub(crate) fn links(session: &str, links: &[SessionLink]) -> Self {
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
        Self::new(
            "agentSessionUpdate",
            &format!(
                "mutation UpdateSession($id: String!) {{ agentSessionUpdate(id: $id, input: {{ addedExternalUrls: [{added}] }}) {{ success }} }}"
            ),
            json!({ "id": session }),
        )
    }

    pub(crate) fn activity(session: &str, activity: &Activity) -> Self {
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
        Self::new("agentActivityCreate", &query, Value::Object(variables))
    }

    pub(crate) fn issue(issue: &str, input: Value) -> Self {
        Self::new(
            "issueUpdate",
            "mutation Claim($id: String!, $input: IssueUpdateInput!) { \
             issueUpdate(id: $id, input: $input) { success } }",
            json!({ "id": issue, "input": input }),
        )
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

fn issue_fields(prefetch: bool) -> &'static str {
    if prefetch {
        ISSUE_FIELDS
    } else {
        ISSUE_STATE_FIELDS
    }
}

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
#[serde(default)]
struct WireId {
    id: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireNamed {
    #[serde(rename = "id")]
    _id: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireActor {
    name: Option<String>,
    display_name: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireState {
    id: Option<String>,
    name: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    position: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireParent {
    identifier: Option<String>,
    title: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireAttachment {
    title: Option<String>,
    url: Option<String>,
    source_type: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireComment {
    id: Option<String>,
    created_at: Option<String>,
    body: Option<String>,
    user: Option<WireActor>,
    external_user: Option<WireActor>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WirePageInfo {
    has_next_page: Option<bool>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireComments {
    page_info: Option<WirePageInfo>,
    nodes: Option<Vec<WireComment>>,
}

#[derive(Deserialize, Default)]
struct WireNodes<T> {
    #[serde(default)]
    nodes: Option<Vec<T>>,
}

fn nodes<T>(connection: Option<WireNodes<T>>) -> std::vec::IntoIter<T> {
    connection
        .and_then(|c| c.nodes)
        .unwrap_or_default()
        .into_iter()
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireLinkedNode {
    identifier: Option<String>,
    title: Option<String>,
    url: Option<String>,
    state: Option<WireNamed>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireRelation {
    #[serde(rename = "type")]
    kind: Option<String>,
    related_issue: Option<WireLinkedNode>,
    issue: Option<WireLinkedNode>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireTeam {
    #[serde(rename = "id")]
    _id: Option<String>,
    states: Option<WireNodes<WireState>>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireIssueQuery {
    viewer: Option<WireId>,
    issue: Option<WireIssue>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
pub(crate) struct WireIssue {
    id: Option<String>,
    identifier: Option<String>,
    url: Option<String>,
    title: Option<String>,
    description: Option<String>,
    branch_name: Option<String>,
    priority_label: Option<String>,
    delegate: Option<WireId>,
    state: Option<WireState>,
    assignee: Option<WireActor>,
    parent: Option<WireParent>,
    project: Option<WireNamed>,
    labels: Option<WireNodes<WireNamed>>,
    attachments: Option<WireNodes<WireAttachment>>,
    comments: Option<WireComments>,
    children: Option<WireNodes<WireLinkedNode>>,
    relations: Option<WireNodes<WireRelation>>,
    inverse_relations: Option<WireNodes<WireRelation>>,
    team: Option<WireTeam>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireSourceComment {
    id: Option<String>,
    body: Option<String>,
    user: Option<WireActor>,
    external_user: Option<WireActor>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireAnswer {
    created_at: Option<String>,
    content: Option<WireAnswerContent>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WireAnswerContent {
    #[serde(rename = "__typename")]
    kind: Option<String>,
    body: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireSessionQuery {
    viewer: Option<WireId>,
    agent_session: Option<WireSession>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct WireSession {
    created_at: Option<String>,
    url: Option<String>,
    plan: Option<Value>,
    source_comment: Option<WireSourceComment>,
    issue: Option<WireIssue>,
    activities: Option<Value>,
    answers: Option<WireNodes<WireAnswer>>,
}

impl WireSession {
    fn into_session(self, id: &str, viewer_id: Option<String>) -> Session {
        let issue = self
            .issue
            .as_ref()
            .and_then(|issue| non_empty(issue.identifier.clone()));
        let issue_id = self.issue.as_ref().and_then(|issue| issue.id.clone());
        let issue_details = self.issue.and_then(|found| found.into_details(viewer_id));
        let source_comment = self.source_comment.and_then(|comment| {
            comment.id?;
            let body = comment.body?;
            let author = wire_author_name(comment.user.as_ref(), comment.external_user.as_ref());
            Some(if body.trim().is_empty() {
                String::new()
            } else {
                format!("\n## Triggering Comment ({author})\n{}\n", body.trim())
            })
        });
        let latest_answer = nodes(self.answers).next().unwrap_or_default();
        let last_elicitation = latest_answer
            .content
            .filter(|content| content.kind.as_deref() == Some("AgentActivityElicitationContent"))
            .and_then(|content| content.body);
        Session {
            started: Started {
                id: id.to_owned(),
                url: self.url,
                has_plan: has_plan(self.plan.as_ref()),
                issue,
                issue_details,
                source_comment,
                last_elicitation,
                exchanged_token: None,
            },
            issue_id,
            created_at: self.created_at,
            initial_prompts: initial_prompts_nodes(
                self.activities.as_ref().and_then(|a| a.get("nodes")),
            ),
            answered_at: latest_answer.created_at,
        }
    }
}

impl WireIssue {
    /// Moves the mutable workflow fields without replacing the cached team or viewer.
    pub(crate) fn take_state(&mut self, details: &mut IssueDetails) {
        let state = self.state.take().unwrap_or_default();
        details.state_id = non_empty(state.id);
        details.state_name = non_empty(state.name);
        details.state_type = non_empty(state.kind);
        details.delegate_id = self.delegate.take().and_then(|d| non_empty(d.id));
    }

    fn into_details(mut self, viewer_id: Option<String>) -> Option<IssueDetails> {
        let mut details = IssueDetails::default();
        self.take_state(&mut details);
        let id = non_empty(self.id)?;
        let parent = self.parent.and_then(|parent| {
            let ident = non_empty(parent.identifier)?;
            Some((ident, non_empty(parent.title).unwrap_or_default()))
        });
        let labels = nodes(self.labels)
            .filter_map(|label| non_empty(label.name))
            .collect();
        let attachments = nodes(self.attachments)
            .filter_map(|att| {
                let url = att.url?;
                let title = non_empty(att.title).unwrap_or_else(|| url.clone());
                Some(format!("- [{title}]({url}){}\n", suffix(att.source_type)))
            })
            .collect();
        let comments_has_next_page = self
            .comments
            .as_ref()
            .and_then(|c| c.page_info.as_ref())
            .and_then(|p| p.has_next_page)
            .unwrap_or(false);
        let mut comments = self.comments.and_then(|c| c.nodes).unwrap_or_default();
        fn chronological(c: &WireComment) -> (&str, &Option<String>) {
            (c.created_at.as_deref().unwrap_or_default(), &c.id)
        }
        comments.sort_by(|a, b| chronological(a).cmp(&chronological(b)));
        let comments = comments
            .into_iter()
            .filter_map(|comment| {
                comment.id?;
                let body = comment.body?;
                if body
                    .trim_start()
                    .starts_with("This thread is for an agent session")
                {
                    return None;
                }
                let author =
                    wire_author_name(comment.user.as_ref(), comment.external_user.as_ref());
                Some(format!(
                    "### {author}{}\n{}\n\n",
                    suffix(comment.created_at),
                    body.trim()
                ))
            })
            .collect();

        let linked_issues =
            collect_linked_issues(self.children, self.relations, self.inverse_relations);
        let team = self.team.unwrap_or_default();
        let team_states = nodes(team.states)
            .filter_map(|state| {
                Some(TeamState {
                    id: state.id?,
                    name: state.name.unwrap_or_default(),
                    state_type: state.kind.unwrap_or_default(),
                    position: state.position.unwrap_or(0.0),
                })
            })
            .collect();
        let project = self.project.unwrap_or_default();

        Some(IssueDetails {
            id,
            identifier: non_empty(self.identifier).unwrap_or_default(),
            url: non_empty(self.url).unwrap_or_default(),
            title: non_empty(self.title).unwrap_or_default(),
            description: non_empty(self.description),
            branch_name: non_empty(self.branch_name),
            priority_label: non_empty(self.priority_label),
            assignee_name: self.assignee.and_then(|a| non_empty(a.name)),
            parent,
            project_name: non_empty(project.name),
            labels,
            attachments,
            comments,
            comments_has_next_page,
            linked_issues,
            viewer_id,
            team_states,
            ..details
        })
    }
}

fn suffix(value: Option<String>) -> String {
    non_empty(value).map_or_else(String::new, |s| format!(" ({s})"))
}

fn collect_linked_issues(
    children: Option<WireNodes<WireLinkedNode>>,
    relations: Option<WireNodes<WireRelation>>,
    inverse_relations: Option<WireNodes<WireRelation>>,
) -> String {
    let mut out = String::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |relation: &str, node: WireLinkedNode| {
        let Some(identifier) = non_empty(node.identifier) else {
            return;
        };
        if !seen.insert(identifier.clone()) {
            return;
        }
        let label = match non_empty(node.title) {
            Some(title) => format!("{identifier}: {title}"),
            None => identifier,
        };
        let target = match non_empty(node.url) {
            Some(url) => format!("[{label}]({url})"),
            None => label,
        };
        let state = suffix(node.state.and_then(|s| s.name));
        out.push_str(&format!("- {relation} {target}{state}\n"));
    };
    for child in nodes(children) {
        push("sub-issue", child);
    }
    for (inverse, relations) in [(false, relations), (true, inverse_relations)] {
        for rel in nodes(relations) {
            let kind = match (rel.kind.as_deref().unwrap_or("related"), inverse) {
                ("blocks", false) => "blocks",
                ("blocks", true) => "blocked by",
                ("duplicate", false) => "duplicate of",
                ("duplicate", true) => "duplicated by",
                ("related", _) => "related to",
                (kind, _) => kind,
            };
            if let Some(other) = if inverse {
                rel.issue
            } else {
                rel.related_issue
            } {
                push(kind, other);
            }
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
            return Ok(body.read_all().await?);
        }
        let read = body.read_bounded(DEFAULT_ERROR_BODY_LIMIT).await;
        let text = read.diagnostic();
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

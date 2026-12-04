//! Linear's GraphQL API, as far as the plugin calls it: the client
//! credentials exchange, the issue and its claim, the agent session, the
//! prompts on it at attach time, and the activities it adds.

use std::time::Duration;

use rig_core::http_client::{Bytes, DynHttpClient, HttpClientExt, Request, StatusCode};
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

/// Current workflow status snapshot for an issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CurrentIssueState {
    pub(crate) id: Option<String>,
    pub(crate) name: Option<String>,
    pub(crate) state_type: Option<String>,
}

/// One workflow state of the issue's team.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TeamState {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) state_type: String,
    pub(crate) position: f64,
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
    pub(crate) project_name: Option<String>,
    pub(crate) labels: Vec<String>,
    pub(crate) attachments: Vec<IssueAttachment>,
    pub(crate) comments: Vec<IssueComment>,
    pub(crate) comments_has_next_page: bool,
    pub(crate) viewer_id: Option<String>,
    pub(crate) delegate_id: Option<String>,
    pub(crate) team_states: Vec<TeamState>,
}

/// Whether a state name or Linear state type represents a review or terminal
/// workflow status that automated claim/resume transitions must never regress.
pub(crate) fn is_terminal_or_review(state_name: Option<&str>, state_type: Option<&str>) -> bool {
    let terminal_type = state_type.is_some_and(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("completed")
            || t.eq_ignore_ascii_case("canceled")
            || t.eq_ignore_ascii_case("duplicate")
    });
    let terminal_name = state_name.is_some_and(|n| {
        let n = n.trim();
        n.eq_ignore_ascii_case("in review")
            || n.eq_ignore_ascii_case("ready for merge")
            || n.eq_ignore_ascii_case("done")
            || n.eq_ignore_ascii_case("canceled")
            || n.eq_ignore_ascii_case("duplicate")
    });
    terminal_type || terminal_name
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
/// the lowest-position `started` state that is not a review state.
pub(crate) fn resolve_started_state_id<'a>(
    states: &'a [TeamState],
    wanted: Option<&str>,
) -> Option<&'a str> {
    if let Some(id) = wanted.and_then(|name| resolve_state_id(states, name)) {
        return Some(id);
    }
    states
        .iter()
        .filter(|state| {
            (state.state_type.is_empty() || state.state_type.eq_ignore_ascii_case("started"))
                && !is_terminal_or_review(Some(&state.name), Some(&state.state_type))
        })
        .min_by(|a, b| a.position.total_cmp(&b.position))
        .map(|state| state.id.as_str())
}

impl IssueDetails {
    /// Builds the `IssueUpdateInput` to claim this issue, or `None` if nothing
    /// should change. Automation (`!human_creator`) leaves `Triage` untouched,
    /// while human delegation or non-triage pre-review issues move to
    /// `started_state`. Review and terminal states are never regressed.
    pub(crate) fn claim_input(
        &self,
        started_state: Option<&str>,
        human_creator: bool,
    ) -> Option<Value> {
        let viewer = self.viewer_id.as_deref()?;
        let mut input = serde_json::Map::new();
        if self.delegate_id.is_none() {
            input.insert("delegateId".to_owned(), Value::from(viewer));
        }
        let terminal =
            is_terminal_or_review(self.state_name.as_deref(), self.state_type.as_deref());
        let is_triage = self
            .state_type
            .as_deref()
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("triage"))
            || self
                .state_name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case("triage"));
        if !terminal
            && (!is_triage || human_creator)
            && let Some(target_id) = resolve_started_state_id(&self.team_states, started_state)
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
    /// Pre-fetched issue details and team workflow states, when returned.
    pub(crate) issue_details: Option<IssueDetails>,
    /// Whether a human user (non-app creator) created this session.
    pub(crate) human_creator: bool,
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
    /// never-answered session (because the caller already passed the
    /// triggering request with `-p`), the session's creation prompt is left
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
        if skip_creation_prompt && self.answered_at.is_none() {
            match &self.created_at {
                Some(created_at) => unanswered.retain(|seen| seen.created_at > *created_at),
                None => {
                    if !unanswered.is_empty() {
                        unanswered.remove(0);
                    }
                }
            }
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
    /// and pre-fetches its full details, attachments, comments, and workflow states.
    pub(crate) async fn issue(&self, issue: &str) -> Result<IssueDetails, ApiError> {
        let data = self
            .graphql(
                &format!(
                    "query Issue($id: String!) {{ viewer {{ id }} issue(id: $id) {{ {ISSUE_FIELDS} }} }}"
                ),
                json!({ "id": issue }),
            )
            .await?;
        let viewer_id = data.pointer("/viewer/id").and_then(Value::as_str);
        let found = data.get("issue").unwrap_or(&Value::Null);
        parse_issue(found, viewer_id).ok_or_else(|| ApiError::Reply(format!("no issue {issue}")))
    }

    /// Refreshes only the issue's current workflow state (`id`, `name`, `type`).
    pub(crate) async fn issue_current_state(
        &self,
        issue: &str,
    ) -> Result<CurrentIssueState, ApiError> {
        let data = self
            .graphql(
                "query IssueCurrentState($id: String!) { issue(id: $id) { id state { id name type } } }",
                json!({ "id": issue }),
            )
            .await?;
        let Some(found) = data.get("issue").filter(|value| value.is_object()) else {
            return Err(ApiError::Reply(format!("no issue {issue}")));
        };
        let text = |at: &str| {
            found
                .pointer(at)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        Ok(CurrentIssueState {
            id: text("/state/id"),
            name: text("/state/name"),
            state_type: text("/state/type"),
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
            url: session
                .get("url")
                .and_then(Value::as_str)
                .map(str::to_owned),
            has_plan: false,
            issue: identifier,
            issue_id: Some(issue_id.to_owned()),
            issue_details: None,
            human_creator: true,
            source_comment: None,
            initial_prompts: initial_prompts(session),
            answered_at: None,
            last_elicitation: None,
        })
    }

    /// The agent session `id`, which exists already: its link, its issue's
    /// pre-fetched details, the prompts already on it at attach time, and when it
    /// last got an answer.
    pub(crate) async fn session(&self, id: &str) -> Result<Session, ApiError> {
        let data = self
            .graphql(
                &format!(
                    "query Session($id: String!) {{ viewer {{ id }} agentSession(id: $id) {{ \
                     id createdAt url plan creator {{ id name app }} \
                     sourceComment {{ id body user {{ name }} externalUser {{ name }} }} \
                     issue {{ {ISSUE_FIELDS} }} \
                     activities(first: {PAGE}, filter: {{ type: {{ eq: \"prompt\" }} }}) {{ nodes {{ {PROMPT} }} }} \
                     answers: activities(first: 1, filter: {{ type: {{ in: [\"response\", \"error\", \"elicitation\"] }} }}) {{ \
                     nodes {{ createdAt content {{ __typename ... on AgentActivityElicitationContent {{ body }} }} }} }} }} }}"
                ),
                json!({ "id": id }),
            )
            .await?;
        let viewer_id = data.pointer("/viewer/id").and_then(Value::as_str);
        let Some(session) = data.get("agentSession").filter(|value| value.is_object()) else {
            return Err(ApiError::Reply(format!("no agent session {id}")));
        };
        let issue_details = session
            .get("issue")
            .and_then(|found| parse_issue(found, viewer_id));
        let creator = session.get("creator").filter(|value| value.is_object());
        let human_creator = creator.is_some_and(|c| {
            let is_app = c.get("app").and_then(Value::as_bool) == Some(true);
            let same_viewer =
                viewer_id.is_some_and(|v| c.get("id").and_then(Value::as_str) == Some(v));
            !is_app && !same_viewer
        });
        let source_comment = session
            .get("sourceComment")
            .filter(|value| value.is_object())
            .and_then(|comment| {
                let id = comment.get("id").and_then(Value::as_str)?.to_owned();
                let body = comment.get("body").and_then(Value::as_str)?.to_owned();
                Some(SourceComment {
                    id,
                    author: author_name(comment),
                    body,
                })
            });
        let latest_answer = session.pointer("/answers/nodes/0");
        let last_elicitation = latest_answer
            .filter(|node| {
                node.pointer("/content/__typename").and_then(Value::as_str)
                    == Some("AgentActivityElicitationContent")
            })
            .and_then(|node| node.pointer("/content/body").and_then(Value::as_str))
            .map(str::to_owned);
        Ok(Session {
            id: id.to_owned(),
            created_at: session
                .get("createdAt")
                .and_then(Value::as_str)
                .map(str::to_owned),
            url: session
                .get("url")
                .and_then(Value::as_str)
                .map(str::to_owned),
            has_plan: has_plan(session),
            issue: issue_details
                .as_ref()
                .and_then(|d| (!d.identifier.is_empty()).then(|| d.identifier.clone()))
                .or_else(|| {
                    session
                        .pointer("/issue/identifier")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                }),
            issue_id: issue_details.as_ref().map(|d| d.id.clone()).or_else(|| {
                session
                    .pointer("/issue/id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            }),
            issue_details,
            human_creator,
            source_comment,
            initial_prompts: initial_prompts(session),
            answered_at: latest_answer
                .and_then(|node| node.get("createdAt"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            last_elicitation,
        })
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

    /// What claiming the issue `issue` (its id) needs: who the app is, the
    /// issue's delegate and state, and its team's `started` states.
    pub(crate) async fn issue_state(&self, issue: &str) -> Result<IssueState, ApiError> {
        let data = self
            .graphql(
                "query Claim($id: String!) { viewer { id } issue(id: $id) { id delegate { id } \
                 state { type } team { states(filter: { type: { eq: \"started\" } }) \
                 { nodes { id position } } } } }",
                json!({ "id": issue }),
            )
            .await?;
        let Some(viewer) = data.pointer("/viewer/id").and_then(Value::as_str) else {
            return Err(ApiError::Reply("the reply names no viewer".to_owned()));
        };
        let Some(found) = data.get("issue").filter(|issue| issue.is_object()) else {
            return Err(ApiError::Reply(format!("no issue {issue}")));
        };
        let states = found
            .pointer("/team/states/nodes")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let started = states
            .iter()
            .filter_map(|state| {
                let id = state.get("id").and_then(Value::as_str)?;
                let position = state.get("position").and_then(Value::as_f64)?;
                Some((id, position))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id.to_owned());
        Ok(IssueState {
            viewer: viewer.to_owned(),
            delegated: found.get("delegate").is_some_and(Value::is_object),
            state: found
                .pointer("/state/type")
                .and_then(Value::as_str)
                .map(str::to_owned),
            started,
        })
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

/// Whether `session` already has a non-empty plan on Linear.
fn has_plan(session: &Value) -> bool {
    match session.get("plan") {
        None | Some(Value::Null) => false,
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => map
            .get("entries")
            .and_then(Value::as_array)
            .map_or(!map.is_empty(), |entries| !entries.is_empty()),
        Some(_) => true,
    }
}

/// The prompts already on `session`.
fn initial_prompts(session: &Value) -> Vec<Seen> {
    session
        .pointer("/activities/nodes")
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
    parent { identifier title } project { name } \
    labels(first: 20) { nodes { name } } \
    attachments(first: 20) { nodes { title url sourceType } } \
    comments(first: 50) { pageInfo { hasNextPage } nodes { id createdAt body \
    user { name displayName app } externalUser { name } } } \
    team { states { nodes { id name type position } } }";

/// Best-available display name for a user/comment/actor node.
fn author_name(node: &Value) -> String {
    node.pointer("/user/displayName")
        .or_else(|| node.pointer("/user/name"))
        .or_else(|| node.pointer("/externalUser/name"))
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("Unknown")
        .to_owned()
}

/// Parses an `IssueDetails` payload returned under `ISSUE_FIELDS`.
fn parse_issue(found: &Value, viewer_id: Option<&str>) -> Option<IssueDetails> {
    let text = |at: &str| {
        found
            .pointer(at)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let id = text("/id")?;
    let parent = text("/parent/identifier").map(|ident| {
        let title = text("/parent/title").unwrap_or_default();
        (ident, title)
    });
    let labels = found
        .pointer("/labels/nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|node| node.get("name").and_then(Value::as_str))
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let attachments = found
        .pointer("/attachments/nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|node| {
                    let url = node.get("url").and_then(Value::as_str)?.to_owned();
                    let title = node
                        .get("title")
                        .and_then(Value::as_str)
                        .filter(|t| !t.is_empty())
                        .unwrap_or(&url)
                        .to_owned();
                    let source_type = node
                        .get("sourceType")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    Some(IssueAttachment {
                        title,
                        url,
                        source_type,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let mut comments: Vec<IssueComment> = found
        .pointer("/comments/nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|node| {
                    let cid = node.get("id").and_then(Value::as_str)?.to_owned();
                    let body = node.get("body").and_then(Value::as_str)?.to_owned();
                    if body
                        .trim_start()
                        .starts_with("This thread is for an agent session")
                    {
                        return None;
                    }
                    let created_at = node
                        .get("createdAt")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    Some(IssueComment {
                        id: cid,
                        created_at,
                        author: author_name(node),
                        body,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    comments.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });
    let comments_has_next_page = found
        .pointer("/comments/pageInfo/hasNextPage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let team_states = found
        .pointer("/team/states/nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|node| {
                    let sid = node.get("id").and_then(Value::as_str)?.to_owned();
                    let name = node
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let state_type = node
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let position = node.get("position").and_then(Value::as_f64).unwrap_or(0.0);
                    Some(TeamState {
                        id: sid,
                        name,
                        state_type,
                        position,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    Some(IssueDetails {
        id,
        identifier: text("/identifier").unwrap_or_default(),
        url: text("/url").unwrap_or_default(),
        title: text("/title").unwrap_or_default(),
        description: text("/description"),
        branch_name: text("/branchName"),
        state_id: text("/state/id"),
        state_name: text("/state/name"),
        state_type: text("/state/type"),
        priority_label: text("/priorityLabel"),
        assignee_name: text("/assignee/name"),
        parent,
        project_name: text("/project/name"),
        labels,
        attachments,
        comments,
        comments_has_next_page,
        viewer_id: viewer_id.filter(|v| !v.is_empty()).map(str::to_owned),
        delegate_id: text("/delegate/id"),
        team_states,
    })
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
    /// A prompt node as the attach query reads it.
    fn read(node: &Value) -> Option<Self> {
        let text = |at: &str| node.pointer(at).and_then(Value::as_str).map(str::to_owned);
        let prompt = text("/content/__typename").as_deref() == Some("AgentActivityPromptContent");
        Some(Self {
            id: text("/id")?,
            created_at: text("/createdAt")?,
            prompt: prompt.then(|| text("/content/body").unwrap_or_default()),
            stop: text("/signal").as_deref() == Some("stop"),
            by: text("/user/name"),
            from_app: (node.pointer("/user/app").and_then(Value::as_bool)).unwrap_or(false),
        })
    }
}

/// What claiming an issue needs to know.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IssueState {
    /// The app's own user id.
    pub(crate) viewer: String,
    /// Whether the issue has a delegate already.
    pub(crate) delegated: bool,
    /// The type of its state, such as `triage` or `started`.
    pub(crate) state: Option<String>,
    /// The team's `started` state with the lowest position.
    pub(crate) started: Option<String>,
}

impl IssueState {
    /// The `IssueUpdateInput` that claims the issue, or `None` when there is
    /// nothing to change: the app as delegate when it has none, and the
    /// first `started` state unless it is started, completed or canceled.
    pub(crate) fn claim(&self) -> Option<Value> {
        let mut input = serde_json::Map::new();
        if !self.delegated {
            input.insert("delegateId".to_owned(), Value::from(self.viewer.as_str()));
        }
        let moves = !matches!(
            self.state.as_deref(),
            Some("started" | "completed" | "canceled")
        );
        if let Some(started) = self.started.as_deref().filter(|_| moves) {
            input.insert("stateId".to_owned(), Value::from(started));
        }
        (!input.is_empty()).then_some(Value::Object(input))
    }
}

/// Sends `request` within [`TIMEOUT`] and reads its body: a 429 is
/// [`ApiError::RateLimited`] with its `Retry-After` in seconds.
async fn send(http: &DynHttpClient, request: Request<Bytes>) -> Result<Bytes, ApiError> {
    let exchange = async {
        let response = match http.send(request).await {
            Ok(response) => response,
            Err(error) => {
                return Err(match error.non_success_status() {
                    Some(status) => failed(
                        status,
                        error.non_success_headers(),
                        error.non_success_body().unwrap_or_default(),
                    ),
                    None => ApiError::Http(error),
                });
            }
        };
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.into_body().await?;
        match status.is_success() {
            true => Ok(body),
            false => Err(failed(
                status,
                Some(&headers),
                &String::from_utf8_lossy(&body),
            )),
        }
    };
    tokio::time::timeout(TIMEOUT, exchange)
        .await
        .unwrap_or(Err(ApiError::Timeout))
}

/// The error a reply of `status` is.
fn failed(
    status: StatusCode,
    headers: Option<&rig_core::http_client::HeaderMap>,
    body: &str,
) -> ApiError {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let wait = headers
            .and_then(|headers| headers.get("retry-after"))
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|secs| secs.is_finite() && *secs >= 0.0)
            .map(Duration::from_secs_f64);
        return ApiError::RateLimited(wait);
    }
    ApiError::Status {
        status,
        body: crate::activity::head(body, 200),
    }
}

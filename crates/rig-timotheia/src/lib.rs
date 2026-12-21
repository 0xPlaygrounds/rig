//! Tools for Timotheia settlement: inspect blocks, dry-run a template and
//! read an agreement's status. Every call is read-only or a dry run, so an
//! agent can plan an escrowed deal without a key, a signature or funds.
//!
//! ```no_run
//! use rig_timotheia::{DryRunTemplate, GetAgreement, ListBlocks, TimotheiaClient};
//!
//! let client = TimotheiaClient::new();
//! let _tools = (
//!     ListBlocks::new(client.clone()),
//!     DryRunTemplate::new(client.clone()),
//!     GetAgreement::new(client),
//! );
//! ```

use rig_core::completion::ToolAnnotations;
use rig_core::tool::{Tool, ToolContext, args_schema};
use schemars::JsonSchema;
use serde::Deserialize;

/// The public Timotheia API.
pub const DEFAULT_BASE_URL: &str = "https://api.timotheia.com";

/// What a Timotheia tool call can fail with. A request the API itself
/// rejects is not an error here: its JSON answer, naming the fields to fix,
/// is the tool output.
#[derive(Debug, thiserror::Error)]
pub enum TimotheiaError {
    /// The request never reached an answer.
    #[error("timotheia request failed: {0}")]
    Http(#[from] reqwest::Error),
}

/// A client for the Timotheia API. Cheap to clone; share one across tools.
#[derive(Clone, Debug)]
pub struct TimotheiaClient {
    base_url: String,
    http: reqwest::Client,
}

impl Default for TimotheiaClient {
    fn default() -> Self {
        Self::new()
    }
}

impl TimotheiaClient {
    /// A client for the public API at [`DEFAULT_BASE_URL`].
    pub fn new() -> Self {
        Self::with_base_url(DEFAULT_BASE_URL)
    }

    /// A client for another deployment of the same API.
    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        Self::with_client(base_url, reqwest::Client::new())
    }

    /// A client over a caller-built HTTP client, for its proxy, timeout or
    /// TLS settings.
    pub fn with_client(base_url: impl Into<String>, http: reqwest::Client) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            http,
        }
    }

    /// The settlement blocks on offer, as the API describes them.
    pub async fn list_blocks(&self) -> Result<serde_json::Value, TimotheiaError> {
        Ok(self
            .http
            .get(format!("{}/api/v1/blocks", self.base_url))
            .send()
            .await?
            .json()
            .await?)
    }

    /// Validates a template request without creating anything: the answer
    /// carries the steps and fee a real request would take, or the exact
    /// fields still missing. `dryRun` is always sent, whatever `fields`
    /// holds.
    pub async fn dry_run_template(
        &self,
        template: &str,
        chain: Option<&str>,
        fields: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, TimotheiaError> {
        let mut body = match fields {
            Some(serde_json::Value::Object(fields)) => fields,
            _ => serde_json::Map::new(),
        };
        body.insert(
            "template".to_string(),
            serde_json::Value::String(template.to_string()),
        );
        if let Some(chain) = chain {
            body.insert(
                "chain".to_string(),
                serde_json::Value::String(chain.to_string()),
            );
        }
        body.insert("dryRun".to_string(), serde_json::Value::Bool(true));
        Ok(self
            .http
            .post(format!("{}/api/v1/templates", self.base_url))
            .json(&serde_json::Value::Object(body))
            .send()
            .await?
            .json()
            .await?)
    }

    /// The public status of one agreement.
    pub async fn get_agreement(
        &self,
        id: &str,
        chain: Option<&str>,
    ) -> Result<serde_json::Value, TimotheiaError> {
        let mut request = self
            .http
            .get(format!("{}/api/v1/agreements/{id}", self.base_url));
        if let Some(chain) = chain {
            request = request.query(&[("chain", chain)]);
        }
        Ok(request.send().await?.json().await?)
    }
}

fn read_only() -> ToolAnnotations {
    ToolAnnotations::default()
        .with_read_only(true)
        .with_open_world(true)
}

/// Arguments of [`ListBlocks`].
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListBlocksArgs {}

/// Lists the settlement blocks Timotheia offers: escrow shapes such as
/// delivery-versus-payment, milestones and triggers, with the chains each
/// runs on. Start here to pick a template for [`DryRunTemplate`].
#[derive(Clone, Debug)]
pub struct ListBlocks {
    client: TimotheiaClient,
}

impl ListBlocks {
    /// The tool over `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for ListBlocks {
    const NAME: &'static str = "timotheia_list_blocks";
    type Args = ListBlocksArgs;
    type Output = serde_json::Value;
    type Error = TimotheiaError;

    fn description(&self) -> String {
        "List the Timotheia settlement blocks: the escrow shapes an agent can \
         settle a deal with (delivery versus payment, arbiter escrow, \
         milestones, triggers and more), and the chains each runs on. Use it \
         before dry-running a template."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<ListBlocksArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        read_only()
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        _args: ListBlocksArgs,
    ) -> Result<serde_json::Value, TimotheiaError> {
        self.client.list_blocks().await
    }
}

/// Arguments of [`DryRunTemplate`].
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DryRunTemplateArgs {
    /// The template to validate, such as `arbiter_escrow` or
    /// `delivery_vs_payment`; see `timotheia_list_blocks`.
    pub template: String,
    /// The chain key the deal would settle on, such as `base`.
    pub chain: Option<String>,
    /// The template's own fields (payer, payee, amount and the rest), as
    /// the block catalog names them. Anything missing comes back named in
    /// the answer instead of failing the call.
    pub fields: Option<serde_json::Value>,
}

/// Validates a Timotheia template request as a dry run: nothing is created,
/// signed or funded. The answer gives the steps and fee the real request
/// would take, or the exact fields still missing.
#[derive(Clone, Debug)]
pub struct DryRunTemplate {
    client: TimotheiaClient,
}

impl DryRunTemplate {
    /// The tool over `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for DryRunTemplate {
    const NAME: &'static str = "timotheia_dry_run_template";
    type Args = DryRunTemplateArgs;
    type Output = serde_json::Value;
    type Error = TimotheiaError;

    fn description(&self) -> String {
        "Dry-run a Timotheia settlement template: validate the deal's fields \
         and see the steps and fee it would take, without creating, signing \
         or funding anything. Missing or wrong fields come back named in \
         the answer."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<DryRunTemplateArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        read_only()
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: DryRunTemplateArgs,
    ) -> Result<serde_json::Value, TimotheiaError> {
        self.client
            .dry_run_template(&args.template, args.chain.as_deref(), args.fields)
            .await
    }
}

/// Arguments of [`GetAgreement`].
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetAgreementArgs {
    /// The agreement id, as the creating request returned it.
    pub id: String,
    /// The chain key the agreement settled on, such as `base`.
    pub chain: Option<String>,
}

/// Reads one Timotheia agreement's public status: its parties, amount,
/// conditions and whether it released, refunded or is still open.
#[derive(Clone, Debug)]
pub struct GetAgreement {
    client: TimotheiaClient,
}

impl GetAgreement {
    /// The tool over `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for GetAgreement {
    const NAME: &'static str = "timotheia_get_agreement";
    type Args = GetAgreementArgs;
    type Output = serde_json::Value;
    type Error = TimotheiaError;

    fn description(&self) -> String {
        "Read the public status of one Timotheia agreement by id: parties, \
         amount, conditions, and whether it released, refunded or is still \
         open."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<GetAgreementArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        read_only()
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: GetAgreementArgs,
    ) -> Result<serde_json::Value, TimotheiaError> {
        self.client
            .get_agreement(&args.id, args.chain.as_deref())
            .await
    }
}

#[cfg(test)]
mod tests;

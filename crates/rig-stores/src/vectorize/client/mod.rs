//! HTTP client for the Cloudflare Vectorize v2 API.

mod filter;
mod types;

pub use filter::VectorizeFilter;
pub use types::*;

use reqwest::Client;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tracing::instrument;

#[derive(Deserialize)]
struct ApiResponse<T> {
    success: bool,
    result: Option<T>,
    errors: Vec<ApiErrorDetail>,
}

#[derive(Deserialize)]
struct ApiErrorDetail {
    code: u32,
    message: String,
}

/// Errors that can occur when interacting with Cloudflare Vectorize.
#[derive(Debug, thiserror::Error)]
pub enum VectorizeError {
    #[error("HTTP request failed: {0}")]
    HttpError(#[from] reqwest::Error),

    #[error("Vectorize API error (code: {code}): {message}")]
    ApiError { code: u32, message: String },

    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    #[error("Unsupported filter operation: {0}")]
    UnsupportedFilterOperation(String),
}

/// Sends a request, logs the response body, and unwraps the API envelope.
/// `what` names the operation in log and error messages.
async fn execute<T: DeserializeOwned>(
    request: reqwest::RequestBuilder,
    what: &str,
) -> Result<T, VectorizeError> {
    let response_text = request.send().await?.text().await?;
    tracing::debug!("Raw Vectorize {} response: {}", what, response_text);

    parse_api(&response_text, what)
}

/// Unwraps an API envelope, reporting envelope errors and a missing result as
/// [`VectorizeError::ApiError`].
fn parse_api<T: DeserializeOwned>(text: &str, what: &str) -> Result<T, VectorizeError> {
    let api_response: ApiResponse<T> = serde_json::from_str(text)?;

    if !api_response.success {
        let (code, message) = match api_response.errors.into_iter().next() {
            Some(error) => (error.code, error.message),
            None => (0, "Unknown error".to_string()),
        };
        return Err(VectorizeError::ApiError { code, message });
    }

    api_response.result.ok_or_else(|| VectorizeError::ApiError {
        code: 0,
        message: format!("No result in successful {what} response"),
    })
}

const CLOUDFLARE_API_BASE_URL: &str = "https://api.cloudflare.com/client/v4";

/// Client for one Vectorize index, authenticating with a bearer token.
#[derive(Debug, Clone)]
pub struct VectorizeClient {
    http_client: Client,
    account_id: String,
    index_name: String,
    api_token: String,
}

impl VectorizeClient {
    /// Creates a client for the named index of a Cloudflare account.
    pub fn new(
        account_id: impl Into<String>,
        index_name: impl Into<String>,
        api_token: impl Into<String>,
    ) -> Self {
        Self {
            http_client: Client::new(),
            account_id: account_id.into(),
            index_name: index_name.into(),
            api_token: api_token.into(),
        }
    }

    fn index_url(&self) -> String {
        format!(
            "{}/accounts/{}/vectorize/v2/indexes/{}",
            CLOUDFLARE_API_BASE_URL, self.account_id, self.index_name
        )
    }

    /// Posts a JSON body to an index endpoint with the bearer token.
    /// `operation` names the call in log and error messages.
    async fn post<T: DeserializeOwned>(
        &self,
        endpoint: &str,
        body: &impl Serialize,
        operation: &str,
    ) -> Result<T, VectorizeError> {
        let request = self
            .http_client
            .post(format!("{}/{endpoint}", self.index_url()))
            .bearer_auth(&self.api_token)
            .json(body);

        execute(request, operation).await
    }

    /// Runs a similarity query against the index.
    #[instrument(skip(self, request), fields(index = %self.index_name, top_k = request.top_k))]
    pub async fn query(&self, request: QueryRequest) -> Result<QueryResult, VectorizeError> {
        tracing::debug!("Sending query request to Vectorize");

        self.post("query", &request, "query").await
    }

    /// Inserts vectors, replacing any sharing an existing identifier. The API
    /// accepts up to five thousand vectors per request.
    #[instrument(skip(self, request), fields(index = %self.index_name, count = request.vectors.len()))]
    pub async fn upsert(&self, request: UpsertRequest) -> Result<UpsertResult, VectorizeError> {
        tracing::debug!(
            "Sending upsert request to Vectorize with {} vectors",
            request.vectors.len()
        );

        self.post("upsert", &request, "upsert").await
    }

    /// Deletes the identified vectors. The API accepts up to a thousand
    /// identifiers per request.
    #[instrument(skip(self, ids), fields(index = %self.index_name, count = ids.len()))]
    pub async fn delete_by_ids(&self, ids: Vec<String>) -> Result<DeleteResult, VectorizeError> {
        self.post("delete_by_ids", &DeleteByIdsRequest { ids }, "delete")
            .await
    }

    /// Builds the list request. Absent parameters are omitted and present
    /// ones are percent-encoded.
    fn list_request(&self, limit: Option<u32>, cursor: Option<&str>) -> reqwest::RequestBuilder {
        self.http_client
            .get(format!("{}/list", self.index_url()))
            .query(&(("count", limit), ("cursor", cursor)))
            .bearer_auth(&self.api_token)
    }

    /// Lists one page of vector identifiers, at most `limit` of them. The
    /// response cursor requests the following page.
    #[instrument(skip(self), fields(index = %self.index_name))]
    pub async fn list_vectors(
        &self,
        limit: Option<u32>,
        cursor: Option<&str>,
    ) -> Result<ListVectorsResult, VectorizeError> {
        execute(self.list_request(limit, cursor), "list").await
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;

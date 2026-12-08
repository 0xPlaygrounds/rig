//! The model slugs a signed-in ChatGPT account may use, in backend order.
//!
//! ```no_run
//! use rig_core::http_client::DynHttpClient;
//! use rig_core::client::chatgpt_models::account_models;
//! use rig_core::providers::auth::AuthContext;
//!
//! # async fn example(context: &AuthContext, http: &DynHttpClient)
//! # -> Result<(), rig_core::error::ProviderError> {
//! let slugs = account_models(context, http).await?;
//! # let _ = slugs;
//! # Ok(())
//! # }
//! ```

use std::time::Duration;

use bytes::Bytes;
use serde::Deserialize;

use crate::error::ProviderError;
use crate::http_client::{self, DynHttpClient, HttpClientExt, RequestBody};
use crate::providers::auth::AuthContext;
use crate::providers::chatgpt::signed_in_config;

/// The Codex version the model list is requested as. The backend lists
/// only the models a client this new may use.
pub const CLIENT_VERSION: &str = "0.166.0";
/// The largest model-list response body read, in bytes.
pub const LIST_LIMIT: usize = 8 << 20;
/// How long the complete model-list request may take.
pub const LIST_TIMEOUT: Duration = Duration::from_secs(10);

/// Fetch the model slugs offered to `context`'s account, in backend order.
/// An empty list is valid. Sends one request through `http`, with the
/// ChatGPT dialect's headers and endpoint overrides.
/// Returns an error for transport failures, a timeout, a non-success status,
/// a body larger than [`LIST_LIMIT`], invalid JSON, more than 1024 models,
/// or an empty slug.
pub async fn account_models(
    context: &AuthContext,
    http: &DynHttpClient,
) -> Result<Vec<String>, ProviderError> {
    account_models_with_limits(context, http, LIST_LIMIT, LIST_TIMEOUT).await
}

pub(crate) async fn account_models_with_limits(
    context: &AuthContext,
    http: &DynHttpClient,
    limit: usize,
    timeout: Duration,
) -> Result<Vec<String>, ProviderError> {
    crate::wasm_compat::timeout(timeout, async {
        let config = signed_in_config(context).map_err(ProviderError::request)?;
        let uri = config.uri(&format!("/models?client_version={CLIENT_VERSION}"), None);
        let mut request = config
            .headers_in_session(http::Request::get(uri), None)
            .body(RequestBody::Bytes(Bytes::new()))?;
        // Stream a successful reply as it arrives, so direct cassette
        // recording does not buffer a large model list past `limit` first;
        // non-success replies are still drained by `ReadWhole` so error
        // fixtures record byte-for-byte.
        request
            .extensions_mut()
            .insert(crate::wire::Mode::Streaming);
        let response = http.send(request).await?;
        let (parts, stream) = response.into_parts();
        let read = http_client::read_bounded(stream, limit).await;
        let why = format!("ChatGPT model list is larger than the {limit}-byte limit");
        if !parts.status.is_success() {
            let mut text = match read.failure {
                Some(error) if read.bytes.is_empty() => {
                    format!("failed to read error response body: {error}")
                }
                _ => String::from_utf8_lossy(&read.bytes).into_owned(),
            };
            if read.truncated {
                text = format!("{text}\n{why}");
            }
            return Err(ProviderError::from_http_response(parts.status, text)
                .with_response_headers(Some(parts.headers)));
        }
        if read.truncated {
            return Err(ProviderError::Response(why));
        }
        if let Some(error) = read.failure {
            return Err(error.into());
        }
        let body = read.bytes;
        let list: ModelList = serde_json::from_slice(&body)?;
        if list.models.len() > 1024 {
            return Err(ProviderError::Response(
                "ChatGPT model list contains more than 1024 entries".to_owned(),
            ));
        }
        if list.models.iter().any(|model| model.slug.is_empty()) {
            return Err(ProviderError::Response(
                "ChatGPT model list contains an empty slug".to_owned(),
            ));
        }
        Ok(list.models.into_iter().map(|model| model.slug).collect())
    })
    .await
    .map_err(|_| {
        ProviderError::from(crate::http_client::Error::transient(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("ChatGPT model list request timed out after {timeout:?}"),
        )))
    })?
}

#[derive(Deserialize)]
struct ModelList {
    models: Vec<ListedModel>,
}

#[derive(Deserialize)]
struct ListedModel {
    slug: String,
}

#[cfg(test)]
mod tests;

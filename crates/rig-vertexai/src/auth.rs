//! Google Cloud credentials for the Vertex AI client: explicit ones, or
//! Application Default Credentials with optional impersonation.

use std::sync::Arc;

use google_cloud_auth::credentials::{self, CacheableResource, Credentials};
use rig_core::driver::HttpCredentialSource;
use rig_core::error::ProviderError;

use crate::client::VertexAiClientError;

/// Wraps Google Cloud [`Credentials`] as a [`HttpCredentialSource`] so any
/// HTTP or WebSocket client wrapped in [`Signed`](rig_core::driver::Signed)
/// resolves fresh ADC headers on every request.
#[derive(Clone, Debug)]
pub struct AdcCredentials(Credentials);

impl AdcCredentials {
    /// Wrap existing Google Cloud [`Credentials`].
    #[must_use]
    pub fn new(credentials: Credentials) -> Self {
        Self(credentials)
    }

    /// Resolve default Application Default Credentials (requires a Tokio runtime).
    pub fn from_env() -> Result<Self, VertexAiClientError> {
        build_credentials(None).map(Self)
    }

    /// Borrow the underlying Google Cloud [`Credentials`].
    #[must_use]
    pub fn inner(&self) -> &Credentials {
        &self.0
    }
}

impl HttpCredentialSource for AdcCredentials {
    async fn auth_headers(&self) -> Result<http::HeaderMap, ProviderError> {
        resolve_headers(&self.0).await
    }
}

/// Resolve fresh HTTP authentication headers from Google Cloud [`Credentials`].
pub(crate) async fn resolve_headers(
    credentials: &Credentials,
) -> Result<http::HeaderMap, ProviderError> {
    match credentials.headers(http::Extensions::new()).await {
        Ok(CacheableResource::New { data, .. }) => Ok(data),
        Ok(CacheableResource::NotModified) => Ok(http::HeaderMap::new()),
        Err(error) => Err(ProviderError::request(VertexAiClientError::Credentials(
            Arc::new(error),
        ))),
    }
}

/// Returns explicit credentials or resolves ADC with optional impersonation.
/// ADC construction requires a Tokio runtime that stays alive and driven while
/// credentials are used, because their refresh task runs on that runtime.
pub(crate) fn build_credentials(
    explicit_creds: Option<Credentials>,
) -> Result<Credentials, VertexAiClientError> {
    if let Some(creds) = explicit_creds {
        Ok(creds)
    } else {
        // ADC construction spawns refresh work; refuse before reading any
        // credential source when the host has supplied no runtime context.
        tokio::runtime::Handle::try_current().map_err(|_| VertexAiClientError::RuntimeRequired)?;
        let source_credentials = credentials::Builder::default()
            .build()
            .map_err(|e| VertexAiClientError::SourceCredentials(Arc::new(e)))?;

        if let Ok(service_account) = std::env::var("GOOGLE_CLOUD_SERVICE_ACCOUNT") {
            credentials::impersonated::Builder::from_source_credentials(source_credentials)
                .with_target_principal(service_account)
                .build()
                .map_err(|e| VertexAiClientError::ImpersonatedCredentials(Arc::new(e)))
        } else {
            Ok(source_credentials)
        }
    }
}

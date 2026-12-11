use google_cloud_aiplatform_v1 as vertexai;
use google_cloud_auth::build_errors;
use google_cloud_auth::credentials::Credentials;
use google_cloud_gax::client_builder;
use std::sync::Arc;
use thiserror::Error;
use tokio::sync::OnceCell;

use crate::anthropic::RawPredict;
use crate::auth::{build_credentials, resolve_headers};
use crate::completion::GenerateContent;
use crate::embedding::PredictEmbedding;
use rig_core::Model;
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::error::ProviderError;
use rig_core::http_client::{DynHttpClient, HeaderMap, HttpClientExt};
use rig_core::providers::google_tts::GoogleTts;
use rig_core::wire::{Encoded, Wire, WireFrame};

// Env vars and terminology (location, project) chosen to match google genai client
// https://googleapis.github.io/python-genai/genai.html#genai.client.Client

/// Default model-resource location, used when neither the builder nor environment sets one.
pub const DEFAULT_LOCATION: &str = "global";

/// The Vertex AI API host serving `location`.
pub(crate) fn host_for_location(location: &str) -> String {
    match location {
        "global" => "aiplatform.googleapis.com".to_owned(),
        "us" | "eu" => format!("aiplatform.{location}.rep.googleapis.com"),
        region => format!("{region}-aiplatform.googleapis.com"),
    }
}

#[derive(Clone, Debug, Error)]
pub enum VertexAiClientError {
    #[error(
        "Google Cloud project is required. Set it via `VertexAiBuilder::with_project()` or `GOOGLE_CLOUD_PROJECT`"
    )]
    MissingProject,
    #[error(
        "construct Vertex ADC credentials inside a Tokio runtime context; the host must retain and drive that runtime"
    )]
    RuntimeRequired,
    /// Application Default Credentials could not be resolved.
    #[error("failed to build source credentials")]
    SourceCredentials(#[source] Arc<build_errors::Error>),
    /// `GOOGLE_CLOUD_SERVICE_ACCOUNT` impersonation could not be set up.
    #[error("failed to build impersonated credentials")]
    ImpersonatedCredentials(#[source] Arc<build_errors::Error>),
    /// The SDK prediction service could not be built. Shared through `Arc`
    /// because every clone of a client reports the same cached failure.
    #[error("failed to build Vertex AI prediction service")]
    PredictionService(#[source] Arc<client_builder::Error>),
    #[error(
        "a supplied `PredictionService` already carries its own credentials; drop either `VertexAiBuilder::with_credentials()` or `VertexAiBuilder::with_prediction_service()`"
    )]
    ConflictingCredentials,
    /// A Claude request needs Google credentials, which a client built on a
    /// supplied prediction service does not hold.
    #[error(
        "Claude requests need Google credentials; build the client without `VertexAiBuilder::with_prediction_service()`"
    )]
    NoCredentials,
    /// Extra HTTP headers cannot be forwarded through a host-supplied SDK
    /// prediction service.
    #[error(
        "extra headers require the HTTP transport; drop either `VertexAiBuilder::with_headers()` or `VertexAiBuilder::with_prediction_service()`"
    )]
    HeadersUnsupportedOnPredictionService,
    /// The credentials produced no request headers.
    #[error("failed to get Google credentials headers")]
    Credentials(#[source] Arc<google_cloud_auth::errors::CredentialsError>),
    /// The credentials belong to a non-default universe domain while no custom
    /// REST base URL was configured.
    #[error("credentials universe domain `{found}` does not match `googleapis.com`")]
    UniverseDomainMismatch { found: String },
}

#[derive(Clone, Debug)]
pub struct VertexAiBuilder {
    project: Option<String>,
    location: Option<String>,
    credentials: Option<Credentials>,
    prediction_service: Option<vertexai::client::PredictionService>,
    http: Option<DynHttpClient>,
    headers: HeaderMap,
    base_url: Option<String>,
}

impl VertexAiBuilder {
    pub fn new() -> Self {
        Self {
            project: None,
            location: None,
            credentials: None,
            prediction_service: None,
            http: None,
            headers: HeaderMap::new(),
            base_url: None,
        }
    }

    /// Set the Google Cloud project ID explicitly.
    ///
    /// If not set, will fall back to `GOOGLE_CLOUD_PROJECT` environment variable.
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Set the Google Cloud location explicitly.
    ///
    /// If not set, will fall back to `GOOGLE_CLOUD_LOCATION` environment variable,
    /// or default to "global" if the env var is also not set.
    pub fn with_location(mut self, location: impl Into<String>) -> Self {
        self.location = Some(location.into());
        self
    }

    /// Set credentials explicitly.
    ///
    /// If not set, will build credentials from Application Default Credentials (ADC),
    /// with optional service account impersonation if `GOOGLE_CLOUD_SERVICE_ACCOUNT` is set.
    pub fn with_credentials(mut self, credentials: Credentials) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// Use a Vertex AI prediction service the host already built.
    ///
    /// The SDK client carries its own endpoint, credentials, transport,
    /// retry and universe-domain settings: this crate takes it as given and
    /// never rebuilds it, resolves Application Default Credentials for it, or
    /// picks an endpoint of its own. `project` and `location` still have to be
    /// configured here (explicitly or from the environment), because they name
    /// the model resource in the request rather than the connection.
    ///
    /// Combining this with [`Self::with_credentials`] makes [`Self::build`]
    /// return [`VertexAiClientError::ConflictingCredentials`].
    ///
    /// ```no_run
    /// # use google_cloud_aiplatform_v1::client::PredictionService;
    /// # async fn example() -> anyhow::Result<()> {
    /// let service = PredictionService::builder()
    ///     .with_endpoint("https://us-central1-aiplatform.googleapis.com")
    ///     .build()
    ///     .await?;
    /// let client = rig_vertexai::VertexAi::builder()
    ///     .with_project("my-project")
    ///     .with_location("us-central1")
    ///     .with_prediction_service(service)
    ///     .build()?;
    /// # let _ = client;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_prediction_service(
        mut self,
        prediction_service: vertexai::client::PredictionService,
    ) -> Self {
        self.prediction_service = Some(prediction_service);
        self
    }

    /// Send HTTP requests (Gemini REST, Claude, `:predict` embeddings, and
    /// Cloud TTS) through `http` instead of the shared reqwest client.
    pub fn with_http_client(mut self, http: impl HttpClientExt + 'static) -> Self {
        self.http = Some(DynHttpClient::new(http));
        self
    }

    /// Attach extra HTTP headers (such as Vertex flex-tier headers) to every
    /// outbound request made by this client. Repeated calls merge headers.
    ///
    /// Combining non-empty extra headers with [`Self::with_prediction_service`]
    /// fails [`Self::build`] with
    /// [`VertexAiClientError::HeadersUnsupportedOnPredictionService`].
    pub fn with_headers(mut self, headers: HeaderMap) -> Self {
        self.headers.extend(headers);
        self
    }

    /// Override the Vertex AI REST API origin (defaults to
    /// `https://{location}-aiplatform.googleapis.com` or
    /// `https://aiplatform.googleapis.com` for `global`).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Build the client with the configured values, falling back to environment variables where not set.
    ///
    /// Without a supplied prediction service this resolves credentials now
    /// (see [`VertexAi::from_env`] for the runtime that entails) and builds the
    /// Vertex AI client lazily on first use via [`VertexAi::inner`].
    pub fn build(self) -> Result<VertexAi, VertexAiClientError> {
        let project = self
            .project
            .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
            .ok_or(VertexAiClientError::MissingProject)?;

        let location = self
            .location
            .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
            .unwrap_or_else(|| DEFAULT_LOCATION.to_string());

        let service = match self.prediction_service {
            Some(prediction_service) => {
                if self.credentials.is_some() {
                    return Err(VertexAiClientError::ConflictingCredentials);
                }
                if !self.headers.is_empty() {
                    return Err(VertexAiClientError::HeadersUnsupportedOnPredictionService);
                }
                PredictionServiceSource::Supplied(prediction_service)
            }
            None => PredictionServiceSource::Deferred {
                credentials: build_credentials(self.credentials)?,
                client: Arc::new(OnceCell::new()),
            },
        };

        let custom_http = self.http.is_some();
        Ok(VertexAi {
            project,
            location,
            service,
            http: self.http.unwrap_or_else(rig_reqwest::shared),
            custom_http,
            headers: self.headers,
            base_url: self.base_url,
        })
    }
}

impl Default for VertexAiBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Supplied or lazily initialized prediction service.
/// Construction does not verify connectivity or authenticate requests.
#[derive(Clone, Debug)]
enum PredictionServiceSource {
    /// Builds the SDK client on first use and shares the completed result,
    /// including errors, across clones. Correcting settings requires a new client.
    Deferred {
        credentials: Credentials,
        client: Arc<OnceCell<Result<vertexai::client::PredictionService, VertexAiClientError>>>,
    },
    /// The host built the SDK client and owns its lifetime, endpoint and
    /// credentials. Cancelling one completion never touches it.
    Supplied(vertexai::client::PredictionService),
}

#[derive(Clone, Debug)]
pub struct VertexAi {
    project: String,
    location: String,
    service: PredictionServiceSource,
    /// The HTTP transport REST requests travel on.
    http: DynHttpClient,
    /// True when the caller explicitly configured `with_http_client`.
    custom_http: bool,
    /// Extra HTTP headers applied to every outbound request before auth headers.
    headers: HeaderMap,
    /// Optional REST API origin override.
    base_url: Option<String>,
}

impl VertexAi {
    /// Creates a builder using environment values for unset project and location.
    /// See [`VertexAiBuilder::build`] for credential and runtime requirements.
    pub fn builder() -> VertexAiBuilder {
        VertexAiBuilder::new()
    }

    /// Create a new client using environment variables for project, location, and credentials.
    ///
    /// Reads from:
    /// - `GOOGLE_CLOUD_PROJECT` (required)
    /// - `GOOGLE_CLOUD_LOCATION` (optional, defaults to "global")
    /// - `GOOGLE_CLOUD_SERVICE_ACCOUNT` (optional, for service account impersonation)
    ///
    pub fn new() -> Result<Self, VertexAiClientError> {
        VertexAiBuilder::new().build()
    }

    /// Create a client using environment variables for project, location, and credentials.
    ///
    /// Reads from:
    /// - `GOOGLE_CLOUD_PROJECT` (required)
    /// - `GOOGLE_CLOUD_LOCATION` (optional, defaults to "global")
    /// - `GOOGLE_CLOUD_SERVICE_ACCOUNT` (optional, for service account impersonation)
    ///
    /// Requires a Tokio runtime context or returns [`VertexAiClientError::RuntimeRequired`].
    /// Keep that runtime alive and driven for the client's lifetime: credential
    /// construction spawns a refresh task on it. A supplied service through
    /// [`VertexAiBuilder::with_prediction_service`] bypasses credential resolution.
    pub fn from_env() -> Result<Self, VertexAiClientError> {
        VertexAi::new()
    }

    /// The `GenerateContent` model for `model`.
    pub fn completion(&self, model: impl Into<String>) -> Model<GenerateContent, Self> {
        Model::new(GenerateContent::new(model), self.clone())
    }

    /// The Claude model `model` (`claude-sonnet-4-6`,
    /// `claude-haiku-4-5@20251001`), served through the `anthropic`
    /// publisher. See [`crate::anthropic`].
    pub fn anthropic(&self, model: impl Into<String>) -> Model<RawPredict, Self> {
        let mut wire = RawPredict::new(&self.project, &self.location, model);
        if let Some(ref origin) = self.base_url {
            wire.messages.provider.base_url = format!(
                "{}/v1/projects/{}/locations/{}/publishers/anthropic/models",
                origin.trim_end_matches('/'),
                self.project,
                self.location
            );
        }
        Model::new(wire, self.clone())
    }

    /// Build a [`PredictEmbedding`] wire targeting this client's project,
    /// location, and optional base URL override.
    #[must_use]
    pub fn predict_embedding(&self, model: impl Into<String>) -> PredictEmbedding {
        let wire = PredictEmbedding::new(&self.project, &self.location, model);
        match &self.base_url {
            Some(origin) => wire.with_base_url(origin.clone()),
            None => wire,
        }
    }

    /// The regional `:predict` text embedding model for `model`.
    pub fn embedding(&self, model: impl Into<String>) -> Model<PredictEmbedding, Self> {
        Model::new(self.predict_embedding(model), self.clone())
    }

    /// Bind a configured [`PredictEmbedding`] wire (with dimensions, task type,
    /// or `autoTruncate`) to this client.
    pub fn embedding_with(&self, wire: PredictEmbedding) -> Model<PredictEmbedding, Self> {
        Model::new(wire, self.clone())
    }

    /// Bind a [`GoogleTts`] wire to this client's ADC credentials, extra
    /// headers, and HTTP transport.
    pub fn google_tts(&self, wire: GoogleTts) -> Model<GoogleTts, Self> {
        Model::new(wire, self.clone())
    }

    pub fn project(&self) -> &str {
        &self.project
    }

    pub fn location(&self) -> &str {
        &self.location
    }

    /// Extra HTTP headers applied to every outbound request.
    pub fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    /// Resolved Vertex AI REST origin (`https://{host}` unless overridden via
    /// [`VertexAiBuilder::with_base_url`]).
    #[must_use]
    pub fn rest_origin(&self) -> String {
        match &self.base_url {
            Some(origin) => origin.trim_end_matches('/').to_owned(),
            None => format!("https://{}", host_for_location(&self.location)),
        }
    }

    /// The Google credentials this client resolved; `None` for a client
    /// built on a supplied prediction service.
    pub fn credentials(&self) -> Option<&Credentials> {
        match &self.service {
            PredictionServiceSource::Deferred { credentials, .. } => Some(credentials),
            PredictionServiceSource::Supplied(_) => None,
        }
    }

    /// The HTTP transport REST requests travel on.
    pub(crate) fn http(&self) -> &DynHttpClient {
        &self.http
    }

    /// True when the caller configured HTTP-level options (`with_headers`,
    /// `with_http_client`, or `with_base_url`) that require the REST path
    /// rather than the default SDK `PredictionService`.
    pub(crate) fn prefers_rest(&self) -> bool {
        self.custom_http || !self.headers.is_empty() || self.base_url.is_some()
    }

    /// Send an HTTP wire payload through `self.http`, applying `self.headers`
    /// first and fresh Google credential headers second so static headers can
    /// never shadow authentication headers.
    pub(crate) fn send_signed_http<W>(
        &self,
        mut payload: Encoded,
        exchange: Exchange,
    ) -> Opening<WireFrame>
    where
        W: Wire<Payload = Encoded, Frame = WireFrame>,
    {
        let client = self.clone();
        Opening::new(async move {
            let credentials = client
                .credentials()
                .ok_or_else(|| ProviderError::request(VertexAiClientError::NoCredentials))?;
            if client.base_url.is_none()
                && let Some(domain) = credentials.universe_domain().await
                && domain != "googleapis.com"
            {
                return Err(ProviderError::request(
                    VertexAiClientError::UniverseDomainMismatch { found: domain },
                ));
            }
            let auth = resolve_headers(credentials).await?;
            payload.request.headers_mut().extend(client.headers.clone());
            payload.request.headers_mut().extend(auth);
            <_ as Transport<W>>::send(client.http(), payload, exchange).await
        })
    }

    /// The underlying Vertex AI prediction service, built on first use unless
    /// the host supplied one. A completed initialization error is cached across
    /// all clones; correct construction settings by building a new client.
    /// Request retry policy remains owned by the SDK.
    pub async fn inner(&self) -> Result<&vertexai::client::PredictionService, VertexAiClientError> {
        match &self.service {
            PredictionServiceSource::Supplied(service) => Ok(service),
            PredictionServiceSource::Deferred {
                credentials,
                client,
            } => client
                .get_or_init(|| async {
                    vertexai::client::PredictionService::builder()
                        .with_credentials(credentials.clone())
                        .build()
                        .await
                        .map_err(|error| VertexAiClientError::PredictionService(Arc::new(error)))
                })
                .await
                .as_ref()
                .map_err(Clone::clone),
        }
    }
}

impl Transport<GoogleTts> for VertexAi {
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        self.send_signed_http::<GoogleTts>(payload, exchange)
    }
}

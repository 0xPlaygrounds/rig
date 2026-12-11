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
use crate::google_tts::GoogleTts;
use futures::StreamExt;
use rig_core::Model;
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::error::ProviderError;
use rig_core::http_client::{DynHttpClient, HeaderMap, HttpClientExt};
use rig_core::json_utils::remove_preserving_order;
use rig_core::providers::gemini::streaming::GenerateContentChunk;
use rig_core::wire::{Body, Encoded, Framing, Mode, Wire, WireFrame};
use std::fmt;

// Env vars and terminology (location, project) chosen to match google genai client
// https://googleapis.github.io/python-genai/genai.html#genai.client.Client

/// Default model-resource location, used when neither the builder nor environment sets one.
pub const DEFAULT_LOCATION: &str = "global";

/// Validate a Vertex AI location identifier as a single ASCII DNS label.
pub(crate) fn validate_location(location: &str) -> Result<(), VertexAiClientError> {
    let valid = !location.is_empty()
        && location.len() <= 63
        && location
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && !location.starts_with('-')
        && !location.ends_with('-');
    if valid {
        Ok(())
    } else {
        Err(VertexAiClientError::InvalidResourceIdentifier { field: "location" })
    }
}

/// Validate a single URL resource segment (`project` or `model`).
pub(crate) fn validate_resource_segment(
    field: &'static str,
    value: &str,
) -> Result<(), VertexAiClientError> {
    let valid = !value.is_empty()
        && value != "."
        && value != ".."
        && !value.contains("..")
        && value.bytes().all(|b| {
            (b.is_ascii_graphic() && !matches!(b, b'/' | b'\\' | b'?' | b'#' | b'%' | b'@'))
                || (field == "model" && b == b'@')
        });
    if valid {
        Ok(())
    } else {
        Err(VertexAiClientError::InvalidResourceIdentifier { field })
    }
}

/// True when `host` is a loopback address safe for local `http://` testing.
fn is_loopback_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]")
        || host.strip_suffix(".localhost").is_some()
}

/// True when `host` is `googleapis.com` or a subdomain of `googleapis.com`.
fn is_google_api_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("googleapis.com")
        || host
            .len()
            .checked_sub(".googleapis.com".len())
            .and_then(|start| host.get(start..))
            .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".googleapis.com"))
}

/// Validate a REST base URL (must be `https://`, or `http://` on loopback,
/// with no query parameters).
pub(crate) fn validate_https_or_loopback_origin(raw: &str) -> Result<String, VertexAiClientError> {
    let trimmed = raw.trim().trim_end_matches('/');
    let uri: http::Uri = trimmed
        .parse()
        .map_err(|_| VertexAiClientError::InvalidBaseUrl)?;
    let scheme = uri
        .scheme_str()
        .ok_or(VertexAiClientError::InvalidBaseUrl)?;
    let host = uri.host().ok_or(VertexAiClientError::InvalidBaseUrl)?;
    if uri.query().is_some() {
        return Err(VertexAiClientError::InvalidBaseUrl);
    }
    let allowed = match scheme {
        "https" => true,
        "http" => is_loopback_host(host),
        _ => false,
    };
    if !allowed {
        return Err(VertexAiClientError::InvalidBaseUrl);
    }
    Ok(trimmed.to_owned())
}

/// The Vertex AI API host serving `location`.
pub(crate) fn host_for_location(location: &str) -> Result<String, VertexAiClientError> {
    validate_location(location)?;
    Ok(match location {
        "global" => "aiplatform.googleapis.com".to_owned(),
        "us" | "eu" => format!("aiplatform.{location}.rep.googleapis.com"),
        region => format!("{region}-aiplatform.googleapis.com"),
    })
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
    /// HTTP transport overrides (`with_http_client`, `with_base_url`) cannot
    /// be combined with a host-supplied SDK prediction service.
    #[error(
        "HTTP transport options cannot be combined with a supplied `PredictionService`; configure the endpoint on `PredictionService::builder()` or drop `with_prediction_service()`"
    )]
    HttpOptionsUnsupportedOnPredictionService,
    /// The credentials produced no request headers.
    #[error("failed to get Google credentials headers")]
    Credentials(#[source] Arc<google_cloud_auth::errors::CredentialsError>),
    /// The credential provider returned no `Authorization` header.
    #[error("Google credentials returned no Authorization header")]
    MissingAuthHeaders,
    /// The credentials belong to a non-default universe domain while targeting
    /// a `googleapis.com` endpoint.
    #[error("credentials universe domain `{found}` does not match `googleapis.com`")]
    UniverseDomainMismatch { found: String },
    /// A configured Vertex AI resource identifier (`project`, `location`, or
    /// `model`) contains invalid URI characters.
    #[error("invalid Vertex AI {field} identifier")]
    InvalidResourceIdentifier { field: &'static str },
    /// A configured REST base URL is not a valid `https://` (or loopback
    /// `http://`) origin without query parameters.
    #[error("invalid Vertex AI base URL: expected https:// or loopback http:// without query")]
    InvalidBaseUrl,
}

#[derive(Clone)]
pub struct VertexAiBuilder {
    project: Option<String>,
    location: Option<String>,
    credentials: Option<Credentials>,
    prediction_service: Option<vertexai::client::PredictionService>,
    http: Option<DynHttpClient>,
    headers: HeaderMap,
    base_url: Option<String>,
}

impl fmt::Debug for VertexAiBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let header_names: Vec<&str> = self.headers.keys().map(http::HeaderName::as_str).collect();
        f.debug_struct("VertexAiBuilder")
            .field("project", &self.project)
            .field("location", &self.location)
            .field("has_credentials", &self.credentials.is_some())
            .field("has_prediction_service", &self.prediction_service.is_some())
            .field("has_custom_http", &self.http.is_some())
            .field("header_names", &header_names)
            .field("base_url", &self.base_url)
            .finish()
    }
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
        validate_resource_segment("project", &project)?;

        let location = self
            .location
            .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
            .unwrap_or_else(|| DEFAULT_LOCATION.to_string());
        validate_location(&location)?;

        let base_url = self
            .base_url
            .as_deref()
            .map(validate_https_or_loopback_origin)
            .transpose()?;

        let service = match self.prediction_service {
            Some(prediction_service) => {
                if self.credentials.is_some() {
                    return Err(VertexAiClientError::ConflictingCredentials);
                }
                if !self.headers.is_empty() {
                    return Err(VertexAiClientError::HeadersUnsupportedOnPredictionService);
                }
                if self.http.is_some() || base_url.is_some() {
                    return Err(VertexAiClientError::HttpOptionsUnsupportedOnPredictionService);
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
            base_url,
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

#[derive(Clone)]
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

impl fmt::Debug for VertexAi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let header_names: Vec<&str> = self.headers.keys().map(http::HeaderName::as_str).collect();
        f.debug_struct("VertexAi")
            .field("project", &self.project)
            .field("location", &self.location)
            .field("custom_http", &self.custom_http)
            .field("header_names", &header_names)
            .field("base_url", &self.base_url)
            .finish_non_exhaustive()
    }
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
            None => format!(
                "https://{}",
                host_for_location(&self.location)
                    .unwrap_or_else(|_| "aiplatform.googleapis.com".to_owned())
            ),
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

    /// Send an HTTP wire payload through `self.http`, validating the request
    /// destination, checking the credential universe against the target host,
    /// and applying `self.headers` first and fresh Google credential headers
    /// second so static headers can never shadow authentication headers.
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
            let uri = payload.request.uri();
            let scheme = uri
                .scheme_str()
                .ok_or_else(|| ProviderError::request(VertexAiClientError::InvalidBaseUrl))?;
            let host = uri
                .host()
                .ok_or_else(|| ProviderError::request(VertexAiClientError::InvalidBaseUrl))?;
            if scheme != "https" && !(scheme == "http" && is_loopback_host(host)) {
                return Err(ProviderError::request(VertexAiClientError::InvalidBaseUrl));
            }
            if is_google_api_host(host)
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

    /// Send a Vertex AI Gemini `GenerateContent` request over REST
    /// (`:generateContent` unary or `:streamGenerateContent?alt=sse`
    /// streaming), validating the per-request model identifier before signing.
    pub(crate) fn send_generate_content_rest(
        &self,
        request: vertexai::model::GenerateContentRequest,
        exchange: Exchange,
    ) -> Opening<GenerateContentChunk> {
        let model_id = request.model.clone();
        if let Err(err) = validate_resource_segment("model", &model_id) {
            return Opening::failed(ProviderError::request(err));
        }
        let method = match exchange.mode {
            Mode::Unary => "generateContent",
            Mode::Streaming => "streamGenerateContent?alt=sse",
        };
        let uri = format!(
            "{}/v1/projects/{}/locations/{}/publishers/google/models/{model_id}:{method}",
            self.rest_origin(),
            self.project(),
            self.location(),
        );
        let mut body_value = match serde_json::to_value(&request) {
            Ok(value) => value,
            Err(err) => return Opening::failed(ProviderError::request(err)),
        };
        if let Some(obj) = body_value.as_object_mut() {
            remove_preserving_order(obj, "model");
        }
        let bytes = match serde_json::to_vec(&body_value) {
            Ok(bytes) => bytes,
            Err(err) => return Opening::failed(ProviderError::request(err)),
        };
        let http_req = match http::Request::post(uri)
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::Bytes(bytes))
        {
            Ok(req) => req,
            Err(err) => return Opening::failed(ProviderError::request(err)),
        };
        let framing = match exchange.mode {
            Mode::Unary => Framing::Whole,
            Mode::Streaming => Framing::Sse,
        };
        let encoded = Encoded::new(http_req, framing);
        let opening = self.send_signed_http::<PredictEmbedding>(encoded, exchange);
        Opening::new(async move {
            let opened = opening.await?;
            Ok(opened.map_frames(|frames| frames.map(|item| item.and_then(parse_rest_chunk))))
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

fn parse_rest_chunk(frame: WireFrame) -> Result<GenerateContentChunk, ProviderError> {
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(frame.as_bytes())
        .map_err(|err| {
            ProviderError::Response(format!(
                "invalid Vertex AI GenerateContent JSON chunk: {err}"
            ))
        })?;
    Ok(GenerateContentChunk(map))
}

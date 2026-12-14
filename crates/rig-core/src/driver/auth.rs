//! Per-request HTTP and WebSocket credential signing via
//! [`HttpCredentialSource`] and [`Signed`].
//!
//! ```no_run
//! use rig_core::driver::{Signed, StaticBearer};
//! use rig_core::http_client::DynHttpClient;
//!
//! # fn wrap(http: DynHttpClient) -> Signed<DynHttpClient, StaticBearer> {
//! Signed::new(http, StaticBearer::new("ya29.example"))
//! # }
//! ```

use std::fmt;
use std::future::Future;
use std::sync::Arc;

use crate::error::ProviderError;
use crate::http_client::{
    self, Error, HeaderMap, HttpClientExt, NoBody, Request, RequestBody, Response,
};
use crate::wasm_compat::{WasmBoxedStream, WasmCompatSend, WasmCompatSync};
use crate::wire::Secret;
use crate::ws_client::{ConnectOptions, WebSocket, WebSocketClientExt};

/// Produces fresh authentication headers (such as OAuth bearer tokens or
/// Google ADC headers) on every HTTP or WebSocket request.
pub trait HttpCredentialSource: WasmCompatSend + WasmCompatSync + 'static {
    /// Resolve headers to inject on the outbound request.
    fn auth_headers(
        &self,
    ) -> impl Future<Output = Result<HeaderMap, ProviderError>> + WasmCompatSend;
}

/// Static `Authorization: Bearer <token>` [`HttpCredentialSource`].
#[derive(Clone, Debug)]
pub struct StaticBearer(Secret);

impl StaticBearer {
    /// Wrap a bearer token inside a redacted [`Secret`].
    #[must_use]
    pub fn new(token: impl Into<String>) -> Self {
        Self(Secret::from(token.into()))
    }
}

impl HttpCredentialSource for StaticBearer {
    async fn auth_headers(&self) -> Result<HeaderMap, ProviderError> {
        let mut headers = HeaderMap::new();
        let mut value = http::HeaderValue::from_str(&format!("Bearer {}", self.0.expose()))
            .map_err(|_| ProviderError::request("invalid bearer token header"))?;
        value.set_sensitive(true);
        headers.insert(http::header::AUTHORIZATION, value);
        Ok(headers)
    }
}

/// Transport decorator that resolves [`HttpCredentialSource`] headers (plus
/// optional static extra headers) on every HTTP or WebSocket request.
///
/// Extra headers are applied before credential headers so static headers can
/// never shadow fresh authentication headers. `Debug` never reveals header
/// values or credentials.
pub struct Signed<H, C> {
    inner: H,
    credentials: Arc<C>,
    extra_headers: HeaderMap,
}

impl<H: Clone, C> Clone for Signed<H, C> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            credentials: Arc::clone(&self.credentials),
            extra_headers: self.extra_headers.clone(),
        }
    }
}

impl<H, C> fmt::Debug for Signed<H, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Signed")
            .field("extra_header_count", &self.extra_headers.len())
            .finish_non_exhaustive()
    }
}

impl<H, C: HttpCredentialSource> Signed<H, C> {
    /// Wrap `inner` with `credentials`.
    #[must_use]
    pub fn new(inner: H, credentials: C) -> Self {
        Self {
            inner,
            credentials: Arc::new(credentials),
            extra_headers: HeaderMap::new(),
        }
    }

    /// Wrap `inner` with a shared `Arc<C>` credential source.
    #[must_use]
    pub fn shared(inner: H, credentials: Arc<C>) -> Self {
        Self {
            inner,
            credentials,
            extra_headers: HeaderMap::new(),
        }
    }

    /// Merge static extra headers into every outbound request before credential
    /// headers are applied.
    #[must_use]
    pub fn with_headers(mut self, headers: HeaderMap) -> Self {
        self.extra_headers.extend(headers);
        self
    }

    /// Borrow the underlying transport.
    #[must_use]
    pub fn inner(&self) -> &H {
        &self.inner
    }
}

fn credential_error_to_http(error: ProviderError) -> http_client::Error {
    if error.is_retryable() {
        http_client::Error::transient(error)
    } else {
        http_client::Error::permanent(error)
    }
}

impl<H, C> HttpClientExt for Signed<H, C>
where
    H: HttpClientExt + Clone + 'static,
    C: HttpCredentialSource,
{
    fn send(
        &self,
        mut req: Request<RequestBody>,
    ) -> impl Future<
        Output = Result<
            Response<WasmBoxedStream<'static, Result<http_client::Bytes, Error>>>,
            Error,
        >,
    > + WasmCompatSend
    + 'static {
        let inner = self.inner.clone();
        let credentials = Arc::clone(&self.credentials);
        let extra = self.extra_headers.clone();
        async move {
            let auth = credentials
                .auth_headers()
                .await
                .map_err(credential_error_to_http)?;
            req.headers_mut().extend(extra);
            req.headers_mut().extend(auth);
            inner.send(req).await
        }
    }
}

impl<H, C> WebSocketClientExt for Signed<H, C>
where
    H: WebSocketClientExt + 'static,
    C: HttpCredentialSource,
{
    fn connect(
        &self,
        mut request: Request<NoBody>,
        options: ConnectOptions,
    ) -> impl Future<Output = Result<WebSocket, Error>> + WasmCompatSend {
        let inner = self.inner.clone();
        let credentials = Arc::clone(&self.credentials);
        let extra = self.extra_headers.clone();
        async move {
            let auth = credentials
                .auth_headers()
                .await
                .map_err(credential_error_to_http)?;
            request.headers_mut().extend(extra);
            request.headers_mut().extend(auth);
            inner.connect(request, options).await
        }
    }
}

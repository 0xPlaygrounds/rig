//! Type-erased HTTP transport with optional middleware.
//! Without middleware, requests and responses pass through unchanged.
//!
//! ```
//! use rig_http::http_client::{DynHttpClient, HttpClientExt};
//!
//! fn erase(client: impl HttpClientExt + 'static) -> DynHttpClient {
//!     DynHttpClient::new(client)
//! }
//! ```

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use http::{Request, Response};

use super::middleware::{Exchange, HttpMiddleware};
use super::{Bytes, Error, HttpClientExt, RequestBody};
use crate::wasm_compat::{WasmBoxedFuture, WasmBoxedStream, WasmCompatSend, WasmCompatSync};

/// Object-safe mirror of [`HttpClientExt`] with a boxed future. Private: the
/// only way to reach it is through [`DynHttpClient`].
pub(crate) trait ErasedHttpClient: WasmCompatSend + WasmCompatSync {
    fn send_boxed(
        &self,
        req: Request<RequestBody>,
    ) -> WasmBoxedFuture<
        'static,
        Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    >;
}

impl<H> ErasedHttpClient for H
where
    H: HttpClientExt + 'static,
{
    fn send_boxed(
        &self,
        req: Request<RequestBody>,
    ) -> WasmBoxedFuture<
        'static,
        Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > {
        Box::pin(self.send(req))
    }
}

/// A type-erased, cheaply cloneable HTTP transport.
///
/// Clones share the transport and middleware instances but copy the middleware
/// list. Erasing an already erased transport clones it without another layer.
/// `Debug` prints only the type name to avoid exposing transport credentials.
/// The transport is not serializable.
///
/// ```compile_fail
/// fn assert_serialize<T: serde::Serialize>() {}
/// assert_serialize::<rig_http::http_client::DynHttpClient>();
/// ```
#[derive(Clone)]
pub struct DynHttpClient {
    inner: Arc<dyn ErasedHttpClient>,
    /// Transport-boundary middleware, applied in attachment order around
    /// every request this handle sends. Cloned handles share the same stack.
    middleware: Vec<Arc<dyn HttpMiddleware>>,
}

impl DynHttpClient {
    /// Erase `http`. If `http` is already a `DynHttpClient`, this is a clone
    /// (its attached middleware included).
    pub fn new<H>(http: H) -> Self
    where
        H: HttpClientExt + 'static,
    {
        if let Some(already) = (&http as &dyn Any).downcast_ref::<DynHttpClient>() {
            return already.clone();
        }
        Self {
            inner: Arc::new(http),
            middleware: Vec::new(),
        }
    }

    /// Attach a transport-boundary [`HttpMiddleware`] to this handle.
    ///
    /// Hooks run in attachment order with the phases defined by [`HttpMiddleware`].
    /// Existing clones keep their previous stack. The underlying transport stays
    /// shared, so [`Self::ptr_eq`] is unaffected.
    pub fn with_middleware<M>(mut self, middleware: M) -> Self
    where
        M: HttpMiddleware + 'static,
    {
        self.middleware.push(Arc::new(middleware));
        self
    }

    /// Whether two handles share the same underlying transport.
    ///
    /// Compares the transport only: handles that differ in attached
    /// middleware but wrap the same transport still compare equal.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Run the request-side middleware phases: all header hooks in order,
    /// then, for a byte body, all body hooks in order (each seeing the final
    /// headers). A multipart form has no single serialized body to hand them.
    async fn apply_request_middleware(
        &self,
        parts: &mut http::request::Parts,
        body: RequestBody,
    ) -> Result<RequestBody, Error> {
        for mw in &self.middleware {
            let exchange = Exchange {
                method: &parts.method,
                uri: &parts.uri,
                extensions: &parts.extensions,
            };
            mw.before_request_headers(exchange, &mut parts.headers)
                .await?;
        }
        let RequestBody::Bytes(mut body) = body else {
            return Ok(body);
        };
        let exchange = Exchange {
            method: &parts.method,
            uri: &parts.uri,
            extensions: &parts.extensions,
        };
        for mw in &self.middleware {
            body = mw
                .before_request_body(exchange, &parts.headers, body)
                .await?;
        }
        Ok(RequestBody::Bytes(body))
    }
}

impl fmt::Debug for DynHttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DynHttpClient")
    }
}

impl HttpClientExt for DynHttpClient {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + WasmCompatSend
    + 'static {
        if self.middleware.is_empty() {
            return futures::future::Either::Left(self.inner.send_boxed(req));
        }
        let this = self.clone();
        let (mut parts, body) = req.into_parts();
        futures::future::Either::Right(async move {
            let body = this.apply_request_middleware(&mut parts, body).await?;
            let (method, uri, extensions) = (
                parts.method.clone(),
                parts.uri.clone(),
                parts.extensions.clone(),
            );
            let response = this
                .inner
                .send_boxed(Request::from_parts(parts, body))
                .await?;
            let exchange = Exchange {
                method: &method,
                uri: &uri,
                extensions: &extensions,
            };
            for mw in &this.middleware {
                mw.after_response(exchange, response.status(), response.headers())
                    .await?;
            }
            Ok(response)
        })
    }
}

#[cfg(test)]
mod tests;

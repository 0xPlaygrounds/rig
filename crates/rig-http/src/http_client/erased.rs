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
use super::{Error, HttpClientExt, RequestBody, ResponseBody};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend, WasmCompatSync};

/// Object-safe mirror of [`HttpClientExt`] with a boxed future. Private: the
/// only way to reach it is through [`DynHttpClient`].
pub(crate) trait ErasedHttpClient: WasmCompatSend + WasmCompatSync {
    fn send_boxed(
        &self,
        req: Request<RequestBody>,
    ) -> WasmBoxedFuture<'static, Result<Response<ResponseBody>, Error>>;
}

impl<H> ErasedHttpClient for H
where
    H: HttpClientExt + 'static,
{
    fn send_boxed(
        &self,
        req: Request<RequestBody>,
    ) -> WasmBoxedFuture<'static, Result<Response<ResponseBody>, Error>> {
        Box::pin(self.send(req))
    }
}

/// A type-erased, cheaply cloneable HTTP transport.
///
/// Clones share the transport and middleware stack until a clone adds a hook.
/// Erasing an already erased transport clones it without another layer.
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
    middleware: Option<Arc<Vec<Arc<dyn HttpMiddleware>>>>,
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
            middleware: None,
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
        Arc::make_mut(self.middleware.get_or_insert_default()).push(Arc::new(middleware));
        self
    }

    /// Whether two handles share the same underlying transport.
    ///
    /// Compares the transport only: handles that differ in attached
    /// middleware but wrap the same transport still compare equal.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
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
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let Some(middleware) = self.middleware.clone() else {
            return futures::future::Either::Left(self.inner.send_boxed(req));
        };
        let inner = self.inner.clone();
        let (mut parts, mut body) = req.into_parts();
        futures::future::Either::Right(async move {
            let exchange = Exchange {
                method: &parts.method,
                uri: &parts.uri,
                extensions: &parts.extensions,
            };
            for mw in middleware.iter() {
                mw.before_request_headers(exchange, &mut parts.headers)
                    .await?;
            }
            if let RequestBody::Bytes(mut bytes) = body {
                for mw in middleware.iter() {
                    bytes = mw
                        .before_request_body(exchange, &parts.headers, bytes)
                        .await?;
                }
                body = RequestBody::Bytes(bytes);
            }
            let (method, uri, extensions) = (
                parts.method.clone(),
                parts.uri.clone(),
                parts.extensions.clone(),
            );
            let response = inner.send_boxed(Request::from_parts(parts, body)).await?;
            let exchange = Exchange {
                method: &method,
                uri: &uri,
                extensions: &extensions,
            };
            for mw in middleware.iter() {
                mw.after_response(exchange, response.status(), response.headers())
                    .await?;
            }
            Ok(response)
        })
    }
}

#[cfg(test)]
mod tests;

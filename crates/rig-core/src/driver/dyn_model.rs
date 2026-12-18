//! A model erased to its operation: what a consumer stores when it holds
//! any model of one operation without naming its wire and transport. A
//! [`DynModel`] runs the same driver as the [`Model`] it was made from and
//! carries composable [`RequestPlan`] policy layers.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use super::policy::{PreparedCall, SharedClock, open_planned};
use super::{Exchange, Fallback, Limits, Model, PolicyClock, RequestLayer, RequestPlan, Transport};
use crate::error::ProviderError;
use crate::streaming::Streamed;
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::{Capabilities, Descriptor, Mode, Operation, Wire};

/// The erased endpoint leaf shared by [`Model`] and [`DynModel`]: describes
/// the wire, fits requests, and prepares single attempts without carrying
/// policy state.
pub(super) trait ErasedModel<Op: Operation>: WasmCompatSend + WasmCompatSync {
    fn describe(&self) -> Descriptor<'_>;

    fn idle_timeout(&self) -> Option<Duration>;

    fn request_fit(
        &self,
        request: &Op::Request,
        projection: crate::serve::Projection,
    ) -> crate::serve::RequestFit;

    fn prepare_attempt(
        &self,
        request: Op::Request,
        mode: Mode,
        call_span: Option<tracing::Span>,
        needs_prepare: bool,
        keep_prepared: bool,
    ) -> Result<PreparedCall<Op>, ProviderError>;
}

/// A model of one operation with its wire and transport erased. Clones share
/// the endpoint leaf. Built with [`Model::erase`], [`Model::layer`], or
/// `From<Model<W, T>>`, so a consumer takes `impl Into<DynModel<Op>>` and
/// accepts either.
///
/// Every call runs the same driver and [`RequestPlan`] policy engine: permits,
/// deadlines, fallbacks, retries, stall resends, hedges, limits, spans,
/// request ids, fold, and error enrichment.
///
/// ```no_run
/// use rig_core::embeddings::EmbeddingBatch;
/// use rig_core::vector_store::in_memory_store::InMemoryVectorStore;
/// use rig_core::{Model, providers::openai::{self, OpenAIConfig}};
///
/// # async fn example(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
/// let model = OpenAIConfig::from_env()?.connect(http).embedding(openai::TEXT_EMBEDDING_3_SMALL, None).erase();
/// let embeddings = EmbeddingBatch::new(["a document".to_owned()])?.embed(model.clone()).await?;
/// let index = InMemoryVectorStore::from_documents(embeddings).index(model);
/// # let _ = index;
/// # Ok(())
/// # }
/// ```
pub struct DynModel<Op: Operation> {
    pub(super) inner: Arc<dyn ErasedModel<Op>>,
    pub(super) plan: RequestPlan<Op>,
    pub(super) clock: SharedClock,
}

impl<W, T> Model<W, T>
where
    W: Wire,
    T: Transport<W>,
{
    /// Erase this model to its operation.
    pub fn erase(self) -> DynModel<W::Op> {
        DynModel {
            inner: Arc::new(self),
            plan: RequestPlan::default(),
            clock: SharedClock::default(),
        }
    }
}

impl<W, T> From<Model<W, T>> for DynModel<W::Op>
where
    W: Wire,
    T: Transport<W>,
{
    fn from(model: Model<W, T>) -> Self {
        model.erase()
    }
}

impl<Op: Operation> Clone for DynModel<Op> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            plan: self.plan.clone(),
            clock: self.clock.clone(),
        }
    }
}

impl<Op: Operation> fmt::Debug for DynModel<Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynModel")
            .field("name", &self.name())
            .field("id", &self.id())
            .finish()
    }
}

impl<Op: Operation> PartialEq for DynModel<Op> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner) && self.plan == other.plan
    }
}

impl<Op: Operation> DynModel<Op> {
    /// Compose a [`RequestLayer`] ([`PermitPool`](super::PermitPool),
    /// [`Deadline`](super::Deadline), [`RetryPolicy`](super::RetryPolicy),
    /// [`StallPolicy`](super::StallPolicy), [`Hedge`](super::Hedge),
    /// [`Fallback`], or [`Limits`]) onto this model.
    #[must_use]
    pub fn layer(mut self, layer: impl RequestLayer<Op>) -> Self {
        layer.apply(&mut self.plan);
        self
    }

    /// Apply response [`Limits`] (such as `max_response_bytes`) to this model.
    #[must_use]
    pub fn with_limits(self, limits: Limits) -> Self {
        self.layer(limits)
    }

    /// Replace the [`PolicyClock`] used by request layers and stream stall
    /// timers (for example with a deterministic test clock).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn PolicyClock>) -> Self {
        self.clock = SharedClock(clock);
        self
    }

    /// Compose this model with ordered fallback models using the default
    /// [`Fallback`] policy.
    #[must_use]
    pub fn with_fallbacks(self, fallbacks: impl IntoIterator<Item = impl Into<Self>>) -> Self {
        self.layer(Fallback::to(fallbacks))
    }

    /// Read the compiled [`RequestPlan`] attached to this model.
    #[must_use]
    pub fn plan(&self) -> &RequestPlan<Op> {
        &self.plan
    }

    /// The wire's provider descriptor name (`"anthropic"`).
    pub fn name(&self) -> &str {
        self.inner.describe().name
    }

    /// The model id the wire addresses, when the operation addresses one.
    pub fn id(&self) -> Option<&str> {
        self.inner.describe().model
    }

    /// The catalog facts of the model the wire addresses: the spec it was
    /// connected to, else the catalog's entry for its id. `None` for an
    /// operation that addresses no model, or a model the catalog does not
    /// list.
    pub fn spec(&self) -> Option<&crate::catalog::ModelSpec> {
        self.inner.describe().spec()
    }

    /// What a runtime accounts for about this model.
    pub fn capabilities(&self) -> Capabilities {
        self.inner.describe().capabilities
    }

    /// Send `request` and fold the whole reply into the operation's
    /// response; [`Model::call`] with the model erased. The call owns what
    /// it sends, so it can be spawned.
    pub fn call(
        &self,
        request: impl Into<Op::Request>,
    ) -> impl Future<Output = Result<Op::Response, ProviderError>> + WasmCompatSend + 'static {
        let request = request.into();
        let model = self.clone();
        let exchange = Exchange::new(Mode::Unary);
        async move { model.open(request, exchange)?.finish().await }
    }

    /// Open a streamed reply; [`Model::stream`] with the model erased.
    pub fn stream(&self, request: impl Into<Op::Request>) -> Result<Streamed<Op>, ProviderError> {
        self.open(request.into(), Exchange::new(Mode::Streaming))
    }

    /// [`Self::call`], with a failure paired with the request path of the
    /// reply that failed, for an operation whose errors name their route.
    pub(crate) async fn call_routed(
        &self,
        request: Op::Request,
    ) -> Result<Op::Response, (ProviderError, String)> {
        self.open(request, Exchange::new(Mode::Unary))
            .map_err(|error| (error, String::new()))?
            .finish_routed()
            .await
    }

    pub(crate) fn open(
        &self,
        request: Op::Request,
        exchange: Exchange,
    ) -> Result<Streamed<Op>, ProviderError> {
        open_planned(
            Arc::clone(&self.inner),
            &self.plan,
            &self.clock,
            request,
            exchange,
        )
    }
}

impl DynModel<crate::operation::Completion> {
    /// Project this request without sending it, as in [`Model::request_fit`].
    pub fn request_fit(
        &self,
        request: &crate::completion::CompletionRequest,
        projection: crate::serve::Projection,
    ) -> crate::serve::RequestFit {
        self.inner.request_fit(request, projection)
    }

    /// Every option of `request` this model would refuse, with nothing
    /// sent; [`Model::check`] with the model erased.
    ///
    /// ```no_run
    /// use rig_core::catalog::Catalog;
    /// use rig_core::completion::{CheckError, CompletionRequest, Effort};
    /// use rig_core::providers::registry::ConnectOptions;
    ///
    /// let model = Catalog::builtin().connect_with("openai/gpt-6-sol", ConnectOptions::new())?;
    /// let request = CompletionRequest::new("hi")
    ///     .temperature(0.2)
    ///     .reasoning(Effort::High);
    /// if let Err(CheckError::Unsupported(refused)) = model.check(&request) {
    ///     for refusal in refused {
    ///         println!("{refusal}");
    ///     }
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Model::check`].
    pub fn check(
        &self,
        request: &crate::completion::CompletionRequest,
    ) -> Result<(), crate::completion::CheckError> {
        super::check_with(request, self.inner.as_ref())
    }
}

#[cfg(test)]
mod tests;

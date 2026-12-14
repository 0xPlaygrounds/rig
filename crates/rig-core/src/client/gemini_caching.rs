//! The [`Caching`] transport and the cache book's I/O: the part of Gemini's
//! automatic caching that sends requests. What to read, create and retire is
//! decided by [`CacheBook`] in [`crate::providers::gemini::caching`], from
//! bytes alone.

use futures::{FutureExt, StreamExt};
use serde::Deserialize;

use crate::driver::{Exchange, Model, Opening, Transport};
use crate::error::ProviderError;
use crate::providers::gemini::cached_content::CachedContents;
use crate::providers::gemini::caching::{
    CacheBook, Create, DELETE_TIMEOUT, Lease, Parsed, Plan, cache_body, digests, is_user_text,
    parse, short_digest, stripped,
};
use crate::providers::gemini::completion::{GenerateContent, ThoughtReplay};
use crate::providers::internal::wire::classify_untyped_line;
use crate::wasm_compat::timeout;
use crate::wire::{Body, Encoded, Framing, Mode, WireEvent, WireFrame};

impl CacheBook {
    /// Keep each lease only if Google still has a cache under its name whose
    /// display name ends with the lease's digest. Returns how many survived.
    pub async fn prove<T>(&self, caches: &Model<CachedContents, T>) -> usize
    where
        T: Transport<CachedContents>,
    {
        let mut survived = 0;
        for lease in self.leases() {
            let alive = match caches.get(&lease.name).await {
                Ok(resource) => resource
                    .display_name
                    .as_deref()
                    .is_some_and(|name| name.ends_with(short_digest(&lease.digest))),
                Err(_) => false,
            };
            if alive {
                survived += 1;
            } else {
                self.lost(&lease);
            }
        }
        survived
    }

    /// Delete every cache in [`Self::leases`], keeping any whose delete fails,
    /// after waiting up to 10 seconds for a create in flight. It stops at the
    /// first delete with no answer in 10 seconds, and logs what is left. A
    /// cache already gone (403) counts as deleted.
    pub async fn close<T>(&self, caches: &Model<CachedContents, T>)
    where
        T: Transport<CachedContents>,
    {
        self.book().closes += 1;
        if timeout(DELETE_TIMEOUT, self.create.lock()).await.is_err() {
            tracing::warn!(target: "gemini.cache", "close gave up waiting for a cache create");
        }
        for lease in self.leases() {
            let Ok(result) = timeout(DELETE_TIMEOUT, caches.delete(&lease.name)).await else {
                let left: Vec<String> = self.leases().into_iter().map(|l| l.name).collect();
                let left = left.join(", ");
                tracing::warn!(target: "gemini.cache", %left, "cache delete timed out");
                return;
            };
            let gone = matches!(result, Ok(()) | Err(ProviderError::CacheExpired { .. }));
            if !gone {
                tracing::warn!(target: "gemini.cache", name = %lease.name, "cache delete failed");
                continue;
            }
            self.retired(&lease);
        }
    }
}

/// A transport that caches GenerateContent requests through `inner`, as
/// its [`CacheBook`] decides. Build it with [`Model::caching`].
#[derive(Clone)]
pub struct Caching<T> {
    inner: T,
    config: crate::providers::gemini::GeminiConfig,
    book: CacheBook,
    thought_replay: ThoughtReplay,
}

impl<T> std::fmt::Debug for Caching<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Caching")
            .field("book", &self.book)
            .field("thought_replay", &self.thought_replay)
            .finish_non_exhaustive()
    }
}

impl<T> Model<GenerateContent, T> {
    /// This model, reading and creating explicit caches as `book` decides.
    /// See [`crate::providers::gemini::caching`].
    pub fn caching(self, book: &CacheBook) -> Model<GenerateContent, Caching<T>> {
        let caching = Caching {
            inner: self.transport,
            config: self.wire.provider.clone(),
            book: book.clone(),
            thought_replay: self.wire.thought_replay,
        };
        Model::new(self.wire, caching)
    }
}

fn model_of(path: &str) -> Option<String> {
    let rest = path.split("/models/").nth(1)?;
    let (model, verb) = rest.split_once(':')?;
    let verb = verb.split('?').next()?;
    matches!(verb, "generateContent" | "streamGenerateContent").then(|| model.to_owned())
}

/// Whether the provider said the cache `error` is about is gone.
fn gone(error: &ProviderError) -> bool {
    use http::StatusCode;
    let status = error.provider_response_status();
    matches!(status, Some(StatusCode::FORBIDDEN | StatusCode::NOT_FOUND))
}

impl<T> Caching<T>
where
    T: Transport<GenerateContent>,
{
    /// Send one `cachedContents` request through the inner transport. Returns
    /// the reply's body.
    async fn resource(
        &self,
        method: http::Method,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<String, ProviderError> {
        let request = self
            .config
            .request(method, path)
            .header("Content-Type", "application/json")
            .body(Body::Bytes(body.unwrap_or_default()))
            .map_err(ProviderError::request)?;
        let exchange = Exchange::new(Mode::Unary);
        let request = Encoded::new(request, Framing::Whole);
        let mut frames = self.inner.send(request, exchange).await?.frames;
        let mut body = String::new();
        while let Some(frame) = frames.next_frame().await {
            body.push_str(&frame?.as_str());
        }
        Ok(body)
    }

    async fn delete(&self, lease: &Lease) {
        let path = format!("/v1beta/{}", lease.name);
        let request = self.resource(http::Method::DELETE, &path, None);
        let Ok(reply) = timeout(DELETE_TIMEOUT, request).await else {
            tracing::warn!(target: "gemini.cache", name = %lease.name, "cache delete timed out");
            return;
        };
        if let Err(error) = reply
            && !gone(&error)
        {
            let status = error.provider_response_status().map_or(0, |s| s.as_u16());
            tracing::warn!(target: "gemini.cache", name = %lease.name, status, "cache delete failed");
            return;
        }
        self.book.retired(lease);
    }

    /// Extend `lease`. Returns whether it can still be read.
    async fn extend(&self, lease: &Lease, ttl_secs: u64) -> bool {
        let body = format!("{{\"ttl\":\"{ttl_secs}s\"}}").into_bytes();
        let reply = self
            .resource(
                http::Method::PATCH,
                &format!("/v1beta/{}?updateMask=ttl", lease.name),
                Some(body),
            )
            .await;
        if let Err(error) = reply {
            if gone(&error) && self.book.owns(lease) {
                self.book.lost(lease);
            }
            return self.book.owns(lease);
        }
        let owned = self.book.extended(lease, ttl_secs);
        if !owned {
            self.delete(lease).await;
        }
        owned
    }

    /// Create the cache `create` describes, unless a live one already exists
    /// for its digest or the book closed since `plan`. Returns the lease to
    /// read. One that lands after a close stays in the book for a close to
    /// delete, and is not read.
    async fn create(
        &self,
        model: &str,
        parsed: &Parsed,
        create: &Create,
        plan: &Plan,
    ) -> Option<Lease> {
        let _single = self.book.create.lock().await;
        if self.book.book().closes != plan.closes {
            return None;
        }
        // Checked again under the lock: another request may have created it,
        // or the one the plan saw may have expired while this one waited.
        let existing = self.book.book().leases.get(&create.digest).cloned();
        if let Some(existing) = existing
            && existing.live_at(self.book.now())
        {
            return Some(existing);
        }
        let display_name = format!(
            "{}{}",
            self.book.display_prefix,
            short_digest(&create.digest)
        );
        let body = cache_body(model, parsed, create.covers, &display_name, create.ttl_secs)?;
        let reply = self
            .resource(http::Method::POST, "/v1beta/cachedContents", Some(body))
            .await;
        let reply = match reply {
            Ok(reply) => reply,
            Err(error) => {
                #[derive(Deserialize)]
                struct Envelope {
                    error: ErrorBody,
                }
                #[derive(Deserialize)]
                struct ErrorBody {
                    message: String,
                }
                let message = error
                    .provider_response_body()
                    .and_then(|body| known(classify_untyped_line::<Envelope>(body.as_bytes())))
                    .map_or_else(|| error.to_string(), |envelope| envelope.error.message);
                let status = error.provider_response_status().map(|s| s.as_u16());
                self.book
                    .create_failed(&plan.line, plan.coverable, status, message);
                return None;
            }
        };
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Resource {
            name: String,
            #[serde(default)]
            usage_metadata: Option<Usage>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Usage {
            #[serde(default)]
            total_token_count: u64,
        }
        let resource = known(classify_untyped_line::<Resource>(reply.as_bytes()))?;
        let tokens = resource
            .usage_metadata
            .map_or(0, |usage| usage.total_token_count);
        let lease = self
            .book
            .created(&plan.line, create, resource.name, tokens, model);
        if self.book.book().closes != plan.closes {
            tracing::warn!(target: "gemini.cache", name = %lease.name, "cache created during close");
            return None;
        }
        Some(lease)
    }
}

/// The decoded value of a classified payload, when it decoded.
fn known<T>(event: WireEvent<T>) -> Option<T> {
    match event {
        WireEvent::Known(value) => Some(value),
        _ => None,
    }
}

/// The final `cachedContentTokenCount` a reply frame reports, when the frame
/// ends the reply.
fn final_cached(frame: &WireFrame) -> Option<u64> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Usage {
        #[serde(default)]
        cached_content_token_count: u64,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Candidate {
        finish_reason: Option<String>,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Reply {
        usage_metadata: Option<Usage>,
        #[serde(default)]
        candidates: Vec<Candidate>,
    }
    let reply = known(classify_untyped_line::<Reply>(frame.as_str().as_bytes()))?;
    let finished = reply
        .candidates
        .iter()
        .any(|candidate| candidate.finish_reason.is_some());
    finished.then_some(reply.usage_metadata?.cached_content_token_count)
}

impl<T> Transport<GenerateContent> for Caching<T>
where
    T: Transport<GenerateContent>,
{
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        let this = self.clone();
        Opening::new(async move {
            let path = payload.request.uri().path().to_owned();
            let parsed = match payload.request.body() {
                Body::Bytes(bytes) => parse(bytes),
                Body::Multipart(_) => None,
            };
            let (Some(model), Some(parsed)) = (model_of(&path), parsed) else {
                return this.inner.send(payload, exchange).await;
            };
            if parsed.has_cached_content {
                return this.inner.send(payload, exchange).await;
            }

            let digested = digests(&model, &parsed);
            let roll_allowed = match this.thought_replay {
                ThoughtReplay::All => true,
                ThoughtReplay::CurrentTurn => {
                    parsed.contents.last().is_some_and(|c| is_user_text(c))
                }
            };
            let plan = this.book.plan(&model, &digested, roll_allowed);
            for idle in &plan.retire {
                this.delete(idle).await;
            }
            let mut read = plan.read.clone();
            let mut line = plan.line.clone();
            if let Some(create) = &plan.create
                && let Some(lease) = this.create(&model, &parsed, create, &plan).await
            {
                if let Some(replaced) = &create.replaces
                    && replaced.name != lease.name
                {
                    this.delete(replaced).await;
                }
                if lease.covers > 0 {
                    line = lease.digest.clone();
                }
                read = Some(lease);
            }
            if let Some((lease, ttl_secs)) = &plan.extend
                && read.as_ref().is_some_and(|read| read.name == lease.name)
                && !this.extend(lease, *ttl_secs).await
            {
                read = None;
            }

            // A request that reads a cache keeps the encoded one to resend
            // inline; any other goes out as encoded.
            let cached = read.and_then(|lease| Some((stripped(&parsed, &lease)?, lease)));
            let (opened, read_name) = match cached {
                None => (this.inner.send(payload, exchange).await?, None),
                Some((body, lease)) => {
                    let (parts, original) = payload.request.into_parts();
                    let request = http::Request::from_parts(parts.clone(), Body::Bytes(body));
                    let sent = Encoded { request, ..payload };
                    let forbidden = |error: &ProviderError| {
                        error.provider_response_status() == Some(http::StatusCode::FORBIDDEN)
                    };
                    let start = async {
                        let mut opened = this.inner.send(sent, exchange.clone()).await?;
                        // Don't hide an HTTP refusal behind a pending first frame.
                        // A ready size error still takes precedence over cache recovery.
                        let first = if exchange.mode == Mode::Streaming
                            && let Some(head) = opened.meta.provisional.as_deref()
                        {
                            if !forbidden(head) {
                                return Ok((None, opened));
                            }
                            opened.frames.next_frame().now_or_never().ok_or_else(|| head.clone())?
                        } else {
                            opened.frames.next_frame().await
                        };
                        Ok::<_, ProviderError>((first, opened))
                    };
                    match start.await {
                        Err(error) | Ok((Some(Err(error)), _)) if forbidden(&error) => {
                            // Deleted elsewhere or expired early: forget it and send inline, once.
                            this.book.lost(&lease);
                            let request = http::Request::from_parts(parts, original);
                            let inline = Encoded { request, ..payload };
                            (this.inner.send(inline, exchange).await?, None)
                        }
                        Err(error) => return Err(error),
                        Ok((first, opened)) => {
                            this.book.touched(&lease);
                            let frames = |rest| futures::stream::iter(first).chain(rest);
                            (opened.map_frames(frames), Some(lease.name))
                        }
                    }
                }
            };

            let book = this.book.clone();
            let coverable = plan.coverable;
            Ok(opened.map_frames(move |frames| {
                frames.inspect(move |frame| {
                    if let Ok(frame) = frame
                        && let Some(cached) = final_cached(frame)
                    {
                        book.observe(&line, read_name.as_deref(), coverable, cached);
                    }
                })
            }))
        })
    }
}

//! From portable/ under the Rig root, run cargo test, then
//! cargo check --tests --target wasm32-unknown-unknown (compile only).
//! Negative controls: cargo check --tests --features NAME on native, separately
//! for local-only (Rc cannot cross threads), escape-key and escape-record
//! (borrowed input does not live long enough). Check diagnostics, not just exit codes.
#![cfg(test)]

use futures::executor::block_on;
use rig_core::completion::CompletionRequest;
use rig_core::http_client::{
    Bytes, DynHttpClient, Error, HttpClientExt, Method, Request, RequestBody, Response, read_all,
};
use rig_core::providers::auth::{DeviceCodeHandler, MemoryTokenStore, StoreLock, TokenStore};
use rig_core::providers::chatgpt::auth::{AuthSource, Authenticator};
use rig_core::providers::openai::{OpenAIConfig, Route};
use rig_core::wasm_compat::{WasmBoxedFuture, WasmBoxedStream, WasmCompatSend};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::task::Poll;

#[cfg(any(target_family = "wasm", feature = "local-only"))]
use std::rc::Rc;

async fn suspend() {
    let mut first = true;
    std::future::poll_fn(move |cx| {
        if std::mem::take(&mut first) {
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await
}

const UNARY: &str = r#"{"id":"c","created":1,"object":"chat.completion","model":"custom","choices":[{"index":0,"message":{"role":"assistant","content":"café"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
const SSE: &str = concat!(
    "data: ",
    r#"{"id":"c","created":1,"object":"chat.completion.chunk","model":"custom","choices":[{"index":0,"delta":{"role":"assistant","content":"café"},"finish_reason":null}]}"#,
    "\n\ndata: ",
    r#"{"id":"c","created":1,"object":"chat.completion.chunk","model":"custom","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
    "\n\ndata: [DONE]\n\n",
);

#[derive(Default)]
struct Gateway {
    #[cfg(any(target_family = "wasm", feature = "local-only"))]
    requests: Rc<Mutex<Vec<Request<RequestBody>>>>,
    #[cfg(not(any(target_family = "wasm", feature = "local-only")))]
    requests: Arc<Mutex<Vec<Request<RequestBody>>>>,
    #[cfg(any(target_family = "wasm", feature = "local-only"))]
    delivered: Rc<Mutex<usize>>,
    #[cfg(not(any(target_family = "wasm", feature = "local-only")))]
    delivered: Arc<Mutex<usize>>,
}

impl HttpClientExt for Gateway {
    fn send(
        &self,
        request: Request<RequestBody>,
    ) -> impl Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + WasmCompatSend + 'static {
        let requests = self.requests.clone();
        let delivered = self.delivered.clone();
        async move {
            suspend().await;
            let index = {
                let mut log = requests.lock().unwrap_or_else(|e| e.into_inner());
                log.push(request);
                log.len()
            };
            let (mime, chunks) = if index == 1 {
                ("application/json", vec![Bytes::from_static(UNARY.as_bytes())])
            } else {
                let cut = SSE.find('é').unwrap_or_else(|| panic!("missing split point")) + 1;
                let (a, b) = SSE.as_bytes().split_at(cut);
                ("text/event-stream", vec![Bytes::from_static(a), Bytes::from_static(b)])
            };
            let body: WasmBoxedStream<'static, Result<Bytes, Error>> = Box::pin(async_stream::stream! {
                for chunk in chunks {
                    suspend().await;
                    *delivered.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                    yield Ok(chunk);
                }
            });
            Ok(Response::builder().header("content-type", mime).body(body)?)
        }
    }
}

#[test]
fn private_chat() {
    let gateway = Gateway::default();
    let log = gateway.requests.clone();
    let delivered = gateway.delivered.clone();
    let model = OpenAIConfig::new("synthetic")
        .with_base_url("https://gateway.invalid/private/v1")
        .with_route(Route::Chat)
        .connect(DynHttpClient::new(gateway))
        .completion("custom");
    let unary = block_on(model.call(CompletionRequest::new("hi")))
        .unwrap_or_else(|e| panic!("unary: {e}"));
    let stream = model.stream(CompletionRequest::new("hi"))
        .unwrap_or_else(|e| panic!("open: {e}"));
    let streamed = block_on(stream.finish()).unwrap_or_else(|e| panic!("finish: {e}"));
    assert_eq!(unary.text(), "café");
    assert_eq!(streamed.text(), unary.text());
    assert_eq!(*delivered.lock().unwrap_or_else(|e| e.into_inner()), 3);
    let requests = log.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(requests.len(), 2);
    for (req, streaming) in requests.iter().zip([false, true]) {
        assert_eq!(req.method(), Method::POST);
        assert_eq!(req.uri().host(), Some("gateway.invalid"));
        assert_eq!(req.uri().path(), "/private/v1/chat/completions");
        let RequestBody::Bytes(bytes) = req.body() else { panic!("multipart") };
        let json: serde_json::Value = serde_json::from_slice(bytes)
            .unwrap_or_else(|e| panic!("request: {e}"));
        assert_eq!(json.get("model").and_then(|v| v.as_str()), Some("custom"));
        assert_eq!(json.get("stream").map_or(Some(false), |v| v.as_bool()), Some(streaming));
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn move_erased_send_after_dropping_client() {
    let client = DynHttpClient::new(Gateway::default());
    let pending = client.send(Request::new(RequestBody::Bytes(Bytes::new())));
    drop(client);
    let reply = std::thread::spawn(move || block_on(pending))
        .join().unwrap_or_else(|_| panic!("sender panicked"))
        .unwrap_or_else(|e| panic!("send: {e}"));
    let bytes = block_on(read_all(reply.into_body())).unwrap_or_else(|e| panic!("read: {e}"));
    assert_eq!(bytes.as_ref(), UNARY.as_bytes());
}

#[derive(Debug)]
struct ReadFault(
    #[cfg(any(target_family = "wasm", feature = "local-only"))] Rc<String>,
    #[cfg(not(any(target_family = "wasm", feature = "local-only")))] Arc<String>,
);

impl std::fmt::Display for ReadFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "read failed for {}", self.0)
    }
}

impl std::error::Error for ReadFault {}

#[derive(Default)]
struct Records(
    #[cfg(any(target_family = "wasm", feature = "local-only"))] Rc<Mutex<HashMap<String, String>>>,
    #[cfg(not(any(target_family = "wasm", feature = "local-only")))] Arc<Mutex<HashMap<String, String>>>,
);

impl Records {
    async fn read(&self, key: &str) -> Result<Option<String>, ReadFault> {
        suspend().await;
        if key == "fault" {
            return Err(ReadFault(key.to_owned().into()));
        }
        Ok(self.0.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned())
    }

    async fn write(&self, key: &str, record: Option<&str>) {
        suspend().await;
        let mut records = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = record {
            records.insert(key.to_owned(), value.to_owned());
        } else {
            records.remove(key);
        }
    }
}

impl TokenStore for Records {
    #[cfg(not(target_family = "wasm"))]
    fn load<'a>(&'a self, key: &'a str)
        -> WasmBoxedFuture<'a, Result<Option<String>, Box<dyn std::error::Error + Send + Sync>>>
    {
        Box::pin(async move { Ok(self.read(key).await?) })
    }

    #[cfg(target_family = "wasm")]
    fn load<'a>(&'a self, key: &'a str)
        -> WasmBoxedFuture<'a, Result<Option<String>, Box<dyn std::error::Error>>>
    {
        Box::pin(async move { Ok(self.read(key).await?) })
    }

    #[cfg(not(target_family = "wasm"))]
    fn save<'a>(&'a self, key: &'a str, record: &'a str)
        -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error + Send + Sync>>>
    {
        Box::pin(async move { Ok(self.write(key, Some(record)).await) })
    }

    #[cfg(target_family = "wasm")]
    fn save<'a>(&'a self, key: &'a str, record: &'a str)
        -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error>>>
    {
        Box::pin(async move { Ok(self.write(key, Some(record)).await) })
    }

    #[cfg(not(target_family = "wasm"))]
    fn delete<'a>(&'a self, key: &'a str)
        -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error + Send + Sync>>>
    {
        Box::pin(async move { Ok(self.write(key, None).await) })
    }

    #[cfg(target_family = "wasm")]
    fn delete<'a>(&'a self, key: &'a str)
        -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error>>>
    {
        Box::pin(async move { Ok(self.write(key, None).await) })
    }
}

#[cfg(feature = "escape-key")]
fn escape_key(store: &'static dyn TokenStore) -> impl Future + 'static {
    let key = String::from("ephemeral");
    store.load(&key)
}

#[cfg(feature = "escape-record")]
fn escape_record(store: &'static dyn TokenStore) -> impl Future + 'static {
    let record = String::from("ephemeral");
    store.save("key", &record)
}

async fn exercise(store: Arc<dyn TokenStore>) -> Vec<Option<String>> {
    fn success<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
        result.unwrap_or_else(|e| panic!("store operation: {e}"))
    }
    let key = String::from("first");
    let record = String::from("replacement");
    let mut observations = vec![success(store.load(&key).await)];
    success(store.save(&key, "initial").await);
    observations.push(success(store.load(&key).await));
    success(store.save("other", "independent").await);
    success(store.save(&key, &record).await);
    observations.push(success(store.load(&key).await));
    success(store.delete(&key).await);
    observations.push(success(store.load(&key).await));
    success(store.delete(&key).await);
    observations.push(success(store.load(&key).await));
    observations.push(success(store.load("other").await));
    observations
}

#[test]
fn sign_in_storage_without_signing_in() {
    let store: Arc<dyn TokenStore> = Arc::new(Records::default());
    let _auth = Authenticator::new(AuthSource::OAuth, store.clone(), DeviceCodeHandler::default(), false);
    let expected = block_on(exercise(Arc::new(MemoryTokenStore::default())));
    let observed = block_on(exercise(store.clone()));
    assert_eq!(observed, expected);
    assert_eq!(observed.iter().map(Option::as_deref).collect::<Vec<_>>(),
        [None, Some("initial"), Some("replacement"), None, None, Some("independent")]);
    let Err(error) = block_on(store.load("fault")) else { panic!("read fault lost") };
    assert!(error.is::<ReadFault>());
}

#[test]
fn lock_owns_guard() {
    struct Guard(
        #[cfg(any(target_family = "wasm", feature = "local-only"))] Rc<Mutex<bool>>,
        #[cfg(not(any(target_family = "wasm", feature = "local-only")))] Arc<Mutex<bool>>,
    );
    impl Drop for Guard {
        fn drop(&mut self) {
            *self.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        }
    }
    #[cfg(any(target_family = "wasm", feature = "local-only"))]
    let released = Rc::new(Mutex::new(false));
    #[cfg(not(any(target_family = "wasm", feature = "local-only")))]
    let released = Arc::new(Mutex::new(false));
    let lock = StoreLock::new(Guard(released.clone()));
    assert!(!*released.lock().unwrap_or_else(|e| e.into_inner()));
    drop(lock);
    assert!(*released.lock().unwrap_or_else(|e| e.into_inner()));
}

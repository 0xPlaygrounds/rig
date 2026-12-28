//! Servo with pages of local files. A page is served from an origin that
//! exists nowhere but here, may load only its own files, and has one way to
//! say something: a request to `rig`, which `host.js` makes.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

use euclid::Scale;
use http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE, HeaderValue};
use http::{HeaderMap, StatusCode};
use serde_json::Value;
use servo::{
    EventLoopWaker, JSValue, JavaScriptEvaluationError, LoadStatus, NavigationRequest, Preferences,
    RenderingContext, Servo, ServoBuilder, ServoDelegate, WebResourceLoad, WebResourceResponse,
    WebView, WebViewBuilder, WebViewDelegate,
};
use url::Url;

const HOST: &str = "rig.invalid";
const HOST_JS: &str = include_str!("host.js");
/// Nothing from anywhere else, so a page has nowhere to send what it is told.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; \
     img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; \
     form-action 'none'; frame-src 'none'";

/// What happened to the page of a version.
pub enum Event {
    /// It said this.
    Said(Value),
    /// It took what [`Page::give`] gave it, or threw this.
    Took(Result<(), String>),
    /// Servo gave up on it.
    Crashed(String),
}

#[derive(Default)]
struct Shared {
    events: RefCell<VecDeque<(u64, Event)>>,
    painted: Cell<bool>,
}

pub struct Engine {
    servo: Servo,
    context: Rc<dyn RenderingContext>,
    shared: Rc<Shared>,
}

/// Servo asks this for loads that belong to no page.
struct NoLoads;

impl ServoDelegate for NoLoads {
    fn load_web_resource(&self, load: WebResourceLoad) {
        refuse(load);
    }
}

impl Engine {
    pub fn new(context: Rc<dyn RenderingContext>, waker: Box<dyn EventLoopWaker>) -> Self {
        let mut preferences = Preferences::default();
        preferences.network_http_proxy_uri = String::new();
        preferences.network_https_proxy_uri = String::new();
        let servo = ServoBuilder::default()
            .preferences(preferences)
            .event_loop_waker(waker)
            .build();
        if std::env::var_os("RUST_LOG").is_some() {
            servo.setup_logging();
        }
        servo.set_delegate(Rc::new(NoLoads));
        Self {
            servo,
            context,
            shared: Rc::default(),
        }
    }

    /// Loads the interface in `dir` as `version`, out of sight.
    pub fn open(&self, version: u64, dir: PathBuf, scale: f32) -> Option<Page> {
        let url = Url::parse(&format!("https://{HOST}/{version}/index.html")).ok()?;
        let delegate = Delegate {
            version,
            dir,
            shared: self.shared.clone(),
        };
        let view = WebViewBuilder::new(&self.servo, self.context.clone())
            .url(url)
            .hidpi_scale_factor(Scale::new(scale))
            .delegate(Rc::new(delegate))
            .build();
        view.hide();
        Some(Page {
            version,
            view,
            shared: self.shared.clone(),
        })
    }

    /// Lets Servo work, and returns what happened.
    pub fn turn(&self) -> VecDeque<(u64, Event)> {
        self.servo.spin_event_loop();
        self.shared.events.take()
    }

    /// Whether a page drew something since this was last asked.
    pub fn painted(&self) -> bool {
        self.shared.painted.take()
    }
}

pub struct Page {
    pub version: u64,
    pub view: WebView,
    shared: Rc<Shared>,
}

impl Page {
    /// Hands the page `messages`, a JSON array. An [`Event::Took`] follows.
    pub fn give(&self, messages: &str) {
        let (version, shared) = (self.version, self.shared.clone());
        let literal = Value::from(messages);
        self.view
            .evaluate_javascript(format!("__take({literal})"), move |result| {
                let took = Event::Took(result.map(drop).map_err(|error| describe(&error)));
                shared.events.borrow_mut().push_back((version, took));
            });
    }

    /// Runs `script` in the page and passes on what it returns.
    pub fn ask(&self, script: &str, answer: impl FnOnce(Result<JSValue, String>) + 'static) {
        self.view.evaluate_javascript(script, move |result| {
            answer(result.map_err(|error| describe(&error)));
        });
    }
}

fn describe(error: &JavaScriptEvaluationError) -> String {
    match error {
        JavaScriptEvaluationError::EvaluationFailure(Some(info)) => {
            let stack = info.stack.as_deref().unwrap_or_default().trim_end();
            format!("{}\n{stack}", info.message).trim_end().to_owned()
        }
        other => format!("{other:?}"),
    }
}

/// Serves one page.
struct Delegate {
    version: u64,
    dir: PathBuf,
    shared: Rc<Shared>,
}

impl Delegate {
    fn push(&self, event: Event) {
        let mut events = self.shared.events.borrow_mut();
        events.push_back((self.version, event));
    }

    /// The path of `url` below this page's own address.
    fn own<'u>(&self, url: &'u Url) -> Option<&'u str> {
        let ours = url.scheme() == "https" && url.host_str() == Some(HOST) && url.port().is_none();
        let (version, path) = url.path().strip_prefix('/')?.split_once('/')?;
        (ours && version.parse() == Ok(self.version)).then_some(path)
    }
}

impl WebViewDelegate for Delegate {
    fn notify_load_status_changed(&self, _: WebView, status: LoadStatus) {
        crate::trace("load", &status);
    }

    fn notify_new_frame_ready(&self, _: WebView) {
        crate::trace("frame", &self.version);
        self.shared.painted.set(true);
    }

    fn notify_crashed(&self, _: WebView, reason: String, _: Option<String>) {
        self.push(Event::Crashed(reason));
    }

    fn request_navigation(&self, _: WebView, request: NavigationRequest) {
        match self.own(&request.url) {
            Some(_) => request.allow(),
            None => request.deny(),
        }
    }

    fn load_web_resource(&self, _: WebView, load: WebResourceLoad) {
        let url = load.request().url.clone().into_url();
        crate::trace("file", &url.path());
        match self.own(&url) {
            Some("rig") => {
                let said = load.request().headers.get("x-rig").and_then(read);
                let status = match said {
                    Some(said) => {
                        self.push(Event::Said(said));
                        StatusCode::OK
                    }
                    None => StatusCode::BAD_REQUEST,
                };
                respond(load, url, status, "text/plain", Vec::new());
            }
            Some("host.js") => {
                respond(load, url, StatusCode::OK, "text/javascript", HOST_JS.into());
            }
            Some(path) => match file(&self.dir, path) {
                Some((kind, body)) => respond(load, url, StatusCode::OK, kind, body),
                None => respond(load, url, StatusCode::NOT_FOUND, "text/plain", Vec::new()),
            },
            None => refuse(load),
        }
    }
}

/// The JSON `host.js` put in a header.
fn read(header: &HeaderValue) -> Option<Value> {
    let query = format!("x={}", header.to_str().ok()?);
    let (_, text) = url::form_urlencoded::parse(query.as_bytes()).next()?;
    serde_json::from_str(&text).ok()
}

/// The file of `dir` at `path` and its type. An HTML file gets `host.js` in
/// front of everything it has itself.
fn file(dir: &Path, path: &str) -> Option<(&'static str, Vec<u8>)> {
    let path = Path::new(path);
    let plain = path
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    if !plain {
        return None;
    }
    let kind = match path.extension()?.to_str()? {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff2" => "font/woff2",
        _ => return None,
    };
    let body = fs::read(dir.join(path)).ok()?;
    if !kind.starts_with("text/html") {
        return Some((kind, body));
    }
    let mut page = b"<!doctype html><script src=\"host.js\"></script>".to_vec();
    page.extend(body);
    Some((kind, page))
}

fn respond(load: WebResourceLoad, url: Url, status: StatusCode, kind: &'static str, body: Vec<u8>) {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(kind));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(CONTENT_SECURITY_POLICY, HeaderValue::from_static(POLICY));
    let response = WebResourceResponse::new(url)
        .headers(headers)
        .status_code(status);
    let mut load = load.intercept(response);
    if !body.is_empty() {
        load.send_body_data(body);
    }
    load.finish();
}

/// Ends a load that would leave the page's own files.
fn refuse(load: WebResourceLoad) {
    let url = load.request().url.clone().into_url();
    load.intercept(WebResourceResponse::new(url)).cancel();
}

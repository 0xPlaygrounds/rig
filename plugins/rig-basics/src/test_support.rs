//! Shared test-only macros and helpers for `rig-basics` unit tests.

macro_rules! need {
    ($expr:expr $(,)?) => {
        $crate::test_support::need!($expr, "expected Some for `{}`", stringify!($expr))
    };
    ($expr:expr, $($msg:tt)+) => {{
        let value = $expr;
        assert!(value.is_some(), $($msg)+);
        let Some(value) = value else { return };
        value
    }};
}

macro_rules! need_ok {
    ($expr:expr $(,)?) => {{
        let value = $expr;
        assert!(
            value.is_ok(),
            "expected Ok for `{}`: {:?}",
            stringify!($expr),
            value.as_ref().err()
        );
        let Ok(value) = value else { return };
        value
    }};
    ($expr:expr, $($msg:tt)+) => {{
        let value = $expr;
        assert!(value.is_ok(), $($msg)+);
        let Ok(value) = value else { return };
        value
    }};
}

pub(crate) use {need, need_ok};

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_core::test_utils::{MockHttpResponse, SequencedHttpClient};
use rig_ecs::commands::RunCommand;
use rig_harness::prelude::*;
use rig_harness_test_support::{Collected, Ended, MemoryStore, run_until};
use rig_memory::Store;
use rig_tools::workspace::{Contents, Stat, Workspace};

/// A Responses SSE reply streamed with `items`, reporting `input` tokens if given.
pub(crate) fn streamed_responses(
    items: Vec<serde_json::Value>,
    input: Option<u64>,
) -> MockHttpResponse {
    let mut body = String::new();
    for (index, item) in items.iter().enumerate() {
        let event = serde_json::json!({
            "type": "response.output_item.done", "output_index": index, "item": item,
        });
        body.push_str(&format!(
            "event: response.output_item.done\ndata: {event}\n\n"
        ));
    }
    let mut response = serde_json::json!({
        "id": "resp_1", "object": "response", "status": "completed", "model": "gpt-5.4",
        "output": items,
    });
    if let (Some(input), Some(response)) = (input, response.as_object_mut()) {
        let usage = serde_json::json!({
            "input_tokens": input, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input + 5,
        });
        response.insert("usage".to_owned(), usage);
    }
    let done = serde_json::json!({"type": "response.completed", "response": response});
    body.push_str(&format!("event: response.completed\ndata: {done}\n\n"));
    MockHttpResponse::success_typed(body, "text/event-stream")
}

/// A reply's reasoning item `n`, with its ciphertext, and its text.
pub(crate) fn reasoned_items(n: usize, text: &str) -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "reasoning", "id": format!("rs_{n}"), "summary": [], "content": [],
            "encrypted_content": format!("ciphertext-{n}"),
        }),
        serde_json::json!({
            "type": "message", "id": format!("msg_{n}"), "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }),
    ]
}

/// A connection to `model` over `dialect` backed by `http`, optionally overriding its context window.
pub(crate) fn responses_connection(
    (dialect, model): (&rig_core::providers::openai::wire::Dialect, &str),
    window: Option<u32>,
    http: &SequencedHttpClient,
) -> Option<Connection> {
    let served = rig_core::providers::openai::OpenAIConfig::with_key(dialect, "key")
        .connect(http.clone())
        .completion(model);
    let mut spec = rig_core::catalog::Catalog::builtin()
        .resolve(&format!("{}/{model}", dialect.name))
        .ok()?
        .shared();
    if let Some(window) = window {
        spec = Arc::new(spec.as_ref().clone().with_context_window(window));
    }
    let handler = rig_core::serve::adapters::ModelAdapter::<rig_core::operation::Completion>::new(
        spec.reference(),
        served,
    );
    Some(Connection {
        spec,
        handler: rig_ecs::effects::Handler(rig_core::serve::ErasedHandler::new(handler)),
    })
}

/// The UTF-8 request bodies recorded by `http`.
pub(crate) fn request_bodies(http: &SequencedHttpClient) -> Vec<String> {
    http.requests()
        .iter()
        .map(|request| String::from_utf8_lossy(&request.body).into_owned())
        .collect()
}

/// A wire tool call named `name` with `id` and JSON `args`.
pub(crate) fn tool_call(id: &str, name: &str, args: serde_json::Value) -> Option<ToolCall> {
    Some(ToolCall::from_wire(
        id,
        ToolFunction::new(ToolName::new(name).ok()?, args),
    ))
}

/// Runs slash command `cmd` for `agent` and flushes.
pub(crate) fn run_cmd(world: &mut World, agent: Entity, cmd: &str) {
    world.trigger(RunCommand::new(agent, cmd));
    world.flush();
}

/// Texts of all collected [`Notice`] messages.
pub(crate) fn notices(app: &App) -> Vec<String> {
    app.world()
        .resource::<Collected<Notice>>()
        .0
        .iter()
        .map(|notice| notice.text.clone())
        .collect()
}

/// Delivers `text` to `agent` and runs until one more turn ends in [`Ended`].
pub(crate) fn ask_turn(app: &mut App, wakes: &Receiver<()>, agent: Entity, text: &str) {
    let ended = app.world().resource::<Ended>().0.len();
    app.world_mut()
        .trigger(Deliver::new(agent, text, DeliveryMode::Steer));
    run_until(app, wakes, |world| {
        world.resource::<Ended>().0.len() > ended
    });
}

/// Concatenated UTF-8 contents of every session log in `store`.
pub(crate) fn store_logs(store: &MemoryStore) -> String {
    let bytes: Vec<u8> = store
        .logs()
        .unwrap_or_default()
        .iter()
        .flat_map(|log| store.read_log(log).unwrap_or_default())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Whether the file name of `path` holds `part`.
fn named(path: &Path, part: &str) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().contains(part))
}

/// This machine's disk behind a slow transport: every path but a file
/// named `…local…` is said to be on a host, and every look at one but a
/// file named `…fast…` waits until `released` (at most 5 s).
#[derive(Debug, Default)]
pub(crate) struct Slow {
    pub(crate) released: Arc<std::sync::atomic::AtomicBool>,
}

impl Workspace for Slow {
    fn host_for(&self, path: &Path) -> Option<&str> {
        (!named(path, "local")).then_some("test://slow")
    }

    fn stat(&self, path: &Path) -> io::Result<Stat> {
        let started = std::time::Instant::now();
        let fast = named(path, "fast");
        while !fast
            && !self.released.load(std::sync::atomic::Ordering::Relaxed)
            && started.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        rig_tools::workspace::Local.stat(path)
    }

    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents> {
        rig_tools::workspace::Local.read(path, limit)
    }

    fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    crate::tests::workspace_stubs!();
}

use super::ChatBot;
use crate::AgentBuilder;
use crate::agent::{AgentHook, HookAction, HookContext, ModelTurnFinished, RetryRequest};
use rig_core::completion::Usage;
use rig_core::test_utils::{MockCompletionModel, MockStreamEvent};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// What was written, and what had been written at each flush.
#[derive(Default)]
struct Flushes {
    written: String,
    flushed: Vec<String>,
}

impl Write for Flushes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.written.push_str(&String::from_utf8_lossy(bytes));
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flushed.push(self.written.clone());
        Ok(())
    }
}

/// Asks for the first model turn again.
#[derive(Default)]
struct RetryOnce(AtomicBool);

impl AgentHook for RetryOnce {
    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        _event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        if self.0.swap(true, Ordering::SeqCst) {
            HookAction::Continue
        } else {
            HookAction::repeat()
        }
    }
}

/// Each delta is flushed as it arrives, so the answer shows while it
/// streams, and a turn asked for again is set apart from its retry: text
/// already on the terminal cannot be taken back.
#[tokio::test]
async fn an_answer_is_flushed_per_delta_and_a_retried_turn_is_marked() {
    let model = MockCompletionModel::from_stream_turns([
        vec![
            MockStreamEvent::text("Hello"),
            MockStreamEvent::text(" world"),
            MockStreamEvent::final_response(Usage::default()),
        ],
        vec![
            MockStreamEvent::text("again"),
            MockStreamEvent::final_response(Usage::default()),
        ],
    ]);
    let agent = AgentBuilder::new(model)
        .add_hook(RetryOnce::default())
        .build();
    let mut out = Flushes::default();

    let response = ChatBot::new(agent)
        .max_turns(2)
        .request(&mut out, "hi", &[])
        .await
        .expect("the run succeeds");

    assert_eq!(response.output(), "again");
    // Each delta is on the terminal before what follows it is written:
    // "Hello" before " world", " world" before the retry's marker, and
    // "again" before the closing newline.
    for end in ["Hello", "Hello world", "again"] {
        assert!(
            out.flushed.iter().any(|seen| seen.ends_with(end)),
            "a flush ends in {end:?}: {:?}",
            out.flushed
        );
    }
    let (rejected, retry) = out
        .written
        .split_once("\n[model turn 1 rejected; retry requested]\n")
        .expect("a boundary between the rejected turn and its retry");
    assert!(rejected.ends_with("Hello world"), "{rejected:?}");
    assert!(retry.contains("again"), "{retry:?}");
}

/// End of input stops the loop: one prompt then EOF makes one model request,
/// even with more answers scripted.
#[tokio::test]
async fn end_of_input_ends_the_chat() {
    let model = MockCompletionModel::from_stream_turns((0..3).map(|i| {
        [
            MockStreamEvent::text(format!("answer {i}")),
            MockStreamEvent::final_response(Usage::default()),
        ]
    }));
    let agent = AgentBuilder::new(model.clone()).build();

    let mut input = &b"hello\n"[..];

    let result = ChatBot::new(agent)
        .run_on(|line| input.read_line(line))
        .await;

    assert!(result.is_ok(), "{result:?}");
    assert_eq!(model.request_count(), 1);
}

/// End of input before any prompt makes no request and is not an error.
#[tokio::test]
async fn end_of_input_before_a_prompt_ends_the_chat() {
    let model = MockCompletionModel::from_stream_turns(Vec::<[MockStreamEvent; 0]>::new());
    let agent = AgentBuilder::new(model.clone()).build();

    let mut input = &b""[..];

    let result = ChatBot::new(agent)
        .run_on(|line| input.read_line(line))
        .await;

    assert!(result.is_ok(), "{result:?}");
    assert_eq!(model.request_count(), 0);
}

/// `ChatBot::run`'s future can be spawned on a multi-threaded runtime.
#[cfg(not(target_family = "wasm"))]
#[test]
fn run_is_send() {
    fn assert_send<T: Send>(_: T) {}
    let agent = AgentBuilder::new(MockCompletionModel::text("unused")).build();
    assert_send(ChatBot::new(agent).run());
}

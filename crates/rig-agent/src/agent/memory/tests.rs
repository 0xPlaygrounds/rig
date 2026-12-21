use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Poll;

use rig_core::Model;
use rig_core::completion::Message;
use rig_core::completion::Usage;
use rig_core::test_utils::{MockStreamEvent, MockTurn};
use rig_memory::{AsyncStore, Files, LogWriteError, MemoryStore, SessionError, Store, load};

use crate::agent::stream_to_stdout;
use crate::agent::{
    Agent, AgentBuilder, AgentHook, HookAction, HookContext, RunStart, SettledOutcome,
};
use crate::completion::{PromptError, StructuredOutputError};
use crate::test_utils::harness::FnHook;

/// A store reached asynchronously over a [`MemoryStore`], as one behind a
/// network is: every call waits one poll. Appends wait for good while
/// `held`, fail while `failing`, and drop one acknowledgement after
/// committing when `lose_ack` is set; reads fail while `unreadable`, and
/// wait for each other in pairs on `paired`.
#[derive(Clone, Default)]
struct Remote {
    store: MemoryStore,
    held: Arc<AtomicBool>,
    failing: Arc<AtomicBool>,
    lose_ack: Arc<AtomicBool>,
    unreadable: Arc<AtomicBool>,
    paired: Option<Arc<tokio::sync::Barrier>>,
}

impl Remote {
    async fn call<T>(&self, call: impl FnOnce(&MemoryStore) -> T) -> T {
        let mut waited = false;
        std::future::poll_fn(|cx| {
            if std::mem::replace(&mut waited, true) {
                return Poll::Ready(());
            }
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
        call(&self.store)
    }
}

impl AsyncStore for Remote {
    async fn logs_async(&self) -> io::Result<Vec<String>> {
        self.call(Store::logs).await
    }

    async fn files_async(&self) -> io::Result<Vec<String>> {
        self.call(Files::files).await
    }

    async fn append_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.call(|store| store.append_file(name, bytes)).await
    }

    async fn remove_file_async(&self, name: &str) -> io::Result<()> {
        self.call(|store| store.remove_file(name)).await
    }

    async fn read_log_async(&self, name: &str) -> io::Result<Vec<u8>> {
        if self.unreadable.load(Ordering::SeqCst) {
            return Err(io::Error::other("the database is down"));
        }
        if let Some(paired) = &self.paired {
            paired.wait().await;
        }
        self.call(|store| store.read_log(name)).await
    }

    async fn append_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        if self.held.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        if self.failing.load(Ordering::SeqCst) {
            return Err(io::Error::other("the database is full").into());
        }
        self.call(|store| store.append_log(name, len, bytes))
            .await?;
        if self.lose_ack.swap(false, Ordering::SeqCst) {
            return Err(io::Error::other("append acknowledgement lost").into());
        }
        Ok(())
    }

    async fn replace_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        self.call(|store| store.replace_log(name, len, bytes)).await
    }

    async fn read_file_async(&self, name: &str) -> io::Result<Vec<u8>> {
        self.call(|store| store.read_file(name)).await
    }

    async fn write_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.call(|store| store.write_file(name, bytes)).await
    }
}

fn agent(store: impl AsyncStore + Send + Sync + 'static, replies: &[&str]) -> Agent {
    let turns = replies.iter().map(|reply| MockTurn::text(*reply));
    AgentBuilder::new(Model::from_turns(turns))
        .memory(store)
        .build()
}

/// The texts of the messages the log `log` of `store` holds.
fn kept(store: &MemoryStore, log: &str) -> Vec<String> {
    let conversation = load(store, log).expect("the log reads");
    let text = |message: &Message| match message {
        Message::Assistant(turn) => Some(turn.text()),
        message => message.rag_text(),
    };
    let texts = conversation.messages().iter().map(|message| text(message));
    texts.map(Option::unwrap_or_default).collect()
}

#[tokio::test]
async fn a_conversation_goes_on_across_runs_and_agents() {
    for remote in [false, true] {
        let store = Remote::default();
        let model = Model::from_turns([
            MockTurn::text("Hi Alice!"),
            MockTurn::text("You are Alice."),
        ]);
        let first = AgentBuilder::new(model.clone());
        let first = match remote {
            true => first.memory(store.clone()),
            false => first.memory(store.store.clone()),
        };
        let first = first.conversation("alice").build();
        first.prompt("I am Alice.").await.expect("the first turn");
        first.prompt("Who am I?").await.expect("the second turn");
        let asked = model.requests();
        let second = asked.get(1).expect("a second request");
        assert_eq!(
            second.chat_history.len(),
            3,
            "the first turn and the prompt"
        );

        let reloaded = agent(store.clone(), &["Still Alice."]);
        let response = reloaded.prompt("And now?").conversation("alice").await;
        let response = response.expect("a reloaded turn");
        assert_eq!(response.messages.len(), 2, "only this run's messages");
        assert_eq!(
            kept(&store.store, "alice"),
            [
                "I am Alice.",
                "Hi Alice!",
                "Who am I?",
                "You are Alice.",
                "And now?",
                "Still Alice."
            ]
        );
    }
}

#[tokio::test]
async fn a_typed_retry_sees_only_saved_attempts_but_hooks_see_both_replies() {
    const REJECTED: &str = r#"{"value":"private"}"#;
    const ACCEPTED: &str = r#"{"value":"ok"}"#;
    static DECODED: AtomicUsize = AtomicUsize::new(0);
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct Answer {
        #[serde(deserialize_with = "check")]
        value: String,
    }
    fn check<'de, D: serde::Deserializer<'de>>(input: D) -> Result<String, D::Error> {
        let value = <String as serde::Deserialize>::deserialize(input)?;
        if value != "ok" {
            return Err(serde::de::Error::custom(value));
        }
        DECODED.fetch_add(1, Ordering::SeqCst);
        Ok(value)
    }

    let store = MemoryStore::default();
    let settlements = Arc::new(AtomicUsize::new(0));
    let model = Model::from_turns([
        MockTurn::text(REJECTED).with_usage(Usage::new().total_tokens(3)),
        MockTurn::text(ACCEPTED).with_usage(Usage::new().total_tokens(5)),
    ]);
    let reply = AgentBuilder::new(model.clone())
        .memory(store.clone())
        .add_hook(FnHook::on_run_settled({
            let settlements = settlements.clone();
            move |_, event| {
                let [_, answer] = event.messages.expect("protocol history") else {
                    panic!("one exchange per attempt")
                };
                let Message::Assistant(turn) = answer.as_ref() else {
                    panic!("assistant reply")
                };
                match (settlements.fetch_add(1, Ordering::SeqCst), event.outcome) {
                    (0, SettledOutcome::Error(reason)) => {
                        assert!(!reason.contains("private"));
                        assert_eq!(turn.text(), REJECTED);
                        assert!(kept(&store, "agent").is_empty());
                    }
                    (1, SettledOutcome::Response(reply)) => {
                        assert_eq!(DECODED.load(Ordering::SeqCst), 1);
                        assert_eq!(reply.output(), ACCEPTED);
                        assert_eq!(kept(&store, "agent"), ["where?", ACCEPTED]);
                    }
                    _ => panic!("expected a rejection followed by a saved reply"),
                }
            }
        }))
        .build()
        .prompt_typed::<Answer>("where?")
        .retries(1)
        .await
        .expect("second reply decodes");
    assert_eq!(reply.output.value, "ok");
    assert_eq!(DECODED.load(Ordering::SeqCst), 1);
    assert_eq!(reply.usage.total_tokens, Some(8));
    assert_eq!(reply.requests(), 1);
    assert_eq!(settlements.load(Ordering::SeqCst), 2);
    let requests = model.requests();
    let [first, retry] = requests.as_slice() else {
        panic!("two attempts")
    };
    assert_eq!(first.chat_history, retry.chat_history);
}

#[tokio::test]
async fn an_extractor_rejects_before_save_and_returns_the_response_if_save_fails() {
    #[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
    struct Address {
        value: std::net::IpAddr,
    }

    let store = Remote::default();
    store.failing.store(true, Ordering::SeqCst);
    let model = Model::from_turns(
        ["private", "127.0.0.1"]
            .map(|value| MockTurn::tool_call("id", "submit", serde_json::json!({"value":value}))),
    );
    let extractor = AgentBuilder::new(model)
        .memory(store.clone())
        .extractor::<Address>();
    let rejected = extractor.extract("where?").await;
    assert!(
        matches!(rejected, Err(StructuredOutputError::Deserialization { output, .. }) if output.contains("private"))
    );
    let failed = extractor.extract("where?").await;
    let Err(StructuredOutputError::Prompt(PromptError::Memory {
        response: Some(response),
        ..
    })) = failed
    else {
        panic!("expected a failed save: {failed:?}");
    };
    let address: Address = serde_json::from_str(&response.output()).expect("valid address");
    assert!(address.value.is_loopback());
    assert!(kept(&store.store, "agent").is_empty());
}

#[tokio::test]
async fn a_failed_save_fails_the_run_and_a_failed_load_calls_no_model() {
    let store = Remote::default();
    store.failing.store(true, Ordering::SeqCst);
    let failed = agent(store.clone(), &["an answer nobody kept"])
        .prompt("hello")
        .await;
    let Err(PromptError::Memory {
        error: SessionError::Io(_),
        response: Some(response),
    }) = failed
    else {
        panic!("a failed save is a failed run: {failed:?}");
    };
    assert_eq!(response.output(), "an answer nobody kept");
    assert!(kept(&store.store, "agent").is_empty());

    store.failing.store(false, Ordering::SeqCst);
    store.unreadable.store(true, Ordering::SeqCst);
    let model = Model::text("never asked");
    let unread = AgentBuilder::new(model.clone()).memory(store).build();
    let failed = unread.prompt("hello").await;
    assert!(
        matches!(failed, Err(PromptError::Memory { response: None, .. })),
        "{failed:?}"
    );
    assert_eq!(model.request_count(), 0);
}

/// Runs `other` to the end once the run it is a hook of has loaded its
/// conversation.
struct Overtaken(Agent);

impl AgentHook for Overtaken {
    async fn on_run_start(&self, _ctx: &HookContext, _event: RunStart<'_>) -> HookAction<Message> {
        let other = self.0.prompt("I was second to start.").await;
        assert!(other.is_ok(), "{other:?}");
        HookAction::Continue
    }
}

#[tokio::test]
async fn of_two_runs_on_one_log_the_one_that_saves_second_is_refused() {
    let store = MemoryStore::default();
    let first = agent(store.clone(), &["first to finish"]);
    let overtaken = AgentBuilder::new(Model::text("second to finish"))
        .memory(store.clone())
        .add_hook(Overtaken(first))
        .build();
    let refused = overtaken.prompt("I was first to start.").await;
    assert!(
        matches!(
            refused,
            Err(PromptError::Memory {
                error: SessionError::Changed { .. },
                ..
            })
        ),
        "{refused:?}"
    );
    assert_eq!(
        kept(&store, "agent"),
        ["I was second to start.", "first to finish"]
    );
}

#[tokio::test]
async fn a_cancelled_run_saves_nothing() {
    let store = Remote::default();
    let saved = agent(store.clone(), &["kept"]);
    saved.prompt("first").await.expect("a saved turn");

    let stopped = AgentBuilder::new(Model::text("never kept"))
        .memory(store.clone())
        .add_hook(FnHook::on_model_turn_finished(|_, _| {
            HookAction::Stop("stopped".to_owned())
        }))
        .build();
    let cancelled = stopped.prompt("stopped").await;
    assert!(
        matches!(cancelled, Err(PromptError::Cancelled { .. })),
        "{cancelled:?}"
    );

    store.held.store(true, Ordering::SeqCst);
    let run = agent(store.clone(), &["cut short"]).prompt("dropped");
    let polled = tokio::time::timeout(std::time::Duration::from_millis(50), run).await;
    assert!(
        polled.is_err(),
        "the save waits on the held append, then is dropped"
    );
    assert_eq!(kept(&store.store, "agent"), ["first", "kept"]);
}

#[tokio::test]
async fn explicit_history_bypasses_the_store() {
    let store = MemoryStore::default();
    let agent = agent(store.clone(), &["answered"]);
    let mut history = vec![Message::user("from the caller")];
    agent.chat("hello", &mut history).await.expect("a run");
    assert_eq!(history.len(), 3);
    assert!(store.logs().expect("logs").is_empty());
}

#[tokio::test]
async fn a_streamed_run_is_kept_before_its_final_response() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([[
        MockStreamEvent::text("streamed"),
        MockStreamEvent::final_response(Usage::default()),
    ]]);
    let agent = AgentBuilder::new(model).memory(store.clone()).build();
    let mut stream = agent.prompt("go").stream();
    let response = stream_to_stdout(&mut stream).await.expect("a run");
    assert_eq!(response.output(), "streamed");
    assert_eq!(kept(&store, "agent"), ["go", "streamed"]);
}

/// Two runs that load and save one log at the same moments: the store keeps
/// one run's messages and refuses the other's save.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overlapping_runs_on_one_log_store_one() {
    let store = Remote {
        paired: Some(Arc::new(tokio::sync::Barrier::new(2))),
        ..Remote::default()
    };
    let agent = agent(store.clone(), &["one", "two"]);
    let runs = ["first", "second"].map(|prompt| {
        let agent = agent.clone();
        tokio::spawn(async move { agent.prompt(prompt).conversation("user-1").await })
    });
    let mut kept_run = None;
    let mut refused = 0;
    for run in runs {
        match run.await.expect("a run") {
            Ok(response) => kept_run = Some(response),
            Err(PromptError::Memory {
                error: SessionError::Changed { .. },
                response: Some(_),
            }) => refused += 1,
            Err(error) => panic!("a run failed otherwise: {error:?}"),
        }
    }
    let kept_run = kept_run.expect("one run is kept");
    assert_eq!(refused, 1);
    let texts = kept(&store.store, "user-1");
    assert_eq!(texts.len(), 2, "{texts:?}");
    assert_eq!(texts.last(), Some(&kept_run.output()));
}

#[tokio::test]
async fn an_arc_dyn_store_keeps_the_conversation() {
    let store: Arc<dyn Store> = Arc::new(MemoryStore::default());
    let agent = agent(store.clone(), &["kept"]);
    agent
        .prompt("hello")
        .conversation("user-1")
        .await
        .expect("a run");
    let conversation = load(&*store, "user-1").expect("loaded");
    assert_eq!(conversation.messages().len(), 2);
}

/// The log an agent's name keys must be a log name; one that is not fails
/// the run before any model call is paid for.
#[tokio::test]
async fn a_name_that_is_no_log_name_fails_the_run_before_the_model_call() {
    let model = Model::text("never asked");
    let named = AgentBuilder::new(model.clone())
        .name("team/alice")
        .memory(MemoryStore::default())
        .build();
    let failed = named.prompt("hello").await;
    assert!(
        matches!(failed, Err(PromptError::Memory { response: None, .. })),
        "{failed:?}"
    );
    assert_eq!(model.request_count(), 0);
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct Sequence {
    #[expect(dead_code)]
    ordinal: u32,
}

const FIRST_SEQUENCE: &str = r#"{"ordinal":1}"#;
const SECOND_SEQUENCE: &str = r#"{"ordinal":2}"#;

#[tokio::test]
async fn a_typed_retry_does_not_repeat_after_acceptance() {
    for use_extractor in [false, true] {
        let store = Remote::default();
        store.lose_ack.store(true, Ordering::SeqCst);
        let turns = if use_extractor {
            [1u32, 2].map(|ordinal| {
                MockTurn::tool_call("id", "submit", serde_json::json!({ "ordinal": ordinal }))
            })
        } else {
            [FIRST_SEQUENCE, SECOND_SEQUENCE].map(MockTurn::text)
        };
        let model = Model::from_turns(turns);
        let builder = AgentBuilder::new(model.clone()).memory(store.clone());
        let result = if use_extractor {
            builder
                .extractor::<Sequence>()
                .retries(1)
                .extract("count")
                .await
        } else {
            builder
                .build()
                .prompt_typed::<Sequence>("count")
                .retries(1)
                .await
        };
        assert_eq!(model.request_count(), 1, "use_extractor={use_extractor}");
        assert_eq!(kept(&store.store, "agent"), ["count", FIRST_SEQUENCE]);
        assert!(matches!(
            result,
            Err(StructuredOutputError::Prompt(PromptError::Memory {
                response: Some(response),
                error: SessionError::Io(error),
            })) if response.output() == FIRST_SEQUENCE
                && error.to_string().contains("append acknowledgement lost")
        ));
    }

    let store = MemoryStore::default();
    let model = Model::from_turns([FIRST_SEQUENCE, SECOND_SEQUENCE].map(MockTurn::text));
    let refused = AgentBuilder::new(model.clone())
        .memory(store.clone())
        .add_hook(Overtaken(agent(store.clone(), &["first to finish"])))
        .build()
        .prompt_typed::<Sequence>("count")
        .retries(1)
        .await;
    assert_eq!(model.request_count(), 1);
    assert_eq!(
        kept(&store, "agent"),
        ["I was second to start.", "first to finish"]
    );
    assert!(matches!(
        refused,
        Err(StructuredOutputError::Prompt(PromptError::Memory {
            response: Some(response),
            error: SessionError::Changed { .. },
        })) if response.output() == FIRST_SEQUENCE
    ));
}

#[tokio::test]
async fn a_post_acceptance_save_error_preserves_accumulated_usage() {
    #[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
    struct Address {
        #[expect(dead_code)]
        value: std::net::IpAddr,
    }

    const ACCEPTED: &str = r#"{"value":"127.0.0.1"}"#;
    let store = Remote::default();
    store.lose_ack.store(true, Ordering::SeqCst);
    let model = Model::from_turns([
        MockTurn::text(r#"{"value":"invalid"}"#).with_usage(Usage::new().total_tokens(3)),
        MockTurn::text(ACCEPTED).with_usage(Usage::new().total_tokens(5)),
        MockTurn::text(r#"{"value":"127.0.0.2"}"#).with_usage(Usage::new().total_tokens(7)),
    ]);
    let result = AgentBuilder::new(model.clone())
        .memory(store.clone())
        .build()
        .prompt_typed::<Address>("where?")
        .retries(2)
        .await;
    assert_eq!(model.request_count(), 2);
    assert_eq!(kept(&store.store, "agent"), ["where?", ACCEPTED]);
    let Err(StructuredOutputError::Prompt(PromptError::Memory {
        response: Some(response),
        error: SessionError::Io(_),
    })) = result
    else {
        panic!("expected save error: {result:?}");
    };
    assert_eq!(response.output(), ACCEPTED);
    assert_eq!(response.usage.total_tokens, Some(8));
    assert_eq!(response.requests(), 1);
}

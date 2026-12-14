use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures::StreamExt;
use rig_harness::prelude::Processes;
use rig_harness::rig_core::completion::{
    AssistantContent, CompletionRequest, CompletionResponse, Effort, FinishReason, Message,
    Reasoning, ToolDefinition, Usage,
};
use rig_harness::rig_core::effect::{Answered, EffectId, EffectKind};
use rig_harness::rig_core::error::FailureClass;
use rig_harness::rig_core::message::{
    AssistantMessage, ToolCall, ToolFunction, ToolName, ToolResultContent, UserContent,
};
use rig_harness::rig_core::message::{DocumentSourceKind, Image, ImageMediaType};
use rig_harness::rig_core::serve::{Dispatch, Reply, Serve};
use rig_harness::rig_core::streaming::Relayed;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

use super::{
    Bridge, CacheHealth, ELIDED_SCREENSHOT_MARKER, Model, STOPPED, SettleState, TurnUsage,
    digested, history_matches, opening, opening_bytes, replay_budget,
};
use crate::harness::{
    Event, Harness, Launch, Part, Prompt, Running, Steer, ToolChannel, Vendor, failure, refusal,
};
use crate::mcp::tests::{post, request};

/// What the scripted harness saw: each start's system prompt and prompts.
#[derive(Default)]
struct Seen {
    started: Vec<(String, Vec<String>)>,
    /// The tool names of each listing a harness made once told the tools
    /// changed.
    listed: Vec<Vec<String>>,
    /// The messages a harness took for its running turn.
    steered: Vec<String>,
    /// The saved sessions harnesses were started on.
    resumed: Vec<String>,
}

/// A harness whose model does what its prompt says. A prompt containing
/// `call read <path>` calls Rig's `read` tool once for each such phrase, at
/// once, and then says what came back; one containing `wait` says so and
/// goes on until it is stopped, and one containing `crash` fails then; any
/// other prompt is echoed. One containing `nothing` counts zeros.
#[derive(Default)]
struct Scripted {
    seen: Arc<Mutex<Seen>>,
    /// How many started harnesses were dropped.
    ended: Arc<AtomicUsize>,
    /// Whether the harness holds a stream open for the server's
    /// notifications and lists the tools again when told they changed.
    listens: bool,
    /// Signaled once the SSE notification stream has received its 200 OK header.
    listening: Arc<Notify>,
    /// Signaled after `listen` records a refreshed tool list into `seen.listed`.
    listed_done: Arc<Notify>,
    /// What the harness says of taking tools while it runs.
    fixed_tools: bool,
    /// Whether the harness takes a message for its running turn, when it
    /// has a way to be given one.
    steers: Option<bool>,
    /// Whether the harness saves its session, under a name it says.
    saves: bool,
    /// Whether a harness started on a saved session finds none.
    forgets: bool,
    /// Optional single-prompt byte cap enforced before launch.
    opening_prompt_bytes: Option<usize>,
}

/// Holds a notification stream open on the server at `url` and lists the
/// tools again, into `seen`, each time it says they changed.
async fn listen(
    url: String,
    token: String,
    seen: Arc<Mutex<Seen>>,
    ready: Arc<Notify>,
    listed_done: Arc<Notify>,
) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let address = url
        .trim_start_matches("http://")
        .trim_end_matches("/mcp")
        .to_owned();
    let Ok(mut stream) = tokio::net::TcpStream::connect(&address).await else {
        return;
    };
    let get = format!(
        "GET /mcp HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {token}\r\n\
         Accept: text/event-stream\r\n\r\n"
    );
    if stream.write_all(get.as_bytes()).await.is_err() {
        return;
    }
    let mut chunk = [0u8; 4096];
    let mut signaled = false;
    while let Ok(read) = stream.read(&mut chunk).await {
        let told = chunk
            .get(..read)
            .map(String::from_utf8_lossy)
            .unwrap_or_default();
        if read == 0 {
            return;
        }
        if !signaled && told.contains("200") {
            signaled = true;
            ready.notify_one();
        }
        if told.contains("tools/list_changed") {
            let (_, listed) = post(&url, &token, &request(99, "tools/list", json!({})))
                .await
                .unwrap_or_default();
            let tools = listed.pointer("/result/tools").and_then(Value::as_array);
            let names = tools
                .into_iter()
                .flatten()
                .filter_map(|tool| tool.get("name")?.as_str());
            let names = names.map(str::to_owned).collect();
            seen.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .listed
                .push(names);
            listed_done.notify_one();
        }
    }
}

struct Ended(Arc<AtomicUsize>);

impl Drop for Ended {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Harness for Scripted {
    fn note(&self, _: Option<&std::path::Path>) -> String {
        "Tools are `x__read`.".to_owned()
    }

    fn retools_saved(&self) -> bool {
        !self.fixed_tools
    }

    fn opening_prompt_bytes(&self) -> Option<usize> {
        self.opening_prompt_bytes
    }

    fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
        let (prompts, mut prompted) = mpsc::unbounded_channel::<Prompt>();
        let (stops, mut stopped) = mpsc::unbounded_channel::<u64>();
        let forgot = self.forgets && launch.resume.is_some();
        let (events, reported) = mpsc::unbounded_channel();
        let seen = self.seen.clone();
        let index = {
            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
            seen.started.push((launch.system.to_owned(), Vec::new()));
            seen.resumed.extend(launch.resume.map(str::to_owned));
            seen.started.len() - 1
        };
        if self.saves {
            let name = launch
                .resume
                .map_or_else(|| format!("saved-{index}"), str::to_owned);
            let _ = events.send(Event::Saved(name));
        }
        let (entry, calls) = launch.mcp.open(Arc::clone(launch.tools))?;
        let (url, token) = (entry.url().to_owned(), entry.token().to_owned());
        if self.listens {
            tokio::spawn(listen(
                url.clone(),
                token.clone(),
                seen.clone(),
                self.listening.clone(),
                self.listed_done.clone(),
            ));
        }
        tokio::spawn(async move {
            loop {
                // A stop with no turn to stop does nothing.
                let prompt = tokio::select! {
                    prompt = prompted.recv() => prompt,
                    Some(_) = stopped.recv() => continue,
                };
                let Some(prompt) = prompt else {
                    return;
                };
                let text: String = prompt
                    .parts
                    .iter()
                    .map(|part| match part {
                        Part::Text(text) => text.as_str(),
                        Part::Image { .. } => "[image]",
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if let Some((_, prompts)) = seen
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .started
                    .get_mut(index)
                {
                    prompts.push(text.clone());
                }
                let asked = text.rsplit("</conversation>").next().unwrap_or(&text);
                let paths: Vec<&str> = asked
                    .split("call read ")
                    .skip(1)
                    .filter_map(|rest| rest.split_whitespace().next())
                    .collect();
                if forgot {
                    let _ = events.send(Event::Done(Err(failure("no such session"))));
                    return;
                }
                let _ = events.send(Event::Began);
                let _ = events.send(Event::Reasoning("thinking".to_owned()));
                if asked.contains("wait") || asked.contains("crash") {
                    let _ = events.send(Event::Text("Waiting.".to_owned()));
                    let _ = stopped.recv().await;
                    let _ = events.send(match asked.contains("crash") {
                        true => Event::Done(Err(failure("it crashed"))),
                        false => Event::Stopped,
                    });
                    continue;
                }
                if paths.is_empty() {
                    let _ = events.send(Event::Text(format!("echo: {asked}")));
                } else {
                    let _ = events.send(Event::Text("Reading.".to_owned()));
                    let calls = paths.iter().enumerate().map(|(id, path)| {
                        let call = request(
                            id as u64,
                            "tools/call",
                            json!({ "name": "read", "arguments": { "path": path } }),
                        );
                        let (url, token) = (url.clone(), token.clone());
                        async move { post(&url, &token, &call).await }
                    });
                    // As Claude Code does, the tools are called before the
                    // inference that asked for them is counted.
                    let counted = events.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                        let mut usage = Usage::new();
                        usage.input_tokens = Some(7);
                        let _ = counted.send(Event::Usage(usage));
                    });
                    let results = futures::future::join_all(calls).await;
                    let _ = events.send(Event::Began);
                    let said: Vec<String> = results
                        .into_iter()
                        .map(|result| {
                            let (_, response) = result.unwrap_or_default();
                            let content = response.pointer("/result/content");
                            let error = response.pointer("/result/isError") == Some(&json!(true));
                            let text: String = content
                                .and_then(Value::as_array)
                                .into_iter()
                                .flatten()
                                .filter_map(|block| block.get("text")?.as_str())
                                .collect();
                            format!("{}{text}", if error { "error: " } else { "" })
                        })
                        .collect();
                    let _ = events.send(Event::Text(format!("read said: {}", said.join(" | "))));
                }
                let mut usage = Usage::new();
                let nothing = asked.contains("nothing");
                usage.input_tokens = Some(if nothing { 0 } else { 10 });
                usage.output_tokens = Some(if nothing { 0 } else { 2 });
                let _ = events.send(Event::Usage(usage));
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
        });
        let steers = self.steers.map(|takes| {
            let (steers, mut steered) = mpsc::unbounded_channel::<Steer>();
            let seen = self.seen.clone();
            tokio::spawn(async move {
                while let Some(steer) = steered.recv().await {
                    let taken = match (takes, steer.parts.as_slice()) {
                        (true, [Part::Text(text)]) => {
                            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
                            seen.steered.push(text.clone());
                            Ok(())
                        }
                        _ => Err("not now".to_owned()),
                    };
                    let _ = steer.taken.send(taken);
                }
            });
            steers
        });
        Ok(Running {
            prompts,
            steers,
            stops,
            events: reported,
            tools: ToolChannel::mcp(entry, calls, !self.fixed_tools),
            _alive: Box::new(Ended(self.ended.clone())),
        })
    }
}

/// A model on a scripted harness, with what the harness saw and how many
/// of its processes ended.
fn model(limit: usize) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    on(Scripted::default(), limit)
}

/// A model on `harness`.
fn on(harness: Scripted, limit: usize) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    let scratch =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    at(&scratch, harness, limit)
}

/// A model on `harness` whose bridge keeps its directories under `root`.
fn at(
    root: &std::path::Path,
    harness: Scripted,
    limit: usize,
) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    let (seen, ended) = (harness.seen.clone(), harness.ended.clone());
    let bridge = Bridge::new(
        tokio::runtime::Handle::current(),
        Processes::default(),
        limit,
        None,
        root.join("scratch"),
        root.join("kept"),
    );
    let model = Model {
        bridge: Arc::new(bridge),
        harness: Arc::new(harness),
        program: "scripted".into(),
        vendor: Vendor::ClaudeCode,
        model: "model-1".to_owned(),
        context_limit: Some(200_000),
    };
    (model, seen, ended)
}

fn read_tool() -> Option<ToolDefinition> {
    let name = ToolName::new("read").ok()?;
    Some(ToolDefinition::new(
        name,
        "Reads a file.",
        json!({ "type": "object" }),
    ))
}

/// A request for `history` under the system prompt, offering `read`.
fn asks(system: &str, history: &[Message]) -> CompletionRequest {
    CompletionRequest::new(Message::system(system))
        .messages(history.iter().cloned())
        .tools(read_tool())
}

async fn reply(model: &Model, request: CompletionRequest) -> Reply {
    let kind = EffectKind::Completion {
        request: Arc::new(request),
        stream: true,
    };
    model
        .serve(kind, Dispatch::new(EffectId::from_raw(1), true))
        .await
}

/// The response to `request`, if the model answered.
async fn answer(model: &Model, request: CompletionRequest) -> Option<Arc<CompletionResponse>> {
    match reply(model, request).await.into_outcome().await {
        Ok(Answered::Completion(response)) => Some(response),
        _ => None,
    }
}

/// A response's text, the tools it called and why it stopped.
fn said(response: Option<&Arc<CompletionResponse>>) -> (String, Vec<String>, Option<FinishReason>) {
    let Some(response) = response else {
        return Default::default();
    };
    let calls = response
        .choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::ToolCall(call) => Some(format!(
                "{}({})",
                call.function.name.as_str(),
                call.function.arguments_json(),
            )),
            _ => None,
        })
        .collect();
    (
        AssistantContent::concat_text(&response.choice),
        calls,
        response.finish_reason(),
    )
}

/// The assistant message a response becomes in the history.
fn turn(response: Option<&Arc<CompletionResponse>>) -> Message {
    let content = response
        .map(|response| response.choice.clone())
        .unwrap_or_default();
    Message::Assistant(AssistantMessage::new(content))
}

/// The user message that answers each tool call of `response` with what
/// `result` says for its arguments.
fn results(response: Option<&Arc<CompletionResponse>>, result: impl Fn(&str) -> String) -> Message {
    let calls = response.into_iter().flat_map(|response| &response.choice);
    let results = calls
        .filter_map(|content| match content {
            AssistantContent::ToolCall(call) => Some(call.result(vec![ToolResultContent::Text(
                result(&call.function.arguments_json()).into(),
            )])),
            _ => None,
        })
        .collect();
    Message::tool_results(results)
}

fn prompts(seen: &Arc<Mutex<Seen>>) -> Vec<Vec<String>> {
    let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
    seen.started
        .iter()
        .map(|(_, prompts)| prompts.clone())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_call_is_rig_s_to_run_and_its_result_continues_the_same_harness_turn() {
    let (model, seen, ended) = model(4);
    let mut history = vec![Message::user("call read a.txt")];

    let called = answer(&model, asks("Be brief.", &history)).await;
    history.push(turn(called.as_ref()));
    history.push(results(called.as_ref(), |_| "alpha".to_owned()));
    let finished = answer(&model, asks("Be brief.", &history)).await;

    assert_eq!(
        said(called.as_ref()),
        (
            "Reading.".to_owned(),
            vec![r#"read({"path":"a.txt"})"#.to_owned()],
            Some(FinishReason::ToolCalls),
        ),
    );
    assert_eq!(
        said(finished.as_ref()),
        (
            "read said: alpha".to_owned(),
            Vec::new(),
            Some(FinishReason::Stop)
        ),
    );
    // Each reply carries the counters of its own inference.
    assert_eq!(
        called.map(|response| response.usage.input_tokens),
        Some(Some(7))
    );
    assert_eq!(
        finished.map(|response| response.usage.input_tokens),
        Some(Some(10))
    );
    assert_eq!(prompts(&seen), vec![vec!["call read a.txt".to_owned()]]);
    assert_eq!(ended.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn calls_made_together_are_one_reply_and_each_gets_its_own_result() {
    let (model, _, _) = model(4);
    let mut history = vec![Message::user("call read a.txt and call read b.txt")];

    let called = answer(&model, asks("", &history)).await;
    history.push(turn(called.as_ref()));
    // Answered in the other order: a result goes to the call it names.
    let Message::User { content } = results(called.as_ref(), |arguments| format!("<{arguments}>"))
    else {
        return;
    };
    history.push(Message::User {
        content: content.into_iter().rev().collect(),
    });
    let finished = answer(&model, asks("", &history)).await;

    assert_eq!(said(called.as_ref()).1.len(), 2);
    assert_eq!(
        said(finished.as_ref()).0,
        r#"read said: <{"path":"a.txt"}> | <{"path":"b.txt"}>"#,
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_next_user_message_goes_to_the_same_harness() {
    let (model, seen, ended) = model(4);
    let mut history = vec![Message::user("one")];

    let first = answer(&model, asks("Be brief.", &history)).await;
    history.push(turn(first.as_ref()));
    history.push(Message::user("two"));
    let second = answer(&model, asks("Be brief.", &history)).await;

    assert_eq!(said(first.as_ref()).0, "echo: one");
    assert_eq!(said(second.as_ref()).0, "echo: two");
    assert_eq!(
        prompts(&seen),
        vec![vec!["one".to_owned(), "two".to_owned()]]
    );
    assert_eq!(ended.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_history_the_harness_did_not_answer_starts_a_new_one_with_it_written_out() {
    let (model, seen, _) = model(4);
    let Ok(read) = ToolName::new("read") else {
        return;
    };
    let call = ToolCall::from_wire("c1", ToolFunction::new(read, json!({ "path": "a.txt" })));
    let result = call.result(vec![ToolResultContent::Text("alpha".into())]);
    let earlier = [
        Message::user("call read a.txt"),
        Message::Assistant(AssistantMessage::new(vec![
            AssistantContent::text("Reading."),
            AssistantContent::ToolCall(call),
        ])),
        Message::tool_results(vec![result]),
        Message::assistant("It says alpha."),
        Message::user("and now?"),
    ];

    let answered = answer(&model, asks("Be brief.", &earlier)).await;

    let opening = prompts(&seen)
        .into_iter()
        .flatten()
        .next()
        .unwrap_or_default();
    assert!(
        said(answered.as_ref()).0.ends_with("and now?"),
        "{:?}",
        said(answered.as_ref())
    );
    // A tool's output is under a heading of its own, not the user's.
    for expected in [
        "<conversation>\n## User\ncall read a.txt\n",
        "## Assistant\nReading.\n[called `read` with {\"path\":\"a.txt\"}]\n",
        "## Tool result of `read`\nalpha\n",
        "## Assistant\nIt says alpha.\n\n</conversation>\n\nand now?",
    ] {
        assert!(
            opening.contains(expected),
            "{expected:?} is not in {opening:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn another_system_prompt_or_tool_set_is_another_harness() {
    let (model, seen, _) = model(4);
    let mut history = vec![Message::user("one")];
    let first = answer(&model, asks("Be brief.", &history)).await;
    history.push(turn(first.as_ref()));
    history.push(Message::user("two"));

    let _ = answer(&model, asks("Be thorough.", &history)).await;
    let untooled =
        CompletionRequest::new(Message::system("Be brief.")).messages(history.iter().cloned());
    let _ = answer(&model, untooled).await;

    let systems: Vec<String> = {
        let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.started
            .iter()
            .map(|(system, _)| system.clone())
            .collect()
    };
    // Each harness is told its own note after the system prompt.
    assert_eq!(
        systems,
        [
            "Be brief.\n\nTools are `x__read`.",
            "Be thorough.\n\nTools are `x__read`.",
            "Be brief.\n\nTools are `x__read`.",
        ],
    );
}

/// The user message that answers each tool call of `response` with `result`
/// and says `said` beside the results, as Rig sends what the user typed
/// while the tools ran.
fn results_and(response: Option<&Arc<CompletionResponse>>, result: &str, said: &str) -> Message {
    let Message::User { content } = results(response, |_| result.to_owned()) else {
        return Message::user(said);
    };
    Message::User {
        content: content
            .into_iter()
            .chain([UserContent::text(said)])
            .collect(),
    }
}

/// What a model on `harness` said once its user had said `and b.txt too`
/// while its tool ran, the prompts the harness got and the messages it took
/// for its running turn. Either way the harness goes on.
async fn steered(harness: Scripted) -> (String, Vec<String>, Vec<String>) {
    let (model, seen, ended) = on(harness, 4);
    let mut history = vec![Message::user("call read a.txt")];
    let called = answer(&model, asks("Be brief.", &history)).await;
    history.push(turn(called.as_ref()));
    history.push(results_and(called.as_ref(), "alpha", "and b.txt too"));
    let finished = answer(&model, asks("Be brief.", &history)).await;

    assert_eq!(ended.load(Ordering::SeqCst), 0);
    let prompted = prompts(&seen).into_iter().flatten().collect();
    let taken = std::mem::take(&mut seen.lock().unwrap_or_else(PoisonError::into_inner).steered);
    (said(finished.as_ref()).0, prompted, taken)
}

#[tokio::test(flavor = "multi_thread")]
async fn what_the_user_says_while_a_tool_runs_is_a_message_for_the_running_turn() {
    let takes = Scripted {
        steers: Some(true),
        ..Scripted::default()
    };

    let (said, prompted, taken) = steered(takes).await;

    // The tool's result is the tool's alone.
    assert_eq!(said, "read said: alpha");
    assert_eq!(taken, ["and b.txt too"]);
    assert_eq!(prompted, ["call read a.txt"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_that_takes_no_message_is_prompted_with_it_when_its_turn_ends() {
    let refuses = Scripted {
        steers: Some(false),
        ..Scripted::default()
    };
    for harness in [Scripted::default(), refuses] {
        let (said, prompted, taken) = steered(harness).await;

        // One reply holds both turns: the tool's result, the tool's alone,
        // and then the answer to the message.
        assert_eq!(said, "read said: alpha\n\necho: and b.txt too");
        assert_eq!(taken, Vec::<String>::new());
        assert_eq!(prompted, ["call read a.txt", "and b.txt too"]);
    }
}

/// Reads `stream` until `text` was said, then drops it, as Rig does with a
/// reply the user stopped, and gives the session time to stop its turn.
async fn stopped_at(model: &Model, request: CompletionRequest, text: &str) {
    let Reply::Stream(mut stream) = reply(model, request).await else {
        return;
    };
    while let Some(Ok(item)) = stream.next().await {
        if format!("{item:?}").contains(text) {
            break;
        }
    }
    drop(stream);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_reply_stops_the_turn_and_the_harness_goes_on_with_what_is_said_next() {
    let (model, seen, ended) = model(4);
    let stopped = Message::user(STOPPED);

    // Rig may keep what it had of the reply, or nothing of it.
    stopped_at(&model, asks("", &[Message::user("wait a")]), "Waiting.").await;
    let kept = [
        Message::user("wait a"),
        Message::assistant("Wai"),
        stopped.clone(),
        Message::user("one"),
    ];
    let first = answer(&model, asks("", &kept)).await;
    let mut history = kept.to_vec();
    history.extend([turn(first.as_ref()), Message::user("wait b")]);
    stopped_at(&model, asks("", &history), "Waiting.").await;
    history.extend([stopped, Message::user("two")]);
    let second = answer(&model, asks("", &history)).await;

    assert_eq!(said(first.as_ref()).0, format!("echo: {STOPPED}\none"));
    assert_eq!(said(second.as_ref()).0, format!("echo: {STOPPED}\ntwo"));
    // One harness had every prompt, and only what was said after each stop.
    assert_eq!(
        prompts(&seen),
        vec![vec![
            "wait a".to_owned(),
            format!("{STOPPED}\none"),
            "wait b".to_owned(),
            format!("{STOPPED}\ntwo"),
        ]]
    );
    assert_eq!(ended.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_harness_goes_on_only_the_conversation_it_was_stopped_in() {
    let (model, seen, _) = model(4);

    stopped_at(&model, asks("", &[Message::user("wait a")]), "Waiting.").await;
    // The same request answered in full elsewhere, and one stopped after
    // other words: neither is what this harness has.
    let whole = [
        Message::user("wait a"),
        Message::assistant("Waiting. Done."),
        Message::user("one"),
    ];
    let other = [
        Message::user("wait a"),
        Message::assistant("Wondering"),
        Message::user(STOPPED),
        Message::user("one"),
    ];
    let _ = answer(&model, asks("", &whole)).await;
    let _ = answer(&model, asks("", &other)).await;

    let opened = prompts(&seen);
    assert_eq!(opened.len(), 3, "{opened:?}");
    let written = opened.concat().concat();
    assert!(written.contains("Waiting. Done.") && written.contains("Wondering"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turn_that_fails_instead_of_stopping_ends_its_harness() {
    let (model, _, ended) = model(4);

    stopped_at(&model, asks("", &[Message::user("crash")]), "Waiting.").await;
    for _ in 0..300 {
        if ended.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Nothing says the harness has the prompt: nothing goes on from it.
    assert_eq!(ended.load(Ordering::SeqCst), 1);
}

#[test]
fn the_digest_of_a_message_tells_images_apart() {
    let with = |bytes: &str| {
        let image = Image {
            data: DocumentSourceKind::Base64(bytes.to_owned()),
            ..Image::default()
        };
        let content = vec![UserContent::text("look"), UserContent::Image(image)];
        digested(&Message::User { content })
    };

    assert_eq!(with("AAAA"), with("AAAA"));
    assert_ne!(with("AAAA"), with("AAAB"));
    // And where an image is among the words.
    let image = || UserContent::Image(Image::default());
    let word = || UserContent::text("[an image]");
    assert_ne!(
        digested(&Message::User {
            content: vec![image(), word()]
        }),
        digested(&Message::User {
            content: vec![word(), image()]
        }),
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reply_dropped_with_a_call_open_gives_the_call_up_and_keeps_the_harness() {
    let (model, seen, ended) = model(4);
    let history = [Message::user("call read a.txt")];

    stopped_at(&model, asks("", &history), "ToolCall").await;
    let next = [
        history[0].clone(),
        Message::user(STOPPED),
        Message::user("more"),
    ];
    let went_on = answer(&model, asks("", &next)).await;

    assert_eq!(said(went_on.as_ref()).0, format!("echo: {STOPPED}\nmore"));
    assert_eq!(prompts(&seen).len(), 1);
    assert_eq!(ended.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_bridge_goes_on_from_the_session_a_harness_saved() {
    let root =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    let saving = || Scripted {
        saves: true,
        ..Scripted::default()
    };
    let mut history = vec![Message::user("one")];
    {
        let (model, ..) = at(&root, saving(), 4);
        let first = answer(&model, asks("", &history)).await;
        history.extend([turn(first.as_ref()), Message::user("two")]);
    }

    // Another bridge, as after Rig started again: the harness is started on
    // what the first saved, and sent only what the user said since.
    let (model, seen, _) = at(&root, saving(), 4);
    let second = answer(&model, asks("", &history)).await;
    assert_eq!(said(second.as_ref()).0, "echo: two");
    assert_eq!(prompts(&seen), vec![vec!["two".to_owned()]]);
    let resumed = |seen: &Arc<Mutex<Seen>>| {
        let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.resumed.clone()
    };
    assert_eq!(resumed(&seen), ["saved-0"]);

    // While the harness answers, nothing can go on from what it saved: its
    // session is ahead of Rig's history.
    history.extend([turn(second.as_ref()), Message::user("call read a.txt")]);
    let called = answer(&model, asks("", &history)).await;
    history.extend([
        turn(called.as_ref()),
        results(called.as_ref(), |_| "alpha".to_owned()),
    ]);
    drop(model);
    let (model, seen, _) = at(&root, saving(), 4);
    let _ = answer(&model, asks("", &history)).await;
    assert_eq!(resumed(&seen), Vec::<String>::new());
    let opened = prompts(&seen).concat().concat();
    assert!(opened.contains("<conversation>"), "{opened}");

    // Nor from a conversation that is not the one it saved.
    let other = [
        Message::user("one"),
        Message::assistant("echo: uno"),
        Message::user("two"),
    ];
    let (model, seen, _) = at(&root, saving(), 4);
    let _ = answer(&model, asks("", &other)).await;
    assert_eq!(resumed(&seen), Vec::<String>::new());
    drop(model);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_bridge_goes_on_from_a_turn_that_was_stopped_and_writes_out_what_it_cannot() {
    let root =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    let saving = |forgets| Scripted {
        saves: true,
        forgets,
        ..Scripted::default()
    };
    let mut history = vec![Message::user("wait a")];
    {
        let (model, ..) = at(&root, saving(false), 4);
        stopped_at(&model, asks("", &history), "Waiting.").await;
        // The stopped session is waiting once its turn has ended.
        for _ in 0..300 {
            if model.bridge.snapshot().warm.len() == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }
    history.extend([
        Message::assistant("Wai"),
        Message::user(STOPPED),
        Message::user("one"),
    ]);

    let (model, seen, _) = at(&root, saving(false), 4);
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, format!("echo: {STOPPED}\none"));
    assert_eq!(prompts(&seen), vec![vec![format!("{STOPPED}\none")]]);
    history.extend([turn(first.as_ref()), Message::user("two")]);
    drop(model);

    // A harness that no longer has what it saved: the conversation is
    // written out for a new one, and answered all the same.
    let (model, seen, _) = at(&root, saving(true), 4);
    let second = answer(&model, asks("", &history)).await;
    assert_eq!(said(second.as_ref()).0, "echo: \n\ntwo");
    let opened = prompts(&seen);
    assert_eq!(opened.len(), 2, "{opened:?}");
    assert_eq!(opened.first(), Some(&vec!["two".to_owned()]));
    assert!(opened.concat().concat().contains("<conversation>"));
    drop(model);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_saved_session_that_keeps_its_tools_is_gone_on_from_only_under_them() {
    let root =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    for (fixed_tools, goes_on) in [(false, 1), (true, 0)] {
        let root = root.join(if fixed_tools { "fixed" } else { "free" });
        let saving = || Scripted {
            saves: true,
            fixed_tools,
            ..Scripted::default()
        };
        let mut history = vec![Message::user("one")];
        {
            let (model, ..) = at(&root, saving(), 4);
            let first = answer(&model, asks("", &history)).await;
            history.extend([turn(first.as_ref()), Message::user("two")]);
        }

        // The conversation goes on without the tool it was offered before.
        let (model, seen, _) = at(&root, saving(), 4);
        let bare = CompletionRequest::new(Message::system("")).messages(history.iter().cloned());
        let _ = answer(&model, bare).await;
        let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(seen.resumed.len(), goes_on, "fixed tools: {fixed_tools}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn waiting_harnesses_past_the_limit_end_oldest_first() {
    let (model, seen, ended) = model(2);

    for prompt in ["one", "two", "three"] {
        let _ = answer(&model, asks("", &[Message::user(prompt)])).await;
    }
    let after_three = ended.load(Ordering::SeqCst);
    // The oldest conversation goes on in a new harness, the newest in its own.
    let again = |prompt: &str| {
        let history = [
            Message::user(prompt),
            Message::assistant(format!("echo: {prompt}")),
            Message::user("more"),
        ];
        asks("", &history)
    };
    let _ = answer(&model, again("three")).await;
    let _ = answer(&model, again("one")).await;

    assert_eq!(after_three, 1);
    assert_eq!(prompts(&seen).len(), 4);
    assert_eq!(
        prompts(&seen).get(2),
        Some(&vec!["three".to_owned(), "more".to_owned()])
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_options_a_harness_cannot_take_are_named() {
    let (model, _, _) = model(1);
    let plain = asks("", &[Message::user("one")]);
    let tuned = plain.clone().temperature(0.2).max_tokens(100);
    let left_out = |request: CompletionRequest| -> Vec<String> {
        let kind = EffectKind::Completion {
            request: Arc::new(request),
            stream: true,
        };
        let refused = model.check(&kind);
        refused
            .into_iter()
            .map(|refused| refused.option.into_owned())
            .collect()
    };

    assert_eq!(left_out(plain), Vec::<String>::new());
    assert_eq!(left_out(tuned), ["temperature", "max_tokens"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_history_with_another_reply_is_another_conversation() {
    let (model, seen, _) = model(4);
    let first = answer(&model, asks("", &[Message::user("one")])).await;
    let elsewhere = [
        Message::user("one"),
        Message::assistant("something this harness never said"),
        Message::user("two"),
    ];

    let second = answer(&model, asks("", &elsewhere)).await;

    assert_eq!(said(first.as_ref()).0, "echo: one");
    assert!(said(second.as_ref()).0.ends_with("two"));
    assert_eq!(prompts(&seen).len(), 2);
}

/// One turn offering `read`, then the next offering `read` and `write`:
/// how many harnesses ran, and the listings made on being told.
async fn retooled(harness: Scripted) -> (usize, Vec<Vec<String>>) {
    let waits_relist = harness.listens && !harness.fixed_tools;
    let listens = harness.listens;
    let listening = harness.listening.clone();
    let listed_done = harness.listed_done.clone();
    let (model, seen, _) = on(harness, 4);
    let mut history = vec![Message::user("one")];
    let first = answer(&model, asks("", &history)).await;
    history.push(turn(first.as_ref()));
    history.push(Message::user("two"));
    let write = ToolName::new("write").ok();
    let write =
        write.map(|name| ToolDefinition::new(name, "Writes a file.", json!({ "type": "object" })));
    if listens {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), listening.notified()).await;
    }

    let _ = answer(&model, asks("", &history).tools(write)).await;
    if waits_relist {
        let _ =
            tokio::time::timeout(std::time::Duration::from_secs(2), listed_done.notified()).await;
    }

    let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
    (seen.started.len(), seen.listed.clone())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_told_of_other_tools_lists_them_and_runs_on() {
    let listening = Scripted {
        listens: true,
        ..Scripted::default()
    };

    let (harnesses, listed) = retooled(listening).await;

    assert_eq!(harnesses, 1);
    assert_eq!(listed, [["read".to_owned(), "write".to_owned()]]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_that_cannot_be_told_or_fixes_its_tools_is_replaced() {
    let deaf = Scripted::default();
    let fixed = Scripted {
        listens: true,
        fixed_tools: true,
        ..Scripted::default()
    };

    let (unheard, _) = retooled(deaf).await;
    let (unchanged, listed) = retooled(fixed).await;

    assert_eq!(unheard, 2);
    assert_eq!((unchanged, listed), (2, Vec::new()));
}

/// A history whose one tool output is about 160 KB of four-byte characters,
/// then the user's `latest` message.
fn huge_tool_history(latest: &str) -> Vec<Message> {
    let huge_output = format!("HEAD {} TAIL", "🚀".repeat(40_000));
    let Ok(shell_name) = ToolName::new("shell") else {
        return Vec::new();
    };
    let call = ToolCall::new(
        rig_harness::rig_core::message::CallId::from_wire("call-1"),
        ToolFunction::new(shell_name, json!({})),
    );
    let tool_result = Message::tool_results(vec![
        call.result(vec![ToolResultContent::Text(huge_output.into())]),
    ]);
    let assistant_call =
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            call,
        )]));
    vec![
        Message::user("first turn"),
        assistant_call,
        tool_result,
        Message::user(latest),
    ]
}

/// A tool call does not end the turn of the user who attached an image.
#[test]
fn cold_replay_keeps_unanswered_images_in_tool_order() {
    use rig_harness::rig_core::message::{CallId, ImageMediaType};
    let Some(name) = ToolName::new("screen").ok() else {
        return;
    };
    let result = |data: &str| {
        let call = ToolCall::new(
            CallId::from_wire(data),
            ToolFunction::new(name.clone(), json!({})),
        );
        let image =
            ToolResultContent::image_base64(data.to_owned(), Some(ImageMediaType::PNG), None);
        Arc::new(Message::tool_results(vec![
            call.result(vec![image.clone(), image]),
        ]))
    };
    let history = [
        result("AAAA"),
        Arc::new(Message::assistant("seen")),
        Arc::new(Message::User {
            content: vec![
                UserContent::ToolResult(
                    ToolCall::from_wire("earlier", ToolFunction::new(name.clone(), json!({})))
                        .result(vec![ToolResultContent::image_base64(
                            "PAST".to_owned(),
                            Some(ImageMediaType::PNG),
                            None,
                        )]),
                ),
                UserContent::image_base64("USER".to_owned(), Some(ImageMediaType::PNG), None),
            ],
        }),
        Arc::new(Message::Assistant(AssistantMessage::new(vec![
            AssistantContent::tool_call("BBBB", name.clone(), json!({})),
            AssistantContent::tool_call("CCCC", name.clone(), json!({})),
        ]))),
        result("BBBB"),
        result("CCCC"),
        Arc::new(Message::user("compare")),
    ];
    let parts = opening(&history);
    let images: Vec<_> = parts
        .iter()
        .filter_map(|part| match part {
            Part::Image { data, .. } => Some(data.as_str()),
            Part::Text(_) => None,
        })
        .collect();
    assert_eq!(images, ["USER", "BBBB", "BBBB", "CCCC", "CCCC"]);
    assert!(
        !parts
            .iter()
            .any(|part| matches!(part, Part::Text(text) if text.trim().is_empty()))
    );
    assert!(
        matches!(parts.first(), Some(Part::Text(text)) if text.contains("## Tool result of `screen`"))
    );
    assert!(matches!(parts.last(), Some(Part::Text(text)) if text == "compare"));
}

/// A new session's opening replays the whole history, however large, the
/// user's latest message last: nothing is elided or omitted.
#[test]
fn a_cold_opening_replays_the_whole_history() {
    let history: Vec<Arc<Message>> = huge_tool_history("LATEST_USER_CANARY")
        .into_iter()
        .map(Arc::new)
        .collect();
    let parts = opening(&history);
    let texts: Vec<&str> = parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            Part::Image { .. } => None,
        })
        .collect();
    let joined = texts.join("\n");
    assert!(joined.contains(&"🚀".repeat(40_000)), "{}", joined.len());
    assert!(joined.contains("HEAD") && joined.contains("TAIL"));
    assert!(
        texts
            .last()
            .is_some_and(|last| *last == "LATEST_USER_CANARY")
    );
    assert!(!joined.contains("elided") && !joined.contains("omitted"));
}

/// A cold opening within the model's input limit goes to the harness whole,
/// past the 160 KB the bridge once cut it to; one over the limit is refused
/// as an overflow before any harness starts, so compaction can shorten the
/// conversation and the call can go again, and none of it is left out.
#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_goes_whole_within_the_limit_and_is_refused_as_an_overflow_over_it() {
    let history = huge_tool_history("LATEST_USER_CANARY");
    let (model, seen, _) = model(4);
    let answered = answer(&model, asks("", &history)).await;
    assert!(answered.is_some());
    let sent = prompts(&seen).concat().concat();
    assert!(sent.contains(&"🚀".repeat(40_000)), "{}", sent.len());
    assert!(sent.contains("LATEST_USER_CANARY"));

    let (small, seen, _) = self::model(4);
    let model = Model {
        context_limit: Some(5_000),
        ..small
    };
    let refused = reply(&model, asks("", &history)).await.into_outcome().await;
    let report = refused.err();
    assert!(
        report
            .as_ref()
            .is_some_and(|report| report.is_context_overflow()
                && report.failure_class() == FailureClass::ContextOverflow
                && !report.is_retryable()),
        "{report:?}"
    );
    assert!(prompts(&seen).is_empty(), "no harness started");
    // Updating the catalog doesn't replace an already connected model's handler.
    model.bridge.signal(super::BridgeSignal::Window {
        vendor: model.vendor,
        model: model.model.clone(),
        limit: 200_000,
    });
    assert!(answer(&model, asks("", &history)).await.is_some());
    assert_eq!(prompts(&seen).len(), 1);
    assert_eq!(replay_budget(None), replay_budget(Some(200_000)));
    assert_eq!(replay_budget(Some(0)), replay_budget(None));
}

/// Whether a cold opening of `history` under `system` to a model whose
/// input limit is `limit` is refused as an overflow before any harness starts.
async fn refused_cold(system: &str, history: &[Message], limit: u32) -> bool {
    let (model, seen, _) = model(4);
    let model = Model {
        context_limit: Some(limit),
        ..model
    };
    let outcome = reply(&model, asks(system, history))
        .await
        .into_outcome()
        .await;
    let overflow = outcome.err().is_some_and(|it| it.is_context_overflow());
    overflow && prompts(&seen).is_empty()
}

/// A cold opening counts the system prompt and the tools it starts with,
/// not only the conversation: a short conversation under a system prompt
/// over the limit is refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_counts_its_system_prompt() {
    let history = [Message::user("hello")];
    assert!(!refused_cold("short", &history, 20_000).await);
    assert!(refused_cold(&"s".repeat(100_000), &history, 20_000).await);
}

/// A cold opening counts text in UTF-16 code units, as Rig's estimator
/// does: 40 000 rockets are 80 000 units, about 20 000 tokens.
#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_counts_utf16_units() {
    let history = huge_tool_history("LATEST_USER_CANARY");
    assert!(refused_cold("", &history, 15_000).await);
    assert!(!refused_cold("", &history, 25_000).await);
}

/// A harness with a single-prompt byte cap refuses an oversized cold opening
/// with `CONTEXT_OVERFLOW` before launching, even when the model's context
/// window is much larger (as with Antigravity's ~191 KiB `USER_INPUT` cap).
#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_respects_harness_opening_prompt_bytes_cap() {
    let antigravity = crate::acp::Acp(Arc::new(crate::antigravity::Antigravity));
    assert_eq!(
        antigravity.opening_prompt_bytes(),
        Some(crate::antigravity::OPENING_PROMPT_BYTES)
    );

    let (base, seen, _) = on(
        Scripted {
            opening_prompt_bytes: Some(512),
            ..Scripted::default()
        },
        4,
    );
    let model = Model {
        vendor: Vendor::Antigravity,
        model: "gemini-4-neon-high".to_owned(),
        context_limit: Some(1_000_000),
        ..base
    };

    // Over the harness byte cap -> refused with ContextOverflow before launch.
    let big = [
        Message::user("x".repeat(400)),
        Message::assistant("y".repeat(400)),
        Message::user("LATEST_PROMPT"),
    ];
    let outcome = reply(&model, asks("", &big)).await.into_outcome().await;
    let report = outcome.err();
    assert!(
        report
            .as_ref()
            .is_some_and(|report| report.is_context_overflow()
                && report.failure_class() == FailureClass::ContextOverflow
                && !report.is_retryable()),
        "{report:?}"
    );
    assert!(prompts(&seen).is_empty(), "no harness started over cap");

    // Under the harness byte cap -> starts and answers normally.
    let small = [Message::user("hello")];
    assert!(answer(&model, asks("", &small)).await.is_some());
    assert_eq!(prompts(&seen).len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_reset_stops_waiting_sessions() {
    let (model, _, ended) = model(4);
    let _ = answer(&model, asks("", &[Message::user("hello")])).await;
    assert_eq!(model.bridge.snapshot().warm.len(), 1);
    assert_eq!(model.bridge.reset(), 1);
    assert_eq!(model.bridge.snapshot().warm.len(), 0);
    assert_eq!(ended.load(Ordering::SeqCst), 1);
}

#[test]
fn a_reply_s_context_is_its_last_inference_s_not_the_sum() {
    // Multi-round ACP turn: turn totals have 3.5M input, but latest
    // usage_update says 105k context.
    let mut turn = TurnUsage::default();
    turn.count(
        Usage::new()
            .input_tokens(3_500_000)
            .output_tokens(40_000)
            .total_tokens(3_540_000),
    );
    assert_eq!(turn.total().context_tokens(), Some(3_540_000));
    turn.context_used = Some(105_000);
    let fixed = turn.total();
    assert_eq!(fixed.context_tokens(), Some(105_000));
    assert_eq!(fixed.input_tokens, Some(3_500_000));
    assert_eq!(fixed.output_tokens, Some(40_000));

    // Delayed multi-report harness (e.g. Codex): two per-inference usages
    // landed in one answer() call, summing input_tokens to 5,736; context
    // must reflect only the last inference (2,921), not the sum (5,761).
    let mut turn = TurnUsage::default();
    for (input, output) in [(2_830, 10), (2_906, 15)] {
        let counted = Usage::new().input_tokens(input).output_tokens(output);
        turn.count(counted.total_tokens(input + output));
    }
    // An inference that counts nothing leaves the context as it was.
    turn.count(Usage::new().input_tokens(0).output_tokens(0));
    let fixed = turn.total();
    assert_eq!(fixed.context_tokens(), Some(2_921));
    assert_eq!(fixed.input_tokens, Some(5_736));
}

#[test]
fn a_reply_with_a_call_open_always_has_a_time_to_be_over_by() {
    let now = tokio::time::Instant::now();
    let (settle, count) = (now + super::SETTLE, now + super::COUNT_SETTLE);
    let idle = SettleState::Idle { counting: false };
    assert_eq!(idle.deadline(), None);
    assert_eq!(idle.began(now).deadline(), None);
    assert_eq!(idle.began(now).counted(), idle);

    // Counted before its call, the reply waits for the calls beside it.
    let waiting = idle.called(now);
    assert_eq!(waiting.deadline(), Some(settle));
    assert_eq!(waiting.called(count), waiting);
    // Not yet counted, it waits for the counters, but not for ever:
    // whether the inference began before the call or after it.
    for counting in [idle.began(now).called(now), idle.called(now).began(now)] {
        assert_eq!(counting.deadline(), Some(count));
        assert_eq!(counting.began(count).called(count), counting);
        assert_eq!(counting.counted(), waiting);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_made_before_its_inference_is_said_to_begin_still_ends_the_reply() {
    let open = Arc::new(Notify::new());
    let opened = open.clone();
    let (_, model, _) = fn_model(
        Vendor::ClaudeCode,
        false,
        move |_, url, token, mut prompted, events| {
            let opened = opened.clone();
            async move {
                if prompted.recv().await.is_none() {
                    return;
                }
                let call = request(
                    1,
                    "tools/call",
                    json!({ "name": "read", "arguments": { "path": "a.txt" } }),
                );
                let calling = tokio::spawn(async move { post(&url, &token, &call).await });
                // The inference is said to begin once the reply has the
                // call, and is never counted.
                opened.notified().await;
                let _ = events.send(Event::Began);
                let _ = calling.await;
            }
        },
    );

    let mut stream = reply(&model, asks("", &[Message::user("go")]))
        .await
        .into_stream();
    let mut began = None;
    let ended = async {
        while let Some(Ok(item)) = stream.next().await {
            if let Relayed::Done(response) = &item {
                return response.finish_reason();
            }
            // The session wrote the call: it is open from here on.
            if began.is_none() && format!("{item:?}").contains("a.txt") {
                began = Some(std::time::Instant::now());
                open.notify_one();
            }
        }
        None
    };
    let ended = tokio::time::timeout(std::time::Duration::from_secs(10), ended).await;

    assert_eq!(ended, Ok(Some(FinishReason::ToolCalls)));
    // The reply waited for the counters: it would be over a settle after
    // the call had the inference begun too late for the session to see.
    let waited = began.map(|began| began.elapsed());
    assert!(waited.is_some_and(|waited| waited >= super::COUNT_SETTLE));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_the_harness_refuses_fails_alone_and_its_session_takes_the_next() {
    let prompts_seen = Arc::new(Mutex::new(Vec::new()));
    let captured_in = prompts_seen.clone();
    let (bridge, model, starts) = fn_model(
        Vendor::Codex,
        false,
        move |_, _, _, mut prompted, events| {
            let prompts_seen = captured_in.clone();
            async move {
                let mut turn = 0;
                while let Some(prompt) = prompted.recv().await {
                    let text: Vec<String> = prompt
                        .parts
                        .into_iter()
                        .filter_map(|part| match part {
                            Part::Text(text) => Some(text),
                            Part::Image { .. } => None,
                        })
                        .collect();
                    prompts_seen
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(text.join("\n"));
                    turn += 1;
                    let _ = events.send(match turn {
                        2 => Event::Refused(failure("rate limited")),
                        _ => Event::Text(format!("turn-{turn}")),
                    });
                    if turn != 2 {
                        let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                    }
                }
            }
        },
    );
    let mut history = vec![Message::user("first")];
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, "turn-1");

    history.extend([turn(first.as_ref()), Message::user("second")]);
    let refused = reply(&model, asks("", &history)).await.into_outcome().await;
    let refused = refused.err().map(|report| format!("{report:?}"));
    assert!(refused.is_some_and(|why| why.contains("rate limited")));
    assert_eq!(bridge.snapshot().warm.len(), 1);

    // What was refused is asked again, with what is said next.
    history.push(Message::user("third"));
    let third = answer(&model, asks("", &history)).await;
    assert_eq!(said(third.as_ref()).0, "turn-3");
    assert_eq!(starts.load(Ordering::SeqCst), 1);
    let captured = prompts_seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(captured, ["first", "second", "second\nthird"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_prompt_after_reopening_a_saved_session_restores_its_stand() {
    struct SavedHarness {
        starts: Arc<AtomicUsize>,
        resumes: Arc<Mutex<Vec<Option<String>>>>,
        prompts: Arc<Mutex<Vec<String>>>,
    }
    impl Harness for SavedHarness {
        fn note(&self, _: Option<&std::path::Path>) -> String {
            String::new()
        }
        fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
            let run = self.starts.fetch_add(1, Ordering::SeqCst) + 1;
            self.resumes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(launch.resume.map(str::to_owned));
            let (prompts, mut prompted) = mpsc::unbounded_channel::<Prompt>();
            let (events, reported) = mpsc::unbounded_channel();
            let seen = self.prompts.clone();
            tokio::spawn(async move {
                let _ = events.send(Event::Saved("thread-1".to_owned()));
                while let Some(prompt) = prompted.recv().await {
                    let text: Vec<String> = prompt
                        .parts
                        .into_iter()
                        .filter_map(|part| match part {
                            Part::Text(text) => Some(text),
                            Part::Image { .. } => None,
                        })
                        .collect();
                    seen.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(text.join("\n"));
                    if run == 2 {
                        let _ = events.send(Event::Refused(failure("rate limited")));
                    } else {
                        let _ = events.send(Event::Text(format!("run-{run}")));
                        let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                    }
                }
            });
            let (_call_tx, calls) = mpsc::unbounded_channel();
            Ok(Running {
                prompts,
                steers: None,
                stops: mpsc::unbounded_channel().0,
                events: reported,
                tools: ToolChannel::Direct(calls),
                _alive: Box::new(()),
            })
        }
    }

    let starts = Arc::new(AtomicUsize::new(0));
    let resumes = Arc::new(Mutex::new(Vec::new()));
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let scratch =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    let bridge = Arc::new(Bridge::new(
        tokio::runtime::Handle::current(),
        Processes::default(),
        2,
        None,
        scratch.join("scratch"),
        scratch.join("kept"),
    ));
    let model = Model {
        bridge: bridge.clone(),
        harness: Arc::new(SavedHarness {
            starts: starts.clone(),
            resumes: resumes.clone(),
            prompts: prompts.clone(),
        }),
        program: "test".into(),
        vendor: Vendor::Codex,
        model: "model-1".to_owned(),
        context_limit: Some(200_000),
    };

    let mut history = vec![Message::user("first")];
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, "run-1");
    assert_eq!(bridge.reset(), 1);

    // Reopen from disk; the harness refuses the prompt without taking it.
    history.extend([turn(first.as_ref()), Message::user("second")]);
    let refused = reply(&model, asks("", &history)).await.into_outcome().await;
    let refused = refused.err().map(|report| format!("{report:?}"));
    assert!(refused.is_some_and(|why| why.contains("rate limited")));
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    assert_eq!(bridge.snapshot().warm.len(), 1);

    // Drop the live process so the next request must reopen the restored
    // on-disk checkpoint rather than replaying history in a fresh thread.
    assert_eq!(bridge.reset(), 1);
    history.push(Message::user("third"));
    let third = answer(&model, asks("", &history)).await;
    assert_eq!(said(third.as_ref()).0, "run-3");

    let resumes = resumes
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let prompts = prompts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(
        resumes,
        [
            None,
            Some("thread-1".to_owned()),
            Some("thread-1".to_owned())
        ]
    );
    assert_eq!(prompts, ["first", "second", "second\nthird"]);
    let _ = std::fs::remove_dir_all(&scratch);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reply_that_counts_nothing_leaves_the_context_last_counted() {
    let (model, _, _) = model(4);
    let mut history = vec![Message::user("hello")];
    let first = answer(&model, asks("", &history)).await;
    history.extend([turn(first.as_ref()), Message::user("nothing")]);
    let second = answer(&model, asks("", &history)).await;

    assert_eq!(said(second.as_ref()).0, "echo: nothing");
    let snapshot = model.bridge.snapshot();
    let warm = snapshot.warm.first().map(|warm| warm.context_tokens);
    let stats = snapshot.vendors.get(&Vendor::ClaudeCode);
    assert_eq!(warm, Some(Some(12)));
    assert_eq!(stats.and_then(|stats| stats.last_context_tokens), Some(12));
}

#[tokio::test(flavor = "multi_thread")]
async fn duplicate_tool_results_do_not_reuse_waiting_session() {
    let (model, seen, _) = model(4);
    let mut history = vec![Message::user("call read a.txt and call read b.txt")];
    let called = answer(&model, asks("", &history)).await;
    let first_call = called
        .as_ref()
        .into_iter()
        .flat_map(|response| &response.choice)
        .find_map(|content| match content {
            AssistantContent::ToolCall(call) => Some(call.clone()),
            _ => None,
        });
    assert_eq!(said(called.as_ref()).1.len(), 2);
    let Some(first_call) = first_call else {
        return;
    };
    history.push(turn(called.as_ref()));
    // Send two results for the SAME CallId instead of one for each call.
    history.push(Message::tool_results(vec![
        first_call.result(vec![ToolResultContent::Text("one".into())]),
        first_call.result(vec![ToolResultContent::Text("two".into())]),
    ]));

    let _ = answer(&model, asks("", &history)).await;
    // Duplicate results must reject session reuse and start a fresh harness.
    assert_eq!(prompts(&seen).len(), 2);
}

/// Closure-backed test harness that records how many sessions started and
/// runs `run(start_index, mcp_url, mcp_token, prompts, events)` per session.
struct FnHarness<F> {
    starts: Arc<AtomicUsize>,
    dynamic_effort: bool,
    run: Arc<F>,
}

impl<F, Fut> Harness for FnHarness<F>
where
    F: Fn(
            usize,
            String,
            String,
            mpsc::UnboundedReceiver<Prompt>,
            mpsc::UnboundedSender<Event>,
        ) -> Fut
        + Send
        + Sync
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    fn note(&self, _: Option<&std::path::Path>) -> String {
        String::new()
    }
    fn changes_effort(&self) -> bool {
        self.dynamic_effort
    }
    fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
        let run = self.starts.fetch_add(1, Ordering::SeqCst);
        let (prompts, prompted) = mpsc::unbounded_channel::<Prompt>();
        let (events, reported) = mpsc::unbounded_channel();
        let (entry, calls) = launch.mcp.open(Arc::clone(launch.tools))?;
        tokio::spawn((self.run)(
            run,
            entry.url().to_owned(),
            entry.token().to_owned(),
            prompted,
            events,
        ));
        Ok(Running {
            prompts,
            steers: None,
            stops: mpsc::unbounded_channel().0,
            events: reported,
            tools: ToolChannel::mcp(entry, calls, true),
            _alive: Box::new(()),
        })
    }
}

fn fn_model<F, Fut>(
    vendor: Vendor,
    dynamic_effort: bool,
    run: F,
) -> (Arc<Bridge>, Model, Arc<AtomicUsize>)
where
    F: Fn(
            usize,
            String,
            String,
            mpsc::UnboundedReceiver<Prompt>,
            mpsc::UnboundedSender<Event>,
        ) -> Fut
        + Send
        + Sync
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let starts = Arc::new(AtomicUsize::new(0));
    let scratch =
        std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()));
    let bridge = Arc::new(Bridge::new(
        tokio::runtime::Handle::current(),
        Processes::default(),
        2,
        None,
        scratch.join("scratch"),
        scratch.join("kept"),
    ));
    let model = Model {
        bridge: bridge.clone(),
        harness: Arc::new(FnHarness {
            starts: starts.clone(),
            dynamic_effort,
            run: Arc::new(run),
        }),
        program: "test".into(),
        vendor,
        model: "model-1".to_owned(),
        context_limit: Some(200_000),
    };
    (bridge, model, starts)
}

#[tokio::test(flavor = "multi_thread")]
async fn counting_tool_call_without_usage_settles_on_watchdog() {
    let (_, model, _) = fn_model(
        Vendor::ClaudeCode,
        false,
        |_, url, token, mut prompted, events| async move {
            if prompted.recv().await.is_some() {
                // Emit Began and invoke a tool, but never send Event::Usage.
                let _ = events.send(Event::Began);
                let call = request(
                    1,
                    "tools/call",
                    json!({ "name": "read", "arguments": { "path": "a.txt" } }),
                );
                let _ = post(&url, &token, &call).await;
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
        },
    );
    let reply = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        answer(&model, asks("", &[Message::user("go")])),
    )
    .await;
    assert!(
        reply.is_ok(),
        "counting watchdog must settle instead of hanging"
    );
    assert_eq!(said(reply.ok().flatten().as_ref()).1.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_crashed_session_is_pruned_and_restarts_cleanly() {
    let (_, model, starts) = fn_model(
        Vendor::ClaudeCode,
        false,
        |run, _, _, mut prompted, events| async move {
            if prompted.recv().await.is_some() {
                let _ = events.send(Event::Text(format!("reply-{run}")));
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
            if run == 0 {
                return;
            }
            while prompted.recv().await.is_some() {
                let _ = events.send(Event::Text(format!("reply-{run}-next")));
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
        },
    );
    let h1 = vec![Message::user("first")];
    assert_eq!(
        said(answer(&model, asks("", &h1)).await.as_ref()).0,
        "reply-0"
    );
    tokio::task::yield_now().await;

    let h2 = vec![
        Message::user("first"),
        Message::assistant("reply-0"),
        Message::user("second"),
    ];
    assert_eq!(
        said(answer(&model, asks("", &h2)).await.as_ref()).0,
        "reply-1"
    );
    assert_eq!(starts.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_prompt_failing_before_output_recovers_on_fresh_session() {
    let prompts_seen = Arc::new(Mutex::new(Vec::new()));
    let captured_in = prompts_seen.clone();
    let (bridge, model, starts) = fn_model(
        Vendor::Antigravity,
        false,
        move |run, _, _, mut prompted, events| {
            let prompts_seen = captured_in.clone();
            async move {
                let mut turn = 0;
                while let Some(prompt) = prompted.recv().await {
                    let text: String = prompt
                        .parts
                        .into_iter()
                        .filter_map(|p| match p {
                            Part::Text(t) => Some(t),
                            Part::Image { .. } => None,
                        })
                        .collect();
                    prompts_seen
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(text);
                    turn += 1;
                    if run == 0 && turn == 2 {
                        let _ =
                            events.send(Event::Done(Err(failure("corrupted thinking signature"))));
                        return;
                    }
                    let _ = events.send(Event::Text(format!("run-{run}-turn-{turn}")));
                    let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                }
            }
        },
    );
    let h1 = vec![Message::user("first")];
    assert_eq!(
        said(answer(&model, asks("", &h1)).await.as_ref()).0,
        "run-0-turn-1"
    );

    let h2 = vec![
        Message::user("first"),
        Message::assistant("run-0-turn-1"),
        Message::user("second"),
    ];
    assert_eq!(
        said(answer(&model, asks("", &h2)).await.as_ref()).0,
        "run-1-turn-1"
    );
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    let captured = prompts_seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(captured.len(), 3);
    let replayed = captured.get(2).map(String::as_str).unwrap_or_default();
    assert!(replayed.contains("first") && replayed.contains("second"));
    let note = bridge
        .snapshot()
        .vendors
        .get(&Vendor::Antigravity)
        .and_then(|stats| stats.last_note.clone())
        .unwrap_or_default();
    assert!(
        note.contains("corrupted thinking signature"),
        "expected recovery note, got {note:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_prompt_does_not_retry_after_partial_output_or_tool_call() {
    #[derive(Clone, Copy)]
    enum BeforeErr {
        Text,
        Reasoning,
        ToolCall,
    }
    for mode in [BeforeErr::Text, BeforeErr::Reasoning, BeforeErr::ToolCall] {
        let (_, model, starts) = fn_model(
            Vendor::Antigravity,
            false,
            move |run, url, token, mut prompted, events| async move {
                let mut turn = 0;
                while prompted.recv().await.is_some() {
                    turn += 1;
                    if run == 0 && turn == 2 {
                        match mode {
                            BeforeErr::Text => {
                                let _ = events.send(Event::Text("partial".to_owned()));
                            }
                            BeforeErr::Reasoning => {
                                let _ = events.send(Event::Reasoning("thinking".to_owned()));
                            }
                            BeforeErr::ToolCall => {
                                let _ = events.send(Event::Began);
                                let req = request(
                                    1,
                                    "tools/call",
                                    json!({ "name": "read", "arguments": { "path": "a" } }),
                                );
                                tokio::spawn(async move {
                                    let _ = post(&url, &token, &req).await;
                                });
                                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                            }
                        }
                        let _ = events.send(Event::Done(Err(failure("mid-turn boom"))));
                        return;
                    }
                    let _ = events.send(Event::Text(format!("ok-{run}-{turn}")));
                    let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                }
            },
        );
        let h1 = vec![Message::user("first")];
        assert_eq!(
            said(answer(&model, asks("", &h1)).await.as_ref()).0,
            "ok-0-1"
        );

        let h2 = vec![
            Message::user("first"),
            Message::assistant("ok-0-1"),
            Message::user("second"),
        ];
        assert!(
            reply(&model, asks("", &h2))
                .await
                .into_outcome()
                .await
                .is_err(),
            "partial-output failure must surface error"
        );
        assert_eq!(
            starts.load(Ordering::SeqCst),
            1,
            "must not restart session after emitting output or tool call"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_prompt_retries_at_most_once_and_skips_non_recoverable_errors() {
    use crate::claude::result_failure;
    for (error, expected_starts) in [
        (Event::Done(Err(failure("corrupted thinking signature"))), 2),
        (Event::Done(Err(failure("reset").with_retryable(true))), 2),
        (Event::Done(Err(refusal())), 1),
        // A turn the harness says was stopped, though Rig stopped none.
        (Event::Stopped, 1),
        // An overload, a rate limit and a spent quota meet a new session the
        // same way: the kernel's retry owns them.
        (
            Event::Done(Err(result_failure("API Error: 529 Overloaded".to_owned()))),
            1,
        ),
        (
            Event::Done(Err(result_failure("API Error: 429 Slow down".to_owned()))),
            1,
        ),
        (
            Event::Done(Err(result_failure(
                "You've hit your weekly limit.".to_owned(),
            ))),
            1,
        ),
        // An upstream timeout the provider answered is the kernel's to retry.
        (
            Event::Done(Err(failure("late")
                .with_http_status(504)
                .with_retryable(true))),
            1,
        ),
        (
            Event::Done(Err(result_failure("API Error: 401 Invalid key".to_owned()))),
            1,
        ),
    ] {
        let (_, model, starts) = fn_model(
            Vendor::Antigravity,
            false,
            move |run, _, _, mut prompted, events| {
                let error = error.clone();
                async move {
                    let mut turn = 0;
                    while prompted.recv().await.is_some() {
                        turn += 1;
                        if run == 0 && turn == 1 {
                            let _ = events.send(Event::Text("ok-0".to_owned()));
                            let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                        } else {
                            let _ = events.send(error);
                            return;
                        }
                    }
                }
            },
        );
        let h1 = vec![Message::user("first")];
        assert_eq!(said(answer(&model, asks("", &h1)).await.as_ref()).0, "ok-0");

        let h2 = vec![
            Message::user("first"),
            Message::assistant("ok-0"),
            Message::user("second"),
        ];
        assert!(
            reply(&model, asks("", &h2))
                .await
                .into_outcome()
                .await
                .is_err()
        );
        assert_eq!(starts.load(Ordering::SeqCst), expected_starts);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_session_reuses_harness_across_effort_changes_only_when_supported() {
    for (dynamic, expected_starts, expected_warm) in [(true, 1, 1), (false, 3, 2)] {
        let efforts = Arc::new(Mutex::new(Vec::new()));
        let recorded = efforts.clone();
        let (bridge, model, starts) = fn_model(
            Vendor::Codex,
            dynamic,
            move |_, _, _, mut prompted, events| {
                let efforts = recorded.clone();
                async move {
                    while let Some(prompt) = prompted.recv().await {
                        efforts
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(prompt.effort);
                        let label = prompt.effort.map_or("default", |e| e.as_str());
                        let _ = events.send(Event::Text(format!("ok-{label}")));
                        let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
                    }
                }
            },
        );

        let ask_effort = |history: &[Message], effort: Option<Effort>| {
            let mut req = asks("", history);
            req.options.reasoning = effort.map(Reasoning::Effort);
            req
        };

        let mut h = vec![Message::user("t1")];
        assert_eq!(
            said(answer(&model, ask_effort(&h, None)).await.as_ref()).0,
            "ok-default"
        );
        h.extend([Message::assistant("ok-default"), Message::user("t2")]);
        assert_eq!(
            said(
                answer(&model, ask_effort(&h, Some(Effort::Low)))
                    .await
                    .as_ref()
            )
            .0,
            "ok-low"
        );
        h.extend([Message::assistant("ok-low"), Message::user("t3")]);
        assert_eq!(
            said(
                answer(&model, ask_effort(&h, Some(Effort::High)))
                    .await
                    .as_ref()
            )
            .0,
            "ok-high"
        );

        assert_eq!(starts.load(Ordering::SeqCst), expected_starts);
        assert_eq!(
            *efforts.lock().unwrap_or_else(PoisonError::into_inner),
            vec![None, Some(Effort::Low), Some(Effort::High)]
        );
        let snap = bridge.snapshot();
        assert_eq!(snap.warm.len(), expected_warm);
        assert_eq!(snap.warm.last().and_then(|w| w.effort), Some(Effort::High));
    }
}

#[tokio::test]
async fn changing_models_retains_spend_but_not_the_previous_context() {
    let (model, _, _) = model(1);
    let bridge = model.bridge;
    let usage = Usage::new().input_tokens(100).total_tokens(110);
    bridge.record_usage(model.vendor, "first", &usage, Some(1000));
    bridge.record_usage(model.vendor, "second", &Usage::new(), None);
    let snap = bridge.snapshot();
    let stats = snap.vendors.get(&model.vendor);
    assert!(stats.is_some_and(|s| s.input_tokens == 100
        && s.last_context_tokens.is_none()
        && s.last_context_limit.is_none()));
}

#[test]
fn cache_health_warns_once_after_two_consecutive_warm_zero_cache_prompts() {
    let usage = |input: u64, cached: Option<u64>| {
        let mut u = Usage::new();
        u.input_tokens = Some(input);
        u.cached_input_tokens = cached;
        u
    };
    let h = CacheHealth::Healthy;
    // Prompt 1 (cold) never transitions.
    assert_eq!(
        h.observe(1, &usage(4096, Some(0))),
        (CacheHealth::Healthy, None)
    );
    // Below threshold stays healthy.
    assert_eq!(
        h.observe(2, &usage(100, Some(0))),
        (CacheHealth::Healthy, None)
    );
    // First warm zero-cache prompt records prompt 2; repeated step on prompt 2 does not double-count.
    let (h, note) = h.observe(2, &usage(4096, Some(0)));
    assert_eq!((h, note), (CacheHealth::ZeroOnce(2), None));
    assert_eq!(
        h.observe(2, &usage(4096, Some(0))),
        (CacheHealth::ZeroOnce(2), None)
    );
    // A cache hit resets back to Healthy.
    let (h, note) = h.observe(3, &usage(4096, Some(500)));
    assert_eq!((h, note), (CacheHealth::Healthy, None));
    // Two consecutive warm zero-cache prompts emit one warning, then stay Warned.
    let (h, note) = h.observe(4, &usage(4096, Some(0)));
    assert_eq!((h, note), (CacheHealth::ZeroOnce(4), None));
    let (h, note) = h.observe(5, &usage(4096, Some(0)));
    assert_eq!(h, CacheHealth::Warned);
    assert!(note.is_some());
    assert_eq!(
        h.observe(6, &usage(4096, Some(0))),
        (CacheHealth::Warned, None)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_session_survives_request_level_screenshot_elision() {
    let seen_results = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen_results.clone();
    let (_, model, starts) = fn_model(
        Vendor::Antigravity,
        false,
        move |_, url, token, mut prompted, events| {
            let seen_results = recorded.clone();
            async move {
                if prompted.recv().await.is_none() {
                    return;
                }
                for step in 1..=4 {
                    let _ = events.send(Event::Began);
                    let req = request(
                        step,
                        "tools/call",
                        json!({ "name": "screen", "arguments": { "action": "screenshot" } }),
                    );
                    let (_, response) = post(&url, &token, &req).await.unwrap_or_default();
                    let summary = response
                        .pointer("/result/content")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|block| block.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join(";");
                    seen_results
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(summary);
                }
                let _ = events.send(Event::Text("done".to_owned()));
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
        },
    );

    let Ok(screen_name) = ToolName::new("screen") else {
        return;
    };
    let screen_tool = ToolDefinition::new(
        screen_name,
        "Capture screenshot",
        json!({"type": "object", "properties": {}}),
    );
    let screen_req = |history: &[Message]| {
        CompletionRequest::new(Message::system(""))
            .messages(history.iter().cloned())
            .tools([screen_tool.clone()])
    };
    let screenshot_result = |response: Option<&Arc<CompletionResponse>>, idx: usize| {
        let calls = response.into_iter().flat_map(|r| &r.choice);
        let results = calls
            .filter_map(|content| match content {
                AssistantContent::ToolCall(call) => Some(call.result(vec![
                    ToolResultContent::text(format!("shot-{idx}")),
                    ToolResultContent::image_base64(
                        format!("PNG_DATA_{idx}"),
                        Some(ImageMediaType::PNG),
                        None,
                    ),
                ])),
                _ => None,
            })
            .collect();
        Message::tool_results(results)
    };

    let mut history = vec![Message::user("take 4 screenshots")];
    let mut shot_indices = Vec::new();
    for step in 1..=4 {
        let response = answer(&model, screen_req(&history)).await;
        assert_eq!(
            said(response.as_ref()).1.len(),
            1,
            "step {step} calls screen"
        );
        history.push(turn(response.as_ref()));
        shot_indices.push(history.len());
        history.push(screenshot_result(response.as_ref(), step));

        // On the 4th screenshot (exceeding keep_screenshots = 3), elide the oldest
        // screenshot in the request history, mirroring `elide_old_screenshots`.
        if step == 4
            && let Some(&first_idx) = shot_indices.first()
            && let Some(Message::User { content }) = history.get_mut(first_idx)
            && let Some(UserContent::ToolResult(tr)) = content.first_mut()
            && let Some(part) = tr.content.get_mut(1)
        {
            *part = ToolResultContent::text(ELIDED_SCREENSHOT_MARKER);
        }
    }

    let final_reply = answer(&model, screen_req(&history)).await;
    assert_eq!(said(final_reply.as_ref()).0, "done");
    assert_eq!(
        starts.load(Ordering::SeqCst),
        1,
        "warm bridge session must not fall back to cold replay after screenshot elision"
    );
    assert_eq!(
        *seen_results.lock().unwrap_or_else(PoisonError::into_inner),
        vec![
            "shot-1".to_owned(),
            "shot-2".to_owned(),
            "shot-3".to_owned(),
            "shot-4".to_owned(),
        ]
    );
}

#[test]
fn history_matches_tolerates_only_screenshot_elision_markers() {
    let Ok(screen) = ToolName::new("screen") else {
        return;
    };
    let tool_msg = |call_id: &str, tool: &ToolName, is_error: bool, part: ToolResultContent| {
        Arc::new(Message::User {
            content: vec![UserContent::ToolResult(
                rig_harness::rig_core::message::ToolResult {
                    call: rig_harness::rig_core::message::CallId::from_wire(call_id),
                    name: tool.clone(),
                    content: vec![ToolResultContent::text("shot"), part],
                    is_error,
                },
            )],
        })
    };
    let img = |bytes: &str| {
        ToolResultContent::image_base64(bytes.to_owned(), Some(ImageMediaType::PNG), None)
    };
    let marker = || ToolResultContent::text(ELIDED_SCREENSHOT_MARKER);

    let orig = tool_msg("c1", &screen, false, img("AAAA"));
    let elided = tool_msg("c1", &screen, false, marker());

    assert!(history_matches(
        std::slice::from_ref(&orig),
        std::slice::from_ref(&orig)
    ));
    assert!(history_matches(
        std::slice::from_ref(&orig),
        std::slice::from_ref(&elided)
    ));
    assert!(history_matches(
        std::slice::from_ref(&elided),
        std::slice::from_ref(&orig)
    ));

    // Distinct images, arbitrary text, metadata mismatches, or direct user images still mismatch.
    let other_img = tool_msg("c1", &screen, false, img("AAAB"));
    let other_text = tool_msg("c1", &screen, false, ToolResultContent::text("other"));
    let other_call = tool_msg("c2", &screen, false, marker());
    let errored = tool_msg("c1", &screen, true, marker());
    assert!(!history_matches(std::slice::from_ref(&orig), &[other_img]));
    assert!(!history_matches(std::slice::from_ref(&orig), &[other_text]));
    assert!(!history_matches(std::slice::from_ref(&orig), &[other_call]));
    assert!(!history_matches(std::slice::from_ref(&orig), &[errored]));

    let direct_img = Arc::new(Message::User {
        content: vec![UserContent::Image(Image {
            data: DocumentSourceKind::Base64("AAAA".to_owned()),
            media_type: Some(ImageMediaType::PNG),
            ..Image::default()
        })],
    });
    let direct_text = Arc::new(Message::user(ELIDED_SCREENSHOT_MARKER));
    assert!(!history_matches(&[direct_img], &[direct_text]));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_counts_inline_image_bytes_in_opening_prompt_bytes_cap() {
    let (base, seen, _) = on(
        Scripted {
            opening_prompt_bytes: Some(512),
            ..Scripted::default()
        },
        4,
    );
    let model = Model {
        vendor: Vendor::Antigravity,
        model: "gemini-4-neon-high".to_owned(),
        context_limit: Some(1_000_000),
        ..base
    };

    assert_eq!(
        opening_bytes(&[Part::Image {
            media_type: "image/png".to_owned(),
            data: "AAAA".to_owned(),
        }]),
        super::IMAGE_BLOCK_FRAMING_BYTES + "image/png".len() + 4
    );

    let big_image = [Message::User {
        content: vec![
            UserContent::text("look"),
            UserContent::Image(Image {
                data: DocumentSourceKind::Base64("A".repeat(600)),
                media_type: Some(ImageMediaType::PNG),
                ..Image::default()
            }),
        ],
    }];
    let outcome = reply(&model, asks("", &big_image))
        .await
        .into_outcome()
        .await;
    let report = outcome.err();
    assert!(
        report
            .as_ref()
            .is_some_and(|report| report.is_context_overflow()
                && report.failure_class() == FailureClass::ContextOverflow
                && !report.is_retryable()),
        "{report:?}"
    );
    assert!(prompts(&seen).is_empty(), "no harness started over cap");

    let small_image = [Message::User {
        content: vec![
            UserContent::text("look"),
            UserContent::Image(Image {
                data: DocumentSourceKind::Base64("AAAA".to_owned()),
                media_type: Some(ImageMediaType::PNG),
                ..Image::default()
            }),
        ],
    }];
    assert!(answer(&model, asks("", &small_image)).await.is_some());
    assert_eq!(prompts(&seen).len(), 1);
}

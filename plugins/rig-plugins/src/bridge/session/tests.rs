use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use rig_harness::prelude::Processes;
use rig_harness::rig_core::completion::{
    AssistantContent, CompletionRequest, CompletionResponse, Effort, FinishReason, Message,
    Reasoning, ToolDefinition, Usage,
};
use rig_harness::rig_core::effect::{Answered, EffectId, EffectKind};
use rig_harness::rig_core::error::FailureClass;
use rig_harness::rig_core::message::{
    AssistantMessage, CallId, DocumentSourceKind, Image, ImageMediaType, ToolCall, ToolFunction,
    ToolName, ToolResultContent, UserContent,
};
use rig_harness::rig_core::serve::{Dispatch, Projection, Reply, RequestFit, Serve};
use rig_harness::rig_core::streaming::Relayed;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

use super::{
    Bridge, BridgeSignal, CacheHealth, Model, STOPPED, SettleState, TurnUsage, digested, opening,
    replay_budget,
};
use crate::bridge::harness::{
    Event, Harness, Launch, Part, Prompt, Running, Steer, ToolChannel, Vendor, failure, refusal,
};
use crate::bridge::mcp::tests::{post, request};
use crate::bridge::test_support::{TempDir, lock_or_recover, need_ok};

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
    ended: Arc<AtomicUsize>,
    listens: bool,
    listening: Arc<Notify>,
    listed_done: Arc<Notify>,
    fixed_tools: bool,
    steers: Option<bool>,
    saves: bool,
    forgets: bool,
    opening_prompt_bytes: Option<usize>,
}

impl Scripted {
    fn saving(forgets: bool, fixed_tools: bool) -> Self {
        Self {
            saves: true,
            forgets,
            fixed_tools,
            ..Self::default()
        }
    }

    fn steers(takes: bool) -> Self {
        Self {
            steers: Some(takes),
            ..Self::default()
        }
    }

    fn listening(fixed_tools: bool) -> Self {
        Self {
            listens: true,
            fixed_tools,
            ..Self::default()
        }
    }

    fn byte_cap(bytes: usize) -> Self {
        Self {
            opening_prompt_bytes: Some(bytes),
            ..Self::default()
        }
    }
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
        if read == 0 {
            return;
        }
        let told = chunk
            .get(..read)
            .map(String::from_utf8_lossy)
            .unwrap_or_default();
        if !signaled && told.contains("200") {
            signaled = true;
            ready.notify_one();
        }
        if told.contains("tools/list_changed") {
            let (_, listed) = post(&url, &token, &request(99, "tools/list", json!({})))
                .await
                .unwrap_or_default();
            let names = listed
                .pointer("/result/tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|tool| tool.get("name")?.as_str().map(str::to_owned))
                .collect();
            lock_or_recover(&seen).listed.push(names);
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

fn read_call(id: u64, path: &str) -> Value {
    request(
        id,
        "tools/call",
        json!({ "name": "read", "arguments": { "path": path } }),
    )
}

fn prompt_texts(prompt: &Prompt, sep: &str) -> String {
    prompt
        .parts
        .iter()
        .filter_map(|part| match part {
            Part::Text { text } => Some(text.as_str()),
            Part::Image { .. } => None,
        })
        .collect::<Vec<_>>()
        .join(sep)
}

fn send_reply(events: &mpsc::UnboundedSender<Event>, text: impl Into<String>) {
    let _ = events.send(Event::Text(text.into()));
    let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
}

impl Harness for Scripted {
    fn note(&self, _: Option<&Path>) -> String {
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
            let mut seen = lock_or_recover(&seen);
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
                let text = prompt
                    .parts
                    .iter()
                    .map(|part| match part {
                        Part::Text { text } => text.as_str(),
                        Part::Image { .. } => "[image]",
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if let Some((_, prompts)) = lock_or_recover(&seen).started.get_mut(index) {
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
                    continue;
                }
                let _ = events.send(Event::Began);
                let _ = events.send(Event::Reasoning("thinking".to_owned()));
                if asked.contains("wait") || asked.contains("crash") {
                    let _ = events.send(Event::Text("Waiting.".to_owned()));
                    let _ = stopped.recv().await;
                    let _ = events.send(if asked.contains("crash") {
                        Event::Done(Err(failure("it crashed")))
                    } else {
                        Event::Stopped
                    });
                    continue;
                }
                if paths.is_empty() {
                    let _ = events.send(Event::Text(format!("echo: {asked}")));
                } else {
                    let _ = events.send(Event::Text("Reading.".to_owned()));
                    let calls = paths.iter().enumerate().map(|(id, path)| {
                        let call = read_call(id as u64, path);
                        let (url, token) = (url.clone(), token.clone());
                        async move { post(&url, &token, &call).await }
                    });
                    // As Claude Code does, the tools are called before the
                    // inference that asked for them is counted.
                    let counted = events.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        let _ = counted.send(Event::Usage(Usage::new().input_tokens(7)));
                    });
                    let results = futures::future::join_all(calls).await;
                    let _ = events.send(Event::Began);
                    let said: Vec<String> = results
                        .into_iter()
                        .map(|result| {
                            let (_, response) = result.unwrap_or_default();
                            let error = response.pointer("/result/isError") == Some(&json!(true));
                            let text: String = response
                                .pointer("/result/content")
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
                let nothing = asked.contains("nothing");
                let usage = Usage::new()
                    .input_tokens(if nothing { 0 } else { 10 })
                    .output_tokens(if nothing { 0 } else { 2 });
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
                        (true, [Part::Text { text }]) => {
                            lock_or_recover(&seen).steered.push(text.clone());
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

fn new_bridge(root: &Path, limit: usize) -> Arc<Bridge> {
    Arc::new(Bridge::new(
        tokio::runtime::Handle::current(),
        Processes::default(),
        limit,
        None,
        root.join("scratch"),
        root.join("kept"),
    ))
}

fn scratch_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rig-bridge-test-{}", uuid::Uuid::new_v4().simple()))
}

fn model(limit: usize) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    on(Scripted::default(), limit)
}

fn on(harness: Scripted, limit: usize) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    at(&scratch_path(), harness, limit)
}

fn at(root: &Path, harness: Scripted, limit: usize) -> (Model, Arc<Mutex<Seen>>, Arc<AtomicUsize>) {
    let (seen, ended) = (harness.seen.clone(), harness.ended.clone());
    let model = Model {
        bridge: new_bridge(root, limit),
        harness: Arc::new(harness),
        program: "scripted".into(),
        vendor: Vendor::ClaudeCode,
        model: "model-1".to_owned(),
        context_limit: Some(200_000),
    };
    (model, seen, ended)
}

fn tool_def(name: &str, desc: &str) -> Option<ToolDefinition> {
    ToolName::new(name)
        .ok()
        .map(|name| ToolDefinition::new(name, desc, json!({ "type": "object" })))
}

fn asks(system: &str, history: &[Message]) -> CompletionRequest {
    CompletionRequest::new(Message::system(system))
        .messages(history.iter().cloned())
        .tools(tool_def("read", "Reads a file."))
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

async fn answer(model: &Model, request: CompletionRequest) -> Option<Arc<CompletionResponse>> {
    match reply(model, request).await.into_outcome().await {
        Ok(Answered::Completion(response)) => Some(response),
        _ => None,
    }
}

fn ask1(text: &str) -> CompletionRequest {
    asks("", &[Message::user(text)])
}

async fn say(model: &Model, system: &str, history: &[Message]) -> String {
    said(answer(model, asks(system, history)).await.as_ref()).0
}

async fn say1(model: &Model, text: &str) -> String {
    say(model, "", &[Message::user(text)]).await
}

async fn wait_until(mut ready: impl FnMut() -> bool) {
    for _ in 0..300 {
        if ready() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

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

fn turn(response: Option<&Arc<CompletionResponse>>) -> Message {
    Message::Assistant(AssistantMessage::new(
        response.map(|r| r.choice.clone()).unwrap_or_default(),
    ))
}

fn results(response: Option<&Arc<CompletionResponse>>, result: impl Fn(&str) -> String) -> Message {
    let results = response
        .into_iter()
        .flat_map(|response| &response.choice)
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
    lock_or_recover(seen)
        .started
        .iter()
        .map(|(_, prompts)| prompts.clone())
        .collect()
}

fn resumed(seen: &Arc<Mutex<Seen>>) -> Vec<String> {
    lock_or_recover(seen).resumed.clone()
}

fn two_turn(first_reply: &str) -> Vec<Message> {
    vec![
        Message::user("first"),
        Message::assistant(first_reply),
        Message::user("second"),
    ]
}

async fn assert_overflow_refused(model: &Model, history: &[Message], seen: &Arc<Mutex<Seen>>) {
    let report = reply(model, asks("", history))
        .await
        .into_outcome()
        .await
        .err();
    assert!(
        report.as_ref().is_some_and(|report| {
            report.is_context_overflow()
                && report.failure_class() == FailureClass::ContextOverflow
                && !report.is_retryable()
        }),
        "{report:?}"
    );
    assert!(prompts(seen).is_empty(), "no harness started");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_call_is_rig_s_to_run_and_its_result_continues_the_same_harness_turn() {
    let (model, seen, ended) = model(4);
    let mut history = vec![Message::user("call read a.txt")];

    let called = answer(&model, asks("Be brief.", &history)).await;
    history.extend([
        turn(called.as_ref()),
        results(called.as_ref(), |_| "alpha".to_owned()),
    ]);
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
    assert_eq!(called.map(|r| r.usage.input_tokens), Some(Some(7)));
    assert_eq!(finished.map(|r| r.usage.input_tokens), Some(Some(10)));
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
    history.extend([turn(first.as_ref()), Message::user("two")]);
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
    history.extend([turn(first.as_ref()), Message::user("two")]);

    let _ = answer(&model, asks("Be thorough.", &history)).await;
    let untooled =
        CompletionRequest::new(Message::system("Be brief.")).messages(history.iter().cloned());
    let _ = answer(&model, untooled).await;

    let systems: Vec<String> = lock_or_recover(&seen)
        .started
        .iter()
        .map(|(system, _)| system.clone())
        .collect();
    assert_eq!(
        systems,
        [
            "Be brief.\n\nTools are `x__read`.",
            "Be thorough.\n\nTools are `x__read`.",
            "Be brief.\n\nTools are `x__read`.",
        ],
    );
}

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

async fn steered(harness: Scripted) -> (String, Vec<String>, Vec<String>) {
    let (model, seen, ended) = on(harness, 4);
    let mut history = vec![Message::user("call read a.txt")];
    let called = answer(&model, asks("Be brief.", &history)).await;
    history.extend([
        turn(called.as_ref()),
        results_and(called.as_ref(), "alpha", "and b.txt too"),
    ]);
    let finished = answer(&model, asks("Be brief.", &history)).await;

    assert_eq!(ended.load(Ordering::SeqCst), 0);
    let prompted = prompts(&seen).into_iter().flatten().collect();
    let taken = std::mem::take(&mut lock_or_recover(&seen).steered);
    (said(finished.as_ref()).0, prompted, taken)
}

#[tokio::test(flavor = "multi_thread")]
async fn what_the_user_says_while_a_tool_runs_is_a_message_for_the_running_turn() {
    let (said, prompted, taken) = steered(Scripted::steers(true)).await;

    assert_eq!(said, "read said: alpha");
    assert_eq!(taken, ["and b.txt too"]);
    assert_eq!(prompted, ["call read a.txt"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_that_takes_no_message_is_prompted_with_it_when_its_turn_ends() {
    for harness in [Scripted::default(), Scripted::steers(false)] {
        let (said, prompted, taken) = steered(harness).await;

        assert_eq!(said, "read said: alpha\n\necho: and b.txt too");
        assert_eq!(taken, Vec::<String>::new());
        assert_eq!(prompted, ["call read a.txt", "and b.txt too"]);
    }
}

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

    stopped_at(&model, ask1("wait a"), "Waiting.").await;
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

    stopped_at(&model, ask1("wait a"), "Waiting.").await;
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

    stopped_at(&model, ask1("crash"), "Waiting.").await;
    wait_until(|| ended.load(Ordering::SeqCst) == 1).await;

    assert_eq!(ended.load(Ordering::SeqCst), 1);
}

#[test]
fn the_digest_of_a_message_tells_images_apart() {
    let with = |bytes: &str| {
        let image = Image {
            data: DocumentSourceKind::Base64(bytes.to_owned()),
            ..Image::default()
        };
        digested(&Message::User {
            content: vec![UserContent::text("look"), UserContent::Image(image)],
        })
    };

    assert_eq!(with("AAAA"), with("AAAA"));
    assert_ne!(with("AAAA"), with("AAAB"));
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
    let ask_read = Message::user("call read a.txt");

    stopped_at(
        &model,
        asks("", std::slice::from_ref(&ask_read)),
        "ToolCall",
    )
    .await;
    let next = [ask_read, Message::user(STOPPED), Message::user("more")];
    let went_on = answer(&model, asks("", &next)).await;

    assert_eq!(said(went_on.as_ref()).0, format!("echo: {STOPPED}\nmore"));
    assert_eq!(prompts(&seen).len(), 1);
    assert_eq!(ended.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_bridge_goes_on_from_the_session_a_harness_saved() {
    let root = TempDir::new("rig-bridge-test");
    let mut history = vec![Message::user("one")];
    {
        let (model, ..) = at(root.path(), Scripted::saving(false, false), 4);
        let first = answer(&model, asks("", &history)).await;
        history.extend([turn(first.as_ref()), Message::user("two")]);
    }

    let (model, seen, _) = at(root.path(), Scripted::saving(false, false), 4);
    let second = answer(&model, asks("", &history)).await;
    assert_eq!(said(second.as_ref()).0, "echo: two");
    assert_eq!(prompts(&seen), vec![vec!["two".to_owned()]]);
    assert_eq!(resumed(&seen), ["saved-0"]);

    // While the harness answers, nothing can go on from what it saved.
    history.extend([turn(second.as_ref()), Message::user("call read a.txt")]);
    let called = answer(&model, asks("", &history)).await;
    history.extend([
        turn(called.as_ref()),
        results(called.as_ref(), |_| "alpha".to_owned()),
    ]);
    drop(model);
    let (model, seen, _) = at(root.path(), Scripted::saving(false, false), 4);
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
    let (model, seen, _) = at(root.path(), Scripted::saving(false, false), 4);
    let _ = answer(&model, asks("", &other)).await;
    assert_eq!(resumed(&seen), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_bridge_goes_on_from_a_turn_that_was_stopped_and_writes_out_what_it_cannot() {
    let root = TempDir::new("rig-bridge-test");
    let mut history = vec![Message::user("wait a")];
    {
        let (model, ..) = at(root.path(), Scripted::saving(false, false), 4);
        stopped_at(&model, asks("", &history), "Waiting.").await;
        wait_until(|| model.bridge.snapshot().warm.len() == 1).await;
    }
    history.extend([
        Message::assistant("Wai"),
        Message::user(STOPPED),
        Message::user("one"),
    ]);

    let (model, seen, _) = at(root.path(), Scripted::saving(false, false), 4);
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, format!("echo: {STOPPED}\none"));
    assert_eq!(prompts(&seen), vec![vec![format!("{STOPPED}\none")]]);
    history.extend([turn(first.as_ref()), Message::user("two")]);
    drop(model);

    // A harness that no longer has what it saved: the conversation is
    // written out for a new one, and answered all the same.
    let (model, seen, _) = at(root.path(), Scripted::saving(true, false), 4);
    let second = answer(&model, asks("", &history)).await;
    assert_eq!(said(second.as_ref()).0, "echo: \n\ntwo");
    let opened = prompts(&seen);
    assert_eq!(opened.len(), 2, "{opened:?}");
    assert_eq!(opened.first(), Some(&vec!["two".to_owned()]));
    assert!(opened.concat().concat().contains("<conversation>"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_saved_session_that_keeps_its_tools_is_gone_on_from_only_under_them() {
    let root = TempDir::new("rig-bridge-test");
    for (fixed_tools, goes_on) in [(false, 1), (true, 0)] {
        let dir = root.path().join(if fixed_tools { "fixed" } else { "free" });
        let mut history = vec![Message::user("one")];
        {
            let (model, ..) = at(&dir, Scripted::saving(false, fixed_tools), 4);
            let first = answer(&model, asks("", &history)).await;
            history.extend([turn(first.as_ref()), Message::user("two")]);
        }

        let (model, seen, _) = at(&dir, Scripted::saving(false, fixed_tools), 4);
        let bare = CompletionRequest::new(Message::system("")).messages(history.iter().cloned());
        let _ = answer(&model, bare).await;
        assert_eq!(resumed(&seen).len(), goes_on, "fixed tools: {fixed_tools}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn waiting_harnesses_past_the_limit_end_oldest_first() {
    let (model, seen, ended) = model(2);

    for prompt in ["one", "two", "three"] {
        let _ = answer(&model, ask1(prompt)).await;
    }
    let after_three = ended.load(Ordering::SeqCst);
    let again = |prompt: &str| {
        asks(
            "",
            &[
                Message::user(prompt),
                Message::assistant(format!("echo: {prompt}")),
                Message::user("more"),
            ],
        )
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
    let plain = ask1("one");
    let tuned = plain.clone().temperature(0.2).max_tokens(100);
    let left_out = |request: CompletionRequest| -> Vec<String> {
        let kind = EffectKind::Completion {
            request: Arc::new(request),
            stream: true,
        };
        model
            .check(&kind)
            .into_iter()
            .map(|r| r.option.into_owned())
            .collect()
    };

    assert_eq!(left_out(plain), Vec::<String>::new());
    assert_eq!(left_out(tuned), ["temperature", "max_tokens"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_history_with_another_reply_is_another_conversation() {
    let (model, seen, _) = model(4);
    let first = answer(&model, ask1("one")).await;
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

async fn retooled(harness: Scripted) -> (usize, Vec<Vec<String>>) {
    let waits_relist = harness.listens && !harness.fixed_tools;
    let listens = harness.listens;
    let listening = harness.listening.clone();
    let listed_done = harness.listed_done.clone();
    let (model, seen, _) = on(harness, 4);
    let mut history = vec![Message::user("one")];
    let first = answer(&model, asks("", &history)).await;
    history.extend([turn(first.as_ref()), Message::user("two")]);
    if listens {
        let _ = tokio::time::timeout(Duration::from_secs(2), listening.notified()).await;
    }

    let _ = answer(
        &model,
        asks("", &history).tools(tool_def("write", "Writes a file.")),
    )
    .await;
    if waits_relist {
        let _ = tokio::time::timeout(Duration::from_secs(2), listed_done.notified()).await;
    }

    let seen = lock_or_recover(&seen);
    (seen.started.len(), seen.listed.clone())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_told_of_other_tools_lists_them_and_runs_on() {
    let (harnesses, listed) = retooled(Scripted::listening(false)).await;

    assert_eq!(harnesses, 1);
    assert_eq!(listed, [["read".to_owned(), "write".to_owned()]]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_harness_that_cannot_be_told_or_fixes_its_tools_is_replaced() {
    let (unheard, _) = retooled(Scripted::default()).await;
    let (unchanged, listed) = retooled(Scripted::listening(true)).await;

    assert_eq!(unheard, 2);
    assert_eq!((unchanged, listed), (2, Vec::new()));
}

fn huge_tool_history(latest: &str) -> Vec<Message> {
    let huge_output = format!("HEAD {} TAIL", "🚀".repeat(40_000));
    let Ok(shell_name) = ToolName::new("shell") else {
        return Vec::new();
    };
    let call = ToolCall::new(
        CallId::from_wire("call-1"),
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

#[test]
fn cold_replay_keeps_unanswered_images_in_tool_order() {
    let Ok(name) = ToolName::new("screen") else {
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
            Part::Text { .. } => None,
        })
        .collect();
    assert_eq!(images, ["USER", "BBBB", "BBBB", "CCCC", "CCCC"]);
    assert!(
        !parts
            .iter()
            .any(|part| matches!(part, Part::Text { text } if text.trim().is_empty()))
    );
    assert!(
        matches!(parts.first(), Some(Part::Text { text }) if text.contains("## Tool result of `screen`"))
    );
    assert!(matches!(parts.last(), Some(Part::Text { text }) if text == "compare"));
}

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
            Part::Text { text } => Some(text.as_str()),
            Part::Image { .. } => None,
        })
        .collect();
    let joined = texts.join("\n");
    assert!(joined.contains(&"🚀".repeat(40_000)), "{}", joined.len());
    assert!(joined.contains("HEAD") && joined.contains("TAIL"));
    assert!(texts.last() == Some(&"LATEST_USER_CANARY"));
    assert!(!joined.contains("elided") && !joined.contains("omitted"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_goes_whole_within_the_limit_and_is_refused_as_an_overflow_over_it() {
    let history = huge_tool_history("LATEST_USER_CANARY");
    let (model, seen, _) = model(4);
    assert!(answer(&model, asks("", &history)).await.is_some());
    let sent = prompts(&seen).concat().concat();
    assert!(sent.contains(&"🚀".repeat(40_000)), "{}", sent.len());
    assert!(sent.contains("LATEST_USER_CANARY"));

    let (small, seen, _) = self::model(4);
    let model = Model {
        context_limit: Some(5_000),
        ..small
    };
    assert_overflow_refused(&model, &history, &seen).await;
    model.bridge.signal(BridgeSignal::Window {
        vendor: model.vendor,
        model: model.model.clone(),
        limit: 200_000,
    });
    assert!(answer(&model, asks("", &history)).await.is_some());
    assert_eq!(prompts(&seen).len(), 1);
    assert_eq!(replay_budget(None), replay_budget(Some(200_000)));
    assert_eq!(replay_budget(Some(0)), replay_budget(None));
}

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
    outcome.err().is_some_and(|it| it.is_context_overflow()) && prompts(&seen).is_empty()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_counts_its_system_prompt() {
    let history = [Message::user("hello")];
    assert!(!refused_cold("short", &history, 20_000).await);
    assert!(refused_cold(&"s".repeat(100_000), &history, 20_000).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_counts_utf16_units() {
    let history = huge_tool_history("LATEST_USER_CANARY");
    assert!(refused_cold("", &history, 15_000).await);
    assert!(!refused_cold("", &history, 25_000).await);
}

#[tokio::test]
async fn a_historical_image_edit_is_not_an_authorized_elision() {
    let name = need_ok!(ToolName::new("screen"));
    let call = ToolCall::from_wire("shot", ToolFunction::new(name, json!({})));
    let history = |part| {
        vec![
            Message::user("look"),
            Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
                call.clone(),
            )])),
            Message::tool_results(vec![call.result(vec![part])]),
            Message::assistant("seen"),
            Message::user("next"),
        ]
    };
    let image = |data: &str| {
        ToolResultContent::image_base64(data.to_owned(), Some(ImageMediaType::PNG), None)
    };
    let (model, seen, _) = model(4);
    let original = history(image("AAAA"));
    let first = answer(&model, asks("", &original)).await;
    assert!(first.is_some());
    for edit in [
        image("BBBB"),
        ToolResultContent::text("[earlier hidden-desktop screenshot omitted to save context]"),
    ] {
        let mut changed = history(edit);
        changed.extend([turn(first.as_ref()), Message::user("compare")]);
        assert!(answer(&model, asks("", &changed)).await.is_some());
    }
    assert_eq!(prompts(&seen).len(), 3);
}

#[tokio::test]
async fn acp_prompt_limit_counts_the_wire_array_including_images_and_escapes() {
    let text = "\"\n\\界";
    let data = "AAAA".repeat(150);
    let history = [Message::User {
        content: vec![
            UserContent::text(text),
            UserContent::image_base64(data.clone(), Some(ImageMediaType::PNG), None),
        ],
    }];
    let size = json!([
        {"type":"text", "text":text},
        {"type":"image", "mimeType":"image/png", "data":data}
    ])
    .to_string()
    .len();
    for limit in [size - 1, size, size + 1] {
        let (model, seen, _) = on(Scripted::byte_cap(limit), 1);
        let request = asks("", &history);
        let expected = if size > limit {
            RequestFit::Over {
                actual: size as u64,
                limit: limit as u64,
                unit: "bytes",
            }
        } else {
            RequestFit::Fits
        };
        assert_eq!(model.request_fit(&request, Projection::Cold), expected);
        if size > limit {
            assert_overflow_refused(&model, &history, &seen).await;
            // A warm continuation counts only the new prompt. Refusal
            // must leave the original session available for a smaller one.
            let first = answer(&model, ask1("start")).await;
            let mut warm = vec![Message::user("start"), turn(first.as_ref())];
            warm.extend(history.clone());
            let next = asks("", &warm);
            assert_eq!(model.request_fit(&next, Projection::Current), expected);
            assert!(
                reply(&model, next)
                    .await
                    .into_outcome()
                    .await
                    .is_err_and(|e| e.is_context_overflow())
            );
            warm.pop();
            warm.push(Message::user("go"));
            assert!(answer(&model, asks("", &warm)).await.is_some());
            assert_eq!(prompts(&seen), [vec!["start", "go"]]);
        } else {
            assert!(answer(&model, request).await.is_some());
            assert_eq!(prompts(&seen), [vec![format!("{text}\n[image]")]]);
        }
    }
}

#[cfg(all(target_os = "linux", feature = "hidden-desktop-wayland"))]
#[tokio::test(flavor = "multi_thread")]
async fn desktop_retention_does_not_restart_an_open_screen_batch() {
    use crate::bridge::harness::Part;
    use crate::bridge::test_support::need;
    use crate::hidden_desktop_wayland::{HiddenDesktopWaylandPlugin, SCREEN_TOOL};
    use rig_core::serve::ErasedHandler;
    use rig_core::tool::ToolOutput;
    use rig_harness::prelude::*;
    use rig_harness_test_support::{
        Ended, MemoryStore, app_on, connect, deliver, log_ended, run_until,
    };

    let observed = Arc::new(Mutex::new(Vec::new()));
    let captured = observed.clone();
    let (_, model, starts) = fn_model(
        Vendor::Antigravity,
        false,
        move |ctx, mut prompts, events| {
            let captured = captured.clone();
            async move {
                if ctx.run != 0 {
                    let _ = prompts.recv().await;
                    send_reply(&events, "restarted");
                    return;
                }
                let _ = prompts.recv().await;
                let _ = post(&ctx.url, &ctx.token, &read_call(0, "image.png")).await;
                send_reply(&events, "got receipt");
                // This peer takes the user steer as a queued prompt.
                let _ = prompts.recv().await;
                send_reply(&events, "ready");
                let Some(prompt) = prompts.recv().await else {
                    return;
                };
                lock_or_recover(&captured).push(json!(prompt.parts));
                for id in 1..=4 {
                    let req = request(
                        id,
                        "tools/call",
                        json!({"name":SCREEN_TOOL, "arguments":{"action":"screenshot"}}),
                    );
                    let (_, reply) = post(&ctx.url, &ctx.token, &req).await.unwrap_or_default();
                    lock_or_recover(&captured).push(
                        reply
                            .pointer("/result/content")
                            .cloned()
                            .unwrap_or_default(),
                    );
                }
                send_reply(&events, "done");
            }
        },
    );
    #[derive(Resource, Default)]
    struct Pending(Option<Entity>);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, HiddenDesktopWaylandPlugin))
        .init_resource::<Pending>()
        .add_open_tool(
            "read",
            "Read an image",
            ToolOptions::default(),
            |called: On<ToolCalled<Value>>, mut read: ResMut<Pending>| read.0 = Some(called.call),
        )
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_systems(
            AgentPass,
            (|mut tools: Query<(&ToolRequest, &mut Decision), (Added<Admitted>, ToolCalls)>| {
                for (tool, mut decision) in &mut tools {
                    if tool.call.function.name.as_str() != SCREEN_TOOL {
                        continue;
                    }
                    let image = ToolResultContent::image_base64(
                        "SHOT".to_owned(),
                        Some(ImageMediaType::PNG),
                        None,
                    );
                    if let Ok(output) = ToolOutput::content(vec![image]) {
                        decision.decide(Decider::plugin("synthetic"), ToolResult::success(output));
                    }
                }
            })
            .in_set(Stage::Gate),
        );
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .single(world)
        .unwrap_or(Entity::PLACEHOLDER);
    let mock = rig_core::Model::from_stream_turns([rig_harness_test_support::reply("done")]);
    let mut connection = need!(connect(&mock));
    Arc::make_mut(&mut connection.spec).input.image = true;
    let stateless = connection.clone();
    connection.handler.0 =
        ErasedHandler::new(Arc::new(model)).map_stream("identity", |_| |event| vec![event]);
    world.entity_mut(agent).insert(connection);
    world.trigger(Deliver::new(agent, "read", DeliveryMode::Queue));
    run_until(&mut app, &wakes, |w| w.resource::<Pending>().0.is_some());
    deliver(
        &mut app,
        &wakes,
        Deliver::new(agent, "continue", DeliveryMode::Steer),
    );
    let read = need!(app.world().resource::<Pending>().0);
    assert!(app.world().get::<Detached>(read).is_some());
    let image = ToolResultContent::image_base64("DATA".to_owned(), Some(ImageMediaType::PNG), None);
    let output = need_ok!(ToolOutput::content(vec![image]));
    assert!(
        app.world_mut()
            .get_mut::<Decision>(read)
            .is_some_and(|mut decision| {
                decision.decide(Decider::plugin("synthetic"), ToolResult::success(output))
            })
    );
    run_until(&mut app, &wakes, |w| w.resource::<Ended>().0.len() == 2);
    assert_eq!(
        starts.load(Ordering::SeqCst),
        1,
        "fourth screenshot must continue the open call"
    );
    let observed = lock_or_recover(&observed);
    assert_eq!(observed.len(), 5, "{observed:?}");
    assert_eq!(
        observed.first().and_then(|v| v.pointer("/1/data")),
        Some(&json!("DATA")),
        "{observed:?}"
    );
    assert!(
        observed
            .first()
            .and_then(|v| v.pointer("/0/text"))
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains("Background call") && !text.contains("DATA"))
    );
    for result in observed.iter().skip(1) {
        assert_eq!(result.pointer("/0/data"), Some(&json!("SHOT")), "{result}");
    }
    drop(observed);
    // The same history just before the final answer: only the active
    // attachment and last unanswered screenshot belong in a cold replay.
    let messages = need!(app.world().get::<Conversation>(agent)).messages();
    let (_, history) = need!(messages.split_last());
    let cold = opening(history);
    let images = cold
        .iter()
        .filter_map(|part| match part {
            Part::Image { data, .. } => Some(data.as_str()),
            Part::Text { text } => {
                assert!(!text.contains("DATA") && !text.contains("SHOT"));
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(images, ["DATA", "SHOT"]);
    // The same catalog entry routed to a stateless handler still elides.
    app.world_mut().entity_mut(agent).insert(stateless);
    deliver(
        &mut app,
        &wakes,
        Deliver::new(agent, "compare", DeliveryMode::Queue),
    );
    let sent = serde_json::to_string(&mock.requests()).unwrap_or_default();
    assert_eq!(sent.matches("SHOT").count(), 3);
    assert_eq!(sent.matches("DATA").count(), 1);
}

#[tokio::test]
async fn projecting_a_cold_refusal_does_not_consume_a_warm_session() {
    let limit = json!([{"type":"text", "text":"界".repeat(4)}])
        .to_string()
        .len();
    let (model, seen, _) = on(Scripted::byte_cap(limit), 1);
    let mut history = vec![Message::user("界".repeat(4))];
    let first = asks("", &history);
    assert_eq!(
        model.request_fit(&first, Projection::Cold),
        RequestFit::Fits
    );
    let reply = answer(&model, first).await;
    history.extend([turn(reply.as_ref()), Message::user("go")]);
    let next = asks("", &history);
    assert!(matches!(
        model.request_fit(&next, Projection::Cold),
        RequestFit::Over {
            limit: cap,
            unit: "bytes",
            ..
        } if cap == limit as u64
    ));
    assert_eq!(
        model.request_fit(&next, Projection::Current),
        RequestFit::Fits
    );
    assert!(answer(&model, next).await.is_some());
    assert_eq!(prompts(&seen), vec![vec!["界".repeat(4), "go".to_owned()]]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_opening_respects_harness_opening_prompt_bytes_cap() {
    let antigravity = crate::bridge::antigravity::Antigravity;
    assert_eq!(
        antigravity.opening_prompt_bytes(),
        Some(crate::bridge::antigravity::OPENING_PROMPT_BYTES)
    );

    let (base, seen, _) = on(Scripted::byte_cap(512), 4);
    let model = Model {
        vendor: Vendor::Antigravity,
        model: "gemini-4-neon-high".to_owned(),
        context_limit: Some(1_000_000),
        ..base
    };

    let big = [
        Message::user("x".repeat(400)),
        Message::assistant("y".repeat(400)),
        Message::user("LATEST_PROMPT"),
    ];
    assert_overflow_refused(&model, &big, &seen).await;

    assert!(answer(&model, ask1("hello")).await.is_some());
    assert_eq!(prompts(&seen).len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_reset_stops_waiting_sessions() {
    let (model, _, ended) = model(4);
    let _ = answer(&model, ask1("hello")).await;
    assert_eq!(model.bridge.snapshot().warm.len(), 1);
    assert_eq!(model.bridge.reset(), 1);
    assert_eq!(model.bridge.snapshot().warm.len(), 0);
    assert_eq!(ended.load(Ordering::SeqCst), 1);
}

#[test]
fn a_reply_s_context_is_its_last_inference_s_not_the_sum() {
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

    let mut turn = TurnUsage::default();
    for (input, output) in [(2_830, 10), (2_906, 15)] {
        turn.count(
            Usage::new()
                .input_tokens(input)
                .output_tokens(output)
                .total_tokens(input + output),
        );
    }
    turn.count(Usage::new().input_tokens(0).output_tokens(0));
    let fixed = turn.total();
    assert_eq!(fixed.context_tokens(), Some(2_921));
    assert_eq!(fixed.input_tokens, Some(5_736));
}

#[test]
fn repeated_usage_counts_once_per_inference_and_not_once_per_session() {
    let usage = Usage::new()
        .input_tokens(100)
        .output_tokens(1)
        .total_tokens(101);
    let mut turn = TurnUsage::default();
    for total in [101, 101, 202, 101] {
        turn.metered(usage, total);
    }
    assert_eq!(turn.total().context_tokens(), Some(101));
    assert_eq!(turn.total().input_tokens, Some(200));
    let mut next = TurnUsage::default();
    next.metered(usage, 202);
    assert_eq!(next.total().input_tokens, Some(100));
}

#[test]
fn a_reply_with_a_call_open_always_has_a_time_to_be_over_by() {
    let now = tokio::time::Instant::now();
    let (settle, count) = (now + super::SETTLE, now + super::COUNT_SETTLE);
    let idle = SettleState::default();
    assert_eq!(idle.deadline(), None);
    assert_eq!(idle.began(now).deadline(), None);
    assert_eq!(idle.began(now).counted(), idle);

    let waiting = idle.called(now);
    assert_eq!(waiting.deadline(), Some(settle));
    assert_eq!(waiting.called(count), waiting);
    for counting in [idle.began(now).called(now), idle.called(now).began(now)] {
        assert_eq!(counting.deadline(), Some(count));
        assert_eq!(counting.began(count).called(count), counting);
        assert_eq!(counting.counted(), waiting);
    }
    for counting in [idle.began(now).called(count), idle.called(now).began(count)] {
        assert_eq!(counting.deadline(), Some(count + super::COUNT_SETTLE));
    }
}

struct LaunchCtx {
    run: usize,
    resume: Option<String>,
    url: String,
    token: String,
}

/// Closure-backed test harness that records how many sessions started and
/// runs `run(ctx, prompts, events)` per session.
struct FnHarness {
    starts: Arc<AtomicUsize>,
    dynamic_effort: bool,
    run: Arc<
        dyn Fn(
                LaunchCtx,
                mpsc::UnboundedReceiver<Prompt>,
                mpsc::UnboundedSender<Event>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
            + Send
            + Sync,
    >,
}

impl Harness for FnHarness {
    fn note(&self, _: Option<&Path>) -> String {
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
        let ctx = LaunchCtx {
            run,
            resume: launch.resume.map(str::to_owned),
            url: entry.url().to_owned(),
            token: entry.token().to_owned(),
        };
        tokio::spawn((self.run)(ctx, prompted, events));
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

fn fn_model_at<F, Fut>(
    root: &Path,
    vendor: Vendor,
    dynamic_effort: bool,
    run: F,
) -> (Arc<Bridge>, Model, Arc<AtomicUsize>)
where
    F: Fn(LaunchCtx, mpsc::UnboundedReceiver<Prompt>, mpsc::UnboundedSender<Event>) -> Fut
        + Send
        + Sync
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let starts = Arc::new(AtomicUsize::new(0));
    let bridge = new_bridge(root, 2);
    let model = Model {
        bridge: bridge.clone(),
        harness: Arc::new(FnHarness {
            starts: starts.clone(),
            dynamic_effort,
            run: Arc::new(move |ctx, prompted, events| Box::pin(run(ctx, prompted, events))),
        }),
        program: "test".into(),
        vendor,
        model: "model-1".to_owned(),
        context_limit: Some(200_000),
    };
    (bridge, model, starts)
}

fn fn_model<F, Fut>(
    vendor: Vendor,
    dynamic_effort: bool,
    run: F,
) -> (Arc<Bridge>, Model, Arc<AtomicUsize>)
where
    F: Fn(LaunchCtx, mpsc::UnboundedReceiver<Prompt>, mpsc::UnboundedSender<Event>) -> Fut
        + Send
        + Sync
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    fn_model_at(&scratch_path(), vendor, dynamic_effort, run)
}

async fn assert_rate_limited(model: &Model, history: &[Message]) {
    let refused = reply(model, asks("", history))
        .await
        .into_outcome()
        .await
        .err()
        .map(|r| format!("{r:?}"));
    assert!(refused.is_some_and(|why| why.contains("rate limited")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_made_before_its_inference_is_said_to_begin_still_ends_the_reply() {
    let open = Arc::new(Notify::new());
    let opened = open.clone();
    let (_, model, _) = fn_model(
        Vendor::ClaudeCode,
        false,
        move |ctx, mut prompted, events| {
            let opened = opened.clone();
            async move {
                if prompted.recv().await.is_none() {
                    return;
                }
                let call = read_call(1, "a.txt");
                let calling = tokio::spawn(async move { post(&ctx.url, &ctx.token, &call).await });
                opened.notified().await;
                let _ = events.send(Event::Began);
                let _ = calling.await;
            }
        },
    );

    let mut stream = reply(&model, ask1("go")).await.into_stream();
    let mut began = None;
    let ended = async {
        while let Some(Ok(item)) = stream.next().await {
            if let Relayed::Done(response) = &item {
                return response.finish_reason();
            }
            if began.is_none() && format!("{item:?}").contains("a.txt") {
                began = Some(std::time::Instant::now());
                open.notify_one();
            }
        }
        None
    };
    let ended = tokio::time::timeout(Duration::from_secs(10), ended).await;

    assert_eq!(ended, Ok(Some(FinishReason::ToolCalls)));
    assert!(began.is_some_and(|began| began.elapsed() >= super::COUNT_SETTLE));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_the_harness_refuses_fails_alone_and_its_session_takes_the_next() {
    let prompts_seen = Arc::new(Mutex::new(Vec::new()));
    let captured_in = prompts_seen.clone();
    let (bridge, model, starts) = fn_model(Vendor::Codex, false, move |_, mut prompted, events| {
        let prompts_seen = captured_in.clone();
        async move {
            let mut turn = 0;
            while let Some(prompt) = prompted.recv().await {
                lock_or_recover(&prompts_seen).push(prompt_texts(&prompt, "\n"));
                turn += 1;
                if turn == 2 {
                    let _ = events.send(Event::Refused(failure("rate limited")));
                } else {
                    send_reply(&events, format!("turn-{turn}"));
                }
            }
        }
    });
    let mut history = vec![Message::user("first")];
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, "turn-1");

    history.extend([turn(first.as_ref()), Message::user("second")]);
    assert_rate_limited(&model, &history).await;
    assert_eq!(bridge.snapshot().warm.len(), 1);

    history.push(Message::user("third"));
    assert_eq!(say(&model, "", &history).await, "turn-3");
    assert_eq!(starts.load(Ordering::SeqCst), 1);
    assert_eq!(
        *lock_or_recover(&prompts_seen),
        ["first", "second", "second\nthird"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_prompt_after_reopening_a_saved_session_restores_its_stand() {
    let scratch = TempDir::new("rig-bridge-test");
    let resumes = Arc::new(Mutex::new(Vec::new()));
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let (resumes_in, prompts_in) = (resumes.clone(), prompts.clone());
    let (bridge, model, starts) = fn_model_at(
        scratch.path(),
        Vendor::Codex,
        false,
        move |ctx, mut prompted, events| {
            let (resumes, seen) = (resumes_in.clone(), prompts_in.clone());
            async move {
                let run = ctx.run + 1;
                lock_or_recover(&resumes).push(ctx.resume);
                let _ = events.send(Event::Saved("thread-1".to_owned()));
                while let Some(prompt) = prompted.recv().await {
                    lock_or_recover(&seen).push(prompt_texts(&prompt, "\n"));
                    if run == 2 {
                        let _ = events.send(Event::Refused(failure("rate limited")));
                    } else {
                        send_reply(&events, format!("run-{run}"));
                    }
                }
            }
        },
    );

    let mut history = vec![Message::user("first")];
    let first = answer(&model, asks("", &history)).await;
    assert_eq!(said(first.as_ref()).0, "run-1");
    assert_eq!(bridge.reset(), 1);

    history.extend([turn(first.as_ref()), Message::user("second")]);
    assert_rate_limited(&model, &history).await;
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    assert_eq!(bridge.snapshot().warm.len(), 1);

    assert_eq!(bridge.reset(), 1);
    history.push(Message::user("third"));
    assert_eq!(say(&model, "", &history).await, "run-3");
    assert_eq!(
        *lock_or_recover(&resumes),
        [
            None,
            Some("thread-1".to_owned()),
            Some("thread-1".to_owned())
        ]
    );
    assert_eq!(
        *lock_or_recover(&prompts),
        ["first", "second", "second\nthird"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reply_that_counts_nothing_leaves_the_context_last_counted() {
    let (model, _, _) = model(4);
    let mut history = vec![Message::user("hello")];
    let first = answer(&model, asks("", &history)).await;
    history.extend([turn(first.as_ref()), Message::user("nothing")]);
    assert_eq!(say(&model, "", &history).await, "echo: nothing");

    let snapshot = model.bridge.snapshot();
    assert_eq!(
        snapshot.warm.first().map(|w| w.context_tokens),
        Some(Some(12))
    );
    assert_eq!(
        snapshot
            .vendors
            .get(&Vendor::ClaudeCode)
            .and_then(|s| s.last_context_tokens),
        Some(12)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn duplicate_tool_results_do_not_reuse_waiting_session() {
    let (model, seen, _) = model(4);
    let mut history = vec![Message::user("call read a.txt and call read b.txt")];
    let called = answer(&model, asks("", &history)).await;
    let first_call = called
        .as_ref()
        .into_iter()
        .flat_map(|r| &r.choice)
        .find_map(|c| match c {
            AssistantContent::ToolCall(call) => Some(call.clone()),
            _ => None,
        });
    assert_eq!(said(called.as_ref()).1.len(), 2);
    let Some(first_call) = first_call else {
        return;
    };
    history.extend([
        turn(called.as_ref()),
        Message::tool_results(vec![
            first_call.result(vec![ToolResultContent::Text("one".into())]),
            first_call.result(vec![ToolResultContent::Text("two".into())]),
        ]),
    ]);

    let _ = answer(&model, asks("", &history)).await;
    assert_eq!(prompts(&seen).len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn counting_tool_call_without_usage_settles_on_watchdog() {
    let (_, model, _) = fn_model(
        Vendor::ClaudeCode,
        false,
        |ctx, mut prompted, events| async move {
            if prompted.recv().await.is_some() {
                let _ = events.send(Event::Began);
                let _ = post(&ctx.url, &ctx.token, &read_call(1, "a.txt")).await;
                let _ = events.send(Event::Done(Ok(FinishReason::Stop)));
            }
        },
    );
    let reply = tokio::time::timeout(Duration::from_secs(4), answer(&model, ask1("go"))).await;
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
        |ctx, mut prompted, events| async move {
            if prompted.recv().await.is_some() {
                send_reply(&events, format!("reply-{}", ctx.run));
            }
            if ctx.run == 0 {
                return;
            }
            while prompted.recv().await.is_some() {
                send_reply(&events, format!("reply-{}-next", ctx.run));
            }
        },
    );
    assert_eq!(say1(&model, "first").await, "reply-0");
    tokio::task::yield_now().await;
    assert_eq!(say(&model, "", &two_turn("reply-0")).await, "reply-1");
    assert_eq!(starts.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn warm_prompt_failing_before_output_recovers_on_fresh_session() {
    let prompts_seen = Arc::new(Mutex::new(Vec::new()));
    let captured_in = prompts_seen.clone();
    let (bridge, model, starts) = fn_model(
        Vendor::Antigravity,
        false,
        move |ctx, mut prompted, events| {
            let prompts_seen = captured_in.clone();
            async move {
                let mut turn = 0;
                while let Some(prompt) = prompted.recv().await {
                    lock_or_recover(&prompts_seen).push(prompt_texts(&prompt, ""));
                    turn += 1;
                    if ctx.run == 0 && turn == 2 {
                        let _ =
                            events.send(Event::Done(Err(failure("corrupted thinking signature"))));
                        return;
                    }
                    send_reply(&events, format!("run-{}-turn-{turn}", ctx.run));
                }
            }
        },
    );
    assert_eq!(say1(&model, "first").await, "run-0-turn-1");
    assert_eq!(
        say(&model, "", &two_turn("run-0-turn-1")).await,
        "run-1-turn-1"
    );
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    let captured = lock_or_recover(&prompts_seen).clone();
    assert_eq!(captured.len(), 3);
    let replayed = captured.get(2).map(String::as_str).unwrap_or_default();
    assert!(replayed.contains("first") && replayed.contains("second"));
    let note = bridge
        .snapshot()
        .vendors
        .get(&Vendor::Antigravity)
        .and_then(|s| s.last_note.clone())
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
            move |ctx, mut prompted, events| async move {
                let mut turn = 0;
                while prompted.recv().await.is_some() {
                    turn += 1;
                    if ctx.run == 0 && turn == 2 {
                        match mode {
                            BeforeErr::Text => {
                                let _ = events.send(Event::Text("partial".to_owned()));
                            }
                            BeforeErr::Reasoning => {
                                let _ = events.send(Event::Reasoning("thinking".to_owned()));
                            }
                            BeforeErr::ToolCall => {
                                let _ = events.send(Event::Began);
                                let req = read_call(1, "a");
                                let (url, token) = (ctx.url.clone(), ctx.token.clone());
                                tokio::spawn(async move {
                                    let _ = post(&url, &token, &req).await;
                                });
                                tokio::time::sleep(Duration::from_millis(30)).await;
                            }
                        }
                        let _ = events.send(Event::Done(Err(failure("mid-turn boom"))));
                        return;
                    }
                    send_reply(&events, format!("ok-{}-{turn}", ctx.run));
                }
            },
        );
        assert_eq!(say1(&model, "first").await, "ok-0-1");
        assert!(
            reply(&model, asks("", &two_turn("ok-0-1")))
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
    use crate::bridge::claude::result_failure;
    let err = |r| Event::Done(Err(r));
    let res = |msg: &str| err(result_failure(msg.to_owned()));
    for (error, expected_starts) in [
        (err(failure("corrupted thinking signature")), 2),
        (err(failure("reset").with_retryable(true)), 2),
        (err(refusal()), 1),
        (Event::Stopped, 1),
        (res("API Error: 529 Overloaded"), 1),
        (res("API Error: 429 Slow down"), 1),
        (res("You've hit your weekly limit."), 1),
        (
            err(failure("late").with_http_status(504).with_retryable(true)),
            1,
        ),
        (res("API Error: 401 Invalid key"), 1),
    ] {
        let (_, model, starts) = fn_model(
            Vendor::Antigravity,
            false,
            move |ctx, mut prompted, events| {
                let error = error.clone();
                async move {
                    let mut turn = 0;
                    while prompted.recv().await.is_some() {
                        turn += 1;
                        if ctx.run == 0 && turn == 1 {
                            send_reply(&events, "ok-0");
                        } else {
                            let _ = events.send(error);
                            return;
                        }
                    }
                }
            },
        );
        assert_eq!(say1(&model, "first").await, "ok-0");
        assert!(
            reply(&model, asks("", &two_turn("ok-0")))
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
        let (bridge, model, starts) =
            fn_model(Vendor::Codex, dynamic, move |_, mut prompted, events| {
                let efforts = recorded.clone();
                async move {
                    while let Some(prompt) = prompted.recv().await {
                        lock_or_recover(&efforts).push(prompt.effort);
                        let label = prompt.effort.as_ref().map_or("default", Effort::as_str);
                        send_reply(&events, format!("ok-{label}"));
                    }
                }
            });

        let mut h = Vec::new();
        for (prompt, effort, expected) in [
            ("t1", None, "ok-default"),
            ("t2", Some(Effort::Low), "ok-low"),
            ("t3", Some(Effort::High), "ok-high"),
        ] {
            h.push(Message::user(prompt));
            let mut req = asks("", &h);
            req.options.reasoning = effort.map(Reasoning::Effort);
            assert_eq!(said(answer(&model, req).await.as_ref()).0, expected);
            h.push(Message::assistant(expected));
        }

        assert_eq!(starts.load(Ordering::SeqCst), expected_starts);
        assert_eq!(
            *lock_or_recover(&efforts),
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
    assert!(snap.vendors.get(&model.vendor).is_some_and(|s| {
        s.input_tokens == 100 && s.last_context_tokens.is_none() && s.last_context_limit.is_none()
    }));
}

#[test]
fn cache_health_warns_once_after_two_consecutive_warm_zero_cache_prompts() {
    let step = |h: CacheHealth, prompt: u32, input: u64, cached: u64| {
        let mut u = Usage::new().input_tokens(input);
        u.cached_input_tokens = Some(cached);
        h.observe(prompt, &u)
    };
    let h = CacheHealth::Healthy;
    assert_eq!(step(h, 1, 4096, 0), (CacheHealth::Healthy, None));
    assert_eq!(step(h, 2, 100, 0), (CacheHealth::Healthy, None));
    let (h, note) = step(h, 2, 4096, 0);
    assert_eq!((h, note), (CacheHealth::ZeroOnce(2), None));
    assert_eq!(step(h, 2, 4096, 0), (CacheHealth::ZeroOnce(2), None));
    let (h, note) = step(h, 3, 4096, 500);
    assert_eq!((h, note), (CacheHealth::Healthy, None));
    let (h, note) = step(h, 4, 4096, 0);
    assert_eq!((h, note), (CacheHealth::ZeroOnce(4), None));
    let (h, note) = step(h, 5, 4096, 0);
    assert_eq!(h, CacheHealth::Warned);
    assert!(note.is_some());
    assert_eq!(step(h, 6, 4096, 0), (CacheHealth::Warned, None));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_free_grok_worker_is_not_directed_to_search_for_tools() {
    let (mut model, seen, _) = model(2);
    model.vendor = Vendor::GrokBuild;
    let request =
        CompletionRequest::new(Message::system("Review.")).messages([Message::user("one")]);
    let first = answer(&model, request).await;
    let history = [
        Message::user("one"),
        turn(first.as_ref()),
        Message::user("two"),
    ];
    let _ = answer(&model, asks("Review.", &history)).await;
    let seen = lock_or_recover(&seen);
    assert!(
        seen.started
            .first()
            .is_some_and(|(system, _)| system.contains("Review.") && !system.contains("x__read")),
        "{:?}",
        seen.started
    );
    assert!(
        seen.started
            .last()
            .is_some_and(|(system, _)| system.contains("x__read"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_native_checkpoint_invalidates_continuation_and_saved_replay() {
    let (bridge, model, starts) =
        fn_model(Vendor::Codex, true, |_, mut prompted, events| async move {
            while prompted.recv().await.is_some() {
                let _ = events.send(Event::Saved("thread".to_owned()));
                let _ = events.send(Event::Compacted);
                send_reply(&events, "answered");
            }
        });
    let mut history = vec![Message::user("first")];
    assert!(answer(&model, asks("", &history)).await.is_some());
    assert!(bridge.snapshot().warm.is_empty());
    history.extend([Message::assistant("answered"), Message::user("next")]);
    let (setup, messages) = model.project(&asks("", &history));
    assert!(
        bridge
            .saved(Vendor::Codex, true, &setup, &messages)
            .is_none()
    );
    assert!(answer(&model, asks("", &history)).await.is_some());
    assert_eq!(starts.load(Ordering::SeqCst), 2);
    assert!(
        bridge
            .vendor_stats()
            .get(&Vendor::Codex)
            .and_then(|s| s.last_note.as_ref())
            .is_some_and(|text| text.contains("native compaction"))
    );
}

#[tokio::test]
async fn restored_window_admits_a_cold_three_hundred_thousand_token_replay() {
    let (_, mut model, starts) =
        fn_model(Vendor::Codex, true, |_, mut prompted, events| async move {
            while prompted.recv().await.is_some() {
                send_reply(&events, "ok");
            }
        });
    model.context_limit = Some(258_400);
    let request = ask1(&"🦊".repeat(525_000));
    assert!(matches!(
        model.request_fit(&request, Projection::Cold),
        RequestFit::Over { unit: "estimated tokens", actual, .. } if actual >= 300_000
    ));
    assert_eq!(model.restore_window(872_000), Some(872_000));
    assert_eq!(
        model.request_fit(&request, Projection::Cold),
        RequestFit::Fits
    );
    assert!(answer(&model, request).await.is_some());
    assert_eq!(starts.load(Ordering::SeqCst), 1);
}

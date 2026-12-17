//! Shared async test bodies for repeated provider smoke, tool, extraction,
//! hook, embedding, and model-listing suites.

use std::future::IntoFuture;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use futures::stream::{StreamExt, TryStreamExt};
use rig::agent::{
    AgentHook, CompletionCallEvent, HookAction, OutcomeAction, OutcomeEvent, RequestPatch,
};
use rig::completion::{CompletionRequest, GenerationOptions, Message};
use rig::error::ProviderError;
use rig::message::{AssistantContent, ToolChoice, ToolResultContent, UserContent};
use rig::operation::{Completion, Embedding};
use rig::{AgentBuilder, DynModel, TypedPromptResponse};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::reasoning::{self, WeatherTool as ReasoningWeatherTool};
use crate::support::{
    ALPHA_SIGNAL_OUTPUT, Adder, AlphaSignal, BASIC_PREAMBLE, BASIC_PROMPT, BETA_SIGNAL_OUTPUT,
    BetaSignal, EMBEDDING_INPUTS, EmbeddingMatrixExpectations, ORDERED_TOOL_STREAM_PREAMBLE,
    ORDERED_TOOL_STREAM_PROMPT, REQUIRED_ZERO_ARG_TOOL_PROMPT, STREAMING_PREAMBLE,
    STREAMING_PROMPT, STREAMING_TOOLS_PREAMBLE, STREAMING_TOOLS_PROMPT, Subtract,
    TWO_TOOL_STREAM_PREAMBLE, TWO_TOOL_STREAM_PROMPT, assert_embeddings_nonempty_and_consistent,
    assert_mentions_expected_number, assert_nonempty_response,
    assert_normalized_embedding_response,
    assert_raw_stream_contains_distinct_tool_calls_before_text, assert_raw_stream_text_contains,
    assert_raw_stream_tool_call_precedes_text, assert_stream_contains_zero_arg_tool_call_named,
    assert_tool_call_precedes_later_text, assert_two_tool_roundtrip_contract,
    assert_weather_tool_roundtrip_response, collect_raw_stream_observation,
    collect_stream_final_response, collect_stream_observation, zero_arg_tool_definition,
};
use crate::weather_tool::{WeatherResponse, WeatherTool};

// ---------------------------------------------------------------------------
// Basic agent & streaming smokes
// ---------------------------------------------------------------------------

pub(crate) async fn run_agent_smoke(model: impl Into<DynModel<Completion>>) {
    let agent = AgentBuilder::new(model).preamble(BASIC_PREAMBLE).build();
    let response = agent
        .prompt(BASIC_PROMPT)
        .await
        .expect("completion should succeed")
        .output();
    assert_nonempty_response(&response);
}

pub(crate) async fn run_streaming_smoke(model: impl Into<DynModel<Completion>>) {
    let agent = AgentBuilder::new(model)
        .preamble(STREAMING_PREAMBLE)
        .build();
    let mut stream = agent.prompt(STREAMING_PROMPT).stream();
    let response = collect_stream_final_response(&mut stream)
        .await
        .expect("streaming prompt should succeed");
    assert_nonempty_response(&response);
}

pub(crate) async fn run_example_streaming_prompt(model: impl Into<DynModel<Completion>>) {
    let agent = AgentBuilder::new(model)
        .preamble("Be precise and concise.")
        .temperature(0.5)
        .build();
    let mut stream = agent
        .prompt("When and where and what type is the next solar eclipse?")
        .stream();
    let response = collect_stream_final_response(&mut stream)
        .await
        .expect("streaming prompt should succeed");
    assert_nonempty_response(&response);
}

// ---------------------------------------------------------------------------
// Streaming tools
// ---------------------------------------------------------------------------

pub(crate) async fn run_streaming_tools_smoke(
    model: impl Into<DynModel<Completion>>,
    max_turns: Option<usize>,
) {
    let mut builder = AgentBuilder::new(model)
        .preamble(STREAMING_TOOLS_PREAMBLE)
        .tool(Adder)
        .tool(Subtract);
    if let Some(turns) = max_turns {
        builder = builder.max_turns(turns);
    }
    let agent = builder.build();
    let mut stream = agent.prompt(STREAMING_TOOLS_PROMPT).stream();
    let response = collect_stream_final_response(&mut stream)
        .await
        .expect("streaming tool prompt should succeed");
    assert_mentions_expected_number(&response, -3);
}

pub(crate) async fn run_example_streaming_with_tools(
    model: impl Into<DynModel<Completion>>,
    max_turns_on_builder: Option<usize>,
    max_turns_on_prompt: Option<usize>,
) {
    let mut builder = AgentBuilder::new(model)
        .preamble(
            "You are a calculator here to help the user perform arithmetic operations. \
             Use the tools provided to answer the user's question and answer in a full sentence.",
        )
        .max_tokens(1024)
        .tool(Adder)
        .tool(Subtract);
    if let Some(turns) = max_turns_on_builder {
        builder = builder.max_turns(turns);
    }
    let agent = builder.build();
    let mut req = agent.prompt("Calculate 2 - 5");
    if let Some(turns) = max_turns_on_prompt {
        req = req.max_turns(turns);
    }
    let mut stream = req.stream();
    let response = collect_stream_final_response(&mut stream)
        .await
        .expect("streaming tools prompt should succeed");
    assert_mentions_expected_number(&response, -3);
}

pub(crate) async fn run_required_zero_arg_tool_stream(
    model: impl Into<DynModel<Completion>>,
    options: Option<GenerationOptions>,
) {
    let model: DynModel<Completion> = model.into();
    let mut request = CompletionRequest::new(REQUIRED_ZERO_ARG_TOOL_PROMPT)
        .tool(zero_arg_tool_definition("ping"))
        .tool_choice(ToolChoice::Required);
    if let Some(opts) = options {
        request = request.options(opts);
    }
    let stream = model.stream(request).expect("stream should start");
    assert_stream_contains_zero_arg_tool_call_named(stream, "ping", true).await;
}

pub(crate) async fn run_two_tool_stream(
    model: impl Into<DynModel<Completion>>,
    options: Option<GenerationOptions>,
) {
    let model: DynModel<Completion> = model.into();
    let mut request = CompletionRequest::new(TWO_TOOL_STREAM_PROMPT)
        .preamble(TWO_TOOL_STREAM_PREAMBLE.to_string())
        .tool(rig::tool::tool_definition(&AlphaSignal))
        .tool(rig::tool::tool_definition(&BetaSignal));
    if let Some(opts) = options {
        request = request.options(opts);
    }
    let observation =
        collect_raw_stream_observation(model.stream(request).expect("raw stream should start"))
            .await;
    assert_raw_stream_contains_distinct_tool_calls_before_text(
        &observation,
        &["lookup_harbor_label", "lookup_orchard_label"],
    );
}

pub(crate) async fn run_tool_followup_stream(
    model: impl Into<DynModel<Completion>>,
    options: Option<GenerationOptions>,
) {
    let model: DynModel<Completion> = model.into();
    let mut request = CompletionRequest::new(ORDERED_TOOL_STREAM_PROMPT)
        .preamble(ORDERED_TOOL_STREAM_PREAMBLE.to_string())
        .tool(rig::tool::tool_definition(&AlphaSignal));
    if let Some(opts) = options.clone() {
        request = request.options(opts);
    }
    let first_turn =
        collect_raw_stream_observation(model.stream(request).expect("raw stream should start"))
            .await;
    assert_raw_stream_tool_call_precedes_text(&first_turn, "lookup_harbor_label");

    let tool_call = first_turn
        .tool_calls
        .iter()
        .find(|tool_call| tool_call.function.name == "lookup_harbor_label")
        .cloned()
        .expect("raw stream should yield lookup_harbor_label");
    let assistant_message = Message::Assistant(rig::message::AssistantMessage::new(vec![
        AssistantContent::ToolCall(tool_call.clone()),
    ]));
    let tool_result_message = Message::User {
        content: vec![UserContent::tool_result(
            tool_call.id.clone(),
            tool_call.function.name.clone(),
            vec![ToolResultContent::text(ALPHA_SIGNAL_OUTPUT)],
        )],
    };
    let mut followup = CompletionRequest::new(
        "Now reply in one short sentence using the provided tool result. Do not call any tools.",
    )
    .preamble("Use the provided tool result and answer directly.")
    .message(assistant_message)
    .message(tool_result_message);
    if let Some(opts) = options {
        followup = followup.options(opts);
    }
    let second_turn = collect_raw_stream_observation(
        model
            .stream(followup)
            .expect("raw followup stream should start"),
    )
    .await;
    assert!(
        second_turn.tool_calls.is_empty(),
        "follow-up raw stream should not emit fresh tool calls, saw {:?}",
        second_turn
            .tool_calls
            .iter()
            .map(|tool_call| tool_call.function.name.as_str())
            .collect::<Vec<_>>()
    );
    assert_raw_stream_text_contains(&second_turn, &[ALPHA_SIGNAL_OUTPUT]);
}

pub(crate) async fn run_two_tool_agent_stream(model: impl Into<DynModel<Completion>>) {
    let agent = AgentBuilder::new(model)
        .preamble(TWO_TOOL_STREAM_PREAMBLE)
        .tool(AlphaSignal)
        .tool(BetaSignal)
        .build();
    let mut stream = agent.prompt(TWO_TOOL_STREAM_PROMPT).max_turns(8).stream();
    let observation = collect_stream_observation(&mut stream).await;
    assert_two_tool_roundtrip_contract(
        &observation,
        &["lookup_harbor_label", "lookup_orchard_label"],
        &[ALPHA_SIGNAL_OUTPUT, BETA_SIGNAL_OUTPUT],
    );
}

pub(crate) async fn run_ordered_tool_agent_stream(model: impl Into<DynModel<Completion>>) {
    let agent = AgentBuilder::new(model)
        .preamble(ORDERED_TOOL_STREAM_PREAMBLE)
        .tool(AlphaSignal)
        .build();
    let mut stream = agent
        .prompt(ORDERED_TOOL_STREAM_PROMPT)
        .max_turns(5)
        .stream();
    let observation = collect_stream_observation(&mut stream).await;
    assert_tool_call_precedes_later_text(
        &observation,
        "lookup_harbor_label",
        &[ALPHA_SIGNAL_OUTPUT],
    );
}

// ---------------------------------------------------------------------------
// Multi-extract
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
struct Names {
    names: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
struct Topics {
    topics: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
struct Sentiment {
    sentiment: f64,
    confidence: f64,
}

#[derive(Debug)]
struct CombinedExtract {
    names: Vec<String>,
    topics: Vec<String>,
    sentiment: f64,
    confidence: f64,
}

pub(crate) const MULTI_EXTRACT_CLASSIC_INPUTS: [&str; 3] = [
    "Screw you Putin!",
    "I love my dog, but I hate my cat.",
    "I'm going to the store to buy some milk.",
];

pub(crate) const MULTI_EXTRACT_MODERN_INPUTS: [&str; 3] = [
    "Ada Lovelace discussed analytical engines and early programming.",
    "I love my dog, but I hate rainy weather.",
    "I'm going to the store to buy milk and bread.",
];

pub(crate) async fn run_multi_extract_basic(
    [names_builder, topics_builder, sentiment_builder]: [AgentBuilder; 3],
    inputs: [&str; 3],
) -> Result<()> {
    let names_extractor = names_builder
        .extractor::<Names>()
        .append_preamble("Extract names from the given text.")
        .retries(2);
    let topics_extractor = topics_builder
        .extractor::<Topics>()
        .append_preamble("Extract topics from the given text.")
        .retries(2);
    let sentiment_extractor = sentiment_builder
        .extractor::<Sentiment>()
        .append_preamble("Extract sentiment and confidence from the given text.")
        .retries(2);

    let responses: Vec<String> = futures::stream::iter(inputs)
        .map(|text| {
            let names_extractor = &names_extractor;
            let topics_extractor = &topics_extractor;
            let sentiment_extractor = &sentiment_extractor;
            async move {
                let (names, topics, sentiment) = futures::try_join!(
                    names_extractor.extract(text).into_future(),
                    topics_extractor.extract(text).into_future(),
                    sentiment_extractor.extract(text).into_future(),
                )?;
                anyhow::Ok(format!(
                    "Extracted names: {}\nExtracted topics: {}\nExtracted sentiment: {} ({})",
                    names.output.names.join(", "),
                    topics.output.topics.join(", "),
                    sentiment.output.sentiment,
                    sentiment.output.confidence,
                ))
            }
        })
        .buffered(4)
        .try_collect()
        .await?;

    anyhow::ensure!(
        responses.len() == 3,
        "expected three responses, got {}",
        responses.len()
    );
    for response in responses {
        assert_nonempty_response(&response);
    }
    Ok(())
}

pub(crate) async fn run_multi_extract_validated(
    mut make_builder: impl FnMut() -> AgentBuilder,
) -> Result<()> {
    fn assert_contains_any(items: &[String], expected: &[&str], label: &str) {
        let joined = items.join(" ").to_ascii_lowercase();
        assert!(
            expected
                .iter()
                .any(|expected| joined.contains(&expected.to_ascii_lowercase())),
            "expected {label} to contain one of {expected:?}, got {items:?}",
        );
    }
    fn assert_sentiment_shape(extract: &CombinedExtract) {
        assert!(extract.sentiment.is_finite());
        assert!((-1.0..=1.0).contains(&extract.sentiment));
        assert!(extract.confidence.is_finite());
        assert!((0.0..=1.0).contains(&extract.confidence));
    }

    let names_extractor = make_builder()
        .extractor::<Names>()
        .append_preamble("Extract names from the given text.")
        .retries(2);
    let topics_extractor = make_builder()
        .extractor::<Topics>()
        .append_preamble("Extract topics from the given text.")
        .retries(2);
    let sentiment_extractor = make_builder()
        .extractor::<Sentiment>()
        .append_preamble(
            "Extract sentiment and confidence from the given text. \
             Return sentiment normalized to the range [-1.0, 1.0] and confidence normalized to [0.0, 1.0].",
        )
        .retries(2);

    let inputs = [
        "Ada Lovelace discussed analytical engines and early programming with Charles Babbage.",
        "Grace said she hates rainy weather but still walked her dog to the park.",
        "Linus is going to the store to buy milk and bread for dinner.",
    ];
    let responses: Vec<CombinedExtract> = futures::stream::iter(inputs)
        .map(|text| {
            let names_extractor = &names_extractor;
            let topics_extractor = &topics_extractor;
            let sentiment_extractor = &sentiment_extractor;
            async move {
                let (names, topics, sentiment) = futures::try_join!(
                    names_extractor.extract(text).into_future(),
                    topics_extractor.extract(text).into_future(),
                    sentiment_extractor.extract(text).into_future(),
                )?;
                anyhow::Ok(CombinedExtract {
                    names: names.output.names,
                    topics: topics.output.topics,
                    sentiment: sentiment.output.sentiment,
                    confidence: sentiment.output.confidence,
                })
            }
        })
        .buffered(4)
        .try_collect()
        .await?;

    anyhow::ensure!(responses.len() == 3);
    assert_contains_any(
        &responses[0].names,
        &["ada", "lovelace", "charles", "babbage"],
        "names",
    );
    assert_contains_any(
        &responses[0].topics,
        &["analytical", "engine", "programming"],
        "topics",
    );
    assert_sentiment_shape(&responses[0]);
    assert_contains_any(&responses[1].names, &["grace"], "names");
    assert_contains_any(
        &responses[1].topics,
        &["dog", "rain", "weather", "park"],
        "topics",
    );
    assert_sentiment_shape(&responses[1]);
    assert_contains_any(&responses[2].names, &["linus"], "names");
    assert_contains_any(
        &responses[2].topics,
        &["store", "milk", "bread", "dinner"],
        "topics",
    );
    assert_sentiment_shape(&responses[2]);
    Ok(())
}

// ---------------------------------------------------------------------------
// Extractor usage
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct Person {
    name: Option<String>,
    age: Option<u8>,
    profession: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct Address {
    street: Option<String>,
    city: Option<String>,
    state: Option<String>,
    zip_code: Option<String>,
}

fn assert_compatible_professions(left: Option<&str>, right: Option<&str>) -> Result<()> {
    let left = left
        .ok_or_else(|| anyhow!("profession should be present"))?
        .trim()
        .to_ascii_lowercase();
    let right = right
        .ok_or_else(|| anyhow!("profession should be present"))?
        .trim()
        .to_ascii_lowercase();
    anyhow::ensure!(
        left == right || left.contains(&right) || right.contains(&left),
        "expected compatible professions, got {left:?} and {right:?}"
    );
    Ok(())
}

pub(crate) async fn run_extract_backward_compat(
    model: impl Into<DynModel<Completion>>,
) -> Result<()> {
    let extractor = AgentBuilder::new(model).extractor::<Person>();
    let person = extractor
        .extract("John Doe is a 30 year old software engineer.")
        .await?
        .output;
    anyhow::ensure!(person.name.as_deref() == Some("John Doe"));
    anyhow::ensure!(person.age == Some(30));
    assert_compatible_professions(person.profession.as_deref(), Some("software engineer"))?;
    Ok(())
}

pub(crate) async fn run_extract_with_usage(model: impl Into<DynModel<Completion>>) -> Result<()> {
    let extractor = AgentBuilder::new(model).extractor::<Person>();
    let response: TypedPromptResponse<Person> = extractor
        .extract("Jane Smith is a 45 year old data scientist.")
        .await?;
    anyhow::ensure!(response.output.name.as_deref() == Some("Jane Smith"));
    anyhow::ensure!(response.output.age == Some(45));
    assert_compatible_professions(
        response.output.profession.as_deref(),
        Some("data scientist"),
    )?;
    anyhow::ensure!(response.usage.input_tokens.is_some_and(|n| n > 0));
    anyhow::ensure!(response.usage.output_tokens.is_some_and(|n| n > 0));
    anyhow::ensure!(response.usage.total_tokens.is_some_and(|n| n > 0));
    Ok(())
}

pub(crate) async fn run_extract_with_chat_history(
    model: impl Into<DynModel<Completion>>,
) -> Result<()> {
    let extractor = AgentBuilder::new(model).extractor::<Address>();
    let chat_history = vec![Message::user(
        "I'm looking at a property that might be interesting.",
    )];
    let response: TypedPromptResponse<Address> = extractor
        .extract("The address is 123 Main St in Springfield, IL 62701.")
        .history(chat_history)
        .await?;
    anyhow::ensure!(response.output.street.as_deref() == Some("123 Main St"));
    anyhow::ensure!(response.output.city.as_deref() == Some("Springfield"));
    anyhow::ensure!(response.output.state.as_deref() == Some("IL"));
    anyhow::ensure!(response.output.zip_code.as_deref() == Some("62701"));
    anyhow::ensure!(response.usage.input_tokens.is_some_and(|n| n > 0));
    anyhow::ensure!(response.usage.total_tokens.is_some_and(|n| n > 0));
    Ok(())
}

pub(crate) async fn run_extract_and_with_usage_same(
    model: impl Into<DynModel<Completion>>,
) -> Result<()> {
    let extractor = AgentBuilder::new(model).extractor::<Person>();
    let text = "Bob Johnson is a 55 year old retired teacher.";
    let person = extractor.extract(text).await?.output;
    let response = extractor.extract(text).await?;
    anyhow::ensure!(person.name.as_deref() == Some("Bob Johnson"));
    anyhow::ensure!(response.output.name.as_deref() == Some("Bob Johnson"));
    anyhow::ensure!(person.age == Some(55));
    anyhow::ensure!(response.output.age == Some(55));
    assert_compatible_professions(
        person.profession.as_deref(),
        response.output.profession.as_deref(),
    )?;
    assert_compatible_professions(person.profession.as_deref(), Some("retired teacher"))?;
    anyhow::ensure!(
        response.usage.total_tokens.is_some_and(|n| n > 0),
        "usage should be populated"
    );
    Ok(())
}

pub(crate) async fn run_usage_tracking_different_schemas(
    person_model: impl Into<DynModel<Completion>>,
    address_model: impl Into<DynModel<Completion>>,
) -> Result<()> {
    let person_response = AgentBuilder::new(person_model)
        .extractor::<Person>()
        .extract("Alice is a 25 year old developer.")
        .await?;
    anyhow::ensure!(person_response.usage.total_tokens.is_some_and(|n| n > 0));
    let address_response = AgentBuilder::new(address_model)
        .extractor::<Address>()
        .extract("456 Oak Avenue, Cambridge, MA 02139")
        .await?;
    anyhow::ensure!(address_response.usage.total_tokens.is_some_and(|n| n > 0));
    Ok(())
}

// ---------------------------------------------------------------------------
// Request hook
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SessionIdHook<'a> {
    session_id: &'a str,
    prompt_calls: Arc<AtomicUsize>,
    response_calls: Arc<AtomicUsize>,
    seen_prompt: Arc<Mutex<Option<String>>>,
    seen_response: Arc<Mutex<Option<String>>>,
}

impl AgentHook for SessionIdHook<'_> {
    async fn on_completion_call(
        &self,
        _ctx: &rig::agent::HookContext,
        event: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        let Message::User { content } = event.prompt else {
            return HookAction::stop("expected a user message");
        };
        let prompt_text = content
            .iter()
            .filter_map(|content| match content {
                UserContent::Text(text) => Some(text.text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        self.prompt_calls.fetch_add(1, Ordering::SeqCst);
        match self.seen_prompt.lock() {
            Ok(mut seen_prompt) => {
                *seen_prompt = Some(format!("{}:{prompt_text}", self.session_id));
                HookAction::Continue
            }
            Err(_) => HookAction::stop("prompt hook state unavailable"),
        }
    }

    async fn on_outcome(
        &self,
        _ctx: &rig::agent::HookContext,
        event: OutcomeEvent<'_>,
    ) -> OutcomeAction {
        let Some(response) = event.completion() else {
            return OutcomeAction::proceed();
        };
        self.response_calls.fetch_add(1, Ordering::SeqCst);
        match self.seen_response.lock() {
            Ok(mut seen_response) => {
                *seen_response = Some(format!("{:?}", response.choice));
                OutcomeAction::proceed()
            }
            Err(_) => OutcomeAction::stop("response hook state unavailable"),
        }
    }
}

pub(crate) async fn run_request_hook_records_prompt_and_response(
    model: impl Into<DynModel<Completion>>,
) -> Result<()> {
    let agent = AgentBuilder::new(model)
        .preamble("You are a comedian here to entertain the user using humour and jokes.")
        .build();
    let hook = SessionIdHook {
        session_id: "abc123",
        prompt_calls: Arc::new(AtomicUsize::new(0)),
        response_calls: Arc::new(AtomicUsize::new(0)),
        seen_prompt: Arc::new(Mutex::new(None)),
        seen_response: Arc::new(Mutex::new(None)),
    };
    let response = agent.prompt("Entertain me!").add_hook(hook.clone()).await?;
    assert_nonempty_response(&response.output());
    anyhow::ensure!(hook.prompt_calls.load(Ordering::SeqCst) == 1);
    anyhow::ensure!(hook.response_calls.load(Ordering::SeqCst) == 1);
    let seen_prompt = hook
        .seen_prompt
        .lock()
        .map_err(|_| anyhow!("prompt hook state unavailable"))?
        .clone();
    let seen_response = hook
        .seen_response
        .lock()
        .map_err(|_| anyhow!("response hook state unavailable"))?
        .clone();
    anyhow::ensure!(
        seen_prompt
            .as_deref()
            .is_some_and(|p| p.contains("Entertain me!"))
    );
    anyhow::ensure!(seen_response.as_deref().is_some_and(|r| !r.is_empty()));
    Ok(())
}

// ---------------------------------------------------------------------------
// Typed prompt tools
// ---------------------------------------------------------------------------

pub(crate) const WEATHER_SHORT_PREAMBLE: &str = "When asked about weather, use the weather tool. Afterward return only JSON \
matching {\"city\": string, \"weather\": string}, preserving the tool result.";

pub(crate) const WEATHER_JSON_PREAMBLE: &str = "You are a helpful assistant. When asked about weather, use the weather tool to get the current conditions. \
After calling the tool, return a JSON response with the city name and the weather description. \
DO NOT modify the description from the tool result.";

pub(crate) const WEATHER_MINIFIED_PREAMBLE: &str = "You are a helpful assistant. When asked about weather, use the weather tool to get the current conditions. \
After calling the tool, respond with ONLY minified JSON matching this schema: \
{\"city\": string, \"weather\": string}. \
DO NOT wrap the JSON in markdown or add explanatory text. \
DO NOT modify the weather description from the tool result.";

pub(crate) async fn run_typed_prompt_weather(
    builder: AgentBuilder,
    preamble: &str,
    prompt: &str,
    max_turns_on_builder: Option<usize>,
    max_turns_on_prompt: Option<usize>,
) -> Result<()> {
    let weather = WeatherTool::default();
    let mut builder = builder.preamble(preamble).tool(weather.clone());
    if let Some(turns) = max_turns_on_builder {
        builder = builder.max_turns(turns);
    }
    let agent = builder.build();
    let mut req = agent.prompt_typed::<WeatherResponse>(prompt);
    if let Some(turns) = max_turns_on_prompt {
        req = req.max_turns(turns);
    }
    let response = req.await?.output;
    anyhow::ensure!(
        weather.calls() >= 1,
        "expected the weather tool to be executed at least once"
    );
    assert_weather_tool_roundtrip_response(&response.city, &response.weather, "London");
    Ok(())
}

// ---------------------------------------------------------------------------
// Reasoning tool roundtrip
// ---------------------------------------------------------------------------

pub(crate) async fn run_reasoning_tool_nonstreaming(builder: AgentBuilder, provider: &str) {
    let call_count = Arc::new(AtomicUsize::new(0));
    let agent = builder
        .preamble(reasoning::TOOL_SYSTEM_PROMPT)
        .tool(ReasoningWeatherTool::new(call_count.clone()))
        .build();
    let result = agent
        .chat(reasoning::TOOL_USER_PROMPT, &mut Vec::<Message>::new())
        .await
        .unwrap_or_else(|e| panic!("[{provider}] Non-streaming chat failed: {e}"))
        .output();
    reasoning::assert_nonstreaming_universal(&result, &call_count, provider);
}

pub(crate) async fn run_reasoning_tool_streaming(
    builder: AgentBuilder,
    provider: &str,
    max_turns: usize,
) -> reasoning::StreamStats {
    let call_count = Arc::new(AtomicUsize::new(0));
    let agent = builder
        .preamble(reasoning::TOOL_SYSTEM_PROMPT)
        .tool(ReasoningWeatherTool::new(call_count.clone()))
        .build();
    let stream = agent
        .prompt(reasoning::TOOL_USER_PROMPT)
        .history(Vec::<Message>::new())
        .max_turns(max_turns)
        .stream();
    let stats = reasoning::collect_stream_stats(stream, provider).await;
    reasoning::assert_universal(&stats, &call_count, provider);
    stats
}

// ---------------------------------------------------------------------------
// Embeddings & Embedding Matrix
// ---------------------------------------------------------------------------

pub(crate) fn embedding_inputs() -> Vec<String> {
    EMBEDDING_INPUTS.iter().map(|s| (*s).to_string()).collect()
}

pub(crate) async fn run_embeddings_smoke(model: impl Into<DynModel<Embedding>>) {
    let model: DynModel<Embedding> = model.into();
    let embeddings = model
        .call(embedding_inputs())
        .await
        .map(|response| response.embeddings)
        .expect("embedding request should succeed");
    assert_embeddings_nonempty_and_consistent(&embeddings, EMBEDDING_INPUTS.len());
}

pub(crate) async fn run_embedding_normalized_complete(
    model: impl Into<DynModel<Embedding>>,
    expectations: &EmbeddingMatrixExpectations,
) {
    let model: DynModel<Embedding> = model.into();
    let response = model
        .call(embedding_inputs())
        .await
        .expect("embedding request should succeed");
    assert_normalized_embedding_response(&response, &EMBEDDING_INPUTS, expectations);
}

pub(crate) async fn run_embedding_dimensions_request(
    model: impl Into<DynModel<Embedding>>,
    ndims: usize,
) {
    let model: DynModel<Embedding> = model.into();
    let response = model
        .call(embedding_inputs())
        .await
        .expect("dimension-constrained embedding should succeed");
    for embedding in &response.embeddings {
        assert_eq!(embedding.vec.len(), ndims);
    }
}

pub(crate) async fn run_embedding_error_preserves_body(model: impl Into<DynModel<Embedding>>) {
    let model: DynModel<Embedding> = model.into();
    let error = model
        .call(embedding_inputs())
        .await
        .expect_err("a bogus model must be rejected");
    assert!(
        error.provider_response_status().is_some(),
        "the provider's HTTP status survives: {error:?}"
    );
    assert!(
        error
            .provider_response_body()
            .is_some_and(|body| !body.is_empty()),
        "the provider's raw body survives: {error:?}"
    );
}

// ---------------------------------------------------------------------------
// Models listing error assertion
// ---------------------------------------------------------------------------

pub(crate) fn assert_list_models_rejected_error(
    error: &ProviderError,
    expected_status: u16,
    expected_substrings: &[&str],
) -> Result<()> {
    let ProviderError::ProviderResponse(response) = error else {
        anyhow::bail!(
            "a rejected listing must keep the provider's reply\nDisplay: {error}\nDebug: {error:#?}"
        );
    };
    let status_code = response.status.map(|status| status.as_u16());
    let message = error.to_string();
    anyhow::ensure!(
        status_code == Some(expected_status),
        "unexpected status: {error:#?}"
    );
    for expected in expected_substrings {
        anyhow::ensure!(
            message.contains(expected),
            "the error must carry {expected}; got {message}"
        );
    }
    Ok(())
}

/// Convenience helper for `additional_params(json!({"store": false}))`.
pub(crate) fn store_false() -> Value {
    serde_json::json!({ "store": false })
}

// ---------------------------------------------------------------------------
// Prompt caching conformance helpers
// ---------------------------------------------------------------------------

use crate::cache_conformance::{
    AGENT_CACHE_PROMPT, CacheObservation, CacheProbe, CacheProbeLookupTool, CacheSupport,
    assert_breakpoints_match_support, assert_cache_conformance, assert_cache_read_is_surfaced,
    assert_cache_warms_over_turns, assert_no_meaningful_prefix_cache, assert_prefix_stable,
    report_and_assert_live, run_cache_probe, run_cache_probe_streaming,
};

#[derive(Clone, Copy)]
pub(crate) enum CacheExpect {
    Conformance,
    ReadSurfaced,
    WarmsOverTurns,
    NoMeaningfulCache,
}

fn check_cache(expect: CacheExpect, obs: &CacheObservation, support: &CacheSupport, label: &str) {
    match expect {
        CacheExpect::Conformance => assert_cache_conformance(obs, support, label),
        CacheExpect::ReadSurfaced => assert_cache_read_is_surfaced(obs, support, label),
        CacheExpect::WarmsOverTurns => assert_cache_warms_over_turns(obs, support, label),
        CacheExpect::NoMeaningfulCache => assert_no_meaningful_prefix_cache(obs, support, label),
    }
}

pub(crate) async fn run_cache_probe_blocking(
    model: impl Into<DynModel<Completion>>,
    probe: &CacheProbe,
    support: &CacheSupport,
    expect: CacheExpect,
    label: &str,
) {
    let obs = run_cache_probe(model, probe).await;
    check_cache(expect, &obs, support, label);
}

pub(crate) async fn run_cache_probe_stream(
    model: impl Into<DynModel<Completion>>,
    probe: &CacheProbe,
    support: &CacheSupport,
    expect: CacheExpect,
    label: &str,
) {
    let obs = run_cache_probe_streaming(model, probe).await;
    check_cache(expect, &obs, support, label);
}

pub(crate) fn assert_cache_prefix(provider: &str, scenario: &str, support: Option<&CacheSupport>) {
    assert_prefix_stable(provider, scenario);
    if let Some(support) = support {
        assert_breakpoints_match_support(provider, scenario, support);
    }
}

pub(crate) async fn run_cache_live_economics(
    model: impl Into<DynModel<Completion>>,
    probe: &CacheProbe,
    support: &CacheSupport,
) {
    let obs = run_cache_probe(model, probe).await;
    report_and_assert_live(&obs, support, "live_cache_economics");
}

pub(crate) async fn run_cache_agent_loop_probe(
    model: impl Into<DynModel<Completion>>,
    probe: &CacheProbe,
    provider: &str,
) {
    let response = AgentBuilder::new(model)
        .preamble(&probe.preamble)
        .tool(CacheProbeLookupTool)
        .temperature(0.0)
        .build()
        .prompt(AGENT_CACHE_PROMPT)
        .max_turns(6)
        .await
        .unwrap_or_else(|e| panic!("{provider} agent cache probe should complete: {e}"));
    assert!(
        response.completion_calls().len() >= 2,
        "[{provider}] agent loop: expected at least 2 completion calls, got {}",
        response.completion_calls().len()
    );
}

// ---------------------------------------------------------------------------
// Nested tool-argument roundtrip (PlanTrip)
// ---------------------------------------------------------------------------

pub(crate) const NESTED_ARGS_PREAMBLE: &str = "\
You are a travel booking assistant. Use the plan_trip tool for every booking request \
and copy the requested values into the tool arguments exactly as given.";

pub(crate) const NESTED_ARGS_PROMPT: &str = "\
Book this trip by calling the plan_trip tool exactly once with these exact values: \
itinerary.city = \"Kyoto\", itinerary.days = 3, \
itinerary.activities = [\"temples\", \"tea ceremony\"], \
itinerary.lodging.name = \"Sakura Inn\", itinerary.lodging.rooms = 2. \
After the tool returns, repeat its confirmation code in one short sentence.";

#[derive(Debug, thiserror::Error)]
#[error("Trip planning failed")]
pub(crate) struct PlanTripError;

#[derive(Deserialize)]
pub(crate) struct Lodging {
    name: String,
    rooms: u32,
}

#[derive(Deserialize)]
pub(crate) struct Itinerary {
    city: String,
    days: u32,
    activities: Vec<String>,
    lodging: Lodging,
}

#[derive(Deserialize)]
pub(crate) struct PlanTripArgs {
    itinerary: Itinerary,
}

pub(crate) struct PlanTrip;

impl rig::tool::Tool for PlanTrip {
    const NAME: &'static str = "plan_trip";
    type Error = PlanTripError;
    type Args = PlanTripArgs;
    type Output = String;

    fn description(&self) -> String {
        "Book a trip from a nested itinerary object.".to_string()
    }

    fn parameters(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "itinerary": {
                    "type": "object",
                    "description": "The trip to book.",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                        "activities": {
                            "type": "array",
                            "items": { "type": "string" }
                        },
                        "lodging": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "rooms": { "type": "integer" }
                            },
                            "required": ["name", "rooms"]
                        }
                    },
                    "required": ["city", "days", "activities", "lodging"]
                }
            },
            "required": ["itinerary"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> std::result::Result<Self::Output, Self::Error> {
        Ok(format!(
            "Booked {} for {} day(s), {} room(s) at {}, with {} planned activities. \
             Confirmation code SAKURA-77.",
            args.itinerary.city,
            args.itinerary.days,
            args.itinerary.lodging.rooms,
            args.itinerary.lodging.name,
            args.itinerary.activities.len(),
        ))
    }
}

pub(crate) fn assert_expected_plan_trip_arguments(arguments: &Value) {
    let itinerary = arguments
        .get("itinerary")
        .expect("arguments should contain the nested itinerary object");
    assert_eq!(itinerary.get("city").and_then(Value::as_str), Some("Kyoto"));
    assert_eq!(itinerary.get("days").and_then(Value::as_u64), Some(3));
    assert_eq!(
        itinerary.get("activities"),
        Some(&serde_json::json!(["temples", "tea ceremony"]))
    );
    let lodging = itinerary
        .get("lodging")
        .expect("arguments should contain the doubly nested lodging object");
    assert_eq!(
        lodging.get("name").and_then(Value::as_str),
        Some("Sakura Inn")
    );
    assert_eq!(lodging.get("rooms").and_then(Value::as_u64), Some(2));
}

pub(crate) async fn run_nested_tool_args_nonstreaming(builder: AgentBuilder) {
    use rig::tool::Tool as _;
    let agent = builder
        .preamble(NESTED_ARGS_PREAMBLE)
        .tool(PlanTrip)
        .max_turns(4)
        .build();
    let mut history = Vec::<Message>::new();
    let result = agent
        .chat(NESTED_ARGS_PROMPT, &mut history)
        .await
        .expect("nested-args tool chat should succeed")
        .output();
    assert!(
        result.contains("SAKURA-77"),
        "final answer should repeat the tool's confirmation code, got {result:?}"
    );
    let arguments = history
        .iter()
        .find_map(|message| match message {
            Message::Assistant(rig_core::message::AssistantMessage { content, .. }) => {
                content.iter().find_map(|item| match item {
                    AssistantContent::ToolCall(tc) if tc.function.name == PlanTrip::NAME => {
                        Some(tc.function.arguments_value())
                    }
                    _ => None,
                })
            }
            _ => None,
        })
        .expect("chat history should record the plan_trip tool call");
    assert_expected_plan_trip_arguments(&arguments);
}

// ---------------------------------------------------------------------------
// Corpus breadth helpers (shared by gemini & openai corpus_breadth.rs)
// ---------------------------------------------------------------------------

pub(crate) const CORPUS_ADD_PROMPT: &str =
    "Use the add tool to add 17 and 25, then reply with just the number.";
pub(crate) const CORPUS_STRUCTURED_OUTPUT_PROMPT: &str =
    "Return a concise event object for a local Rust meetup in Seattle.";
pub(crate) const CORPUS_ESSAY_PROMPT: &str =
    "Write four paragraphs about the history of the Rust programming language.";
pub(crate) const CORPUS_READY_PROMPT: &str = "Reply with the single word: ready.";

pub(crate) fn assert_corpus_event(output: &str) {
    let object: Value =
        serde_json::from_str(output).unwrap_or_else(|_| panic!("the schema's object: {output}"));
    assert!(
        object["title"].is_string() && object["summary"].is_string(),
        "{object}"
    );
}

pub(crate) async fn corpus_stream_final_output(
    stream: &mut rig::wasm_compat::WasmBoxedStream<
        'static,
        std::result::Result<rig::agent::MultiTurnStreamItem, rig::completion::PromptError>,
    >,
) -> std::result::Result<String, String> {
    let mut output = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(rig::agent::MultiTurnStreamItem::FinalResponse(r)) => output = Some(r.output()),
            Ok(_) => {}
            Err(rig::completion::PromptError::Cancelled { reason, .. }) => return Err(reason),
            Err(other) => panic!("the stream yields: {other:?}"),
        }
    }
    Ok(output.expect("a final response"))
}

pub(crate) fn corpus_host_bus(
    model: impl Into<DynModel<Completion>>,
    notes: bool,
    embed: Option<DynModel<Embedding>>,
) -> (rig::handlers::Handlers, rig::effect::HandlerKey) {
    let handlers = rig::handlers::Handlers::default();
    let model_key = rig::effect::HandlerKey::from("golden/model:default");
    handlers
        .register_erased(
            model_key.clone(),
            rig::serve::ErasedHandler::new(rig::serve::adapters::ModelAdapter::new(
                "default",
                model.into(),
            )),
        )
        .expect("a fresh key");
    if notes {
        handlers
            .register_erased(
                rig::effect::HandlerKey::from(crate::goldens::NOTE_KEY),
                rig::serve::ErasedHandler::new(crate::goldens::NoteTaker),
            )
            .expect("a fresh key");
    }
    if let Some(embed_model) = embed {
        handlers
            .register_erased(
                rig::effect::HandlerKey::from(crate::goldens::EMBED_KEY),
                rig::serve::ErasedHandler::new(rig::serve::adapters::ModelAdapter::new(
                    "host",
                    embed_model,
                )),
            )
            .expect("a fresh key");
    }
    (handlers, model_key)
}

pub(crate) async fn run_corpus_output_mode_streamed(
    model: impl Into<DynModel<Completion>>,
    mode: rig::run::OutputMode,
    check_events_kept: bool,
    golden: &str,
) {
    use rig_cassette::agent::AgentReplayExt as _;
    let recorder = rig_cassette::effect_log::EffectLogRecorder::keeping_stream_events();
    let agent = AgentBuilder::new(model)
        .name("golden")
        .preamble(BASIC_PREAMBLE)
        .temperature(0.0)
        .output_schema_raw(crate::goldens::event_schema())
        .output_mode(mode)
        .record_to(recorder.clone())
        .build();
    let mut stream = agent.prompt(CORPUS_STRUCTURED_OUTPUT_PROMPT).stream();
    let output = corpus_stream_final_output(&mut stream)
        .await
        .expect("the run answers");
    drop(stream);
    assert_corpus_event(&output);
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [rig::effect::EffectFamily::Completion]
    );
    if check_events_kept {
        assert!(log.records[0].events.is_some(), "events are kept");
    }
    crate::goldens::golden_effects(golden, &log);
}

pub(crate) async fn run_corpus_text_delta_stop(
    model: impl Into<DynModel<Completion>>,
    golden: &str,
) {
    use rig_cassette::agent::AgentReplayExt as _;
    let recorder = rig_cassette::effect_log::EffectLogRecorder::keeping_stream_events();
    let agent = AgentBuilder::new(model)
        .name("golden")
        .preamble(BASIC_PREAMBLE)
        .temperature(0.0)
        .add_hook(crate::goldens::StopOnTextDelta)
        .record_to(recorder.clone())
        .build();
    let mut stream = agent.prompt(CORPUS_ESSAY_PROMPT).stream();
    let reason = corpus_stream_final_output(&mut stream)
        .await
        .expect_err("the hook stops the run");
    drop(stream);
    for _ in 0..64 {
        tokio::task::yield_now().await;
    }
    assert_eq!(reason, crate::goldens::STOP_ON_TEXT_DELTA);
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [rig::effect::EffectFamily::Completion]
    );
    assert_eq!(
        log.records[0].outcome.as_ref().err().map(|r| r.kind),
        Some(rig::error::ErrorKind::Cancelled),
        "{:?}",
        log.records[0].outcome
    );
    crate::goldens::golden_effects(golden, &log);
}

pub(crate) async fn run_corpus_tool_dispatch_cancelled(
    model: impl Into<DynModel<Completion>>,
    golden: &str,
) {
    use rig_cassette::agent::AgentReplayExt as _;
    let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
    let agent = AgentBuilder::new(model)
        .name("golden")
        .preamble(crate::support::TOOLS_PREAMBLE)
        .temperature(0.0)
        .tool(Adder)
        .add_hook(crate::goldens::CancelAddDispatch)
        .record_to(recorder.clone())
        .build();
    let error = agent
        .prompt(CORPUS_ADD_PROMPT)
        .max_turns(3)
        .await
        .expect_err("the hook stops the run");
    assert!(
        matches!(&error, rig::completion::PromptError::Cancelled { reason, .. } if reason == crate::goldens::CANCEL_ADD_DISPATCH),
        "{error:?}"
    );
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [rig::effect::EffectFamily::Completion]
    );
    crate::goldens::golden_effects(golden, &log);
}

pub(crate) async fn run_corpus_custom_at_outcome(
    model: impl Into<DynModel<Completion>>,
    golden: &str,
) {
    use rig_cassette::agent::AgentReplayExt as _;
    let (handlers, model_key) = corpus_host_bus(model, true, None);
    let recorder = rig::cassette::effect_log::EffectLogRecorder::new();
    handlers.record_to(recorder.clone());
    let agent = AgentBuilder::over_handlers(handlers.clone(), "golden", model_key)
        .name("golden")
        .preamble(crate::support::TOOLS_PREAMBLE)
        .temperature(0.0)
        .tool(Adder)
        .add_hook(crate::goldens::NoteAtOutcome)
        .build();
    let output = agent
        .prompt(CORPUS_ADD_PROMPT)
        .max_turns(3)
        .await
        .expect("the agent answers")
        .output();
    assert!(output.contains("42"), "{output}");
    let log = agent.stamp(recorder.take());
    drop(agent);
    assert_eq!(
        crate::goldens::families(&log),
        [
            rig::effect::EffectFamily::Completion,
            rig::effect::EffectFamily::Tool,
            rig::effect::EffectFamily::Custom,
            rig::effect::EffectFamily::Completion
        ]
    );
    crate::goldens::golden_effects(golden, &log);
}

#[derive(Debug, Deserialize, JsonSchema)]
struct StructuredReleasePlan {
    lane: String,
    checks: StructuredChecks,
    risk: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct StructuredChecks {
    compile: bool,
    replay: bool,
}

pub fn assert_chat_raw_response_metadata(
    response: &rig::completion::CompletionResponse,
    check_id_eq: bool,
    check_groq_timings: bool,
) {
    let raw = &response.raw;
    assert_nonempty_response(raw["id"].as_str().unwrap_or_default());
    if check_id_eq {
        assert_eq!(response.response_id(), raw["id"].as_str());
    }
    assert_nonempty_response(raw["model"].as_str().unwrap_or_default());
    if let Some(fp) = raw
        .get("system_fingerprint")
        .and_then(serde_json::Value::as_str)
    {
        assert_nonempty_response(fp);
    }
    let choices = raw["choices"].as_array().expect("raw choices");
    assert!(
        !choices.is_empty()
            && choices
                .iter()
                .all(|c| c["finish_reason"].as_str().is_some_and(|r| !r.is_empty())),
        "raw choices should preserve finish reasons"
    );
    assert!(response.usage.input_tokens.is_some_and(|n| n > 0));
    let raw_usage = &raw["usage"];
    if check_groq_timings || check_id_eq {
        assert!(raw_usage.is_object(), "raw response should preserve usage");
        if let Some(completion_tokens) = raw_usage["completion_tokens"].as_u64() {
            assert_eq!(response.usage.output_tokens, Some(completion_tokens));
        }
        assert_eq!(
            response.usage.total_tokens,
            raw_usage["total_tokens"].as_u64()
        );
    } else {
        assert!(response.usage.output_tokens.is_some_and(|n| n > 0));
    }
    if check_groq_timings {
        if let Some(qt) = raw_usage["queue_time"].as_f64() {
            assert!(qt >= 0.0);
        }
        if let Some(tt) = raw_usage["total_time"].as_f64() {
            assert!(tt >= 0.0);
        }
    }
}

pub async fn run_raw_stream_complex_tool_call_deltas(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    project: &str,
    decorate: impl FnOnce(CompletionRequest) -> CompletionRequest,
) -> Result<()> {
    use crate::matrix::agent_tool_sessions::InspectManifest;
    use rig::tool::Tool;
    let model: rig_core::DynModel<rig_core::operation::Completion> = model.into();
    let tool = InspectManifest::default();
    let request = decorate(
        CompletionRequest::new(format!(
            "Call inspect_manifest exactly once for project {project} with critical=true, retries=2, \
             steps [{{name: plan, weight: 1}}, {{name: verify, weight: 2}}], and note `streamed nested JSON`. \
             Do not write normal text before the tool call."
        ))
        .preamble("Use the requested tool call and no prose before it.")
        .tool(rig::tool::tool_definition(&tool))
        .tool_choice(ToolChoice::Required),
    );
    let observation = crate::support::collect_raw_stream_observation(model.stream(request)?).await;
    crate::support::assert_raw_stream_tool_call_arguments_are_objects(
        &observation,
        &[InspectManifest::NAME],
    );
    let tool_call = observation
        .tool_calls
        .iter()
        .find(|tc| tc.function.name == InspectManifest::NAME)
        .ok_or_else(|| anyhow::anyhow!("raw stream should emit inspect_manifest"))?;
    anyhow::ensure!(tool_call.function.arguments["project"] == project);
    anyhow::ensure!(tool_call.function.arguments["flags"]["critical"] == true);
    anyhow::ensure!(
        tool_call.function.arguments["steps"]
            .as_array()
            .map(Vec::len)
            == Some(2)
    );
    Ok(())
}

pub async fn run_tool_choice_contract(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    none_model: Option<rig_core::DynModel<rig_core::operation::Completion>>,
    include_auto: bool,
    decorate: impl Fn(CompletionRequest) -> CompletionRequest,
) -> Result<()> {
    use crate::support::{AlphaSignal, BetaSignal, assistant_text_response};
    use rig::tool::Tool;
    let model: rig_core::DynModel<rig_core::operation::Completion> = model.into();
    if include_auto {
        let auto = model
            .call(decorate(
                CompletionRequest::new(
                    "Call lookup_harbor_label exactly once with an empty object.",
                )
                .tool(rig::tool::tool_definition(&AlphaSignal))
                .tool_choice(ToolChoice::Auto),
            ))
            .await?;
        anyhow::ensure!(
            auto.choice.iter().any(|c| matches!(
                c,
                AssistantContent::ToolCall(tc)
                    if tc.function.name == AlphaSignal::NAME && tc.function.arguments_value() == serde_json::json!({})
            )),
            "auto tool choice should allow lookup_harbor_label"
        );
    }
    let required = model
        .call(decorate(
            CompletionRequest::new(
                "Call lookup_harbor_label exactly once with an empty object and do not answer in prose.",
            )
            .tool(rig::tool::tool_definition(&AlphaSignal))
            .tool_choice(ToolChoice::Required),
        ))
        .await?;
    anyhow::ensure!(
        required.choice.iter().any(|c| matches!(
            c,
            AssistantContent::ToolCall(tc)
                if tc.function.name == AlphaSignal::NAME && tc.function.arguments_value() == serde_json::json!({})
        )),
        "required tool choice should force lookup_harbor_label"
    );
    let specific = model
        .call(decorate(
            CompletionRequest::new(
                "Call the orchard-label tool exactly once with an empty object and do not call any other tool.",
            )
            .tool(rig::tool::tool_definition(&AlphaSignal))
            .tool(rig::tool::tool_definition(&BetaSignal))
            .tool_choice(ToolChoice::Specific {
                function_names: vec![rig_core::message::ToolName::new(BetaSignal::NAME).expect("tool name")],
            }),
        ))
        .await?;
    let specific_calls: Vec<&str> = specific
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(tc) => Some(tc.function.name.as_str()),
            _ => None,
        })
        .collect();
    anyhow::ensure!(
        specific_calls == vec![BetaSignal::NAME],
        "specific tool choice should force only lookup_orchard_label, saw {specific_calls:?}"
    );
    let none_target = none_model.as_ref().unwrap_or(&model);
    let none = none_target
        .call(decorate(
            CompletionRequest::new(
                "Do not call tools. Reply with exactly this phrase: no-tool-answer",
            )
            .tool(rig::tool::tool_definition(&AlphaSignal))
            .tool_choice(ToolChoice::None),
        ))
        .await?;
    let none_text = assistant_text_response(&none.choice)
        .ok_or_else(|| anyhow::anyhow!("ToolChoice::None response should contain text"))?;
    crate::support::assert_contains_all_case_insensitive(&none_text, &["no-tool-answer"]);
    anyhow::ensure!(
        none.choice
            .iter()
            .all(|c| !matches!(c, AssistantContent::ToolCall(_))),
        "ToolChoice::None should not surface tool calls"
    );
    Ok(())
}

pub async fn run_json_object_release_plan(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    decorate: impl FnOnce(CompletionRequest) -> CompletionRequest,
    check: impl FnOnce(&rig::completion::CompletionResponse),
) -> Result<()> {
    let model: rig_core::DynModel<rig_core::operation::Completion> = model.into();
    let request = decorate(
        CompletionRequest::new(
            "Return a JSON object with release lane canary, risk low, and checks compile=true and replay=true.",
        )
        .preamble("Return only valid JSON. No markdown.")
        .additional_params(serde_json::json!({"response_format": { "type": "json_object" }})),
    );
    let response = model.call(request).await?;
    let text = crate::support::assistant_text_response(&response.choice)
        .ok_or_else(|| anyhow::anyhow!("JSON response should contain text"))?;
    let plan: serde_json::Value = serde_json::from_str(&text)?;
    crate::support::assert_contains_all_case_insensitive(
        &plan.to_string(),
        &["canary", "low", "compile", "replay"],
    );
    check(&response);
    Ok(())
}

pub async fn run_json_schema_release_plan(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    max_tokens: Option<u64>,
    check: impl FnOnce(&rig::completion::CompletionResponse),
) -> Result<()> {
    let model: rig_core::DynModel<rig_core::operation::Completion> = model.into();
    let mut request = CompletionRequest::new(
        "Return lane=canary, risk=low, checks.compile=true, and checks.replay=true.",
    )
    .preamble("Return only the requested structured object.")
    .output_schema(schemars::schema_for!(StructuredReleasePlan));
    if let Some(max) = max_tokens {
        request = request.max_tokens(max);
    }
    let response = model.call(request).await?;
    let text = crate::support::assistant_text_response(&response.choice)
        .ok_or_else(|| anyhow::anyhow!("structured response should contain text"))?;
    let plan: StructuredReleasePlan = serde_json::from_str(&text)?;
    anyhow::ensure!(plan.lane.eq_ignore_ascii_case("canary"));
    anyhow::ensure!(plan.risk.eq_ignore_ascii_case("low"));
    anyhow::ensure!(plan.checks.compile);
    anyhow::ensure!(plan.checks.replay);
    check(&response);
    Ok(())
}

#[derive(Debug, Deserialize, JsonSchema, serde::Serialize)]
pub struct Conditions {
    pub temperature_f: f64,
    pub humidity_pct: u8,
    pub description: String,
}

#[derive(Debug, Deserialize, JsonSchema, serde::Serialize)]
pub struct WeatherForecast {
    pub city: String,
    pub current: Conditions,
}

pub fn assert_weather_forecast(forecast: &WeatherForecast, expected_city: &[&str]) {
    assert_nonempty_response(&forecast.city);
    crate::support::assert_contains_any_case_insensitive(&forecast.city, expected_city);
    assert_nonempty_response(&forecast.current.description);
    assert!(forecast.current.temperature_f.is_finite());
    assert!((-100.0..=150.0).contains(&forecast.current.temperature_f));
    assert!(forecast.current.humidity_pct <= 100);
}

pub async fn run_structured_output_smoke(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
) {
    let response: crate::support::SmokeStructuredOutput = rig::AgentBuilder::new(model.into())
        .build()
        .prompt_typed(crate::support::STRUCTURED_OUTPUT_PROMPT)
        .await
        .expect("structured output prompt should succeed")
        .output;
    crate::support::assert_smoke_structured_output(&response);
}

pub async fn run_weather_prompt_typed_and_output_schema(
    model1: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    model2: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
) {
    const PREAMBLE: &str =
        "You are a helpful weather assistant. Respond with realistic weather data.";
    let agent = rig::AgentBuilder::new(model1.into())
        .preamble(PREAMBLE)
        .build();
    let forecast: WeatherForecast = agent
        .prompt_typed("What's the weather forecast for New York City today?")
        .await
        .expect("prompt_typed should succeed")
        .output;
    assert_weather_forecast(&forecast, &["new york", "nyc"]);
    let extended = agent
        .prompt_typed::<WeatherForecast>("What's the weather forecast for Los Angeles?")
        .await
        .expect("extended prompt_typed should succeed");
    assert_weather_forecast(&extended.output, &["los angeles", "la"]);
    assert!(extended.usage.total_tokens.is_some_and(|n| n > 0));
    let agent_with_schema = rig::AgentBuilder::new(model2.into())
        .preamble(PREAMBLE)
        .output_schema::<WeatherForecast>()
        .build();
    let response = agent_with_schema
        .prompt("What's the weather forecast for Chicago?")
        .await
        .expect("output schema prompt should succeed")
        .output();
    let parsed: WeatherForecast =
        rig_agent::test_utils::decode_structured_output("output_schema_weather", &response)
            .expect("schema response should deserialize");
    assert_weather_forecast(&parsed, &["chicago"]);
}

pub fn assert_recorded_wire_finish_reason(provider: &str, scenario: &str, expected: &str) {
    let reasons: Vec<String> = crate::cassettes::recorded_interaction_bodies(provider, scenario)
        .into_iter()
        .filter_map(|(_, response)| {
            response
                .lines()
                .map(|line| line.strip_prefix("data: ").unwrap_or(line).trim())
                .filter(|line| !line.is_empty() && *line != "[DONE]")
                .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                .find_map(|json| {
                    json.get("choices")?.as_array()?.iter().find_map(|choice| {
                        choice
                            .get("finish_reason")
                            .and_then(serde_json::Value::as_str)
                            .map(ToOwned::to_owned)
                    })
                })
        })
        .collect();
    assert!(
        reasons.contains(&expected.to_owned()),
        "cassette {scenario} no longer records `{expected}` finish reason (recorded: {reasons:?})"
    );
}

pub fn assert_recorded_request_cap(provider: &str, scenario: &str, expected: u64) {
    let caps: Vec<u64> = crate::cassettes::recorded_interaction_bodies(provider, scenario)
        .into_iter()
        .filter_map(|(request, _)| serde_json::from_str::<serde_json::Value>(&request).ok())
        .filter_map(|body| {
            body.get("max_tokens")
                .or_else(|| body.get("max_completion_tokens"))
                .and_then(serde_json::Value::as_u64)
        })
        .collect();
    assert!(
        caps.contains(&expected),
        "cassette {scenario} no longer records a request with cap {expected} (recorded: {caps:?})"
    );
}

pub fn tool_call_names(choice: &[AssistantContent]) -> Vec<String> {
    choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(tc) => Some(tc.function.name.to_string()),
            _ => None,
        })
        .collect()
}

pub async fn run_specific_multiple_functions_allowed_tools(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
) {
    use crate::support::{Adder, AlphaSignal, Subtract, TOOLS_PREAMBLE};
    use rig::tool::Tool;
    let model: rig_core::DynModel<rig_core::operation::Completion> = model.into();
    let request = CompletionRequest::new("What is 2 plus 3? Use exactly one tool.")
        .preamble(TOOLS_PREAMBLE.to_string())
        .tool(rig::tool::tool_definition(&Adder))
        .tool(rig::tool::tool_definition(&Subtract))
        .tool(rig::tool::tool_definition(&AlphaSignal))
        .tool_choice(ToolChoice::Specific {
            function_names: vec![
                rig_core::tool::tool_name::<Adder>(),
                rig_core::tool::tool_name::<Subtract>(),
            ],
        });
    let response = model.call(request).await.expect("allowed-tools completion");
    let names = tool_call_names(&response.choice);
    assert!(!names.is_empty(), "allowed_tools must force a tool call");
    assert!(
        names
            .iter()
            .all(|n| n == Adder::NAME || n == Subtract::NAME)
    );
    assert!(names.iter().any(|n| n == Adder::NAME));
}

pub async fn final_stream_output(
    stream: &mut rig::wasm_compat::WasmBoxedStream<
        'static,
        std::result::Result<rig::agent::MultiTurnStreamItem, rig::completion::PromptError>,
    >,
) -> String {
    use futures::StreamExt;
    let mut output = None;
    while let Some(item) = stream.next().await {
        if let rig::agent::MultiTurnStreamItem::FinalResponse(response) =
            item.expect("the stream yields")
        {
            output = Some(response.output());
        }
    }
    output.expect("a final response")
}

pub async fn run_corpus_delta_baseline(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    golden: &str,
) {
    use rig::effect::EffectFamily;
    use rig_cassette::agent::AgentReplayExt;
    let recorder = rig_cassette::effect_log::EffectLogRecorder::keeping_stream_events();
    let agent = rig::AgentBuilder::new(model.into())
        .name("golden")
        .preamble(crate::support::TOOLS_PREAMBLE)
        .temperature(0.0)
        .tool(crate::support::Adder)
        .record_to(recorder.clone())
        .build();
    let mut stream = agent
        .prompt("Use the add tool to add 17 and 25, then reply with just the number.")
        .max_turns(3)
        .stream();
    let output = final_stream_output(&mut stream).await;
    drop(stream);
    assert!(output.contains("42"), "{output}");
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [
            EffectFamily::Completion,
            EffectFamily::Tool,
            EffectFamily::Completion
        ]
    );
    let events = log.records[0].events.as_ref().expect("events are kept");
    assert!(
        events
            .events()
            .any(|e| matches!(e, rig::streaming::StreamEvent::Arguments { .. }))
    );
    crate::goldens::golden_effects(golden, &log);
}

pub fn retrieved_ids(log: &rig::cassette::effect_log::EffectLog) -> Vec<Vec<String>> {
    use rig::effect::{Answered, RetrievedDocuments};
    log.records
        .iter()
        .filter_map(|r| match &r.outcome {
            Ok(Answered::Documents(RetrievedDocuments::Scored(docs))) => {
                Some(docs.iter().map(|(_, id, _)| id.clone()).collect())
            }
            Ok(Answered::Documents(RetrievedDocuments::Ids(ids))) => {
                Some(ids.iter().map(|(_, id)| id.clone()).collect())
            }
            _ => None,
        })
        .collect()
}

pub fn retrieved_texts(log: &rig::cassette::effect_log::EffectLog) -> Vec<String> {
    use rig::effect::{Answered, RetrievedDocuments};
    log.records
        .iter()
        .filter_map(|r| match &r.outcome {
            Ok(Answered::Documents(RetrievedDocuments::Scored(docs))) => Some(
                docs.iter()
                    .map(|(_, _, v)| v.to_string())
                    .collect::<Vec<_>>()
                    .join(" | "),
            ),
            _ => None,
        })
        .collect()
}

pub fn retrieve_kinds(log: &rig::cassette::effect_log::EffectLog) -> Vec<&'static str> {
    use rig::effect::{EffectKind, RetrieveQuery};
    log.records
        .iter()
        .filter_map(|r| match &r.kind {
            EffectKind::Retrieve {
                query: RetrieveQuery::TopN { .. },
            } => Some("top_n"),
            EffectKind::Retrieve {
                query: RetrieveQuery::TopNIds { .. },
            } => Some("top_n_ids"),
            _ => None,
        })
        .collect()
}

pub async fn run_corpus_dynamic_context(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    embedding: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
    docs: &[&str],
    n: usize,
    streamed: bool,
    golden: &str,
    extra: impl FnOnce(&rig::cassette::effect_log::EffectLog),
) {
    use rig::effect::EffectFamily;
    use rig_cassette::agent::AgentReplayExt;
    let index = crate::goldens::facts_index(embedding.into(), docs).await;
    let recorder = if streamed {
        rig_cassette::effect_log::EffectLogRecorder::keeping_stream_events()
    } else {
        rig_cassette::effect_log::EffectLogRecorder::new()
    };
    let agent = rig::AgentBuilder::new(model.into())
        .name("golden")
        .preamble(crate::support::BASIC_PREAMBLE)
        .temperature(0.0)
        .dynamic_context(n, index)
        .record_to(recorder.clone())
        .build();
    let output = if streamed {
        let mut stream = agent.prompt(crate::goldens::FACT_PROMPT).stream();
        let out = final_stream_output(&mut stream).await;
        drop(stream);
        out
    } else {
        agent
            .prompt(crate::goldens::FACT_PROMPT)
            .await
            .expect("answers")
            .output()
    };
    assert!(!output.is_empty());
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [EffectFamily::Retrieve, EffectFamily::Completion]
    );
    if streamed {
        assert!(log.records[1].events.is_some(), "events are kept");
    }
    extra(&log);
    crate::goldens::golden_effects(golden, &log);
}

pub async fn run_corpus_retrieved_tools(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    embedding: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
    streamed: bool,
    golden: &str,
    extra: impl FnOnce(&rig::cassette::effect_log::EffectLog),
) {
    use rig::effect::EffectFamily;
    use rig_cassette::agent::AgentReplayExt;
    let toolset = crate::goldens::retrievable_toolset();
    let index = crate::goldens::tool_index(embedding.into(), &toolset).await;
    let recorder = if streamed {
        rig_cassette::effect_log::EffectLogRecorder::keeping_stream_events()
    } else {
        rig_cassette::effect_log::EffectLogRecorder::new()
    };
    let agent = rig::AgentBuilder::new(model.into())
        .name("golden")
        .preamble(crate::goldens::RETRIEVED_TOOLS_PREAMBLE)
        .temperature(0.0)
        .retrieved_tools(1, index, toolset)
        .record_to(recorder.clone())
        .build();
    let output = if streamed {
        let mut stream = agent
            .prompt(crate::goldens::SUBTRACT_PROMPT)
            .max_turns(3)
            .stream();
        let out = final_stream_output(&mut stream).await;
        drop(stream);
        out
    } else {
        agent
            .prompt(crate::goldens::SUBTRACT_PROMPT)
            .max_turns(3)
            .await
            .expect("answers")
            .output()
    };
    assert!(output.contains("42"), "{output}");
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [
            EffectFamily::Retrieve,
            EffectFamily::Completion,
            EffectFamily::Tool,
            EffectFamily::Retrieve,
            EffectFamily::Completion
        ]
    );
    if streamed {
        assert!(log.records[1].events.is_some(), "events are kept");
    }
    extra(&log);
    crate::goldens::golden_effects(golden, &log);
}

pub async fn run_corpus_context_and_tools(
    model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    emb1: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
    emb2: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
    golden: &str,
    check_kinds: bool,
) {
    use rig::effect::EffectFamily;
    use rig_cassette::agent::AgentReplayExt;
    let facts = crate::goldens::facts_index(emb1.into(), &crate::goldens::FACTS).await;
    let toolset = crate::goldens::retrievable_toolset();
    let tools = crate::goldens::tool_index(emb2.into(), &toolset).await;
    let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
    let agent = rig::AgentBuilder::new(model.into())
        .name("golden")
        .preamble(crate::goldens::RETRIEVED_TOOLS_PREAMBLE)
        .temperature(0.0)
        .dynamic_context(1, facts)
        .retrieved_tools(1, tools, toolset)
        .record_to(recorder.clone())
        .build();
    let response = agent
        .prompt(crate::goldens::SUBTRACT_PROMPT)
        .max_turns(3)
        .await
        .expect("answers");
    assert!(response.output().contains("42"), "{}", response.output());
    let log = agent.stamp(recorder.take());
    assert_eq!(
        crate::goldens::families(&log),
        [
            EffectFamily::Retrieve,
            EffectFamily::Retrieve,
            EffectFamily::Completion,
            EffectFamily::Tool,
            EffectFamily::Retrieve,
            EffectFamily::Retrieve,
            EffectFamily::Completion
        ]
    );
    if check_kinds {
        assert_eq!(
            retrieve_kinds(&log),
            ["top_n", "top_n_ids", "top_n", "top_n_ids"]
        );
    }
    crate::goldens::golden_effects(golden, &log);
}

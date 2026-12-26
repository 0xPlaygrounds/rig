# Models

Clients, request options, limits, and changing the model of a run.

## Clients

Each provider has a client type or a module function. `completion(id)` gives a model.

```rust,no_run
use rig::providers::{anthropic, deepseek, gemini, ollama, openai};

fn clients() -> Result<(), Box<dyn std::error::Error>> {
    let gpt = openai::OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let claude =
        anthropic::Anthropic::new("sk-ant-...").completion(anthropic::completion::CLAUDE_OPUS_5_6);
    let gemini = gemini::Gemini::from_env()?.completion("gemini-3-flash-preview");
    // A vendor with an OpenAI-shaped API has a function that returns an `OpenAI` client.
    let deepseek = deepseek::from_env()?.completion("deepseek-chat");
    let local = ollama::Ollama::new().completion("qwen3");

    // `erase()` gives one type for any provider.
    let models = [
        gpt.erase(),
        claude.erase(),
        gemini.erase(),
        deepseek.erase(),
        local.erase(),
    ];
    println!("{} models", models.len());
    Ok(())
}
```

`from_env()` fails at run time when the key is missing. Model ids are plain strings and age faster
than the crate, so keep the id in one constant or one setting.

For another server that speaks the OpenAI API, set the base URL. Most of them have only Chat
Completions, and rig's default for the OpenAI client is the Responses API, so set the route too:

```rust,no_run
use rig::prelude::*;
use rig::providers::openai::{OpenAIConfig, Route};

fn gateway() -> Agent {
    let client = OpenAIConfig::new("unused")
        .with_base_url("http://localhost:8000/v1")
        .with_route(Route::Chat)
        .client();
    AgentBuilder::new(client.completion("my-model")).build()
}
```

## Options

The same setters work on the builder and on one run. A run's value wins and does not change the
agent.

```rust,no_run
use rig::completion::{CacheRetention, Effort, PromptError};
use rig::prelude::*;
use rig::providers::anthropic::{self, Anthropic};

async fn review(diff: &str) -> Result<String, Box<dyn std::error::Error>> {
    let model = Anthropic::from_env()?.completion(anthropic::completion::CLAUDE_OPUS_5_6);
    let agent = AgentBuilder::new(model)
        .preamble("Review the diff. List only defects.")
        .reasoning(Effort::High)
        .cache(CacheRetention::Short)
        .build();
    let response: Result<_, PromptError> = agent.prompt(diff).reasoning(Effort::Medium).await;
    Ok(response?.output())
}
```

Prefer these setters to `additional_params(json)`. rig maps them to each provider's own fields and
refuses one the model cannot take before it sends anything.

Rules by model family, as rig's catalog states them:

| Family | Rule |
|---|---|
| Claude Opus from 4.7, Sonnet from 5, Haiku from 5.5, every Fable | takes no `temperature` or `top_p` |
| Claude Opus from 5.5, Sonnet from 5.6, every Fable | cannot turn reasoning off |
| Claude Opus and Sonnet from 5.5, Fable from 5.1 | refuse a forced tool (`ToolChoice::Required` or `Specific`) with a 400 |
| Claude Haiku 4.5 | takes a token budget, not an `Effort` |
| Claude, all | has no `Effort::Minimal` |
| Claude ids newer than rig's catalog | need `.max_tokens(n)`. For a listed id leave it unset: rig sends the model's published limit, and thinking counts towards it |
| GPT-6 | takes a `temperature` only with `.reasoning(Reasoning::Off)`, which not every GPT-6 model accepts |

rig checks the catalog only when the request sets a generation option such as `reasoning`, `cache`
or `top_p`. A `temperature` alone, a forced tool, and any `temperature` for
Claude Haiku 5.5 are sent as they are, and the provider answers. Before
you ship a configuration, `model.check(&request)` lists what rig would refuse and sends nothing.

```rust
use rig::catalog::Catalog;
use rig::completion::{CheckError, CompletionRequest, Effort};
use rig::providers::registry::ConnectOptions;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `connect_with` takes a `vendor/model` reference, for a model named in settings.
    let options = ConnectOptions::new().api_key("unused");
    let model = Catalog::builtin().connect_with("anthropic/claude-opus-5-6", options)?;

    let request = CompletionRequest::new("hi")
        .temperature(0.2)
        .reasoning(Effort::High);
    let Err(CheckError::Unsupported(refused)) = model.check(&request) else {
        return Err("expected a refusal".into());
    };
    let names: Vec<_> = refused
        .iter()
        .map(|refusal| refusal.option.as_ref())
        .collect();
    assert_eq!(names, ["temperature"]);
    Ok(())
}
```

When users choose the model, add `.on_unsupported(OnUnsupported::Ignore)`. rig then drops an option
the model cannot take and logs a warning.

## Limits, retries, fallbacks

By default rig sends each request once. Add layers to a model. Their order in the code does not
matter.

```rust,no_run
use std::time::Duration;

use rig::driver::{Deadline, DynModel, Fallback, PermitPool, RetryPolicy};
use rig::operation::Completion;
use rig::providers::anthropic::{self, Anthropic};
use rig::providers::openai::{self, OpenAI};

fn resilient() -> Result<DynModel<Completion>, Box<dyn std::error::Error>> {
    let backup = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let model = Anthropic::from_env()?
        .completion(anthropic::completion::CLAUDE_SONNET_5_6)
        .layer(PermitPool::new(8)) // at most 8 requests at once, across all clones
        .layer(RetryPolicy::new(2)) // rate limits, overload, transport errors and timeouts
        .layer(Fallback::to([backup]))
        .layer(Deadline::total(Duration::from_secs(120))); // waiting, retries and reading
    Ok(model)
}
```

A retry waits as long as the provider asked. A streamed reply is retried only before its first item.
These layers never run a tool twice, because they work on one model request. A fallback model sees
the whole request, including the user's data, so pick one that may.

## Changing the model

| Scope | Call |
|---|---|
| One run | `agent.prompt(p).using_model_value(model)`, or `.using_model("label")` for one added with `.model_route("label", model)` |
| This agent from now on | `agent.set_model(model)` |
| Each request of a run | a hook with `on_model_select` that returns `HookAction::select("label")` |

## Usage

`response.usage` covers the whole run and `response.completion_calls` has one entry per request.
Every counter is an `Option`: `None` means the provider did not report it.

## Images and other media

```rust,no_run
use rig::message::{ImageMediaType, Message, UserContent};
use rig::prelude::*;

async fn describe(agent: &Agent, png_base64: &str) -> Result<String, PromptError> {
    let message = Message::User {
        content: vec![
            UserContent::text("What is in this image?"),
            UserContent::image_base64(png_base64, Some(ImageMediaType::PNG), None),
        ],
    };
    Ok(agent.prompt(message).await?.output())
}
```

rig replaces media that a model cannot read with a placeholder text and sends the request anyway.
Test the model and the media type together.

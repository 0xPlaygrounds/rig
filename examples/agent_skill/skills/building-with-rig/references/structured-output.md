# Structured output

Getting a Rust type back.

| Situation | Call |
|---|---|
| One request, no tools | `model.extract::<T>(input)` |
| The model may need several tries, or few-shot context | `AgentBuilder::new(model).extractor::<T>()`, then `.extract(text)` |
| An agent with tools answers in a type | `agent.prompt_typed::<T>(input)` |
| Every answer of an agent has one schema | `.output_schema::<T>()` on the builder |

`T` derives `Deserialize` and `JsonSchema`.

```rust
use rig::prelude::*;
use rig::schemars::{self, JsonSchema};
use rig::test_utils::MockTurn;
use serde::Deserialize;

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Mood {
    Positive,
    Negative,
    Neutral,
}

#[derive(Deserialize, JsonSchema)]
struct Review {
    /// The mood of the whole text.
    mood: Mood,
    /// The product name as written. Leave it out when the text names none.
    product: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([MockTurn::text(r#"{ "mood": "positive" }"#)]);
    let review = model.extract::<Review>("I love it.").await?.output;
    assert_eq!(review.mood, Mood::Positive);
    assert!(review.product.is_none());
    Ok(())
}
```

## How they differ

- `model.extract` asks for the provider's native schema output, once. It does not correct a wrong
  answer.
- `prompt_typed` also uses native output, but inside the agent loop. An answer that misses the
  schema is sent back once by default (`max_output_retries`) while the turn budget allows.
- `extractor` offers a `submit` tool and forces it. On a model the catalog marks as refusing a
  forced tool, rig drops the force. `.retries(n)` repeats a failed attempt from the start.

`.retries(n)` on a typed run repeats the whole run, tools included. Leave it at 0 when a tool has
side effects.

## Errors

`StructuredOutputError` has three variants:

- `Prompt(PromptError)`: the run failed. `PromptError::OutputSchemaMismatch` holds the answer and
  the `problems` found in it.
- `Deserialization { output, error }`: the answer fits the schema but not the type, for example
  because of a custom deserializer.
- `EmptyResponse`: there was no answer to parse.

If extraction keeps failing, look for a required field the text does not contain before you change
the model.

## Schemas a model can fill

- Use `Option<T>` for anything the text may not contain. A required field makes the model invent
  a value.
- Use an enum for a fixed set of choices. A `String` label comes back in many spellings.
- Document each field with `///`. The model reads these comments.
- Keep the type flat and small. Two passes over small types beat one over a deep type.

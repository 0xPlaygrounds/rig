# rig-typesafeai

Experimental TypeSafe Jev judgments for Rig. Enable the root `rig` feature
`typesafeai` to use `rig::typesafeai`, or depend on this crate and pair it with a
Rig HTTP transport explicitly. It uses Rig's `Operation`, `Wire`, `Model`, and
shared driver.
There are no Jev derive macros or schema-generation traits.

## One structure for questions and answers

Implement `Query` on a generic named struct. Its associated `Output` replaces
question fields with their answer types while preserving their names and layout.
This example requires the `reqwest` feature and `JEV_TOKEN`.

```rust,no_run
use rig_core::error::ProviderError;
use rig_typesafeai::{Answer, Evaluate, Jev, Predicate, PredicateAnswer, Query, Question};

// The fields are declared once, for both questions and answers.
struct Assessment<R, V> {
    ready: R,
    needs_review: V,
}

impl<R: Query, V: Query> Query for Assessment<R, V> {
    type Output = Assessment<R::Output, V::Output>;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.ready.collect(Some("ready"), out)?;
        self.needs_review.collect(Some("needs_review"), out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (ready, rest) = self.ready.decode(answers)?;
        let (needs_review, rest) = self.needs_review.decode(rest)?;
        Ok((Assessment { ready, needs_review }, rest))
    }
}

async fn assess(
    state: &str,
) -> Result<Assessment<PredicateAnswer, PredicateAnswer>, Box<dyn std::error::Error>> {
    let query = Assessment {
        ready: Predicate::new("Is this ready to ship?")?,
        needs_review: Predicate::new("Does this need human review?")?,
    };
    let jev = Jev::from_env()?.evaluation();
    Ok(jev.evaluate(&state, &query).await?.answers)
}
```

Decode in collection order, passing the remaining slice to the next field.
This query can also run on a model built with `OpenAI::decisions(...)`.
See [triage](../../examples/typesafeai_triage/src/main.rs) for a complete example
using `Choice`, `Score`, and `Predicate` in the same generic struct. Its query
and answer forms are concrete instantiations of one type, with no type erasure.

## Question builders

- `Choice::new(instructions, [(variant, description), ...])` returns
  `ChoiceAnswer<T>` on evaluation. Values implement `Serialize`,
  `DeserializeOwned`, and `Ord`; their Serde representation must be a string or
  boolean and must round-trip. Jev uses string keys, so `true` and `"true"`
  cannot be alternatives in the same Jev question.
- `Score::new(instructions, [(level, description), ...])` returns
  `ScoreAnswer<L>` with enum-keyed probabilities. **Array order** determines
  numeric positions, independently of enum discriminants and `Ord`.
  Evaluation requires `L: Ord + Clone` and the WASM-compatible transport bounds.
- `DynamicScore::new(instructions, descriptions)` returns `DynamicScoreAnswer`
  with numeric indices and a legend when rubric identities are runtime-defined.
- `Predicate::new(instructions)` returns `PredicateAnswer`, the probability of
  yes (serialized as Jev's `noul` primitive on the wire). `.criteria(yes, no)?`
  accepts structured descriptions for both outcomes on Jev. Omit criteria
  for OpenAI Decisions.

Fixed arrays check choice counts (2–255) and score counts (2–10) at compile time.
`try_from_iter` constructors check runtime collections and reject duplicate
labels or levels. Builders accept serializable descriptions, including structs,
JSON objects, arrays, strings, and null. Jev accepts any non-null JSON state,
not `DecisionInput::Messages`.

Jev requires a unique, nonempty ID for every question.
`BTreeMap<String, Q>` implements `Query` for `Q: Query`, and `.named("ready")?`
gives a standalone question an ID. `.join(other)` flattens two query objects;
`.map(...)` projects validated answers. Empty or duplicate IDs and missing or
unexpected response IDs are rejected at the evaluation boundary.
For a fully runtime-defined question set, use `DynamicQuery::new(definitions)?`.
Its output is explicitly `BTreeMap<String, Answer>`; construction validates
the definitions and evaluation validates the provider's answers.

`JevConfig::from_env()` reads `JEV_TOKEN` without loading a secrets file.
Use `.model(...)` to override `jev-latest` and `.connect(http)` to supply your
own transport. Apply deadline and retry policies with `.evaluation().layer(...)`.
A serialized `JevConfig` stores no
credential; set it again with `JevConfig::with_token(...)` after loading.

To reach Jev through OpenRouter, pass an OpenRouter key and set the endpoint
to `https://openrouter.ai/api/v1/systemone`. `JevConfig::provider(...)` then
sends OpenRouter's routing preferences, such as zero data retention, beside
the model.

Questions share state but cannot consume each other's answers in one request.
Confidence measures concentration, not correctness. Keep distributions and put
threshold policy in application code. Validation preserves the provider's values,
including bounded hundredth-rounding error; it does not silently renormalize them.

`types::Response` retains the original `answers` JSON, including repeated keys.
For `call` and `evaluate`, Jev instead decodes the response object directly.
It rejects empty answer IDs and repeated IDs, probability labels or legend keys.
It checks distribution totals, winning choices and score means, and reads
score keys as consecutive zero-based indices.
The shared `Decide` fold aligns answers with the request and checks numeric
bounds, alternatives and legend contents. Unknown top-level fields are returned
in `DecisionResponse::extra`. Missing or malformed usage counters stay absent.

For a bounded, sensitive copy of the original JSON, set `DecisionRequest::source_limit`
in bytes or call `jev.evaluation().evaluate_with_sources(&state, query, limit)`.
The latter returns sources through `result.sources()` in collected question order,
not Jev object order or the order of a mapped output. `sources.read::<T>(i)`
decodes just that original answer. Retention is disabled by default. An oversized
reply still yields its ordinary result without sources.

To inspect a rejected reply, set `request.source_limit` and call
`let (result, rejected) = jev.evaluation().inspect(request).await;`.
If decoding or validation rejects the selected HTTP success reply within the
limit, `rejected` contains its exact document, even for malformed JSON, but no
answer rows. Treat the bytes as sensitive. On success, read sources from
`response.answers.sources()` instead.

Jev never returns non-success HTTP bodies as decision sources. For all call
paths, these errors omit the original body, headers and request ID. They keep
the status, failure classification and in-memory retry hint.

## Examples and verification

Run the interactive console from the repository root with `JEV_TOKEN` already
exported:

```sh
cargo run -p typesafeai_chat
```

Add `-- --agent` for `gpt-5.6-sol` replies using `OPENAI_API_KEY`. The default
mode uses Jev alone and displays decisions plus deterministic next actions.
Both modes support `/reset`, `/quit`, and conversational history.

- [Interactive chat](../../examples/typesafeai_chat): named generic query structs and
  batched judgments over conversation state.
- [Mixed triage](../../examples/typesafeai_triage): all three primitives in one call.

`cargo test -p rig-typesafeai` replays the [triage fixture](fixtures/triage.json)
against a local mock and checks the request JSON and typed answers. Separate
tests exercise invalid responses.

Protocol sources: [API](https://docs.typesafe.ai/api),
[Choice](https://docs.typesafe.ai/primitives/choice),
[Score](https://docs.typesafe.ai/primitives/score),
[Noul](https://docs.typesafe.ai/primitives/noul).

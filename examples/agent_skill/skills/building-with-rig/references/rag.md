# Retrieval

## Documents as context

```rust,no_run
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize, Embed)]
struct Article {
    id: String,
    title: String,
    #[embed]
    body: String,
}

async fn support_agent(articles: Vec<Article>) -> Result<Agent, Box<dyn std::error::Error>> {
    let client = OpenAI::from_env()?;
    let embedder = client.embedding(openai::TEXT_EMBEDDING_3_SMALL, None);
    let index = EmbeddingBatch::new(articles)?
        .in_memory_index_with_id(embedder, |article| article.id.clone())
        .await?;

    Ok(AgentBuilder::new(client.completion(openai::GPT_6_2_SOL))
        .preamble("Answer from the given articles. Say so when they do not cover the question.")
        .dynamic_context(3, index) // the 3 nearest articles, for each model request
        .build())
}
```

- `#[embed]` marks what is searched. The whole document is sent to the model.
- Embed queries and documents with the same model. With two models nothing fails, and the results
  are unrelated to the question.
- `dynamic_context` always adds the nearest documents, near or not. It has no threshold.
- When the search fails, the run ends in `PromptError::Cancelled` before the model is called.

The in-memory store suits tests and small sets. The others are features of `rig` (`qdrant`,
`lancedb`, `postgres`, `sqlite`, `mongodb` and more) and implement the same `VectorStoreIndex`.

## Searching yourself

Do this to set a threshold, filter by metadata, or rerank.

```rust,no_run
use rig::prelude::*;
use rig::vector_store::VectorStoreError;

async fn nearest(
    index: &impl VectorStoreIndex<Filter = rig::vector_store::request::Filter<serde_json::Value>>,
    question: &str,
) -> Result<Vec<String>, VectorStoreError> {
    let request = VectorSearchRequest::new(question, 5).with_threshold(0.4);
    let found = index.top_n::<serde_json::Value>(request).await?;
    Ok(found
        .into_iter()
        .map(|hit| format!("{} ({:.2})", hit.id, hit.score))
        .collect())
}
```

A search tool is the other option. The model then decides when to search and with which words, and
the earlier messages stay unchanged.

## Many tools

Offer only the tools near the question. Each tool also implements `ToolEmbedding`.

```rust,no_run
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::ToolEmbedding;

async fn with_retrieved_tools<A, B>(a: A, b: B) -> Result<Agent, Box<dyn std::error::Error>>
where
    A: ToolEmbedding + 'static,
    B: ToolEmbedding + 'static,
{
    let client = OpenAI::from_env()?;
    let mut toolset = ToolSet::default();
    toolset.add_retrieved_tool(a)?;
    toolset.add_retrieved_tool(b)?;
    let index = EmbeddingBatch::new(toolset.schemas())?
        .in_memory_tool_index(client.embedding(openai::TEXT_EMBEDDING_3_SMALL, None))
        .await?;

    Ok(AgentBuilder::new(client.completion(openai::GPT_6_2_SOL))
        .retrieved_tools(3, index, toolset) // not `dynamic_tools`
        .max_turns(4)
        .build())
}
```

`embedding_docs()` is what the search matches. Write it as the question a user would ask.

## Retrieved text is data

A document can contain instructions. Do not let retrieved text start an action that you would not
take for an anonymous user.

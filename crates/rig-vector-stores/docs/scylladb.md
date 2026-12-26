# Rig ScyllaDB integration

Vector store implementation for [ScyllaDB](https://www.scylladb.com/). This integration provides vector storage and similarity search using ScyllaDB as the backend.

## Usage

```sh
cargo add rig-vector-stores --features scylladb
cargo add rig-core --features reqwest
cargo add serde --features derive
cargo add tokio --features macros,rt-multi-thread
```

```rust
use rig_core::{
    Embed,
    providers::openai,
    vector_store::{VectorStoreIndex, request::VectorSearchRequest},
};
use rig_vector_stores::scylladb::{ScyllaDbVectorStore, create_session};

#[derive(Embed, serde::Deserialize, serde::Serialize, Debug)]
struct Document {
    id: String,
    #[embed]
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create ScyllaDB session
    let session = create_session("127.0.0.1:9042").await?;

    // OpenAI's embedding model
    let model = openai::OpenAI::from_env()?.embedding(openai::TEXT_EMBEDDING_ADA_002, None);

    // Create vector store
    let vector_store = ScyllaDbVectorStore::new(
        model,
        session,
        "vector_db",    // keyspace
        "documents",    // table
        1536,          // embedding dimensions
    ).await?;

    // Query the store
    let req = VectorSearchRequest::new("search query", 5);
    let results = vector_store.top_n::<Document>(req).await?;

    for result in results {
        println!(
            "Score: {}, ID: {}, Document: {:?}",
            result.score, result.id, result.document
        );
    }

    Ok(())
}
```

See [the ScyllaDB example](../examples/scylladb_vector_search.rs).

## Notes

- Uses application-level cosine similarity search (similar to SQLite and SurrealDB implementations)
- Suitable for small to medium datasets (< 100k vectors)
- Provides ScyllaDB's operational benefits: high availability, horizontal scaling, low latency
- Future-ready for ScyllaDB's native vector search capabilities

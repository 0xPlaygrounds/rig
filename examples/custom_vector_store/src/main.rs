//! Example: Implementing a custom vector store backend
//!
//! This demonstrates how to implement `VectorStoreIndex` for any
//! vector database. Use this as a template for your own backend.
use redis::{
    AsyncCommands, Client,
    aio::MultiplexedConnection,
    vector_sets::{VAddOptions, VSimOptions, VectorAddInput, VectorSimilaritySearchInput},
};
use rig::{
    operation::Embedding,
    prelude::*,
    providers::openai::{self, OpenAI},
    vector_store::{
        VectorSearchIdResult, VectorSearchRequest, VectorSearchResult, VectorStoreError,
        VectorStoreIndex, request::Filter,
    },
    wasm_compat::WasmCompatSend,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

// This is the struct representing our vector store backend, over any
// embedding model: the model is erased once at construction.
struct RedisVectorStore {
    conn: MultiplexedConnection,
    key: String,
    embedding_model: DynModel<Embedding>,
}

impl RedisVectorStore {
    async fn new(
        redis_url: &str,
        key: &str,
        embedding_model: impl Into<DynModel<Embedding>>,
    ) -> Result<Self, redis::RedisError> {
        let client = Client::open(redis_url)?;

        Ok(Self {
            conn: client.get_multiplexed_async_connection().await?,
            key: key.to_string(),
            embedding_model: embedding_model.into(),
        })
    }

    // Add a single document
    async fn add_document<T: Serialize>(
        &mut self,
        id: &str,
        content: &str,
        metadata: &T,
    ) -> Result<(), VectorStoreError> {
        // Get the embedding vector for your content
        let embedding = self
            .embedding_model
            .embed_text(content)
            .await
            .map_err(VectorStoreError::EmbeddingError)?;

        // Convert it to Vec<f32> for Redis
        let vec_f32: Vec<f32> = embedding.vec.iter().map(|&x| x as f32).collect();

        // Serialize metadata as JSON
        let attrs = serde_json::to_value(metadata)
            .map_err(|e| VectorStoreError::DatastoreError(Box::new(e)))?;

        let _: bool = self
            .conn
            .vadd_options(
                &self.key,
                VectorAddInput::Fp32(&vec_f32),
                id,
                &VAddOptions::default().set_attributes(attrs),
            )
            .await
            .map_err(|e| VectorStoreError::DatastoreError(Box::new(e)))?;

        Ok(())
    }
}

impl VectorStoreIndex for RedisVectorStore {
    // This example does not translate metadata filters to Redis expressions.
    type Filter = Filter<serde_json::Value>;

    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        let results = self.top_n_ids(req).await?;
        let mut output = Vec::with_capacity(results.len());
        for VectorSearchIdResult { id, score } in results {
            let attrs: Option<String> = self
                .conn
                .clone()
                .vgetattr(&self.key, &id)
                .await
                .map_err(|e| VectorStoreError::DatastoreError(Box::new(e)))?;

            let metadata = serde_json::from_str(attrs.as_deref().unwrap_or("{}"))
                .map_err(VectorStoreError::datastore)?;
            output.push(VectorSearchResult::new(score, id, metadata));
        }

        Ok(output)
    }

    async fn top_n_ids(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        if req.filter().is_some() || req.threshold().is_some() {
            return Err(VectorStoreError::datastore(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "this Redis example does not support filters or thresholds",
            )));
        }
        let vec_f32 = req.embed_f32(&self.embedding_model).await?;
        let opts = VSimOptions::default()
            .set_count(req.samples() as usize)
            .set_with_scores(true);

        let results: Vec<(String, f64)> = self
            .conn
            .clone()
            .vsim_options(
                &self.key,
                VectorSimilaritySearchInput::Fp32(&vec_f32),
                &opts,
            )
            .await
            .map_err(|e| VectorStoreError::DatastoreError(Box::new(e)))?;

        Ok(results
            .into_iter()
            .map(|(id, score)| VectorSearchIdResult { score, id })
            .collect())
    }
}

/// Our content
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Document {
    title: String,
    content: String,
}

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    // Initialize the OpenAI embeddings provider from the environment
    let openai_client = OpenAI::from_env()?;
    // Pair the embedding wire with the transport
    let embedding_model = openai_client.embedding(openai::TEXT_EMBEDDING_ADA_002, None);

    // Create the Redis vector store
    let mut store =
        RedisVectorStore::new("redis://127.0.0.1:6379", "test_vectors", embedding_model).await?;

    // Sample documents to index
    let documents = [
        Document {
            title: "Rust Programming".to_string(),
            content: "Rust is a systems programming language focused on safety and performance."
                .to_string(),
        },
        Document {
            title: "Haskell Programming".to_string(),
            content: "Haskell is a functional programming language known for its category theory informed abstractions"
                .to_string(),
        },
        Document {
            title: "OCaml Programming".into(),
            content: "OCaml is a functional programming language primarily concerned with pragmatism and systems programming.".into()
        },
        Document {
            title: "Machine Learning".to_string(),
            content: "Machine learning is a subset of AI that enables systems to learn from data."
                .to_string(),
        },
    ];

    // Add documents to the vector store
    println!("Adding documents to Redis vector store...");
    for (i, doc) in documents.iter().enumerate() {
        store
            .add_document(&format!("doc_{i}"), &doc.content, doc)
            .await?;
        println!("  Added: '{}'", doc.title);
    }

    // Query the vector store
    let query = "What programming language is best for systems programming?";
    println!("\nQuery: '{query}'");

    // Create a query
    let req = VectorSearchRequest::new(query, 2);

    // Execute the query
    let results = store.top_n::<Document>(req).await?;

    println!("\nResults:");
    for result in results {
        println!(
            "  [{:.4}] {} - '{}'",
            result.score, result.id, result.document.title
        );
    }

    Ok(())
}

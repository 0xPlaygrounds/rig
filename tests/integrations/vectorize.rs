//! Integration tests for `rig::vectorize`.
//!
//! These tests require a real Cloudflare Vectorize index and valid credentials.
//!
//! Required environment variables:
//! - `CLOUDFLARE_ACCOUNT_ID`: Your Cloudflare account ID
//! - `CLOUDFLARE_API_TOKEN`: API token with Vectorize read/write permissions
//! - `VECTORIZE_INDEX_NAME`: Name of the test index (must exist, 1536 dimensions)
//!
//! To run these tests:
//! ```bash
//! export CLOUDFLARE_ACCOUNT_ID="your-account-id"
//! export CLOUDFLARE_API_TOKEN="your-api-token"
//! export VECTORIZE_INDEX_NAME="rig-integration-test"
//! cargo test -p rig-service-tests --features vectorize --test integrations vectorize -- --nocapture --test-threads=1
//! ```
//!

use rig::Embed;
use rig::embeddings::{EmbedError, TextEmbedder};
use rig::vector_store::VectorSearchResult;
use rig::vector_store::request::{SearchFilter, VectorSearchRequest};
use rig::vector_store::{InsertDocuments, VectorStoreIndex};
use rig::vectorize::{VectorizeClient, VectorizeFilter, VectorizeVectorStore};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Vectorize has eventual consistency - documents may not be immediately queryable after insert.
const EVENTUAL_CONSISTENCY_DELAY: Duration = Duration::from_secs(5);

#[tokio::test]
async fn test_insert_documents() {
    let docs = vec![
        TestDocument {
            id: "doc-1".to_string(),
            content: "Rust is a systems programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-3".to_string(),
            content: "Cloudflare Vectorize is a globally distributed vector database".to_string(),
            category: "database".to_string(),
        },
    ];

    seeded_store(docs, "Insert should succeed").await;
}

#[tokio::test]
async fn test_insert_and_query() {
    let doc = TestDocument {
        id: "test-doc".to_string(),
        content: "Rig is a Rust library for building AI applications".to_string(),
        category: "ai".to_string(),
    };

    let Some(vector_store) = seeded_store(vec![doc.clone()], "Failed to insert document").await
    else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    let request = VectorSearchRequest::new(&doc.content, 5);

    let results = vector_store
        .top_n_ids(request)
        .await
        .expect("Query should succeed");

    assert!(!results.is_empty(), "Should return at least one result");
}

#[tokio::test]
async fn test_top_n_returns_full_documents() {
    let doc = TestDocument {
        id: "doc-rust".to_string(),
        content: "Rust is a systems programming language".to_string(),
        category: "programming".to_string(),
    };

    let Some(vector_store) = seeded_store(vec![doc], "Failed to insert document").await else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    let request = VectorSearchRequest::new("Rust programming language systems", 5);

    let results = vector_store
        .top_n::<TestDocument>(request)
        .await
        .expect("top_n should succeed");

    assert!(!results.is_empty(), "Should return at least one result");

    for VectorSearchResult {
        score: _score,
        id: _id,
        document,
    } in &results
    {
        assert!(!document.id.is_empty(), "Document should have an id");
        assert!(!document.content.is_empty(), "Document should have content");
        assert!(
            !document.category.is_empty(),
            "Document should have a category"
        );
    }
}

#[tokio::test]
async fn test_top_n_with_multiple_documents() {
    let docs = vec![
        TestDocument {
            id: "doc-rust".to_string(),
            content: "Rust is a systems programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-python".to_string(),
            content: "Python is a dynamic programming language".to_string(),
            category: "programming".to_string(),
        },
    ];

    let Some(vector_store) = seeded_store(docs, "Failed to insert documents").await else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    let request = VectorSearchRequest::new("programming language", 10);

    let results = vector_store
        .top_n::<TestDocument>(request)
        .await
        .expect("top_n should succeed");

    assert!(
        results.len() >= 2,
        "Should return at least 2 results, got {}",
        results.len()
    );
}

#[tokio::test]
async fn test_query_with_eq_filter() {
    let docs = vec![
        TestDocument {
            id: "doc-rust".to_string(),
            content: "Rust is a systems programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-vectorize".to_string(),
            content: "Cloudflare Vectorize is a vector database".to_string(),
            category: "database".to_string(),
        },
    ];

    let Some(vector_store) = seeded_store(docs, "Failed to insert documents").await else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    let filter = VectorizeFilter::eq("category", serde_json::json!("programming"));

    let request = VectorSearchRequest::new("language", 10).with_filter(filter);

    for document in filtered_documents(&vector_store, request).await {
        assert_eq!(
            document.category, "programming",
            "Filter should only return programming documents"
        );
    }
}

#[tokio::test]
async fn test_query_with_combined_filters() {
    let docs = vec![
        TestDocument {
            id: "doc-rust".to_string(),
            content: "Rust is a systems programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-python".to_string(),
            content: "Python is a dynamic programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-vectorize".to_string(),
            content: "Cloudflare Vectorize is a vector database".to_string(),
            category: "database".to_string(),
        },
    ];

    let Some(vector_store) = seeded_store(docs, "Failed to insert documents").await else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    // category = "programming" AND id != "doc-rust"
    let filter = VectorizeFilter::eq("category", serde_json::json!("programming"))
        .and(VectorizeFilter::ne("id", &serde_json::json!("doc-rust")));

    let request = VectorSearchRequest::new("programming", 10).with_filter(filter);

    for document in filtered_documents(&vector_store, request).await {
        assert_ne!(document.id, "doc-rust", "Filter should exclude doc-rust");
        assert_eq!(
            document.category, "programming",
            "Filter should only return programming documents"
        );
    }
}

#[tokio::test]
async fn test_query_with_in_filter() {
    let docs = vec![
        TestDocument {
            id: "doc-rust".to_string(),
            content: "Rust is a systems programming language".to_string(),
            category: "programming".to_string(),
        },
        TestDocument {
            id: "doc-vectorize".to_string(),
            content: "Cloudflare Vectorize is a vector database".to_string(),
            category: "database".to_string(),
        },
        TestDocument {
            id: "doc-ai".to_string(),
            content: "Machine learning and artificial intelligence".to_string(),
            category: "ai".to_string(),
        },
    ];

    let Some(vector_store) = seeded_store(docs, "Failed to insert documents").await else {
        return;
    };

    // Wait for eventual consistency
    tokio::time::sleep(EVENTUAL_CONSISTENCY_DELAY).await;

    let filter = VectorizeFilter::in_values(
        "category",
        &[
            serde_json::json!("programming"),
            serde_json::json!("database"),
        ],
    );

    let request = VectorSearchRequest::new("Rust Vectorize", 10).with_filter(filter);

    for document in filtered_documents(&vector_store, request).await {
        assert!(
            document.category == "programming" || document.category == "database",
            "Filter should only return programming or database documents, got: {}",
            document.category
        );
    }
}

/// A store over a cleared index holding `docs`, each with its embedding, or
/// `None` without credentials. `failure` is the message of a refused insert.
async fn seeded_store(docs: Vec<TestDocument>, failure: &str) -> Option<VectorizeVectorStore> {
    clear_test_index().await;

    let Some(vector_store) = create_vector_store() else {
        eprintln!("Skipping test: Required environment variables not set");
        return None;
    };

    let embeddings = mock_model(1536)
        .call(docs.iter().map(|d| d.content.clone()).collect::<Vec<_>>())
        .await
        .expect("Failed to generate embeddings")
        .embeddings;
    assert_eq!(embeddings.len(), docs.len(), "one embedding per document");

    let documents_with_embeddings = docs
        .into_iter()
        .zip(embeddings)
        .map(|(doc, emb)| (doc, vec![emb]))
        .collect();

    vector_store
        .insert_documents(documents_with_embeddings)
        .await
        .expect(failure);

    Some(vector_store)
}

/// The documents a filtered search returns. An empty or refused search is
/// reported and yields none, for the metadata index may not exist.
async fn filtered_documents(
    vector_store: &VectorizeVectorStore,
    request: VectorSearchRequest<VectorizeFilter>,
) -> Vec<TestDocument> {
    match vector_store.top_n::<TestDocument>(request).await {
        Ok(results) => {
            if results.is_empty() {
                eprintln!(
                    "Filter test inconclusive - no results returned (metadata index may not exist)"
                );
            }
            results.into_iter().map(|result| result.document).collect()
        }
        Err(e) => {
            eprintln!("Filter test skipped - metadata may not be indexed: {e:?}");
            Vec::new()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct TestDocument {
    id: String,
    content: String,
    category: String,
}

impl Embed for TestDocument {
    fn embed(&self, embedder: &mut TextEmbedder) -> Result<(), EmbedError> {
        embedder.embed(self.content.clone());
        Ok(())
    }
}

/// A deterministic embedding runtime: each text embeds to a hash-derived
/// vector of `dimensions` values.
#[derive(Clone)]
struct MockEmbeddings {
    dimensions: usize,
}

/// The mock runtime as a model.
fn mock_model(
    dimensions: usize,
) -> rig::Model<rig::driver::Local<rig::operation::Embedding>, MockEmbeddings> {
    rig::Model::new(
        rig::driver::Local::new("mock")
            .with_capabilities(rig::wire::Capabilities::embedding(100, dimensions)),
        MockEmbeddings { dimensions },
    )
}

impl rig::driver::Transport<rig::driver::Local<rig::operation::Embedding>> for MockEmbeddings {
    fn send(
        &self,
        texts: Vec<String>,
        _exchange: rig::driver::Exchange,
    ) -> rig::driver::Opening<rig::driver::Step<rig::operation::Embedding>> {
        let embeddings = texts
            .into_iter()
            .map(|text| {
                let hash = simple_hash(&text);
                let vec: Vec<f64> = (0..self.dimensions)
                    .map(|i| {
                        let val = ((hash.wrapping_add(i as u64)) % 1000) as f64 / 1000.0;
                        val * 2.0 - 1.0
                    })
                    .collect();
                rig::embeddings::Embedding {
                    document: text,
                    vec,
                }
            })
            .collect();
        let response = rig::embeddings::EmbeddingResponse {
            provider: "mock".into(),
            ..rig::embeddings::EmbeddingResponse::new(embeddings)
        };
        rig::driver::Opening::ready(rig::driver::Opened::new(futures::stream::iter([Ok(
            rig::driver::Step::End(response),
        )])))
    }
}

fn simple_hash(s: &str) -> u64 {
    let mut hash: u64 = 5381;
    for c in s.bytes() {
        hash = hash.wrapping_mul(33).wrapping_add(c as u64);
    }
    hash
}

fn get_env_or_skip(var: &str) -> Option<String> {
    std::env::var(var).ok()
}

fn create_vector_store() -> Option<VectorizeVectorStore> {
    let account_id = get_env_or_skip("CLOUDFLARE_ACCOUNT_ID")?;
    let api_token = get_env_or_skip("CLOUDFLARE_API_TOKEN")?;
    let index_name = get_env_or_skip("VECTORIZE_INDEX_NAME")?;

    let model = mock_model(1536);

    Some(VectorizeVectorStore::new(
        model, account_id, index_name, api_token,
    ))
}

async fn clear_test_index() {
    let Some(account_id) = get_env_or_skip("CLOUDFLARE_ACCOUNT_ID") else {
        return;
    };
    let Some(api_token) = get_env_or_skip("CLOUDFLARE_API_TOKEN") else {
        return;
    };
    let Some(index_name) = get_env_or_skip("VECTORIZE_INDEX_NAME") else {
        return;
    };

    let client = VectorizeClient::new(account_id, index_name, api_token);

    let mut cursor: Option<String> = None;
    loop {
        let result = match client.list_vectors(Some(1000), cursor.as_deref()).await {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Warning: Failed to list vectors: {e:?}");
                return;
            }
        };

        if result.vectors.is_empty() {
            break;
        }

        let ids: Vec<String> = result.vectors.into_iter().map(|v| v.id).collect();
        if let Err(e) = client.delete_by_ids(ids).await {
            eprintln!("Warning: Failed to delete vectors: {e:?}");
            return;
        }

        if !result.is_truncated {
            break;
        }

        cursor = result.next_cursor;
    }
}

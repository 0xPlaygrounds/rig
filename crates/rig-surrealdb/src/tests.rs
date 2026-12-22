use super::{CreateRecord, Mem, SurrealDistanceFunction, SurrealSearchFilter, SurrealVectorStore};
use rig_core::{
    embeddings::Embedding,
    vector_store::{
        VectorStoreIndex,
        request::{DynamicSearchFilter, Filter, SearchFilter, VectorSearchRequest},
    },
};
use serde_json::json;
use surrealdb::Surreal;

/// A deterministic embedding runtime: every text embeds to three zeros.
#[derive(Clone)]
struct MockEmbeddingModel;

impl MockEmbeddingModel {
    fn model() -> rig_core::Model<rig_core::driver::Local<rig_core::operation::Embedding>, Self> {
        rig_core::Model::new(
            rig_core::driver::Local::new("mock")
                .with_capabilities(rig_core::wire::Capabilities::embedding(4, 3)),
            Self,
        )
    }
}

impl rig_core::driver::Transport<rig_core::driver::Local<rig_core::operation::Embedding>>
    for MockEmbeddingModel
{
    fn send(
        &self,
        texts: Vec<String>,
        _exchange: rig_core::driver::Exchange,
    ) -> rig_core::driver::Opening<rig_core::driver::Step<rig_core::operation::Embedding>> {
        let response = rig_core::embeddings::EmbeddingResponse {
            provider: "mock".into(),
            ..rig_core::embeddings::EmbeddingResponse::new(
                texts
                    .into_iter()
                    .map(|text| Embedding {
                        document: text,
                        vec: vec![0.0, 0.0, 0.0],
                    })
                    .collect(),
            )
        };
        rig_core::driver::Opening::ready(rig_core::driver::Opened::new(futures::stream::iter([
            Ok(rig_core::driver::Step::End(response)),
        ])))
    }
}

#[allow(clippy::panic)]
#[test]
fn filter_from_json_preserves_nested_values() {
    let filter = match SurrealSearchFilter::from_dynamic_filter(Filter::Eq(
        "metadata".to_string(),
        json!({
            "name": "rig",
            "flags": { "native": true },
            "tags": ["surreal", "json"]
        }),
    )) {
        Ok(filter) => filter,
        Err(err) => panic!("unexpected surreal filter conversion failure: {err}"),
    };

    let sql = filter.to_string();

    assert!(sql.starts_with("metadata = {"));
    assert!(sql.contains("name: 'rig'"));
    assert!(sql.contains("flags: { native: true }"));
    assert!(sql.contains("tags: ['surreal', 'json']"));
}

#[allow(clippy::panic)]
#[tokio::test]
async fn surreal_vector_store_supports_type_erased_queries() {
    fn assert_dyn<T: VectorStoreIndex + Send + Sync + 'static>(_: T) {}

    let surreal = match Surreal::new::<Mem>(()).await {
        Ok(surreal) => surreal,
        Err(err) => panic!("failed to create in-memory surreal client: {err}"),
    };
    let vector_store = SurrealVectorStore::with_defaults(MockEmbeddingModel::model(), surreal);

    assert_dyn(vector_store);
}

/// A filter decides which records come back, whatever operators it joins,
/// and never widens what the threshold lets through.
#[allow(clippy::panic_in_result_fn, clippy::indexing_slicing)]
#[tokio::test]
async fn a_search_returns_only_the_records_its_filter_matches() -> anyhow::Result<()> {
    let surreal = Surreal::new::<Mem>(()).await?;
    surreal.use_ns("test").use_db("test").await?;
    // The mock embeds a query to zeros, so a record's distance is its length.
    for (text, length) in [("a", 1.0), ("b", 2.0), ("it's", 3.0)] {
        let record = CreateRecord {
            document: json!({ "text": text }).to_string(),
            embedded_text: text.to_owned(),
            embedding: vec![length, 0.0, 0.0],
        };
        let created: Option<CreateRecord> = surreal.create("documents").content(record).await?;
        assert!(created.is_some());
    }
    let model = MockEmbeddingModel::model();
    let store = SurrealVectorStore::new(model, surreal, None, SurrealDistanceFunction::Euclidean);
    let text = |text: &str| {
        let value = surrealdb::types::Value::from_t(text.to_owned());
        SurrealSearchFilter::eq("embedded_text", value)
    };
    for (filter, threshold, expected) in [
        (None, None, vec!["it's", "b", "a"]),
        (Some(text("a")), None, vec!["a"]),
        (Some(text("it's")), None, vec!["it's"]),
        (Some(text("missing")), None, vec![]),
        (Some(text("a").or(text("b"))), None, vec!["b", "a"]),
        // The threshold holds for each side of an `OR`.
        (Some(text("b").or(text("a"))), Some(1.5), vec!["b"]),
        (Some(text("a").not()), None, vec!["it's", "b"]),
    ] {
        let mut request = VectorSearchRequest::new("query", 10);
        if let Some(filter) = filter.clone() {
            request = request.with_filter(filter);
        }
        if let Some(threshold) = threshold {
            request = request.with_threshold(threshold);
        }
        let found = store.top_n::<serde_json::Value>(request.clone()).await?;
        let found: Vec<_> = found
            .iter()
            .filter_map(|found| found.document["text"].as_str())
            .collect();
        assert_eq!(found, expected, "{filter:?} {threshold:?}");
        let ids = store.top_n_ids(request).await?;
        assert_eq!(ids.len(), expected.len(), "{filter:?} {threshold:?}");
    }
    Ok(())
}

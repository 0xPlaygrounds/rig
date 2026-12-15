use std::sync::{Arc, Mutex};

use super::*;
use crate::vector_store::request::{DynamicSearchFilter, Filter};

struct TestIndex {
    queries: Arc<Mutex<Vec<String>>>,
}

#[derive(Clone)]
struct NativeFilter;

impl SearchFilter for NativeFilter {
    type Value = String;

    fn eq(_key: impl AsRef<str>, _value: Self::Value) -> Self {
        Self
    }

    fn gt(_key: impl AsRef<str>, _value: Self::Value) -> Self {
        Self
    }

    fn lt(_key: impl AsRef<str>, _value: Self::Value) -> Self {
        Self
    }

    fn and(self, _rhs: Self) -> Self {
        self
    }

    fn or(self, _rhs: Self) -> Self {
        self
    }
}

impl DynamicSearchFilter for NativeFilter {
    fn from_dynamic_filter(filter: Filter<serde_json::Value>) -> Result<Self, FilterError> {
        filter.try_interpret(|value| match value {
            Value::String(value) => Ok(value),
            other => Err(FilterError::Expected {
                expected: "string".to_owned(),
                got: other.to_string(),
            }),
        })
    }
}

struct NativeIndex;

impl VectorStoreIndex for NativeIndex {
    type Filter = NativeFilter;

    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        _req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        let document = serde_json::from_value(Value::Array(vec![Value::Null; 401]))?;
        Ok(vec![VectorSearchResult {
            score: 0.9,
            id: "doc-1".to_owned(),
            document,
        }])
    }

    async fn top_n_ids(
        &self,
        _req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        Ok(vec![VectorSearchIdResult {
            score: 0.9,
            id: "doc-1".to_owned(),
        }])
    }
}

impl VectorStoreIndex for TestIndex {
    type Filter = Filter<serde_json::Value>;

    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        self.queries
            .lock()
            .expect("query recorder lock")
            .push(req.query().to_string());
        let document = serde_json::from_value(json!({ "answer": 42 }))?;
        Ok(vec![VectorSearchResult {
            score: 0.9,
            id: "doc-1".to_string(),
            document,
        }])
    }

    async fn top_n_ids(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        Ok(vec![VectorSearchIdResult {
            score: 0.9,
            id: "doc-1".to_string(),
        }])
    }
}

#[tokio::test]
async fn vector_store_index_remains_a_tool() {
    let queries = Arc::new(Mutex::new(Vec::new()));
    let index = TestIndex {
        queries: queries.clone(),
    };
    let request = VectorSearchRequest::new("answer", 1);
    let output = Tool::call(&index, &mut ToolContext::default(), request)
        .await
        .expect("vector tool call should succeed");

    assert_eq!(<TestIndex as Tool>::NAME, "search_vector_store");
    assert_eq!(
        *queries.lock().expect("query recorder lock"),
        vec!["answer"]
    );
    assert_eq!(output.len(), 1);
    let result = output.first().expect("one vector result");
    assert_eq!(result.score, 0.9);
    assert_eq!(result.id, "doc-1");
    assert_eq!(result.document, json!({ "answer": 42 }));
    assert_eq!(
        serde_json::to_value(&output).expect("tool output serializes"),
        json!([{ "score": 0.9, "id": "doc-1", "document": { "answer": 42 } }]),
        "the tool output keeps its named-field JSON shape"
    );
}

#[tokio::test]
async fn dynamic_native_filter_preserves_backend_documents() {
    let request =
        VectorSearchRequest::new("answer", 1).with_filter(Filter::eq("tag", json!("example")));

    let outcome = crate::serve::serve_inline(
        &crate::serve::ErasedHandler::new(crate::serve::adapters::RetrieveAdapter::new(
            NativeIndex,
        )),
        crate::effect::EffectKind::Retrieve {
            query: crate::effect::RetrieveQuery::TopN { req: request },
        },
    )
    .await
    .expect("dynamic vector search should succeed");
    let crate::effect::Answered::Documents(crate::effect::RetrievedDocuments::Scored(results)) =
        outcome
    else {
        panic!("expected scored documents");
    };

    assert_eq!(results[0].2.as_array().map(Vec::len), Some(401));
}

#[test]
fn datastore_wraps_backend_errors() {
    let err = VectorStoreError::datastore(std::io::Error::other("db down"));
    assert!(matches!(err, VectorStoreError::DatastoreError(_)));
    assert_eq!(err.to_string(), "Datastore error: db down");
}

#[test]
fn only_document_results_run_the_decoder() {
    let mut calls = 0;
    let mut decode = || {
        calls += 1;
        Err(VectorStoreError::MissingIdError("malformed row".into()))
    };
    let id = VectorSearchIdResult::project(-0.5, "id".into(), &mut decode);
    assert_eq!(id.ok(), Some(VectorSearchIdResult::new(-0.5, "id".into())));
    assert!(VectorSearchResult::<()>::project(-0.5, "id".into(), decode).is_err());
    assert_eq!(calls, 1);
}

#[test]
fn only_document_searches_require_json_metadata() {
    let metadata = || Err(VectorStoreError::MissingIdError("missing metadata".into()));
    let ids = VectorSearchIdResult::project_json(0.5, "a".into(), metadata);
    assert!(ids.is_ok());
    let docs = VectorSearchResult::<Value>::project_json(0.5, "a".into(), metadata);
    assert!(
        matches!(docs, Err(VectorStoreError::MissingIdError(reason)) if reason == "missing metadata")
    );
    let invalid = VectorSearchResult::<String>::project_json(0.5, "a".into(), || Ok(Value::Null));
    assert!(matches!(invalid, Err(VectorStoreError::JsonError(_))));
}

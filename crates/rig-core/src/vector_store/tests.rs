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
    let request = VectorSearchRequest::builder()
        .query("answer")
        .samples(1)
        .build();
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
    let request = VectorSearchRequest::builder()
        .query("answer")
        .samples(1)
        .filter(Filter::eq("tag", json!("example")))
        .build();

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
fn search_vector_store_parameters_accepts_filter_and_keeps_samples_default() {
    use crate::message::{ToolCall, ToolFunction, ToolName};
    use crate::tool::feedback::arguments_refusal;

    let index = TestIndex {
        queries: Arc::new(Mutex::new(Vec::new())),
    };
    let schema = index.parameters();
    let samples_default = schema
        .get("properties")
        .and_then(|props| props.get("samples"))
        .and_then(|samples| samples.get("default"));
    assert_eq!(samples_default, Some(&json!(5)));

    let name = ToolName::new(<TestIndex as Tool>::NAME);
    assert!(name.is_ok(), "search_vector_store is a valid tool name");
    let Ok(name) = name else {
        return;
    };
    let filtered = ToolCall::from_wire(
        "call-1",
        ToolFunction::new(
            name.clone(),
            json!({
                "query": "answer",
                "samples": 1,
                "filter": { "eq": ["tag", "example"] }
            }),
        ),
    );
    assert_eq!(arguments_refusal(&schema, &filtered), None);

    let string_filtered = ToolCall::from_wire(
        "call-2",
        ToolFunction::new(
            name.clone(),
            json!({
                "query": "answer",
                "samples": 1,
                "filter": "tag = 'example'"
            }),
        ),
    );
    assert_eq!(arguments_refusal(&schema, &string_filtered), None);

    let unknown = ToolCall::from_wire(
        "call-3",
        ToolFunction::new(
            name,
            json!({
                "query": "answer",
                "samples": 1,
                "bogus": true
            }),
        ),
    );
    let refusal = arguments_refusal(&schema, &unknown);
    assert!(
        refusal.as_deref().is_some_and(|msg| msg.contains("bogus")),
        "expected refusal naming bogus, got {refusal:?}"
    );
}

#[test]
fn search_vector_store_strict_tools_omit_filter_while_non_strict_declares_it() {
    use crate::completion::{CompletionRequest, ToolDefinition};
    use crate::message::ToolName;
    use crate::providers::anthropic::{CLAUDE_SONNET_4_6, wire::AnthropicConfig};
    use crate::providers::deepseek::DEEPSEEK_V4_FLASH;
    use crate::providers::openai::{OpenAIConfig, wire::DEEPSEEK};
    use crate::wire::{Mode, Wire};

    let index = TestIndex {
        queries: Arc::new(Mutex::new(Vec::new())),
    };
    let name = ToolName::new(<TestIndex as Tool>::NAME);
    assert!(name.is_ok(), "search_vector_store is a valid tool name");
    let Ok(name) = name else {
        return;
    };
    let custom_name = ToolName::new("custom_search");
    assert!(custom_name.is_ok(), "custom_search is a valid tool name");
    let Ok(custom_name) = custom_name else {
        return;
    };
    let custom_schema = json!({
        "type": "object",
        "properties": {
            "context": {},
            "query": { "type": "string" }
        },
        "required": ["query"]
    });
    let tool = ToolDefinition::new(name, index.description(), index.parameters());
    let custom_tool = ToolDefinition::new(custom_name, "Custom search.", custom_schema.clone());
    let request = || {
        CompletionRequest::new("find relevant docs")
            .max_tokens(64)
            .tools(vec![tool.clone(), custom_tool.clone()])
    };

    // DeepSeek Chat: strict mode omits `filter` on `search_vector_store` and keeps
    // `strict: true`, while the custom tool falls back to its original schema with
    // `context`; non-strict mode declares `filter`.
    let deepseek = OpenAIConfig::with_key(&DEEPSEEK, "sk-test").chat(DEEPSEEK_V4_FLASH);
    let deepseek_strict_encoded = deepseek
        .clone()
        .with_strict_tools()
        .encode(request(), Mode::Unary);
    assert!(
        deepseek_strict_encoded.is_ok(),
        "strict DeepSeek request encodes"
    );
    let Ok(deepseek_strict_encoded) = deepseek_strict_encoded else {
        return;
    };
    let deepseek_strict = crate::test_utils::json_body(&deepseek_strict_encoded.request);
    assert_eq!(
        deepseek_strict.pointer("/tools/0/function/strict"),
        Some(&json!(true))
    );
    assert_eq!(
        deepseek_strict.pointer("/tools/0/function/parameters/properties/filter"),
        None
    );
    assert_eq!(
        deepseek_strict.pointer("/tools/0/function/parameters/required"),
        Some(&json!(["query", "samples", "threshold"]))
    );
    assert_eq!(
        deepseek_strict.pointer("/tools/0/function/parameters/additionalProperties"),
        Some(&json!(false))
    );
    assert_eq!(deepseek_strict.pointer("/tools/1/function/strict"), None);
    assert_eq!(
        deepseek_strict.pointer("/tools/1/function/parameters"),
        Some(&custom_schema)
    );

    let deepseek_plain_encoded = deepseek.encode(request(), Mode::Unary);
    assert!(
        deepseek_plain_encoded.is_ok(),
        "non-strict DeepSeek request encodes"
    );
    let Ok(deepseek_plain_encoded) = deepseek_plain_encoded else {
        return;
    };
    let deepseek_plain = crate::test_utils::json_body(&deepseek_plain_encoded.request);
    assert_eq!(deepseek_plain.pointer("/tools/0/function/strict"), None);
    assert!(
        deepseek_plain
            .pointer("/tools/0/function/parameters/properties/filter/description")
            .and_then(Value::as_str)
            .is_some()
    );
    assert_eq!(
        deepseek_plain.pointer("/tools/0/function/parameters/required"),
        Some(&json!(["query", "samples"]))
    );

    // OpenAI Chat: strict mode omits `filter` on `search_vector_store` before
    // rewriting `required`, while the custom tool keeps `context` as on `main`;
    // non-strict mode declares `filter`.
    let openai = OpenAIConfig::new("sk-test").chat("gpt-4o-mini");
    let openai_strict_encoded = openai
        .clone()
        .with_strict_tools()
        .encode(request(), Mode::Unary);
    assert!(
        openai_strict_encoded.is_ok(),
        "strict OpenAI Chat request encodes"
    );
    let Ok(openai_strict_encoded) = openai_strict_encoded else {
        return;
    };
    let openai_strict = crate::test_utils::json_body(&openai_strict_encoded.request);
    assert_eq!(
        openai_strict.pointer("/tools/0/function/strict"),
        Some(&json!(true))
    );
    assert_eq!(
        openai_strict.pointer("/tools/0/function/parameters/properties/filter"),
        None
    );
    assert_eq!(
        openai_strict.pointer("/tools/0/function/parameters/required"),
        Some(&json!(["query", "samples", "threshold"]))
    );
    assert_eq!(
        openai_strict.pointer("/tools/0/function/parameters/additionalProperties"),
        Some(&json!(false))
    );
    assert_eq!(
        openai_strict.pointer("/tools/1/function/parameters/properties/context"),
        Some(&json!({}))
    );
    assert_eq!(
        openai_strict.pointer("/tools/1/function/parameters/required"),
        Some(&json!(["context", "query"]))
    );

    let openai_plain_encoded = openai.encode(request(), Mode::Unary);
    assert!(
        openai_plain_encoded.is_ok(),
        "non-strict OpenAI Chat request encodes"
    );
    let Ok(openai_plain_encoded) = openai_plain_encoded else {
        return;
    };
    let openai_plain = crate::test_utils::json_body(&openai_plain_encoded.request);
    assert_eq!(openai_plain.pointer("/tools/0/function/strict"), None);
    assert!(
        openai_plain
            .pointer("/tools/0/function/parameters/properties/filter/description")
            .and_then(Value::as_str)
            .is_some()
    );
    assert_eq!(
        openai_plain.pointer("/tools/0/function/parameters/required"),
        Some(&json!(["query", "samples"]))
    );

    // OpenAI Responses: strict mode omits `filter` on `search_vector_store`,
    // while the custom tool keeps `context` as on `main`; non-strict mode
    // declares `filter`.
    let responses = OpenAIConfig::new("sk-test").responses("gpt-4o-mini");
    let responses_strict_encoded = responses
        .clone()
        .with_strict_tools()
        .encode(request(), Mode::Unary);
    assert!(
        responses_strict_encoded.is_ok(),
        "strict OpenAI Responses request encodes"
    );
    let Ok(responses_strict_encoded) = responses_strict_encoded else {
        return;
    };
    let responses_strict = crate::test_utils::json_body(&responses_strict_encoded.request);
    assert_eq!(
        responses_strict.pointer("/tools/0/strict"),
        Some(&json!(true))
    );
    assert_eq!(
        responses_strict.pointer("/tools/0/parameters/properties/filter"),
        None
    );
    assert_eq!(
        responses_strict.pointer("/tools/0/parameters/required"),
        Some(&json!(["query", "samples", "threshold"]))
    );
    assert_eq!(
        responses_strict.pointer("/tools/0/parameters/additionalProperties"),
        Some(&json!(false))
    );
    assert_eq!(
        responses_strict.pointer("/tools/1/parameters/properties/context"),
        Some(&json!({}))
    );
    assert_eq!(
        responses_strict.pointer("/tools/1/parameters/required"),
        Some(&json!(["context", "query"]))
    );

    let responses_plain_encoded = responses.encode(request(), Mode::Unary);
    assert!(
        responses_plain_encoded.is_ok(),
        "non-strict OpenAI Responses request encodes"
    );
    let Ok(responses_plain_encoded) = responses_plain_encoded else {
        return;
    };
    let responses_plain = crate::test_utils::json_body(&responses_plain_encoded.request);
    assert_eq!(
        responses_plain.pointer("/tools/0/strict"),
        Some(&json!(false))
    );
    assert!(
        responses_plain
            .pointer("/tools/0/parameters/properties/filter/description")
            .and_then(Value::as_str)
            .is_some()
    );
    assert_eq!(
        responses_plain.pointer("/tools/0/parameters/required"),
        Some(&json!(["query", "samples"]))
    );

    // Anthropic: strict mode omits `filter` on `search_vector_store` and keeps
    // optionality of `threshold`, while the custom tool keeps `context`;
    // non-strict mode declares `filter`.
    let anthropic = AnthropicConfig::new("sk-test").completion(CLAUDE_SONNET_4_6);
    let anthropic_strict_encoded = anthropic
        .clone()
        .with_strict_tools()
        .encode(request(), Mode::Unary);
    assert!(
        anthropic_strict_encoded.is_ok(),
        "strict Anthropic request encodes"
    );
    let Ok(anthropic_strict_encoded) = anthropic_strict_encoded else {
        return;
    };
    let anthropic_strict = crate::test_utils::json_body(&anthropic_strict_encoded.request);
    assert_eq!(
        anthropic_strict.pointer("/tools/0/strict"),
        Some(&json!(true))
    );
    assert_eq!(
        anthropic_strict.pointer("/tools/0/input_schema/properties/filter"),
        None
    );
    assert_eq!(
        anthropic_strict.pointer("/tools/0/input_schema/required"),
        Some(&json!(["query", "samples"]))
    );
    assert_eq!(
        anthropic_strict.pointer("/tools/0/input_schema/additionalProperties"),
        Some(&json!(false))
    );
    assert_eq!(
        anthropic_strict.pointer("/tools/1/input_schema/properties/context"),
        Some(&json!({}))
    );
    assert_eq!(
        anthropic_strict.pointer("/tools/1/input_schema/required"),
        Some(&json!(["query"]))
    );

    let anthropic_plain_encoded = anthropic.encode(request(), Mode::Unary);
    assert!(
        anthropic_plain_encoded.is_ok(),
        "non-strict Anthropic request encodes"
    );
    let Ok(anthropic_plain_encoded) = anthropic_plain_encoded else {
        return;
    };
    let anthropic_plain = crate::test_utils::json_body(&anthropic_plain_encoded.request);
    assert_eq!(anthropic_plain.pointer("/tools/0/strict"), None);
    assert!(
        anthropic_plain
            .pointer("/tools/0/input_schema/properties/filter/description")
            .and_then(Value::as_str)
            .is_some()
    );
    assert_eq!(
        anthropic_plain.pointer("/tools/0/input_schema/required"),
        Some(&json!(["query", "samples"]))
    );
}

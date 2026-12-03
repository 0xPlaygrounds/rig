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

fn search_schema() -> Value {
    TestIndex {
        queries: Arc::default(),
    }
    .parameters()
}

#[test]
fn search_vector_store_schema_declares_filter_and_keeps_samples_default() {
    use crate::message::{ToolCall, ToolFunction, ToolName};
    use crate::tool::feedback::arguments_refusal;

    let schema = search_schema();
    assert_eq!(
        (
            schema.pointer("/properties/samples/default"),
            schema.pointer("/properties/filter/description").is_some(),
            schema.pointer("/properties/filter/type"),
        ),
        (Some(&json!(5)), true, None)
    );
    let name = ToolName::new(<TestIndex as Tool>::NAME).expect("tool name");
    let refusal = |args| {
        let call = ToolCall::from_wire("c", ToolFunction::new(name.clone(), args));
        arguments_refusal(&schema, &call)
    };
    for filter in [json!({"eq": ["tag", "a"]}), json!("tag = 'a'")] {
        assert_eq!(
            refusal(json!({"query": "q", "samples": 1, "filter": filter})),
            None
        );
    }
    assert!(
        refusal(json!({"query": "q", "samples": 1, "bogus": true}))
            .is_some_and(|msg| msg.contains("bogus"))
    );
}

#[test]
fn strict_tools_omit_search_vector_store_filter_and_keep_custom_tool_unchanged() {
    use crate::completion::{CompletionRequest, ToolDefinition};
    use crate::message::ToolName;
    use crate::providers::anthropic::{CLAUDE_SONNET_4_6, wire::AnthropicConfig};
    use crate::providers::cohere::{COMMAND_A_03_2025, CohereConfig, NativeChat};
    use crate::providers::deepseek::DEEPSEEK_V4_FLASH;
    use crate::providers::openai::{OpenAIConfig, wire::DEEPSEEK};
    use crate::wire::{Mode, Wire};

    let c_raw = json!({"type": "object", "properties": {"context": {}, "query": {"type": "string"}}, "required": ["query"]});
    let closed = |req: &[&str]| json!({"type": "object", "properties": {"context": {}, "query": {"type": "string"}}, "required": req, "additionalProperties": false});
    let def = |n, p| ToolDefinition::new(ToolName::new(n).expect("name"), "d", p);
    let req = CompletionRequest::new("find docs")
        .max_tokens(64)
        .tools(vec![
            def(<TestIndex as Tool>::NAME, search_schema()),
            def("custom_search", c_raw.clone()),
        ]);
    let oai = OpenAIConfig::new("sk-test");
    let ds_cfg = OpenAIConfig::with_key(&DEEPSEEK, "sk-test");
    let ant_cfg = AnthropicConfig::new("sk-test");
    let coh_wire = NativeChat::new(CohereConfig::new("sk-test"), COMMAND_A_03_2025);
    let o_req = json!(["query", "samples", "threshold"]);
    let a_req = json!(["query", "samples"]);
    let (c_all, c_keep) = (closed(&["context", "query"]), closed(&["query"]));
    let m = Mode::Unary;
    let chat = oai.chat("gpt-4o-mini").with_strict_tools();
    let ds = ds_cfg.chat(DEEPSEEK_V4_FLASH).with_strict_tools();
    let resp = oai.responses("gpt-4o-mini").with_strict_tools();
    let ant = ant_cfg.completion(CLAUDE_SONNET_4_6).with_strict_tools();
    let coh = coh_wire.clone().with_strict_tools();
    let (chat, ds, resp, ant, coh, coh_plain) = (
        chat.encode(req.clone(), m),
        ds.encode(req.clone(), m),
        resp.encode(req.clone(), m),
        ant.encode(req.clone(), m),
        coh.encode(req.clone(), m),
        coh_wire.encode(req, m),
    );
    let (p, f) = ("parameters", "/function");
    for (name, res, sub, key, vreq, strict, cexp) in [
        ("openai_chat", chat, f, p, &o_req, true, &c_all),
        ("deepseek_chat", ds, f, p, &o_req, false, &c_raw),
        ("openai_responses", resp, "", p, &o_req, true, &c_all),
        ("anthropic", ant, "", "input_schema", &a_req, true, &c_keep),
    ] {
        let body = crate::test_utils::json_body(&res.expect(name).request);
        let v = body.pointer(&format!("/tools/0{sub}")).expect(name);
        let c = body.pointer(&format!("/tools/1{sub}")).expect(name);
        assert_eq!(
            (
                v.get("strict"),
                v.pointer(&format!("/{key}/properties/filter")),
                v.pointer(&format!("/{key}/required")),
                v.pointer(&format!("/{key}/additionalProperties")),
            ),
            (Some(&json!(true)), None, Some(vreq), Some(&json!(false))),
            "{name}"
        );
        assert_eq!(
            (c.get("strict"), c.get(key)),
            (strict.then_some(Value::Bool(true)).as_ref(), Some(cexp)),
            "{name}"
        );
    }
    for (name, res, is_strict) in [
        ("cohere_strict", coh, true),
        ("cohere_plain", coh_plain, false),
    ] {
        let body = crate::test_utils::json_body(&res.expect(name).request);
        assert_eq!(
            (
                body.get("strict_tools"),
                body.pointer("/tools/0/function/parameters/properties/filter")
                    .is_some(),
                body.pointer("/tools/0/function/parameters/required"),
                body.pointer("/tools/1/function/parameters"),
            ),
            (
                is_strict.then_some(Value::Bool(true)).as_ref(),
                !is_strict,
                Some(&a_req),
                Some(&c_raw),
            ),
            "{name}"
        );
    }
}

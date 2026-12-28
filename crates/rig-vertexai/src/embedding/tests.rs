use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use super::VertexEmbeddingTaskType;

fn hash_of(value: &VertexEmbeddingTaskType) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn task_type_constants_match_custom_and_deserialized_wire_names() {
    let owned = VertexEmbeddingTaskType::from("RETRIEVAL_QUERY".to_owned());
    let borrowed = VertexEmbeddingTaskType::from("RETRIEVAL_QUERY");
    let decoded: VertexEmbeddingTaskType =
        serde_json::from_str("\"RETRIEVAL_QUERY\"").expect("task type deserializes");

    assert_eq!(VertexEmbeddingTaskType::RETRIEVAL_QUERY, owned);
    assert_eq!(VertexEmbeddingTaskType::RETRIEVAL_QUERY, borrowed);
    assert_eq!(VertexEmbeddingTaskType::RETRIEVAL_QUERY, decoded);
    assert_eq!(
        hash_of(&VertexEmbeddingTaskType::RETRIEVAL_QUERY),
        hash_of(&owned)
    );
    assert_eq!(
        serde_json::to_string(&VertexEmbeddingTaskType::RETRIEVAL_QUERY)
            .expect("task type serializes"),
        "\"RETRIEVAL_QUERY\""
    );

    let custom = VertexEmbeddingTaskType::from("FUTURE_VERTEX_TASK".to_owned());
    assert_eq!(custom.as_str(), "FUTURE_VERTEX_TASK");
    let encoded = serde_json::to_string(&custom).expect("custom task type serializes");
    let roundtrip: VertexEmbeddingTaskType =
        serde_json::from_str(&encoded).expect("custom task type deserializes");
    assert_eq!(roundtrip, custom);
}

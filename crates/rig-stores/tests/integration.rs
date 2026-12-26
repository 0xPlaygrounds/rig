#[cfg(feature = "qdrant")]
#[test]
fn qdrant_filter_is_available_from_module_root() {
    use rig_core::vector_store::request::{SearchFilter, VectorSearchRequest};
    use rig_stores::qdrant::QdrantFilter;

    let request = VectorSearchRequest::<QdrantFilter>::new("search text", 3)
        .with_filter(QdrantFilter::eq("document_id", serde_json::json!("doc-1")));

    assert!(request.filter().is_some());
}

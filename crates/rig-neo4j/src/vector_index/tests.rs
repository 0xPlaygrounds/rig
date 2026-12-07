use super::*;

#[test]
fn node_label_defaults_to_none_and_builder_sets_it() {
    assert_eq!(IndexConfig::new("idx").node_label, None);
    assert_eq!(
        IndexConfig::new("idx")
            .node_label("Movie")
            .node_label
            .as_deref(),
        Some("Movie"),
    );
}

#[test]
fn insert_documents_query_uses_label_else_default() {
    assert_eq!(
        insert_documents_query("Movie"),
        "UNWIND $items AS item CREATE (n:Movie) SET n = item",
    );
    assert_eq!(
        insert_documents_query(DEFAULT_NODE_LABEL),
        "UNWIND $items AS item CREATE (n:Document) SET n = item",
    );
}

fn request(threshold: Option<f64>, filtered: bool) -> VectorSearchRequest<Neo4jSearchFilter> {
    use rig_core::vector_store::request::SearchFilter;
    let mut request = VectorSearchRequest::builder().query("q").samples(3);
    if let Some(threshold) = threshold {
        request = request.threshold(threshold);
    }
    if filtered {
        request = request.filter(Neo4jSearchFilter::eq("title", "Alien".into()));
    }
    request.build()
}

fn cypher(threshold: Option<f64>, filtered: bool) -> String {
    vector_search_cypher("vec", filtered, &request(threshold, filtered))
}

/// The query binds `threshold` exactly when its Cypher names it.
#[test]
fn search_query_binds_the_threshold_only_when_the_request_has_one() {
    let config = IndexConfig::new("idx");
    for (threshold, filtered) in [
        (None, false),
        (None, true),
        (Some(0.8), false),
        (Some(0.8), true),
    ] {
        let (document, vec) = ("q".to_owned(), vec![0.5, 0.25]);
        let embedding = Embedding { document, vec };
        let request = request(threshold, filtered);
        let query = vector_search_query(&config, embedding, filtered, &request);
        assert_eq!(query.has_param_key("threshold"), threshold.is_some());
        for bound in ["queryVector", "num_candidates", "index_name"] {
            assert!(query.has_param_key(bound), "{bound}");
        }
    }
}

/// Filters name the yielded node `n`; a threshold bounds the yielded score.
#[test]
fn search_cypher_filters_the_yielded_node_and_score() {
    let both = "\tWHERE score >= $threshold AND (n.title = 'Alien')\n";
    for (threshold, filtered, clause) in [
        (None, false, "RETURN"),
        (None, true, "\tWHERE n.title = 'Alien'\n"),
        (Some(0.8), false, "\tWHERE score >= $threshold\n"),
        (Some(0.8), true, both),
    ] {
        let query = cypher(threshold, filtered);
        let has = |text: &str| query.contains(text);
        assert!(has(clause) && has("YIELD node AS n, score"), "{query}");
        assert!(has("ID(n) as element_id") && !has("ID(node)"), "{query}");
        assert!(!has("distance"), "{query}");
        assert_eq!(has("WHERE"), threshold.is_some() || filtered);
        assert_eq!(has("$threshold"), threshold.is_some(), "{query}");
        assert_eq!(has(", n {.*, vec:null } as node"), filtered);
    }
}

#[test]
fn string_predicates_differ_only_in_their_operator() {
    use Neo4jSearchFilter as F;
    assert_eq!(
        F::contains("t", "a'b").render(),
        "WHERE n.t CONTAINS 'a\\'b'"
    );
    assert_eq!(
        F::starts_with("t", "a").render(),
        "WHERE n.t STARTS WITH 'a'"
    );
    assert_eq!(F::ends_with("t", "a").render(), "WHERE n.t ENDS WITH 'a'");
    assert_eq!(F::matches("t", "a").render(), "WHERE n.t =~ 'a'");
    assert_eq!(IndexConfig::default().index_name, "vector_index");
}

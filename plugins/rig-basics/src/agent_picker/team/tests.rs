use super::*;

#[test]
fn edge_keys_sort_by_text_and_keep_distinct_sources_across_storage_kinds() {
    let mut world = World::new();
    let from = world.spawn_empty().id();
    let to = world.spawn_empty().id();
    let mut graph = Graph::default();
    graph.link(from, to, "spawned", "parent");
    graph.link(from, to, "spawned".to_owned(), "parent".to_owned());
    graph.link(from, to, "spawned", "other".to_owned());
    graph.link(from, to, "pending".to_owned(), "ledger");

    let edges: std::collections::BTreeSet<_> = graph.edges.into_iter().collect();
    let keys: Vec<(&str, &str)> = edges
        .iter()
        .map(|edge| (edge.relation.as_ref(), edge.source.as_ref()))
        .collect();
    assert_eq!(
        keys,
        [
            ("pending", "ledger"),
            ("spawned", "other"),
            ("spawned", "parent")
        ]
    );
}

use super::QdrantFilter;
use rig_core::vector_store::request::{FilterError, SearchFilter};
use serde_json::json;

fn filter(value: serde_json::Value) -> QdrantFilter {
    QdrantFilter(value)
}

#[test]
fn malformed_clauses_are_errors_not_unfiltered_searches() {
    for key in ["must", "should", "must_not"] {
        let not_an_array = filter(json!({ key: true })).interpret();
        assert!(
            matches!(&not_an_array, Err(FilterError::Must(clause, _)) if clause == key),
            "{key}: {not_an_array:?}"
        );

        let bad_element = filter(json!({ key: [{ "unknown": 1 }] })).interpret();
        assert!(bad_element.is_err(), "{key}: {bad_element:?}");
    }
}

#[test]
fn leaves_that_also_name_a_clause_are_errors() {
    for clause in ["must", "should", "must_not"] {
        for leaf in ["key", "is_empty"] {
            let mixed = filter(json!({ leaf: "tenant", clause: true })).interpret();
            assert!(
                matches!(&mixed, Err(FilterError::TypeError(_))),
                "{leaf} with {clause}: {mixed:?}"
            );
        }
    }
}

#[test]
fn clauses_land_in_their_own_lists() {
    let leaf = QdrantFilter::eq("a", json!("x"));
    let leaves = |count: usize| vec![leaf.clone().into_inner(); count];
    let interpreted = filter(json!({
        "must": leaves(1),
        "should": leaves(2),
        "must_not": leaves(3),
    }))
    .interpret();

    let lens = interpreted.map(|f| f.map(|f| (f.must.len(), f.should.len(), f.must_not.len())));
    assert!(matches!(lens, Ok(Some((1, 2, 3)))), "{lens:?}");
    assert!(matches!(
        filter(json!({ "must": [] })).interpret(),
        Ok(None)
    ));
    assert!(matches!(leaf.interpret(), Ok(Some(f)) if f.must.len() == 1));
}

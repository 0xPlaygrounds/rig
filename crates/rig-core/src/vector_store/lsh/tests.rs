use super::LSHIndex;

#[test]
fn remove_undoes_insert() {
    let mut index = LSHIndex::new(3, 4, 8);
    index.insert("a", &[1.0, 0.5, 0.0]);
    index.insert("b", &[1.0, 0.5, 0.0]);
    index.remove("a", &[1.0, 0.5, 0.0]);
    assert_eq!(index.query(&[1.0, 0.5, 0.0]), vec!["b"]);
    index.remove("b", &[1.0, 0.5, 0.0]);
    assert!(index.tables.iter().all(|table| table.is_empty()));
}

#[test]
fn lsh_reinsert_and_external_slots_deduplicate() {
    let mut index = LSHIndex::new(10, 6, 9);
    let v = [0.2, -0.4, 0.7, 0.1, -0.8, 0.5, 0.3, -0.2, 0.9, -0.1];
    index.insert_with_slot("first", 10, &v);
    index.insert_with_slot("second", 20, &v);
    index.insert_with_slot("first", 30, &v);
    let mut slots = Vec::new();
    index.visit_external_slots(&v, |slot| slots.push(slot));
    slots.sort();
    assert_eq!(slots, vec![20, 30]);
    index.clear();
    assert!(index.query(&v).is_empty());
}

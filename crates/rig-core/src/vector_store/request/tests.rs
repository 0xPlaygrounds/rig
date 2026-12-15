use super::{Filter, SearchFilter, SqlCondition, VectorSearchRequest};
use serde_json::json;

#[test]
fn a_backend_can_take_a_non_clone_filter() {
    struct Owned(Filter<serde_json::Value>);
    let request = || VectorSearchRequest::<Filter<serde_json::Value>>::new("fruit", 2);
    assert!(request().map_filter(Owned).into_filter().is_none());
    let filter = request()
        .with_filter(Filter::eq("kind", json!("pear")))
        .map_filter(Owned)
        .into_filter();
    assert!(filter.is_some_and(|owned| owned.0.satisfies(&json!({"kind": "pear"}))));
}

#[test]
fn gt_and_lt_compare_the_named_field() {
    let doc = json!({ "price": 10, "text": "banana" });
    assert!(Filter::gt("price", json!(5)).satisfies(&doc));
    assert!(!Filter::gt("price", json!(10)).satisfies(&doc));
    assert!(Filter::lt("price", json!(20)).satisfies(&doc));
    assert!(!Filter::lt("price", json!(10)).satisfies(&doc));
    // Missing / non-comparable fields never satisfy an ordering filter.
    assert!(!Filter::gt("missing", json!(1)).satisfies(&doc));
    assert!(!Filter::gt("text", json!(1)).satisfies(&doc));
}

#[test]
fn mixed_integer_and_float_operands_compare_exactly() {
    let big = json!({"n": 9_007_199_254_740_993_u64, "max": u64::MAX, "neg": -3});
    assert!(!Filter::eq("n", json!(9_007_199_254_740_992.0)).satisfies(&big));
    assert!(Filter::gt("n", json!(9_007_199_254_740_992.0)).satisfies(&big));
    assert!(Filter::lt("max", json!(18_446_744_073_709_551_616.0)).satisfies(&big));
    assert!(Filter::gt("neg", json!(-3.5)).satisfies(&big));
    assert!(Filter::eq("neg", json!(-3.0)).satisfies(&big));
}

#[test]
fn and_or_combine_leaf_filters() {
    let doc = json!({ "category": "fruit", "price": 10 });
    let both = Filter::eq("category", json!("fruit")).and(Filter::gt("price", json!(5)));
    assert!(both.satisfies(&doc));

    let missing_branch = Filter::eq("category", json!("fruit")).and(Filter::gt("price", json!(50)));
    assert!(!missing_branch.satisfies(&doc));

    let either = Filter::eq("category", json!("veg")).or(Filter::lt("price", json!(50)));
    assert!(either.satisfies(&doc));
}

#[test]
fn try_interpret_converts_nested_leaf_values() {
    let f: Filter<i64> =
        Filter::Eq("a".into(), 1).and(Filter::Gt("b".into(), 2).or(Filter::Lt("c".into(), 3)));
    let out: Filter<String> = f
        .try_interpret(|v| Ok::<_, std::convert::Infallible>(v.to_string()))
        .unwrap();
    match out {
        Filter::And(lhs, rhs) => {
            assert!(matches!(*lhs, Filter::Eq(ref k, ref v) if k == "a" && v == "1"));
            match *rhs {
                Filter::Or(l, r) => {
                    assert!(matches!(*l, Filter::Gt(ref k, ref v) if k == "b" && v == "2"));
                    assert!(matches!(*r, Filter::Lt(ref k, ref v) if k == "c" && v == "3"));
                }
                other => panic!("expected Or, got {other:?}"),
            }
        }
        other => panic!("expected And, got {other:?}"),
    }
}

#[test]
fn sql_condition_renders_only_constructor_placeholders() {
    let condition = SqlCondition::binary("doc->>'$a'", "=", "$", 1)
        .and(SqlCondition::raw("col$ is null").not())
        .or(SqlCondition::list("id", "IN", "$", vec![2, 3]))
        .and(SqlCondition::between("n$", "$", 4, 5))
        .and(SqlCondition::range("m", "$", 6, 7));

    assert_eq!(
        condition.render_placeholders(|i| format!("${}", i + 10)),
        "((((doc->>'$a' = $10) AND (NOT (col$ is null))) OR (id IN ($11, $12))) \
         AND (n$ between $13 and $14)) AND (m >= $15 AND m <= $16)"
    );
    assert_eq!(condition.params(), &[1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn sql_condition_keeps_placeholders_through_serde() {
    let condition = SqlCondition::binary("k$", "=", "$", 1).and(SqlCondition::list(
        "id",
        "IN",
        "$",
        Vec::<i32>::new(),
    ));
    let json = serde_json::to_value(&condition).unwrap();
    let restored: SqlCondition<i32> = serde_json::from_value(json).unwrap();

    assert_eq!(restored.condition(), "(k$ = $) AND (id IN ())");
    assert_eq!(
        restored.render_placeholders(|_| "?"),
        "(k$ = ?) AND (id IN ())"
    );
}

/// A search request written as an array that stops before its threshold is
/// refused.
#[test]
fn a_search_array_without_its_threshold_is_refused() {
    let read = serde_json::from_str::<super::VectorSearchRequest>(r#"["query", 1]"#);
    assert!(read.is_err(), "{read:?}");
}

#[test]
fn a_saved_template_can_be_completed_and_reused() -> anyhow::Result<()> {
    let template = VectorSearchRequest::template()
        .with_threshold(0.5)
        .with_filter(Filter::eq("category", json!("fruit")))
        .with_samples(8);
    let saved = serde_json::to_value(&template)?;
    anyhow::ensure!(
        saved
            == json!({
                "query": null, "samples": 8, "threshold": 0.5,
                "filter": {"eq": ["category", "fruit"]}
            }),
        "unexpected template: {saved}"
    );
    anyhow::ensure!(serde_json::from_value::<VectorSearchRequest>(saved.clone()).is_err());
    let restored: VectorSearchRequest<Filter<serde_json::Value>, ()> =
        serde_json::from_value(saved)?;
    let first = restored.clone().with_query("apple");
    let second = restored.with_query("pear");
    anyhow::ensure!(first.query() == "apple" && second.query() == "pear");
    anyhow::ensure!(second.samples() == 8 && second.threshold() == Some(0.5));
    anyhow::ensure!(
        second
            .filter()
            .is_some_and(|f| f.satisfies(&json!({"category": "fruit"})))
    );
    Ok(())
}

#[test]
fn a_saved_query_accepts_late_samples_and_replacements() -> anyhow::Result<()> {
    let saved = json!({"query": "apple", "samples": null});
    anyhow::ensure!(serde_json::from_value::<VectorSearchRequest>(saved.clone()).is_err());
    let template: VectorSearchRequest<Filter<serde_json::Value>, String, ()> =
        serde_json::from_value(saved)?;
    let request = template.with_samples(3);
    anyhow::ensure!(request.query() == "apple");
    let request = request
        .with_filter(Filter::eq("id", json!(1)))
        .with_threshold(0.5)
        .with_query("")
        .with_samples(0)
        .with_threshold(-2.0)
        .with_filter(Filter::eq("id", json!(2)));
    let restored: VectorSearchRequest = serde_json::from_value(serde_json::to_value(request)?)?;
    anyhow::ensure!(restored.query().is_empty() && restored.samples() == 0);
    anyhow::ensure!(restored.threshold() == Some(-2.0));
    anyhow::ensure!(
        restored
            .filter()
            .is_some_and(|f| f.satisfies(&json!({"id": 2})))
    );
    Ok(())
}

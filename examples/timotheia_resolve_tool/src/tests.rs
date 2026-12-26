use super::{ResolveArgs, ResolveResponse, ResolveSummary, resolve_query};

#[test]
fn query_includes_chain_only_when_given() {
    let with_chain = ResolveArgs {
        need: "pay 0xB 5 USDC".to_owned(),
        chain: Some("base".to_owned()),
    };
    assert_eq!(
        resolve_query(&with_chain),
        vec![("need", "pay 0xB 5 USDC"), ("chain", "base")]
    );

    let without_chain = ResolveArgs {
        need: "pay 0xB 5 USDC".to_owned(),
        chain: None,
    };
    assert_eq!(
        resolve_query(&without_chain),
        vec![("need", "pay 0xB 5 USDC")]
    );
}

#[test]
fn summary_keeps_block_chain_and_missing_fields() {
    let parsed: Result<ResolveResponse, _> = serde_json::from_str(
        r#"{
            "ready": false,
            "blockId": "confirmed_with_cooling",
            "chain": "base",
            "missing": [{"field": "payer", "placeholder": "<PAYER_WALLET>"}],
            "request": {"method": "POST", "path": "/api/v1/templates"}
        }"#,
    );
    let Ok(response) = parsed else {
        assert!(parsed.is_ok(), "fixture parses");
        return;
    };
    let summary = ResolveSummary::from(response);
    assert!(!summary.ready);
    assert_eq!(summary.block_id.as_deref(), Some("confirmed_with_cooling"));
    assert_eq!(summary.chain.as_deref(), Some("base"));
    assert_eq!(summary.missing, vec!["payer".to_owned()]);
    assert!(summary.request.is_some());
}

#[test]
fn summary_tolerates_absent_optional_fields() {
    let parsed: Result<ResolveResponse, _> = serde_json::from_str(r#"{"ready": true}"#);
    let Ok(response) = parsed else {
        assert!(parsed.is_ok(), "fixture parses");
        return;
    };
    let summary = ResolveSummary::from(response);
    assert!(summary.ready);
    assert!(summary.block_id.is_none());
    assert!(summary.missing.is_empty());
}

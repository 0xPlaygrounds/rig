use super::*;
use rig::tool::Tool;
use serde_json::json;

const BUYER: &str = "0x1111111111111111111111111111111111111111";
const SELLER: &str = "0x2222222222222222222222222222222222222222";
const ARBITER: &str = "0x3333333333333333333333333333333333333333";

#[test]
fn evm_address_accepts_40_hex_after_0x() {
    assert!(is_evm_address(BUYER));
    assert!(!is_evm_address("0x1234"));
    assert!(!is_evm_address("1111111111111111111111111111111111111111"));
    assert!(!is_evm_address(
        "0xZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ"
    ));
    assert!(!is_evm_address(""));
}

#[test]
fn chain_validation_accepts_only_known_chains() {
    assert!(validate_chain("robinhood").is_ok());
    assert!(validate_chain("base").is_ok());
    assert!(validate_chain("ethereum").is_err());
    assert!(validate_chain("").is_err());
}

#[test]
fn amount_validation_rejects_zero_negative_and_huge() {
    assert!(validate_amount_usd(25.0).is_ok());
    assert!(validate_amount_usd(0.0).is_err());
    assert!(validate_amount_usd(-1.0).is_err());
    assert!(validate_amount_usd(10_001.0).is_err());
}

#[test]
fn template_validation_rejects_empty_and_mixed_case() {
    assert!(validate_template("arbiter_escrow").is_ok());
    assert!(validate_template("").is_err());
    assert!(validate_template("ArbiterEscrow").is_err());
    assert!(validate_template("arbiter escrow").is_err());
}

#[test]
fn settle_plan_body_omits_unset_fields() {
    let body = build_settle_plan_body(BUYER, SELLER, 25.0, "arbiter_escrow", None, None, None);
    assert_eq!(body.get("buyer").and_then(Value::as_str), Some(BUYER));
    assert_eq!(body.get("seller").and_then(Value::as_str), Some(SELLER));
    assert_eq!(body.get("amountUsd").and_then(Value::as_f64), Some(25.0));
    assert_eq!(
        body.get("template").and_then(Value::as_str),
        Some("arbiter_escrow")
    );
    assert!(body.get("arbiter").is_none());
    assert!(body.get("terms").is_none());
    assert!(body.get("spendPolicy").is_none());
}

#[test]
fn settle_plan_body_keeps_set_fields() {
    let body = build_settle_plan_body(
        BUYER,
        SELLER,
        25.0,
        "arbiter_escrow",
        Some(ARBITER),
        Some("Deliver the report"),
        Some(&json!({ "maxUsd": 50 })),
    );
    assert_eq!(body.get("arbiter").and_then(Value::as_str), Some(ARBITER));
    assert_eq!(
        body.get("terms").and_then(Value::as_str),
        Some("Deliver the report")
    );
    assert_eq!(
        body.get("spendPolicy")
            .and_then(|policy| policy.get("maxUsd"))
            .and_then(Value::as_u64),
        Some(50)
    );
}

#[test]
fn plan_summary_keeps_decision_fields() {
    let plan = json!({
        "ok": true,
        "settlementChain": "base",
        "settlementAsset": "stable",
        "settlementToken": "usdc",
        "amount": "25",
        "amountUsd": 25,
        "steps": [{ "action": "open_agreement" }],
        "risks": [],
        "estimatedFeesUsd": 1.56,
        "why": "Seller preference #1",
        "spendPolicy": { "allow": true, "denials": [] },
        "extra": "dropped",
    });
    let summary = summarize_plan(&plan);
    assert_eq!(
        summary.get("settlementChain").and_then(Value::as_str),
        Some("base")
    );
    assert_eq!(
        summary
            .get("spendPolicy")
            .and_then(|policy| policy.get("allow"))
            .and_then(Value::as_bool),
        Some(true)
    );
    assert!(summary.get("extra").is_none());
}

#[test]
fn decision_summary_keeps_allow_and_denials() {
    let reply = json!({
        "decision": {
            "allow": false,
            "denials": [{ "code": "evaluator_required" }],
            "policyHash": "0xabc",
            "evaluatedAt": 1797911170,
            "usage": { "dealsToday": 0 },
        },
    });
    let summary = summarize_decision(&reply);
    assert_eq!(summary.get("allow").and_then(Value::as_bool), Some(false));
    assert_eq!(
        summary
            .get("denials")
            .and_then(Value::as_array)
            .and_then(|denials| denials.first())
            .and_then(|denial| denial.get("code"))
            .and_then(Value::as_str),
        Some("evaluator_required")
    );
}

#[test]
fn reputation_summary_keeps_record_fields() {
    let record = json!({
        "wallet": SELLER,
        "completionRate": 87.5,
        "uniqueCounterparties": 7,
        "firstSeen": { "chain": "robinhood" },
        "largestSettled": "75",
        "score": { "settled": { "deals": 7 } },
        "perChain": { "base": { "settled": 1 } },
        "noise": "dropped",
    });
    let summary = summarize_reputation(&record);
    assert_eq!(
        summary.get("completionRate").and_then(Value::as_f64),
        Some(87.5)
    );
    assert_eq!(
        summary.get("uniqueCounterparties").and_then(Value::as_u64),
        Some(7)
    );
    assert!(summary.get("noise").is_none());
}

#[tokio::test]
async fn settle_plan_rejects_bad_buyer_without_network() {
    let mut context = rig::tool::ToolContext::new();
    let result = SettlePlan
        .call(
            &mut context,
            SettlePlanArgs {
                buyer: "not-an-address".to_string(),
                seller: SELLER.to_string(),
                amount_usd: 25.0,
                template: None,
                arbiter: None,
                terms: None,
                spend_policy: None,
            },
        )
        .await;
    assert!(matches!(result, Err(TimotheiaError::InvalidArgument(_))));
}

#[tokio::test]
async fn policy_check_rejects_unknown_chain_without_network() {
    let mut context = rig::tool::ToolContext::new();
    let result = PolicyCheck
        .call(
            &mut context,
            PolicyCheckArgs {
                policy: json!({ "maxUsd": 50 }),
                chain: "ethereum".to_string(),
                asset: "usdc".to_string(),
                amount_usd: 25.0,
            },
        )
        .await;
    assert!(matches!(result, Err(TimotheiaError::InvalidArgument(_))));
}

#[tokio::test]
async fn reputation_rejects_wallet_with_path_separator() {
    let mut context = rig::tool::ToolContext::new();
    let result = CounterpartyReputation
        .call(
            &mut context,
            CounterpartyReputationArgs {
                wallet: "0x1234/evil".to_string(),
                chains: None,
            },
        )
        .await;
    assert!(matches!(result, Err(TimotheiaError::InvalidArgument(_))));
}

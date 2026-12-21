//! Unit tests for the Timotheia recipes tool.
//!
//! The fixtures use the real response shapes from the public Timotheia API
//! (shortened to the fields the tool reads). No test touches the network.

use super::{error_for_status, recipes_url, summarize_list, summarize_recipe};
use rig::tool::ToolErrorKind;

/// Two recipes from the live `GET /api/v1/recipes` response.
const LIST_JSON: &str = r#"{
    "note": "Pick the recipe that matches your need.",
    "recipes": [
        {
            "id": "pay-unknown-agent",
            "persona": "A buyer agent that must pay an agent it has never dealt with.",
            "need": "Lock the money so the seller cannot be paid before a neutral third agent confirms delivery.",
            "block": "Arbiter escrow",
            "template": "arbiter_escrow",
            "status": "live",
            "chains": ["robinhood", "base", "arc", "elysium", "solana"],
            "href": "/api/v1/recipes?id=pay-unknown-agent"
        },
        {
            "id": "atomic-swap",
            "persona": "Two agents that already agreed a token swap.",
            "need": "Swap two assets atomically, both sides or neither.",
            "block": "Atomic swap",
            "template": "delivery_vs_payment",
            "status": "live",
            "chains": ["robinhood", "base", "arc", "elysium", "solana"],
            "href": "/api/v1/recipes?id=atomic-swap"
        }
    ]
}"#;

/// The live `GET /api/v1/recipes?id=pay-unknown-agent` response, shortened.
const RECIPE_JSON: &str = r#"{
    "recipe": {
        "id": "pay-unknown-agent",
        "persona": "A buyer agent that must pay an agent it has never dealt with.",
        "need": "Lock the money so the seller cannot be paid before a neutral third agent confirms delivery.",
        "block": "Arbiter escrow",
        "template": "arbiter_escrow",
        "status": "live",
        "useWhen": ["You pay first and the work or data arrives after payment."],
        "notFor": ["Tiny pay-per-call payments (use plain x402 exact)."],
        "roles": {
            "payer": "locks the funds, cannot release alone",
            "payee": "gets paid when the arbiter confirms",
            "arbiter": "third wallet, confirms delivery"
        },
        "outcomes": {
            "happy": "Arbiter attests, anyone releases, the payee is paid."
        },
        "trustAssumption": "You trust the arbiter you name.",
        "fee": "No Timotheia protocol fee (0%, network gas only).",
        "after": ["Payer sends the returned transactions in order."]
    }
}"#;

/// The live error body for an unknown recipe id.
const NOT_FOUND_JSON: &str = r#"{
    "error": {
        "code": "not_found",
        "message": "Unknown recipe. Choose one of: pay-unknown-agent, atomic-swap.",
        "retryable": false
    }
}"#;

#[test]
fn recipes_url_without_id_lists_all_recipes() {
    assert!(matches!(
        recipes_url(None).as_deref(),
        Ok("https://api.timotheia.com/api/v1/recipes")
    ));
}

#[test]
fn recipes_url_with_empty_id_lists_all_recipes() {
    assert!(matches!(
        recipes_url(Some("   ")).as_deref(),
        Ok("https://api.timotheia.com/api/v1/recipes")
    ));
}

#[test]
fn recipes_url_with_id_requests_one_recipe() {
    assert!(matches!(
        recipes_url(Some("pay-unknown-agent")).as_deref(),
        Ok("https://api.timotheia.com/api/v1/recipes?id=pay-unknown-agent")
    ));
}

#[test]
fn recipes_url_rejects_an_id_with_other_characters() {
    let error = recipes_url(Some("pay unknown/agent")).err();
    assert!(matches!(
        error,
        Some(error) if error.kind() == ToolErrorKind::InvalidArgs
    ));
}

#[test]
fn summarize_list_names_each_recipe_with_its_block() {
    assert!(summarize_list(LIST_JSON).is_ok_and(|summary| {
        summary.contains("pay-unknown-agent")
            && summary.contains("Arbiter escrow")
            && summary.contains("atomic-swap")
            && summary.contains("base")
    }));
}

#[test]
fn summarize_list_with_no_recipes_says_so() {
    assert!(matches!(
        summarize_list(r#"{"recipes": []}"#).as_deref(),
        Ok("Timotheia lists no settlement recipes.")
    ));
}

#[test]
fn summarize_list_rejects_invalid_json() {
    let error = summarize_list("not json").err();
    assert!(matches!(
        error,
        Some(error) if error.kind() == ToolErrorKind::Other
    ));
}

#[test]
fn summarize_recipe_includes_need_roles_fee_and_steps() {
    assert!(summarize_recipe(RECIPE_JSON).is_ok_and(|summary| {
        summary.contains("pay-unknown-agent")
            && summary.contains("arbiter_escrow")
            && summary.contains("Use when")
            && summary.contains("arbiter: third wallet, confirms delivery")
            && summary.contains("No Timotheia protocol fee")
            && summary.contains("Payer sends the returned transactions in order.")
    }));
}

#[test]
fn summarize_recipe_rejects_a_body_without_a_recipe() {
    let error = summarize_recipe(r#"{"recipes": []}"#).err();
    assert!(matches!(
        error,
        Some(error) if error.kind() == ToolErrorKind::Other
    ));
}

#[test]
fn error_for_status_maps_404_to_not_found_with_the_api_message() {
    let error = error_for_status(404, NOT_FOUND_JSON);
    assert_eq!(error.kind(), ToolErrorKind::NotFound);
    assert_eq!(error.http_status(), Some(404));
    assert!(error.message().contains("Unknown recipe"));
}

#[test]
fn error_for_status_maps_429_to_rate_limited() {
    let error = error_for_status(
        429,
        r#"{"error": {"code": "rate_limited", "message": "slow down"}}"#,
    );
    assert_eq!(error.kind(), ToolErrorKind::RateLimited);
    assert_eq!(error.http_status(), Some(429));
}

#[test]
fn error_for_status_maps_500_to_provider() {
    let error = error_for_status(500, "boom");
    assert_eq!(error.kind(), ToolErrorKind::Provider);
    assert_eq!(error.http_status(), Some(500));
}

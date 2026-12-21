use super::*;

#[test]
fn parses_templates_response_and_ignores_unknown_fields() {
    let body = r#"{
        "chain": "base",
        "unsupportedTemplates": [],
        "templates": [{
            "name": "delivery_vs_payment",
            "title": "Delivery vs payment",
            "description": "Both legs happen in one atomic transaction.",
            "fields": [{"name": "buyer", "required": true}],
            "supported": true
        }]
    }"#;
    let parsed: Result<TemplatesResponse, _> = serde_json::from_str(body);
    assert!(parsed.is_ok(), "{parsed:?}");
    let parsed = parsed.unwrap_or_else(|_| TemplatesResponse {
        chain: String::new(),
        templates: Vec::new(),
    });
    assert_eq!(parsed.chain, "base");
    assert_eq!(parsed.templates.len(), 1);
    assert_eq!(
        parsed.templates.first().map(|t| t.name.as_str()),
        Some("delivery_vs_payment")
    );
    assert_eq!(parsed.templates.first().map(|t| t.supported), Some(true));
}

#[test]
fn parses_agent_reputation_with_null_completion_rate() {
    let body = r#"{
        "wallet": "0x0000000000000000000000000000000000000001",
        "version": 2,
        "asPayer": {"created": 3, "released": 2, "refunded": 1, "open": 0},
        "asPayee": {"received": 4, "refunded": 0, "open": 1},
        "completionRate": null,
        "uniqueCounterparties": 5,
        "scanned": 280,
        "perChain": {}
    }"#;
    let parsed: Result<AgentReputation, _> = serde_json::from_str(body);
    assert!(parsed.is_ok(), "{parsed:?}");
    if let Ok(reputation) = parsed {
        assert_eq!(reputation.completion_rate, None);
        assert_eq!(reputation.unique_counterparties, 5);
        assert_eq!(reputation.as_payer.created, 3);
        assert_eq!(reputation.as_payee.received, 4);
        assert_eq!(reputation.as_payee.created, 0);
    }
}

#[test]
fn validates_evm_addresses() {
    assert!(is_evm_address("0x0000000000000000000000000000000000000001"));
    assert!(is_evm_address("0xabcdefABCDEF0123456789abcdefABCDEF012345"));
    assert!(!is_evm_address(""));
    assert!(!is_evm_address("0x1234"));
    assert!(!is_evm_address("0000000000000000000000000000000000000001"));
    assert!(!is_evm_address(
        "0xZZZZ000000000000000000000000000000000001"
    ));
}

#[tokio::test]
async fn reputation_rejects_invalid_wallet_without_a_request() {
    let client = TimotheiaClient::with_base_url("http://127.0.0.1:9");
    let result = client.agent_reputation("not-a-wallet").await;
    assert!(
        matches!(result, Err(TimotheiaError::InvalidWallet(_))),
        "{result:?}"
    );
}

#[test]
fn tool_definitions_name_their_arguments() {
    let client = TimotheiaClient::new();
    let templates = ListSettlementTemplates {
        client: client.clone(),
    };
    assert_eq!(ListSettlementTemplates::NAME, "list_settlement_templates");
    assert!(
        templates
            .parameters()
            .pointer("/properties/chain/type")
            .is_some()
    );
    assert!(!templates.description().contains("  "));

    let reputation = AgentReputationTool { client };
    assert_eq!(AgentReputationTool::NAME, "agent_reputation");
    assert_eq!(
        reputation
            .parameters()
            .pointer("/required/0")
            .and_then(|v| v.as_str()),
        Some("wallet")
    );
    assert!(!reputation.description().contains("  "));
}

#[test]
fn base_url_trailing_slash_is_trimmed() {
    let client = TimotheiaClient::with_base_url("https://example.test/api/v1/");
    assert_eq!(client.base_url, "https://example.test/api/v1");
}

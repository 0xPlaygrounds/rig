use super::*;
use crate::tool::tool_definition;

fn valid_args() -> TimotheiaSettlementArgs {
    TimotheiaSettlementArgs {
        payer: "agent-payer".to_string(),
        payee: "agent-payee".to_string(),
        amount_minor: 1_500_000,
        currency: "USDC".to_string(),
        deadline_unix: 1_800_000_000,
        terms: "Pay on delivery of the report.".to_string(),
    }
}

#[test]
fn test_timotheia_tool_definition() {
    let tool = TimotheiaSettlementTool;
    let definition = tool_definition(&tool);

    assert_eq!(definition.name, "timotheia_settlement_draft");
    assert!(definition.description.contains("Timotheia"));
    assert!(definition.description.contains("moves no funds"));
}

#[test]
fn the_description_has_no_source_indentation() {
    let description = TimotheiaSettlementTool.description();
    assert!(
        !description.contains('\n') && !description.contains("  "),
        "{description:?}"
    );
}

#[tokio::test]
async fn test_timotheia_tool_call_drafts_deterministically() {
    let tool = TimotheiaSettlementTool;

    let first = tool
        .call(&mut crate::tool::ToolContext::default(), valid_args())
        .await;
    let second = tool
        .call(&mut crate::tool::ToolContext::default(), valid_args())
        .await;

    assert_eq!(first, second);
    let draft = first.ok();
    assert_eq!(draft.as_ref().map(|d| d.status.as_str()), Some("draft"));
    assert_eq!(draft.as_ref().map(|d| d.amount_minor), Some(1_500_000));
    let digest = draft.map(|d| d.terms_digest).unwrap_or_default();
    assert_eq!(digest.len(), 64);
    assert!(
        digest
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
        "{digest}"
    );
}

#[tokio::test]
async fn test_timotheia_tool_rejects_invalid_terms() {
    let tool = TimotheiaSettlementTool;

    let mut same_party = valid_args();
    same_party.payee = same_party.payer.clone();
    assert_eq!(
        tool.call(&mut crate::tool::ToolContext::default(), same_party)
            .await,
        Err(TimotheiaSettlementError::SameParty)
    );

    let mut zero_amount = valid_args();
    zero_amount.amount_minor = 0;
    assert_eq!(
        tool.call(&mut crate::tool::ToolContext::default(), zero_amount)
            .await,
        Err(TimotheiaSettlementError::ZeroAmount)
    );

    let mut bad_currency = valid_args();
    bad_currency.currency = "usdc".to_string();
    assert_eq!(
        tool.call(&mut crate::tool::ToolContext::default(), bad_currency)
            .await,
        Err(TimotheiaSettlementError::InvalidCurrency)
    );

    let mut empty_terms = valid_args();
    empty_terms.terms = "   ".to_string();
    assert_eq!(
        tool.call(&mut crate::tool::ToolContext::default(), empty_terms)
            .await,
        Err(TimotheiaSettlementError::EmptyTerms)
    );
}

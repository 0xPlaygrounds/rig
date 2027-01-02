use super::*;

const SAMPLE: &str = r#"{
    "schema": "bull-precheck/1",
    "chain": "base",
    "verdict": "clear",
    "safeToProceed": true,
    "next": "No red flags found.",
    "reasons": [],
    "contract": null,
    "counterparty": {
        "address": "0x31980e39d8eb56f2c6407d926d320e221d431880",
        "score": {
            "settled": { "deals": 6, "distinctCounterparties": 5 }
        }
    }
}"#;

#[test]
fn parses_a_clear_verdict() {
    let report = parse_report(SAMPLE).ok();
    assert_eq!(
        report,
        Some(CounterpartyReport {
            chain: "base".to_string(),
            verdict: "clear".to_string(),
            safe_to_proceed: true,
            next: "No red flags found.".to_string(),
            reasons: Vec::new(),
            settled_deals: Some(6),
            distinct_counterparties: Some(5),
        })
    );
}

#[test]
fn missing_score_fields_stay_none() {
    let report = parse_report(
        r#"{"chain":"solana","verdict":"caution","safeToProceed":false,
            "next":"Check again.","reasons":["new wallet"]}"#,
    )
    .ok();
    assert_eq!(
        report.map(|report| (report.settled_deals, report.reasons)),
        Some((None, vec!["new wallet".to_string()]))
    );
}

#[test]
fn rejects_an_unknown_chain() {
    let tool = TimotheiaCounterpartyTool::new();
    assert!(tool.precheck_url("0xabc", "ethereum").is_err());
}

#[test]
fn builds_the_precheck_url() {
    let tool = TimotheiaCounterpartyTool::new();
    assert_eq!(
        tool.precheck_url("0xabc", "base").ok(),
        Some("https://api.timotheia.com/api/v1/precheck?counterparty=0xabc&chain=base".to_string())
    );
}

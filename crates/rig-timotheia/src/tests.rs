use super::TimotheiaClient;
use serde_json::json;

fn check(condition: bool, what: &str) -> Result<(), Box<dyn std::error::Error>> {
    if condition {
        Ok(())
    } else {
        Err(what.into())
    }
}

async fn client(server: &httpmock::MockServer) -> Result<TimotheiaClient, Box<dyn std::error::Error>> {
    let http = reqwest::Client::builder().no_proxy().build()?;
    Ok(TimotheiaClient::with_client(server.base_url(), http))
}

#[tokio::test]
async fn list_blocks_reads_the_catalog() -> Result<(), Box<dyn std::error::Error>> {
    let server = httpmock::MockServer::start_async().await;
    server
        .mock_async(|when, then| {
            when.method(httpmock::Method::GET).path("/api/v1/blocks");
            then.status(200)
                .json_body(json!({ "blocks": [{ "id": "arbiter_escrow" }] }));
        })
        .await;
    let answer = client(&server).await?.list_blocks().await?;
    check(
        answer.get("blocks").is_some(),
        "the catalog answer carries its blocks",
    )
}

#[tokio::test]
async fn dry_run_always_sends_dry_run_true() -> Result<(), Box<dyn std::error::Error>> {
    let server = httpmock::MockServer::start_async().await;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST)
                .path("/api/v1/templates")
                .json_body(json!({
                    "template": "arbiter_escrow",
                    "chain": "base",
                    "dryRun": true,
                    "amount": "20",
                }));
            then.status(200)
                .json_body(json!({ "valid": false, "dryRun": true }));
        })
        .await;
    let answer = client(&server)
        .await?
        .dry_run_template(
            "arbiter_escrow",
            Some("base"),
            Some(json!({ "amount": "20", "dryRun": false })),
        )
        .await?;
    mock.assert_async().await;
    check(
        answer.get("dryRun") == Some(&json!(true)),
        "the answer is the dry run's, even when fields tried to turn it off",
    )
}

#[tokio::test]
async fn get_agreement_passes_the_chain() -> Result<(), Box<dyn std::error::Error>> {
    let server = httpmock::MockServer::start_async().await;
    server
        .mock_async(|when, then| {
            when.method(httpmock::Method::GET)
                .path("/api/v1/agreements/42")
                .query_param("chain", "base");
            then.status(200).json_body(json!({ "id": "42" }));
        })
        .await;
    let answer = client(&server)
        .await?
        .get_agreement("42", Some("base"))
        .await?;
    check(
        answer.get("id") == Some(&json!("42")),
        "the agreement answer comes back as sent",
    )
}

use super::super::bootstrap_token_fingerprint;
use super::{
    ApiKeyRecord, next_poll_interval_seconds, normalize_poll_interval_seconds, poll_sleep_duration,
    refresh_api_key, should_retry_with_fresh_access_token_status,
};
use crate::providers::auth::tests::{
    SequenceStore, assert_lock_free_while, counting_device_handler, read_record, seed_record,
};
use crate::providers::auth::{AuthError, DeviceCodeHandler, MemoryTokenStore};
use crate::providers::copilot::auth::{AuthSource, Authenticator, STORE_KEY};
use crate::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use http::StatusCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const DEVICE_CODE_JSON: &str = r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":1}"#;

fn stored(source: AuthSource, store: &Arc<MemoryTokenStore>) -> Authenticator {
    Authenticator::new(source, store.clone(), DeviceCodeHandler::default(), false)
}

fn sample_record(fingerprint: Option<&str>) -> ApiKeyRecord {
    ApiKeyRecord {
        token: Some("copilot-token".into()),
        expires_at: Some(i64::MAX),
        endpoints: None,
        github_token: None,
        bootstrap_token_fingerprint: fingerprint.map(bootstrap_token_fingerprint),
    }
}

async fn device_sign_in(
    device: &'static str,
) -> Result<crate::providers::auth::AuthContext, AuthError> {
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(device),
        MockHttpResponse::success(r#"{"error":"authorization_pending"}"#),
    ]);
    Authenticator::new(
        AuthSource::OAuth,
        Arc::new(MemoryTokenStore::default()),
        DeviceCodeHandler::new(|_| {}),
        true,
    )
    .auth_context(&http)
    .await
}

#[test]
fn record_parsing_reuse_fingerprint_and_polling_helpers() {
    let record: ApiKeyRecord = serde_json::from_str(
        r#"{"token": "copilot-token", "expires_at": 1775791135, "endpoints": {"api": "https://api.individual.githubcopilot.com"}}"#,
    )
    .expect("parse api key record");
    assert_eq!(
        record.api_base().as_deref(),
        Some("https://api.individual.githubcopilot.com")
    );

    let tagged = sample_record(Some("github-token-a"));
    assert!(tagged.reusable_for(Some("github-token-a")));
    assert!(!tagged.reusable_for(Some("github-token-b")));
    assert!(tagged.reusable_for(None));
    let untagged = sample_record(None);
    assert!(!untagged.reusable_for(Some("github-token-a")));
    assert!(untagged.reusable_for(None));

    assert_eq!(normalize_poll_interval_seconds(None), 5);
    assert_eq!(normalize_poll_interval_seconds(Some(0)), 1);
    assert_eq!(normalize_poll_interval_seconds(Some(9)), 9);

    let denied = next_poll_interval_seconds(5, Some("access_denied"), None)
        .expect_err("access denied should fail");
    assert_eq!(denied.to_string(), "GitHub device authorization was denied");
    let unknown = next_poll_interval_seconds(
        5,
        Some("device_flow_disabled"),
        Some("OAuth app device flow is disabled"),
    )
    .expect_err("device flow disabled should fail");
    assert_eq!(
        unknown.to_string(),
        "GitHub device authorization failed: device_flow_disabled (OAuth app device flow is disabled)"
    );

    for (status, expected) in [
        (Some(StatusCode::UNAUTHORIZED), true),
        (Some(StatusCode::FORBIDDEN), true),
        (Some(StatusCode::BAD_GATEWAY), false),
        (None, false),
    ] {
        assert_eq!(
            should_retry_with_fresh_access_token_status(status),
            expected
        );
    }

    use std::time::{Duration, Instant};
    let now = Instant::now();
    let at = |left: Duration| now.checked_add(left).expect("deadline is representable");
    for (interval, start, end, expected) in [
        (
            60,
            now,
            at(Duration::from_millis(250)),
            Duration::from_millis(250),
        ),
        (5, now, at(Duration::from_secs(30)), Duration::from_secs(5)),
        (5, now, now, Duration::ZERO),
        (5, at(Duration::from_secs(1)), now, Duration::ZERO),
    ] {
        assert_eq!(poll_sleep_duration(interval, start, end), expected);
    }

    assert_eq!(bootstrap_token_fingerprint("abc"), "ba7816bf8f01cfea");
}

#[tokio::test]
async fn stored_session_reuse_exchange_revocation_and_error_paths() -> anyhow::Result<()> {
    let empty_err = stored(AuthSource::OAuth, &Arc::new(MemoryTokenStore::default()))
        .auth_context_oauth(&RecordingHttpClient::new(""))
        .await
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    anyhow::ensure!(
        empty_err.contains("GitHub Copilot sign-in required"),
        "{empty_err}"
    );

    let fixture = serde_json::json!({
        "github_token": "synthetic-bootstrap",
        "token": "synthetic-cached-copilot-key",
        "expires_at": i64::MAX,
        "endpoints": { "api": "https://cached-copilot.example.invalid" },
        "bootstrap_token_fingerprint": bootstrap_token_fingerprint("synthetic-bootstrap")
    });
    let store = Arc::new(MemoryTokenStore::default());
    seed_record(&store, STORE_KEY, &fixture).await?;
    let http = RecordingHttpClient::new("");
    let auth = stored(AuthSource::OAuth, &store);
    let oauth = auth.auth_context_oauth(&http).await?;
    let explicit = auth
        .auth_context_with_github_access_token(&http, "synthetic-bootstrap")
        .await?;
    anyhow::ensure!(
        http.requests().is_empty(),
        "a fresh session must not exchange"
    );
    for context in [oauth, explicit] {
        anyhow::ensure!(context.api_key.expose() == "synthetic-cached-copilot-key");
        anyhow::ensure!(
            context.api_base.as_deref() == Some("https://cached-copilot.example.invalid")
        );
    }
    anyhow::ensure!(
        read_record(&store, STORE_KEY).await? == fixture,
        "kept record changed"
    );

    let store = Arc::new(MemoryTokenStore::default());
    seed_record(
        &store,
        STORE_KEY,
        &serde_json::json!({ "github_token": "gho_synthetic", "token": "old", "expires_at": 0 }),
    )
    .await?;
    let http = RecordingHttpClient::new(r#"{"token":"tid=new","expires_at":4102444800}"#);
    let context = stored(AuthSource::OAuth, &store)
        .auth_context_oauth(&http)
        .await?;
    anyhow::ensure!(context.api_key.expose() == "tid=new");
    anyhow::ensure!(http.requests().len() == 1, "one exchange");
    let record = read_record(&store, STORE_KEY).await?;
    anyhow::ensure!(record.get("github_token") == Some(&"gho_synthetic".into()));
    anyhow::ensure!(record.get("token") == Some(&"tid=new".into()));
    anyhow::ensure!(
        record.get("bootstrap_token_fingerprint")
            == Some(&bootstrap_token_fingerprint("gho_synthetic").into())
    );

    let store = Arc::new(MemoryTokenStore::default());
    seed_record(
        &store,
        STORE_KEY,
        &serde_json::json!({ "github_token": "gho_revoked" }),
    )
    .await?;
    let http = RecordingHttpClient::with_error(StatusCode::UNAUTHORIZED, "Bad credentials");
    let err = stored(AuthSource::OAuth, &store)
        .auth_context_oauth(&http)
        .await
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    anyhow::ensure!(err.contains("GitHub Copilot sign-in required"), "{err}");
    anyhow::ensure!(
        read_record(&store, STORE_KEY)
            .await?
            .get("github_token")
            .is_none()
    );

    let read_only = Authenticator::new(
        AuthSource::GitHubAccessToken("gho_synthetic".into()),
        SequenceStore::read_only(),
        DeviceCodeHandler::default(),
        false,
    );
    let save_err = read_only
        .auth_context(&RecordingHttpClient::new(
            r#"{"token":"tid=new","expires_at":4102444800}"#,
        ))
        .await;
    anyhow::ensure!(matches!(save_err, Err(AuthError::Store(_))), "{save_err:?}");

    let blank_err = refresh_api_key(
        &RecordingHttpClient::new(r#"{"token": "  "}"#),
        "synthetic-bootstrap",
    )
    .await
    .err()
    .map(|e| e.to_string())
    .unwrap_or_default();
    anyhow::ensure!(blank_err.contains("did not include a token"), "{blank_err}");
    Ok(())
}

#[tokio::test]
async fn device_sign_in_keeps_both_tokens_in_the_store() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(DEVICE_CODE_JSON),
        MockHttpResponse::success(r#"{"access_token":"gho_fresh"}"#),
        MockHttpResponse::success(r#"{"token":"tid=fresh","expires_at":4102444800}"#),
    ]);
    let shown = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = shown.clone();
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::new(move |prompt| {
            if let Ok(mut codes) = seen.lock() {
                codes.push(prompt.user_code);
            }
        }),
        true,
    );
    anyhow::ensure!(
        format!("{auth:?}").starts_with("Authenticator { source: OAuth"),
        "{auth:?}"
    );
    let context = auth.auth_context(&http).await?;
    anyhow::ensure!(context.api_key.expose() == "tid=fresh");
    anyhow::ensure!(shown.lock().map(|c| c.clone()).unwrap_or_default() == ["UC-1"]);
    let record = read_record(&store, STORE_KEY).await?;
    anyhow::ensure!(record.get("github_token") == Some(&"gho_fresh".into()));
    anyhow::ensure!(record.get("token") == Some(&"tid=fresh".into()));
    Ok(())
}

#[tokio::test]
async fn device_polling_expiry_and_unrepresentable_expiry() {
    let waited = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        device_sign_in(
            r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":60,"expires_in":1}"#,
        ),
    )
    .await;
    assert!(
        matches!(&waited, Ok(Err(AuthError::SignIn { detail, .. })) if detail.contains("Timed out")),
        "{waited:?}"
    );
    let result = device_sign_in(
        r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","expires_in":18446744073709551615}"#,
    )
    .await;
    assert!(
        matches!(&result, Err(AuthError::SignIn { detail, .. }) if detail.contains("expiry")),
        "{result:?}"
    );
}

#[tokio::test]
async fn device_flow_does_not_hold_the_store_lock() -> anyhow::Result<()> {
    use crate::providers::auth::FileTokenStore;
    let dir = assert_fs::TempDir::new()?;
    let store = FileTokenStore::new(dir.path());
    let mut replies = vec![MockHttpResponse::success(DEVICE_CODE_JSON)];
    replies
        .extend((0..10).map(|_| MockHttpResponse::success(r#"{"error":"authorization_pending"}"#)));
    let http = SequencedHttpClient::new(replies);
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::new(|_| {}),
        true,
    );
    assert_lock_free_while(&store, STORE_KEY, auth.auth_context(&http)).await
}

#[tokio::test]
async fn concurrent_device_sign_ins_on_clones_run_one_flow() -> anyhow::Result<()> {
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(DEVICE_CODE_JSON),
        MockHttpResponse::success(r#"{"error":"authorization_pending"}"#),
        MockHttpResponse::success(r#"{"access_token":"gho_fresh"}"#),
        MockHttpResponse::success(r#"{"token":"tid=fresh","expires_at":4102444800}"#),
    ]);
    let (handler, shown) = counting_device_handler();
    let auth = Authenticator::new(
        AuthSource::OAuth,
        MemoryTokenStore::default(),
        handler,
        true,
    );
    let other = auth.clone();
    let (first, second) = tokio::join!(auth.auth_context(&http), other.auth_context(&http));
    anyhow::ensure!(first?.api_key.expose() == "tid=fresh");
    anyhow::ensure!(second?.api_key.expose() == "tid=fresh");
    anyhow::ensure!(shown.load(Ordering::SeqCst) == 1);
    Ok(())
}

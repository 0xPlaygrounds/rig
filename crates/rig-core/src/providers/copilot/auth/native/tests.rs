use super::super::bootstrap_token_fingerprint;
use super::{
    ApiKeyRecord, next_poll_interval_seconds, normalize_poll_interval_seconds, poll_sleep_duration,
    refresh_api_key, should_retry_with_fresh_access_token_status,
};
use crate::providers::auth::{AuthError, DeviceCodeHandler, MemoryTokenStore, TokenStore};
use crate::providers::copilot::auth::{AuthSource, Authenticator, STORE_KEY};
use crate::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use crate::wasm_compat::WasmBoxedFuture;
use http::StatusCode;
use std::sync::Arc;

#[test]
fn api_key_record_parses_dynamic_api_base() {
    let record: ApiKeyRecord = serde_json::from_str(
        r#"{
                "token": "copilot-token",
                "expires_at": 1775791135,
                "endpoints": {
                    "api": "https://api.individual.githubcopilot.com"
                }
            }"#,
    )
    .expect("parse api key record");

    assert_eq!(
        record.api_base().as_deref(),
        Some("https://api.individual.githubcopilot.com")
    );
}

#[tokio::test]
async fn noninteractive_oauth_requires_sign_in_instead_of_device_flow() {
    let auth = Authenticator::new(
        AuthSource::OAuth,
        MemoryTokenStore::default(),
        DeviceCodeHandler::default(),
        false,
    );
    let err = auth
        .auth_context_oauth(&RecordingHttpClient::new(""))
        .await
        .expect_err("missing cached auth should not start device flow")
        .to_string();

    assert!(err.contains("GitHub Copilot sign-in required"), "{err}");
}

#[test]
fn api_key_record_reuse_requires_matching_bootstrap_token_for_explicit_auth() {
    let record = ApiKeyRecord {
        token: Some("copilot-token".into()),
        expires_at: Some(i64::MAX),
        endpoints: None,
        github_token: None,
        bootstrap_token_fingerprint: Some(bootstrap_token_fingerprint("github-token-a")),
    };

    assert!(record.reusable_for(Some("github-token-a")));
    assert!(!record.reusable_for(Some("github-token-b")));
}

#[test]
fn api_key_record_oauth_reuse_requires_match_when_bootstrap_token_is_available() {
    let record = ApiKeyRecord {
        token: Some("copilot-token".into()),
        expires_at: Some(i64::MAX),
        endpoints: None,
        github_token: None,
        bootstrap_token_fingerprint: Some(bootstrap_token_fingerprint("github-token-a")),
    };

    assert!(record.reusable_for(Some("github-token-a")));
    assert!(!record.reusable_for(Some("github-token-b")));
    assert!(record.reusable_for(None));
}

#[test]
fn api_key_record_without_fingerprint_forces_refresh_when_bootstrap_token_is_known() {
    let record = ApiKeyRecord {
        token: Some("copilot-token".into()),
        expires_at: Some(i64::MAX),
        endpoints: None,
        github_token: None,
        bootstrap_token_fingerprint: None,
    };

    assert!(!record.reusable_for(Some("github-token-a")));
    assert!(record.reusable_for(None));
}

#[test]
fn poll_interval_defaults_and_clamps() {
    assert_eq!(normalize_poll_interval_seconds(None), 5);
    assert_eq!(normalize_poll_interval_seconds(Some(0)), 1);
    assert_eq!(normalize_poll_interval_seconds(Some(9)), 9);
}

#[test]
fn poll_interval_rejects_terminal_errors() {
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
}

#[test]
fn stale_access_token_retries_only_on_auth_failures() {
    assert!(should_retry_with_fresh_access_token_status(Some(
        StatusCode::UNAUTHORIZED
    )));
    assert!(should_retry_with_fresh_access_token_status(Some(
        StatusCode::FORBIDDEN
    )));
    assert!(!should_retry_with_fresh_access_token_status(Some(
        StatusCode::BAD_GATEWAY
    )));
    assert!(!should_retry_with_fresh_access_token_status(None));
}

/// The authenticator for `source` over `store`, never starting a device
/// flow.
fn stored(source: AuthSource, store: &Arc<MemoryTokenStore>) -> Authenticator {
    Authenticator::new(source, store.clone(), DeviceCodeHandler::default(), false)
}

async fn seed(store: &MemoryTokenStore, record: &serde_json::Value) -> anyhow::Result<()> {
    store
        .save(STORE_KEY, &record.to_string())
        .await
        .map_err(anyhow::Error::from_boxed)
}

async fn kept(store: &MemoryTokenStore) -> anyhow::Result<serde_json::Value> {
    let text = store
        .load(STORE_KEY)
        .await
        .map_err(anyhow::Error::from_boxed)?
        .unwrap_or_default();
    Ok(serde_json::from_str(&text)?)
}

/// Reuse of a kept session is a local contract, not a provider response.
#[tokio::test]
async fn kept_session_is_reused_unchanged() -> anyhow::Result<()> {
    let fixture = serde_json::json!({
        "github_token": "synthetic-bootstrap",
        "token": "synthetic-cached-copilot-key",
        "expires_at": i64::MAX,
        "endpoints": { "api": "https://cached-copilot.example.invalid" },
        "bootstrap_token_fingerprint": bootstrap_token_fingerprint("synthetic-bootstrap")
    });
    let store = Arc::new(MemoryTokenStore::default());
    seed(&store, &fixture).await?;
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
        anyhow::ensure!(
            context.api_key.expose() == "synthetic-cached-copilot-key",
            "kept API key changed"
        );
        anyhow::ensure!(
            context.api_base.as_deref() == Some("https://cached-copilot.example.invalid"),
            "kept API endpoint changed"
        );
    }
    anyhow::ensure!(kept(&store).await? == fixture, "kept record changed");
    Ok(())
}

/// An expired session is exchanged again with the kept GitHub token, and
/// the new session is kept with it. The exchange reply is synthetic: what
/// is under test is where the result goes.
#[tokio::test]
async fn exchange_keeps_the_github_token_and_the_new_session() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    seed(
        &store,
        &serde_json::json!({ "github_token": "gho_synthetic", "token": "old", "expires_at": 0 }),
    )
    .await?;
    let http = RecordingHttpClient::new(r#"{"token":"tid=new","expires_at":4102444800}"#);
    let context = stored(AuthSource::OAuth, &store)
        .auth_context_oauth(&http)
        .await?;
    anyhow::ensure!(context.api_key.expose() == "tid=new");
    anyhow::ensure!(http.requests().len() == 1, "one exchange");
    let record = kept(&store).await?;
    anyhow::ensure!(record.get("github_token") == Some(&"gho_synthetic".into()));
    anyhow::ensure!(record.get("token") == Some(&"tid=new".into()));
    anyhow::ensure!(
        record.get("bootstrap_token_fingerprint")
            == Some(&bootstrap_token_fingerprint("gho_synthetic").into())
    );
    Ok(())
}

/// A GitHub token the exchange refuses is forgotten in the store before
/// the sign-in it then needs.
#[tokio::test]
async fn a_refused_github_token_is_forgotten() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    seed(
        &store,
        &serde_json::json!({ "github_token": "gho_revoked" }),
    )
    .await?;
    let http = RecordingHttpClient::with_error(StatusCode::UNAUTHORIZED, "Bad credentials");
    let err = stored(AuthSource::OAuth, &store)
        .auth_context_oauth(&http)
        .await
        .err()
        .map(|err| err.to_string())
        .unwrap_or_default();
    anyhow::ensure!(err.contains("GitHub Copilot sign-in required"), "{err}");
    anyhow::ensure!(kept(&store).await?.get("github_token").is_none());
    Ok(())
}

/// A device sign-in keeps the GitHub token and the session it exchanges
/// for in the application's store. The GitHub and exchange replies are
/// synthetic: what is under test is where the results go.
#[tokio::test]
async fn device_sign_in_keeps_both_tokens_in_the_store() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(
            r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":1}"#,
        ),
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
    anyhow::ensure!(
        shown.lock().map(|codes| codes.clone()).unwrap_or_default() == ["UC-1"],
        "the handler shows the code"
    );
    let record = kept(&store).await?;
    anyhow::ensure!(record.get("github_token") == Some(&"gho_fresh".into()));
    anyhow::ensure!(record.get("token") == Some(&"tid=fresh".into()));
    Ok(())
}

/// A device sign-in whose code GitHub answered with `device`, then with
/// a pending authorization.
async fn device_sign_in(
    device: &'static str,
) -> Result<crate::providers::auth::AuthContext, AuthError> {
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(device),
        MockHttpResponse::success(r#"{"error":"authorization_pending"}"#),
    ]);
    let store = Arc::new(MemoryTokenStore::default());
    Authenticator::new(
        AuthSource::OAuth,
        store,
        DeviceCodeHandler::new(|_| {}),
        true,
    )
    .auth_context(&http)
    .await
}

/// The wait between polls ends at the code's expiry, not a full interval
/// past it.
#[tokio::test]
async fn device_polling_stops_waiting_at_the_expiry() {
    let waited = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        device_sign_in(
            r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":60,"expires_in":1}"#,
        ),
    )
    .await;
    assert!(
        matches!(&waited, Ok(Err(AuthError::Message(message))) if message.contains("Timed out")),
        "{waited:?}"
    );
}

/// The wait between polls is the interval, cut short at the expiry.
#[test]
fn the_poll_sleep_is_capped_at_the_time_left() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let at = |left: Duration| now.checked_add(left).expect("deadline is representable");
    assert_eq!(
        poll_sleep_duration(60, now, at(Duration::from_millis(250))),
        Duration::from_millis(250)
    );
    assert_eq!(
        poll_sleep_duration(5, now, at(Duration::from_secs(30))),
        Duration::from_secs(5)
    );
    assert_eq!(poll_sleep_duration(5, now, now), Duration::ZERO);
    assert_eq!(
        poll_sleep_duration(5, at(Duration::from_secs(1)), now),
        Duration::ZERO
    );
}

/// An expiry no clock can represent is an error, not a panic.
#[tokio::test]
async fn an_unrepresentable_device_expiry_is_an_error() {
    let result = device_sign_in(
        r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","expires_in":18446744073709551615}"#,
    )
    .await;
    assert!(
        matches!(&result, Err(AuthError::Message(message)) if message.contains("expiry")),
        "{result:?}"
    );
}

/// A store that loads nothing and saves nothing.
struct ReadOnlyVault;

impl TokenStore for ReadOnlyVault {
    fn load<'a>(
        &'a self,
        _: &'a str,
    ) -> WasmBoxedFuture<'a, Result<Option<String>, Box<dyn std::error::Error + Send + Sync>>> {
        Box::pin(async { Ok(None) })
    }

    fn save<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
    ) -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error + Send + Sync>>> {
        Box::pin(async { Err("the vault is read-only".into()) })
    }

    fn delete<'a>(
        &'a self,
        _: &'a str,
    ) -> WasmBoxedFuture<'a, Result<(), Box<dyn std::error::Error + Send + Sync>>> {
        Box::pin(async { Err("the vault is read-only".into()) })
    }
}

/// A session the store cannot keep fails the request.
#[tokio::test]
async fn a_failed_save_fails_the_request() {
    let auth = Authenticator::new(
        AuthSource::GitHubAccessToken("gho_synthetic".into()),
        ReadOnlyVault,
        DeviceCodeHandler::default(),
        false,
    );
    let http = RecordingHttpClient::new(r#"{"token":"tid=new","expires_at":4102444800}"#);
    let err = auth
        .auth_context(&http)
        .await
        .expect_err("the session cannot be kept");
    assert!(matches!(err, AuthError::Store(_)), "{err}");
}

#[tokio::test]
async fn api_key_exchange_rejects_a_blank_token() {
    let http = RecordingHttpClient::new(r#"{"token": "  "}"#);
    let err = refresh_api_key(&http, "synthetic-bootstrap")
        .await
        .expect_err("a blank API key cannot authenticate")
        .to_string();

    assert!(err.contains("did not include a token"), "{err}");
}

/// While the device flow waits for the user, the store's lock is free.
#[tokio::test]
async fn device_flow_does_not_hold_the_store_lock() -> anyhow::Result<()> {
    use crate::providers::auth::FileTokenStore;
    let dir = assert_fs::TempDir::new()?;
    let store = FileTokenStore::new(dir.path());
    let mut replies = vec![MockHttpResponse::success(
        r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":1}"#,
    )];
    replies
        .extend((0..10).map(|_| MockHttpResponse::success(r#"{"error":"authorization_pending"}"#)));
    let http = SequencedHttpClient::new(replies);
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::new(|_| {}),
        true,
    );
    let other_process = store.with_lock_wait(std::time::Duration::from_millis(200));
    tokio::select! {
        ended = auth.auth_context(&http) => anyhow::bail!("the flow ended early: {:?}", ended.map(|_| ())),
        lock = async {
            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
            other_process.lock(STORE_KEY).await
        } => {
            if let Err(error) = lock {
                anyhow::bail!("lock refused while the device flow waits for the user: {error}");
            }
        }
    }
    Ok(())
}

/// Two clones signing in at once run one device flow: the second waits for
/// the first and takes the session it kept.
#[tokio::test]
async fn concurrent_device_sign_ins_on_clones_run_one_flow() -> anyhow::Result<()> {
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(
            r#"{"device_code":"dc","user_code":"UC-1","verification_uri":"https://github.com/login/device","interval":1}"#,
        ),
        // The first flow waits a poll, so the second call runs meanwhile.
        MockHttpResponse::success(r#"{"error":"authorization_pending"}"#),
        MockHttpResponse::success(r#"{"access_token":"gho_fresh"}"#),
        MockHttpResponse::success(r#"{"token":"tid=fresh","expires_at":4102444800}"#),
    ]);
    let shown = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = shown.clone();
    let auth = Authenticator::new(
        AuthSource::OAuth,
        MemoryTokenStore::default(),
        DeviceCodeHandler::new(move |_| {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }),
        true,
    );
    let other = auth.clone();
    let (first, second) = tokio::join!(auth.auth_context(&http), other.auth_context(&http));
    anyhow::ensure!(first?.api_key.expose() == "tid=fresh");
    anyhow::ensure!(second?.api_key.expose() == "tid=fresh");
    anyhow::ensure!(shown.load(std::sync::atomic::Ordering::SeqCst) == 1);
    Ok(())
}

/// The stored fingerprint is a SHA-256 prefix, so it reads the same after a
/// toolchain update.
#[test]
fn bootstrap_token_fingerprint_is_a_sha256_prefix() {
    assert_eq!(bootstrap_token_fingerprint("abc"), "ba7816bf8f01cfea");
}

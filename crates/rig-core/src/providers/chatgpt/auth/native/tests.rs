use super::{
    DeviceCodeResponse, OAuthErrorResponse, OAuthTokenResponse, build_auth_record,
    extract_expiration_timestamp, format_refresh_error, poll_device_authorization,
    should_reauthenticate_after_refresh,
};
use crate::providers::auth::tests::{
    FailingStore, SequenceStore, assert_lock_free_while, counting_device_handler, read_record,
    seed_record,
};
use crate::providers::auth::{AuthError, DeviceCodeHandler, MemoryTokenStore, TokenStore};
use crate::providers::chatgpt::auth::{AuthSource, Authenticator, STORE_KEY, SignedOut};
use crate::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use http::StatusCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn stored(store: &Arc<MemoryTokenStore>) -> Authenticator {
    Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::default(),
        false,
    )
}

fn device_sign_in() -> SequencedHttpClient {
    SequencedHttpClient::new([
        MockHttpResponse::success(r#"{"device_auth_id":"d1","user_code":"UC-1","interval":"1"}"#),
        MockHttpResponse::success(r#"{"authorization_code":"code","code_verifier":"verifier"}"#),
        MockHttpResponse::success(r#"{"access_token":"fresh","refresh_token":"fresh-refresh"}"#),
    ])
}

#[test]
fn pure_oauth_helpers_parsing_refresh_errors_and_expiry() {
    for (case, interval) in [("numeric", "5"), ("string", r#""5""#)] {
        let response: DeviceCodeResponse = serde_json::from_str(&format!(
            r#"{{"device_auth_id": "deviceauth_123", "user_code": "ABCD-EFGH", "interval": {interval}}}"#
        ))
        .unwrap_or_else(|e| panic!("{case}: device code response: {e}"));
        let parsed = response
            .interval
            .as_ref()
            .and_then(crate::json_utils::Lenient::as_u64_lenient);
        assert_eq!(parsed, Some(5), "{case}");
    }

    for (status, code, expected) in [
        (StatusCode::BAD_REQUEST, Some("invalid_grant"), true),
        (StatusCode::UNAUTHORIZED, Some("invalid_grant"), true),
        (StatusCode::BAD_GATEWAY, Some("invalid_grant"), false),
        (StatusCode::BAD_REQUEST, Some("invalid_request"), false),
        (StatusCode::UNAUTHORIZED, None, false),
    ] {
        assert_eq!(should_reauthenticate_after_refresh(status, code), expected);
    }

    let reply = |error: Option<&str>, description: Option<&str>| OAuthErrorResponse {
        error: error.map(str::to_owned),
        error_description: description.map(str::to_owned),
    };
    for (oauth_error, body, expected) in [
        (
            reply(Some("temporarily_unavailable"), Some("please retry")),
            "",
            " temporarily_unavailable (please retry)",
        ),
        (reply(Some("denied"), Some(" ")), "raw", " denied"),
        (reply(None, Some(" why ")), "", " unknown_error (why)"),
        (reply(None, None), "raw", " raw"),
        (reply(None, None), "  ", ""),
    ] {
        assert_eq!(
            format_refresh_error(StatusCode::BAD_GATEWAY, Some(&oauth_error), body),
            format!("ChatGPT token refresh failed: 502 Bad Gateway{expected}")
        );
    }

    let record = build_auth_record(
        OAuthTokenResponse {
            access_token: "access-token".into(),
            refresh_token: None,
            id_token: None,
        },
        Some("cached-refresh-token".into()),
    );
    assert_eq!(
        record.refresh_token.as_deref(),
        Some("cached-refresh-token")
    );

    use base64::Engine;
    let claims = base64::prelude::BASE64_URL_SAFE_NO_PAD.encode(r#"{"exp":18446744073709551615}"#);
    let expires_at = extract_expiration_timestamp(&format!("header.{claims}.signature"));
    assert_eq!(expires_at, Some(i64::MAX));
    assert!(!crate::providers::auth::token_expired(expires_at, 60));

    use super::browser::{authorize_url, pkce_challenge, random_token};
    let url = authorize_url(
        "http://127.0.0.1:1455/auth/callback",
        "challenge-123",
        "state-456",
        "rig",
    );
    let parsed = url::Url::parse(&url).expect("authorize url parses");
    assert_eq!(
        format!("{}{}", parsed.origin().ascii_serialization(), parsed.path()),
        "https://auth.openai.com/oauth/authorize"
    );
    let query: std::collections::HashMap<String, String> =
        parsed.query_pairs().into_owned().collect();
    for (key, value) in [
        ("redirect_uri", "http://127.0.0.1:1455/auth/callback"),
        ("code_challenge", "challenge-123"),
        ("state", "state-456"),
        ("originator", "rig"),
    ] {
        assert_eq!(query.get(key).map(String::as_str), Some(value), "{key}");
    }
    assert_eq!(
        pkce_challenge("dBjftJeZ4CVP-mJ92K9XmOkXVMtKtV0eGWWjqtdbr8vE"),
        "2M9avNSz_FoDqpmzPAJTqw8c_f5UqtRV8Hb2lkcHnUA"
    );
    let verifier = random_token(4);
    assert_eq!(verifier.len(), 86, "64 bytes in unpadded base64");
    assert_ne!(verifier, random_token(4));
}

#[tokio::test]
async fn cached_refresh_rotation_and_store_failure_paths() -> anyhow::Result<()> {
    let empty_err = stored(&Arc::new(MemoryTokenStore::default()))
        .auth_context(&RecordingHttpClient::new(""))
        .await
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    anyhow::ensure!(
        empty_err.contains("ChatGPT sign-in required"),
        "{empty_err}"
    );

    let fixture = serde_json::json!({
        "access_token": "synthetic-cached-chatgpt-token",
        "refresh_token": "synthetic-cached-refresh-token",
        "id_token": null,
        "expires_at": i64::MAX,
        "account_id": "synthetic-cached-account"
    });
    let store = Arc::new(MemoryTokenStore::default());
    seed_record(&store, STORE_KEY, &fixture).await?;
    let http = RecordingHttpClient::new("");
    let context = stored(&store).auth_context(&http).await?;
    anyhow::ensure!(
        http.requests().is_empty(),
        "a fresh credential must not refresh"
    );
    anyhow::ensure!(context.api_key.expose() == "synthetic-cached-chatgpt-token");
    anyhow::ensure!(context.account_id.as_deref() == Some("synthetic-cached-account"));
    anyhow::ensure!(
        read_record(&store, STORE_KEY).await? == fixture,
        "kept credential changed"
    );

    let store = Arc::new(MemoryTokenStore::default());
    let expired = serde_json::json!({"access_token": "synthetic-expired-token", "refresh_token": "synthetic-old-refresh", "expires_at": 0});
    seed_record(&store, STORE_KEY, &expired).await?;
    let http = RecordingHttpClient::new(
        r#"{"access_token":"synthetic-new-token","refresh_token":"synthetic-new-refresh"}"#,
    );
    let context = stored(&store).auth_context(&http).await?;
    anyhow::ensure!(context.api_key.expose() == "synthetic-new-token");
    anyhow::ensure!(
        http.requests().first().map(|r| r.uri.as_str())
            == Some("https://auth.openai.com/oauth/token")
    );
    let record = read_record(&store, STORE_KEY).await?;
    anyhow::ensure!(record.get("access_token") == Some(&"synthetic-new-token".into()));
    anyhow::ensure!(record.get("refresh_token") == Some(&"synthetic-new-refresh".into()));

    let live = serde_json::json!({ "access_token": "live", "expires_at": i64::MAX });
    let cached_auth = Authenticator::new(
        AuthSource::OAuth,
        SequenceStore::new([Some(live.to_string())]),
        DeviceCodeHandler::default(),
        false,
    );
    let empty_http = RecordingHttpClient::new("");
    for a in [&cached_auth, &cached_auth.clone(), &cached_auth] {
        anyhow::ensure!(a.auth_context(&empty_http).await?.api_key.expose() == "live");
    }
    cached_auth.forget();
    anyhow::ensure!(cached_auth.auth_context(&empty_http).await.is_err());

    let stale = serde_json::json!({ "refresh_token": "spent", "expires_at": 0 });
    let rotated = serde_json::json!({
        "access_token": "rotated-by-another-client",
        "refresh_token": "rotated",
        "expires_at": i64::MAX
    });
    let http =
        RecordingHttpClient::with_error(StatusCode::BAD_REQUEST, r#"{"error":"invalid_grant"}"#);
    let spent_auth = Authenticator::new(
        AuthSource::OAuth,
        SequenceStore::new([Some(stale.to_string()), Some(rotated.to_string())]),
        DeviceCodeHandler::default(),
        false,
    );
    anyhow::ensure!(
        spent_auth.auth_context(&http).await?.api_key.expose() == "rotated-by-another-client"
    );
    anyhow::ensure!(http.requests().len() == 1);

    let store = Arc::new(MemoryTokenStore::default());
    seed_record(&store, STORE_KEY, &expired).await?;
    let http = RecordingHttpClient::with_error(
        StatusCode::BAD_REQUEST,
        r#"{"error":"invalid_grant","error_description":"refresh token already used"}"#,
    );
    let err = match stored(&store).auth_context(&http).await {
        Ok(_) => anyhow::bail!("a refused refresh succeeded"),
        Err(e) => e.to_string(),
    };
    anyhow::ensure!(err.contains("ChatGPT sign-in required"), "got: {err}");

    let ro = Authenticator::new(
        AuthSource::OAuth,
        SequenceStore::read_only(),
        DeviceCodeHandler::default(),
        true,
    );
    anyhow::ensure!(matches!(
        ro.auth_context(&device_sign_in()).await,
        Err(AuthError::Store(_))
    ));

    let http = RecordingHttpClient::new("");
    let locked = Authenticator::new(
        AuthSource::OAuth,
        FailingStore("the vault is locked"),
        DeviceCodeHandler::default(),
        true,
    );
    let err = match locked.auth_context(&http).await {
        Ok(_) => anyhow::bail!("locked vault succeeded"),
        Err(e) => e,
    };
    anyhow::ensure!(
        matches!(err, AuthError::Store(_)) && err.to_string().contains("the vault is locked"),
        "{err}"
    );
    anyhow::ensure!(http.requests().is_empty());
    Ok(())
}

#[tokio::test]
async fn device_sign_in_and_sign_out_flows() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::default(),
        true,
    )
    .with_device_code_handler(DeviceCodeHandler::new(|_| {}));
    anyhow::ensure!(
        format!("{auth:?}").starts_with("Authenticator { source: OAuth"),
        "{auth:?}"
    );
    let context = auth.auth_context(&device_sign_in()).await?;
    anyhow::ensure!(context.api_key.expose() == "fresh");
    let record = read_record(&store, STORE_KEY).await?;
    anyhow::ensure!(record.get("refresh_token") == Some(&"fresh-refresh".into()));

    let store = Arc::new(MemoryTokenStore::default());
    seed_record(
        &store,
        STORE_KEY,
        &serde_json::json!({"access_token": "synthetic-access", "refresh_token": "synthetic-refresh", "expires_at": i64::MAX}),
    )
    .await?;
    let http = RecordingHttpClient::new("");
    let auth = stored(&store);
    let signed_out = auth.sign_out(&http).await?;
    anyhow::ensure!(
        matches!(signed_out, SignedOut::Forgotten { revoked: Ok(()) }),
        "{signed_out:?}"
    );
    let sent: Vec<(String, String)> = http
        .requests()
        .into_iter()
        .map(|r| (r.uri, String::from_utf8_lossy(&r.body).into_owned()))
        .collect();
    let revoke = "https://auth.openai.com/api/accounts/oauth/revoke".to_owned();
    anyhow::ensure!(
        sent == [
            (revoke.clone(), "token=synthetic-refresh&token_type_hint=refresh_token&client_id=app_EMoamEEZ73f0CkXaXp7hrann".to_owned()),
            (revoke, "token=synthetic-access&token_type_hint=access_token&client_id=app_EMoamEEZ73f0CkXaXp7hrann".to_owned()),
        ],
        "{sent:?}"
    );
    anyhow::ensure!(store.load(STORE_KEY).await?.is_none());
    anyhow::ensure!(matches!(
        auth.sign_out(&http).await?,
        SignedOut::NotSignedIn
    ));

    let store = Arc::new(MemoryTokenStore::default());
    store
        .save(STORE_KEY, r#"{"refresh_token":"synthetic-refresh"}"#)
        .await?;
    let http = SequencedHttpClient::new([MockHttpResponse::error(
        StatusCode::SERVICE_UNAVAILABLE,
        "down",
    )]);
    let signed_out = stored(&store).sign_out(&http).await?;
    anyhow::ensure!(
        matches!(&signed_out, SignedOut::Forgotten { revoked: Err(why) } if why.to_string().contains("refresh_token")),
        "{signed_out:?}"
    );
    anyhow::ensure!(store.load(STORE_KEY).await?.is_none());
    Ok(())
}

#[tokio::test]
async fn a_supplied_browser_opener_is_called_with_the_sign_in_page() -> anyhow::Result<()> {
    let opened = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen = opened.clone();
    let (landed, page_shown) = std::sync::mpsc::channel();
    let auth = stored(&Arc::new(MemoryTokenStore::default()))
        .with_app_name("Example & Co")
        .with_browser_opener(move |url| {
            if let Ok(mut seen) = seen.lock() {
                seen.push(url.to_owned());
            }
            let Some(denied) = denied_callback(url) else {
                return false;
            };
            let landed = landed.clone();
            std::thread::spawn(move || {
                if let Ok(mut stream) = std::net::TcpStream::connect(denied.0) {
                    use std::io::{Read, Write};
                    write!(
                        stream,
                        "GET {} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                        denied.1
                    )
                    .ok();
                    let mut page = String::new();
                    stream.read_to_string(&mut page).ok();
                    landed.send(page).ok();
                }
            });
            true
        });
    let mut prompted = None;
    let signed_in = auth
        .sign_in_with_browser(&RecordingHttpClient::new(""), |page| prompted = Some(page))
        .await;
    anyhow::ensure!(
        matches!(&signed_in, Err(AuthError::SignIn { detail, .. }) if detail.contains("access_denied")),
        "{signed_in:?}"
    );
    let page = prompted.ok_or_else(|| anyhow::anyhow!("no prompt"))?;
    anyhow::ensure!(page.browser_launched);
    let opened = opened
        .lock()
        .map_err(|_| anyhow::anyhow!("poisoned"))?
        .clone();
    anyhow::ensure!(opened == [page.authorize_url], "{opened:?}");
    let landed = page_shown.recv_timeout(std::time::Duration::from_secs(10))?;
    anyhow::ensure!(landed.contains("Return to Example &amp; Co."), "{landed}");
    Ok(())
}

fn denied_callback(authorize_url: &str) -> Option<(std::net::SocketAddr, String)> {
    let url = url::Url::parse(authorize_url).ok()?;
    let pairs: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
    let redirect = url::Url::parse(pairs.get("redirect_uri")?).ok()?;
    let address = redirect.socket_addrs(|| None).ok()?.into_iter().next()?;
    let state = pairs.get("state")?;
    Some((
        address,
        format!("{}?error=access_denied&state={state}", redirect.path()),
    ))
}

#[tokio::test]
async fn device_flow_does_not_hold_the_store_lock() -> anyhow::Result<()> {
    use crate::providers::auth::FileTokenStore;
    let dir = assert_fs::TempDir::new()?;
    let store = FileTokenStore::new(dir.path());
    let mut replies = vec![MockHttpResponse::success(
        r#"{"device_auth_id":"d1","user_code":"UC-1","interval":1}"#,
    )];
    replies.extend((0..10).map(|_| MockHttpResponse::error(StatusCode::FORBIDDEN, "pending")));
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
    let token = "h.eyJleHAiOjQxMDI0NDQ4MDB9.s";
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(r#"{"device_auth_id":"d1","user_code":"UC-1","interval":1}"#),
        MockHttpResponse::error(StatusCode::FORBIDDEN, "pending"),
        MockHttpResponse::success(r#"{"authorization_code":"code","code_verifier":"verifier"}"#),
        MockHttpResponse::success(format!(
            r#"{{"access_token":"{token}","refresh_token":"fresh-refresh"}}"#
        )),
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
    anyhow::ensure!(first?.api_key.expose() == token);
    anyhow::ensure!(second?.api_key.expose() == token);
    anyhow::ensure!(shown.load(Ordering::SeqCst) == 1);
    Ok(())
}

#[tokio::test]
async fn poll_interval_clamping_and_deadline_cap() -> anyhow::Result<()> {
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(r#"{"device_auth_id":"d1","user_code":"UC-1","interval":0}"#),
        MockHttpResponse::error(StatusCode::FORBIDDEN, "pending"),
        MockHttpResponse::error(StatusCode::FORBIDDEN, "pending"),
        MockHttpResponse::success(r#"{"authorization_code":"code","code_verifier":"verifier"}"#),
        MockHttpResponse::success(r#"{"access_token":"fresh","refresh_token":"fresh-refresh"}"#),
    ]);
    let auth = Authenticator::new(
        AuthSource::OAuth,
        MemoryTokenStore::default(),
        DeviceCodeHandler::new(|_| {}),
        true,
    );
    let started = std::time::Instant::now();
    auth.auth_context(&http).await?;
    let elapsed = started.elapsed();
    anyhow::ensure!(
        elapsed >= std::time::Duration::from_secs(2),
        "two pending polls with interval 0 took {elapsed:?}; expected at least 1 s between polls"
    );

    use std::time::{Duration, Instant};
    let http = SequencedHttpClient::new([MockHttpResponse::error(StatusCode::FORBIDDEN, "")]);
    let device = serde_json::from_str(r#"{"device_auth_id":"d1","user_code":"UC-1"}"#)?;
    let deadline = Instant::now() + Duration::from_millis(200);
    let waited = tokio::time::timeout(
        Duration::from_secs(10),
        poll_device_authorization(&http, &device, 86_400, deadline),
    )
    .await;
    anyhow::ensure!(
        matches!(&waited, Ok(Err(e)) if e.to_string().contains("Timed out")),
        "{waited:?}"
    );
    Ok(())
}

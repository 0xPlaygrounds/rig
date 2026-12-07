use super::{
    DeviceCodeResponse, OAuthErrorResponse, OAuthTokenResponse, build_auth_record,
    extract_expiration_timestamp, format_refresh_error, poll_device_authorization,
    should_reauthenticate_after_refresh,
};
use crate::error::BoxError;
use crate::providers::auth::{AuthError, DeviceCodeHandler, MemoryTokenStore, TokenStore};
use crate::providers::chatgpt::auth::{AuthSource, Authenticator, STORE_KEY};
use crate::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use crate::wasm_compat::WasmBoxedFuture;
use http::StatusCode;
use std::sync::Arc;

#[test]
fn device_code_response_accepts_a_numeric_or_string_interval() {
    for (case, interval) in [("numeric", "5"), ("string", r#""5""#)] {
        let response: DeviceCodeResponse = serde_json::from_str(&format!(
            r#"{{
                "device_auth_id": "deviceauth_123",
                "user_code": "ABCD-EFGH",
                "interval": {interval}
            }}"#
        ))
        .unwrap_or_else(|error| panic!("{case}: device code response: {error}"));

        let interval = response
            .interval
            .as_ref()
            .and_then(crate::json_utils::Lenient::as_u64_lenient);
        assert_eq!(interval, Some(5), "{case}");
    }
}

#[test]
fn refresh_reauth_only_on_invalid_grant() {
    assert!(should_reauthenticate_after_refresh(
        StatusCode::BAD_REQUEST,
        Some("invalid_grant")
    ));
    assert!(should_reauthenticate_after_refresh(
        StatusCode::UNAUTHORIZED,
        Some("invalid_grant")
    ));
    assert!(!should_reauthenticate_after_refresh(
        StatusCode::BAD_GATEWAY,
        Some("invalid_grant")
    ));
    assert!(!should_reauthenticate_after_refresh(
        StatusCode::BAD_REQUEST,
        Some("invalid_request")
    ));
    assert!(!should_reauthenticate_after_refresh(
        StatusCode::UNAUTHORIZED,
        None
    ));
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
        .auth_context(&RecordingHttpClient::new(""))
        .await
        .expect_err("missing cached auth should not start device flow")
        .to_string();

    assert!(err.contains("ChatGPT sign-in required"), "{err}");
}

#[test]
fn refresh_error_uses_oauth_description_when_present() {
    let oauth_error = OAuthErrorResponse {
        error: Some("temporarily_unavailable".into()),
        error_description: Some("please retry".into()),
    };

    assert_eq!(
        format_refresh_error(StatusCode::BAD_GATEWAY, Some(&oauth_error), ""),
        "ChatGPT token refresh failed: 502 Bad Gateway temporarily_unavailable (please retry)"
    );
}

#[test]
fn build_auth_record_preserves_existing_refresh_token_when_refresh_omits_one() {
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
}

/// The authenticator over `store`, never starting a device flow.
fn stored(store: &Arc<MemoryTokenStore>) -> Authenticator {
    Authenticator::new(
        AuthSource::OAuth,
        store.clone(),
        DeviceCodeHandler::default(),
        false,
    )
}

async fn kept(store: &MemoryTokenStore) -> anyhow::Result<serde_json::Value> {
    let text = store
        .load(STORE_KEY)
        .await
        .map_err(anyhow::Error::from_boxed)?
        .unwrap_or_default();
    Ok(serde_json::from_str(&text)?)
}

/// Reuse of a kept credential is a local contract, not a provider response.
#[tokio::test]
async fn kept_credential_is_reused_unchanged() -> anyhow::Result<()> {
    let fixture = serde_json::json!({
        "access_token": "synthetic-cached-chatgpt-token",
        "refresh_token": "synthetic-cached-refresh-token",
        "id_token": null,
        "expires_at": i64::MAX,
        "account_id": "synthetic-cached-account"
    });
    let store = Arc::new(MemoryTokenStore::default());
    store
        .save(STORE_KEY, &fixture.to_string())
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let http = RecordingHttpClient::new("");
    let context = stored(&store).auth_context(&http).await?;
    anyhow::ensure!(
        http.requests().is_empty(),
        "a fresh credential must not refresh"
    );
    anyhow::ensure!(
        context.api_key.expose() == "synthetic-cached-chatgpt-token",
        "kept access token changed"
    );
    anyhow::ensure!(
        context.account_id.as_deref() == Some("synthetic-cached-account"),
        "kept account changed"
    );
    anyhow::ensure!(kept(&store).await? == fixture, "kept credential changed");
    Ok(())
}

/// A refresh keeps the rotated tokens in the store. The token endpoint's
/// reply is synthetic: what is under test is where the result goes.
#[tokio::test]
async fn refresh_keeps_rotated_tokens_in_the_store() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    let expired = serde_json::json!({
        "access_token": "synthetic-expired-token",
        "refresh_token": "synthetic-old-refresh",
        "expires_at": 0
    });
    store
        .save(STORE_KEY, &expired.to_string())
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let http = RecordingHttpClient::new(
        r#"{"access_token":"synthetic-new-token","refresh_token":"synthetic-new-refresh"}"#,
    );
    let context = stored(&store).auth_context(&http).await?;
    anyhow::ensure!(context.api_key.expose() == "synthetic-new-token");
    let requests = http.requests();
    anyhow::ensure!(
        requests.first().map(|request| request.uri.as_str())
            == Some("https://auth.openai.com/oauth/token"),
        "refreshed at {:?}",
        requests.first().map(|request| request.uri.clone())
    );
    let record = kept(&store).await?;
    anyhow::ensure!(record.get("access_token") == Some(&"synthetic-new-token".into()));
    anyhow::ensure!(record.get("refresh_token") == Some(&"synthetic-new-refresh".into()));
    Ok(())
}

/// A store whose loads answer in turn from a list, and which keeps nothing.
struct Turns(std::sync::Mutex<std::collections::VecDeque<Option<String>>>);

impl TokenStore for Turns {
    fn load<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, BoxError>> {
        let next = self
            .0
            .lock()
            .ok()
            .and_then(|mut turns| turns.pop_front())
            .flatten();
        Box::pin(async move { Ok(next) })
    }

    fn save<'a>(&'a self, _: &'a str, _: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async { Err("the vault is read-only".into()) })
    }

    fn delete<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async { Ok(()) })
    }
}

/// A live credential is read from the store once and then served from
/// memory, by every clone, until it is forgotten. The store answers only
/// its first load, so a second read finds no sign-in.
#[tokio::test]
async fn a_live_credential_is_read_from_the_store_once() -> anyhow::Result<()> {
    let live = serde_json::json!({ "access_token": "live", "expires_at": i64::MAX });
    let store = Turns(std::sync::Mutex::new([Some(live.to_string())].into()));
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store,
        DeviceCodeHandler::default(),
        false,
    );
    let http = RecordingHttpClient::new("");
    for auth in [&auth, &auth.clone(), &auth] {
        anyhow::ensure!(auth.auth_context(&http).await?.api_key.expose() == "live");
    }
    auth.forget();
    anyhow::ensure!(
        auth.auth_context(&http).await.is_err(),
        "a forgotten credential is read from the store again"
    );
    Ok(())
}

/// When another client spent the refresh token first, the credential it
/// kept is used instead of a new sign-in. The `invalid_grant` reply is
/// synthetic; what is under test is the second read of the store.
#[tokio::test]
async fn a_spent_refresh_token_takes_the_credential_another_client_kept() -> anyhow::Result<()> {
    let stale = serde_json::json!({ "refresh_token": "spent", "expires_at": 0 });
    let rotated = serde_json::json!({
        "access_token": "rotated-by-another-client",
        "refresh_token": "rotated",
        "expires_at": i64::MAX
    });
    let store = Turns(std::sync::Mutex::new(
        [Some(stale.to_string()), Some(rotated.to_string())].into(),
    ));
    let http =
        RecordingHttpClient::with_error(StatusCode::BAD_REQUEST, r#"{"error":"invalid_grant"}"#);
    let auth = Authenticator::new(
        AuthSource::OAuth,
        store,
        DeviceCodeHandler::default(),
        false,
    );
    let context = auth.auth_context(&http).await?;
    anyhow::ensure!(context.api_key.expose() == "rotated-by-another-client");
    anyhow::ensure!(http.requests().len() == 1, "one refresh");
    Ok(())
}

/// The replies of a device sign-in: the user code, the authorization, and
/// the tokens. Synthetic: what is under test is where the tokens go.
fn device_sign_in() -> SequencedHttpClient {
    SequencedHttpClient::new([
        MockHttpResponse::success(r#"{"device_auth_id":"d1","user_code":"UC-1","interval":"1"}"#),
        MockHttpResponse::success(r#"{"authorization_code":"code","code_verifier":"verifier"}"#),
        MockHttpResponse::success(r#"{"access_token":"fresh","refresh_token":"fresh-refresh"}"#),
    ])
}

/// A device sign-in keeps its tokens in the application's store.
#[tokio::test]
async fn device_sign_in_keeps_the_tokens_in_the_store() -> anyhow::Result<()> {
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
    let record = kept(&store).await?;
    anyhow::ensure!(record.get("refresh_token") == Some(&"fresh-refresh".into()));
    Ok(())
}

/// A sign-in the store cannot keep fails, rather than going unsaved. With
/// no handler the device code is printed.
#[tokio::test]
async fn a_sign_in_the_store_cannot_keep_fails() {
    let auth = Authenticator::new(
        AuthSource::OAuth,
        Turns(std::sync::Mutex::default()),
        DeviceCodeHandler::default(),
        true,
    );
    let err = auth
        .auth_context(&device_sign_in())
        .await
        .expect_err("a read-only store keeps nothing");
    assert!(matches!(err, AuthError::Store(_)), "{err}");
}

/// A store that cannot answer.
struct LockedVault;

impl TokenStore for LockedVault {
    fn load<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, BoxError>> {
        Box::pin(async { Err("the vault is locked".into()) })
    }

    fn save<'a>(&'a self, _: &'a str, _: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async { Err("the vault is locked".into()) })
    }

    fn delete<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async { Err("the vault is locked".into()) })
    }
}

/// A store failure fails the request, not as a missing sign-in, and sends
/// nothing.
#[tokio::test]
async fn a_failing_store_fails_the_request() {
    let http = RecordingHttpClient::new("");
    let auth = Authenticator::new(
        AuthSource::OAuth,
        LockedVault,
        DeviceCodeHandler::default(),
        true,
    );
    let err = auth
        .auth_context(&http)
        .await
        .expect_err("a locked vault has no credential");
    assert!(matches!(err, AuthError::Store(_)), "{err}");
    assert!(err.to_string().contains("the vault is locked"), "{err}");
    assert!(http.requests().is_empty());
}

mod browser_sign_in {
    use super::super::browser::{authorize_url, pkce_challenge, random_token};
    use std::collections::HashMap;

    #[test]
    fn authorize_url_carries_pkce_state_and_the_registered_redirect() {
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
        let query: HashMap<String, String> = parsed.query_pairs().into_owned().collect();
        for (key, value) in [
            ("redirect_uri", "http://127.0.0.1:1455/auth/callback"),
            ("code_challenge", "challenge-123"),
            ("state", "state-456"),
            ("originator", "rig"),
        ] {
            assert_eq!(query.get(key).map(String::as_str), Some(value), "{key}");
        }
    }

    #[test]
    fn pkce_challenge_is_the_s256_of_the_verifier() {
        // `printf %s <verifier> | openssl dgst -sha256 -binary | base64url`
        assert_eq!(
            pkce_challenge("dBjftJeZ4CVP-mJ92K9XmOkXVMtKtV0eGWWjqtdbr8vE"),
            "2M9avNSz_FoDqpmzPAJTqw8c_f5UqtRV8Hb2lkcHnUA"
        );
        let verifier = random_token(4);
        assert_eq!(verifier.len(), 86, "64 bytes in unpadded base64");
        assert_ne!(verifier, random_token(4));
    }
}

/// A sign-out asks the provider to revoke the refresh and access tokens,
/// then deletes the record; a second one finds nothing to sign out of.
#[tokio::test]
async fn sign_out_revokes_the_tokens_and_deletes_the_record() -> anyhow::Result<()> {
    use crate::providers::chatgpt::auth::SignedOut;

    let store = Arc::new(MemoryTokenStore::default());
    let record = serde_json::json!({
        "access_token": "synthetic-access",
        "refresh_token": "synthetic-refresh",
        "expires_at": i64::MAX
    });
    store
        .save(STORE_KEY, &record.to_string())
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let http = RecordingHttpClient::new("");
    let auth = stored(&store);
    let signed_out = auth.sign_out(&http).await?;
    anyhow::ensure!(
        signed_out == SignedOut::Forgotten { revoked: Ok(()) },
        "{signed_out:?}"
    );
    let sent: Vec<(String, String)> = http
        .requests()
        .into_iter()
        .map(|request| {
            let body = String::from_utf8_lossy(&request.body).into_owned();
            (request.uri, body)
        })
        .collect();
    let revoke = "https://auth.openai.com/api/accounts/oauth/revoke".to_owned();
    anyhow::ensure!(
        sent == [
            (
                revoke.clone(),
                "token=synthetic-refresh&token_type_hint=refresh_token&client_id=app_EMoamEEZ73f0CkXaXp7hrann".to_owned()
            ),
            (
                revoke,
                "token=synthetic-access&token_type_hint=access_token&client_id=app_EMoamEEZ73f0CkXaXp7hrann".to_owned()
            ),
        ],
        "{sent:?}"
    );
    anyhow::ensure!(
        store
            .load(STORE_KEY)
            .await
            .map_err(anyhow::Error::from_boxed)?
            .is_none()
    );
    anyhow::ensure!(auth.sign_out(&http).await? == SignedOut::NotSignedIn);
    Ok(())
}

/// A revocation the provider refuses still signs out here, and says so.
#[tokio::test]
async fn a_refused_revocation_still_deletes_the_record() -> anyhow::Result<()> {
    use crate::providers::chatgpt::auth::SignedOut;

    let store = Arc::new(MemoryTokenStore::default());
    store
        .save(STORE_KEY, r#"{"refresh_token":"synthetic-refresh"}"#)
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let http = SequencedHttpClient::new([MockHttpResponse::error(
        StatusCode::SERVICE_UNAVAILABLE,
        "down",
    )]);
    let signed_out = stored(&store).sign_out(&http).await?;
    anyhow::ensure!(
        matches!(&signed_out, SignedOut::Forgotten { revoked: Err(why) } if why.contains("refresh_token")),
        "{signed_out:?}"
    );
    anyhow::ensure!(
        store
            .load(STORE_KEY)
            .await
            .map_err(anyhow::Error::from_boxed)?
            .is_none()
    );
    Ok(())
}

/// The opener plays the browser: it denies the sign-in on the page it was
/// given, so the sign-in ends without a token exchange, and the page it
/// lands on names the app.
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
        matches!(&signed_in, Err(AuthError::Message(why)) if why.contains("access_denied")),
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

/// The callback's address and the request a browser makes on it when the
/// user denies the sign-in on `authorize_url`.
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

/// While the device flow waits for the user, the store's lock is free.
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
/// the first and takes the credential it kept.
#[tokio::test]
async fn concurrent_device_sign_ins_on_clones_run_one_flow() -> anyhow::Result<()> {
    // An access token whose JWT `exp` is in 2100.
    let token = "h.eyJleHAiOjQxMDI0NDQ4MDB9.s";
    let http = SequencedHttpClient::new([
        MockHttpResponse::success(r#"{"device_auth_id":"d1","user_code":"UC-1","interval":1}"#),
        // The first flow waits a poll, so the second call runs meanwhile.
        MockHttpResponse::error(StatusCode::FORBIDDEN, "pending"),
        MockHttpResponse::success(r#"{"authorization_code":"code","code_verifier":"verifier"}"#),
        MockHttpResponse::success(format!(
            r#"{{"access_token":"{token}","refresh_token":"fresh-refresh"}}"#
        )),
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
    anyhow::ensure!(first?.api_key.expose() == token);
    anyhow::ensure!(second?.api_key.expose() == token);
    anyhow::ensure!(shown.load(std::sync::atomic::Ordering::SeqCst) == 1);
    Ok(())
}

/// A device-code `interval` of 0 must not poll in a tight loop.
#[tokio::test]
async fn a_zero_interval_is_clamped() -> anyhow::Result<()> {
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
    Ok(())
}

/// A transport that hands back a non-success reply as `Ok`, which the
/// `HttpClientExt` contract does not forbid.
struct OkWithStatus(StatusCode, &'static str);

impl crate::http_client::HttpClientExt for OkWithStatus {
    fn send(
        &self,
        _req: http::Request<bytes::Bytes>,
    ) -> impl Future<
        Output = crate::http_client::Result<http::Response<crate::http_client::LazyBody>>,
    > + crate::wasm_compat::WasmCompatSend
    + 'static {
        let (status, body) = (self.0, self.1);
        async move {
            let body: crate::http_client::LazyBody =
                Box::pin(async move { Ok(bytes::Bytes::from_static(body.as_bytes())) });
            http::Response::builder()
                .status(status)
                .body(body)
                .map_err(crate::http_client::Error::Protocol)
        }
    }

    fn send_multipart(
        &self,
        _req: http::Request<crate::http_client::MultipartForm>,
    ) -> impl Future<
        Output = crate::http_client::Result<http::Response<crate::http_client::LazyBody>>,
    > + crate::wasm_compat::WasmCompatSend
    + 'static {
        std::future::ready(Err(crate::http_client::Error::StreamEnded))
    }

    fn send_streaming(
        &self,
        _req: http::Request<bytes::Bytes>,
    ) -> impl Future<Output = crate::http_client::Result<crate::http_client::StreamingResponse>>
    + crate::wasm_compat::WasmCompatSend {
        std::future::ready(Err(crate::http_client::Error::StreamEnded))
    }
}

/// A refresh refused with HTTP 400 `invalid_grant` asks for a sign-in.
#[tokio::test]
async fn invalid_grant_asks_for_sign_in() -> anyhow::Result<()> {
    let store = Arc::new(MemoryTokenStore::default());
    let expired = serde_json::json!({
        "access_token": "synthetic-expired-token",
        "refresh_token": "synthetic-old-refresh",
        "expires_at": 0
    });
    store
        .save(STORE_KEY, &expired.to_string())
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let http = OkWithStatus(
        StatusCode::BAD_REQUEST,
        r#"{"error":"invalid_grant","error_description":"refresh token already used"}"#,
    );
    let error = match stored(&store).auth_context(&http).await {
        Ok(_) => anyhow::bail!("a refused refresh succeeded"),
        Err(error) => error.to_string(),
    };
    anyhow::ensure!(error.contains("ChatGPT sign-in required"), "got: {error}");
    Ok(())
}

/// The refresh error names the code and any description, else the body,
/// else the status alone.
#[test]
fn refresh_error_falls_back_from_the_code_to_the_body_to_the_status() {
    let reply = |error: Option<&str>, description: Option<&str>| OAuthErrorResponse {
        error: error.map(str::to_owned),
        error_description: description.map(str::to_owned),
    };
    let undescribed = (reply(None, Some(" why ")), "", " unknown_error (why)");
    let coded = (reply(Some("denied"), Some(" ")), "raw", " denied");
    let (raw, bare) = (
        (reply(None, None), "raw", " raw"),
        (reply(None, None), "  ", ""),
    );
    let cases = [coded, undescribed, raw, bare];
    for (oauth_error, body, expected) in cases {
        let text = format_refresh_error(StatusCode::BAD_GATEWAY, Some(&oauth_error), body);
        let failed = "ChatGPT token refresh failed: 502 Bad Gateway";
        assert_eq!(text, format!("{failed}{expected}"));
    }
}

/// A server interval longer than the time left waits only to the deadline.
#[tokio::test]
async fn a_huge_poll_interval_does_not_outlast_the_deadline() -> anyhow::Result<()> {
    use std::time::{Duration, Instant};
    let http = SequencedHttpClient::new([MockHttpResponse::error(StatusCode::FORBIDDEN, "")]);
    let device = serde_json::from_str(r#"{"device_auth_id":"d1","user_code":"UC-1"}"#)?;
    let deadline = Instant::now() + Duration::from_millis(200);
    let polling = poll_device_authorization(&http, &device, 86_400, deadline);
    let waited = tokio::time::timeout(Duration::from_secs(10), polling).await;
    let timed_out = matches!(&waited, Ok(Err(error)) if error.to_string().contains("Timed out"));
    anyhow::ensure!(timed_out, "{waited:?}");
    Ok(())
}

/// An expiry past `i64::MAX` is far off, not a wrapped negative.
#[test]
fn an_expiry_past_i64_is_not_already_expired() {
    use base64::Engine;
    let claims = base64::prelude::BASE64_URL_SAFE_NO_PAD.encode(r#"{"exp":18446744073709551615}"#);
    let expires_at = extract_expiration_timestamp(&format!("header.{claims}.signature"));
    assert_eq!(expires_at, Some(i64::MAX));
    assert!(!crate::providers::auth::token_expired(expires_at, 60));
}

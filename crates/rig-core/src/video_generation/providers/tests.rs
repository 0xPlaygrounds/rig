use super::*;

#[test]
fn jimeng_signature_matches_hmac_fixture() {
    let now = DateTime::parse_from_rfc3339("2026-11-01T00:00:00Z")
        .expect("valid fixture timestamp")
        .with_timezone(&Utc);
    let body = json!({"prompt":"A kite","req_key":"jimeng_ti2v_v30_pro"});
    let url = Url::parse(&format!(
        "{JIMENG_BASE}?Action=CVSync2AsyncSubmitTask&Version=2022-08-31"
    ))
    .expect("valid fixture URL");
    let request =
        jimeng_request(&url, "test-access", "test-secret", &body, now).expect("signed request");
    assert_eq!(
        request.headers()[header::AUTHORIZATION],
        "HMAC-SHA256 Credential=test-access/20261101/cn-north-1/cv/request, SignedHeaders=content-type;host;x-content-sha256;x-date, Signature=10159effffc4a371785ea8bd1e47b52e819c8d708964c082a8a32ac570daa022"
    );
}

#[test]
fn kling_token_matches_hs256_fixture() {
    assert_eq!(
        kling_token("test-access", "test-secret", 1000).expect("signed token"),
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJleHAiOjI4MDAsImlzcyI6InRlc3QtYWNjZXNzIiwibmJmIjo5OTV9.wNpmg55tfoHqhByaXh63RdPGw4LvIkt8QEPWtz8VlwU"
    );
}

#[test]
fn jimeng_signature_uses_the_configured_path_and_port() {
    let now = DateTime::parse_from_rfc3339("2026-11-01T00:00:00Z")
        .expect("valid fixture timestamp")
        .with_timezone(&Utc);
    let body = json!({"prompt":"A kite","req_key":"jimeng_ti2v_v30_pro"});
    let url = Url::parse(
        "https://relay.example:8443/proxy/jimeng?Action=CVSync2AsyncSubmitTask&Version=2022-08-31",
    )
    .expect("valid relay URL");
    let request =
        jimeng_request(&url, "test-access", "test-secret", &body, now).expect("signed request");
    assert_eq!(request.uri().to_string(), url.as_str());
    assert_eq!(request.headers()[header::HOST], "relay.example:8443");
    assert_eq!(
        request.headers()[header::AUTHORIZATION],
        "HMAC-SHA256 Credential=test-access/20261101/cn-north-1/cv/request, SignedHeaders=content-type;host;x-content-sha256;x-date, Signature=fb3604e78da68755b4631674347f84f411807954cee82d563f9e8e54c350f98a"
    );
}

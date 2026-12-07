use super::{ApiKeyRecord, Authenticator, STORE_KEY, refresh_api_key};
use crate::http_client::HttpClientExt;
use crate::providers::auth::{
    AuthContext, AuthError, DeviceCodePrompt, Held, form, load_record, request, save_record,
    send_json,
};
use http::Method;
use serde::Deserialize;

const GITHUB_CLIENT_ID: &str = "Iv1.b507a08c87ecfe98";
const GITHUB_DEVICE_CODE_URL: &str = "https://github.com/login/device/code";
const GITHUB_ACCESS_TOKEN_URL: &str = "https://github.com/login/oauth/access_token";
const DEVICE_CODE_POLL_SLEEP_SECONDS: u64 = 5;
const DEVICE_CODE_TIMEOUT_SECONDS: u64 = 15 * 60;
const DEVICE_CODE_SLOW_DOWN_SECONDS: u64 = 5;

#[derive(Debug, Deserialize)]
struct DeviceCodeResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    interval: Option<u64>,
    expires_in: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct AccessTokenResponse {
    access_token: Option<String>,
    error: Option<String>,
    error_description: Option<String>,
}

impl Authenticator {
    pub(super) async fn auth_context_oauth<H>(&self, http: &H) -> Result<AuthContext, AuthError>
    where
        H: HttpClientExt,
    {
        if let Some(context) = self.0.remembered.live(0) {
            return Ok(context);
        }
        let held = self.0.hold(STORE_KEY).await?;
        let mut record: ApiKeyRecord = load_record(&*self.0.store, STORE_KEY).await?;
        if record.reusable_for(record.github_token.as_deref()) {
            return Ok(self.remember(record));
        }

        let from_cache = record.github_token.is_some();
        let (github_token, held) = match record.github_token.clone() {
            Some(token) => (token, held),
            None => self.sign_in_to_github(http, &mut record, held).await?,
        };
        let (session, _held) = match refresh_api_key(http, &github_token).await {
            Ok(session) => (
                session.bound_to(&github_token, Some(github_token.clone())),
                held,
            ),
            Err(err) if from_cache && should_retry_with_fresh_access_token(&err) => {
                record.github_token = None;
                save_record(&*self.0.store, STORE_KEY, &record).await?;
                let (fresh, held) = self.sign_in_to_github(http, &mut record, held).await?;
                let session = refresh_api_key(http, &fresh)
                    .await?
                    .bound_to(&fresh, Some(fresh.clone()));
                (session, held)
            }
            Err(err) => return Err(err),
        };
        save_record(&*self.0.store, STORE_KEY, &session).await?;
        Ok(self.remember(session))
    }

    /// Run the device flow when allowed, with the store free meanwhile since
    /// the user may take minutes, then keep the GitHub token it gets in
    /// `record` and the store before the exchange that may fail. The last
    /// sign-in to finish wins, as two sign-ins one after the other would.
    async fn sign_in_to_github<'a, H>(
        &'a self,
        http: &H,
        record: &mut ApiKeyRecord,
        held: Held<'a>,
    ) -> Result<(String, Held<'a>), AuthError>
    where
        H: HttpClientExt,
    {
        if !self.0.allow_device_flow {
            return Err(AuthError::Message(
                "GitHub Copilot sign-in required. Reconnect Copilot in Settings before using this provider."
                    .into(),
            ));
        }
        let (token, held) = held
            .store_free_during(&self.0, STORE_KEY, self.login_device_flow(http))
            .await?;
        let token = token?;
        record.github_token = Some(token.clone());
        save_record(&*self.0.store, STORE_KEY, record).await?;
        Ok((token, held))
    }

    async fn login_device_flow<H>(&self, http: &H) -> Result<String, AuthError>
    where
        H: HttpClientExt,
    {
        let device: DeviceCodeResponse = send_json(
            http,
            form(
                request(Method::POST, GITHUB_DEVICE_CODE_URL)
                    .header(http::header::ACCEPT, "application/json"),
                &[("client_id", GITHUB_CLIENT_ID), ("scope", "read:user")],
            ),
        )
        .await?;

        let deadline = std::time::Instant::now()
            .checked_add(std::time::Duration::from_secs(
                device.expires_in.unwrap_or(DEVICE_CODE_TIMEOUT_SECONDS),
            ))
            .ok_or_else(|| {
                AuthError::Message("GitHub's device code expiry is out of range".into())
            })?;

        self.0.device_code_handler.show(
            DeviceCodePrompt {
                verification_uri: device.verification_uri.clone(),
                user_code: device.user_code.clone(),
            },
            &format!(
                "Sign in with GitHub Copilot:\n1) Visit {}\n2) Enter code: {}",
                device.verification_uri, device.user_code
            ),
        );

        let mut interval = normalize_poll_interval_seconds(device.interval);

        while std::time::Instant::now() < deadline {
            let response: AccessTokenResponse = send_json(
                http,
                form(
                    request(Method::POST, GITHUB_ACCESS_TOKEN_URL)
                        .header(http::header::ACCEPT, "application/json"),
                    &[
                        ("client_id", GITHUB_CLIENT_ID),
                        ("device_code", &device.device_code),
                        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                    ],
                ),
            )
            .await?;

            if let Some(access_token) = response.access_token {
                return Ok(access_token);
            }

            interval = next_poll_interval_seconds(
                interval,
                response.error.as_deref(),
                response.error_description.as_deref(),
            )?;
            crate::wasm_compat::sleep(poll_sleep_duration(
                interval,
                std::time::Instant::now(),
                deadline,
            ))
            .await;
        }

        Err(AuthError::Message(
            "Timed out waiting for GitHub Copilot device authorization".into(),
        ))
    }
}

/// The wait before the next poll: `interval` seconds, cut short at `deadline`.
fn poll_sleep_duration(
    interval: u64,
    now: std::time::Instant,
    deadline: std::time::Instant,
) -> std::time::Duration {
    std::time::Duration::from_secs(interval).min(deadline.saturating_duration_since(now))
}

fn normalize_poll_interval_seconds(interval: Option<u64>) -> u64 {
    interval.unwrap_or(DEVICE_CODE_POLL_SLEEP_SECONDS).max(1)
}

fn next_poll_interval_seconds(
    current_interval: u64,
    error: Option<&str>,
    error_description: Option<&str>,
) -> Result<u64, AuthError> {
    match error {
        Some("authorization_pending") => Ok(current_interval),
        Some("slow_down") => Ok(current_interval.saturating_add(DEVICE_CODE_SLOW_DOWN_SECONDS)),
        Some("expired_token") => Err(AuthError::Message(
            "GitHub device authorization expired before it completed".into(),
        )),
        Some("access_denied") => Err(AuthError::Message(
            "GitHub device authorization was denied".into(),
        )),
        Some(other) => Err(AuthError::Message(format_oauth_error(
            "GitHub device authorization failed",
            other,
            error_description,
        ))),
        None => Err(AuthError::Message(
            "GitHub device authorization failed: unknown error".into(),
        )),
    }
}

fn format_oauth_error(prefix: &str, error: &str, description: Option<&str>) -> String {
    match description
        .map(str::trim)
        .filter(|description| !description.is_empty())
    {
        Some(description) => format!("{prefix}: {error} ({description})"),
        None => format!("{prefix}: {error}"),
    }
}

fn should_retry_with_fresh_access_token(err: &AuthError) -> bool {
    match err {
        AuthError::Http(err) => {
            should_retry_with_fresh_access_token_status(err.non_success_status())
        }
        _ => false,
    }
}

fn should_retry_with_fresh_access_token_status(status: Option<http::StatusCode>) -> bool {
    matches!(
        status,
        Some(http::StatusCode::UNAUTHORIZED | http::StatusCode::FORBIDDEN)
    )
}

#[cfg(test)]
mod tests;

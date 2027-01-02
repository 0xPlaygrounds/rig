//! A single outstanding picture request per tab view, separate from the conversation feed.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Watch {
    target: String,
    after: Option<String>,
}

pub(super) async fn picture(tab: &Tab, headers: &HeaderMap, body: &[u8]) -> Response {
    let Ok(Watch { target: key, after }) = serde_json::from_slice(body) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let Ok(after) = after.as_deref().unwrap_or("0").parse() else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let (router, shown) = {
        let inner = tab.lock();
        if !allowed(&inner, headers) {
            return StatusCode::FORBIDDEN.into_response();
        }
        let Some(shown) = inner.page.visible(&key) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        (inner.choice.clone(), shown)
    };
    let (target, incarnation) = shown.clone();
    let request = rig_nodes::Request {
        target,
        op: Op::Desktop { incarnation, after },
    };
    let answer = router.ask(request).await;
    // The wait can outlast the tab, the pairing or the agent on screen.
    {
        let inner = tab.lock();
        if !allowed(&inner, headers) {
            return StatusCode::FORBIDDEN.into_response();
        }
        if inner.page.visible(&key) != Some(shown) {
            return StatusCode::NOT_FOUND.into_response();
        }
    }
    match answer {
        Ok(Reply::Picture { frame, png }) if frame == after && png.is_empty() => {
            StatusCode::NO_CONTENT.into_response()
        }
        Ok(Reply::Picture { frame, png }) => {
            let Ok(bytes) = STANDARD.decode(png) else {
                return StatusCode::BAD_GATEWAY.into_response();
            };
            if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                return StatusCode::BAD_GATEWAY.into_response();
            }
            alone(
                (
                    [
                        ("content-type", "image/png"),
                        ("cache-control", "no-store"),
                        ("x-content-type-options", "nosniff"),
                        ("x-rig-size", "1280x800"),
                        ("x-rig-frame", &frame.to_string()),
                    ],
                    bytes,
                )
                    .into_response(),
            )
        }
        Ok(Reply::Rejected(Reject::Missing | Reject::Denied | Reject::Stale)) => {
            StatusCode::NOT_FOUND.into_response()
        }
        _ => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

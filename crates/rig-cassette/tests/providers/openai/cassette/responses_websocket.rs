//! A Responses session over one WebSocket, recorded as a link: the dial is
//! the interaction, and its reply holds the tape of every message both ways.
//!
//! The session is the real one, on the real socket adapter. Replay hands it
//! a taped socket and virtual time, so the cell needs no key, no upstream
//! and no wall clock.

use rig::completion::{AssistantContent, CompletionRequest};
use rig::providers::openai;

use super::super::support::{RESPONSES_SOCKET_RULES, with_openai_links_cassette};

fn text(choice: impl IntoIterator<Item = AssistantContent>) -> String {
    let texts = choice.into_iter().filter_map(|content| match content {
        AssistantContent::Text(text) => Some(text.text),
        _ => None,
    });
    texts.collect()
}

/// The gate that keeps a storing create from leaving while a cell records:
/// only an explicit `store: false` passes.
#[test]
fn a_create_leaves_only_with_an_explicit_store_false() {
    use rig_cassette::http::link::Message;
    let gate =
        |create: serde_json::Value| (RESPONSES_SOCKET_RULES.before_send)(&Message::Json(&create));
    assert_eq!(
        gate(serde_json::json!({"type": "response.create"})),
        Err("store")
    );
    assert_eq!(
        gate(serde_json::json!({"type": "response.create", "store": true})),
        Err("store")
    );
    assert_eq!(
        gate(serde_json::json!({"type": "response.create", "store": false})),
        Ok(())
    );
}

/// Two turns on one socket: the second is chained to the first by its
/// response id and answers from it, and the session closes in order.
#[tokio::test]
async fn two_turns_and_an_orderly_close() {
    with_openai_links_cassette(
        "responses_websocket/two_turns_and_an_orderly_close",
        |client, links| async move {
            let mut model = client.openai.responses(openai::GPT_5_4_MINI);
            model.wire = model.wire.with_store(false);
            let mut session = model
                .responses_websocket()
                .connect_on(&links.sockets(), links.clock())
                .await
                .expect("the socket opens");

            let ask = CompletionRequest::new("What is 2+2? Answer with the number only.");
            let first = session.completion(ask).await.expect("the first turn");
            let chained = session.previous_response_id().map(str::to_owned);
            assert!(
                chained.is_some(),
                "a completed turn leaves its id to chain from"
            );

            let ask = CompletionRequest::new("Add one to it.");
            let second = session.completion(ask).await.expect("the second turn");
            assert_ne!(session.previous_response_id(), chained.as_deref());
            session.close().await.expect("an orderly close");

            let (first, second) = (text(first.choice), text(second.choice));
            assert!(
                first.contains('4') && second.contains('5'),
                "{first} / {second}"
            );
        },
    )
    .await;
}

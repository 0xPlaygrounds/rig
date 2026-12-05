//! Holds a two-turn conversation with OpenAI's Responses API over one
//! WebSocket, then closes it in order.
//!
//! The session chains the second turn to the first by the first's response
//! id, so the second prompt can refer to the first answer. Every turn is
//! sent with `store: false`: the chain lives on the socket, not in stored
//! responses.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_MODEL` names another model.
//!
//! ```sh
//! cargo run -p openai_responses_websocket
//! ```

use anyhow::{Context, Result};
use rig::completion::{AssistantContent, CompletionRequest};
use rig::providers::openai::{self, OpenAIConfig};

fn text(choice: impl IntoIterator<Item = AssistantContent>) -> String {
    let texts = choice.into_iter().filter_map(|content| match content {
        AssistantContent::Text(text) => Some(text.text),
        _ => None,
    });
    texts.collect()
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| openai::GPT_5_4_MINI.to_owned());
    let mut model = OpenAIConfig::from_env()?.client().responses(model);
    model.wire = model.wire.with_store(false);

    let mut session = model.responses_websocket().connect().await?;
    for prompt in [
        "What is 2+2? Answer with the number only.",
        "Add one to it.",
    ] {
        let response = session.completion(CompletionRequest::new(prompt)).await?;
        let id = session.previous_response_id().context("a response id")?;
        println!("{prompt}\n  {} ({id})", text(response.choice));
    }
    session.close().await?;
    println!("closed in order");
    Ok(())
}

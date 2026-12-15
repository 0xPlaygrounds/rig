use rig_bedrock::client::BedrockRuntime;
use rig_bedrock::embedding::AMAZON_TITAN_EMBED_TEXT_V2_0;
use rig_core::embeddings::EmbeddingBatch;
use tracing::info;

#[derive(rig_derive::Embed, Debug)]
struct Greetings {
    #[embed]
    message: String,
}

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_target(false)
        .init();

    let model = BedrockRuntime::from_env().embedding(AMAZON_TITAN_EMBED_TEXT_V2_0, Some(256));
    let embeddings = EmbeddingBatch::new([
        Greetings {
            message: "aa".to_string(),
        },
        Greetings {
            message: "bb".to_string(),
        },
    ])?
    .embed(model)
    .await?;

    info!("{:?}", embeddings);

    Ok(())
}

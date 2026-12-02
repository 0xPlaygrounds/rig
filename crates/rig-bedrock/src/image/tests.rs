use super::*;
use rig_core::image_generation::ImageGenerationRequestBuilder;

/// A transport that answers with `body` and `request_id`, out of the SDK.
#[derive(Clone)]
struct Answering(&'static str, &'static str);

impl Transport<Images> for Answering {
    fn send(&self, _payload: InvokeModel, _exchange: Exchange) -> Opening<Vec<u8>> {
        let Self(body, request_id) = *self;
        Opening::new(async move {
            Ok(
                Opened::new(futures::stream::iter([Ok(body.as_bytes().to_vec())]))
                    .with_request_id(Some(request_id.to_owned())),
            )
        })
    }
}

/// The response carries the reply's document as its `raw` and the SDK's
/// request id, though no HTTP body reached the driver.
#[tokio::test]
async fn an_image_reply_carries_its_document_and_request_id() -> anyhow::Result<()> {
    // `aGk=` is "hi".
    let model = Model::new(
        Images::new(AMAZON_NOVA_CANVAS),
        Answering(r#"{"images":["aGk="]}"#, "req_1"),
    );
    let response = model
        .call(ImageGenerationRequestBuilder::new("a cat").build())
        .await?;
    anyhow::ensure!(response.image == b"hi", "{:?}", response.image);
    anyhow::ensure!(
        response.raw.get("images") == Some(&serde_json::json!(["aGk="])),
        "{}",
        response.raw
    );
    anyhow::ensure!(
        response.provider_request_id.as_deref() == Some("req_1"),
        "{:?}",
        response.provider_request_id
    );
    Ok(())
}

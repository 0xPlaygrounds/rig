use super::*;

/// A transport whose one text fails with its error.
#[derive(Clone)]
struct Failing(ProviderError);

impl Transport<Embeddings> for Failing {
    fn send(&self, _batch: EmbeddingBatch, _exchange: Exchange) -> Opening<EmbeddingFrame> {
        let frame = EmbeddingFrame::Failed(self.0.clone());
        Opening::new(async move { Ok(Opened::new(futures::stream::iter([Ok(frame)]))) })
    }
}

/// The batch fails with the failed text's own error, so a throttled call is
/// still retried and a refused one is still final.
#[tokio::test]
async fn a_failed_text_fails_the_batch_with_its_own_error() {
    let throttled = ProviderError::from_provider_body("Too many requests")
        .with_provider_code(Some("ThrottlingException".into()));
    let refused = ProviderError::from_http_response(
        rig_core::http_client::StatusCode::BAD_REQUEST,
        "Malformed input request",
    );
    for (failure, retryable) in [(throttled, true), (refused, false)] {
        let model = Model::new(
            Embeddings::new(AMAZON_TITAN_EMBED_TEXT_V2_0, None),
            Failing(failure.clone()),
        );
        let Err(error) = model.call(vec!["text".to_owned()]).await else {
            panic!("the failed text must fail the batch");
        };
        assert_eq!(error.is_retryable(), retryable, "{error}");
        assert_eq!(error.report(), failure.report());
    }
}

/// A transport that embeds each text as its length, out of the SDK.
#[derive(Clone)]
struct Lengths;

impl Transport<Embeddings> for Lengths {
    fn send(&self, batch: EmbeddingBatch, _exchange: Exchange) -> Opening<EmbeddingFrame> {
        let frames: Vec<_> = batch
            .texts
            .into_iter()
            .map(|(document, _body)| {
                let response = EmbeddingResponse {
                    embedding: vec![document.len() as f64],
                    input_text_token_count: 1,
                };
                Ok(EmbeddingFrame::Embedded { document, response })
            })
            .collect();
        Opening::new(async move { Ok(Opened::new(futures::stream::iter(frames))) })
    }
}

/// A batch's response keeps the texts' order and carries every reply's
/// document as its `raw`, though no HTTP body reached the driver.
#[tokio::test]
async fn a_batch_keeps_its_order_and_every_reply_document() -> anyhow::Result<()> {
    let model = Model::new(Embeddings::new(AMAZON_TITAN_EMBED_TEXT_V2_0, None), Lengths);
    let response = model.call(vec!["a".to_owned(), "bcd".to_owned()]).await?;
    let pairs: Vec<_> = response
        .embeddings
        .iter()
        .map(|embedding| (embedding.document.as_str(), embedding.vec.clone()))
        .collect();
    anyhow::ensure!(pairs == [("a", vec![1.0]), ("bcd", vec![3.0])], "{pairs:?}");
    anyhow::ensure!(
        response.raw
            == serde_json::json!([
                {"embedding": [1.0], "inputTextTokenCount": 1},
                {"embedding": [3.0], "inputTextTokenCount": 1}
            ]),
        "{}",
        response.raw
    );
    Ok(())
}

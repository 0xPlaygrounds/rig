use super::*;

/// A transport whose one text fails with its error.
#[derive(Clone)]
struct Failing(ProviderError);

impl Transport<Embeddings> for Failing {
    fn send(&self, _batch: EmbeddingBatch, _exchange: Exchange) -> Opening<Vec<EmbeddingResponse>> {
        let error = self.0.clone();
        Opening::new(async move { Ok(Opened::once(Err(error))) })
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

/// One frame of native replies pairs with input documents, sums tokens, and
/// records the raw reply array.
#[tokio::test]
async fn batch_replies_pair_documents_sum_usage_and_preserve_raw() -> Result<(), ProviderError> {
    #[derive(Clone)]
    struct Scripted(Vec<EmbeddingResponse>);

    impl Transport<Embeddings> for Scripted {
        fn send(
            &self,
            _batch: EmbeddingBatch,
            _exchange: Exchange,
        ) -> Opening<Vec<EmbeddingResponse>> {
            Opening::ready(Opened::once(Ok(self.0.clone())))
        }
    }

    let replies = vec![
        EmbeddingResponse {
            embedding: vec![1.0, 2.0],
            input_text_token_count: 3,
        },
        EmbeddingResponse {
            embedding: vec![3.0, 4.0],
            input_text_token_count: 5,
        },
    ];
    let model = Model::new(
        Embeddings::new(AMAZON_TITAN_EMBED_TEXT_V2_0, Some(2)),
        Scripted(replies),
    );
    let response = model
        .call(vec!["first".to_owned(), "second".to_owned()])
        .await?;
    let paired: Vec<(&str, &[f64])> = response
        .embeddings
        .iter()
        .map(|embedding| (embedding.document.as_str(), embedding.vec.as_slice()))
        .collect();
    assert_eq!(
        paired,
        vec![
            ("first", [1.0, 2.0].as_slice()),
            ("second", [3.0, 4.0].as_slice())
        ]
    );
    assert_eq!(response.usage.input_tokens, Some(8));
    assert_eq!(response.usage.total_tokens, Some(8));
    assert_eq!(
        response.raw,
        serde_json::json!([
            {"embedding": [1.0, 2.0], "inputTextTokenCount": 3},
            {"embedding": [3.0, 4.0], "inputTextTokenCount": 5},
        ])
    );
    Ok(())
}

use crate::embeddings::embed::{EmbedError, TextEmbedder};
use crate::embeddings::{Embed, Embedding};
use crate::error::ProviderError;
use crate::vector_store::{VectorSearchRequest, VectorStoreIndex};

use super::EmbeddingBatch;
use crate::driver::{Exchange, Local, Model, Opened, Opening, Step, Transport};
use crate::test_utils::{MockEmbeddings, MockError};
use crate::wire::Capabilities;

/// The mock embedding wire at a chosen batch size.
fn batches(max_documents: usize) -> Local<crate::operation::Embedding> {
    Local::new("mock").with_capabilities(Capabilities::embedding(max_documents, 10))
}

/// A document contributing `n` texts, each naming **both** its owner and
/// its position: `d{doc}t0 .. d{doc}t{n-1}`.
///
/// The owner half is load-bearing. Documents of the same length would
/// otherwise produce byte-identical text lists, and a test asserting
/// `["t0", "t1", "t2"]` per document could not tell a document's own run
/// from a neighbour's — it would pass even if every document were handed
/// the next one's embeddings wholesale.
#[derive(Debug, serde::Serialize)]
struct NTexts {
    doc: usize,
    n: usize,
}

impl NTexts {
    fn new(doc: usize, n: usize) -> Self {
        Self { doc, n }
    }

    /// The texts this document is expected to get back, in order.
    fn expected(&self) -> Vec<String> {
        (0..self.n).map(|i| format!("d{}t{i}", self.doc)).collect()
    }
}

impl Embed for NTexts {
    fn embed(&self, embedder: &mut TextEmbedder) -> Result<(), EmbedError> {
        for i in 0..self.n {
            embedder.embed(format!("d{}t{i}", self.doc));
        }
        Ok(())
    }
}

/// The texts a document actually got back, in order.
fn returned(embeddings: &[Embedding]) -> Vec<String> {
    embeddings
        .iter()
        .map(|embedding| embedding.document.clone())
        .collect()
}

/// A document that embeds no text has no embeddings to return. This has
/// always been an error rather than an empty list, and the slot rewrite
/// keeps it that way — that behavior is what this pins, and it holds on
/// both sides of the fix.
///
/// The wording changed: the message now names the document and says what
/// caused it, where before it was the unlocated `"missing embedding for
/// document after batch merge"`. Only the second assertion below is new
/// behavior.
#[tokio::test]
async fn batch_rejects_a_document_that_embeds_no_text() {
    let error = EmbeddingBatch::new([NTexts::new(0, 0)])
        .unwrap()
        .embed(MockEmbeddings::model())
        .await
        .expect_err("a document with no texts has no embeddings");

    assert!(
        matches!(error, ProviderError::Request(_)),
        "unexpected error variant: {error:?}"
    );
    assert!(
        error.to_string().contains("document 0 produced no text"),
        "error should name the offending document: {error}"
    );
}

/// Counts the requests it is sent and answers them as the mock does.
#[derive(Clone, Default)]
struct Counted(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Transport<Local<crate::operation::Embedding>> for Counted {
    fn send(
        &self,
        documents: Vec<String>,
        exchange: Exchange,
    ) -> Opening<Step<crate::operation::Embedding>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        MockEmbeddings.send(documents, exchange)
    }
}

/// The same, for a document that is not the first: the index in the
/// message is the document's own, and nothing is sent for the others.
#[tokio::test]
async fn batch_names_the_document_that_embeds_no_text() {
    let sent = Counted::default();
    let error = EmbeddingBatch::new(vec![
        NTexts::new(0, 2),
        NTexts::new(1, 2),
        NTexts::new(2, 0),
    ])
    .unwrap()
    .embed(Model::new(batches(1), sent.clone()))
    .await
    .expect_err("a document with no texts has no embeddings");

    assert!(
        error.to_string().contains("document 2 produced no text"),
        "error should name document 2: {error}"
    );
    assert_eq!(sent.0.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// A model that batches one text at a time, so *every* multi-text document
/// straddles, and answers later texts faster than earlier ones.
#[derive(Clone, Default)]
struct OneAtATimeReversedLatency;

impl Transport<Local<crate::operation::Embedding>> for OneAtATimeReversedLatency {
    fn send(
        &self,
        documents: Vec<String>,
        _exchange: Exchange,
    ) -> Opening<Step<crate::operation::Embedding>> {
        // Earlier texts wait longer, so completion order is close to the
        // reverse of submission order. Texts are named `d{doc}t{i}`, so the
        // position is what follows the last `t`; if that ever stops parsing
        // every batch would wait 0ms, the completion order would stop being
        // inverted, and this test would quietly stop proving anything, hence
        // the refusal rather than `unwrap_or(0)`.
        let Some(position) = documents
            .first()
            .and_then(|text| text.rsplit_once('t'))
            .and_then(|(_, n)| n.parse::<u64>().ok())
        else {
            return Opening::failed(
                MockError::provider(format!(
                    "could not read a text position out of {documents:?}; \
                 this mock cannot invert completion order without it"
                ))
                .into(),
            );
        };
        let delay = 60u64.saturating_sub(position * 10);
        Opening::new(async move {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            Ok(Opened::new(futures::stream::iter([Ok(Step::End(
                MockEmbeddings::embed(documents),
            ))])))
        })
    }
}

/// Worst case for the span arithmetic: `MAX_DOCUMENTS = 1` means every text
/// is its own batch, all of them run concurrently, and they finish in
/// roughly reverse order. Nothing about the result may depend on that.
#[tokio::test]
async fn batch_order_survives_one_text_per_batch_finishing_backwards() {
    let doc = NTexts::new(0, 6);
    let expected = doc.expected();

    let result = EmbeddingBatch::new([doc])
        .unwrap()
        .embed(Model::new(batches(1), OneAtATimeReversedLatency))
        .await
        .unwrap();

    assert_eq!(result.len(), 1);
    assert_eq!(returned(&result[0].1), expected);
}

// WASM errors need not implement Send or Sync.
fn failed(error: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{error}")
}

#[tokio::test]
async fn auto_index_reuses_the_document_model_for_queries() -> anyhow::Result<()> {
    let texts = [String::from("first"), String::from("second")];
    let calls = Counted::default();
    let index = EmbeddingBatch::new(texts.iter().map(String::as_str))
        .map_err(failed)?
        .in_memory_index(Model::new(batches(1), calls.clone()))
        .await
        .map_err(failed)?;
    let hits = index
        .top_n::<String>(VectorSearchRequest::new("query", 2))
        .await
        .map_err(failed)?;
    anyhow::ensure!(calls.0.load(std::sync::atomic::Ordering::SeqCst) == 3);
    let rows: Vec<_> = hits
        .iter()
        .map(|hit| (hit.id.as_str(), hit.document.as_str()))
        .collect();
    anyhow::ensure!(rows == [("doc0", "first"), ("doc1", "second")]);
    Ok(())
}

#[tokio::test]
async fn ids_and_duplicate_replacement_follow_input_order() -> anyhow::Result<()> {
    let docs = [NTexts::new(0, 2), NTexts::new(1, 1), NTexts::new(2, 3)];
    let mut visited = Vec::new();
    let index = EmbeddingBatch::new(&docs)
        .map_err(failed)?
        .in_memory_index_with_id(Model::new(batches(1), OneAtATimeReversedLatency), |doc| {
            visited.push(doc.doc);
            (doc.doc % 2).to_string()
        })
        .await
        .map_err(failed)?;
    anyhow::ensure!(visited == [0, 1, 2]);
    let mut rows = Vec::new();
    for (id, doc, embeddings) in index.store.iter() {
        anyhow::ensure!(returned(embeddings) == doc.expected());
        rows.push((id.as_str(), doc.doc));
    }
    anyhow::ensure!(rows == [("0", 2), ("1", 1)]);
    Ok(())
}

#[tokio::test]
async fn a_failed_embedding_does_not_assign_any_ids() -> anyhow::Result<()> {
    let mut calls = 0;
    // At 1024 texts per request the first document completes before the failing request starts.
    let result = EmbeddingBatch::new([vec!["d0t6"; 1024], vec!["invalid"]])
        .map_err(failed)?
        .in_memory_index_with_id(Model::new(batches(1024), OneAtATimeReversedLatency), |_| {
            calls += 1;
            calls.to_string()
        })
        .await;
    anyhow::ensure!(matches!(result, Err(ProviderError::Provider(_))));
    anyhow::ensure!(calls == 0);
    Ok(())
}

#[tokio::test]
async fn querying_a_store_uses_only_the_query_model() -> anyhow::Result<()> {
    let docs = Counted::default();
    let queries = Counted::default();
    let pairs = EmbeddingBatch::new(["document"])
        .map_err(failed)?
        .embed(Model::new(batches(1), docs.clone()))
        .await
        .map_err(failed)?;
    let index = super::InMemoryVectorStore::from_documents_with_id_f(pairs, |s| format!("key:{s}"))
        .index(Model::new(batches(1), queries.clone()));
    let ids = index
        .top_n_ids(VectorSearchRequest::new("query", 1))
        .await
        .map_err(failed)?;
    anyhow::ensure!(ids.first().is_some_and(|hit| hit.id == "key:document"));
    anyhow::ensure!(docs.0.load(std::sync::atomic::Ordering::SeqCst) == 1);
    anyhow::ensure!(queries.0.load(std::sync::atomic::Ordering::SeqCst) == 1);
    Ok(())
}

#[test]
fn a_failed_push_keeps_neither_the_document_nor_its_partial_text() {
    struct Part(&'static str);
    impl Embed for Part {
        fn embed(&self, out: &mut TextEmbedder) -> Result<(), EmbedError> {
            out.embed(self.0.to_owned());
            if self.0 == "partial" {
                return Err(EmbedError::new(std::io::Error::other("interrupted")));
            }
            Ok(())
        }
    }
    let mut batch = EmbeddingBatch::new([Part("first")]).unwrap();
    assert!(batch.push(Part("partial")).is_err());
    batch.push(Part("last")).unwrap();
    assert_eq!(batch.texts, ["first", "last"]);
    assert_eq!(batch.documents.len(), 2);
}

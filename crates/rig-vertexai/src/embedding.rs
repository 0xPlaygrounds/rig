//! Vertex AI regional text embeddings via the `:predict` REST endpoint
//! (`POST /v1/projects/{project}/locations/{location}/publishers/google/models/{model}:predict`).
//!
//! ```no_run
//! use rig_vertexai::{VertexAi, embedding::{GEMINI_EMBEDDING_001, VertexEmbeddingTaskType}};
//!
//! # async fn example() -> anyhow::Result<()> {
//! let client = VertexAi::builder()
//!     .with_project("my-project")
//!     .with_location("us-west4")
//!     .build()?;
//! let model = client.embedding_with(
//!     client
//!         .predict_embedding(GEMINI_EMBEDDING_001)
//!         .with_dimensions(1536)
//!         .with_task_type(VertexEmbeddingTaskType::RetrievalDocument)
//!         .with_auto_truncate(true),
//! );
//! let reply = model.call(vec!["Hello world".into()]).await?;
//! # let _ = reply;
//! # Ok(())
//! # }
//! ```

use rig_core::completion::Usage;
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::embeddings::{Embedding as Vector, EmbeddingResponse};
use rig_core::error::EncodeError;
use rig_core::operation::Embedding;
use rig_core::wire::{
    Body, Capabilities, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire, WireFrame,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::VertexAi;
use crate::client::{
    host_for_location, validate_https_or_loopback_origin, validate_location,
    validate_resource_segment,
};
use crate::types::completion_response::PROVIDER_NAME;

/// Default Gemini text embedding model on Vertex AI.
pub const GEMINI_EMBEDDING_001: &str = "gemini-embedding-001";

/// Maximum output dimensionality supported by Vertex AI Gemini embeddings.
pub const MAX_EMBEDDING_DIMENSIONS: usize = 3072;

/// Default maximum documents per `:predict` batch for `text-embedding-*` models.
pub const MAX_DOCUMENTS_PER_CALL: usize = 250;

/// Maximum documents per `:predict` call for `gemini-embedding-*` models.
pub const GEMINI_EMBEDDING_MAX_DOCUMENTS: usize = 1;

/// Task type hint sent per instance to Vertex AI `:predict` embeddings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VertexEmbeddingTaskType {
    /// Query text used for retrieval search.
    RetrievalQuery,
    /// Document text indexed for retrieval search.
    RetrievalDocument,
    /// Semantic similarity scoring.
    SemanticSimilarity,
    /// Classification tasks.
    Classification,
    /// Clustering tasks.
    Clustering,
    /// Question answering.
    QuestionAnswering,
    /// Fact verification.
    FactVerification,
    /// Code retrieval query.
    CodeRetrievalQuery,
    /// Any other task type string accepted by Vertex AI.
    Other(String),
}

impl Serialize for VertexEmbeddingTaskType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for VertexEmbeddingTaskType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(match s.as_str() {
            "RETRIEVAL_QUERY" => Self::RetrievalQuery,
            "RETRIEVAL_DOCUMENT" => Self::RetrievalDocument,
            "SEMANTIC_SIMILARITY" => Self::SemanticSimilarity,
            "CLASSIFICATION" => Self::Classification,
            "CLUSTERING" => Self::Clustering,
            "QUESTION_ANSWERING" => Self::QuestionAnswering,
            "FACT_VERIFICATION" => Self::FactVerification,
            "CODE_RETRIEVAL_QUERY" => Self::CodeRetrievalQuery,
            _ => Self::Other(s),
        })
    }
}

impl VertexEmbeddingTaskType {
    /// Wire string representation sent in each instance's `task_type` field.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::RetrievalQuery => "RETRIEVAL_QUERY",
            Self::RetrievalDocument => "RETRIEVAL_DOCUMENT",
            Self::SemanticSimilarity => "SEMANTIC_SIMILARITY",
            Self::Classification => "CLASSIFICATION",
            Self::Clustering => "CLUSTERING",
            Self::QuestionAnswering => "QUESTION_ANSWERING",
            Self::FactVerification => "FACT_VERIFICATION",
            Self::CodeRetrievalQuery => "CODE_RETRIEVAL_QUERY",
            Self::Other(other) => other.as_str(),
        }
    }
}

/// Wire for Vertex AI regional `:predict` text embeddings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictEmbedding {
    /// Google Cloud project ID.
    pub project: String,
    /// Vertex AI location/region (for example `"us-west4"` or `"us-central1"`).
    pub location: String,
    /// Publisher model identifier (for example [`GEMINI_EMBEDDING_001`]).
    pub model: String,
    /// Optional base URL override (defaults to `https://{host_for_location(location)}`).
    pub base_url: Option<String>,
    /// Requested `parameters.outputDimensionality` (`1..=3072`).
    pub dimensions: Option<usize>,
    /// Optional `task_type` written onto each instance.
    pub task_type: Option<VertexEmbeddingTaskType>,
    /// Optional `parameters.autoTruncate` flag.
    pub auto_truncate: Option<bool>,
    /// Optional explicit override for maximum documents per `:predict` call.
    pub max_documents: Option<usize>,
}

impl PredictEmbedding {
    /// Build a `:predict` embedding wire for `project`, `location`, and `model`.
    #[must_use]
    pub fn new(
        project: impl Into<String>,
        location: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            project: project.into(),
            location: location.into(),
            model: model.into(),
            base_url: None,
            dimensions: None,
            task_type: None,
            auto_truncate: None,
            max_documents: None,
        }
    }

    /// Override the maximum documents per `:predict` batch.
    #[must_use]
    pub fn with_max_documents(mut self, max_documents: usize) -> Self {
        self.max_documents = Some(max_documents.max(1));
        self
    }

    /// Effective maximum documents per `:predict` request (`1` for
    /// `gemini-embedding-*`, [`MAX_DOCUMENTS_PER_CALL`] otherwise unless
    /// overridden via [`Self::with_max_documents`]).
    #[must_use]
    pub fn max_documents(&self) -> usize {
        self.max_documents.unwrap_or_else(|| {
            if self.model.starts_with("gemini-embedding-") {
                GEMINI_EMBEDDING_MAX_DOCUMENTS
            } else {
                MAX_DOCUMENTS_PER_CALL
            }
        })
    }

    fn default_dimensions(&self) -> usize {
        if self.model.starts_with("gemini-embedding-") {
            MAX_EMBEDDING_DIMENSIONS
        } else {
            768
        }
    }

    /// Override the API origin (for example a local test server URL).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Set `parameters.outputDimensionality` (validated in `1..=3072` before sending).
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: usize) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Set `task_type` on every instance.
    #[must_use]
    pub fn with_task_type(mut self, task_type: VertexEmbeddingTaskType) -> Self {
        self.task_type = Some(task_type);
        self
    }

    /// Set `parameters.autoTruncate`.
    #[must_use]
    pub fn with_auto_truncate(mut self, auto_truncate: bool) -> Self {
        self.auto_truncate = Some(auto_truncate);
        self
    }

    /// Resolved regional `:predict` endpoint URL, validating `project`,
    /// `location`, `model`, and any custom `base_url`.
    pub fn endpoint_url(&self) -> Result<String, EncodeError> {
        validate_resource_segment("project", &self.project)
            .map_err(|err| EncodeError::request(err.to_string()))?;
        validate_location(&self.location).map_err(|err| EncodeError::request(err.to_string()))?;
        validate_resource_segment("model", &self.model)
            .map_err(|err| EncodeError::request(err.to_string()))?;
        let origin = match self.base_url.as_deref() {
            Some(raw) => validate_https_or_loopback_origin(raw)
                .map_err(|err| EncodeError::request(err.to_string()))?,
            None => format!(
                "https://{}",
                host_for_location(&self.location)
                    .map_err(|err| EncodeError::request(err.to_string()))?
            ),
        };
        Ok(format!(
            "{origin}/v1/projects/{}/locations/{}/publishers/google/models/{}:predict",
            self.project, self.location, self.model
        ))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PredictResponse {
    #[serde(default)]
    predictions: Vec<PredictionEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct PredictionEntry {
    embeddings: PredictionEmbedding,
}

#[derive(Debug, Clone, Deserialize)]
struct PredictionEmbedding {
    values: Vec<f64>,
    #[serde(default)]
    statistics: Option<PredictionStatistics>,
}

#[derive(Debug, Clone, Deserialize)]
struct PredictionStatistics {
    #[serde(default)]
    token_count: Option<Value>,
}

impl PredictionStatistics {
    fn parsed_token_count(&self) -> Option<u64> {
        match self.token_count.as_ref()? {
            Value::Number(n) => n.as_u64().or_else(|| {
                let f = n.as_f64()?;
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    Some(f as u64)
                } else {
                    None
                }
            }),
            _ => None,
        }
    }
}

impl Wire for PredictEmbedding {
    type Op = Embedding;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Decoder = DocumentDecoder<Embedding, PredictResponse>;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        let caps = Capabilities::embedding(
            self.max_documents(),
            self.dimensions.unwrap_or_else(|| self.default_dimensions()),
        )
        .declaring(self.dimensions);
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
            .capabilities(caps)
    }

    fn encode(&self, texts: Vec<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        let endpoint = self.endpoint_url()?;
        if let Some(dim) = self.dimensions
            && (dim == 0 || dim > MAX_EMBEDDING_DIMENSIONS)
        {
            return Err(EncodeError::request(format!(
                "Vertex AI embedding dimensions must be in 1..={MAX_EMBEDDING_DIMENSIONS}, got {dim}"
            )));
        }
        if texts.is_empty() {
            return Err(EncodeError::request(
                "Vertex AI embedding request must contain at least one document",
            ));
        }
        let max_docs = self.max_documents();
        if texts.len() > max_docs {
            return Err(EncodeError::request(format!(
                "Vertex AI embedding model `{}` accepts at most {max_docs} document(s) per request, got {}",
                self.model,
                texts.len()
            )));
        }

        #[derive(Serialize)]
        struct Instance<'a> {
            content: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            task_type: Option<&'a VertexEmbeddingTaskType>,
        }
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Parameters {
            #[serde(skip_serializing_if = "Option::is_none")]
            output_dimensionality: Option<usize>,
            #[serde(skip_serializing_if = "Option::is_none")]
            auto_truncate: Option<bool>,
        }
        #[derive(Serialize)]
        struct Batch<'a> {
            instances: Vec<Instance<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            parameters: Option<Parameters>,
        }
        let instances = texts
            .iter()
            .map(|content| Instance {
                content,
                task_type: self.task_type.as_ref(),
            })
            .collect();
        let parameters =
            (self.dimensions.is_some() || self.auto_truncate.is_some()).then_some(Parameters {
                output_dimensionality: self.dimensions,
                auto_truncate: self.auto_truncate,
            });
        let bytes = serde_json::to_vec(&Batch {
            instances,
            parameters,
        })?;
        let request = http::Request::post(endpoint)
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::Bytes(bytes))?;
        Ok(Encoded::new(request, Framing::Whole))
    }

    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::json(|reply| {
            let mut total_tokens: Option<u64> = None;
            let mut vectors = Vec::with_capacity(reply.predictions.len());
            for entry in reply.predictions {
                if let Some(count) = entry
                    .embeddings
                    .statistics
                    .and_then(|s| s.parsed_token_count())
                {
                    total_tokens = Some(total_tokens.unwrap_or(0).saturating_add(count));
                }
                vectors.push(Vector {
                    document: String::new(),
                    vec: entry.embeddings.values,
                });
            }
            let mut response = EmbeddingResponse::new(vectors);
            if let Some(tokens) = total_tokens {
                response.usage = Usage::new()
                    .input_tokens(Some(tokens))
                    .total_tokens(Some(tokens));
            }
            Ok(response)
        })
    }
}

impl Transport<PredictEmbedding> for VertexAi {
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        self.send_signed_http::<PredictEmbedding>(payload, exchange)
    }
}

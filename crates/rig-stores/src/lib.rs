//! Rig vector stores. Each feature enables the module of the same name.
//! No store or TLS backend is enabled by default. For HTTPS with `helixdb`,
//! `milvus` or `vectorize`, also enable `rustls` or `native-tls`.
//!
//! ```
//! # #[cfg(feature = "qdrant")] {
//! use rig_stores::qdrant::QdrantFilter;
//! use rig_core::vector_store::request::SearchFilter;
//!
//! let filter = QdrantFilter::eq("region", serde_json::json!("west"));
//! # }
//! ```

#[cfg(feature = "helixdb")]
pub mod helixdb;
#[cfg(feature = "milvus")]
pub mod milvus;
#[cfg(feature = "mongodb")]
pub mod mongodb;
#[cfg(feature = "neo4j")]
pub mod neo4j;
#[cfg(feature = "qdrant")]
pub mod qdrant;
#[cfg(feature = "s3vectors")]
pub mod s3vectors;
#[cfg(feature = "scylladb")]
pub mod scylladb;
#[cfg(feature = "vectorize")]
pub mod vectorize;

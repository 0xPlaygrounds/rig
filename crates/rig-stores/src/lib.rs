#![cfg_attr(docsrs, feature(doc_cfg))]
//! Feature-gated vector store integrations for Rig.
//!
//! Each backend lives behind an off-by-default Cargo feature so enabling one
//! store pulls only its own dependencies:
//!
//! - `helixdb`: HelixDB HTTP vector store (`helixdb`)
//! - `milvus`: Milvus v2 HTTP vector store (`milvus`)
//! - `mongodb`: MongoDB Atlas Vector Search (`mongodb`)
//! - `neo4j`: Neo4j vector index (`neo4j`)
//! - `qdrant`: Qdrant vector store (`qdrant`)
//! - `s3vectors`: AWS S3Vectors store (`s3vectors`)
//! - `scylladb`: ScyllaDB vector store (`scylladb`)
//! - `vectorize`: Cloudflare Vectorize store (`vectorize`)
//!
//! The `rustls` and `native-tls` features weakly forward TLS selection to
//! `reqwest` for the HTTP-backed stores (`helixdb`, `milvus`, `vectorize`)
//! without enabling `reqwest` on their own.

#[cfg(feature = "helixdb")]
#[cfg_attr(docsrs, doc(cfg(feature = "helixdb")))]
pub mod helixdb;

#[cfg(feature = "milvus")]
#[cfg_attr(docsrs, doc(cfg(feature = "milvus")))]
pub mod milvus;

#[cfg(feature = "mongodb")]
#[cfg_attr(docsrs, doc(cfg(feature = "mongodb")))]
pub mod mongodb;

#[cfg(feature = "neo4j")]
#[cfg_attr(docsrs, doc(cfg(feature = "neo4j")))]
pub mod neo4j;

#[cfg(feature = "qdrant")]
#[cfg_attr(docsrs, doc(cfg(feature = "qdrant")))]
pub mod qdrant;

#[cfg(feature = "s3vectors")]
#[cfg_attr(docsrs, doc(cfg(feature = "s3vectors")))]
pub mod s3vectors;

#[cfg(feature = "scylladb")]
#[cfg_attr(docsrs, doc(cfg(feature = "scylladb")))]
pub mod scylladb;

#[cfg(feature = "vectorize")]
#[cfg_attr(docsrs, doc(cfg(feature = "vectorize")))]
pub mod vectorize;

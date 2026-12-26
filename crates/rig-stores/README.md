# rig-stores

Each store has its own Cargo feature and module. No store or TLS backend is
on by default. The `rig` facade forwards the same features, so `cargo add rig
--features qdrant` exposes `rig::qdrant::QdrantVectorStore`.

For direct use, enable the store on `rig-stores`:

```toml
[dependencies]
rig-stores = { version = "0.48.0-rc.3", features = ["qdrant"] }
```

```rust
use rig_stores::qdrant::QdrantVectorStore;
```

For HTTPS with HelixDB, Milvus or Vectorize, also enable `rustls` or
`native-tls`. The `rig` facade enables `rustls` by default.

| Store | Feature and module | Entry point |
| --- | --- | --- |
| [HelixDB](src/helixdb/README.md) | `helixdb` | `HelixDBVectorStore` |
| [Milvus](src/milvus/README.md) | `milvus` | `MilvusVectorStore` |
| [MongoDB](src/mongodb/README.md) | `mongodb` | `MongoDbVectorIndex` |
| [Neo4j](src/neo4j/README.md) | `neo4j` | `Neo4jClient` |
| [Qdrant](src/qdrant/README.md) | `qdrant` | `QdrantVectorStore` |
| [AWS S3 Vectors](src/s3vectors/README.md) | `s3vectors` | `S3VectorsVectorStore` |
| [ScyllaDB](src/scylladb/README.md) | `scylladb` | `ScyllaDbVectorStore` |
| [Cloudflare Vectorize](src/vectorize/README.md) | `vectorize` | `VectorizeVectorStore` |

## Adding a store

1. Gate `pub mod name;` in `src/lib.rs` on the matching Cargo feature. Keep
   its implementation in `src/name.rs`, its tests and README in `src/name/`.
   Keep stores independent: CI selects them by changed module.
2. Make dependencies optional. List every `dep:` and dependency feature the
   store needs in its feature. Use weak forwarding for shared TLS options.
3. Implement scored and ID-only queries, backend filters and error conversion.
   Add an example with `required-features` including the store, and a suite
   in `rig-service-tests` if the store needs a live service.
4. Forward the feature in the `rig` facade and re-export the module. Update
   the facade docs.rs and `tool_facade` feature lists, this table and any
   required TLS combinations in `xtask/src/verify/checks.rs`.

# rig-stores

Feature-gated vector store integrations for Rig, grouped into one crate behind
off-by-default Cargo features so each store compiles only its own dependencies.

| Feature | Module | Store | TLS forwarding |
| --- | --- | --- | --- |
| `helixdb` | `helixdb` | `HelixDBVectorStore` | `rustls` / `native-tls` |
| `milvus` | `milvus` | `MilvusVectorStore` | `rustls` / `native-tls` |
| `mongodb` | `mongodb` | `MongoDbVectorIndex` | driver-managed |
| `neo4j` | `neo4j` | `Neo4jClient` / `Neo4jVectorIndex` | driver-managed |
| `qdrant` | `qdrant` | `QdrantVectorStore` | driver-managed |
| `s3vectors` | `s3vectors` | `S3VectorsVectorStore` | AWS SDK |
| `scylladb` | `scylladb` | `ScyllaDbVectorStore` | driver-managed |
| `vectorize` | `vectorize` | `VectorizeVectorStore` | `rustls` / `native-tls` |

The `rig` facade re-exports every module at `rig::<store>` under its matching
feature and forwards `rustls` / `native-tls` weakly through `rig-stores?/...`.
Standalone stores with distinct runtime or persistence roles (`rig-lancedb`,
`rig-postgres`, `rig-sqlite`, `rig-surrealdb`, `rig-fastembed`) remain separate
crates.

## Adding a store to `rig-stores`

1. Add `src/<store>.rs` (and any submodules under `src/<store>/`) and gate
   `pub mod <store>;` in `src/lib.rs` on a new off-by-default feature in
   `Cargo.toml` whose dependencies are all `optional = true`.
2. Wire the feature and `rig_stores::<store>` re-export in the root `Cargo.toml`
   and `src/lib.rs` (plus `tests/fixtures/tool_facade/Cargo.toml` and
   `[package.metadata.docs.rs]`).
3. If the store uses `reqwest` directly, verify weak `rustls` / `native-tls`
   forwarding and add `<store>,rustls` to `EACH_FEATURE` in
   `xtask/src/verify/checks.rs`.

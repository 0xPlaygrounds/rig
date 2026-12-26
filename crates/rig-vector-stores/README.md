# Rig vector stores

Choose a store with its Cargo feature. The same feature works on the `rig`
facade. For example, `cargo add rig --features qdrant` exposes
`rig::qdrant::QdrantVectorStore`. To use the adapter directly:

```sh
cargo add rig-vector-stores --features qdrant
```

```rust
use rig_vector_stores::qdrant::{QdrantFilter, QdrantVectorStore};
```

No store is enabled by default. HelixDB, Milvus and Vectorize use reqwest.
For HTTPS, keep the default `rustls` feature or disable default features and
select `native-tls`. Other stores use their database clients' TLS settings.

| Setup | Feature and module | Example |
| --- | --- | --- |
| [HelixDB](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/helixdb.md) | `helixdb` | `vector_search_helixdb` |
| [Milvus](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/milvus.md) | `milvus` | `vector_search_milvus` |
| [MongoDB](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/mongodb.md) | `mongodb` | `vector_search_mongodb` |
| [Neo4j](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/neo4j.md) | `neo4j` | `vector_search_simple` |
| [Qdrant](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/qdrant.md) | `qdrant` | `qdrant_vector_search` |
| [AWS S3Vectors](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/s3vectors.md) | `s3vectors` | `s3vectors_vector_search` |
| [ScyllaDB](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/scylladb.md) | `scylladb` | `scylladb_vector_search` |
| [Cloudflare Vectorize](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/vectorize.md) | `vectorize` | `vectorize_vector_search` |

After setting up the service and credentials, run an example from a Rig checkout:

```sh
cargo run -p rig-vector-stores --features qdrant --example qdrant_vector_search
```

## Adding a store

1. Put the adapter in `src/<feature>/mod.rs`. Gate it and its optional
   dependencies on that feature. Keep shared code outside the module so CI
   selects all affected stores. Set `required-features` on examples.
2. Forward the feature in the root `Cargo.toml`, re-export the module in
   `src/lib.rs` at the repository root, and import a public type in
   `tests/fixtures/tool_facade/src/main.rs`.
3. Gate the service suite, if any, on the same feature in
   `test-support/service-tests`. Add the module and expected suite selection
   to `xtask/src/verify/plan/tests.rs`.

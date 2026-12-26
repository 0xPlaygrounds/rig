# Rig AWS S3Vectors integration
This module integrates AWS S3Vectors into Rig, allowing you to easily use RAG with AWS' newest offering.

## Installation

```toml
[dependencies]
rig-stores = { version = "0.48.0-rc.3", features = ["s3vectors"] }
rig-core = "0.48.0-rc.3"
```

You can also run `cargo add rig-stores --features s3vectors && cargo add rig-core` to add the latest published
versions. The root `rig` facade exposes this module behind the `s3vectors` feature.

This integration will require that you have an AWS account, although the region does not matter.

See [`examples/s3vectors_vector_search.rs`](../../examples/s3vectors_vector_search.rs)
for a vector search example.

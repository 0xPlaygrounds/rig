# Rig AWS S3Vectors integration

Use `rig_vector_stores::s3vectors` with an AWS SDK client or enable the `s3vectors` feature on the `rig` facade.

## Installation

```sh
cargo add rig-vector-stores --features s3vectors
cargo add rig-core
```

This integration will require that you have an AWS account, although the region does not matter.

See [`examples/s3vectors_vector_search.rs`](../examples/s3vectors_vector_search.rs)
for a vector search example.

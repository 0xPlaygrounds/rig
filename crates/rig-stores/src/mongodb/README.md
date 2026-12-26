# Rig MongoDB

This module implements a Rig vector store based on MongoDB.

`MongoDbVectorIndex::new` appends `rig-mongodb` and its version to the client's
handshake metadata, so MongoDB servers can attribute the traffic. Connections
the client opened before that call keep their old metadata.

## Usage

Add the companion crate to your `Cargo.toml`, along with the rig-core crate:

```toml
[dependencies]
rig-stores = { version = "0.48.0-rc.3", features = ["mongodb"] }
rig-core = "0.48.0-rc.3"
```

You can also run `cargo add rig-stores --features mongodb && cargo add rig-core` to add the most recent versions of the dependencies to your project.

See the [`/examples`](../../examples) folder for usage examples.

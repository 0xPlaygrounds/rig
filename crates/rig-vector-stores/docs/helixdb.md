# Rig HelixDB integration

`rig_vector_stores::helixdb` runs the `VectorSearch` and `InsertVector` queries over HTTP.

## Installation

```sh
cargo add rig-vector-stores --features helixdb
cargo add rig-core
```

There's a few different ways you can run HelixDB:
- Through HelixDB's cloud offering
- Running it locally through their `helix start` command (requires the Helix CLI to be installed).
  - For local dev, you will likely want to use `helix push dev` for continuous iteration.

## How to run the example
Before running the example, you will need to ensure that you are running an instance of HelixDB which you can do with `helix dockerdev run`.

Deploy the required [queries and schema](../examples/helixdb-cfg). From the
repository root, run:

```bash
(cd crates/rig-vector-stores/examples/helixdb-cfg && helix push dev)
```

For additional queries, call `rig_vector_stores::helixdb::HelixDB::query` directly.

To run the example, add your OpenAI API key as an environment variable:
```bash
export OPENAI_API_KEY=my_key
```

Finally, use the following command below to run the example:
```bash
cargo run -p rig-vector-stores --features helixdb --example vector_search_helixdb
```

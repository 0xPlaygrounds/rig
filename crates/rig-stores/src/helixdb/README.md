# Rig HelixDB integration
This module integrates HelixDB into Rig, allowing you to easily use RAG with this database.

## Installation
Enable the store and a TLS backend:
```bash
cargo add rig-stores --features helixdb,rustls
```

There's a few different ways you can run HelixDB:
- Through HelixDB's cloud offering
- Running it locally through their `helix start` command (requires the Helix CLI to be installed).
  - For local dev, you will likely want to use `helix push dev` for continuous iteration.

## How to run the example
Before running the example, you will need to ensure that you are running an instance of HelixDB which you can do with `helix dockerdev run`.

Deploy the [required queries and schema](../../examples/helixdb-cfg/db).
From `crates/rig-stores`, run:

```bash
(cd examples/helixdb-cfg && helix push dev)
```

Use `HelixDBVectorStore::client()` to run your own queries.

To run the example, add your OpenAI API key as an environment variable:
```bash
export OPENAI_API_KEY=my_key
```

Finally, use the following command below to run the example:
```bash
cargo run --example vector_search_helixdb --features helixdb,rustls
```

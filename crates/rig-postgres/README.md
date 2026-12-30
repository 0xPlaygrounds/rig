<div style="display: flex; align-items: center; justify-content: center;">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="../../img/rig_logo_dark.svg">
        <source media="(prefers-color-scheme: light)" srcset="../../img/rig_logo.svg">
        <img src="../../img/rig_logo.svg" width="200" alt="Rig logo">
    </picture>
    <span style="font-size: 48px; margin: 0 20px; font-weight: regular; font-family: Open Sans, sans-serif;"> + </span>
    <picture>
        <source srcset="https://www.postgresql.org/media/img/about/press/elephant.png">
        <img src="https://www.postgresql.org/media/img/about/press/elephant.png" width="200" alt="Postgres logo">
    </picture>
</div>

<br><br>

## Rig-postgres

This companion crate implements a Rig vector store based on PostgreSQL.

## Usage

Add the companion crate to your `Cargo.toml`, along with the rig-core crate:

```toml
[dependencies]
rig-core = "0.47.0"
rig-postgres = "0.47.0"
```

You can also run `cargo add rig-core rig-postgres` to add the most recent versions of the dependencies to your project.

## Session store

With the `memory` feature, `PostgresSessionStore` keeps
[rig-memory](../rig-memory) sessions in PostgreSQL, so a conversation survives
a restart and every worker connected to the database shares it. It is a
rig-memory `AsyncStore`: use it with `load_async` and `save_async`, or give it
to an agent with `AgentBuilder::memory`. Use `store.session("my-session")?` to
isolate a multi-agent session's logs and files in the same database. Existing
unscoped keys are unchanged. Use `rig_memory::Replica` to attach the store to a
rig-ecs world. It needs no extension.

```toml
[dependencies]
rig-postgres = { version = "0.47.0", features = ["memory"] }
```

`PostgresSessionStore::open(pool)` makes three tables in the connection's
current schema when they are missing, `rig_memory_logs`,
`rig_memory_log_chunks` and `rig_memory_files`, under an advisory lock so
workers that start at once do not race. When all three are in that schema it
runs no DDL, so a role without `CREATE` on the schema can use tables an owner
made, for example by opening the store once as the owner. To keep apart the
sessions of several applications in one database, give each its own schema
first on the connection's `search_path`. A log is a head row holding its
length plus one chunk per append, so a save writes only the turn it adds. Each
pool-backed append is a transaction that moves the length only if it is
still what the writer read: of two workers that save a session at once, one
saves and the other gets `SessionError::Changed` and loads again. A crash
leaves the whole append or none of it.

To persist a completed run alongside its conversation, finish model and tool
calls before starting a `READ COMMITTED` transaction in the same database
and schema. Disable automatic saving. Update the host checkpoint conditionally
on the expected revision, then stage the session (including blobs) with
`save_in_tx`. Rig uses a savepoint and never commits the host transaction.

```rust
let mut tx = pool.begin().await?;
// Host SQL must update exactly one runnable row or return an error.
finish_if_current(&mut tx, run_id, revision, &run).await?;
let saved = store.save_in_tx(&mut tx, "chat", &conversation).await?;
tx.commit().await?;
conversation = saved;
```

On error or cancellation, roll back the transaction and discard any staged
conversation. The original retains its pending changes. If commit was
interrupted, check the persisted revision before retrying. Stronger isolation
can produce a serialization failure rather than `SessionError::Changed`.

```sh
export DATABASE_URL=postgres://postgres:postgres@localhost:5432/postgres
cargo run -p rig-postgres --features memory --example session_store_postgres
```

## PostgreSQL setup

The crate utilizes [pgvector](https://github.com/pgvector/pgvector) extension, which is available for PostgreSQL version 13 and later. Use any of the [official](https://www.postgresql.org/download/) or alternative methods to install psql.

You can install Postgres using Docker:

```sh
docker pull pgvector/pgvector:pg17

docker run -e POSTGRES_USER=myuser \
           -e POSTGRES_PASSWORD=mypassword \
           -e POSTGRES_DB=mydatabase \
           --name my_postgres \
           -p 5432:5432 \
           -d ankane/pgvector
```

Now you can configure Postgres, the recommended way is using sqlx and migrations (you can find an example inside integration tests folder).

Example sql:

```sql
-- ensure PgVector extension is installed
CREATE EXTENSION IF NOT EXISTS vector;

-- create table with embeddings using 1536 dimensions (based on OpenAI model text-embedding-3-small)
CREATE TABLE documents (
  id uuid DEFAULT gen_random_uuid(), -- we can have repeated entries
  document jsonb NOT NULL,
  embedded_text text NOT NULL,
  embedding vector(1536)
);

-- create index on embeddings
CREATE INDEX IF NOT EXISTS document_embeddings_idx ON documents
USING hnsw(embedding vector_cosine_ops); -- recommended for text embeddings

```

You can change the table name and the number of dimensions but keep the same fields schema.

You can use different indexes depending the type of distance method you want to use, check [PgVector documentation](https://github.com/pgvector/pgvector?tab=readme-ov-file#querying).

## Usage

Declare the database URL:

```sh
export DATABASE_URL="postgres://myuser:mypassword@localhost:5432/mydatabase"
```

Define the document you want to index; it has to implement `Embed`, `Serialize` and `Deserialize`. Different document types can share one table.

See [examples/vector_search_postgres.rs](examples/vector_search_postgres.rs) for a complete example that embeds, stores and queries documents.

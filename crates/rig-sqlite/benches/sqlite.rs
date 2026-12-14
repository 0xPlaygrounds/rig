//! Hot-path benchmarks for `rig-sqlite`: batch inserts/upserts, vector search,
//! and `SqliteSessionStore` chunked log I/O.
//!
//! Run with:
//! `cargo bench -p rig-sqlite --features memory --bench sqlite`

use std::fmt::Display;
use std::os::raw::c_char;
use std::sync::Once;

use divan::Bencher;
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::vector_store::VectorStoreIndex;
use rig_core::vector_store::request::VectorSearchRequest;
use rig_memory::AsyncStore;
use rig_sqlite::{
    Column, ColumnValue, SqliteDistanceMetric, SqliteSearchFilter, SqliteSessionStore,
    SqliteVectorIndex, SqliteVectorStore, SqliteVectorStoreTable,
};
use rusqlite::ffi::{sqlite3, sqlite3_api_routines, sqlite3_auto_extension};
use serde::{Deserialize, Serialize};
use sqlite_vec::sqlite3_vec_init;
use tokio::runtime::Runtime;
use tokio_rusqlite::Connection;

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

const DIM: usize = 384;

fn main() {
    register_sqlite_vec();
    divan::main();
}

fn register_sqlite_vec() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: `sqlite3_vec_init` matches SQLite's auto-extension entry point.
        unsafe {
            sqlite3_auto_extension(Some(std::mem::transmute::<
                *const (),
                unsafe extern "C" fn(
                    *mut sqlite3,
                    *mut *mut c_char,
                    *const sqlite3_api_routines,
                ) -> i32,
            >(sqlite3_vec_init as *const ())));
        }
    });
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct BenchDoc {
    id: String,
    category: String,
    bucket: i64,
    content: String,
}

impl SqliteVectorStoreTable for BenchDoc {
    fn name() -> &'static str {
        "bench_docs"
    }

    fn schema() -> Vec<Column> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY"),
            Column::new("category", "TEXT").indexed(),
            Column::new("bucket", "INTEGER").indexed(),
            Column::new("content", "TEXT"),
        ]
    }

    fn id(&self) -> String {
        self.id.clone()
    }

    fn column_values(&self) -> Vec<(&'static str, Box<dyn ColumnValue>)> {
        vec![
            ("id", Box::new(self.id.clone())),
            ("category", Box::new(self.category.clone())),
            ("bucket", Box::new(self.bucket)),
            ("content", Box::new(self.content.clone())),
        ]
    }
}

#[derive(Clone)]
struct BenchModel {
    query_vec: Vec<f64>,
}

impl BenchModel {
    fn new() -> rig_core::Model<rig_core::driver::Local<rig_core::operation::Embedding>, Self> {
        rig_core::Model::new(
            rig_core::driver::Local::new("bench")
                .with_capabilities(rig_core::wire::Capabilities::embedding(16, DIM)),
            Self {
                query_vec: unit_vec(7),
            },
        )
    }
}

impl rig_core::driver::Transport<rig_core::driver::Local<rig_core::operation::Embedding>>
    for BenchModel
{
    fn send(
        &self,
        texts: Vec<String>,
        _exchange: rig_core::driver::Exchange,
    ) -> rig_core::driver::Opening<rig_core::driver::Step<rig_core::operation::Embedding>> {
        let query_vec = self.query_vec.clone();
        let response = EmbeddingResponse {
            provider: "bench".into(),
            ..EmbeddingResponse::new(
                texts
                    .into_iter()
                    .map(|document| Embedding {
                        document,
                        vec: query_vec.clone(),
                    })
                    .collect(),
            )
        };
        rig_core::driver::Opening::ready(rig_core::driver::Opened::new(futures::stream::iter([
            Ok(rig_core::driver::Step::End(response)),
        ])))
    }
}

fn unit_vec(seed: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(DIM);
    let mut norm_sq = 0.0f64;
    for d in 0..DIM {
        let x = (((seed.wrapping_mul(31).wrapping_add(d.wrapping_mul(17))) % 199) as f64 - 99.0)
            / 100.0;
        norm_sq += x * x;
        v.push(x);
    }
    let inv = norm_sq.sqrt().recip();
    for x in &mut v {
        *x *= inv;
    }
    v
}

fn make_rows(count: usize) -> Vec<(BenchDoc, Vec<Embedding>)> {
    (0..count)
        .map(|i| {
            let doc = BenchDoc {
                id: format!("doc-{i:04}"),
                category: if i % 3 == 0 {
                    "alpha".to_string()
                } else if i % 3 == 1 {
                    "beta".to_string()
                } else {
                    "gamma".to_string()
                },
                bucket: (i % 10) as i64,
                content: format!(
                    "Document {i} body text with enough payload to reflect realistic rows."
                ),
            };
            let emb = Embedding {
                document: doc.content.clone(),
                vec: unit_vec(i + 1),
            };
            (doc, vec![emb])
        })
        .collect()
}

fn or_exit<T, E: Display>(result: Result<T, E>, what: &str) -> T {
    result.unwrap_or_else(|err| {
        eprintln!("{what}: {err}");
        std::process::exit(1)
    })
}

fn rt() -> Runtime {
    or_exit(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build(),
        "tokio runtime",
    )
}

fn open_store(rt: &Runtime) -> SqliteVectorStore<BenchDoc> {
    rt.block_on(async {
        let conn = or_exit(Connection::open_in_memory().await, "open in-memory sqlite");
        or_exit(
            SqliteVectorStore::with_distance_metric(conn, DIM, SqliteDistanceMetric::Cosine).await,
            "init vector store",
        )
    })
}

fn build_populated_index(rt: &Runtime, count: usize) -> SqliteVectorIndex<BenchDoc> {
    let store = open_store(rt);
    let rows = make_rows(count);
    rt.block_on(async {
        or_exit(store.add_rows(rows).await, "seed rows");
    });
    store.index(BenchModel::new())
}

#[divan::bench]
fn add_rows_250_dim384(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let template = make_rows(250);
    bencher
        .with_inputs(|| (open_store(&rt), template.clone()))
        .bench_local_values(|(store, rows)| {
            rt.block_on(async {
                or_exit(store.add_rows(rows).await, "add_rows");
            });
        });
}

#[divan::bench]
fn upsert_rows_250_dim384(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let template = make_rows(250);
    bencher
        .with_inputs(|| {
            let store = open_store(&rt);
            rt.block_on(async {
                or_exit(store.add_rows(template.clone()).await, "seed");
            });
            (store, template.clone())
        })
        .bench_local_values(|(store, rows)| {
            rt.block_on(async {
                or_exit(store.add_rows(rows).await, "upsert");
            });
        });
}

#[divan::bench]
fn top_n_10_from_500_dim384(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let index = build_populated_index(&rt, 500);
    bencher.bench_local(|| {
        let req = VectorSearchRequest::<SqliteSearchFilter>::builder()
            .query("search query")
            .samples(10)
            .build();
        rt.block_on(async {
            let hits = or_exit(index.top_n::<BenchDoc>(req).await, "top_n");
            divan::black_box(hits.len())
        })
    });
}

#[divan::bench]
fn top_n_ids_10_from_500_dim384(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let index = build_populated_index(&rt, 500);
    bencher.bench_local(|| {
        let req = VectorSearchRequest::<SqliteSearchFilter>::builder()
            .query("search query")
            .samples(10)
            .build();
        rt.block_on(async {
            let hits = or_exit(index.top_n_ids(req).await, "top_n_ids");
            divan::black_box(hits.len())
        })
    });
}

#[divan::bench]
fn session_append_50_turns(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let chunk = vec![b'x'; 256];
    bencher
        .with_inputs(|| {
            rt.block_on(async {
                let conn = or_exit(Connection::open_in_memory().await, "open memory db");
                or_exit(SqliteSessionStore::open(conn).await, "open session store")
            })
        })
        .bench_local_values(|store| {
            rt.block_on(async {
                let mut offset = 0u64;
                for _ in 0..50 {
                    or_exit(
                        store.append_log_async("conv", offset, &chunk).await,
                        "append_log_async",
                    );
                    offset += chunk.len() as u64;
                }
            });
        });
}

#[divan::bench]
fn session_read_log_200_chunks(bencher: Bencher<'_, '_>) {
    let rt = rt();
    let store = rt.block_on(async {
        let conn = or_exit(Connection::open_in_memory().await, "open memory db");
        let store = or_exit(SqliteSessionStore::open(conn).await, "open session store");
        let chunk = vec![b'y'; 256];
        let mut offset = 0u64;
        for _ in 0..200 {
            or_exit(
                store.append_log_async("conv", offset, &chunk).await,
                "seed log",
            );
            offset += chunk.len() as u64;
        }
        store
    });
    bencher.bench_local(|| {
        rt.block_on(async {
            let bytes = or_exit(store.read_log_async("conv").await, "read_log_async");
            divan::black_box(bytes.len())
        })
    });
}

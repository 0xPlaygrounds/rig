//! Random-projection hashing for approximate vector-search candidates.
//!
//! ```
//! use rig_core::vector_store::lsh::LSHIndex;
//!
//! let mut index = LSHIndex::new(2, 4, 8);
//! index.insert("document", &[1.0, 0.0]);
//! assert_eq!(index.query(&[1.0, 0.0]), vec!["document"]);
//! ```

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The hyperplanes' seed. A fixed seed makes an index, and so its candidates,
/// the same on every run.
const SEED: u64 = 0x5eed_fade_cafe_beef;

/// Stack buffer width for converting `f64` query vectors to `f32` once across
/// all LSH tables without allocating on common embedding dimensions.
const INLINE_DIM: usize = 512;

/// Fast non-cryptographic hasher for random-projection `u64` bucket keys.
#[derive(Clone, Default)]
struct BucketHasher(u64);

impl Hasher for BucketHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type BucketMap = HashMap<u64, Vec<u32>, BuildHasherDefault<BucketHasher>>;

/// Four `f32` hyperplane dot products against `v` in one pass, preserving
/// exact left-to-right summation order per hyperplane.
fn dot4_f32(v: &[f32], p0: &[f32], p1: &[f32], p2: &[f32], p3: &[f32]) -> (f32, f32, f32, f32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for ((((&x, &a0), &a1), &a2), &a3) in v.iter().zip(p0).zip(p1).zip(p2).zip(p3) {
        s0 += x * a0;
        s1 += x * a1;
        s2 += x * a2;
        s3 += x * a3;
    }
    (s0, s1, s2, s3)
}

/// Convert `vector` to `f32` once and pass it to `f`, staying on the stack
/// up to [`INLINE_DIM`].
fn with_f32<R>(vector: &[f64], dim: usize, f: impl FnOnce(&[f32]) -> R) -> R {
    let len = vector.len().min(dim);
    let prefix = vector.get(..len).unwrap_or_default();
    if len <= INLINE_DIM {
        let mut buf = [0.0f32; INLINE_DIM];
        if let Some(dst) = buf.get_mut(..len) {
            for (slot, &val) in dst.iter_mut().zip(prefix) {
                *slot = val as f32;
            }
            return f(dst);
        }
    }
    let vec: Vec<f32> = prefix.iter().map(|&val| val as f32).collect();
    f(&vec)
}

/// Locality-sensitive hashing by random projection: each table hashes a vector
/// to the side of each of its random hyperplanes it lies on, so vectors at a
/// small angle tend to share a bucket. See
/// <https://www.pinecone.io/learn/series/faiss/locality-sensitive-hashing-random-projection/>.
#[derive(Clone, Debug, Default)]
pub struct LSH {
    /// Every table's hyperplanes, one after another, each `dim` wide.
    hyperplanes: Vec<f32>,
    dim: usize,
    num_hyperplanes: usize,
}

impl LSH {
    /// Random unit hyperplanes for `num_tables` tables of `num_hyperplanes`
    /// each, `dim` wide. A table uses at most 64 hyperplanes; more are
    /// ignored.
    pub fn new(dim: usize, num_tables: usize, num_hyperplanes: usize) -> Self {
        let num_hyperplanes = num_hyperplanes.min(64);
        let mut rng = fastrand::Rng::with_seed(SEED);
        let total = num_tables.saturating_mul(num_hyperplanes);
        let mut hyperplanes = vec![0.0f32; total.saturating_mul(dim)];
        if dim > 0 {
            for plane in hyperplanes.chunks_exact_mut(dim) {
                let mut norm_sq = 0.0f32;
                for slot in plane.iter_mut() {
                    let val = rng.f32() * 2.0 - 1.0;
                    *slot = val;
                    norm_sq += val * val;
                }
                let norm = norm_sq.sqrt();
                let norm = if norm > 0.0 { norm } else { 1.0 };
                for slot in plane.iter_mut() {
                    *slot /= norm;
                }
            }
        }
        Self {
            hyperplanes,
            dim,
            num_hyperplanes,
        }
    }

    /// The bucket `vector` falls in, in table `table_idx`: one bit per
    /// hyperplane, set when the vector is on its positive side. A vector of
    /// another width is compared over the shared prefix; a table index out of
    /// range hashes everything to `0`.
    pub fn hash(&self, vector: &[f64], table_idx: usize) -> u64 {
        with_f32(vector, self.dim, |v| self.hash_f32(v, table_idx))
    }

    /// Hash a pre-converted `f32` vector for `table_idx`, evaluating four
    /// hyperplanes per pass.
    fn hash_f32(&self, vector: &[f32], table_idx: usize) -> u64 {
        let table = self.dim.saturating_mul(self.num_hyperplanes);
        let planes = table_idx
            .checked_mul(table)
            .and_then(|start| self.hyperplanes.get(start..start.checked_add(table)?))
            .unwrap_or_default();
        if planes.is_empty() {
            return 0;
        }
        let dim = self.dim.max(1);
        let mut hash = 0u64;
        let mut bit = 0usize;
        let quad = dim.saturating_mul(4);
        let mut quads = planes.chunks_exact(quad);
        for chunk in &mut quads {
            let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                chunk.get(..dim),
                chunk.get(dim..dim * 2),
                chunk.get(dim * 2..dim * 3),
                chunk.get(dim * 3..quad),
            ) else {
                break;
            };
            let (d0, d1, d2, d3) = dot4_f32(vector, p0, p1, p2, p3);
            if d0 >= 0.0 {
                hash |= 1u64 << bit;
            }
            if d1 >= 0.0 {
                hash |= 1u64 << (bit + 1);
            }
            if d2 >= 0.0 {
                hash |= 1u64 << (bit + 2);
            }
            if d3 >= 0.0 {
                hash |= 1u64 << (bit + 3);
            }
            bit += 4;
        }
        for plane in quads.remainder().chunks(dim) {
            let dot: f32 = vector.iter().zip(plane).map(|(&v, &h)| v * h).sum();
            if dot >= 0.0 {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
        hash
    }
}

/// An interned document ID inside [`LSHIndex`], optionally carrying its
/// caller-owned slot index for direct O(1) lookup.
#[derive(Clone, Debug)]
struct Interned {
    id: String,
    external: u32,
}

/// Document IDs by bucket, one table of buckets per [`LSH`] table.
#[derive(Clone, Debug, Default)]
pub struct LSHIndex {
    lsh: LSH,
    interned: Vec<Interned>,
    by_id: HashMap<String, u32>,
    tables: Vec<BucketMap>,
}

impl LSHIndex {
    /// An empty index for `dim`-wide vectors. More tables find more true
    /// neighbors; more hyperplanes per table make smaller buckets, so fewer
    /// candidates to score. Zero tables make one bucket holding every ID, so
    /// a query returns them all, as brute force would score them all.
    pub fn new(dim: usize, num_tables: usize, num_hyperplanes: usize) -> Self {
        // One table without hyperplanes hashes every vector to the same bucket.
        let (num_tables, num_hyperplanes) = match num_tables {
            0 => (1, 0),
            _ => (num_tables, num_hyperplanes),
        };
        Self {
            lsh: LSH::new(dim, num_tables, num_hyperplanes),
            interned: Vec::new(),
            by_id: HashMap::new(),
            tables: vec![BucketMap::default(); num_tables],
        }
    }

    fn intern(&mut self, id: &str, external: u32) -> u32 {
        if let Some(&slot) = self.by_id.get(id) {
            if let Some(entry) = self.interned.get_mut(slot as usize) {
                entry.external = external;
            }
            return slot;
        }
        let slot = u32::try_from(self.interned.len()).unwrap_or(u32::MAX);
        self.interned.push(Interned {
            id: id.to_owned(),
            external,
        });
        self.by_id.insert(id.to_owned(), slot);
        slot
    }

    /// Adds `id` to the bucket `embedding` falls in, in every table.
    pub fn insert(&mut self, id: &str, embedding: &[f64]) {
        self.insert_with_slot(id, 0, embedding);
    }

    /// Adds `id` (associated with `external` slot) to every table's bucket for
    /// `embedding`, converting `embedding` to `f32` once.
    pub(crate) fn insert_with_slot(&mut self, id: &str, external: u32, embedding: &[f64]) {
        let slot = self.intern(id, external);
        let lsh = &self.lsh;
        let tables = &mut self.tables;
        with_f32(embedding, lsh.dim, |v| {
            for (table_idx, table) in tables.iter_mut().enumerate() {
                let hash = lsh.hash_f32(v, table_idx);
                table.entry(hash).or_default().push(slot);
            }
        });
    }

    /// Removes `id` from the buckets `embedding` falls in, undoing
    /// [`Self::insert`] of the same pair.
    pub fn remove(&mut self, id: &str, embedding: &[f64]) {
        let Some(&slot) = self.by_id.get(id) else {
            return;
        };
        let lsh = &self.lsh;
        let tables = &mut self.tables;
        with_f32(embedding, lsh.dim, |v| {
            for (table_idx, table) in tables.iter_mut().enumerate() {
                let hash = lsh.hash_f32(v, table_idx);
                if let Some(ids) = table.get_mut(&hash) {
                    if let Some(at) = ids.iter().position(|&stored| stored == slot) {
                        ids.swap_remove(at);
                    }
                    if ids.is_empty() {
                        table.remove(&hash);
                    }
                }
            }
        });
    }

    /// Visits every deduplicated interned slot sharing a bucket with
    /// `embedding`, using a dense bitset instead of a string hash set.
    fn visit_unique<'a>(&'a self, embedding: &[f64], mut visit: impl FnMut(&'a Interned)) {
        const INLINE_WORDS: usize = 128;
        let words = self.interned.len().div_ceil(64);
        let mut inline_seen = [0u64; INLINE_WORDS];
        let mut heap_seen;
        let seen: &mut [u64] = if words <= INLINE_WORDS {
            inline_seen.get_mut(..words).unwrap_or_default()
        } else {
            heap_seen = vec![0u64; words];
            &mut heap_seen
        };
        with_f32(embedding, self.lsh.dim, |v| {
            for (table_idx, table) in self.tables.iter().enumerate() {
                let hash = self.lsh.hash_f32(v, table_idx);
                if let Some(slots) = table.get(&hash) {
                    for &slot in slots {
                        let idx = slot as usize;
                        let word = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if let Some(mask) = seen.get_mut(word)
                            && (*mask & bit) == 0
                        {
                            *mask |= bit;
                            if let Some(entry) = self.interned.get(idx) {
                                visit(entry);
                            }
                        }
                    }
                }
            }
        });
    }

    /// Each ID sharing a bucket with `embedding` in any table, once, in
    /// unspecified order.
    pub fn query(&self, embedding: &[f64]) -> Vec<&str> {
        let mut candidates = Vec::new();
        self.visit_unique(embedding, |entry| candidates.push(entry.id.as_str()));
        candidates
    }

    /// Visits the caller-owned external slot of each unique candidate sharing
    /// a bucket with `embedding`.
    pub(crate) fn visit_external_slots(&self, embedding: &[f64], mut visit: impl FnMut(usize)) {
        self.visit_unique(embedding, |entry| visit(entry.external as usize));
    }

    /// Removes every ID.
    pub fn clear(&mut self) {
        self.tables.iter_mut().for_each(HashMap::clear);
        self.interned.clear();
        self.by_id.clear();
    }
}

#[cfg(test)]
mod tests;

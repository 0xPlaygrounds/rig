//! Similarity and distance of embedding vectors.
//!
//! [`Embedding`](crate::embeddings::Embedding) reductions use fixed chunks and
//! left-to-right summation for reproducible ordering.
//!
//! ```
//! use rig_core::embeddings::{Embedding, distance::VectorDistance};
//!
//! let vector = Embedding { document: String::new(), vec: vec![1.0, 0.0] };
//! assert_eq!(vector.cosine_similarity(&vector, true), 1.0);
//! assert_eq!(vector.euclidean_distance(&vector), 0.0);
//! ```

/// Similarity and distance metrics of embedding vectors.
/// Supply equal-length vectors; the embedding implementation pairs only their
/// shared prefix. Unnormalized cosine requires nonzero magnitudes.
pub trait VectorDistance {
    /// The dot product.
    fn dot_product(&self, other: &Self) -> f64;

    /// Cosine similarity, from -1 to 1.
    /// If `normalized` is true, the vectors are taken as unit length and the
    /// dot product is returned.
    fn cosine_similarity(&self, other: &Self, normalized: bool) -> f64;

    /// The angle between the vectors as a fraction of pi, from 0 (same
    /// direction) to 1 (opposite). `normalized` is as for
    /// [`Self::cosine_similarity`].
    fn angular_distance(&self, other: &Self, normalized: bool) -> f64 {
        // Roundoff can push a valid cosine beyond the domain of acos.
        self.cosine_similarity(other, normalized)
            .clamp(-1.0, 1.0)
            .acos()
            / std::f64::consts::PI
    }

    /// The straight-line (L2) distance.
    fn euclidean_distance(&self, other: &Self) -> f64;

    /// The sum of the coordinates' absolute differences (L1).
    fn manhattan_distance(&self, other: &Self) -> f64;

    /// The largest absolute difference of a coordinate (L-infinity).
    fn chebyshev_distance(&self, other: &Self) -> f64;
}

/// Reduction chunk size. Preserve left-to-right summation within and across
/// chunks to keep floating-point results reproducible.
const CHUNK: usize = 256;

/// `term` of each pair of `a` and `b` summed in fixed chunks, left to right
/// within and across them.
fn pair_sum(a: &[f64], b: &[f64], term: impl Fn(f64, f64) -> f64) -> f64 {
    a.chunks(CHUNK)
        .zip(b.chunks(CHUNK))
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| term(*x, *y)).sum::<f64>())
        .sum()
}

/// `dot(a, b)`, `|a|^2`, and `|b|^2` computed in one pass over equal-length
/// slices, preserving exact 256-term chunked left-to-right summation order.
fn dot_and_norms(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    // Match `Iterator::sum::<f64>()`, which seeds with `-0.0` so signed zero
    // matches `pair_sum` bit-for-bit on empty or all-negative-zero inputs.
    let (mut dot_total, mut aa_total, mut bb_total) = (-0.0, -0.0, -0.0);
    for (ac, bc) in a.chunks(CHUNK).zip(b.chunks(CHUNK)) {
        let (mut d, mut aa, mut bb) = (-0.0, -0.0, -0.0);
        for (&x, &y) in ac.iter().zip(bc) {
            d += x * y;
            aa += x * x;
            bb += y * y;
        }
        dot_total += d;
        aa_total += aa;
        bb_total += bb;
    }
    (dot_total, aa_total, bb_total)
}

impl VectorDistance for crate::embeddings::Embedding {
    fn dot_product(&self, other: &Self) -> f64 {
        dot(&self.vec, &other.vec)
    }

    fn cosine_similarity(&self, other: &Self, normalized: bool) -> f64 {
        if normalized {
            return dot(&self.vec, &other.vec);
        }
        if self.vec.len() == other.vec.len() {
            let (dot_product, aa, bb) = dot_and_norms(&self.vec, &other.vec);
            return dot_product / (aa.sqrt() * bb.sqrt());
        }
        dot(&self.vec, &other.vec) / (magnitude(&self.vec) * magnitude(&other.vec))
    }

    fn euclidean_distance(&self, other: &Self) -> f64 {
        pair_sum(&self.vec, &other.vec, |x, y| (x - y).powi(2)).sqrt()
    }

    fn manhattan_distance(&self, other: &Self) -> f64 {
        pair_sum(&self.vec, &other.vec, |x, y| (x - y).abs())
    }

    fn chebyshev_distance(&self, other: &Self) -> f64 {
        self.vec
            .iter()
            .zip(&other.vec)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }
}

/// The dot product of `a` and `b`, summed as [`VectorDistance`] sums it.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    pair_sum(a, b, |x, y| x * y)
}

/// Four dot products against `prompt` in one pass, bit-identical to calling
/// [`dot`] four times. All five slices must have the same length.
pub(crate) fn dot4(prompt: &[f64], v0: &[f64], v1: &[f64], v2: &[f64], v3: &[f64]) -> [f64; 4] {
    let (mut t0, mut t1, mut t2, mut t3) = (-0.0, -0.0, -0.0, -0.0);
    let mut pc = prompt.chunks_exact(CHUNK);
    let mut c0 = v0.chunks_exact(CHUNK);
    let mut c1 = v1.chunks_exact(CHUNK);
    let mut c2 = v2.chunks_exact(CHUNK);
    let mut c3 = v3.chunks_exact(CHUNK);
    for ((((p, a0), a1), a2), a3) in (&mut pc)
        .zip(&mut c0)
        .zip(&mut c1)
        .zip(&mut c2)
        .zip(&mut c3)
    {
        let (mut s0, mut s1, mut s2, mut s3) = (-0.0, -0.0, -0.0, -0.0);
        for ((((&px, &x0), &x1), &x2), &x3) in p.iter().zip(a0).zip(a1).zip(a2).zip(a3) {
            s0 += x0 * px;
            s1 += x1 * px;
            s2 += x2 * px;
            s3 += x3 * px;
        }
        t0 += s0;
        t1 += s1;
        t2 += s2;
        t3 += s3;
    }
    let pr = pc.remainder();
    if !pr.is_empty() {
        let (mut s0, mut s1, mut s2, mut s3) = (-0.0, -0.0, -0.0, -0.0);
        for ((((&px, &x0), &x1), &x2), &x3) in pr
            .iter()
            .zip(c0.remainder())
            .zip(c1.remainder())
            .zip(c2.remainder())
            .zip(c3.remainder())
        {
            s0 += x0 * px;
            s1 += x1 * px;
            s2 += x2 * px;
            s3 += x3 * px;
        }
        t0 += s0;
        t1 += s1;
        t2 += s2;
        t3 += s3;
    }
    [t0, t1, t2, t3]
}

/// Eight dot products against `prompt` in one pass, bit-identical to calling
/// [`dot`] eight times. All nine slices must have the same length.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot8(
    prompt: &[f64],
    v0: &[f64],
    v1: &[f64],
    v2: &[f64],
    v3: &[f64],
    v4: &[f64],
    v5: &[f64],
    v6: &[f64],
    v7: &[f64],
) -> [f64; 8] {
    let (mut t0, mut t1, mut t2, mut t3) = (-0.0, -0.0, -0.0, -0.0);
    let (mut t4, mut t5, mut t6, mut t7) = (-0.0, -0.0, -0.0, -0.0);
    let mut pc = prompt.chunks_exact(CHUNK);
    let mut c0 = v0.chunks_exact(CHUNK);
    let mut c1 = v1.chunks_exact(CHUNK);
    let mut c2 = v2.chunks_exact(CHUNK);
    let mut c3 = v3.chunks_exact(CHUNK);
    let mut c4 = v4.chunks_exact(CHUNK);
    let mut c5 = v5.chunks_exact(CHUNK);
    let mut c6 = v6.chunks_exact(CHUNK);
    let mut c7 = v7.chunks_exact(CHUNK);
    for ((((((((p, a0), a1), a2), a3), a4), a5), a6), a7) in (&mut pc)
        .zip(&mut c0)
        .zip(&mut c1)
        .zip(&mut c2)
        .zip(&mut c3)
        .zip(&mut c4)
        .zip(&mut c5)
        .zip(&mut c6)
        .zip(&mut c7)
    {
        let (mut s0, mut s1, mut s2, mut s3) = (-0.0, -0.0, -0.0, -0.0);
        let (mut s4, mut s5, mut s6, mut s7) = (-0.0, -0.0, -0.0, -0.0);
        for ((((((((&px, &x0), &x1), &x2), &x3), &x4), &x5), &x6), &x7) in p
            .iter()
            .zip(a0)
            .zip(a1)
            .zip(a2)
            .zip(a3)
            .zip(a4)
            .zip(a5)
            .zip(a6)
            .zip(a7)
        {
            s0 += x0 * px;
            s1 += x1 * px;
            s2 += x2 * px;
            s3 += x3 * px;
            s4 += x4 * px;
            s5 += x5 * px;
            s6 += x6 * px;
            s7 += x7 * px;
        }
        t0 += s0;
        t1 += s1;
        t2 += s2;
        t3 += s3;
        t4 += s4;
        t5 += s5;
        t6 += s6;
        t7 += s7;
    }
    let pr = pc.remainder();
    if !pr.is_empty() {
        let (mut s0, mut s1, mut s2, mut s3) = (-0.0, -0.0, -0.0, -0.0);
        let (mut s4, mut s5, mut s6, mut s7) = (-0.0, -0.0, -0.0, -0.0);
        for ((((((((&px, &x0), &x1), &x2), &x3), &x4), &x5), &x6), &x7) in pr
            .iter()
            .zip(c0.remainder())
            .zip(c1.remainder())
            .zip(c2.remainder())
            .zip(c3.remainder())
            .zip(c4.remainder())
            .zip(c5.remainder())
            .zip(c6.remainder())
            .zip(c7.remainder())
        {
            s0 += x0 * px;
            s1 += x1 * px;
            s2 += x2 * px;
            s3 += x3 * px;
            s4 += x4 * px;
            s5 += x5 * px;
            s6 += x6 * px;
            s7 += x7 * px;
        }
        t0 += s0;
        t1 += s1;
        t2 += s2;
        t3 += s3;
        t4 += s4;
        t5 += s5;
        t6 += s6;
        t7 += s7;
    }
    [t0, t1, t2, t3, t4, t5, t6, t7]
}

/// The length of `vec`, summed as [`VectorDistance`] sums it.
pub(crate) fn magnitude(vec: &[f64]) -> f64 {
    pair_sum(vec, vec, |x, _| x * x).sqrt()
}

#[cfg(test)]
mod tests;

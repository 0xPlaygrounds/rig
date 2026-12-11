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

/// `N` dot products against `prompt` in one pass, bit-identical to calling
/// [`dot`] `N` times. All slices must have the same length.
pub(crate) fn dot_n<const N: usize>(prompt: &[f64], vs: [&[f64]; N]) -> [f64; N] {
    let mut totals = [-0.0_f64; N];
    let mut offset = 0;
    for p_chunk in prompt.chunks(CHUNK) {
        let end = offset + p_chunk.len();
        let v_chunks = vs.map(|v| v.get(offset..end).unwrap_or_default());
        let mut sums = [-0.0_f64; N];
        for (i, &px) in p_chunk.iter().enumerate() {
            for (sum, vc) in sums.iter_mut().zip(v_chunks) {
                if let Some(&x) = vc.get(i) {
                    *sum += x * px;
                }
            }
        }
        for (total, sum) in totals.iter_mut().zip(sums) {
            *total += sum;
        }
        offset = end;
    }
    totals
}

/// The length of `vec`, summed as [`VectorDistance`] sums it.
pub(crate) fn magnitude(vec: &[f64]) -> f64 {
    pair_sum(vec, vec, |x, _| x * x).sqrt()
}

#[cfg(test)]
mod tests;

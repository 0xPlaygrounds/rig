use super::VectorDistance;
use crate::embeddings::Embedding;

#[test]
fn every_metric_of_one_pair() {
    let a = Embedding {
        document: String::new(),
        vec: vec![1.0, 2.0, 3.0],
    };
    let b = Embedding {
        document: String::new(),
        vec: vec![1.0, 5.0, 7.0],
    };
    assert_eq!(a.dot_product(&b), 32.0);
    assert_eq!(a.angular_distance(&b, false), 0.0502980301830343);
    assert_eq!(a.euclidean_distance(&b), 5.0);
    assert_eq!(a.manhattan_distance(&b), 7.0);
    assert_eq!(a.chebyshev_distance(&b), 4.0);
}

/// Every sum is taken in fixed chunks in index order, so a score is the
/// same bits on every run. (A recorded retrieval score that differed in its last digit
/// between two replays of one cassette is how this was found.)
#[test]
fn a_score_is_the_same_bits_on_every_run() {
    let a = Embedding {
        document: "a".into(),
        vec: (0..5000)
            .map(|i| ((i * 7919) % 1000) as f64 / 997.0 - 0.5)
            .collect(),
    };
    let b = Embedding {
        document: "b".into(),
        vec: (0..5000)
            .map(|i| ((i * 104729) % 1000) as f64 / 991.0 - 0.5)
            .collect(),
    };
    let first = (
        a.cosine_similarity(&b, true),
        a.cosine_similarity(&b, false),
    );
    for _ in 0..64 {
        let again = (
            a.cosine_similarity(&b, true),
            a.cosine_similarity(&b, false),
        );
        assert_eq!(first.0.to_bits(), again.0.to_bits());
        assert_eq!(first.1.to_bits(), again.1.to_bits());
    }
    // And the same bits as the chunked reference: 256-term chunks summed
    // left to right, then the chunk sums.
    let reference: f64 = a
        .vec
        .chunks(256)
        .zip(b.vec.chunks(256))
        .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>())
        .collect::<Vec<f64>>()
        .into_iter()
        .sum();
    assert_eq!(first.0.to_bits(), reference.to_bits());
}

#[test]
fn batched_dots_and_fused_cosine_match_scalar_bits() {
    use super::{dot, dot_n, magnitude};

    for len in [0usize, 1, 7, 255, 256, 257, 384, 513] {
        let make = |seed: usize| -> Vec<f64> {
            (0..len)
                .map(|i| {
                    (((i.wrapping_mul(7919) ^ seed.wrapping_mul(104729)) % 1000) as f64) / 997.0
                        - 0.5
                })
                .collect()
        };
        let prompt = make(1);
        let vs: Vec<Vec<f64>> = (2..10).map(make).collect();
        let expected: Vec<f64> = vs.iter().map(|v| dot(v, &prompt)).collect();
        let got4 = dot_n(
            &prompt,
            [
                vs.first().map_or(&[][..], Vec::as_slice),
                vs.get(1).map_or(&[][..], Vec::as_slice),
                vs.get(2).map_or(&[][..], Vec::as_slice),
                vs.get(3).map_or(&[][..], Vec::as_slice),
            ],
        );
        for (got, want) in got4.iter().zip(expected.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "dot4 mismatch at len={len}");
        }
        let got8 = dot_n(
            &prompt,
            [
                vs.first().map_or(&[][..], Vec::as_slice),
                vs.get(1).map_or(&[][..], Vec::as_slice),
                vs.get(2).map_or(&[][..], Vec::as_slice),
                vs.get(3).map_or(&[][..], Vec::as_slice),
                vs.get(4).map_or(&[][..], Vec::as_slice),
                vs.get(5).map_or(&[][..], Vec::as_slice),
                vs.get(6).map_or(&[][..], Vec::as_slice),
                vs.get(7).map_or(&[][..], Vec::as_slice),
            ],
        );
        for (got, want) in got8.iter().zip(expected.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "dot8 mismatch at len={len}");
        }
        if len > 0 {
            let a = Embedding {
                document: String::new(),
                vec: prompt.clone(),
            };
            let b = Embedding {
                document: String::new(),
                vec: vs.first().cloned().unwrap_or_default(),
            };
            let separate = dot(&a.vec, &b.vec) / (magnitude(&a.vec) * magnitude(&b.vec));
            assert_eq!(
                a.cosine_similarity(&b, false).to_bits(),
                separate.to_bits(),
                "fused cosine mismatch at len={len}"
            );
        }
    }
}

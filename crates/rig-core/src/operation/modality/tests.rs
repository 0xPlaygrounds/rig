use super::{Buffer, Embedded, EmbeddingResponse, ProviderError};
use crate::wire::{Call, Capabilities, Descriptor, Mode};

#[test]
fn only_a_positive_width_is_checked_and_the_first_mismatch_precedes_count() {
    let vectors = || EmbeddingResponse::from_vectors([vec![0.0; 2], vec![0.0; 3], vec![0.0; 4]]);
    for declared in [None, Some(0), Some(2)] {
        let wire = Descriptor::new("source")
            .capabilities(Capabilities::embedding(8, 2).declaring(declared));
        let call = Call::new(&wire, Mode::Unary);
        let batch = Embedded::over(vec!["one".into()], &call);
        let error = batch.assemble(&mut vectors());
        if declared == Some(2) {
            assert!(matches!(error, Err(ProviderError::MismatchedDimensions {
                provider, requested: 2, returned: 3,
            }) if provider == "source"));
        } else {
            assert!(matches!(error, Err(ProviderError::Response(message))
                if message.detail == "provider returned 3 embeddings for 1 documents"));
        }
    }
}

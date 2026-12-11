use super::{SILERO_V5_SHA256, Silero, sha256_hex, verify_model_sha256};
use crate::config::SileroConfig;
use crate::error::VadError;

#[test]
fn sha256_verification_rejects_modified_weights() {
    let sample = b"not a real onnx model";
    let digest = sha256_hex(sample);
    assert!(verify_model_sha256(sample, &digest).is_ok());

    let res = verify_model_sha256(sample, SILERO_V5_SHA256);
    assert!(matches!(res, Err(VadError::ChecksumMismatch { .. })));
}

#[test]
fn from_file_verified_rejects_bad_checksum_before_loading_onnx() {
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    if let Ok(dir) = dir {
        let path = dir.path().join("fake.onnx");
        assert!(std::fs::write(&path, b"corrupted").is_ok());

        let res = Silero::from_file_verified(&path, SILERO_V5_SHA256, SileroConfig::default());
        assert!(matches!(res, Err(VadError::ChecksumMismatch { .. })));
    }
}

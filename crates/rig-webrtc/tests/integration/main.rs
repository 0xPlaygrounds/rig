//! The integration tests of rig-webrtc, one module per suite, linked into one
//! binary. `sessions` runs two connections of this crate back to back in
//! memory, on a clock the test moves. `udp` runs them over loopback UDP on
//! the wall clock, and `probe` dials a real endpoint when asked to.

mod probe;
mod sessions;
mod support;
mod udp;

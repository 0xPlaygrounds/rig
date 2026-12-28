//! The handler table's diagnostics name what a handler author implements.

#![allow(clippy::expect_used)]

/// The expected output names `Serve` and nothing the author cannot
/// implement: not the crate-private boxed trait.
#[test]
fn the_diagnostic_recommends_serve_and_nothing_private() {
    let stderr = std::fs::read_to_string("tests/ui/serve/fail_not_a_serve.stderr")
        .expect("the case's expected output is checked in");
    assert!(stderr.contains("Serve"), "{stderr}");
    assert!(
        !stderr.contains("`Handler`") && !stderr.contains("Layer<"),
        "the diagnostic must not recommend a private trait or type:\n{stderr}"
    );
}

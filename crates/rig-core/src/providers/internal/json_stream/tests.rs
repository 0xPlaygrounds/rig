use base64::{Engine as _, prelude::BASE64_STANDARD};

use super::is_valid_standard_base64;

#[test]
fn base64_validator_matches_standard_decoder() {
    let cases = [
        "",
        "YQ==",
        "YWI=",
        "YWJj",
        "c2lnbmF0dXJl",
        "YWJ=",
        "YQ=",
        "YQ===",
        "Y===",
        "====",
        "A===",
        "AB==",
        "AC==",
        "ABC=",
        "ABD=",
        "AB+/",
        "AB-_",
        "YWJj\n",
        "YWJj ",
        "YWI==",
    ];
    for case in cases {
        assert_eq!(
            is_valid_standard_base64(case),
            BASE64_STANDARD.decode(case).is_ok(),
            "mismatch for {case:?}"
        );
    }
}

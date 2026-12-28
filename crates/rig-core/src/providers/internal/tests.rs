use super::transport_id;

#[test]
fn a_transport_id_is_21_url_safe_characters() {
    let id = transport_id();
    assert_eq!(id.len(), 21);
    assert!(
        id.bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte)),
        "{id}"
    );
}

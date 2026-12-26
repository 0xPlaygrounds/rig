use super::*;

#[test]
fn characters_no_keyboard_has_get_a_key() {
    assert_eq!(typed('平'), None);
    let map = String::from_utf8_lossy(&keymap(&['é', '平', '🦊'])).into_owned();
    for line in [
        "<FK13> { [ U00E9 ] }",
        "<FK14> { [ U5E73 ] }",
        "<FK15> { [ U1F98A ] }",
    ] {
        assert!(map.contains(line), "{map}");
    }
    assert!(map.ends_with('\0'));
}

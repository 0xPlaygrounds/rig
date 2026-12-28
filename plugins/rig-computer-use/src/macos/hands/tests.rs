use std::collections::BTreeSet;

use super::*;
use crate::input::chord;

#[test]
fn every_key_an_agent_can_name_is_one_of_its_own() {
    let codes: BTreeSet<u16> = KEYS.iter().map(|(_, mac)| *mac).collect();
    assert_eq!(codes.len(), KEYS.len(), "no two are the same");
    let characters = (' '..='~').map(String::from);
    let named = [
        "escape",
        "backspace",
        "tab",
        "return",
        "space",
        "home",
        "up",
        "pageup",
        "left",
        "right",
        "end",
        "down",
        "pagedown",
        "insert",
        "delete",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
        "plus",
        "shift",
        "ctrl",
        "alt",
        "cmd",
    ];
    for name in characters
        .filter(|c| c != " ")
        .chain(named.map(str::to_owned))
    {
        let held = chord(&name).unwrap_or_default();
        assert!(!held.keys.is_empty(), "{name}");
        assert!(held.keys.iter().all(|key| code(*key).is_some()), "{name}");
    }
}

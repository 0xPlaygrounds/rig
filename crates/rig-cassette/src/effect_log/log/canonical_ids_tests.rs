use serde_json::json;

use super::{canonical_compact_json, canonical_local_ids};

#[test]
fn renames_uuids_in_first_appearance_order_and_embedded_text() {
    let u0 = "7ecaf57b-5bbb-4b9e-a440-63738a5939ec";
    let u1 = "11111111-2222-4333-8444-555555555555";
    let input = json!({
        "first_ref": u1,
        "calls": [
            {"local": u0},
            {"local": u1},
            {"note": format!("prefix {u1} middle {u0} suffix")}
        ],
        "ignored_multi_field": {"local": "99999999-9999-4999-8999-999999999999", "extra": true}
    });
    let actual = canonical_local_ids(input);
    let expected = json!({
        "first_ref": "00000000-0000-4000-8000-000000000000",
        "calls": [
            {"local": "00000000-0000-4000-8000-000000000001"},
            {"local": "00000000-0000-4000-8000-000000000000"},
            {"note": "prefix 00000000-0000-4000-8000-000000000000 middle 00000000-0000-4000-8000-000000000001 suffix"}
        ],
        "ignored_multi_field": {"local": "99999999-9999-4999-8999-999999999999", "extra": true}
    });
    assert_eq!(actual, expected);
}

#[test]
fn fixed_id_collision_is_never_renamed_twice() {
    let fixed0 = "00000000-0000-4000-8000-000000000000";
    let other = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
    let input = json!([
        {"local": other},
        {"local": fixed0},
        format!("both {other} and {fixed0}")
    ]);
    let actual = canonical_local_ids(input);
    assert_eq!(
        actual,
        json!([
            {"local": "00000000-0000-4000-8000-000000000000"},
            {"local": "00000000-0000-4000-8000-000000000001"},
            "both 00000000-0000-4000-8000-000000000000 and 00000000-0000-4000-8000-000000000001"
        ])
    );
}

#[test]
fn non_uuid_ids_and_object_keys_preserve_semantics() {
    let input = json!({
        "call_a": "untouched value",
        "items": [
            {"local": "call_a"},
            {"local": "call_b"},
            "embedded call_b and call_a"
        ]
    });
    let actual = canonical_local_ids(input);
    assert_eq!(
        actual,
        json!({
            "call_a": "untouched value",
            "items": [
                {"local": "00000000-0000-4000-8000-000000000000"},
                {"local": "00000000-0000-4000-8000-000000000001"},
                "embedded 00000000-0000-4000-8000-000000000001 and 00000000-0000-4000-8000-000000000000"
            ]
        })
    );
}

#[test]
fn compact_json_preserves_object_keys_and_falls_back_for_embedded() {
    let u0 = "7ecaf57b-5bbb-4b9e-a440-63738a5939ec";
    let u1 = "11111111-2222-4333-8444-555555555555";
    let with_key = json!({
        "calls": [{"local": u0}, {"local": u1}],
        "refs": [u1, u0],
        "map": { u0: 1 }
    });
    let compact = canonical_compact_json(&with_key, 0);
    assert!(compact.is_some());
    if let Some(bytes) = compact {
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        assert_eq!(parsed, canonical_local_ids(with_key));
    }

    let embedded = json!({
        "calls": [{"local": u0}],
        "note": format!("saw {u0} in text")
    });
    assert!(canonical_compact_json(&embedded, 0).is_none());

    let non_uuid = json!({"local": "short-id"});
    assert!(canonical_compact_json(&non_uuid, 0).is_none());
}

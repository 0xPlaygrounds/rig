use super::*;

#[test]
fn only_cancellers_of_dead_rigs_are_stale() {
    let modules = "1\tmodule-always-sink\t\n\
        7\tmodule-echo-cancel\taec_method=webrtc source_name=rig_echo_41_source sink_name=rig_echo_41_sink\n\
        8\tmodule-echo-cancel\taec_method=webrtc source_name=rig_echo_42_source sink_name=rig_echo_42_sink\n\
        9\tmodule-echo-cancel\tsource_name=someone_elses\n\
        10\tmodule-loopback\tsource=rig_echo_41_source";
    assert_eq!(stale(modules, |process| process == 42), ["7"]);
    assert!(stale(modules, |_| true).is_empty());
    assert!(stale("", |_| false).is_empty());
}

#[test]
fn streams_are_found_through_their_client_whatever_type_the_index_has() {
    let clients = r#"[
        {"index": 5, "properties": {"application.process.id": "100"}},
        {"index": 6, "properties": {"application.process.id": "200"}},
        {"index": 7, "properties": {}}
    ]"#;
    let streams = r#"[
        {"index": 11, "client": "5", "sink": 92},
        {"index": 12, "client": 6, "sink": 4294967295},
        {"index": 13, "client": "7", "sink": 92},
        {"index": 14},
        {"index": 15, "client": 5}
    ]"#;
    let on = |process| streams_of(process, clients, streams, "sink");
    let pair = |stream: &str, device: &str| (stream.to_owned(), device.to_owned());
    assert_eq!(on(100), [pair("11", "92"), pair("15", "")]);
    assert_eq!(on(200), [pair("12", "4294967295")]);
    assert!(on(300).is_empty());
    assert!(streams_of(100, "not json", streams, "sink").is_empty());
}

#[test]
fn a_device_is_found_by_its_name() {
    let sinks = r#"[{"index": 92, "name": "speakers"}, {"index": 180, "name": "rig_echo_1_sink"}]"#;
    assert_eq!(index_of("rig_echo_1_sink", sinks).as_deref(), Some("180"));
    assert_eq!(index_of("rig_echo_2_sink", sinks), None);
    assert_eq!(index_of("speakers", "not json"), None);
}

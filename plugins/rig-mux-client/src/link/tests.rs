use super::*;

#[test]
fn a_renamed_host_must_still_serve_the_pinned_environment() {
    let route = Route {
        name: "alias".into(),
        environment: "expected".into(),
        directory: "/workspace".into(),
        launcher: "/bin/rig".into(),
        remote: None,
    };
    assert!(header("rig-mux\t1\tid\t/path\texpected\n", &route).is_ok());
    for line in [
        "rig-mux\t1\tid\t/path\tother\n",
        "rig-mux\t2\tid\t/path\texpected\n",
        "rig-mux\t1\tid\t/path\t\n",
    ] {
        assert!(header(line, &route).is_err());
    }
}

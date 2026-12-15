use super::*;

fn settings(home: &Home, text: &str) -> SettingsFile {
    let file = SettingsFile::parse(home.settings(), text);
    assert!(file.is_ok(), "{file:?}");
    file.unwrap_or_else(|_| SettingsFile {
        path: home.settings(),
        document: Default::default(),
    })
}

#[test]
fn a_revision_only_changes_its_own_path() {
    let home = Home::at("workspace");
    let mut file = settings(
        &home,
        "# keep\n[plugins]\n[[plugins.extra]]\ncrate = 'other'\nplugin = 'other::Other'\npath = 'unrelated'\n",
    );
    for _ in 0..2 {
        let id = SessionId::generate();
        let selected = select(&mut file, &home, "first_check", &id);
        assert!(selected.is_ok(), "{selected:?}");
        let Ok(selected) = selected else { return };
        assert_eq!(selected.extra.len(), 2);
        assert_eq!(
            selected.extra.last().map(|e| &e.source),
            Some(&Source::Path(
                home.plugins()
                    .join("workflows/first_check")
                    .join(id.as_str())
            ))
        );
        let text = file.document.to_string();
        assert!(text.contains("# keep") && text.contains("path = 'unrelated'"));
    }
}

#[test]
fn never_repurpose_an_existing_crate_or_override_an_explicit_disable() {
    let home = Home::at("workspace");
    for name in ["", "../escape", "A", "dash-name", "a/b", "1", "a.b", "a\nb"] {
        assert!(
            directory(&home, name, &SessionId::generate()).is_err(),
            "{name:?}"
        );
    }
    let mut file = settings(
        &home,
        "[[plugins.extra]]\ncrate='rig-workflow-check'\nplugin='rig_workflow_check::WorkflowPlugin'\npath='manual'\n",
    );
    assert!(select(&mut file, &home, "check", &SessionId::generate()).is_err());
    let mut file = settings(&home, "");
    let first = SessionId::generate();
    assert!(select(&mut file, &home, "check", &first).is_ok());
    assert!(config::turn(&mut file, &[("rig_workflow_check::WorkflowPlugin", false)]).is_ok());
    assert!(select(&mut file, &home, "check", &SessionId::generate()).is_err());
}

#[test]
fn framing_preserves_source_and_separates_fixtures() {
    let sources = Sources {
        manifest: "[package]\n".into(),
        library: "// café\r\n\0".into(),
        main: String::new(),
    };
    let fixtures = "[{\"input\":\"\"}]\n";
    let mut bytes = sources.encode(&[fixtures]);
    let result = Sources::decode::<1>(bytes.as_slice());
    assert!(
        matches!(result, Ok((copy, [examples])) if copy.manifest == sources.manifest && copy.library == sources.library && copy.main == sources.main && examples == fixtures)
    );
    assert!(Sources::decode::<0>(bytes.as_slice()).is_err());
    bytes.pop();
    assert!(Sources::decode::<1>(bytes.as_slice()).is_err());
    assert!(Sources::decode::<0>(u64::MAX.to_le_bytes().as_slice()).is_err());
}

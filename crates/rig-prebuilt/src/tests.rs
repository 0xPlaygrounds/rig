use std::ffi::OsString;
#[cfg(unix)]
use std::os::unix::ffi::OsStringExt;

use rig_harness::PluginSource;
use rig_harness::harness_protocol::config::BUILT_IN;
use rig_harness::harness_protocol::env;
use rig_harness::prelude::*;

use super::{PLUGINS, configured_plugins};

#[test]
fn table_matches_built_in_minus_rig_inspect() {
    let actual: Vec<&str> = PLUGINS.iter().map(|(path, _)| *path).collect();
    let expected: Vec<&str> = BUILT_IN
        .iter()
        .filter(|built_in| built_in.available() && built_in.krate != "rig-inspect")
        .map(|built_in| built_in.plugin)
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn missing_or_unknown_plugins_fail_and_empty_runs_none() {
    let missing = configured_plugins(None);
    assert!(
        missing
            .as_ref()
            .is_err_and(|why| why.contains(env::PLUGINS)),
        "{missing:?}"
    );

    let empty = configured_plugins(Some(Ok(String::new())));
    assert!(empty.as_ref().is_ok_and(Vec::is_empty), "{empty:?}");

    let inspect = configured_plugins(Some(Ok("rig_inspect::InspectPlugin".to_owned())));
    assert!(
        inspect
            .as_ref()
            .is_err_and(|why| why.contains("rig_inspect::InspectPlugin")),
        "{inspect:?}"
    );

    let unknown = configured_plugins(Some(Ok("unknown::Plugin".to_owned())));
    assert!(
        unknown
            .as_ref()
            .is_err_and(|why| why.contains("unknown::Plugin")),
        "{unknown:?}"
    );

    #[cfg(unix)]
    {
        let invalid_utf8 = configured_plugins(Some(Err(OsString::from_vec(vec![0xff]))));
        assert!(invalid_utf8.is_err());
    }
}

#[test]
fn resolved_plugins_report_registry_version_source() {
    let loaders = configured_plugins(Some(Ok(
        "rig_basics::BasicCommandsPlugin,rig_tui::TuiPlugin".to_owned(),
    )));
    assert!(loaders.is_ok(), "{loaders:?}");
    let Ok(loaders) = loaders else { return };
    assert_eq!(loaders.len(), 2);

    let mut app = App::new();
    for add in loaders {
        add(&mut app);
    }
    let mut sources: Vec<(&str, &str)> = app
        .world_mut()
        .query::<&PluginSource>()
        .iter(app.world())
        .map(|source| (source.package.as_str(), source.source.as_str()))
        .collect();
    sources.sort_unstable();
    let expected_source = format!("version {}", env!("CARGO_PKG_VERSION"));
    assert_eq!(
        sources,
        [
            ("rig-basics", expected_source.as_str()),
            ("rig-tui", expected_source.as_str()),
        ]
    );
}

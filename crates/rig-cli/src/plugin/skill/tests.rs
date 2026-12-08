use super::*;

/// The same whether a home's first build is of its own project or of the
/// safe one, and a later first build of the other writes no skill.
#[test]
fn a_new_home_gets_the_skill_once_and_a_deleted_one_stays_deleted() {
    let root = std::env::temp_dir().join(format!("rig-skill-{}", std::process::id()));
    let home = Home::at(&root);
    let file = file(&home);
    for (opened, next) in [
        (home.project(), safe_project(&home)),
        (safe_project(&home), home.project()),
    ] {
        fs::remove_dir_all(&root).ok();
        let result = (|| -> Result<_> {
            // A first build that fails before it writes the project.
            let failed = set_up(&home, || Err("bad settings".into())).is_err() && !file.exists();
            let first = set_up(&home, || fs::create_dir_all(&opened).map_err(Into::into))?;
            let written = fs::read_to_string(&file)?;
            fs::remove_file(&file)?;
            let again = set_up(&home, || fs::create_dir_all(&next).map_err(Into::into))?;
            Ok((failed, first, written, again, file.exists()))
        })();
        fs::remove_dir_all(&root).ok();
        assert!(result.is_ok(), "{result:?}");
        let (failed, first, written, again, back) = result.unwrap_or_default();
        assert_eq!((failed, first, again, back), (true, None, None, false));
        assert!(
            written.starts_with("---\nname: writing-rig-plugins\n"),
            "{written}"
        );
    }
}

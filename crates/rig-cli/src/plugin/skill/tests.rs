use super::*;
use std::error::Error;

/// The same whether a home's first build is of its own project or of the
/// safe one: writing the skill before creating the first project directory
/// survives an interruption before the directory exists, and a later build
/// never recreates a deleted skill.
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
        let result = (|| -> Result<_, Box<dyn Error>> {
            // Interrupted after skill write, before the first project directory exists:
            // retrying on the other build path preserves the skill without error, and
            // leaves no staging temp files beside SKILL.md. A pre-existing colliding
            // staging file is skipped rather than unlinked.
            let skill_dir = file.parent().ok_or("no skill parent")?;
            fs::create_dir_all(skill_dir)?;
            let pre_existing = skill_dir.join(format!(".SKILL.md.{}.0", std::process::id()));
            fs::write(&pre_existing, "other launcher")?;
            let before_dir = write_if_new(&home);
            let retry = write_if_new(&home);
            assert_eq!(fs::read_to_string(&pre_existing)?, "other launcher");
            fs::remove_file(&pre_existing)?;
            let entries: Vec<_> = fs::read_dir(skill_dir)?.collect::<std::io::Result<Vec<_>>>()?;
            assert_eq!(entries.len(), 1, "staging file left behind: {entries:?}");
            fs::create_dir_all(&opened)?;
            let written = fs::read_to_string(&file)?;
            fs::remove_file(&file)?;
            // Once either project exists, deleting the skill stays deleted across builds.
            let again = write_if_new(&home);
            fs::create_dir_all(&next)?;
            let after_next = write_if_new(&home);
            Ok((before_dir, retry, written, again, after_next, file.exists()))
        })();
        fs::remove_dir_all(&root).ok();
        assert!(result.is_ok(), "{result:?}");
        let (before_dir, retry, written, again, after_next, back) = result.unwrap_or_default();
        assert_eq!(
            (before_dir, retry, again, after_next, back),
            (None, None, None, None, false)
        );
        assert!(
            written.starts_with("---\nname: writing-rig-plugins\n"),
            "{written}"
        );
    }
}

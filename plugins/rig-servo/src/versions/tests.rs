use super::*;

fn home(name: &str) -> PathBuf {
    let home = std::env::temp_dir().join(format!("rig-servo-{name}-{}", std::process::id()));
    remove(&home).ok();
    home
}

fn edit(versions: &Versions, text: &str) -> io::Result<()> {
    fs::write(versions.ui.join("app.js"), text)
}

#[test]
fn a_version_is_a_copy_and_the_shipped_one_is_never_lost() -> io::Result<()> {
    let home = home("copy");
    let mut versions = Versions::open(&home, home.join("ui"))?;
    let same = versions.candidate().copy()?;
    let mut last = Vec::new();
    for n in 1..=8 {
        edit(&versions, &format!("// {n}"))?;
        let candidate = versions.candidate();
        let copied = candidate.copy()?;
        // What is saved after the copy is not what was rehearsed.
        edit(&versions, "broken(")?;
        versions.promote(&candidate)?;
        last.push((copied, versions.current() == candidate.version));
    }
    let shown = fs::read_to_string(versions.dir(versions.current()).join("app.js"))?;
    let reopened = Versions::open(&home, home.join("ui"))?;
    let (current, kept) = (versions.current(), versions.good.len());
    for _ in 0..10 {
        versions.reject(versions.current());
    }
    let fallback = fs::read_to_string(versions.dir(versions.current()).join("app.js"))?;
    remove(&home)?;
    assert!(!same, "the files shipped are the version shown");
    assert!(last.iter().all(|it| *it == (true, true)), "{last:?}");
    assert_eq!(shown, "// 8");
    assert_eq!(reopened.current(), current);
    assert_eq!(kept, KEPT + 1);
    assert_eq!(versions.current(), 0);
    assert_eq!(fallback, include_str!("../../ui/app.js"));
    Ok(())
}

#[cfg(unix)]
#[test]
fn links_and_hidden_files_are_not_copied() -> io::Result<()> {
    let home = home("links");
    let mut versions = Versions::open(&home, home.join("ui"))?;
    fs::write(home.join("secret.txt"), "key")?;
    std::os::unix::fs::symlink(home.join("secret.txt"), versions.ui.join("leak.json"))?;
    fs::write(versions.ui.join(".app.js.swp"), "")?;
    let copied = versions.candidate().copy()?;
    remove(&home)?;
    assert!(!copied, "neither counts as a change");
    Ok(())
}

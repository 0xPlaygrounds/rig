use super::*;
use crate::test_support::{TempDir, TempHome, need_ok};

const MCP: &str = "rig_mcp_client::mcp::McpPlugin";
const SKILLS: &str = "rig_basics::skills::SkillsPlugin";
const SAVE: &str = "reactor_save::SavePlugin";

/// A user's own `settings.toml`, with comments.
const COMMENTED: &str = "# My rig.\n[tui] # the view\n# keep this\n\n# Plugins I tried:\n";

fn old_home(test: &str) -> TempHome {
    TempHome::new("rig-plugin", test)
}

fn home_with(test: &str, settings: &str) -> TempHome {
    TempHome::with_settings("rig-plugin", test, settings)
}

/// `rig plugin` with `args` on `home`.
fn run(home: &Home, args: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    super::run(
        &crate::test_launch(home, Path::new("/opt/rig/bin/rig"))?,
        args,
    )
}

/// Reads `home.settings()` as a string.
fn read_settings(home: &Home) -> Result<String, Box<dyn Error>> {
    Ok(fs::read_to_string(home.settings())?)
}

#[test]
fn enable_and_disable_keep_the_users_comments_and_undo_each_other() {
    let home = home_with("comments", COMMENTED);
    need_ok!(run(&home, &["enable", MCP]));
    let enabled = need_ok!(read_settings(&home));
    need_ok!(run(&home, &["disable", SKILLS]));
    need_ok!(run(&home, &["enable", SKILLS]));
    need_ok!(run(&home, &["disable", MCP]));
    let undone = need_ok!(read_settings(&home));
    assert!(enabled.starts_with(COMMENTED), "{enabled}");
    assert!(
        enabled.ends_with(&format!("[plugins]\nenable = [\"{MCP}\"]\n")),
        "{enabled}"
    );
    assert!(undone.starts_with(COMMENTED) && !undone.contains(MCP) && !undone.contains(SKILLS));
}

#[test]
fn a_plugin_that_does_not_build_here_is_refused() {
    let home = old_home("target");
    if let Some(elsewhere) = BUILT_IN.iter().find(|built_in| !built_in.available()) {
        let refused = run(&home, &["enable", elsewhere.plugin]).err();
        assert!(refused.is_some_and(|why| why.to_string().contains(std::env::consts::OS)));
    }
}

#[test]
fn disabling_a_plugin_that_does_not_build_here_fixes_the_file() {
    if let Some(elsewhere) = BUILT_IN.iter().find(|built_in| !built_in.available()) {
        let on = format!("[plugins]\nenable = [\"{}\"]\n", elsewhere.plugin);
        let home = home_with("unavailable-off", &on);
        need_ok!(run(&home, &["disable", elsewhere.plugin]));
        need_ok!(config::chosen(&home));
    }
}

#[test]
fn a_new_plugin_crate_is_an_extra_of_the_home() {
    let home = home_with("new", COMMENTED);
    need_ok!(run(&home, &["new", "word-count"]));
    let text = need_ok!(read_settings(&home));
    let extras = need_ok!(config::chosen(&home)).extra;
    assert!(
        text.starts_with(COMMENTED) && text.contains("# Made by `rig plugin new word-count`."),
        "{text}"
    );
    assert_eq!(
        extras
            .iter()
            .map(|extra| extra.plugin.as_str())
            .collect::<Vec<_>>(),
        ["word_count::WordCountPlugin"]
    );
}

/// Of commands that make one plugin at once, one makes it, and the others
/// leave its crate alone.
#[test]
fn a_plugin_made_twice_at_once_is_made_once() {
    for round in 0..40 {
        let home = home_with(&format!("new-race-{round}"), COMMENTED);
        let start = std::sync::Barrier::new(4);
        let made = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        run(&home, &["new", "word-count"]).is_ok()
                    })
                })
                .collect();
            let runs = runs.into_iter().map(|run| run.join().unwrap_or(false));
            runs.filter(|made| *made).count()
        });
        assert_eq!(made, 1, "round {round}");
        let extras = need_ok!(config::chosen(&home)).extra;
        assert_eq!(extras.len(), 1, "round {round}");
        let directory = home.plugins().join("word-count");
        for file in ["Cargo.toml", "src/lib.rs", ".cargo/config.toml"] {
            assert!(directory.join(file).is_file(), "round {round}: {file}");
        }
    }
}

#[test]
fn plugin_help_anywhere_succeeds_without_creating_a_home() {
    let home = old_home("help");
    let cases: &[&[&str]] = &[
        &["--help"],
        &["add", "--help"],
        &["enable", "-h"],
        &["add", MCP, "--path", "--help"],
        &["-h", "new", "example"],
        &["unknown", "--help"],
    ];
    for args in cases {
        let result = run(&home, args);
        assert!(
            matches!(result, Ok(code) if code == ExitCode::SUCCESS),
            "{args:?}: {result:?}"
        );
    }
    assert!(!home.root().exists());
}

#[test]
fn missing_or_unknown_plugin_commands_are_refused_without_creating_a_home() {
    let home = old_home("refused");
    for args in [&[][..], &["unknown"], &["enable"], &["add"], &["remove"]] {
        let result = run(&home, args);
        assert!(
            matches!(result, Ok(code) if code == ExitCode::from(REFUSED_EXIT_CODE)),
            "{args:?}: {result:?}"
        );
    }
    assert!(!home.root().exists());
}

#[test]
fn enabling_an_unknown_type_does_not_change_the_file() {
    let original = "# An older home.\n";
    let home = home_with("unknown", original);
    let failure = run(&home, &["enable", "rig_mcp_client::mcp::UnknownPlugin"])
        .err()
        .map(|why| why.to_string());
    assert!(
        failure
            .as_deref()
            .is_some_and(|why| why.contains("rig plugin list")),
        "{failure:?}"
    );
    assert_eq!(need_ok!(read_settings(&home)), original);
}

#[test]
fn the_scaffold_names_the_plugin_and_its_command() {
    assert_eq!(type_name("agent-viz"), "AgentVizPlugin");
    assert_eq!(type_name("my_plugin"), "MyPlugin");
    let lib = lib_rs("word-count", &type_name("word-count"));
    assert!(lib.contains("pub struct WordCountPlugin;"));
    assert!(lib.contains("impl Plugin for WordCountPlugin {"));
    assert!(lib.contains("\"word-count\",\n"));
    assert!(!lib.contains("__name__"));
    assert!(!lib.contains("Scaffold"));
}

#[test]
fn check_reports_extra_crate_collisions_before_building() {
    for name in ["rig-plugins", "rig_plugins"] {
        let home = home_with(
            name,
            &format!(
                r#"[[plugins.extra]]
plugin = "rig_plugins::Mine"
crate = "{name}"
version = "1"
"#
            ),
        );
        let refusal = run(&home, &["check"]).err().map(|err| err.to_string());
        assert!(
            refusal
                .as_deref()
                .is_some_and(|message| message.contains("Rename") && message.contains(name)),
            "{refusal:?}"
        );
    }
}

#[test]
fn names_are_lowercase_crate_names_not_the_agents_own() {
    let registry = &RigSource::Registry;
    assert!(validate_name("agent-viz", registry).is_ok());
    assert!(validate_name("Viz", registry).is_err());
    assert!(validate_name("1viz", registry).is_err());
    assert!(validate_name("viz/../x", registry).is_err());
    assert!(validate_name("rig-harness", registry).is_err());
    assert!(validate_name(PACKAGE, registry).is_err());
    assert!(validate_name("bevy_ui", registry).is_err());
    // A plugin crate of the checkout this launcher is built in.
    let checkout =
        RigSource::Local(std::path::absolute(super::super::project::CHECKOUT).unwrap_or_default());
    for source in [registry, &checkout] {
        for name in [
            "rig-tui",
            "rig_tui",
            "rig-plugins",
            "rig_plugins",
            "rig_harness",
        ] {
            assert!(validate_name(name, source).is_err(), "{name}");
        }
    }
}

#[test]
fn the_scaffold_depends_on_the_rig_version_and_patches_a_checkout() {
    let checkout = std::path::absolute(super::super::project::CHECKOUT).unwrap_or_default();
    let local = manifest("viz", "0.44.0", &RigSource::Local(checkout));
    assert!(local.contains("rig-harness = \"0.44.0\"\n"));
    let lib = lib_rs("viz", "VizPlugin");
    assert!(lib.contains("#[derive(Component, Reflect, Default)]\n#[reflect(Component, Saved)]"));
    for krate in ["bevy_ecs", "bevy_reflect"] {
        assert!(local.contains(&format!(
            "\n{krate} = {{ version = \"0.20\", default-features = false }}\n"
        )));
    }
    assert!(!local.contains("exactly"));
    let patched: Vec<&str> = local
        .split("[patch.crates-io]\n")
        .nth(1)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.strip_suffix(" }")?.split_once(" = { path = "))
        .map(|(name, _)| name)
        .collect();
    assert_eq!(patched, CORE_CRATES);
    let registry = manifest("viz", "0.44.0", &RigSource::Registry);
    assert!(!registry.contains("[patch"));
    let parsed = registry.parse::<config::toml_edit::DocumentMut>().ok();
    let name = parsed
        .as_ref()
        .and_then(|manifest| manifest.get("package")?.get("name")?.as_str());
    assert_eq!(name, Some("viz"));
}

/// A plugin crate whose `Cargo.toml` is missing, unreadable or not TOML is
/// refused with why: the operating system's error, or the TOML error.
#[test]
fn a_plugin_whose_manifest_cannot_be_read_is_refused_with_why() {
    let directory = TempDir::new("rig-plugin", "manifest");
    let manifest = directory.join("Cargo.toml");
    let extra = Extra {
        plugin: "my_thing::MyThingPlugin".to_owned(),
        krate: "my-thing".to_owned(),
        source: config::Source::Path(directory.path().to_path_buf()),
    };
    let malformed = "[package\nname = \"my-thing\"\n";
    let toml_error =
        (malformed.parse::<config::toml_edit::DocumentMut>().err()).map(|error| error.to_string());
    for case in ["missing", "unreadable", "malformed"] {
        fs::remove_dir_all(&directory).ok();
        fs::create_dir_all(&directory).ok();
        if case != "missing" {
            fs::write(&manifest, malformed).ok();
        }
        #[cfg(unix)]
        if case == "unreadable" {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&manifest, std::fs::Permissions::from_mode(0o000)).ok();
        }
        // The operating system's own words, unless the file reads (as root).
        let why = match fs::read_to_string(&manifest) {
            Err(error) => Some(error.to_string()),
            Ok(_) => toml_error.clone(),
        };
        let refusal = check_plugin(&extra, &RigSource::Registry).unwrap_or_default();
        assert!(
            why.is_some_and(|why| refusal.contains(&why))
                && refusal.contains(&manifest.display().to_string()),
            "{case}: {refusal}"
        );
    }
}

#[test]
fn the_list_is_a_tree_of_crates_areas_and_plugins_rigs_before_the_users() {
    let home = TempHome::created("rig-plugin", "list");
    let without = need_ok!(listing(&home));
    need_ok!(run(&home, &["new", "hello"]));
    need_ok!(run(&home, &["disable", "rig-basics/sessions"]));
    let with = need_ok!(listing(&home));
    assert!(
        without.ends_with(&format!(
            "\nyour plugins (extras): none; `rig plugin new <name>` makes one, \
             `rig plugin add` adds another crate's.\n\n{TURNS_ON}; {SHOWS_RUNNING}\n"
        )),
        "{without}"
    );
    let lines: Vec<&str> = with.lines().collect();
    let at = |what: &str| lines.iter().position(|line| line.contains(what));
    let line = |at: Option<usize>| at.and_then(|at| lines.get(at)).copied().unwrap_or("");
    let (rigs, yours) = (at("rig's plugins:"), at("your plugins (extras):"));
    let basics = lines.iter().position(|line| *line == "rig-basics");
    let sessions = at("rig-basics/sessions");
    let (skills, own, hello) = (
        at(SKILLS),
        at("rig_basics::sessions::SessionsPlugin"),
        at("hello::HelloPlugin"),
    );
    let tui = lines.iter().position(|line| *line == "rig-tui");
    let order = [rigs, basics, skills, sessions, own, tui, yours, hello];
    assert!(
        order.iter().all(Option::is_some) && order.is_sorted(),
        "{order:?}\n{with}"
    );
    let skills = line(skills);
    assert!(
        skills.starts_with("  on ") && skills.ends_with("(default on)"),
        "{skills}"
    );
    assert!(line(sessions).starts_with("  rig-basics/sessions") && line(sessions).contains("off"));
    let own = line(own);
    assert!(
        own.starts_with("    off ") && own.contains("off with its branch rig-basics/sessions"),
        "{own}"
    );
    let hello = line(hello);
    let path = home.plugins().join("hello");
    assert!(
        hello.starts_with("  on ") && hello.ends_with(&format!("path {}", path.display())),
        "{hello}"
    );
}

/// A plugin crate `name` with the library `library`, in `directory`.
fn plugin_crate(directory: &Path, name: &str) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(directory.join("src"))?;
    fs::write(
        directory.join("Cargo.toml"),
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
    )?;
    fs::write(directory.join("src/lib.rs"), "")?;
    Ok(())
}

/// `path` relative to the working directory, which a relative `--path` is
/// read against; absolute where paths have a prefix.
fn relative_to_cwd(path: &Path) -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    match path.strip_prefix("/") {
        Ok(rest) if cfg!(unix) => {
            // Built from components: a `..` literal here would read to the
            // verification planner as a path this crate's tests read.
            let mut relative = std::path::PathBuf::new();
            for _ in 1..cwd.components().count() {
                relative.push(std::path::Component::ParentDir);
            }
            relative.join(rest).display().to_string()
        }
        _ => path.display().to_string(),
    }
}

/// `rig plugin add` with each source writes the table the settings read
/// back as that source, keeps the file's comments, and `rig plugin list`
/// says where the plugin comes from.
#[test]
fn add_writes_the_table_of_each_source_and_keeps_the_comments() {
    let home = old_home("add");
    let save = home.root().join("save");
    let git = |branch: Option<&str>, rev: Option<&str>| Source::Git {
        url: "file:///srv/save.git".to_owned(),
        branch: branch.map(str::to_owned),
        rev: rev.map(str::to_owned),
    };
    need_ok!(plugin_crate(&save, "reactor-save"));
    // `add` writes the directory's resolved path, symlinks followed.
    let resolved = fs::canonicalize(&save).unwrap_or_else(|_| save.clone());
    let relative = relative_to_cwd(&save);
    let cases: [(&[&str], &str, Source); 5] = [
        (
            &["--path", &relative],
            "reactor-save",
            Source::Path(resolved),
        ),
        (
            &["--git", "file:///srv/save.git"],
            "reactor_save",
            git(None, None),
        ),
        (
            &["--git", "file:///srv/save.git", "--branch", "next"],
            "reactor_save",
            git(Some("next"), None),
        ),
        (
            &[
                "--rev",
                "abc",
                "--git",
                "file:///srv/save.git",
                "--crate",
                "reactor-save",
            ],
            "reactor-save",
            git(None, Some("abc")),
        ),
        (
            &["--version", "0.2"],
            "reactor_save",
            Source::Version("0.2".to_owned()),
        ),
    ];
    for (flags, krate, source) in cases {
        need_ok!(fs::write(home.settings(), COMMENTED));
        need_ok!(run(&home, &[&["add", SAVE], flags].concat()));
        let text = need_ok!(read_settings(&home));
        let chosen = need_ok!(config::chosen(&home));
        let list = need_ok!(listing(&home));
        let expected = Extra {
            plugin: SAVE.to_owned(),
            krate: krate.to_owned(),
            source: source.clone(),
        };
        assert!(text.starts_with(COMMENTED), "{flags:?}: {text}");
        assert!(
            text.contains(&format!("# Added by `rig plugin add {SAVE}`.")),
            "{flags:?}: {text}"
        );
        assert_eq!(chosen.extra, [expected], "{flags:?}");
        assert!(chosen.on.iter().any(|on| on == SAVE), "{flags:?}");
        let line = list.lines().find(|line| line.contains(SAVE)).unwrap_or("");
        assert!(
            line.trim_start().starts_with("on ") && line.ends_with(&source.to_string()),
            "{flags:?}: {line}"
        );
    }
}

/// `rig plugin remove` takes out exactly the table `rig plugin add` wrote:
/// a file that had `[plugins]` comes back byte for byte, and one that had
/// none keeps the empty `[plugins]` the add made.
#[test]
fn add_then_remove_leaves_the_file_as_it_was() {
    let home = TempHome::created("rig-plugin", "round-trip");
    let other = "[plugins] # mine\ndisable = [\"viz::VizPlugin\"] # not now\nenable = []\n\n\
                 # Charts, from crates.io.\n[[plugins.extra]]\ncrate = \"viz\"\n\
                 version = \"1\" # pinned\nplugin = \"viz::VizPlugin\"\n\n# The end.\n";
    let with_plugins = format!("{COMMENTED}{other}");
    for (original, expected) in [
        (with_plugins.as_str(), with_plugins.clone()),
        (COMMENTED, format!("{COMMENTED}[plugins]\n")),
    ] {
        need_ok!(fs::write(home.settings(), original));
        need_ok!(run(&home, &["add", SAVE, "--version", "0.2"]));
        need_ok!(run(&home, &["remove", SAVE]));
        assert_eq!(need_ok!(read_settings(&home)), expected);
    }
}

/// `remove` keeps every other table and comment, takes the type out of
/// `[plugins] enable` and `disable` too (a name nothing provides would
/// make the file refused), and leaves a crate `rig plugin new` made on
/// disk.
#[test]
fn remove_takes_out_one_table_and_its_name_and_keeps_the_crate() {
    let home = home_with("remove", COMMENTED);
    need_ok!(run(&home, &["new", "hello"]));
    need_ok!(run(&home, &["add", SAVE, "--version", "0.2"]));
    need_ok!(run(&home, &["disable", "hello::HelloPlugin"]));
    need_ok!(run(&home, &["remove", "hello::HelloPlugin"]));
    let text = need_ok!(read_settings(&home));
    let extra = need_ok!(config::chosen(&home)).extra;
    assert!(
        text.starts_with(COMMENTED) && !text.contains("hello"),
        "{text}"
    );
    assert!(
        text.contains(&format!("# Added by `rig plugin add {SAVE}`.")),
        "{text}"
    );
    assert_eq!(
        extra
            .iter()
            .map(|extra| extra.plugin.as_str())
            .collect::<Vec<_>>(),
        [SAVE]
    );
    assert!(home.plugins().join("hello/Cargo.toml").is_file());
}

/// Each refusal says why and leaves the file as it was.
#[test]
fn add_and_remove_refuse_out_loud_without_changing_the_file() {
    let home = home_with("refusals", &format!("{COMMENTED}[plugins]\n"));
    need_ok!(run(&home, &["add", SAVE, "--version", "0.2"]));
    let added = need_ok!(read_settings(&home));
    let cases: [(&[&str], &str); 14] = [
        (&["add", SAVE, "--version", "0.2"], "already"),
        (&["add", SAVE], "--path"),
        (&["add", SAVE, "--path", "a", "--version", "1"], "one of"),
        (&["add", SAVE, "--version", "1", "--version", "2"], "once"),
        (&["add", SAVE, "--rev", "abc", "--version", "1"], "--git"),
        (
            &["add", SAVE, "--git", "u", "--branch", "b", "--rev", "r"],
            "or",
        ),
        (
            &["add", "nowhere::NowherePlugin", "--path", "/nowhere/save"],
            "/nowhere/save",
        ),
        (&["add", SAVE, "--version", "1", "--force"], "--force"),
        (
            &["add", "rig_basics::skills::SkillsPlugin", "--version", "1"],
            "rig's own",
        ),
        (&["remove", "viz::VizPlugin"], "viz::VizPlugin"),
        (
            &["add", "x::XPlugin", "--version", "--crate", "x"],
            "--version needs a value",
        ),
        (&["add", "x::XPlugin", "--git", ""], "--git needs a value"),
        (
            &["add", "x::XPlugin", "--version", "--crate"],
            "--version needs a value, not `--crate`",
        ),
        (&["add", "my_save", "--version", "1"], "crate-qualified"),
    ];
    for (args, why) in cases {
        let refusal = run(&home, args).err().map(|err| err.to_string());
        assert!(
            refusal.as_deref().is_some_and(|text| text.contains(why)),
            "{args:?}: {refusal:?}"
        );
        assert_eq!(need_ok!(read_settings(&home)), added, "{args:?}");
    }
}

/// `remove` takes only the comment block touching the table's header with
/// it. Comments further up, past a blank line, stay: the end of the table
/// before, a commented-out table, or the file's own header comment.
#[test]
fn remove_keeps_the_comments_past_a_blank_line() {
    let home = TempHome::created("rig-plugin", "remove-comments");
    let kept = "[plugins]\ndisable = [\"rig_basics::welcome::WelcomePlugin\"]\n\
                # welcome is off because it clutters CI logs; keep it off.\n\n\
                # [[plugins.extra]]\n# crate = \"old\"\n# plugin = \"old::OldPlugin\"\n\n";
    let save = format!(
        "# Added by `rig plugin add {SAVE}`.\n[[plugins.extra]]\ncrate = \"reactor-save\"\n\
         plugin = \"{SAVE}\"\nversion = \"0.2\"\n"
    );
    let table = save.split_once('\n').map_or("", |(_, table)| table);
    let first = format!("# My settings.\n\n# The save plugin.\n{table}\n[tui]\n");
    for (original, expected) in [
        (format!("{kept}{save}"), kept),
        (first, "# My settings.\n\n[tui]\n"),
    ] {
        need_ok!(fs::write(home.settings(), &original));
        need_ok!(run(&home, &["remove", SAVE]));
        assert_eq!(need_ok!(read_settings(&home)), expected);
    }
}

/// An inline `plugins = { .. }` table cannot hold `[[plugins.extra]]`, so
/// `add` makes it a table, keeping its keys and comment, and the plugin is
/// in the file it wrote.
#[test]
fn add_to_an_inline_plugins_table_keeps_the_plugin() {
    let home = home_with(
        "inline",
        "# Mine.\nplugins = { disable = [\"rig_basics::welcome::WelcomePlugin\"] } # quiet\n",
    );
    need_ok!(run(&home, &["add", SAVE, "--version", "0.2"]));
    let text = need_ok!(read_settings(&home));
    let chosen = need_ok!(config::chosen(&home));
    assert!(
        text.starts_with("# Mine.\n") && text.contains("# quiet"),
        "{text}"
    );
    assert!(
        (chosen.extra.iter()).any(|extra| extra.plugin == SAVE)
            && !chosen
                .on
                .iter()
                .any(|on| on == "rig_basics::welcome::WelcomePlugin"),
        "{text}"
    );
}

/// A comment inside a multi-line inline `plugins = { .. }` has no place in
/// a `[plugins]` table that keeps it as written, so `add` refuses the file
/// with the fix and changes nothing.
#[test]
fn add_refuses_an_inline_plugins_table_with_comments_inside() {
    let home = TempHome::created("rig-plugin", "inline-comments");
    for original in [
        "plugins = {\n  # quiet in CI\n  disable = [\"rig_basics::welcome::WelcomePlugin\"],\n}\n",
        "plugins = {\n  disable = [\"rig_basics::welcome::WelcomePlugin\"],\n  # the end\n}\n",
    ] {
        need_ok!(fs::write(home.settings(), original));
        let refusal = run(&home, &["add", SAVE, "--version", "0.2"])
            .err()
            .map(|why| why.to_string());
        assert!(
            refusal
                .as_deref()
                .is_some_and(|why| why.contains("write it as a [plugins] table")),
            "{refusal:?}"
        );
        assert_eq!(need_ok!(read_settings(&home)), original);
    }
}

#[test]
fn a_branch_turns_off_in_one_line_and_an_unknown_one_is_taken_out() {
    let home = home_with("branch", COMMENTED);
    need_ok!(run(&home, &["disable", "rig-basics/sessions"]));
    let off = need_ok!(read_settings(&home));
    need_ok!(run(&home, &["enable", "rig-basics/sessions"]));
    let on = need_ok!(read_settings(&home));
    need_ok!(fs::write(
        home.settings(),
        "[plugins]\noff = [\"rig-basics/gone\"]\n"
    ));
    let refused = config::chosen(&home).err().map(|why| why.to_string());
    need_ok!(run(&home, &["disable", "rig-basics/gone"]));
    let fixed = need_ok!(config::chosen(&home));
    assert!(
        off.ends_with("[plugins]\noff = [\"rig-basics/sessions\"]\n") && off.starts_with(COMMENTED),
        "{off}"
    );
    assert!(
        on.starts_with(COMMENTED) && !on.contains("sessions"),
        "{on}"
    );
    assert!(
        refused.is_some_and(|why| why.contains("rig plugin disable rig-basics/gone")),
        "the refusal names its fix"
    );
    assert!(fixed.off.is_empty());
}

/// Removing a crate's last plugin takes the crate's branches out of
/// `[plugins] off` too, which would name nothing; a branch still holding a
/// plugin stays.
#[test]
fn removing_a_crates_last_plugin_takes_its_branches_out_of_off() {
    let home = home_with("remove-off", COMMENTED);
    let other = "reactor_save::store::StorePlugin";
    for plugin in [SAVE, other] {
        need_ok!(run(
            &home,
            &["add", plugin, "--version", "0.2", "--crate", "reactor-save"],
        ));
    }
    need_ok!(run(&home, &["disable", "reactor-save"]));
    need_ok!(run(&home, &["disable", "reactor-save/store"]));
    need_ok!(run(&home, &["remove", other]));
    assert_eq!(need_ok!(config::chosen(&home)).off, ["reactor-save"]);
    need_ok!(run(&home, &["remove", SAVE]));
    assert!(need_ok!(config::chosen(&home)).off.is_empty());
}

/// A branch in `enable` or `disable`, or a plugin in `off`, refuses the
/// start, and the command the refusal names takes it out of that list and
/// changes nothing else.
#[test]
fn a_name_in_the_wrong_list_is_taken_out_by_the_fix_its_refusal_names() {
    let home = TempHome::created("rig-plugin", "wrong-list");
    for (case, name) in [
        (
            "[plugins]\ndisable = [\"rig-basics/sessions\"]\n".to_owned(),
            "rig-basics/sessions",
        ),
        (
            "[plugins]\nenable = [\"rig-basics\"]\n".to_owned(),
            "rig-basics",
        ),
        (format!("[plugins]\noff = [\"{SKILLS}\"]\n"), SKILLS),
    ] {
        need_ok!(fs::write(home.settings(), &case));
        let refused = config::chosen(&home).err().map(|why| why.to_string());
        let fix = format!("rig plugin disable {name}");
        assert!(
            refused.as_deref().is_some_and(|why| why.contains(&fix)),
            "{name}: {refused:?}"
        );
        need_ok!(run(&home, &["disable", name]));
        need_ok!(config::chosen(&home));
        // The fix only takes the name out: nothing else is turned off.
        assert!(!need_ok!(read_settings(&home)).contains(name), "{name}");
    }
}

#[test]
fn disable_repairs_only_the_named_error_while_another_prevents_loading() {
    let other = "[plugins]\nenable = [\"gone::Plugin\"] # keep\n";
    let home = home_with("several-errors", &format!("{other}off = [\"{SKILLS}\"]\n"));
    need_ok!(run(&home, &["disable", SKILLS]));
    assert_eq!(need_ok!(read_settings(&home)), other);
    need_ok!(run(&home, &["disable", "gone::Plugin"]));
    assert!(
        need_ok!(config::chosen(&home))
            .on
            .iter()
            .any(|name| name == SKILLS)
    );
}

/// The list is of what the settings choose, and says where to see what
/// actually runs, naming `/plugins` only when it will run.
#[test]
fn the_list_says_plugins_can_turn_on_others_and_where_to_see_what_runs() {
    let home = TempHome::created("rig-plugin", "list-runs");
    for (settings, named) in [
        ("", true),
        (
            "disable = [\"rig_basics::reload::plugins::PluginsPlugin\"]\n",
            false,
        ),
        ("off = [\"rig-basics/reload\"]\n", false),
    ] {
        need_ok!(fs::write(home.settings(), format!("[plugins]\n{settings}")));
        let listed = need_ok!(listing(&home));
        let last = listed.lines().last().unwrap_or_default();
        assert!(last.contains("turn on others"), "{listed}");
        assert_eq!(last.contains("/plugins"), named, "{listed}");
    }
}

/// Every branch in `[plugins] off` shows in the list, also an area of one
/// plugin whose own choice is off.
#[test]
fn the_list_shows_every_branch_in_off() {
    let home = home_with(
        "list-off",
        "[plugins]\noff = [\"rig-basics/budget\", \"rig-basics/welcome\"]\n\
         disable = [\"rig_basics::welcome::WelcomePlugin\"]\n",
    );
    let listed = need_ok!(listing(&home));
    for branch in ["rig-basics/budget", "rig-basics/welcome"] {
        assert!(
            listed
                .lines()
                .any(|line| line.trim_start().starts_with(branch) && line.contains("off")),
            "{branch}\n{listed}"
        );
    }
}

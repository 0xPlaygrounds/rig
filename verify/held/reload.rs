#[cfg(target_os = "linux")]
#[test]
fn a_reloaded_launcher_keeps_the_session_lock_in_the_second_agent() {
    let home = builds("holds-reload", "", "");
    need_ok!(fs::remove_file(home.staged()));
    let probe = r#"flock -n "$RIG_HOME/sessions/$RIG_SESSION/launcher.lock" -c 'echo claimed' || echo busy"#;
    let probe = sh(&format!("({probe}) >> \"$RIG_HOME/claims\""));
    let script = fake_agent::script(&[
        &[
            sh(SAVE),
            Step::Ready,
            probe.clone(),
            Step::End(AgentEnd::Reload),
        ],
        &[Step::Ready, probe, Step::End(AgentEnd::Quit)],
    ]);
    need_ok!(fs::write(home.good(), script));
    need_ok!(run_claimed(&home, Start::New, Invocation::default(), false));
    assert_eq!(read_home(&home, "claims"), "busy\nbusy\n", "WITNESS hB6");
}

#[cfg(unix)]
#[test]
fn a_relative_edit_on_resume_goes_to_the_saved_project() {
    let home = builds("resume-cwd", "", "");
    let run = need_ok!(locks::hold_run(&home));
    let saved = home.root().join("saved");
    let here = home.root().join("here");
    need_ok!(fs::create_dir_all(&saved));
    need_ok!(fs::create_dir_all(&here));
    let (id, _) = need_ok!(saved_in(&home, &saved));
    need_ok!(fs::remove_file(home.staged()));
    let script = fake_agent::script(&[&[Step::Ready, sh("echo edit > relative")]]);
    need_ok!(fs::write(home.good(), script));
    need_ok!(run_agent_with(
        &home,
        need_ok!(no_launcher(&home)),
        run.dir(),
        Start::Resume(id),
        Some(&here),
        Invocation::default(),
        false,
    ));
    assert_eq!(
        (
            saved.join("relative").exists(),
            here.join("relative").exists()
        ),
        (true, false),
        "WITNESS hB5"
    );
}

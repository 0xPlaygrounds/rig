#[test]
fn numeric_name_does_not_shadow_a_saved_id() {
    let home = TempHome::new("rig-name", "shadow");
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    let (_, other) = need_ok!(home.new_session());
    need_ok!(other.mark_saved());
    need_ok!(other.set_name(Some(id.as_str())));
    assert_eq!(need_ok!(home.find(id.as_str())), id, "WITNESS j01");
}

#[test]
fn case_is_part_of_a_saved_name() {
    let home = TempHome::new("rig-name", "case");
    let (_, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(session.set_name(Some("Work")));
    assert!(home.find("work").is_err(), "WITNESS kB1");
}

#[test]
fn multiword_names_are_not_prefixes() {
    let home = TempHome::new("rig-name", "multiword");
    let (_, other) = need_ok!(home.new_session());
    need_ok!(other.mark_saved());
    need_ok!(other.set_name(Some("Work")));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(session.set_name(Some("Work test")));
    assert_eq!(need_ok!(home.find("Work test")), id, "WITNESS kB2");
}

#[cfg(unix)]
#[test]
fn switch_owns_the_destination_until_drop() {
    let home = builds("switch-lock", "", "");
    let left = need_ok!(home.saved_session());
    let right = need_ok!(home.saved_session());
    let (current, _) = need_ok!(claim(&home, Start::Resume(left), None));
    let (next, _) = need_ok!(switch(&home, current, Start::Resume(right.clone())));
    assert_eq!(next.id, right);
    let session = home.session(&right);
    assert!(need_ok!(session.hold_existing()).is_none(), "WITNESS kB3");
    drop(next);
    assert!(need_ok!(session.hold_existing()).is_some());
}

#[cfg(unix)]
#[test]
fn switch_changes_the_relative_edit_target() {
    let home = builds("switch-cwd", "", "");
    let from = home.root().join("from");
    let to = home.root().join("to");
    need_ok!(fs::create_dir_all(&from));
    need_ok!(fs::create_dir_all(&to));
    let (left, _) = need_ok!(saved_in(&home, &from));
    let (right, _) = need_ok!(saved_in(&home, &to));
    let agent = fake_agent::script(&[
        &[Step::Ready, Step::End(AgentEnd::Switch(Some(right)))],
        &[Step::Ready, sh("echo edited > relative")],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    need_ok!(run_claimed(
        &home,
        Start::Resume(left),
        Invocation::default(),
        false,
    ));
    assert_eq!(
        (from.join("relative").exists(), to.join("relative").exists()),
        (false, true),
        "WITNESS kB4"
    );
}

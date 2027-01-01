#[cfg(unix)]
#[test]
fn an_unattended_restart_does_not_become_an_interactive_secret_prompt() {
    let home = builds("replace-unattended", "", "");
    let run = need_ok!(locks::hold_run(&home));
    let id = need_ok!(home.saved_session());
    let launcher = need_ok!(make_launcher(&home));
    need_ok!(fs::remove_file(home.staged()));
    let script = fake_agent::script(&[&[
        Step::Ready,
        sh(REPLACE_LAUNCHER),
        Step::End(AgentEnd::Reload),
    ]]);
    need_ok!(fs::write(home.good(), script));
    let mut launch = need_ok!(at(&home, &launcher));
    launch.terminal = true;
    launch.args = vec![crate::node::UNATTENDED.into()];
    let (claimed, _) = need_ok!(claim(&home, Start::Resume(id), Some(home.root())));
    let running = need_ok!(select_no_launcher(&home, &claimed.id, run.dir()));
    let ended = need_ok!(run_agent(
        launch,
        run.dir(),
        Invocation::default(),
        false,
        claimed,
        running,
    ));
    let mut next = need!(ended.reexec);
    Seat {
        terminal: true,
        display: false,
        keeps_terminal: true,
    }
    .keep_preference(&mut next.args);
    let command = next.reexec();
    let args: Vec<_> = command.get_args().collect();
    assert!(
        args.first()
            .is_some_and(|arg| *arg == crate::node::UNATTENDED),
        "UNATTENDED LOST: {args:?}"
    );
}


fn probe(case: Case) {
    let lines = play(&case).lines();
    let told = |line: &&String| !["Pass", "Frame { epoch: 1 }", "Frame { epoch: 2 }"].contains(&line.as_str());
    eprintln!("{}", lines.iter().filter(told).cloned().collect::<Vec<_>>().join("\n"));
    hold([("probe".to_owned(), case)], false);
}

#[test]
fn probe_a_exit_two_steers() {
    let act = |at, skip| Act { at, on: On::Message, skip, does: Deed::Hold(40) };
    let say = Step::Say(Mode::Steer);
    probe(Case {
        plugins: vec![vec![act(At::After, 1), act(At::Early, 0)]],
        steps: vec![say, say, Step::Exit, say],
        ..Case::default()
    });
}
#[test]
fn probe_b_exit_one_steer() {
    let act = |at, skip, frames| Act { at, on: On::Message, skip, does: Deed::Hold(frames) };
    let say = Step::Say(Mode::Steer);
    probe(Case {
        plugins: vec![vec![act(At::Gate, 0, 3)], vec![act(At::Prepare, 1, 40)]],
        steps: vec![say, Step::Exit, Step::Say(Mode::AfterCalls)],
        ..Case::default()
    });
}
#[test]
fn probe_c_crash() {
    let act = |at| Act { at, on: On::Message, skip: 2, does: Deed::Hold(40) };
    let say = Step::Say(Mode::Steer);
    probe(Case {
        plugins: vec![vec![act(At::Prepare)], vec![act(At::Early)]],
        steps: vec![say, Step::Pass(2), say, Step::Say(Mode::Inform), Step::Pass(2), Step::Crash, say],
        ..Case::default()
    });
}

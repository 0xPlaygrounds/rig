
fn probe(case: Case) {
    let lines = play(&case).lines();
    let told = |line: &&String| *line != "Pass" && !line.starts_with("Frame {");
    eprintln!("{}", lines.iter().filter(told).cloned().collect::<Vec<_>>().join("\n"));
    hold([("probe".to_owned(), case)], false);
}

/// Seed 4078720 or so: a report held and answered by a plugin, then an exit.
#[test]
fn probe_a_answered() {
    let act = |does| Act { at: At::Early, on: On::Message, skip: 1, does };
    let say = Step::Say(Mode::Steer);
    probe(Case {
        replies: vec![Reply::Call(vec![Tool::Edit])],
        plugins: vec![vec![], vec![act(Deed::Hold(1))], vec![act(Deed::Answer)]],
        steps: vec![say, Step::Pass(2), Step::Stream(3, 12), say, Step::Pass(1), say, Step::Finish(0, false), Step::Pass(1), Step::Exit],
        ..Case::default()
    });
}
/// The other: a failing plugin and a hold in Review, then an exit.
#[test]
fn probe_b_broken() {
    let broke = Act { at: At::Prepare, on: On::Message, skip: 3, does: Deed::Break };
    let held = Act { at: At::Review, on: On::Message, skip: 2, does: Deed::Hold(40) };
    let say = Step::Say(Mode::Steer);
    probe(Case {
        replies: vec![Reply::Call(vec![Tool::Edit])],
        plugins: vec![vec![], vec![broke], vec![held]],
        steps: vec![say, Step::Pass(1), Step::Stream(1, 8), say, Step::Say(Mode::Queue), Step::Pass(1), Step::Finish(2, true), Step::Exit],
        ..Case::default()
    });
}

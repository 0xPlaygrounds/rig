
/// Seed 9114986 of step 2: a turn's end is held, the app crashes, the turn
/// is carried on and fails, and the app exits.
fn probe(hold: bool, ends: &[Step]) {
    let held = Act { at: At::React, on: On::End, skip: 0, does: Deed::Hold(40) };
    let fails = Act { at: At::Prepare, on: On::Model, skip: 1, does: Deed::Fail };
    let begin = [Step::Say(Mode::Steer), Step::Pass(1)];
    let case = Case {
        plugins: vec![if hold { vec![held] } else { vec![] }, vec![], vec![fails]],
        steps: [begin.as_slice(), ends].concat(),
        carries: true,
        ..Case::default()
    };
    let lines = play(&case).lines();
    let told = |line: &&String| *line != "Pass" && !line.starts_with("Frame {");
    eprintln!("{}", lines.iter().filter(told).cloned().collect::<Vec<_>>().join("\n"));
    hold_laws(case);
}
fn hold_laws(case: Case) {
    hold([("probe".to_owned(), case)], false);
}
#[test]
fn probe_a_as_drawn() {
    probe(true, &[Step::Crash, Step::Exit]);
}
#[test]
fn probe_b_no_hold() {
    probe(false, &[Step::Crash, Step::Exit]);
}
#[test]
fn probe_c_no_exit() {
    probe(true, &[Step::Crash]);
}

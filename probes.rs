
/// The case of seed 365048 with other ends and another place for the edit.
fn probe(skip: u8, ends: &[Step]) {
    let say = Step::Say(Mode::Steer);
    let begin = [say, Step::Pass(3), say, Step::Pass(2)];
    let edit = Act { at: At::Prepare, on: On::Message, skip, does: Deed::Edit };
    let case = Case {
        plugins: vec![vec![edit]],
        steps: [begin.as_slice(), ends].concat(),
        carries: true,
        ..Case::default()
    };
    eprintln!("{}", play(&case).lines().join("\n"));
    hold([("probe".to_owned(), case)], false);
}

#[test]
fn probe_a_two_crashes_edit_between() {
    probe(2, &[Step::Crash, Step::Crash]);
}
#[test]
fn probe_b_one_crash_edit_after() {
    probe(2, &[Step::Crash]);
}
#[test]
fn probe_c_two_crashes_edit_after_both() {
    probe(3, &[Step::Crash, Step::Crash]);
}
#[test]
fn probe_d_crash_then_exit() {
    probe(2, &[Step::Crash, Step::Exit]);
}
#[test]
fn probe_e_two_exits() {
    probe(2, &[Step::Exit, Step::Exit]);
}
#[test]
fn probe_f_two_crashes_edit_before_both() {
    probe(1, &[Step::Crash, Step::Crash]);
}

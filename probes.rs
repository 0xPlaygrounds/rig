
/// The case of seed 7456, with and without the crash and the twins.
fn probe(reply: fn(Vec<Tool>) -> Reply, crash: bool) {
    let act = |does| Act { at: At::Review, on: On::Tool, skip: 0, does };
    let say = Step::Say(Mode::Steer);
    let begin = [say, Step::Pass(2), Step::Stream(2, 10), Step::Stream(0, 8), Step::Pass(1)];
    let ends: &[Step] = if crash { &[Step::Crash, say] } else { &[say] };
    let case = Case {
        replies: vec![reply(vec![Tool::Missing, Tool::Look, Tool::Ask])],
        plugins: vec![vec![act(Deed::Hold(3)), act(Deed::Edit)], vec![], vec![]],
        steps: [begin.as_slice(), ends].concat(),
        carries: false,
    };
    eprintln!("{}", play(&case).lines().join("\n"));
    hold([("probe".to_owned(), case)], false);
}

#[test]
fn probe_a_twins_crash() {
    probe(Reply::Twins, true);
}
#[test]
fn probe_b_twins_no_crash() {
    probe(Reply::Twins, false);
}
#[test]
fn probe_c_own_ids_crash() {
    probe(Reply::Call, true);
}

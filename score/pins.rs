// Post-design replay of the two removed cases, including timeline evidence.
use crate::case::{Act, At, Case, Deed, Mode, On, Reply, Step, Tool};
use crate::driver::play;
use crate::timeline::{Fact, Kind};

#[test]
fn removed_timelines() {
    let act = |at, on, skip, does| Act { at, on, skip, does };
    let say = Step::Say(Mode::Steer);
    let cases = [
        // A plugin answers the report of a background call, and another holds
        // it as the app exits, so it never settles.
        Case {
            replies: vec![Reply::Call(vec![Tool::Edit])],
            plugins: vec![
                vec![act(At::Early, On::Message, 1, Deed::Hold(1))],
                vec![act(At::Early, On::Message, 1, Deed::Answer)],
            ],
            steps: vec![
                say,
                Step::Pass(2),
                Step::Stream(3, 12),
                say,
                Step::Pass(1),
                say,
                Step::Finish(0, false),
                Step::Pass(1),
                Step::Exit,
            ],
            ..Case::default()
        },
        // The same for a report refused because Prepare failed.
        Case {
            replies: vec![Reply::Call(vec![Tool::Edit])],
            plugins: vec![
                vec![act(At::Prepare, On::Message, 3, Deed::Break)],
                vec![act(At::Review, On::Message, 2, Deed::Hold(40))],
            ],
            steps: vec![
                say,
                Step::Pass(1),
                Step::Stream(1, 8),
                say,
                Step::Say(Mode::Queue),
                Step::Pass(1),
                Step::Finish(2, true),
                Step::Exit,
            ],
            ..Case::default()
        },
    ];
    for (n, case) in cases.iter().enumerate() {
        let timeline = play(case);
        for (index, fact) in timeline.facts.iter().enumerate() {
            let Fact::Spawned {
                id,
                kind: Kind::Message,
                text,
                ..
            } = fact
            else {
                continue;
            };
            if !text.contains("Background call") {
                continue;
            }
            let facts: Vec<_> = timeline
                .facts
                .iter()
                .skip(index)
                .filter(|item| match item {
                    Fact::Gone { .. } | Fact::Broke(_) => true,
                    Fact::Admitted { id: i, .. }
                    | Fact::Decided { id: i, .. }
                    | Fact::Settled { id: i, .. }
                    | Fact::Held { id: i, .. }
                    | Fact::Started { id: i, .. } => i == id,
                    _ => false,
                })
                .collect();
            eprintln!("PIN {} {:?} {:?}", n + 1, id, facts);
        }
    }
}

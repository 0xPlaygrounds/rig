//! Cases drawn from seeds. A pull request runs a fixed number of them;
//! `RIG_LAWS_SEEDS=100000` runs more, and `RIG_LAWS_FROM` begins further on.

use crate::case::{Act, At, Case, Deed, Mode, On, Reply, Step, Stop, Tool};
use crate::driver::play;
use crate::report::hold;

const SEEDS: u64 = 100;
/// From how many seeds of a part on every law and every deed must have come
/// up, as in each part on a pull request. In 200,000 seeds the rarest, the
/// deed `Again`, came up 25.6 times in this many, and 18 in the worst part.
const ALL: u64 = 1250;

/// The draws of `seed`: each call gives a number below its argument.
fn draws(seed: u64) -> impl FnMut(u8) -> u8 {
    let mut state = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    move |below| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        u8::try_from((state >> 16) % u64::from(below.max(1))).unwrap_or_default()
    }
}

pub(crate) fn case(seed: u64) -> Case {
    let mut draws = draws(seed);
    let draw: &mut dyn FnMut(u8) -> u8 = &mut draws;
    let mut replies = Vec::new();
    for _ in 0..2 + draw(6) {
        replies.push(reply(draw));
    }
    let mut plugins = vec![Vec::new(); 1 + usize::from(draw(3))];
    let mut last: Option<Act> = None;
    for acts in &mut plugins {
        for _ in 0..1 + draw(3) {
            let mut next = act(draw);
            // Plugins get in each other's way on one target.
            if let Some(Act { on, skip, .. }) = last
                && draw(2) == 0
                && next.does.may(next.at, on)
            {
                (next.on, next.skip) = (on, skip);
            }
            last = Some(next);
            acts.push(next);
        }
    }
    let mut steps = vec![Step::Say(Mode::Steer), Step::Pass(1 + draw(3))];
    for _ in 0..3 + draw(16) {
        steps.push(step(draw));
        steps.push(Step::Pass(draw(3)));
    }
    Case {
        replies,
        plugins,
        steps,
        carries: draw(3) == 0,
    }
}

fn reply(draw: &mut dyn FnMut(u8) -> u8) -> Reply {
    match draw(24) {
        0..=2 => Reply::Say,
        20 => Reply::Later,
        21 => Reply::Never,
        22 | 23 => Reply::Whole,
        3 | 4 => Reply::Transient,
        5 => Reply::Fatal,
        6 => Reply::Overflow,
        7 => Reply::Cut,
        8 => Reply::Short,
        9 | 10 => Reply::Twins(tools(draw)),
        _ => Reply::Call(tools(draw)),
    }
}

fn tools(draw: &mut dyn FnMut(u8) -> u8) -> Vec<Tool> {
    let many = 1 + draw(4);
    (0..many)
        .map(|_| match draw(14) {
            0..=2 => Tool::Look,
            3..=5 => Tool::Edit,
            6 | 7 => Tool::Paint,
            8 | 9 => Tool::Run,
            10 | 11 => Tool::Ask,
            12 => Tool::Missing,
            _ => Tool::Wrong,
        })
        .collect()
}

/// One of `all`.
fn one<T: Copy>(all: &[T], draw: &mut dyn FnMut(u8) -> u8) -> Option<T> {
    let many = u8::try_from(all.len()).unwrap_or(u8::MAX);
    all.get(usize::from(draw(many))).copied()
}

fn act(draw: &mut dyn FnMut(u8) -> u8) -> Act {
    // Each deed is as likely, however few places it fits.
    let deed = one(Deed::ALL, draw);
    loop {
        let drawn = (one(&At::ALL, draw), one(&On::ALL, draw), deed);
        if let (Some(at), Some(on), Some(does)) = drawn
            && does.may(at, on)
        {
            let skip = draw(4);
            return Act { at, on, skip, does };
        }
    }
}

fn step(draw: &mut dyn FnMut(u8) -> u8) -> Step {
    match draw(40) {
        0..=3 => Step::Say(Mode::Steer),
        4 | 5 => Step::Say(Mode::Queue),
        6..=16 => one(Step::PERSON, draw).unwrap_or(Step::Stop),
        19 | 20 => Step::Reply(draw(4)),
        21..=30 => Step::Stream(draw(4), 1 + draw(12)),
        _ => Step::Finish(draw(4), draw(4) > 0),
    }
}

/// The number in the environment variable `name`, if it is set.
fn asked(name: &str, unset: u64) -> u64 {
    let asked = std::env::var(name).map(|asked| asked.parse::<u64>());
    assert!(
        !matches!(asked, Ok(Err(_))),
        "{name} is no number: {asked:?}"
    );
    asked.ok().and_then(Result::ok).unwrap_or(unset)
}

/// Every eighth seed from the `part`th on, for a test process of its own.
fn part(part: u64) {
    let from = asked("RIG_LAWS_FROM", 0);
    let many = asked("RIG_LAWS_SEEDS", SEEDS);
    assert!(many > 0, "RIG_LAWS_SEEDS asks for no case");
    let seeds = (from..from.saturating_add(many)).filter(|seed| seed % 8 == part);
    let cases = seeds.map(|seed| (format!("seed {seed}"), case(seed)));
    hold(cases, many / 8 >= ALL);
}

macro_rules! parts {
    ($($name:ident $part:literal),+) => {
        $(
            #[test]
            fn $name() {
                part($part);
            }
        )+
    };
}

parts!(every_law_holds_in_runs_nobody_thought_of_0 0, every_law_holds_in_runs_nobody_thought_of_1 1,
    every_law_holds_in_runs_nobody_thought_of_2 2, every_law_holds_in_runs_nobody_thought_of_3 3,
    every_law_holds_in_runs_nobody_thought_of_4 4, every_law_holds_in_runs_nobody_thought_of_5 5,
    every_law_holds_in_runs_nobody_thought_of_6 6, every_law_holds_in_runs_nobody_thought_of_7 7);

/// Cases that once broke a law, as a failure prints them.
fn pinned() -> Vec<Case> {
    let act = |at, on, skip, does| Act { at, on, skip, does };
    let say = Step::Say(Mode::Steer);
    // A call runs, or two do, and later the app crashes.
    let steps = |rest: &[Step]| {
        let begin = [say, Step::Pass(1), Step::Stream(0, 20), Step::Pass(1)];
        [begin.as_slice(), rest, &[Step::Pass(1), Step::Crash]].concat()
    };
    let ends = Step::Finish(0, true);
    // The report of a background call waits as the app crashes, and a read
    // and a write of the next reply are open. Both ran after the restart.
    let report = Case {
        replies: vec![
            Reply::Call(vec![Tool::Look]),
            Reply::Call(vec![Tool::Look, Tool::Edit]),
        ],
        steps: steps(&[say, Step::Pass(1), Step::Stream(0, 20), Step::Pass(1), ends]),
        ..Case::default()
    };
    vec![
        // The report of a background call is refused because Prepare failed,
        // and the app exits before it settles.
        Case {
            replies: vec![Reply::Call(vec![Tool::Edit])],
            plugins: vec![vec![act(At::Prepare, On::Message, 3, Deed::Break)]],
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
        // The app crashes while a reviewer holds the refusal it edited, so
        // the kernel refuses the call again, in its own words.
        Case {
            replies: vec![Reply::Call(vec![Tool::Missing, Tool::Look, Tool::Ask])],
            plugins: vec![vec![
                act(At::Review, On::Tool, 0, Deed::Hold(3)),
                act(At::Review, On::Tool, 0, Deed::Edit),
            ]],
            steps: vec![
                say,
                Step::Pass(2),
                Step::Stream(2, 10),
                Step::Stream(0, 8),
                Step::Pass(1),
                Step::Crash,
                say,
            ],
            ..Case::default()
        },
        // The same with a clean exit.
        Case {
            replies: vec![Reply::Call(vec![Tool::Missing, Tool::Look, Tool::Ask])],
            plugins: vec![vec![
                act(At::Review, On::Tool, 0, Deed::Hold(3)),
                act(At::Review, On::Tool, 0, Deed::Edit),
            ]],
            steps: vec![
                say,
                Step::Pass(2),
                Step::Stream(2, 10),
                Step::Stream(0, 8),
                Step::Pass(1),
                Step::Exit,
                say,
            ],
            ..Case::default()
        },
        report.clone(),
        // The same with a turn that carries on, which the report interrupted.
        Case {
            carries: true,
            ..report
        },
        // The same for the user's own message, which a held result keeps waiting.
        Case {
            replies: vec![Reply::Call(vec![Tool::Look, Tool::Edit])],
            plugins: vec![vec![act(At::Review, On::Tool, 0, Deed::Hold(9))]],
            steps: steps(&[ends, Step::Pass(1), say]),
            ..Case::default()
        },
        // A plugin edits a message a restart brought back, and the app
        // crashes again: the message came back without the edit.
        Case {
            plugins: vec![vec![act(At::Prepare, On::Message, 2, Deed::Edit)]],
            steps: vec![
                say,
                Step::Pass(3),
                say,
                Step::Pass(2),
                Step::Crash,
                Step::Crash,
            ],
            carries: true,
            ..Case::default()
        },
        // A call settles while its reply still runs, and the app crashes
        // twice: what the second run made of its result was not saved.
        Case {
            replies: vec![
                Reply::Later,
                Reply::Call(vec![Tool::Look, Tool::Ask, Tool::Wrong]),
            ],
            plugins: vec![
                vec![],
                vec![
                    act(At::React, On::Model, 0, Deed::Stop(Stop::Alone)),
                    act(At::React, On::Tool, 1, Deed::Edit),
                ],
                vec![],
            ],
            steps: vec![
                say,
                Step::Pass(2),
                Step::Stream(3, 7),
                say,
                Step::Pass(1),
                Step::Stream(2, 11),
                Step::Stream(2, 6),
                Step::Pass(1),
                Step::Crash,
                Step::Crash,
                say,
            ],
            carries: true,
        },
        // Review fails on the exit frame, and the exit settles a background
        // call that was just answered.
        Case {
            replies: vec![Reply::Call(vec![
                Tool::Ask,
                Tool::Wrong,
                Tool::Wrong,
                Tool::Ask,
            ])],
            plugins: vec![vec![], vec![act(At::Review, On::Tool, 3, Deed::Break)]],
            steps: vec![
                Step::Say(Mode::Queue),
                Step::Pass(2),
                say,
                Step::Stream(1, 8),
                Step::Stream(0, 9),
                Step::Pass(2),
                Step::Reply(1),
                Step::Pass(2),
                Step::Reply(0),
                Step::Exit,
            ],
            ..Case::default()
        },
    ]
}

#[test]
fn cases_that_once_broke_a_law_keep_every_law() {
    let cases = pinned().into_iter().enumerate();
    hold(
        cases.map(|(at, case)| (format!("pinned {at}"), case)),
        false,
    );
}

/// The laws that do not go by when a handler was called hold on real threads
/// too: in a process of its own, as the pools are the process's.
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the child is this binary, and ends by itself"
)]
fn every_law_holds_on_two_threads() {
    let test = "seeded::every_law_holds_in_runs_nobody_thought_of_0";
    let run = std::env::current_exe().and_then(|me| {
        std::process::Command::new(me)
            .args([test, "--exact", "--nocapture"])
            .env("RIG_LAWS_THREADS", "2")
            .env("RIG_LAWS_SEEDS", "96")
            .output()
    });
    let said = run.as_ref().map(|run| {
        let (out, err) = (&run.stdout, &run.stderr);
        String::from_utf8_lossy(&[out.as_slice(), err].concat()).into_owned()
    });
    let passed = run.as_ref().is_ok_and(|run| run.status.success());
    assert!(passed, "{said:?}");
}

#[test]
fn the_same_case_gives_the_same_timeline() {
    for seed in 0..10 {
        let case = case(seed);
        let (first, second) = (play(&case).lines(), play(&case).lines());
        let parts = first.iter().zip(&second).find(|(a, b)| a != b);
        assert_eq!(parts, None, "seed {seed}");
        assert_eq!(first.len(), second.len(), "seed {seed}");
    }
}

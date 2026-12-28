//! Holding every law against many cases, and telling what broke: the law,
//! the shortest case that still breaks it, as Rust, and the timeline.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

use crate::case::{Act, Case, Deed, Reply, Step, Tool};
use crate::driver::play;
use crate::laws::LAWS;
use crate::pools::threads;
use crate::timeline::Timeline;

/// The most runs spent on cutting one case down.
const CUTS: usize = 300;
/// How many laws are reported before the search ends.
const REPORTED: usize = 3;
/// How many of the timeline's last lines are shown.
const SHOWN: usize = 70;

/// The laws that go by when a handler was called. On threads a pool may call
/// one, and note it, after the frame that started it and what came next, so
/// these are judged without threads only.
const LATE: [&str; 3] = [
    "an effect runs once",
    "the first decision wins",
    "a failed call is sent again",
];

/// The run, what broke in it (a law's name, or a panic, and how), and how
/// often each law had something to say.
fn judge(
    case: &Case,
) -> (
    Option<Timeline>,
    Vec<(&'static str, String)>,
    BTreeMap<&'static str, usize>,
) {
    let Ok(run) = catch_unwind(AssertUnwindSafe(|| play(case))) else {
        let why = "the kernel, or the driver, panicked; the message is above".to_owned();
        return (None, vec![("no panic", why)], BTreeMap::new());
    };
    let (mut broken, mut exercised) = (Vec::new(), BTreeMap::new());
    for law in LAWS {
        if threads() > 0 && LATE.iter().any(|late| law.name.starts_with(late)) {
            continue;
        }
        match (law.judge)(&run) {
            Ok(times) => *exercised.entry(law.name).or_default() += times,
            Err(why) => broken.push((law.name, why)),
        }
    }
    (Some(run), broken, exercised)
}

/// Holds every law against each case, named by its generator, and fails with
/// a report of what broke. With `all`, a law no case exercised and a deed no
/// plugin did fail too.
pub(crate) fn hold(cases: impl IntoIterator<Item = (String, Case)>, all: bool) {
    let (mut report, mut index) = (String::new(), String::new());
    let mut found = BTreeSet::new();
    let mut exercised: BTreeMap<&str, usize> = BTreeMap::new();
    let mut done: BTreeMap<String, u32> = BTreeMap::new();
    let mut ran = 0;
    for (name, case) in cases {
        ran += 1;
        let (run, broken, times) = judge(&case);
        for (law, times) in times {
            *exercised.entry(law).or_default() += times;
        }
        for (deed, times) in run.iter().flat_map(|run| &run.done) {
            *done.entry(deed.clone()).or_default() += times;
        }
        for (law, why) in broken {
            if found.insert(law) {
                index.push_str(&tell(&mut report, &name, law, &why, case.clone()));
            }
        }
        if found.len() >= REPORTED {
            break;
        }
    }
    eprintln!(
        "ran: {ran}\nlaws exercised: \
         {exercised:?}\ndeeds done: {done:?}"
    );
    // A log cut to its end still names every break of this process.
    static BREAKS: Mutex<String> = Mutex::new(String::new());
    let mut breaks = BREAKS.lock().unwrap_or_else(PoisonError::into_inner);
    breaks.push_str(&index);
    let breaks = match breaks.is_empty() {
        true => String::new(),
        false => format!("IN SHORT, all of this process\n{breaks}"),
    };
    assert!(report.is_empty(), "\n{report}\n{breaks}");
    eprintln!("{breaks}");
    if all {
        let laws = LAWS.iter().map(|law| law.name.to_owned());
        let deeds = Deed::ALL.iter().map(|deed| format!("{deed:?}"));
        let came = |name: &String| {
            exercised.get(name.as_str()).is_some_and(|times| *times > 0) || done.contains_key(name)
        };
        let idle: Vec<_> = laws.chain(deeds).filter(|name| !came(name)).collect();
        assert!(idle.is_empty(), "never exercised: {idle:?}");
    }
}

/// Adds what broke to `report`, and returns it in two lines.
fn tell(report: &mut String, name: &str, law: &'static str, why: &str, case: Case) -> String {
    let mut left = CUTS;
    let least = shrink(case, |case| {
        left = left.saturating_sub(1);
        left > 0 && judge(case).1.iter().any(|(broken, _)| *broken == law)
    });
    let (run, broken, _) = judge(&least);
    let why = broken
        .into_iter()
        .find_map(|(it, why)| (it == law).then_some(why))
        .unwrap_or_else(|| why.to_owned());
    let promised = LAWS.iter().find(|it| it.name == law);
    let promised = promised.map_or("", |law| law.promised);
    let lines = run.map(|run| run.lines()).unwrap_or_default();
    let skipped = lines.len().saturating_sub(SHOWN);
    let lines: Vec<_> = lines.into_iter().skip(skipped).collect();
    let _ = writeln!(
        report,
        "{name} breaks the law \"{law}\"\n  promised: {promised}\n  {why}\n  shortest case:\n  \
         {}\n  timeline ({skipped} lines before):\n    {}\n",
        rust(&least),
        lines.join("\n    ")
    );
    format!("{name}, \"{law}\": {why}\n  {}\n", rust(&least))
}

/// `case` as Rust, to paste into the pinned cases.
fn rust(case: &Case) -> String {
    let tools = |tools: &[Tool]| {
        let tools = tools.iter().map(|tool| format!("Tool::{tool:?}"));
        tools.collect::<Vec<_>>().join(", ")
    };
    let replies = case.replies.iter().map(|reply| match reply {
        Reply::Call(calls) => format!("Reply::Call(vec![{}])", tools(calls)),
        Reply::Twins(calls) => format!("Reply::Twins(vec![{}])", tools(calls)),
        reply => format!("Reply::{reply:?}"),
    });
    let plugins = case.plugins.iter().map(|acts| {
        let acts = acts.iter().map(|act| {
            let does = match act.does {
                Deed::Stop(how) => format!("Stop(Stop::{how:?})"),
                Deed::Say(mode) => format!("Say(Mode::{mode:?})"),
                does => format!("{does:?}"),
            };
            let Act { at, on, skip, .. } = act;
            format!("Act {{ at: At::{at:?}, on: On::{on:?}, skip: {skip}, does: Deed::{does} }}")
        });
        format!("vec![{}]", acts.collect::<Vec<_>>().join(", "))
    });
    let steps = case.steps.iter().map(|step| match step {
        Step::Say(mode) => format!("Step::Say(Mode::{mode:?})"),
        step => format!("Step::{step:?}"),
    });
    format!(
        "Case {{ replies: vec![{}], plugins: vec![{}], steps: vec![{}], carries: {} }}",
        replies.collect::<Vec<_>>().join(", "),
        plugins.collect::<Vec<_>>().join(", "),
        steps.collect::<Vec<_>>().join(", "),
        case.carries
    )
}

/// The list without the runs of items it fails without.
fn cut<T: Clone>(mut list: Vec<T>, mut fails: impl FnMut(&[T]) -> bool) -> Vec<T> {
    let mut width = list.len();
    while width > 0 {
        let mut at = 0;
        while at < list.len() {
            let mut fewer = list.clone();
            fewer.drain(at..(at + width).min(list.len()));
            if fails(&fewer) {
                list = fewer;
            } else {
                at += width;
            }
        }
        width /= 2;
    }
    list
}

/// The shortest case that still fails: fewer steps, deeds and replies.
pub(crate) fn shrink(mut case: Case, mut fails: impl FnMut(&Case) -> bool) -> Case {
    let with = |case: &Case, steps: &[Step]| Case {
        steps: steps.to_vec(),
        ..case.clone()
    };
    case.steps = cut(case.steps.clone(), |steps| fails(&with(&case, steps)));
    for who in 0..case.plugins.len() {
        let acts = case.plugins.get(who).cloned().unwrap_or_default();
        let without = |acts: &[Act]| {
            let mut fewer = case.clone();
            if let Some(slot) = fewer.plugins.get_mut(who) {
                *slot = acts.to_vec();
            }
            fewer
        };
        let acts = cut(acts, |acts| fails(&without(acts)));
        case = without(&acts);
    }
    case.replies = cut(case.replies.clone(), |replies| {
        fails(&Case {
            replies: replies.to_vec(),
            ..case.clone()
        })
    });
    case
}

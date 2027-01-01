//! One history for every window, a busy agent, a removed machine and a power
//! cut: what passes, and the fault each scenario is there for.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Gate, Judgement, Pace, Scenario, Status, Step, Until, What, World, judge, play, stories,
};

fn run(story: &Scenario, fault: Option<Fault>) -> Judgement {
    let world = World::new(story, 12);
    let evidence = play(story, &world, &mut Sample::new(&world, fault), Pace::QUICK);
    judge(story, &world, &evidence)
}

/// The long chat, as many messages and fewer bytes.
fn short_bytes() -> Scenario {
    stories::long_chat_of(24, 300)
}

#[test]
fn each_scenario_passes_and_finds_its_fault() {
    for (story, fault, gate) in [
        (
            stories::typed_at_the_machine(),
            Fault::MissesLocalTurns,
            Gate::Exchanges,
        ),
        (
            stories::typed_at_the_machine(),
            Fault::ShufflesElsewhere,
            Gate::Exchanges,
        ),
        (stories::reported(), Fault::MissesReports, Gate::Exchanges),
        (stories::reported(), Fault::ReportsAsPerson, Gate::Exchanges),
        (stories::compacted(), Fault::LosesSummary, Gate::Exchanges),
        (stories::joined(), Fault::QueuesWhatJoins, Gate::Exchanges),
        (stories::joined(), Fault::WaitsForCalls, Gate::Exchanges),
        // Being woken later excuses no reply that is there twice.
        (stories::joined(), Fault::ShowsReplyTwice, Gate::Exchanges),
        (stories::waited(), Fault::JoinsWhatWaits, Gate::Exchanges),
        (stories::removed(), Fault::RevivesRemoved, Gate::Input),
        (stories::power_cut(), Fault::CallsItNotRun, Gate::Honest),
        (stories::stopped(), Fault::LosesStop, Gate::Exchanges),
        (stories::stopped(), Fault::ForgetsStop, Gate::Exchanges),
        (
            stories::stopped(),
            Fault::StopBecomesRestart,
            Gate::Exchanges,
        ),
        (stories::stopped(), Fault::NoStopElsewhere, Gate::Exchanges),
        (
            stories::waiting_at_two(),
            Fault::TrustsAnyReceipt,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::RepeatsRetries,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::StartsWhatWaited,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::DoublesWhatWaited,
            Gate::Exchanges,
        ),
        (
            stories::removed_after_restart(),
            Fault::ForgetsWhoAsked,
            Gate::Input,
        ),
        (short_bytes(), Fault::HidesOlder, Gate::Exchanges),
        (short_bytes(), Fault::LosesOlder, Gate::Exchanges),
        (short_bytes(), Fault::CutsLongText, Gate::Exchanges),
    ] {
        let right = run(&story, None);
        assert!(right.passed(), "{right:#?}");
        let wrong = run(&story, Some(fault));
        assert_eq!(wrong.status, Status::Broken, "{fault:?}: {wrong:#?}");
        assert!(wrong.broken().contains(&gate), "{fault:?}: {wrong:#?}");
    }
}

#[test]
fn a_story_without_questions_asks_and_answers_nothing() {
    let all = stories::without_questions();
    assert_eq!(
        all.first().map(|story| story.name.as_str()),
        Some("acceptance, no questions")
    );
    for story in all.iter().chain([&stories::seeded_without_questions(3)]) {
        let asks = story.steps.iter().any(|step| {
            matches!(
                step,
                Step::Wait(Until::Asked { .. }) | Step::Do(Action::Answer { .. })
            )
        });
        assert!(!asks, "{}", story.name);
        let calls = story
            .exchanges
            .values()
            .flat_map(|exchange| &exchange.calls);
        for call in calls {
            let granted = story.grants.iter().any(|grant| grant.tool == call.tool);
            assert!(granted, "{}: {}", story.name, call.tool);
        }
        let judged = run(story, None);
        assert!(judged.passed(), "{judged:#?}");
    }
}

#[test]
fn a_window_that_is_old_or_does_not_open_is_incomplete() {
    for (story, fault, what) in [
        (
            stories::restarted_unseen(),
            Fault::KeepsOldHistory,
            "is behind terminal",
        ),
        (short_bytes(), Fault::OpensNoLongChat, "is not live"),
        (
            short_bytes(),
            Fault::OpensOldestFirst,
            "window is live without",
        ),
    ] {
        let right = run(&story, None);
        assert!(right.passed(), "{right:#?}");
        let wrong = run(&story, Some(fault));
        assert_eq!(wrong.status, Status::Incomplete, "{fault:?}: {wrong:#?}");
        let mut findings = wrong.findings.iter();
        assert!(
            findings.any(|finding| finding.what.contains(what)),
            "{fault:?}: {wrong:#?}"
        );
    }
}

#[test]
fn a_chat_longer_than_one_reply_passes_at_its_full_length() {
    let judged = run(&stories::long_chat(), None);
    assert!(judged.passed(), "{:#?}", judged.findings);
}

/// A held call, a typed message, its answer, then the release: the model is
/// asked with the message while the call runs, and again once it ended.
#[test]
fn a_call_in_the_background_wakes_the_model_which_says_something_new() {
    let story = stories::joined();
    let world = World::new(&story, 13);
    let evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let judged = judge(&story, &world, &evidence);
    assert!(judged.passed(), "{judged:#?}");
    let order: Vec<&str> = evidence
        .0
        .iter()
        .filter_map(|fact| match &fact.what {
            What::Asked { .. } => Some("asked"),
            What::Applied { .. } => Some("applied"),
            _ => None,
        })
        .collect();
    assert_eq!(order, ["asked", "asked", "applied", "asked"]);
}

//! One history for every window, a busy agent, a removed machine and a power
//! cut: what passes, and the fault each scenario is there for.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Gate, Judgement, Pace, Scenario, Status, Step, Until, World, judge, play, stories,
};

fn run(story: &Scenario, fault: Option<Fault>) -> Judgement {
    let world = World::new(story, 12);
    let evidence = play(story, &world, &mut Sample::new(&world, fault), Pace::QUICK);
    judge(story, &world, &evidence)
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
        (stories::waited(), Fault::JoinsWhatWaits, Gate::Exchanges),
        (stories::removed(), Fault::RevivesRemoved, Gate::Input),
        (stories::power_cut(), Fault::CallsItNotRun, Gate::Honest),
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

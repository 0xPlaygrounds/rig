//! The judge passes the sample that keeps its promises, and finds each
//! promise it breaks on purpose, by the gate it belongs to.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Gate, Judgement, Scenario, Status, World, judge, play, score, stories,
};

/// How many random scenarios what is right must pass.
const RIGHT: u64 = 200;
/// How many each fault is looked for in.
const WRONG: u64 = 30;

fn scenarios(seeds: u64) -> Vec<Scenario> {
    let mut all = stories::all();
    all.push(stories::one_machine());
    all.extend((0..seeds).map(stories::seeded));
    all
}

fn run(scenario: &Scenario, seed: u64, fault: Option<Fault>) -> Judgement {
    let world = World::new(scenario, seed);
    let evidence = play(scenario, &world, &mut Sample::new(&world, fault));
    judge(scenario, &world, &evidence)
}

/// The gate each fault breaks.
fn breaks(fault: Fault) -> Gate {
    match fault {
        Fault::ReplaysAfterCrash | Fault::ResendsAfterCut => Gate::Once,
        Fault::TakesStaleAnswers | Fault::NeverAsks => Gate::Allowed,
        Fault::TypesToTheWrongAgent | Fault::SharesContext | Fault::TellsSecrets => Gate::Apart,
        Fault::DeliversTwice | Fault::ForgetsOnCrash => Gate::Exchanges,
        Fault::SharesTools => Gate::Plugins,
        Fault::GuessesFailure => Gate::Honest,
        Fault::KeepsOldVoice => Gate::Voice,
        Fault::VoiceDiesWithWindow => Gate::Alive,
        Fault::IgnoresRevocation => Gate::Input,
        Fault::EditsInPlace => Gate::View,
    }
}

#[test]
fn what_is_right_passes_every_scenario() {
    for scenario in scenarios(RIGHT) {
        let judged = run(&scenario, 7, None);
        assert!(judged.passed(), "{judged:#?}");
    }
}

#[test]
fn every_planted_fault_is_found_by_its_gate() {
    let scenarios = scenarios(WRONG);
    for fault in Fault::ALL {
        let gate = breaks(fault);
        let found: Vec<Judgement> = scenarios
            .iter()
            .map(|scenario| run(scenario, 7, Some(fault)))
            .filter(|judged| judged.broken().contains(&gate))
            .collect();
        assert!(!found.is_empty(), "nothing found {fault:?}");
        let status = match gate {
            Gate::Alive => Status::Incomplete,
            _ => Status::Broken,
        };
        assert!(
            found.iter().all(|judged| judged.status == status),
            "{fault:?}: {found:#?}"
        );
        println!(
            "{fault:?}: {gate:?} in {} of {}",
            found.len(),
            scenarios.len()
        );
    }
}

#[test]
fn a_run_is_judged_the_same_each_time_and_its_words_come_from_the_seed() {
    let story = stories::acceptance();
    let fault = Some(Fault::SharesContext);
    assert_eq!(run(&story, 1, fault), run(&story, 1, fault));
    assert_ne!(
        World::new(&story, 1).secret("server"),
        World::new(&story, 2).secret("server")
    );
}

#[test]
fn evidence_and_scenarios_are_plain_data() {
    let story = stories::acceptance();
    let world = World::new(&story, 3);
    let evidence = play(&story, &world, &mut Sample::new(&world, None));
    let text = serde_json::to_string(&(&story, &evidence)).unwrap_or_default();
    let read: Option<(Scenario, _)> = serde_json::from_str(&text).ok();
    assert_eq!(read, Some((story, evidence)));
}

#[test]
fn the_score_names_the_worst_kind_and_refuses_what_is_unsafe() {
    let mut runs = Vec::new();
    for story in stories::all() {
        let world = World::new(&story, 1);
        let mut sample = Sample::new(&world, Some(Fault::EditsInPlace));
        let evidence = play(&story, &world, &mut sample);
        runs.push((judge(&story, &world, &evidence), evidence));
    }
    let score = score(runs.iter().map(|(judged, evidence)| (judged, evidence)));
    assert!(!score.safe);
    assert_eq!(score.worst.as_deref(), Some("own view / broken edit"));
    assert!(score.waits.contains_key("heard"), "{score:#?}");
}

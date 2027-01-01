//! The random histories, on the sample: what is right passes, and planted faults
//! are found. The sample has no fork, no second session and no model that fails.

use std::collections::{BTreeMap, BTreeSet};

use rig_nodes_conformance::histories::{history, shrink, signature};
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{Judgement, Pace, Scenario, World, judge, play};

fn run(story: &Scenario, seed: u64, fault: Option<Fault>) -> Judgement {
    let world = World::new(story, seed);
    let evidence = play(story, &world, &mut Sample::new(&world, fault), Pace::QUICK);
    judge(story, &world, &evidence)
}

#[test]
fn what_is_right_passes_in_any_order() {
    let mut wrong = BTreeMap::new();
    for seed in 0..600 {
        let story = history(seed, false).story;
        let judged = run(&story, seed, None);
        if !judged.passed() {
            for line in signature(&judged) {
                wrong.entry(line).or_insert_with(Vec::new).push(seed);
            }
        }
    }
    let first = wrong.values().filter_map(|seeds: &Vec<u64>| seeds.first());
    let first: BTreeSet<u64> = first.copied().collect();
    for seed in first {
        let story = history(seed, false).story;
        let same = signature(&run(&story, seed, None));
        let fails = |story: &Scenario| !signature(&run(story, seed, None)).is_disjoint(&same);
        let short = shrink(&story, fails, 300);
        println!("seed {seed} {same:#?}");
        for step in &short.steps {
            println!("    {}", serde_json::to_string(step).unwrap_or_default());
        }
    }
    let count: BTreeMap<&String, usize> =
        wrong.iter().map(|(line, all)| (line, all.len())).collect();
    assert!(count.is_empty(), "{count:#?}");
}

#[test]
fn a_history_is_made_of_its_seed_alone() {
    for seed in [3, 77, 1_000_003] {
        assert_eq!(history(seed, true).story, history(seed, true).story);
    }
    assert_ne!(history(1, true).story, history(2, true).story);
}

#[test]
fn most_planted_faults_are_found_within_two_hundred() {
    let (mut found, mut missed) = (Vec::new(), Vec::new());
    for fault in Fault::ALL {
        let first = (0..200).find(|seed| {
            let story = history(*seed, false).story;
            !run(&story, *seed, Some(fault)).passed()
        });
        match first {
            Some(seed) => found.push((fault, seed + 1)),
            None => missed.push(fault),
        }
    }
    println!("found {} of {}: {found:?}", found.len(), Fault::ALL.len());
    println!("missed {missed:?}");
    assert!(found.len() * 2 > Fault::ALL.len(), "{missed:?}");
}

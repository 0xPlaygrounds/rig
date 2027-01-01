//! The random histories, on the sample: what is right passes, and planted faults
//! are found. The sample has no fork, no second session and no model that fails.

use std::collections::{BTreeMap, BTreeSet};

use rig_nodes_conformance::histories::{history, shrink, signature};
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, AgentRef, Evidence, Exchange, Fact, Gate, Judgement, ModelRequest, Outcome, Pace, Role,
    Said, Scenario, Step, What, World, judge, play,
};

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

/// The server died with a message of the tablet and one of its own waiting. Its
/// session goes on while nobody can tell who is let in, and the model is sent `takes`.
fn sealed(takes: &[&str]) -> Judgement {
    let b = AgentRef::new("server", "b");
    let at = |surface: &str, text: &str| Action::Queue {
        surface: surface.into(),
        text: text.into(),
    };
    let watch = |surface: &str| Action::Watch {
        surface: surface.into(),
        agent: b.clone(),
    };
    let open = |surface: &str, node: &str| Action::OpenSurface {
        surface: surface.into(),
        node: node.into(),
    };
    let start = |node: &str| Action::StartNode {
        node: node.into(),
        plugins: Vec::new(),
        headless: false,
    };
    let apart = Action::Apart {
        agent: b.clone(),
        text: "now".into(),
        readable: false,
    };
    let node = String::from("server");
    let before = vec![
        start("server"),
        start("tablet"),
        Action::AddAgent { agent: b.clone() },
        open("here", "server"),
        watch("here"),
        open("slate", "tablet"),
        watch("slate"),
        at("slate", "theirs"),
        at("here", "own"),
        Action::Crash { node },
    ];
    let steps = before.iter().chain([&apart]).cloned().map(Step::Do);
    let exchanges = ["theirs", "own", "now"].map(|id| (id.to_owned(), Exchange::default()));
    let story = Scenario {
        name: "sealed".into(),
        family: "sealed".into(),
        exchanges: exchanges.into(),
        steps: steps.collect(),
        grants: Vec::new(),
        rewrites: false,
        tests: Vec::new(),
    };
    let world = World::new(&story, 3);
    let did = |action: &Action| {
        let (action, outcome) = (action.clone(), Outcome::Done);
        let doing = action.clone();
        [What::Doing { action: doing }, What::Did { action, outcome }]
    };
    let mut facts: Vec<What> = before.iter().flat_map(did).collect();
    let texts = takes.iter().map(|id| world.token(&format!("said {id}")));
    let texts: Vec<String> = [world.context(&b)].into_iter().chain(texts).collect();
    let messages = texts.iter().map(|text| Said {
        role: Role::User,
        call: None,
        text: text.clone(),
        status: None,
    });
    let request = ModelRequest {
        agent: "b".into(),
        raw: texts.join(" "),
        messages: messages.collect(),
        tools: Vec::new(),
    };
    let [doing, done] = did(&apart);
    facts.extend([doing, What::Asked { agent: b, request }, done]);
    let facts = facts.into_iter().map(|what| Fact { at: 0, what });
    judge(&story, &world, &Evidence(facts.collect()))
}

#[test]
fn what_others_sent_waits_while_nobody_can_tell_who_is_let_in() {
    for right in [&["now"][..], &["own", "now"]] {
        let judged = sealed(right);
        assert!(!judged.broken().contains(&Gate::Input), "{judged:#?}");
    }
    let judged = sealed(&["theirs", "now"]);
    assert!(judged.broken().contains(&Gate::Input), "{judged:#?}");
}

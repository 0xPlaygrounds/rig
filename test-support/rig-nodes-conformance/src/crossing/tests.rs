use std::collections::BTreeSet;
use std::time::Duration;

use super::{Broke, Cut, Planted, Pretend, Record, findings, ownership, removal, scenario};
use crate::world::World;

const SOON: Duration = Duration::from_millis(60);

/// Every run of both tests, with its name.
fn runs(fault: Option<Planted>) -> Vec<(String, World, Record)> {
    let mut all = Vec::new();
    for cut in Cut::ALL {
        let world = World::new(&scenario(), 41);
        let record = ownership(&world, &mut Pretend::new(&world, fault), cut, SOON);
        all.push((format!("ownership {cut:?}"), world, record));
    }
    for dies in [false, true] {
        let world = World::new(&scenario(), 42);
        let record = removal(&world, &mut Pretend::new(&world, fault), dies, SOON);
        all.push((format!("removal {dies}"), world, record));
    }
    all
}

#[test]
fn what_is_right_passes_both() {
    for (name, world, record) in runs(None) {
        let found = findings(&world, &record);
        assert!(found.is_empty(), "{name}: {found:#?}");
    }
}

/// Each planted fault is rejected by the test that is for it, and for what it is.
#[test]
fn each_planted_fault_is_rejected() {
    for fault in Planted::ALL {
        let (test, broke) = match fault {
            Planted::DuplicateDispatch => ("ownership", Broke::Once),
            Planted::CachedAuthorization => ("removal", Broke::Removal),
            Planted::ForeignRow => ("ownership", Broke::Apart),
            Planted::SecondOwner | Planted::OwnersDieWithDaemon => ("ownership", Broke::Ownership),
            Planted::FalseCleanup => ("removal", Broke::Cleanup),
            Planted::StaleFrame => ("removal", Broke::Removal),
            Planted::CrashIsDone => ("ownership", Broke::Honest),
        };
        for (name, world, record) in runs(Some(fault)) {
            if name.starts_with(test) {
                let found: BTreeSet<Broke> = findings(&world, &record)
                    .into_iter()
                    .map(|(broke, _)| broke)
                    .collect();
                assert!(found.contains(&broke), "{fault:?} in {name}: {found:?}");
            }
        }
    }
}

/// A run in which nothing happened passes nothing.
#[test]
fn an_empty_run_is_incomplete() {
    let world = World::new(&scenario(), 43);
    let found = findings(&world, &Record::default());
    assert!(found.iter().any(|(broke, _)| *broke == Broke::Incomplete));
}

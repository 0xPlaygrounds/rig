use std::collections::BTreeSet;

use super::*;

/// The poses of `ink-cases.js`.
fn poses() -> [Pose; 8] {
    let pose = |time, eyes, look, wag, energy| Pose {
        time,
        eyes,
        look,
        wag,
        energy,
        ..Pose::default()
    };
    [
        Pose::default(),
        Pose {
            asleep: true,
            ..Pose::default()
        },
        pose(1.3, Eyes::Wide, [0.9, -0.9], 2.1, 1.0),
        Pose {
            drop: 1.0,
            twitch: true,
            low: true,
            ..pose(2.7, Eyes::Half, [-0.9, 0.9], 0.0, 0.0)
        },
        Pose {
            drop: 0.45,
            blush: true,
            ..pose(4.1, Eyes::Happy, [0.0; 2], 5.5, 0.9)
        },
        Pose {
            busy: true,
            hot: true,
            ..pose(0.6, Eyes::Shut, [0.0; 2], 3.3, 0.4)
        },
        Pose {
            drop: 0.6,
            ..pose(3.9, Eyes::Wide, [-0.5, 0.2], 1.1, 0.0)
        },
        Pose {
            asleep: true,
            busy: true,
            ..pose(5.2, Eyes::Shut, [0.0; 2], 4.2, 0.0)
        },
    ]
}

const LINE: Colour = [170; 3];
const REST: Colour = [187; 3];

/// Of what each pixel is, as in `ink-cases.js`.
fn hash(picture: &Canvas) -> String {
    let kind = |pixel: &Option<Colour>| match *pixel {
        None => 0,
        Some(BLACK) => 1,
        Some(LINE | [138, 143, 156] | [255, 217, 184]) => 2,
        Some(REST) => 3,
        Some(_) => 4,
    };
    let pixels = picture.pixels.iter().map(kind);
    let hash = pixels.fold(0x811c_9dc5_u32, |hash, kind: u32| {
        (hash ^ kind).wrapping_mul(0x0100_0193)
    });
    format!("{hash:08x}")
}

#[test]
fn every_fox_looks_as_on_the_page() {
    let (mut all, mut wrong) = (0, Vec::new());
    for case in include_str!("../cases.txt").lines() {
        let (genes, hashes) = case.split_once(' ').unwrap_or_default();
        let Some(genome) = Genome::new("", genes) else {
            wrong.push(genes.to_owned());
            continue;
        };
        assert_eq!(genome.digits(), genes);
        let mut build = genome.build();
        build.tone = [LINE, REST];
        for (at, (pose, wanted)) in poses().iter().zip(hashes.split(' ')).enumerate() {
            all += 1;
            if hash(&draw(&build, pose)) != wanted {
                wrong.push(format!("{genes} in pose {at}"));
            }
        }
    }
    assert_eq!(all, 2_400);
    assert!(wrong.is_empty(), "{} of {all}: {wrong:#?}", wrong.len());
}

#[test]
fn genes_are_read_from_any_rig() {
    let ink = Genome::default();
    assert_eq!(Genome::new("Ink", &ink.digits()), Some(ink.clone()));
    assert_eq!(Genome::new("Ink", "51"), Some(ink.clone()), "an older one");
    let newer = ink.digits() + "77";
    assert_eq!(Genome::new("Ink", &newer), Some(ink));
    for bad in ["", "5", "5x", "5é", "-1"] {
        assert_eq!(Genome::new("Ink", bad), None, "{bad}");
    }
}

#[test]
fn a_family_keeps_its_foxes_apart() {
    let mut line = Line::default();
    for session in 0..120 {
        let session = session.to_string();
        line.of(&session);
        if session.ends_with('3') {
            line.like(&session, 50);
        }
    }
    let all = line.foxes();
    assert_eq!(all.len(), 121);
    let names: BTreeSet<_> = all.iter().map(|fox| &fox.name).collect();
    assert_eq!(names.len(), all.len());
    let looks: BTreeSet<_> = all
        .iter()
        .map(|fox| hash(&draw(&fox.genome().build(), &Pose::default())))
        .collect();
    assert_eq!(looks.len(), all.len(), "no two look the same");
    for fox in all.iter().skip(1) {
        assert!((1..=2).contains(&fox.from.len()), "{fox:?}");
        assert!(fox.from.iter().all(|name| names.contains(name)));
    }
    // Each kind of eyes and each way to sit is still there among the youngest.
    let young: Vec<_> = all
        .iter()
        .rev()
        .take(40)
        .map(|fox| fox.genome().build())
        .collect();
    let eyes: BTreeSet<_> = young.iter().map(|build| build.eye as u8).collect();
    let sits: BTreeSet<_> = young.iter().map(|build| build.sits as u8).collect();
    assert!(eyes.len() >= 4 && sits.len() >= 3, "{eyes:?} {sits:?}");
}

#[test]
fn a_session_keeps_its_fox_and_favourites_have_more_kits() {
    let mut line = Line::default();
    let mine = line.of("mine");
    line.of("other");
    assert!(line.like("mine", 400) && !line.like("nobody", 1));
    let kits = line.litter(&[], 60, "seed");
    let of = |name: &str| {
        kits.iter()
            .filter(|kit| kit.from.iter().any(|from| from == name))
            .count()
    };
    assert!(
        of(&mine.name) > of("Ink"),
        "{} {}",
        of(&mine.name),
        of("Ink")
    );
    assert_eq!(line.foxes().len(), 3, "a litter is nobody's yet");
    let ours = line.litter(&["Ink".to_owned()], 9, "seed");
    assert!(ours.iter().all(|kit| kit.from == ["Ink"]));
    assert_eq!(ours, line.litter(&["Ink".to_owned()], 9, "seed"));

    let kept = serde_json::to_string(&line).unwrap_or_default();
    let mut line: Line = serde_json::from_str(&kept).unwrap_or_default();
    assert_eq!(line.of("mine").name, mine.name);
    let kit = ours.into_iter().next();
    if let Some(kit) = kit.clone() {
        line.give("mine", kit);
    }
    assert_eq!(Some(line.of("mine").genome()), kit.map(|kit| kit.genome()));
    assert_eq!(line.foxes().len(), 3);
}

#[test]
fn a_stroke_back_and_forth_pets_her_and_a_drag_does_not() {
    let pets = |path: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut stroke = Stroke::new([0.0; 2]);
        path.enumerate()
            .any(|(at, to)| stroke.moves(to, at as f64 * 0.016))
    };
    let swing = |wide: f64| move |at: i32| [(f64::from(at) * 0.25).sin() * wide, 0.0];
    assert!(pets(&mut (0..80).map(swing(15.0))), "back and forth");
    assert!(
        !pets(&mut (0..200).map(swing(2.0))),
        "a finger is never quite still"
    );
    let slow = |at: i32| [(f64::from(at) * 0.03).sin() * 30.0, 0.0];
    assert!(!pets(&mut (0..400).map(slow)), "slowly to and fro");
    assert!(
        !pets(&mut (0..200).map(|at| [f64::from(at) * 3.0, 0.0])),
        "straight"
    );
    let wanders = |at: i32| [f64::from(at) * 4.0, (f64::from(at) * 0.3).sin() * 20.0];
    assert!(
        !pets(&mut (0..200).map(wanders)),
        "a wandering way across the screen"
    );
    let round = |at: i32| {
        [
            f64::from(at) * 2.0,
            f64::from((at - 60).pow(2)) * 0.1 - 360.0,
        ]
    };
    assert!(!pets(&mut (0..120).map(round)), "around something");
}

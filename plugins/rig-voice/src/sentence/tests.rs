use super::*;

const COUNT: usize = 24_000 * FRAME_MS as usize / 1_000;

/// So many milliseconds of sound this loud.
fn sound(ears: &mut Sentences, ms: u32, loud: i16) -> Vec<(u32, Cut)> {
    let frames = 0..ms / FRAME_MS;
    let cuts = frames.filter_map(|at| {
        let sign = |it: usize| if it.is_multiple_of(2) { loud } else { -loud };
        let frame: Vec<_> = (0..COUNT).map(sign).collect();
        Some(((at + 1) * FRAME_MS, ears.hear(&frame)?))
    });
    cuts.collect()
}

fn ears() -> Sentences {
    let mut ears = Sentences::new(Pauses::default(), None);
    assert_eq!(sound(&mut ears, 2_000, 20), []);
    ears
}

#[test]
fn a_sentence_is_looked_at_and_then_ends() {
    let mut ears = ears();
    assert_eq!(sound(&mut ears, 1_000, 2_000), [(240, Cut::Begins)]);
    let cuts = sound(&mut ears, 2_000, 20);
    let [
        (480, Cut::Look(samples)),
        (880, Cut::MayEnd),
        (1_400, Cut::Ends(_)),
    ] = cuts.as_slice()
    else {
        panic!("{:?}", cuts.iter().map(|(at, _)| at).collect::<Vec<_>>());
    };
    // With what came just before it, and the silence until then.
    let long = samples.len() * 1_000 / 24_000;
    assert!((1_700..=1_800).contains(&long), "{long} ms");
    assert_eq!(
        sound(&mut ears, 1_000, 2_000),
        [(240, Cut::Begins)],
        "the next"
    );
}

#[test]
fn a_pause_in_the_middle_takes_the_look_back() {
    let mut ears = ears();
    sound(&mut ears, 1_000, 2_000);
    assert_eq!(sound(&mut ears, 400, 20), [], "a breath is nothing");
    assert_eq!(sound(&mut ears, 400, 2_000), []);
    let looks = sound(&mut ears, 600, 20);
    assert!(matches!(looks.as_slice(), [(480, Cut::Look(_))]));
    assert_eq!(sound(&mut ears, 400, 2_000), [(40, Cut::GoesOn)]);
    let again = sound(&mut ears, 600, 20);
    let [(480, Cut::Look(all))] = again.as_slice() else {
        panic!("no second look");
    };
    assert!(
        all.len() * 1_000 / 24_000 > 3_000,
        "all of it, and not the rest"
    );
}

#[test]
fn what_was_sent_early_is_not_in_the_next_sentence() {
    let mut ears = ears();
    sound(&mut ears, 1_000, 2_000);
    assert_eq!(sound(&mut ears, 880, 20).len(), 2);
    ears.sent();
    assert_eq!(sound(&mut ears, 1_000, 20), []);
    assert_eq!(sound(&mut ears, 400, 2_000), [(240, Cut::Begins)]);
    let cuts = sound(&mut ears, 480, 20);
    let [(480, Cut::Look(next))] = cuts.as_slice() else {
        panic!("no look");
    };
    assert!(next.len() * 1_000 / 24_000 < 1_300);
}

#[test]
fn a_door_and_a_fan_are_no_sentence() {
    let mut ears = ears();
    assert_eq!(sound(&mut ears, 120, 9_000), []);
    assert_eq!(sound(&mut ears, 2_000, 20), [(480, Cut::Noise)]);
    // A room that gets louder slowly is a room.
    for level in (20..600).step_by(20) {
        assert_eq!(sound(&mut ears, 2_000, level), [], "at {level}");
    }
    assert_eq!(sound(&mut ears, 1_000, 6_000), [(240, Cut::Begins)]);
}

/// As of a fan, or of a song.
#[test]
fn what_never_pauses_is_cut_all_the_same() {
    let mut ears = ears();
    let cuts = sound(&mut ears, 70_000, 2_000);
    let ends = cuts.iter().filter(|(_, cut)| matches!(cut, Cut::Ends(_)));
    assert_eq!(ends.count(), 1);
}

#[test]
fn what_was_begun_is_finished_and_noise_is_not() {
    let mut ears = ears();
    sound(&mut ears, 400, 2_000);
    assert!(ears.has_begun() && ears.finish().is_some() && !ears.has_begun());
    sound(&mut ears, 120, 2_000);
    assert_eq!(ears.finish(), None);
}

#[test]
fn a_level_that_was_set_stays() {
    let mut ears = Sentences::new(Pauses::default(), Some(3_000));
    assert_eq!(sound(&mut ears, 2_000, 2_000), []);
    assert_eq!(sound(&mut ears, 1_000, 4_000), [(240, Cut::Begins)]);
}

#[test]
fn a_sentence_is_whole_by_its_end() {
    for whole in ["Open the door.", "Is it done?", "He said \"stop.\"", "No!"] {
        assert!(is_whole(whole), "{whole}");
    }
    for open in [
        "Open the",
        "Open the door and.",
        "And then...",
        "",
        "I want to.",
    ] {
        assert!(!is_whole(open), "{open}");
    }
}

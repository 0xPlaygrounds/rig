use std::collections::BTreeSet;

use rig_ink::Line;

use super::*;

fn mood(mood: Mood) -> Around {
    Around {
        mood,
        ..Around::default()
    }
}

/// Lets her live for so many seconds as the app would, and counts her pictures.
fn lives(figure: &mut Figure, around: &Around, seconds: f64) -> usize {
    let (mut last, mut pictures) = (None, 0);
    figure.lives(figure.now, around);
    figure.is_new(&mut last);
    let end = figure.now + seconds;
    while let Some(due) = figure.lives(figure.now, around)
        && figure.now + due < end
    {
        assert!(
            due >= LEAST,
            "{due} s at {} in {:?}",
            figure.now,
            around.mood
        );
        figure.lives(figure.now + due, around);
        pictures += usize::from(figure.is_new(&mut last));
    }
    figure.lives(end, around);
    pictures
}

fn grey(canvas: &Canvas) -> Vec<bool> {
    let lit = |pixel: &Option<[u8; 3]>| pixel.is_some_and(|colour| colour != BLACK);
    canvas.pixels.iter().map(lit).collect()
}

#[test]
fn every_mood_looks_different_without_its_colour_on_every_fox() {
    let mut line = Line::default();
    for session in 0..20 {
        line.of(&session.to_string());
    }
    for fox in line.foxes() {
        let genome = fox.genome();
        let mut all = BTreeSet::new();
        for mood in Mood::ALL {
            all.insert(grey(&still(&genome, mood)));
            let mut figure = Figure::new(genome.clone(), 0.0);
            for (talk, reached) in [(Talk::Open, true), (Talk::None, false)] {
                let around = Around {
                    mood,
                    talk,
                    reached,
                    ..Around::default()
                };
                figure.lives(0.0, &around);
                all.insert(grey(&figure.stage()));
            }
        }
        assert_eq!(all.len(), 18, "{fox:?}");
    }
}

#[test]
fn a_choice_that_waits_is_seen_over_her_awake_and_asleep() {
    let lit = |figure: &Figure| {
        let stage = figure.stage();
        let above = |at: &usize| at / STAGE[0] < STAGE[1] / 2;
        let all = grey(&stage).into_iter().enumerate();
        all.filter(|(at, lit)| *lit && above(at)).count()
    };
    let waits = |waits| Around {
        waits,
        reached: false,
        ..Around::default()
    };
    for long in [1.0, 700.0] {
        let [with, without] = [true, false].map(|is| {
            let mut figure = Figure::new(Genome::default(), 0.0);
            lives(&mut figure, &waits(is), long);
            figure
        });
        assert_eq!(with.scene.sign, Sign::Asks);
        assert_ne!(without.scene.sign, Sign::Asks);
        assert!(lit(&with) > lit(&without));
    }
}

#[test]
fn at_rest_she_hardly_moves_and_asleep_not_at_all() {
    let mut figure = Figure::new(Genome::default(), 0.0);
    let resting = Around::default();
    let pictures = lives(&mut figure, &resting, 60.0);
    assert!((10..90).contains(&pictures), "{pictures} in a minute");
    lives(&mut figure, &resting, 600.0);
    assert_eq!(figure.lives(figure.now, &resting), None, "she sleeps");
    assert!(figure.scene.pose.asleep);
    figure.lives(figure.now + 1.0, &mood(Mood::Thinking));
    assert!(!figure.scene.pose.asleep);
    for (is, least, most) in [
        (Mood::Looking, 100, 160),
        (Mood::Acting, 200, 280),
        (Mood::Thinking, 100, 160),
        (Mood::Stopped, 0, 0),
        (Mood::Listening, 4, 40),
    ] {
        lives(&mut figure, &mood(is), 5.0);
        let pictures = lives(&mut figure, &mood(is), 60.0);
        assert!(
            (least..=most).contains(&pictures),
            "{is:?}: {pictures} in a minute"
        );
    }
}

#[test]
fn she_never_has_the_app_run_without_a_pause() {
    for mood in Mood::ALL {
        let around = Around {
            mood,
            ..Around::default()
        };
        // At times at which a step ends, but for how they round.
        for at in 0..20_000 {
            let now = f64::from(at) * 0.05;
            let mut figure = Figure::new(Genome::default(), 0.1);
            figure.lives(0.1, &around);
            let due = figure.lives(0.1 + now, &around);
            assert!(
                due.is_none_or(|due| due >= LEAST),
                "{due:?} at {now} in {mood:?}"
            );
        }
    }
}

#[test]
fn she_loves_to_be_stroked_and_is_quiet_again() {
    let mut figure = Figure::new(Genome::default(), 0.0);
    let stroked = Around {
        stroked: 12.0,
        ..Around::default()
    };
    for at in 1..8 {
        figure.lives(f64::from(at) * 0.05, &stroked);
    }
    assert_eq!(figure.scene.pose.eyes, Eyes::Happy);
    assert!(!figure.scene.hearts.is_empty() && figure.says().is_some());
    lives(&mut figure, &Around::default(), 8.0);
    assert!(figure.scene.hearts.is_empty() && figure.says().is_none());
    assert!(!figure.is_lively());
}

#[test]
fn a_hand_on_her_moves_her_and_lets_her_settle() {
    let mut figure = Figure::new(Genome::default(), 0.0);
    let hand = |hand| Around {
        hand,
        ..Around::default()
    };
    figure.lives(0.0, &hand(Hand::Down));
    figure.lives(0.05, &hand(Hand::Down));
    assert!(figure.scene.squash < 0.0, "she gives way");
    figure.lives(0.1, &hand(Hand::None));
    figure.lives(0.2, &hand(Hand::None));
    assert!(figure.scene.lift > 0, "she hops");
    figure.lives(0.3, &hand(Hand::Carries));
    assert_eq!(figure.scene.pose.eyes, Eyes::Wide);
    lives(&mut figure, &hand(Hand::None), 5.0);
    assert!(!figure.is_lively());
    assert_eq!((figure.scene.lift, figure.scene.aside), (0, 0));
}

#[test]
fn one_fox_becomes_another_in_a_moment_and_says_who_she_is() {
    let kit = Line::default().of("a session").genome();
    let mut figure = Figure::new(Genome::default(), 0.0);
    let before = grey(&still(&Genome::default(), Mood::Resting));
    figure.become_fox(&kit, 1.0);
    figure.become_fox(&kit, 1.1);
    let around = Around::default();
    figure.lives(1.0 + CHANGE / 2.0, &around);
    let line = grey(&figure.stage());
    let rows = line.chunks(STAGE[0]).filter(|row| row.contains(&true));
    assert!(rows.count() <= 5, "down to a line");
    figure.lives(1.0 + CHANGE, &around);
    assert_eq!(figure.says(), Some(kit.name.as_str()));
    lives(&mut figure, &around, 4.0);
    let after = grey(&figure.stage());
    assert!(after != before && after == grey(&still(&kit, Mood::Resting)));
}

#[test]
fn nothing_of_any_fox_is_cut_off() {
    let mut line = Line::default();
    for session in 0..40 {
        line.of(&session.to_string());
    }
    for fox in line.foxes() {
        for mood in Mood::ALL {
            let mut figure = Figure::new(fox.genome(), 0.0);
            let around = Around {
                mood,
                talk: Talk::Open,
                ..Around::default()
            };
            figure.lives(0.0, &around);
            let stage = grey(&figure.stage());
            let [wide, high] = STAGE;
            let edge = stage
                .iter()
                .enumerate()
                .filter(|(_, lit)| **lit)
                .any(|(at, _)| {
                    at < wide || at >= wide * (high - 1) || at % wide == 0 || at % wide == wide - 1
                });
            assert!(!edge, "{} {mood:?}", fox.name);
        }
    }
}

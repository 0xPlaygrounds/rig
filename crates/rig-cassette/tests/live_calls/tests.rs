//! The parts of the check that need no provider: every fake plays every scene to its
//! end through Rig and breaks no law, and what differs is found.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use super::call::{Call, Entry};
use super::compare::{ALWAYS, APART, Drift, Shown, drift, varied};
use super::plants::{PLANTS, Plant};
use super::providers::{Lost, MODELS};
use super::show::show;
use super::versions::{Rate, chance, more_than_luck, versions};
use anyhow::{Result, ensure};
use futures::future::{try_join, try_join_all};
use rig_core::kit::call::Fact;
use rig_live_fakes::calls::{Moment, Scene};
use serde_json::{Value, json};

/// How long this side may take to notice a socket that is gone.
const SOON: Duration = Duration::from_secs(1);

fn call(text: &str) -> Result<Shown> {
    Ok(Shown::of(&Call::from_text(text)?))
}

fn told(drift: &BTreeSet<Drift>) -> Vec<String> {
    drift.iter().map(Drift::to_string).collect()
}

#[tokio::test]
async fn every_fake_plays_every_scene_and_keeps_the_laws() -> Result<()> {
    let calls = MODELS.iter().flat_map(|model| {
        let tells = |scene: &Scene| model.skips(*scene).is_none();
        Scene::ALL
            .into_iter()
            .filter(tells)
            .map(move |scene| async move {
                let call = model.faked(scene, |script| script).await?;
                let (who, broken) = (model.name, call.broken.clone());
                ensure!(
                    call.invalid.is_none(),
                    "{who} {scene:?}: {:?}",
                    call.invalid
                );
                ensure!(broken.is_empty(), "{who} {scene:?}: {broken:?}");
                Ok(())
            })
    });
    try_join_all(calls).await?;
    Ok(())
}

/// Against real calls that did just what the fake does, only the mistake is drift.
#[tokio::test]
async fn every_planted_mistake_is_drift() -> Result<()> {
    let fits = |plant: &Plant| MODELS.iter().any(|model| plant.fits(model.fake));
    ensure!(
        PLANTS.iter().all(fits),
        "a mistake that no fake can make proves nothing"
    );
    let checks = PLANTS.iter().flat_map(|plant| {
        let models = MODELS.iter().filter(|model| plant.fits(model.fake));
        models.map(move |model| async move {
            let right = model.faked(plant.scene, |script| script);
            let wrong = model.faked(plant.scene, |script| script.change(plant.change()));
            let (right, wrong) = try_join(right, wrong).await?;
            let right = Shown::of(&right);
            let real = [right.clone(), right.clone(), right.clone()];
            let missed = drift(&Shown::of(&wrong), &real, &[]).is_empty();
            ensure!(!missed, "{} does not see: {}", model.name, plant.says);
            let cried = told(&drift(&right, &real, &[]));
            ensure!(cried.is_empty(), "{} against itself: {cried:?}", model.name);
            Ok(())
        })
    });
    try_join_all(checks).await?;
    Ok(())
}

#[test]
fn what_varies_is_no_drift_and_what_never_does_is() -> Result<()> {
    let real = [
        call("# asks\n< {\"type\":\"a\"}\n< {\"type\":\"b\"}\n")?,
        call("# asks\n< {\"type\":\"a\"}\n< {\"type\":\"b\"}\n< {\"type\":\"c\"}\n")?,
        call("# asks\n< {\"type\":\"a\"}\n< {\"type\":\"b\"}\n")?,
    ];
    let same = call("# asks\n< {\"type\":\"a\"}\n< {\"type\":\"b\"}\n")?;
    ensure!(drift(&same, &real, &[]).is_empty(), "the same calls differ");
    ensure!(
        varied(&real).values().collect::<Vec<_>>().first() == Some(&&(1, 3)),
        "c came once in three"
    );
    let other = call("# asks\n< {\"type\":\"a\"}\n< {\"type\":\"d\"}\n")?;
    ensure!(
        told(&drift(&other, &real, &[]))
            .iter()
            .any(|told| told == "the fake lacks: b after \"asks\"")
            && told(&drift(&other, &real, &[]))
                .iter()
                .any(|told| told == "only the fake: d after \"asks\""),
        "what is missing and what is made up"
    );
    // Two real calls are too few to say that a provider always does something.
    let few = real.get(..2).unwrap_or_default();
    let quiet = call("# asks\n< {\"type\":\"a\"}\n")?;
    ensure!(
        drift(&quiet, few, few).is_empty(),
        "two calls prove no rule"
    );
    Ok(())
}

#[test]
fn an_id_is_null_absent_ours_or_seen_before() -> Result<()> {
    let error = |id: &str| {
        call(&format!(
            "# asks\n> {{\"event_id\":\"mine\"}}\n< {{\"type\":\"first\",\"item_id\":\"theirs\"}}\n\
             < {{\"type\":\"error\",\"error\":{{\"code\":null{id}}}}}\n"
        ))
    };
    let kinds = [
        "",
        ",\"event_id\":null",
        ",\"event_id\":\"mine\"",
        ",\"event_id\":\"theirs\"",
        ",\"event_id\":\"other\"",
    ];
    for real in kinds {
        for fake in kinds {
            let calls = [error(real)?, error(real)?, error(real)?];
            let differs = !drift(&error(fake)?, &calls, &[]).is_empty();
            ensure!(differs == (real != fake), "{real:?} and {fake:?}");
        }
    }
    Ok(())
}

#[test]
fn a_call_is_the_same_after_its_file() -> Result<()> {
    let text = "0 # dials\n20 > {\"a\":1}\n1300 < {\"b\":null}\nclosed 1008\nbroke a law\n\
                invalid it ended\n";
    let call = Call::from_text(text)?;
    ensure!(call.to_text() == text, "{}", call.to_text());
    ensure!(
        call.trace.first() == Some(&(Duration::ZERO, Entry::Act("dials".into()))),
        "the act"
    );
    ensure!(
        Call::from_text("what is this").is_err(),
        "a line of no kind"
    );
    Ok(())
}

/// Two events that only happen side by side come in one order by chance for a while.
#[test]
fn an_order_is_a_rule_for_one_thing_or_after_many_calls() -> Result<()> {
    let calls = |a: &str, b: &str| {
        let line = |event: &str| format!("< {{{event}}}\n");
        let text = format!("# asks\n{}{}", line(a), line(b));
        call(&text)
    };
    let (a, b) = (r#""type":"a","item_id":"1""#, r#""type":"b","item_id":"1""#);
    let (c, piece) = (
        r#""type":"c","item_id":"2""#,
        r#""type":"b.delta","item_id":"1""#,
    );
    for (first, second, one) in [(a, b, true), (a, c, false), (a, piece, false)] {
        let (right, wrong) = (calls(first, second)?, calls(second, first)?);
        let real = vec![right; APART];
        let (few, least) = (real.split_at(APART - 1).0, real.split_at(ALWAYS).0);
        let reordered = |every: &[Shown]| {
            let drift = drift(&wrong, least, every);
            drift
                .iter()
                .any(|drift| matches!(drift, Drift::Reordered(..)))
        };
        ensure!(reordered(few) == one, "{second} in few calls");
        ensure!(reordered(&real), "{second} in many calls");
    }
    Ok(())
}

/// A turn that ends while a reply is still made is refused, and nobody but Rig asks for its
/// answer: when that reply ends, not once nobody has answered for a while.
#[tokio::test]
async fn a_refused_turn_is_asked_for_again_when_the_reply_in_the_way_ends() -> Result<()> {
    let scene = Scene::PressedOver;
    let models = MODELS.iter().filter(|model| model.skips(scene).is_none());
    let calls = models.map(|model| model.faked(scene, |script| script));
    let calls = try_join_all(calls).await?;
    ensure!(!calls.is_empty(), "no model plays it");
    for call in calls {
        let is = |event: &Value, kind: &str| event.get("type") == Some(&json!(kind));
        let mut trace = call.trace.iter();
        let done = trace
            .find(|(_, entry)| matches!(entry, Entry::Got(event) if is(event, "response.done")));
        let asked = trace
            .find(|(_, entry)| matches!(entry, Entry::Sent(event) if is(event, "response.create")));
        let waited = done
            .zip(asked)
            .map(|((done, _), (asked, _))| *asked - *done);
        ensure!(waited.is_some_and(|waited| waited < SOON), "{waited:?}");
    }
    Ok(())
}

/// A provider that is gone in the middle of a call ends it at once, on Rig's side too.
#[tokio::test]
async fn a_dropped_link_ends_the_call_whenever_it_comes() -> Result<()> {
    try_join_all(MODELS.iter().flat_map(|model| {
        Moment::ALL.map(|moment| async move {
            let call = model.lost(moment, Lost::Dropped).await?;
            let (who, broken) = (model.name, call.broken.clone());
            ensure!(broken.is_empty(), "{who} {moment:?}: {broken:?}");
            let facts = &call.timeline.0;
            let (over, before) = (facts.last(), facts.iter().rev().nth(1));
            let ended = matches!(over, Some((_, Fact::Over(Some(_)))));
            ensure!(ended, "{who} {moment:?} ended without an error: {over:?}");
            let late = over.map(|(at, _)| *at) > before.map(|(at, _)| *at + SOON);
            ensure!(!late, "{who} {moment:?} noticed late: {before:?}, {over:?}");
            Ok(())
        })
    }))
    .await?;
    Ok(())
}

/// Rig tells nothing of a provider that keeps its socket and falls silent, so the
/// person is left in it: the law has to say so, whatever they heard before.
#[tokio::test]
async fn a_stalled_link_is_dead_air_whenever_it_comes() -> Result<()> {
    try_join_all(MODELS.iter().flat_map(|model| {
        Moment::ALL.map(|moment| async move {
            let call = model.lost(moment, Lost::Stalled).await?;
            let broken = call.broken.clone();
            let dead = matches!(broken.as_slice(), [law] if law.starts_with("no-dead-air"));
            ensure!(dead, "{} {moment:?}: {broken:?}", model.name);
            Ok(())
        })
    }))
    .await?;
    Ok(())
}

/// With a bound, the same silence ends the call before anyone has waited in it for long.
/// Realtime owes nothing to a person whose speech it never reported, and tells nothing.
#[tokio::test]
async fn a_stalled_link_ends_a_call_that_bounds_its_silence() -> Result<()> {
    let bound = Duration::from_secs(5);
    try_join_all(MODELS.iter().flat_map(|model| {
        Moment::ALL.map(|moment| async move {
            let unseen = moment == Moment::Ready && model.name.starts_with("gpt-realtime");
            let call = model.lost(moment, Lost::Bounded(bound)).await?;
            let broken = call.broken.clone();
            let over = call.timeline.0.last();
            let ended = matches!(over, Some((_, Fact::Over(Some(_)))));
            ensure!(
                ended != unseen && broken.is_empty() != unseen,
                "{} {moment:?}: {broken:?}, {over:?}",
                model.name
            );
            Ok(())
        })
    }))
    .await?;
    Ok(())
}

#[test]
fn a_call_reads_as_a_conversation() -> Result<()> {
    let text = "0 # speaks\n\
        40 > {\"type\":\"input_audio_buffer.append\",\"audio\":\"\"}\n\
        900 < {\"type\":\"conversation.item.input_audio_transcription.delta\",\"delta\":\"Tell me\"}\n\
        1000 < {\"type\":\"response.output_audio_transcript.delta\",\"delta\":\"Once\"}\n\
        1010 < {\"type\":\"conversation.item.input_audio_transcription.delta\",\"delta\":\" more.\"}\n\
        1020 < {\"type\":\"response.output_audio.delta\",\"delta\":\"\"}\n\
        1100 < {\"type\":\"response.output_audio_transcript.delta\",\"delta\":\" upon\"}\n\
        1500 # cuts\n\
        1600 < {\"serverContent\":{\"interrupted\":true}}\n\
        1600 < {\"serverContent\":{\"outputTranscription\":{\"text\":\"a time\"}}}\n\
        broke a law\n";
    let shown = show(&Call::from_text(text)?);
    let lines: Vec<_> = shown.lines().map(str::trim).collect();
    let expected = [
        "0.00          [speaks]",
        "0.90  person  Tell me more.",
        "1.00  model   Once upon",
        "1.50          [cuts]",
        "1.60  <       interrupted",
        "1.60  model   a time",
        "BROKE a law",
    ];
    ensure!(lines == expected, "{shown}");
    Ok(())
}

#[test]
fn a_difference_between_versions_is_told_from_luck() -> Result<()> {
    let rate = |well, of| Rate { well, of };
    // Fisher's own tea: 3 of 4 against 1 of 4.
    ensure!(
        (chance(rate(3, 4), rate(1, 4)) - 34.0 / 70.0).abs() < 1e-9,
        "tea"
    );
    ensure!(
        (chance(rate(5, 5), rate(5, 5)) - 1.0).abs() < 1e-9,
        "the same"
    );
    let (low, high) = rate(10, 10).interval();
    ensure!((low - 0.722).abs() < 0.001 && high > 0.999, "{low} {high}");
    // Of many looks, one is lucky.
    ensure!(more_than_luck(&[0.03]) == [true], "one look");
    ensure!(more_than_luck(&[0.03, 0.9]) == [false, false], "two looks");
    ensure!(
        more_than_luck(&[0.9, 0.001, 0.04]) == [false, true, false],
        "three"
    );

    let calls = |text: &str| -> Result<Vec<Call>> {
        let one = |c| {
            Call::from_text(if c == '.' {
                ""
            } else {
                "invalid it said nothing"
            })
        };
        text.chars().map(one).collect()
    };
    // The run wanted 5 valid calls. The last one ended it, and is no evidence.
    ensure!(
        Rate::of(&calls("x.....")?) == rate(4, 5),
        "stopped by a success"
    );
    ensure!(
        Rate::of(&calls("xxxxxxxxxx")?) == rate(0, 5),
        "stopped by the limit"
    );
    let run =
        |text: &str| Ok::<_, anyhow::Error>(BTreeMap::from([("m.scene".to_owned(), calls(text)?)]));
    let (bad, good) = (run("xxxxxxxxxxxxxxxx")?, run("........")?);
    ensure!(versions(&bad, &good).contains("B IS BETTER"), "better");
    ensure!(versions(&good, &bad).contains("B IS WORSE"), "worse");
    let few = versions(&run("xx....")?, &run("....")?);
    ensure!(few.contains("no difference shown"), "{few}");
    Ok(())
}

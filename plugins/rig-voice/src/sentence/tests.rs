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
    let pauses = Pauses {
        look: 480,
        end: 880,
        most: 1_400,
    };
    let mut ears = Sentences::new(pauses, None);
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

/// What `model` of the server `SPEECH_URL` hears in `samples` at 16 kHz.
#[allow(clippy::disallowed_methods, reason = "a measurement by hand")]
fn transcript(samples: &[i16], file: &std::path::Path) -> String {
    assert!(std::fs::write(file, crate::audio::wav(samples, 16_000)).is_ok());
    let url = std::env::var("SPEECH_URL").unwrap_or_default() + "/audio/transcriptions";
    let form = format!("file=@{}", file.display());
    let mut curl = std::process::Command::new("curl");
    curl.args(["-sSf", &url, "-F", &form, "-F", "response_format=text"]);
    curl.args(["-F", "model=Systran/faster-distil-whisper-small.en"]);
    let out = curl.output().expect("curl");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// However long they pause: letting go of the key is what ends it.
#[test]
fn what_is_held_is_one_thing_until_it_is_let_go_of() {
    let mut ears = Sentences::new(Pauses::HELD, None);
    assert_eq!(sound(&mut ears, 600, 20), []);
    assert_eq!(sound(&mut ears, 500, 3_000).len(), 1, "it begins");
    assert_eq!(sound(&mut ears, 4_000, 20), [], "a long pause");
    assert_eq!(sound(&mut ears, 500, 3_000), []);
    let all = ears.finish().unwrap_or_default();
    assert!(all.len() >= 16 * 5_000, "{}", all.len());
}

/// Recordings of people who speak, in the folder `SPEECH_CLIPS`: how soon a sentence is sent
/// after its last sound and how often it is cut in the middle, for some pauses, where the
/// service takes `SPEECH_MS` for each and does one after the other. A `.words` file beside a
/// recording says where its sentences end, else what is heard of all of it does.
#[test]
#[ignore = "it needs a speech server and recordings"]
fn measure_the_pauses() {
    use std::collections::HashMap;
    let dir = std::path::PathBuf::from(std::env::var_os("SPEECH_CLIPS").expect("clips"));
    let takes: u32 = std::env::var("SPEECH_MS").map_or(950, |it| it.parse().expect("ms"));
    let mut clips: Vec<_> = std::fs::read_dir(&dir).expect("clips").flatten().collect();
    clips.sort_by_key(|it| it.file_name());
    let clips: Vec<_> = (clips.iter().map(|it| it.path()))
        .filter(|it| it.extension().is_some_and(|it| it == "wav"))
        .collect();
    let marks: Vec<Option<Vec<(u32, bool)>>> = (clips.iter())
        .map(|it| std::fs::read_to_string(it.with_extension("words")).ok())
        .map(|it| {
            let word = |line: &str| {
                let mut parts = line.split(' ');
                let begins = parts.next()?.parse().ok()?;
                Some((begins, parts.nth(1)? == "1"))
            };
            Some(it?.lines().filter_map(word).collect())
        })
        .collect();
    let clips: Vec<_> = (clips.iter())
        .map(|it| crate::audio::read_wav(it).expect("a clip"))
        .collect();
    let scratch = std::env::temp_dir().join("measure.wav");
    let count = (16 * FRAME_MS) as usize;
    let mut known = HashMap::<(usize, usize, usize), String>::new();
    // What is heard of all of it says where its sentences end.
    let wholes: Vec<_> = clips
        .iter()
        .map(|(it, _)| transcript(it, &scratch))
        .collect();
    for (look, end, most) in [
        (480, 880, 1_400),
        (240, 880, 1_400),
        (160, 880, 1_400),
        (240, 1_200, 1_400),
        (240, 880, 2_000),
        (240, 1_200, 2_000),
        (240, 1_200, 2_600),
        (240, 1_600, 2_600),
    ] {
        let pauses = Pauses { look, end, most };
        let (mut delays, mut wrong, mut pieces, mut asked) = (Vec::new(), [0, 0], 0, 0);
        let mut hurt = 0;
        for (clip, ((samples, rate), whole)) in clips.iter().zip(&wholes).enumerate() {
            assert_eq!(*rate, 16_000);
            let sound = [&vec![3; 16_000], samples.as_slice(), &vec![3; 48_000]].concat();
            let mut ears = Sentences::new(pauses, None);
            let (mut free, mut may, mut from, mut words) = (0, false, 0, 0);
            let mut ahead = None::<(u32, u32, String)>;
            let before = wrong;
            let mut ends = Vec::new();
            for (at, frame) in sound.chunks_exact(count).enumerate() {
                let now = (at as u32 + 1) * FRAME_MS;
                let (mut over, mut waited) = (None, true);
                match ears.hear(frame) {
                    Some(Cut::Look(heard)) => {
                        let quiet = (look / FRAME_MS) as usize;
                        let last = at - quiet;
                        let key = (clip, from, last);
                        let text = known
                            .entry(key)
                            .or_insert_with(|| transcript(&heard, &scratch));
                        free = free.max(now) + takes;
                        asked += 1;
                        ahead = Some((now - look, free, text.clone()));
                        may = false;
                    }
                    Some(Cut::GoesOn) => (ahead, may) = (None, false),
                    Some(Cut::MayEnd) => may = true,
                    Some(Cut::Ends(_)) => over = ahead.take(),
                    _ => {}
                }
                let early = |(_, there, text): &mut (u32, u32, String)| {
                    may && *there <= now && is_whole(text)
                };
                if let Some(early) = ahead.take_if(early) {
                    ears.sent();
                    (over, waited) = (Some(early), false);
                }
                if let Some((last, there, text)) = over {
                    may = false;
                    from = at;
                    words += text.split_whitespace().count();
                    ends.push((there.max(now) - last, words, text, last, waited));
                }
            }
            let all: Vec<_> = whole.split_whitespace().collect();
            pieces += ends.len();
            for (_, words, text, last, waited) in ends.iter().take(ends.len().saturating_sub(1)) {
                let right = match marks.get(clip).and_then(Option::as_ref) {
                    // The recording begins after a second of silence.
                    Some(marks) => (marks.iter())
                        .take_while(|(begins, _)| begins + 1_000 < *last)
                        .last()
                        .is_none_or(|(_, whole)| *whole),
                    None => all.get(words - 1).is_some_and(|word| is_whole(word)),
                };
                if !right {
                    wrong[usize::from(*waited)] += 1;
                    if (look, end, most) == (240, 880, 1_400) {
                        println!("CUT {text:?} after {last} ms, waited {waited}, of {whole:?}");
                    }
                }
            }
            hurt += usize::from(before != wrong);
            delays.extend(ends.last().map(|(delay, ..)| *delay));
        }
        delays.sort_unstable();
        let at = |part: usize| {
            delays
                .get(delays.len() * part / 10)
                .copied()
                .unwrap_or_default()
        };
        let [full_stop, silence] = wrong;
        println!(
            "PAUSES look {look} end {end} most {most}: {} recordings, {pieces} pieces, {hurt} recordings cut in a sentence, {full_stop} times at a full stop that is none and {silence} at a long silence, sent after {} ms (median), {} (9 of 10), asked {asked} times",
            clips.len(),
            at(5),
            at(9)
        );
    }
}

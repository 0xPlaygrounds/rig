use super::*;

/// The PCM of a run, and how many frames it says it holds.
fn pcm(run: Option<Frame>) -> (Vec<u8>, u64) {
    let Some(Frame::Text(text)) = run else {
        return (Vec::new(), 0);
    };
    let run: Value = serde_json::from_str(&text).expect("a run");
    let audio = run.get("audio").and_then(Value::as_str).expect("audio");
    let frames = run.get("frames").and_then(Value::as_u64);
    (
        STANDARD.decode(audio).expect("base64"),
        frames.expect("a count"),
    )
}

#[test]
fn a_run_read_from_a_track_is_all_digital_silence_or_holds_none_under_either_law() {
    for (law, codec) in [(Law::Mu, Codec::Pcmu), (Law::A, Codec::Pcma)] {
        let frame = |peak: i16| Some(Audio::new(codec, 0, law.encode(&[peak; 160])));
        let mut runs = heard();
        assert!(runs(frame(1_000)).is_none() && runs(frame(2_000)).is_none());
        // A frame of the other kind ends the run before it, and near silence is silence.
        let (sound, frames) = pcm(runs(frame(0)));
        assert!(
            frames == 2 && sound.iter().any(|byte| *byte != 0),
            "{codec:?}"
        );
        assert!(runs(frame(40)).is_none() && runs(frame(-40)).is_none());
        let (silence, frames) = pcm(runs(frame(1_000)));
        assert_eq!((silence, frames), (vec![0; 3 * 320], 3), "{codec:?}");
        let (last, frames) = pcm(runs(None));
        assert!(
            frames == 1 && last.iter().any(|byte| *byte != 0),
            "{codec:?}"
        );
        // What a run of silence gives back is silence to a reader with that threshold.
        let quiet = json!({"codec": if codec == Codec::Pcmu { "pcmu" } else { "pcma" }, "frames": 3, "audio": STANDARD.encode(vec![0; 3 * 320])});
        let read = super::frames(&quiet.to_string(), &mut 0).expect("a run");
        assert!(read.len() == 3 && read.iter().all(silent), "{codec:?}");
    }
}

#[test]
fn a_run_that_does_not_hold_the_frames_it_says_is_refused() {
    let run = |frames: Value, bytes: usize| {
        json!({"codec": "pcmu", "frames": frames, "audio": STANDARD.encode(vec![1; bytes])})
            .to_string()
    };
    let read = super::frames(&run(json!(5), 1_356), &mut 80).expect("a run");
    let samples: usize = read.iter().map(|frame| frame.data.len()).sum();
    assert_eq!(
        (read.len(), samples),
        (5, 678),
        "every sample, in the frames said"
    );
    // A loss is marked on the run, and on the first frame read from it.
    let mut lost = Audio::new(Codec::Pcmu, 0, vec![0xff; 160]);
    lost.after_loss = true;
    let Some(Frame::Text(marked)) = super::run(&[lost.clone(), lost], 0) else {
        panic!("a run");
    };
    let after = super::frames(&marked, &mut 0).expect("a run");
    let marks: Vec<bool> = after.iter().map(|frame| frame.after_loss).collect();
    assert_eq!(marks, [true, false]);
    let wrong = [
        run(json!(0), 320),
        run(json!(6), 1_920),
        run(Value::Null, 320),
        run(json!(2), 321),
        run(json!(5), 8),
        json!({"codec": "opus", "frames": 1, "audio": ""}).to_string(),
    ];
    for run in wrong {
        assert!(super::frames(&run, &mut 0).is_err(), "{run}");
    }
    assert!(super::frames(&run(json!(1), 320), &mut (u64::MAX - 100)).is_err());
}

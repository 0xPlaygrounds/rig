use super::*;

#[test]
fn what_is_set_here_wins_and_default_returns_to_the_settings() -> Result<(), String> {
    let settings = VoiceSettings {
        barge_in: true,
        gate: Some(200),
        ..VoiceSettings::default()
    };
    let mut tuning = VoiceTuning::default();
    assert_eq!(tuning.over(settings.clone()).gate, Some(200));
    let listed = tuning.set(&settings, "")?;
    for (name, _) in VoiceTuning::NAMES {
        assert!(listed.contains(name), "{listed}");
    }
    assert!(listed.contains("echo_cancel = off (settings)"), "{listed}");
    assert!(listed.contains("gate = 200 (settings)"), "{listed}");

    let said = tuning.set(&settings, "echo_cancel on")?;
    assert!(said.contains("echo_cancel = on (set here)"), "{said}");
    tuning.set(&settings, "barge_in off")?;
    tuning.set(&settings, "gate 0")?;
    let now = tuning.over(settings.clone());
    assert!(now.echo_cancel && !now.barge_in && !now.mute);
    assert_eq!(now.gate, Some(0));

    tuning.set(&settings, "gate default")?;
    tuning.set(&settings, "barge_in default")?;
    tuning.set(&settings, "echo_cancel default")?;
    assert_eq!(tuning, VoiceTuning::default());
    let now = tuning.over(settings);
    assert!(now.barge_in && !now.echo_cancel);
    assert_eq!(now.gate, Some(200));
    Ok(())
}

#[test]
fn a_wrong_word_changes_nothing_and_is_named() {
    let settings = VoiceSettings::default();
    let mut tuning = VoiceTuning::default();
    for (args, word) in [
        ("volume 3", "`volume`"),
        ("echo_cancel maybe", "`maybe`"),
        ("gate loud", "`loud`"),
        ("gate 40000", "`40000`"),
        ("mute", "``"),
        ("gate 3 4", "`4`"),
    ] {
        let why = tuning.set(&settings, args).err().unwrap_or_default();
        assert!(why.contains(word), "{args}: {why}");
        assert_eq!(tuning, VoiceTuning::default(), "{args}");
    }
}

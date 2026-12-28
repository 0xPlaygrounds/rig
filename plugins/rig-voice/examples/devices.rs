//! Opens the default microphone and speaker for two seconds and prints what
//! the microphone took: `devices`. Plays nothing but silence.
fn main() -> Result<(), String> {
    let (microphone, speaker) = (
        rig_voice::audio::microphone()?,
        rig_voice::audio::speaker()?,
    );
    println!(
        "microphone {} Hz, speaker {} Hz",
        microphone.rate, speaker.rate
    );
    std::thread::sleep(std::time::Duration::from_secs(2));
    let samples = microphone.take(usize::MAX)?;
    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    println!(
        "{} samples, loudness {:.0}, peak {peak}",
        samples.len(),
        (sum / samples.len().max(1) as f64).sqrt()
    );
    Ok(())
}

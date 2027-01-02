//! What the companion's trial on CI has in place of sound devices: a microphone that
//! hears a room, the recordings that it is given and the speaker, and a speaker that keeps
//! what it played. Without the feature `companion-trial` these are the real ones, and
//! nothing is written down.

use crate::pipeline::Devices;

#[cfg(not(feature = "companion-trial"))]
pub(crate) fn note(_: &str, _: &str) {}

#[cfg(not(feature = "companion-trial"))]
pub(crate) fn devices() -> Devices {
    Devices::default()
}

#[cfg(not(feature = "companion-trial"))]
pub(crate) fn pauses() -> crate::sentence::Pauses {
    crate::sentence::Pauses::default()
}

#[cfg(not(feature = "companion-trial"))]
pub(crate) fn echo(speaker: bool) -> Result<Option<crate::echo::EchoCancel>, String> {
    let echo = crate::echo::EchoCancel::load()?;
    echo.adopt(speaker)?;
    Ok(Some(echo))
}

#[cfg(feature = "companion-trial")]
pub(crate) use pretended::{devices, echo, note, pauses};

#[cfg(feature = "companion-trial")]
mod pretended {
    use std::collections::VecDeque;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
    use std::thread;
    use std::time::{Duration, Instant, UNIX_EPOCH};

    use super::Devices;
    use crate::audio::{Device, Shared, read_wav, resample};
    use crate::sentence::Pauses;

    const RATE: u32 = 48_000;
    /// How much is heard and played at a time.
    const STEP: Duration = Duration::from_millis(10);
    const COUNT: usize = 480;
    /// What is no silence in a recording and from the speaker.
    const LOUD: i16 = 600;

    fn dir() -> PathBuf {
        PathBuf::from(std::env::var_os("VOICE_TRIAL").unwrap_or_default())
    }

    /// Those of `VOICE_LOOK`, in milliseconds, to compare.
    pub(crate) fn pauses() -> Pauses {
        let look = std::env::var("VOICE_LOOK").ok();
        let look = look.and_then(|look| look.parse().ok());
        let usual = Pauses::default();
        Pauses {
            look: look.unwrap_or(usual.look),
            ..usual
        }
    }

    /// Writes down `what` happened, and when.
    pub(crate) fn note(what: &str, more: &str) {
        let at = UNIX_EPOCH.elapsed().unwrap_or_default().as_millis();
        let line = serde_json::json!({"at": at as u64, "what": what, "more": more});
        let file = File::options()
            .create(true)
            .append(true)
            .open(dir().join("log"));
        if let Ok(mut file) = file {
            // In one piece, as others write too.
            let _ = file.write_all(format!("{line}\n").as_bytes());
        }
    }

    fn locked<T>(it: &Mutex<T>) -> MutexGuard<'_, T> {
        it.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `step` in real time until it says that it is over.
    fn beat(mut step: impl FnMut() -> bool + Send + 'static) {
        thread::spawn(move || {
            let mut due = Instant::now();
            while step() {
                due += STEP;
                thread::sleep(due.saturating_duration_since(Instant::now()));
            }
        });
    }

    /// The recording that was asked for, and how much of it comes after its last sound.
    fn recording() -> Option<(VecDeque<i16>, usize)> {
        let asked = dir().join("play");
        let path = fs::read_to_string(&asked).ok()?;
        let _ = fs::remove_file(&asked);
        let (samples, rate) = match read_wav(path.trim().as_ref()) {
            Ok(read) => read,
            Err(why) => {
                note("no recording", &why);
                return None;
            }
        };
        let samples = resample(&samples, rate, RATE);
        let loud = samples.iter().rposition(|it| it.saturating_abs() > LOUD)?;
        note("recording begins", path.trim());
        let after = samples.len() - loud;
        Some((samples.into(), after))
    }

    fn microphone(room: &Arc<Mutex<VecDeque<i16>>>) -> Device {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let (ear, room) = (Arc::downgrade(&shared), room.clone());
        let (mut clip, mut after, mut noise) = (VecDeque::<i16>::new(), 0, 1_u32);
        // With headphones nothing of the speaker reaches it.
        let echo = match std::env::var_os("VOICE_HEADPHONES") {
            Some(_) => i16::MAX,
            None => 3,
        };
        locked(&room).clear();
        note("microphone", "open");
        beat(move || {
            let Some(ear) = ear.upgrade() else {
                note("microphone", "closed");
                return false;
            };
            if clip.is_empty()
                && let Some(next) = recording()
            {
                (clip, after) = next;
            }
            let before = clip.len();
            let heard: Vec<i16> = (0..COUNT)
                .map(|_| {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let hiss = (noise >> 27) as i16 - 16;
                    let said = clip.pop_front().unwrap_or_default();
                    let echo = locked(&room).pop_front().unwrap_or_default() / echo;
                    said.saturating_add(echo).saturating_add(hiss)
                })
                .collect();
            if before >= after && clip.len() < after {
                note("last sound", "");
                after = 0;
            }
            locked(&ear).samples.extend(heard);
            true
        });
        Device::pretend(RATE, &shared)
    }

    fn speaker(room: &Arc<Mutex<VecDeque<i16>>>) -> Device {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let (held, room) = (Arc::downgrade(&shared), room.clone());
        let (mut sounds, mut quiet) = (false, 0);
        // For how many steps it had nothing to play, once it had something.
        let mut dry = None::<u32>;
        beat(move || {
            let Some(held) = held.upgrade() else {
                if sounds {
                    note("speaker", "silent");
                }
                return false;
            };
            let now: Vec<i16> = {
                let mut held = locked(&held);
                let count = match held.paused {
                    true => 0,
                    false => COUNT.min(held.samples.len()),
                };
                if count == 0 && !held.paused {
                    dry = dry.map(|dry| dry + 1);
                } else if count > 0
                    && let Some(steps) = dry.replace(0).filter(|steps| *steps > 0)
                {
                    note("gap", &(steps * 10).to_string());
                }
                held.samples.drain(..count).collect()
            };
            if now.iter().any(|it| it.saturating_abs() > LOUD) {
                if !std::mem::replace(&mut sounds, true) {
                    note("speaker", "sounds");
                }
                quiet = 0;
            } else {
                quiet += 1;
                if sounds && quiet > 60 {
                    sounds = false;
                    note("speaker", "silent");
                }
            }
            let path = dir().join("spoken.pcm");
            if let Ok(mut file) = File::options().create(true).append(true).open(path) {
                let bytes: Vec<u8> = now.iter().flat_map(|it| it.to_le_bytes()).collect();
                let _ = file.write_all(&bytes);
            }
            locked(&room).extend(now);
            true
        });
        Device::pretend(RATE, &shared)
    }

    /// `VOICE_HEADPHONES` stands for one that works.
    pub(crate) fn echo(_: bool) -> Result<Option<crate::echo::EchoCancel>, String> {
        match std::env::var_os("VOICE_HEADPHONES") {
            Some(_) => Ok(None),
            None => Err("echo_cancel: none here".to_owned()),
        }
    }

    pub(crate) fn devices() -> Devices {
        // What of the speaker reaches the microphone.
        let room = Arc::new(Mutex::new(VecDeque::new()));
        let echo = room.clone();
        Devices {
            microphone: Arc::new(move || Ok(microphone(&echo))),
            speaker: Arc::new(move || Ok(speaker(&room))),
        }
    }
}

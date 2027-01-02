//! The fox as a program of its own, for the agents of this person's node. `RIG_HOME` is
//! the home of that node, whose `settings.toml` names the speech services in `[voice]`.
//!
//! `rig-companion talk` is a press of the talk key, to bind to a key of the desktop: it
//! opens the microphone for a call, or closes it.

#[cfg(target_os = "linux")]
fn main() -> rig_harness::prelude::AppExit {
    use rig_computer_use::companion::{self, Heard, Voice};
    use rig_harness::harness_protocol::Home;
    use rig_harness::prelude::{AppExit, Settings};
    use rig_voice::VoiceSettings;
    use rig_voice::call::{Calls, Event};

    struct Spoken(Calls);

    impl Voice for Spoken {
        fn open(&self, call: u64) {
            self.0.open(call);
        }
        fn close(&self) {
            self.0.close();
        }
        fn say(&self, answer: u64, text: String, done: bool) {
            self.0.say(answer, text, done);
        }
        fn hush(&self) {
            self.0.hush();
        }
    }

    let fail = |why: &str| {
        eprintln!("rig-companion: {why}");
        AppExit::error()
    };
    let home = Home::from_env();
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("talk") => {
            return match companion::press(&home) {
                Ok(()) => AppExit::Success,
                Err(_) => fail("she is not there"),
            };
        }
        #[cfg(feature = "trial")]
        Some("hand") => {
            return match companion::hand() {
                Ok(()) => AppExit::Success,
                Err(why) => fail(&why),
            };
        }
        Some(_) => return fail("usage: rig-companion [talk]"),
    }
    let (root, file) = (home.root().to_owned(), home.settings());
    let voice = move |tell: Box<dyn Fn(Heard) + Send>| {
        let settings = Settings::read(&file).get::<VoiceSettings>("voice");
        let settings = settings.map_err(|why| why.to_string())?;
        let calls = Calls::new(&settings, &root, &rig_reqwest::shared(), move |event| {
            tell(match event {
                Event::Listens(open) => Heard::Listens(open),
                Event::Said { call, text } => Heard::Said { call, text },
                Event::Over(call) => Heard::Over(call),
                Event::Problem(why) => Heard::Problem(why),
            });
        })?;
        Ok(Box::new(Spoken(calls)) as Box<dyn Voice>)
    };
    let ended = companion::run(&home, voice);
    ended.unwrap_or_else(|| fail("there is no desktop here that can show the fox"))
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rig-companion: only Linux has it yet");
}

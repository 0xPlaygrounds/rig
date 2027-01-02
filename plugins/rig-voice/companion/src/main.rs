//! The fox as a program of its own, for the agents of this person's node. `RIG_HOME` is
//! the home of that node, whose `settings.toml` names the speech services in `[voice]`.
//!
//! `rig-companion talk` opens the microphone for a call, or closes it. `rig-companion talk down` and
//! `rig-companion talk up` are the talk key, for a desktop that runs a command as a key goes down and
//! another one as it goes up.

#[cfg(target_os = "linux")]
fn main() -> rig_harness::prelude::AppExit {
    use rig_computer_use::companion::{self, Heard, Voice};
    use rig_harness::harness_protocol::Home;
    use rig_harness::prelude::{AppExit, Settings};
    use rig_voice::VoiceSettings;
    use rig_voice::call::{Calls, Event};

    struct Spoken(Calls);

    impl Voice for Spoken {
        fn open(&self, call: u64, held: bool) {
            self.0.open(call, held);
        }
        fn stays(&self) {
            self.0.stays();
        }
        fn forget(&self) {
            self.0.forget();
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
            let what = std::env::args().nth(2);
            let what = what.as_deref().unwrap_or("talk");
            if !["talk", "down", "up"].contains(&what) {
                return fail("usage: rig-companion talk [down|up]");
            }
            return match companion::press(&home, what) {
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
        Some(_) => return fail("usage: rig-companion [talk [down|up]]"),
    }
    let (root, file) = (home.root().to_owned(), home.settings());
    let talk = Settings::read(&file).get::<VoiceSettings>("voice");
    let toggles = talk.is_ok_and(|voice| voice.talk == rig_voice::Talk::Toggle);
    let voice = move |tell: Box<dyn Fn(Heard) + Send>| {
        let settings = Settings::read(&file).get::<VoiceSettings>("voice");
        let settings = settings.map_err(|why| why.to_string())?;
        let calls = Calls::new(&settings, &root, &rig_reqwest::shared(), move |event| {
            tell(match event {
                Event::Listens(open) => Heard::Listens(open),
                Event::Said { call, text } => Heard::Said { call, text },
                Event::Over(call) => Heard::Over(call),
                Event::Quiet(call) => Heard::Quiet(call),
                Event::Problem(why) => Heard::Problem(why),
            });
        })?;
        Ok(Box::new(Spoken(calls)) as Box<dyn Voice>)
    };
    let ended = companion::run(&home, toggles, voice);
    ended.unwrap_or_else(|| fail("there is no desktop here that can show the fox"))
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rig-companion: only Linux has it yet");
}

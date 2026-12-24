//! Bounded actuation: the only code that presses anything.
//!
//! Every press goes through [`Actuator::pressed`], which arms the [`HoldMachine`] deadline
//! *before* the first key goes down and releases in reverse order on every way out. The only
//! way to let time pass is [`Control::wait`], which also listens for revocation, so there is no
//! sleep during which a stop, takeover or parent death could go unnoticed. And
//! [`Control::aim`] asks right before the first input of an act, and every [`AIM_EVERY`]
//! characters of a text, whether the desktop is still the one the act was judged on.

use rig_companion_proto::HOLD_DEFAULT_MS;
use rig_companion_proto::safety::{HoldMachine, HoldPhase};
use rig_companion_proto::seat::{MouseButton, RefusalCode, ScrollDir};

use crate::keymap::{Chord, KeyStroke, KeymapState, modifier_mask};

/// Characters typed between two looks at where they go.
pub const AIM_EVERY: usize = 32;

/// Raw virtual input. Implemented by the Wayland devices and by a recorder in tests.
pub trait RawInput {
    /// Presses or releases an evdev key.
    fn key(&mut self, code: u32, down: bool) -> Result<(), String>;
    /// Sets the depressed modifier mask.
    fn modifiers(&mut self, mask: u32) -> Result<(), String>;
    /// Presses or releases an evdev button.
    fn button(&mut self, code: u32, down: bool) -> Result<(), String>;
    /// Moves the pointer to a global logical position.
    fn motion(&mut self, at: [f32; 2]) -> Result<(), String>;
    /// One wheel notch.
    fn notch(&mut self, direction: ScrollDir) -> Result<(), String>;
    /// Uploads a keymap.
    fn keymap(&mut self, text: &str) -> Result<(), String>;
}

/// Why an act must stop now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interrupt {
    /// `Disarm`, or never armed.
    Disarmed,
    /// `Cancel` for this request.
    Cancelled,
    /// Armed for another epoch.
    Epoch,
    /// Physical takeover.
    TakenOver,
    /// Shutdown, stdin EOF or a signal.
    Quit,
}

/// Time and revocation, as one capability.
pub trait Control {
    /// `CLOCK_MONOTONIC` milliseconds.
    fn now_ms(&self) -> u64;
    /// Waits until `until_ms`, returning at once when the act is revoked. A past time still
    /// checks.
    fn wait(&mut self, until_ms: u64) -> Result<(), Interrupt>;
    /// Refuses unless the windows and the focus are still those the act was judged on.
    fn aim(&mut self) -> Result<(), ActError>;
}

/// Why an act did not finish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActError {
    /// Revoked; everything held was released.
    Interrupted(Interrupt),
    /// Refused before or during the act; everything held was released.
    Refused(RefusalCode, String),
    /// The compositor connection failed while something may be held.
    HeldUnknown(String),
}

impl From<Interrupt> for ActError {
    fn from(why: Interrupt) -> Self {
        Self::Interrupted(why)
    }
}

/// `BTN_LEFT`, `BTN_RIGHT`, `BTN_MIDDLE`.
pub fn button_code(button: MouseButton) -> u32 {
    match button {
        MouseButton::Left => 0x110,
        MouseButton::Right => 0x111,
        MouseButton::Middle => 0x112,
    }
}

/// Owns the virtual devices and whatever they hold. Dropping it, as unwinding does, releases.
pub struct Actuator<I: RawInput> {
    input: I,
    hold: HoldMachine,
    /// Pressed codes in press order; `true` for buttons.
    down: Vec<(u32, bool)>,
    keymap: KeymapState,
    /// Presses begun, ever.
    presses: usize,
}

impl<I: RawInput> Actuator<I> {
    /// Takes over `input` with nothing held.
    pub fn new(input: I) -> Self {
        Self {
            input,
            hold: HoldMachine::default(),
            down: Vec::new(),
            keymap: KeymapState::new(),
            presses: 0,
        }
    }

    /// How many presses this actuator began, whether or not their act finished.
    pub fn presses(&self) -> usize {
        self.presses
    }

    /// Whether nothing is held, for certain.
    pub fn is_clear(&self) -> bool {
        self.down.is_empty() && self.hold.phase == HoldPhase::Free
    }

    /// Releases whatever is held, newest first.
    pub fn release_all(&mut self) -> Result<(), ActError> {
        let (input, down) = (&mut self.input, &mut self.down);
        let mut why = None;
        let released = self.hold.release_all(|_, _| {
            // Every release is tried even when an earlier one failed.
            let mut mods = down.iter().fold(0, |m, &(code, button)| {
                if button { m } else { m | modifier_mask(code) }
            });
            for (code, button) in std::mem::take(down).into_iter().rev() {
                let sent = if button {
                    input.button(code, false)
                } else {
                    let mask = modifier_mask(code);
                    mods &= !mask;
                    let sent = input.key(code, false);
                    if mask == 0 {
                        sent
                    } else {
                        sent.and(input.modifiers(mods))
                    }
                };
                if let Err(error) = sent {
                    why.get_or_insert(error);
                }
            }
            if why.is_some() { Err(()) } else { Ok(()) }
        });
        released.map_err(|()| {
            ActError::HeldUnknown(why.unwrap_or_else(|| "hold state is unknown".to_owned()))
        })
    }

    /// Presses `keys` then `buttons`, runs `body`, and releases in reverse whatever happens.
    /// `body` that outlives the deadline is refused; its press still ends.
    fn pressed(
        &mut self,
        ctl: &mut dyn Control,
        chord: Option<&Chord>,
        buttons: &[u32],
        hold_ms: u32,
        body: impl FnOnce(&mut I, &mut dyn Control, u64) -> Result<(), ActError>,
    ) -> Result<(), ActError> {
        // Revocation that arrived before the press wins over the press.
        ctl.wait(ctl.now_ms())?;
        let names = chord.map(|c| c.names.clone()).unwrap_or_default();
        let ids = buttons.iter().map(|b| (b & 0xFF) as u8).collect();
        let deadline = self
            .hold
            .begin(ctl.now_ms(), hold_ms, names, ids)
            .map_err(|code| ActError::Refused(code, format!("hold of {hold_ms} ms refused")))?;
        self.presses += 1;
        let done = self
            .press(chord, buttons)
            .map_err(ActError::HeldUnknown)
            .and_then(|()| body(&mut self.input, ctl, deadline));
        self.release_all()?;
        done
    }

    fn press(&mut self, chord: Option<&Chord>, buttons: &[u32]) -> Result<(), String> {
        let mut mods = 0;
        for &code in chord.map(|c| c.codes.as_slice()).unwrap_or_default() {
            // Recorded first: a failed press may still have reached the compositor.
            self.down.push((code, false));
            self.input.key(code, true)?;
            let mask = modifier_mask(code);
            if mask != 0 {
                mods |= mask;
                self.input.modifiers(mods)?;
            }
        }
        for &code in buttons {
            self.down.push((code, true));
            self.input.button(code, true)?;
        }
        Ok(())
    }

    fn ready_keymap(&mut self) -> Result<(), ActError> {
        if self.keymap.needs_upload() {
            self.input
                .keymap(&self.keymap.render_xkb_keymap())
                .map_err(ActError::HeldUnknown)?;
            self.keymap.mark_uploaded();
        }
        Ok(())
    }

    /// Moves the pointer.
    pub fn motion(&mut self, ctl: &mut dyn Control, at: [f32; 2]) -> Result<(), ActError> {
        // Every pointer act begins here. Not again after it: moving may rightly change the focus.
        ctl.aim()?;
        ctl.wait(ctl.now_ms())?;
        self.input.motion(at).map_err(ActError::HeldUnknown)
    }

    /// Holds a chord, and a button at a place, until exactly `hold_ms` passed.
    pub fn hold(
        &mut self,
        ctl: &mut dyn Control,
        chord: Option<&Chord>,
        button: Option<(MouseButton, [f32; 2])>,
        hold_ms: u32,
    ) -> Result<(), ActError> {
        if chord.is_some() {
            self.ready_keymap()?;
        }
        match button {
            Some((_, at)) => {
                self.motion(ctl, at)?;
                ctl.wait(ctl.now_ms() + 12)?;
            }
            None => ctl.aim()?,
        }
        let buttons: Vec<u32> = button.map(|(button, _)| button_code(button)).into_iter().collect();
        self.pressed(ctl, chord, &buttons, hold_ms, |_, ctl, deadline| {
            Ok(ctl.wait(deadline)?)
        })
    }

    /// Taps a chord.
    pub fn tap(&mut self, ctl: &mut dyn Control, chord: &Chord) -> Result<(), ActError> {
        self.ready_keymap()?;
        ctl.aim()?;
        self.pressed(ctl, Some(chord), &[], HOLD_DEFAULT_MS, |_, ctl, _| {
            Ok(ctl.wait(ctl.now_ms() + 12)?)
        })
    }

    /// Clicks `button` at `at`, `clicks` times.
    pub fn click(
        &mut self,
        ctl: &mut dyn Control,
        at: [f32; 2],
        button: MouseButton,
        clicks: u8,
    ) -> Result<(), ActError> {
        self.motion(ctl, at)?;
        for n in 0..clicks {
            ctl.wait(ctl.now_ms() + if n == 0 { 12 } else { 45 })?;
            self.pressed(
                ctl,
                None,
                &[button_code(button)],
                HOLD_DEFAULT_MS,
                |_, ctl, _| Ok(ctl.wait(ctl.now_ms() + 18)?),
            )?;
        }
        Ok(())
    }

    /// Drags with `button` from `from` to `to` within the default hold.
    pub fn drag(
        &mut self,
        ctl: &mut dyn Control,
        from: [f32; 2],
        to: [f32; 2],
        button: MouseButton,
    ) -> Result<(), ActError> {
        self.motion(ctl, from)?;
        ctl.wait(ctl.now_ms() + 15)?;
        self.pressed(
            ctl,
            None,
            &[button_code(button)],
            HOLD_DEFAULT_MS,
            |input, ctl, deadline| {
                const STEPS: u8 = 10;
                for step in 1..=STEPS {
                    ctl.wait(ctl.now_ms() + 16)?;
                    if ctl.now_ms() >= deadline {
                        return Err(ActError::Refused(
                            RefusalCode::HoldTooLong,
                            "the drag outlived its hold deadline and was released early".to_owned(),
                        ));
                    }
                    let t = f32::from(step) / f32::from(STEPS);
                    let at = [0, 1].map(|i| from[i] + (to[i] - from[i]) * t);
                    input.motion(at).map_err(ActError::HeldUnknown)?;
                }
                Ok(ctl.wait((ctl.now_ms() + 30).min(deadline))?)
            },
        )
    }

    /// Scrolls `amount` notches at `at`.
    pub fn scroll(
        &mut self,
        ctl: &mut dyn Control,
        at: [f32; 2],
        direction: ScrollDir,
        amount: u32,
    ) -> Result<(), ActError> {
        self.motion(ctl, at)?;
        for _ in 0..amount {
            ctl.wait(ctl.now_ms() + 10)?;
            self.input.notch(direction).map_err(ActError::HeldUnknown)?;
        }
        Ok(())
    }

    /// Types `text`, one bounded stroke at a time.
    pub fn type_text(&mut self, ctl: &mut dyn Control, text: &str) -> Result<(), ActError> {
        let chars = KeymapState::validate_text(text)
            .map_err(|why| ActError::Refused(RefusalCode::Policy, why))?;
        let mut rest = chars.as_slice();
        let mut typed = 0;
        while !rest.is_empty() {
            let (len, strokes) = self.keymap.plan(rest);
            let upload = self.keymap.needs_upload();
            self.ready_keymap()?;
            if upload {
                ctl.wait(ctl.now_ms() + 25)?;
            }
            for KeyStroke { evdev, mods } in strokes {
                if typed % AIM_EVERY == 0 {
                    ctl.aim().map_err(|error| match error {
                        ActError::Refused(code, why) if typed > 0 => {
                            let total = chars.len();
                            ActError::Refused(code, format!("{why}; {typed} of {total} characters were typed"))
                        }
                        error => error,
                    })?;
                }
                typed += 1;
                let mut codes = vec![evdev];
                if mods != 0 {
                    codes.insert(0, 42);
                }
                let chord = Chord {
                    codes,
                    mods,
                    names: Vec::new(),
                };
                self.pressed(ctl, Some(&chord), &[], HOLD_DEFAULT_MS, |_, _, _| Ok(()))?;
                ctl.wait(ctl.now_ms() + 6)?;
            }
            rest = rest.get(len.max(1)..).unwrap_or_default();
        }
        Ok(())
    }
}

impl<I: RawInput> Drop for Actuator<I> {
    fn drop(&mut self) {
        let _ = self.release_all();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::rc::Rc;

    use super::*;
    use crate::keymap::resolve_keys;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Ev {
        Down(u32),
        Up(u32),
        Mods(u32),
    }

    #[derive(Clone, Default)]
    struct Recorder(Rc<RefCell<Vec<Ev>>>);

    impl Recorder {
        fn log(&mut self, code: u32, down: bool) -> Result<(), String> {
            let ev = if down { Ev::Down(code) } else { Ev::Up(code) };
            self.0.borrow_mut().push(ev);
            Ok(())
        }

        /// Replays the log: releases must be strictly LIFO; returns what is still held.
        fn held(&self) -> (Vec<u32>, u32) {
            let (mut held, mut mods) = (Vec::new(), 0);
            for ev in self.0.borrow().iter() {
                match *ev {
                    Ev::Down(code) => held.push(code),
                    Ev::Up(code) => assert_eq!(held.pop(), Some(code), "not in reverse order"),
                    Ev::Mods(mask) => mods = mask,
                }
            }
            (held, mods)
        }
    }

    impl RawInput for Recorder {
        fn key(&mut self, code: u32, down: bool) -> Result<(), String> {
            self.log(code, down)
        }
        fn modifiers(&mut self, mask: u32) -> Result<(), String> {
            self.0.borrow_mut().push(Ev::Mods(mask));
            Ok(())
        }
        fn button(&mut self, code: u32, down: bool) -> Result<(), String> {
            self.log(code, down)
        }
        fn motion(&mut self, _: [f32; 2]) -> Result<(), String> {
            Ok(())
        }
        fn notch(&mut self, _: ScrollDir) -> Result<(), String> {
            Ok(())
        }
        fn keymap(&mut self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    /// A virtual clock that revokes (or panics) at the `at`-th wait.
    struct Script {
        now: u64,
        waits: usize,
        at: usize,
        what: Option<Interrupt>,
        longest_wait: u64,
    }

    /// Counts what was pressed before each look, and refuses at the `at`-th.
    struct Lookout {
        log: Recorder,
        looks: Vec<usize>,
        at: usize,
    }

    impl Control for Lookout {
        fn now_ms(&self) -> u64 {
            0
        }
        fn wait(&mut self, _: u64) -> Result<(), Interrupt> {
            Ok(())
        }
        fn aim(&mut self) -> Result<(), ActError> {
            if self.looks.len() == self.at {
                return Err(ActError::Refused(RefusalCode::StaleTopology, "moved".to_owned()));
            }
            let log = self.log.0.borrow();
            self.looks.push(log.iter().filter(|ev| matches!(ev, Ev::Down(_))).count());
            Ok(())
        }
    }

    impl Control for Script {
        fn now_ms(&self) -> u64 {
            self.now
        }
        fn wait(&mut self, until: u64) -> Result<(), Interrupt> {
            self.waits += 1;
            if self.waits > self.at {
                match self.what {
                    Some(why) => return Err(why),
                    None => panic!("planted"),
                }
            }
            self.longest_wait = self.longest_wait.max(until.saturating_sub(self.now));
            self.now = self.now.max(until);
            Ok(())
        }
        fn aim(&mut self) -> Result<(), ActError> {
            Ok(())
        }
    }

    fn run(verb: usize, act: &mut Actuator<Recorder>, ctl: &mut Script) -> Result<(), ActError> {
        let chord = resolve_keys(&["ctrl".into(), "shift".into(), "t".into()]).unwrap();
        let (a, b, left) = ([10.0, 10.0], [90.0, 50.0], MouseButton::Left);
        match verb {
            0 => act.motion(ctl, a),
            1 => act.click(ctl, a, left, 3),
            2 => act.drag(ctl, a, b, left),
            3 => act.scroll(ctl, a, ScrollDir::Down, 4),
            4 => act.type_text(ctl, "Hé\n世"),
            5 => act.tap(ctl, &chord),
            _ => act.hold(ctl, Some(&chord), Some((left, a)), 1000),
        }
    }

    #[test]
    fn every_act_looks_before_its_first_press_and_a_text_every_32_characters() {
        let chord = resolve_keys(&["a".into()]).unwrap();
        let (a, left) = ([10.0, 10.0], MouseButton::Left);
        let text = "x".repeat(70);
        let run = |verb: usize, at: usize| {
            let log = Recorder::default();
            let mut act = Actuator::new(log.clone());
            let mut ctl = Lookout { log: log.clone(), looks: Vec::new(), at };
            let done = match verb {
                0 => act.click(&mut ctl, a, left, 3),
                1 => act.drag(&mut ctl, a, a, left),
                2 => act.scroll(&mut ctl, a, ScrollDir::Down, 2),
                3 => act.tap(&mut ctl, &chord),
                4 => act.hold(&mut ctl, Some(&chord), None, 10),
                5 => act.hold(&mut ctl, None, Some((left, a)), 10),
                _ => act.type_text(&mut ctl, &text),
            };
            assert!(act.is_clear());
            (done, ctl.looks, act.presses())
        };
        for verb in 0..6 {
            let (done, looks, _) = run(verb, 9);
            assert_eq!((done, looks), (Ok(()), vec![0]), "verb {verb}");
            let (done, _, pressed) = run(verb, 0);
            assert!(done.is_err() && pressed == 0, "verb {verb} pressed before it looked");
        }
        let (done, looks, _) = run(6, 9);
        assert_eq!((done, looks), (Ok(()), vec![0, 32, 64]));
        let (done, _, pressed) = run(6, 1);
        assert_eq!(pressed, 32);
        assert!(matches!(done, Err(ActError::Refused(RefusalCode::StaleTopology, why)) if why.contains("32 of 70")));
    }

    /// Small-scope exhaustion: every verb, revoked for every reason (or panicking) at every
    /// point time can pass. Nothing may stay held and releases are LIFO.
    #[test]
    fn nothing_stays_held_wherever_an_act_is_cut() {
        let reasons = [
            Some(Interrupt::Disarmed),
            Some(Interrupt::Cancelled),
            Some(Interrupt::Epoch),
            Some(Interrupt::TakenOver),
            Some(Interrupt::Quit),
            None,
        ];
        let mut cuts = 0;
        for verb in 0..7 {
            for what in reasons {
                for at in 0.. {
                    let log = Recorder::default();
                    let mut act = Actuator::new(log.clone());
                    let mut ctl = Script {
                        now: 1000,
                        waits: 0,
                        at,
                        what,
                        longest_wait: 0,
                    };
                    let ran = catch_unwind(AssertUnwindSafe(|| {
                        let result = run(verb, &mut act, &mut ctl);
                        assert!(act.is_clear());
                        result
                    }));
                    drop(act);
                    assert_eq!(log.held(), (vec![], 0), "verb {verb} cut at {at} {what:?}");
                    assert!(ctl.longest_wait <= 1000);
                    match (ran, what) {
                        (Ok(Ok(())), _) => break,
                        (Ok(Err(e)), Some(why)) => assert_eq!(e, ActError::Interrupted(why)),
                        (Err(_), None) => {}
                        other => panic!("unexpected {other:?}"),
                    }
                    cuts += 1;
                }
            }
        }
        assert!(cuts > 150, "only {cuts} cuts explored");
    }

    #[test]
    fn a_hold_over_the_cap_presses_nothing() {
        let log = Recorder::default();
        let mut act = Actuator::new(log.clone());
        let mut ctl = Script {
            now: 0,
            waits: 0,
            at: 99,
            what: None,
            longest_wait: 0,
        };
        let shift = resolve_keys(&["Shift_L".into()]).unwrap();
        let refused = act.hold(&mut ctl, Some(&shift), None, 1001);
        assert!(matches!(refused, Err(ActError::Refused(RefusalCode::HoldTooLong, _))));
        assert!(log.0.borrow().is_empty());
    }

    #[test]
    fn a_drag_that_overruns_its_deadline_is_released_and_reported() {
        struct Slow(u64);
        impl Control for Slow {
            fn now_ms(&self) -> u64 {
                self.0
            }
            fn wait(&mut self, until: u64) -> Result<(), Interrupt> {
                self.0 = until + 60;
                Ok(())
            }
            fn aim(&mut self) -> Result<(), ActError> {
                Ok(())
            }
        }
        let log = Recorder::default();
        let mut act = Actuator::new(log.clone());
        let result = act.drag(&mut Slow(0), [0.0; 2], [9.0; 2], MouseButton::Left);
        assert!(matches!(result, Err(ActError::Refused(RefusalCode::HoldTooLong, _))));
        assert_eq!(log.held().0, Vec::<u32>::new());
    }
}

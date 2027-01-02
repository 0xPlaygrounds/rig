//! Her body and her feelings: what she does in a mood, when she is touched and by herself, as
//! pictures in her own pixels. `toy::body` puts them on the screen.
//!
//! She says after each picture when the next one is due, and at rest that is never: asleep she is one
//! still picture, and awake she blinks now and then.

use rig_ink::{BLACK, Build, Canvas, Colour, Eyes, Genome, LINE, Pose, REST, draw};

use crate::fox::Mood;
use crate::sense::Senses;

/// The side of one of her own pixels, in logical ones.
pub const CELL: usize = 2;
/// What she is drawn on, in her own pixels, with room to hop and for what is beside her head. Her
/// own canvas is at [`AT`] in it, and its middle is the middle of her window.
pub const STAGE: [usize; 2] = [84, 72];
const AT: [i32; 2] = [13, 14];
/// The row of her own canvas that is just below her feet, and the column of her middle.
const FEET: i32 = 41;
const MIDDLE: i32 = 26;
/// How far her feet are below the middle of her window, in logical pixels.
#[cfg(target_os = "linux")]
pub const GROUND: f64 = ((AT[1] + FEET) * CELL as i32 - (STAGE[1] * CELL / 2) as i32) as f64;

/// How often a picture comes while she moves, in seconds.
const QUICK: f64 = 0.05;
/// The shortest she ever asks for, so that she never has the app run without a pause.
const LEAST: f64 = 0.01;
/// How long a tail's swish and a blink are.
const SWISH: f64 = 0.9;
const BLINK: f64 = 0.13;
/// How long one fox takes to become another.
const CHANGE: f64 = 0.55;
/// How long what she says by herself stays, and how long until she says something again.
const SAYS: f64 = 4.5;
const QUIET: f64 = 600.0;
/// How much stroking it takes until she likes it, in her own pixels.
const STROKES: f64 = 22.0;
/// The one warm colour there is.
const WARM: Colour = [240, 138, 75];

/// Whether the microphone is open to whoever she is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Talk {
    #[default]
    None,
    /// As long as she or the key is held.
    Held,
    /// Until the call is ended.
    #[allow(dead_code, reason = "a call without hands says so")]
    Open,
}

/// What a hand does to her.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hand {
    #[default]
    None,
    Down,
    Carries,
}

/// All that she reacts to.
#[derive(Clone, Debug, PartialEq)]
pub struct Around {
    pub mood: Mood,
    pub talk: Talk,
    /// Whether the session she is for can be reached.
    pub reached: bool,
    /// She waits for the person to choose somebody.
    pub waits: bool,
    /// Something is written beside her.
    pub beside: bool,
    pub hand: Hand,
    /// How far she was stroked since the last time, in logical pixels.
    pub stroked: f64,
    /// Where the mouse is from her, to the right and down, as -1, 0 or 1.
    pub mouse: [i32; 2],
    pub senses: Senses,
}

impl Default for Around {
    fn default() -> Self {
        Self {
            mood: Mood::Resting,
            talk: Talk::None,
            reached: true,
            waits: false,
            beside: false,
            hand: Hand::None,
            stroked: 0.0,
            mouse: [0; 2],
            senses: Senses::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Heart {
    at: [f64; 2],
    until: f64,
}

/// What is over her head or beside it, by which a mood is known without its colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Sign {
    #[default]
    None,
    /// So many dots, of someone who thinks.
    Dots(i32),
    /// Of something that is paused.
    Bars,
    Sleeps,
    /// Of a choice that is the person's.
    Asks,
}

/// One picture of her, before it is drawn.
#[derive(Clone, Debug, Default, PartialEq)]
struct Scene {
    pose: Pose,
    /// How far she is off the ground and to the side.
    lift: i32,
    aside: i32,
    /// How much taller than her own height she is, as a part of it.
    squash: f64,
    sign: Sign,
    /// How many arcs there are at each side of her head.
    arcs: i32,
    /// The paw that is up: the left one below zero, the right one above.
    paw: i32,
    faint: bool,
    hearts: Vec<[i32; 2]>,
}

pub struct Figure {
    genome: Genome,
    build: Build,
    /// Who comes next, and since when.
    next: Option<(Genome, f64)>,
    now: f64,
    mood: Mood,
    since: f64,
    hand: Hand,
    senses: Senses,
    /// When something last happened to her.
    stirred: f64,
    height: f64,
    rise: f64,
    squash: f64,
    spring: f64,
    stroked: f64,
    /// Until when she loves it, is dizzy, and twitches an ear.
    loves: f64,
    dizzy: f64,
    twitch: f64,
    blink: f64,
    swish: f64,
    hearts: Vec<Heart>,
    says: Option<(String, f64)>,
    said: f64,
    chance: u32,
    scene: Scene,
}

impl Figure {
    pub fn new(genome: Genome, now: f64) -> Self {
        Self {
            build: genome.build(),
            genome,
            next: None,
            now,
            mood: Mood::Resting,
            since: now,
            hand: Hand::None,
            senses: Senses::default(),
            stirred: now,
            height: 0.0,
            rise: 0.0,
            squash: 0.0,
            spring: 0.0,
            stroked: 0.0,
            loves: now,
            dizzy: now,
            twitch: now,
            blink: now + 4.0,
            swish: now + 9.0,
            hearts: Vec::new(),
            says: None,
            said: f64::NEG_INFINITY,
            chance: 33,
            scene: Scene::default(),
        }
    }

    /// Has her become the fox `genome`, which takes a moment.
    pub fn become_fox(&mut self, genome: &Genome, now: f64) {
        let to = self.next.as_ref().map_or(&self.genome, |(next, _)| next);
        if to != genome {
            self.next = Some((genome.clone(), now));
            self.stirred = now;
        }
    }

    /// Where she is in her window of this size, awake or asleep, in logical pixels: left, top, right
    /// and bottom.
    pub fn bounds(&self, window: [f32; 2]) -> [f32; 4] {
        let mut all = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        for asleep in [false, true] {
            let pose = Pose {
                asleep,
                ..Pose::default()
            };
            let canvas = draw(&self.build, &pose);
            let wide = canvas.size[0];
            for (at, pixel) in canvas.pixels.iter().enumerate() {
                if pixel.is_some() {
                    let (x, y) = ((at % wide) as i32, (at / wide) as i32);
                    let [left, top, right, bottom] = all;
                    all = [left.min(x), top.min(y), right.max(x), bottom.max(y)];
                }
            }
        }
        let [left, top, right, bottom] = all;
        let place = |at: [i32; 2]| {
            let sides = [
                (at[0], window[0], STAGE[0], AT[0]),
                (at[1], window[1], STAGE[1], AT[1]),
            ];
            sides.map(|(at, window, stage, from)| {
                (window - (stage * CELL) as f32) / 2.0 + ((at + from) * CELL as i32) as f32
            })
        };
        let ([left, top], [right, bottom]) = (place([left, top]), place([right + 1, bottom + 1]));
        [left, top, right, bottom]
    }

    /// What she says by herself now.
    pub fn says(&self) -> Option<&str> {
        self.says.as_ref().map(|(says, _)| says.as_str())
    }

    fn chance(&mut self, from: f64, to: f64) -> f64 {
        self.chance ^= self.chance << 13;
        self.chance ^= self.chance >> 17;
        self.chance ^= self.chance << 5;
        from + (to - from) * f64::from(self.chance) / f64::from(u32::MAX)
    }

    fn hops(&mut self, by: f64) {
        if self.height <= 0.0 {
            self.rise = by * 22.0 * self.build.bounce.min(1.2);
        }
    }

    fn hearts(&mut self, count: usize) {
        for _ in 0..count {
            let at = [self.chance(-11.0, 11.0), self.chance(-30.0, -18.0)];
            let until = self.now + self.chance(0.8, 1.4);
            self.hearts.push(Heart { at, until });
        }
    }

    /// Takes in what is around her at `now`, in seconds. How long until she looks different, if she
    /// will without anything happening.
    pub fn lives(&mut self, now: f64, around: &Around) -> Option<f64> {
        let passed = (now - self.now).max(0.0);
        self.now = now;
        if self.mood != around.mood {
            (self.mood, self.since, self.stirred) = (around.mood, now, now);
        }
        self.feels_hand(around, passed);
        self.feels_computer(around);
        self.moves(passed.min(0.1));
        if let Some((next, since)) = &self.next
            && now - since >= CHANGE / 2.0
            && self.genome != *next
        {
            self.genome = next.clone();
            self.build = self.genome.build();
        }
        if self
            .next
            .as_ref()
            .is_some_and(|(_, since)| now - since >= CHANGE)
        {
            self.next = None;
            (self.spring, self.twitch) = (3.0, now + 0.3);
            self.says = Some((self.genome.name.clone(), now + SAYS / 2.0));
        }
        self.says.take_if(|(_, until)| *until <= now);

        let asleep = self.sleeps(around);
        if now >= self.blink + BLINK {
            self.blink = now + self.chance(4.0, 9.0);
        }
        if now >= self.swish + SWISH {
            let rarely = if self.senses.on_battery() { 3.0 } else { 1.0 };
            self.swish = now + self.chance(14.0, 30.0) * rarely / self.build.wag;
        }
        self.scene = self.scene(around, asleep);
        self.due(around, asleep)
    }

    /// Whether nothing happened for so long that she sleeps.
    fn sleeps(&self, around: &Around) -> bool {
        self.now - self.stirred > self.build.sleep * 10.0
            && around.mood == Mood::Resting
            && around.talk == Talk::None
            && around.reached
            && !around.beside
            && around.hand == Hand::None
            && !self.senses.busy()
    }

    fn is_lively(&self) -> bool {
        self.now < self.loves.max(self.dizzy).max(self.twitch)
            || self.height > 0.0
            || self.rise != 0.0
            || self.squash != 0.0
            || self.next.is_some()
            || !self.hearts.is_empty()
    }

    /// How long until the next picture of her.
    fn due(&self, around: &Around, asleep: bool) -> Option<f64> {
        if self.is_lively() || around.hand == Hand::Carries {
            return Some(QUICK);
        }
        let until = |when: f64| (when - self.now).max(LEAST);
        let says = self.says.as_ref().map(|(_, when)| until(*when));
        if asleep {
            return says;
        }
        let every = every(self.mood);
        let step = (every > 0.0).then(|| every - (self.now - self.since) % every);
        // At the very end of a step what is left of it can round to nothing.
        let step = step.map(|left| left.max(LEAST));
        let blink = match self.now >= self.blink {
            true => until(self.blink + BLINK),
            false => until(self.blink),
        };
        let resting = around.mood == Mood::Resting && around.talk == Talk::None;
        let swish = match self.now >= self.swish {
            true => 0.09,
            false => until(self.swish),
        };
        let sleep = until(self.stirred + self.build.sleep * 10.0);
        let sleep = (sleep > LEAST).then_some(sleep);
        let own = [Some(swish), sleep.map(|sleep| sleep + LEAST)];
        let own = own.into_iter().flatten().filter(|_| resting);
        let all = own.chain([blink]).chain(step).chain(says);
        all.reduce(f64::min)
    }

    fn feels_hand(&mut self, around: &Around, passed: f64) {
        let (had, has) = (std::mem::replace(&mut self.hand, around.hand), around.hand);
        if had != has || around.stroked > 0.0 || around.talk != Talk::None || around.beside {
            self.stirred = self.now;
        }
        match (had, has) {
            (Hand::None, Hand::Down) => self.spring = -7.0,
            (Hand::Down, Hand::None) => {
                self.hops(1.6);
                self.twitch = self.now + 0.15;
            }
            (Hand::Carries, Hand::None) => {
                self.spring = -6.0;
                self.dizzy = self.now + 0.5;
            }
            _ => {}
        }
        self.stroked = (self.stroked - passed * 16.0).max(0.0);
        self.stroked = (self.stroked + around.stroked / CELL as f64).min(60.0);
        if self.stroked > STROKES {
            if self.now >= self.loves {
                self.hearts(2);
                if self.now - self.said > QUIET / 10.0 {
                    self.tells(around);
                }
            } else if self.hearts.len() < 4 && self.chance(0.0, 1.0) < passed * 2.2 {
                self.hearts(1);
            }
            self.loves = self.now + 1.2;
        }
    }

    /// Reacts to what changed in the computer since she last looked.
    fn feels_computer(&mut self, around: &Around) {
        if self.senses == around.senses {
            return;
        }
        let was = std::mem::replace(&mut self.senses, around.senses.clone());
        let Some(says) = self.senses.news(&was) else {
            return;
        };
        if self.senses.has_power(&was) {
            self.hops(1.6);
            self.loves = self.now + 0.8;
        }
        let urgent = self.senses.is_urgent(&was);
        if around.mood == Mood::Resting
            && !around.beside
            && (urgent || self.now - self.said > QUIET)
        {
            self.stirred = self.now;
            self.says = Some((says, self.now + SAYS));
            self.said = self.now;
        }
    }

    /// Says how the computer is.
    fn tells(&mut self, around: &Around) {
        if around.beside {
            return;
        }
        let all = self.senses.report();
        let at = self.chance(0.0, all.len() as f64) as usize;
        if let Some(says) = all.get(at.min(all.len().saturating_sub(1))) {
            self.says = Some((says.clone(), self.now + SAYS));
            self.said = self.now;
        }
    }

    /// A spring for squashing, gravity for hops, and hearts that rise.
    fn moves(&mut self, passed: f64) {
        let steps = (passed / 0.01).ceil().max(1.0);
        let by = passed / steps;
        for _ in 0..steps as usize {
            self.spring += (-self.squash * 220.0 - self.spring * 13.0) * by;
            self.squash = (self.squash + self.spring * by).clamp(-0.3, 0.25);
            if self.height > 0.0 || self.rise > 0.0 {
                self.height += self.rise * by;
                self.rise -= 190.0 * by;
                if self.height <= 0.0 {
                    self.spring = (self.rise / 11.0).clamp(-9.0, -2.0);
                    (self.height, self.rise) = (0.0, 0.0);
                }
            }
        }
        if self.squash.abs() < 0.012 && self.spring.abs() < 0.3 {
            (self.squash, self.spring) = (0.0, 0.0);
        }
        for heart in &mut self.hearts {
            heart.at[1] -= 8.0 * passed;
        }
        let now = self.now;
        self.hearts.retain(|heart| heart.until > now);
    }

    fn scene(&self, around: &Around, asleep: bool) -> Scene {
        let now = self.now;
        let loves = now < self.loves;
        let long = now - self.since;
        let every = every(self.mood);
        let step = if every > 0.0 {
            (long / every) as i32
        } else {
            0
        };
        let turn = step.rem_euclid(4);
        let mut pose = Pose {
            look: around.mouse.map(|side| f64::from(side) * 0.9),
            asleep,
            twitch: now < self.twitch,
            blush: loves,
            hot: self.senses.hot(),
            ..Pose::default()
        };
        let mut scene = Scene::default();
        if loves {
            (pose.wag, pose.energy, pose.drop) = (now * 12.0 * self.build.wag, 0.9, 0.45);
            pose.time = now % 60.0;
        } else if now >= self.swish && around.mood == Mood::Resting && !asleep {
            (pose.wag, pose.energy) = ((now - self.swish) * 7.0, 0.8);
        }
        match self.mood {
            Mood::Resting => {}
            Mood::Looking => {
                let right = match turn {
                    0 => -0.9,
                    2 => 0.9,
                    _ => 0.0,
                };
                pose.look = [right, 0.0];
                pose.eyes = Eyes::Wide;
            }
            Mood::Acting => {
                scene.paw = if turn % 2 == 0 { -1 } else { 1 };
                pose.look[1] = if turn % 2 == 0 { 0.9 } else { 0.0 };
                (pose.wag, pose.energy) = (f64::from(step) * 1.3, 1.0);
            }
            Mood::Thinking => {
                pose.look = [0.5, -0.9];
                pose.twitch |= turn == 3;
                scene.sign = Sign::Dots(if turn == 0 { 3 } else { turn });
            }
            Mood::Stopped => {
                (pose.drop, pose.eyes) = (1.0, Eyes::Half);
                scene.sign = Sign::Bars;
            }
            Mood::Listening => (pose.perk, pose.eyes) = (2, Eyes::Wide),
        }
        scene.arcs = match around.talk {
            Talk::Open => 2,
            Talk::Held => 1,
            Talk::None => i32::from(self.mood == Mood::Listening),
        };
        if self.senses.low() && pose.eyes == Eyes::Open {
            (pose.eyes, pose.drop) = (Eyes::Half, pose.drop.max(0.6));
        }
        if now >= self.blink && self.mood != Mood::Stopped {
            pose.eyes = Eyes::Shut;
        }
        if loves {
            pose.eyes = Eyes::Happy;
        }
        if !around.reached {
            scene.faint = true;
            pose.drop = pose.drop.max(0.6);
        }
        if now < self.dizzy {
            scene.aside = ((now * 26.0).sin() * 1.6).round() as i32;
        }
        if around.hand == Hand::Carries {
            (pose.eyes, pose.drop) = (Eyes::Wide, 1.0);
            scene.aside = ((now * 9.0).sin() * 1.2).round() as i32;
        }
        if asleep {
            scene.sign = Sign::Sleeps;
        }
        if around.waits && scene.sign != Sign::Bars {
            scene.sign = Sign::Asks;
        }
        scene.pose = pose;
        scene.lift = self.height.round().min(12.0) as i32;
        scene.squash = match &self.next {
            // Down to a line, and up again from it as the other one.
            Some((_, since)) => ((now - since) / CHANGE * 2.0 - 1.0).abs() * 0.92 - 0.92,
            None => self.squash,
        };
        let hearts = self.hearts.iter();
        scene.hearts = hearts
            .map(|heart| heart.at.map(|at| at.round() as i32))
            .collect();
        scene
    }

    /// Whether she looks other than at `last`, which then is as she looks now.
    pub fn is_new(&self, last: &mut Option<Picture>) -> bool {
        let now = Picture(self.scene.clone(), self.genome.clone());
        if last.as_ref() == Some(&now) {
            return false;
        }
        *last = Some(now);
        true
    }

    /// Draws her as she is now.
    pub fn stage(&self) -> Canvas {
        stage(&self.build, &self.scene, self.mood)
    }
}

/// What a picture was made of.
#[derive(Debug, PartialEq)]
pub struct Picture(Scene, Genome);

/// How long a step of a mood is, in seconds, or none for one that is still.
fn every(mood: Mood) -> f64 {
    match mood {
        Mood::Resting | Mood::Stopped | Mood::Listening => 0.0,
        Mood::Looking => 0.45,
        Mood::Acting => 0.25,
        Mood::Thinking => 0.5,
    }
}

/// A fox in a mood, without what moves her.
pub fn still(genome: &Genome, mood: Mood) -> Canvas {
    let mut figure = Figure::new(genome.clone(), 0.0);
    let around = Around {
        mood,
        ..Around::default()
    };
    figure.lives(0.0, &around);
    figure.stage()
}

fn stage(build: &Build, scene: &Scene, mood: Mood) -> Canvas {
    let mut fox = draw(build, &scene.pose);
    // Of one without a line at her feet, black would be left there on any other ground.
    for x in 0..fox.size[0] {
        for y in (0..fox.size[1]).rev() {
            match fox.pixels.get_mut(y * fox.size[0] + x) {
                Some(pixel) if *pixel == Some(BLACK) => *pixel = None,
                Some(None) => {}
                _ => break,
            }
        }
    }
    let mut stage = Canvas::new(STAGE);
    let [wide, high] = [Canvas::FOX[0] as f64, f64::from(FEET)];
    let (up, across) = (1.0 + scene.squash, 1.0 - scene.squash * 0.5);
    let ground = AT[1] + FEET - scene.lift;
    let middle = f64::from(AT[0]) + wide / 2.0 + f64::from(scene.aside);
    let tall = (high * up).round().max(1.0) as i32;
    let size = (wide * across).round() as i32;
    let left = (middle - wide * across / 2.0).round() as i32;
    for j in 0..tall {
        for i in 0..size {
            let from = [f64::from(i) / across, f64::from(j) / up].map(|at| at as i32);
            if let Some(colour) = fox.get(from[0], from[1].min(FEET - 1)) {
                // One that is out of reach is only dotted.
                let lost = scene.faint && (from[0] + from[1]) % 2 == 0;
                let colour = if lost { BLACK } else { colour };
                stage.set(left + i, ground - tall + j, colour);
            }
        }
    }
    beside(&mut stage, build, &fox, scene, mood);
    // A dark rim, which sets her off from a light desktop.
    let drawn = stage.clone();
    for (y, x) in (0..STAGE[1] as i32).flat_map(|y| (0..STAGE[0] as i32).map(move |x| (y, x))) {
        let near = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
        if drawn.get(x, y).is_none() && near.iter().any(|(x, y)| drawn.get(*x, *y).is_some()) {
            stage.set(x, y, BLACK);
        }
    }
    shine(&mut stage, scene, mood);
    stage
}

/// How far her light goes, in her own pixels: to the edge of the screen from her corner.
const SHINES: i32 = 23;

/// Puts the light of her mood behind her, as dots that grow fewer on their way out. An open call has
/// a ring around it all, whatever the mood is.
fn shine(stage: &mut Canvas, scene: &Scene, mood: Mood) {
    /// Which dot of each four by four is lit before which other.
    const ORDER: [i32; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
    let listens = Mood::Listening.light();
    let call = scene.arcs > 1;
    let light = mood.light().or(listens.filter(|_| call));
    let [x, y] = STAGE.map(|side| side as i32 / 2);
    for (j, i) in (-SHINES..=SHINES).flat_map(|j| (-SHINES..=SHINES).map(move |i| (j, i))) {
        if stage.get(x + i, y + j).is_some() {
            continue;
        }
        let far = f64::from(i * i + j * j).sqrt();
        let order = ORDER.get((j.rem_euclid(4) * 4 + i.rem_euclid(4)) as usize);
        let order = order.copied().unwrap_or_default();
        let lit = f64::from(order) + 0.5 < (1.0 - far / 21.0) * 11.0;
        let colour = match call && (far - 22.0).abs() < 0.9 {
            true => listens,
            false => light.filter(|_| lit),
        };
        if let Some(colour) = colour {
            stage.set(x + i, y + j, colour);
        }
    }
}

/// Draws what is over her and at her sides.
fn beside(stage: &mut Canvas, build: &Build, fox: &Canvas, scene: &Scene, mood: Mood) {
    // White before her light, and quiet where there is none.
    let colour = mood.light().map_or(REST, |_| LINE);
    let wide = fox.size[0] as i32;
    let row_of = |y: i32| (0..wide).filter(move |x| fox.get(*x, y).is_some());
    let top = (0..FEET).find(|y| row_of(*y).next().is_some()).unwrap_or(0);
    let (top, middle) = (top + AT[1] - scene.lift, AT[0] + MIDDLE);
    let mut block = |x: i32, y: i32, [wide, high]: [i32; 2], colour: Colour| {
        for (i, j) in (0..wide).flat_map(|i| (0..high).map(move |j| (i, j))) {
            stage.set(x + i, y + j, colour);
        }
    };
    match scene.sign {
        Sign::None | Sign::Asks => {}
        Sign::Dots(count) => {
            (0..count).for_each(|i| block(middle - 5 + i * 4, top - 4, [2, 2], colour));
        }
        Sign::Bars => {
            block(middle - 3, top - 7, [2, 5], colour);
            block(middle + 1, top - 7, [2, 5], colour);
        }
        Sign::Sleeps => {
            for (y, x) in [
                (0, 0),
                (0, 1),
                (0, 2),
                (1, 2),
                (2, 1),
                (3, 0),
                (4, 0),
                (4, 1),
                (4, 2),
            ] {
                block(middle - 12 + x, top - 7 + y, [1, 1], colour);
            }
        }
    }
    if scene.sign == Sign::Asks {
        // White without a light too, as it stays when the words are gone.
        let rows = [
            ".###.", "#...#", "....#", "..##.", "..#..", ".....", "..#..",
        ];
        for (y, row) in (0..).zip(rows) {
            for (x, _) in (0..).zip(row.chars()).filter(|(_, dot)| *dot == '#') {
                block(middle - 2 + x, top - 8 + y, [1, 1], LINE);
            }
        }
    }
    if scene.arcs > 0 {
        let [x, y, wide] = build.head_at();
        let (left, right) = (AT[0] + x - wide - 3, AT[0] + x + wide + 3);
        let level = AT[1] + y - scene.lift;
        for arc in 0..scene.arcs {
            let (far, high) = (3 + arc * 3, 2 + arc * 2);
            for y in -high..=high {
                let near = i32::from(y.abs() == high);
                block(right + far - near, level + y, [1, 1], LINE);
                block(left - far + near, level + y, [1, 1], LINE);
            }
        }
    }
    if scene.paw != 0 {
        let paw = middle + scene.paw * 4 - 1;
        let ground = AT[1] + FEET - scene.lift;
        block(paw, ground - 4, [3, 1], LINE);
        block(paw + scene.paw * 2, ground - 6, [1, 1], LINE);
    }
    for [x, y] in &scene.hearts {
        let (x, y) = (middle + x, AT[1] + FEET + y);
        for (i, j) in [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1), (1, 2)] {
            block(x + i, y + j, [1, 1], WARM);
        }
    }
}

#[cfg(test)]
mod tests;

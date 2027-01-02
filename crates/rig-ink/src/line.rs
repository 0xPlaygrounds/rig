//! The family: which fox belongs to which session, who comes from whom, and how a kit is bred.

use serde::{Deserialize, Serialize};

use crate::{Canvas, Eye, GENES, Genome, Pose, draw};

/// How many kits a new fox is chosen from, and after how many tries it is enough.
const LITTER: usize = 24;
const TRIES: usize = 600;
/// How many of the youngest foxes a kit is compared with.
const LIVING: usize = 40;
/// So many foxes are a young family, whose kits are wilder.
const YOUNG: usize = 12;
/// Each how many-th kit is a wild one.
const WILD: usize = 5;
const SYLLABLES: [&str; 16] = [
    "ka", "ko", "mi", "yu", "sa", "ne", "ri", "ho", "shi", "na", "mo", "ki", "su", "to", "ha", "ru",
];

/// One of the family.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fox {
    /// Whose it is. None for Ink, and for a kit that nobody has yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    pub name: String,
    /// Two digits each.
    pub genes: String,
    /// The names of its parents.
    #[serde(default)]
    pub from: Vec<String>,
    /// How much the person likes it.
    #[serde(default)]
    pub fond: u32,
}

impl Fox {
    /// Ink's, if its own cannot be read.
    pub fn genome(&self) -> Genome {
        Genome::new(&self.name, &self.genes).unwrap_or_default()
    }
}

/// All foxes there are, the oldest first. Ink is the first of them all.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Line(Vec<Fox>);

impl Default for Line {
    fn default() -> Self {
        let Genome { name, .. } = Genome::default();
        Self(vec![Fox {
            session: None,
            name,
            genes: Genome::default().digits(),
            from: Vec::new(),
            fond: 0,
        }])
    }
}

impl Line {
    pub fn foxes(&self) -> &[Fox] {
        &self.0
    }

    /// Whether this session has a fox.
    pub fn has(&self, session: &str) -> bool {
        self.find(session).is_some()
    }

    fn find(&self, session: &str) -> Option<usize> {
        let mut foxes = self.0.iter();
        foxes.position(|fox| fox.session.as_deref() == Some(session))
    }

    /// The fox of `session`, for which one is bred if it has none yet.
    pub fn of(&mut self, session: &str) -> Fox {
        if let Some(fox) = self.find(session).and_then(|at| self.0.get(at)) {
            return fox.clone();
        }
        let mut chance = Chance::of(session);
        let wild = self.0.len().is_multiple_of(WILD);
        let mut kit = self.breed(&[], wild, &mut chance);
        kit.session = Some(session.to_owned());
        self.0.push(kit.clone());
        kit
    }

    /// Gives `session` this fox, in place of the one it has.
    pub fn give(&mut self, session: &str, mut fox: Fox) {
        fox.session = Some(session.to_owned());
        match self.find(session).and_then(|at| self.0.get_mut(at)) {
            Some(had) => *had = fox,
            None => self.0.push(fox),
        }
    }

    /// The person likes the fox of `session` this much more. Whether there is one.
    pub fn like(&mut self, session: &str, by: u32) -> bool {
        let found = self.find(session).and_then(|at| self.0.get_mut(at));
        found
            .map(|fox| fox.fond = fox.fond.saturating_add(by))
            .is_some()
    }

    /// Kits that nobody has yet, of these parents, or else of those the person likes. `seed` is any
    /// text: the same gives the same.
    pub fn litter(&self, parents: &[String], count: usize, seed: &str) -> Vec<Fox> {
        let mut chance = Chance::of(seed);
        let mut with = self.clone();
        for at in 0..count {
            let kit = with.breed(parents, at % WILD == WILD - 1, &mut chance);
            with.0.push(kit);
        }
        with.0.split_off(self.0.len())
    }

    fn breed(&self, parents: &[String], wild: bool, chance: &mut Chance) -> Fox {
        let named = |fox: &&Fox| parents.is_empty() || parents.contains(&fox.name);
        let mut all: Vec<&Fox> = self.0.iter().filter(named).collect();
        if all.is_empty() {
            all = self.0.iter().collect();
        }
        // Among a few they would all look like Ink.
        let wild = match self.0.len() {
            _ if wild => 0.95,
            ..YOUNG => 0.75,
            _ => 0.45,
        };
        let mut kits = Vec::new();
        for _ in 0..TRIES {
            let (one, other) = (chance.parent(&all), chance.parent(&all));
            let (Some(one), Some(other)) = (one, other) else {
                break;
            };
            let genes = match one.name == other.name {
                true => one.genome().genes,
                false => chance.cross(&one.genome().genes, &other.genome().genes),
            };
            let kit = Genome {
                name: String::new(),
                genes: chance.mutate(genes, wild),
            };
            if let Some(looks) = looks(&kit) {
                let mut from = vec![one.name.clone(), other.name.clone()];
                from.dedup();
                kits.push((kit, looks, from));
            }
            if kits.len() == LITTER {
                break;
            }
        }
        let living: Vec<_> = self.0.iter().rev().take(LIVING).collect();
        let living: Vec<_> = living.iter().map(|fox| both(&fox.genome())).collect();
        let apart = |looks: &[bool]| {
            let apart = living.iter().map(|one| {
                let pairs = one.iter().zip(looks);
                pairs.filter(|(one, other)| one != other).count()
            });
            apart.min().unwrap_or_default()
        };
        // Mostly the one least like the living, and now and then any.
        let chosen = match chance.next() < 0.2 {
            true => kits.pop(),
            false => kits.into_iter().max_by_key(|(_, looks, _)| apart(looks)),
        };
        let (kit, _, from) =
            chosen.unwrap_or_else(|| (Genome::default(), Vec::new(), vec!["Ink".to_owned()]));
        Fox {
            session: None,
            name: self.name(chance),
            genes: kit.digits(),
            from,
            fond: 0,
        }
    }

    /// A name that no fox has.
    fn name(&self, chance: &mut Chance) -> String {
        let mut number = 1;
        loop {
            let syllables = [chance.one_of(&SYLLABLES), chance.one_of(&SYLLABLES)];
            let end = if chance.next() < 0.3 { "n" } else { "" };
            let mut name = syllables.concat() + end;
            if let Some(first) = name.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            if number > 400 {
                name += &number.to_string();
            }
            if self.0.iter().all(|fox| fox.name != name) {
                return name;
            }
            number += 1;
        }
    }
}

/// Which pixels are lit in a picture of her.
fn lit(picture: &Canvas) -> Vec<bool> {
    let lit = |pixel: &Option<crate::Colour>| pixel.is_some_and(|colour| colour != crate::BLACK);
    picture.pixels.iter().map(lit).collect()
}

/// The same of her awake and asleep, where foxes look more alike.
fn both(genome: &Genome) -> Vec<bool> {
    let build = genome.build();
    let asleep = |asleep| Pose {
        asleep,
        ..Pose::default()
    };
    let pictures = [false, true].map(|is| lit(&draw(&build, &asleep(is))));
    pictures.concat()
}

/// What a kit looks like, if she fits on her picture, has her eyes apart and inside her head, and
/// stays mostly dark.
fn looks(kit: &Genome) -> Option<Vec<bool>> {
    let build = kit.build();
    let [wide, high] = build.head;
    let eye = wide * build.eye_gap;
    let level = |by: f64| build.face_at((build.eye_height + by) / high);
    let large = matches!(build.eye, Eye::Anime | Eye::Ring);
    let fits = eye + 3.4 <= wide * level(1.0).min(level(-1.0))
        && eye > if large { 3.4 } else { 2.3 }
        && eye + 2.4 < wide
        && wide * build.ear_gap + build.ear_width < wide + 2.5;
    if !fits {
        return None;
    }
    let picture = draw(&build, &Pose::default());
    let lit = lit(&picture);
    let [across, down] = picture.size;
    let count = lit.iter().filter(|lit| **lit).count();
    let edge = |(at, lit): (usize, &bool)| {
        *lit && (at < across || at % across == 0 || at % across == across - 1)
    };
    let fits =
        (70..=across * down * 17 / 100).contains(&count) && !lit.iter().enumerate().any(edge);
    fits.then(|| both(kit))
}

/// Chance from a seed (mulberry32): the same session gets the same fox of the same family.
struct Chance(u32);

impl Chance {
    fn of(seed: &str) -> Self {
        let mix = |hash: u32, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        Self(seed.bytes().fold(0x811c_9dc5, mix))
    }

    /// From 0 to just below 1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut mixed = (self.0 ^ self.0 >> 15).wrapping_mul(1 | self.0);
        mixed = mixed.wrapping_add((mixed ^ mixed >> 7).wrapping_mul(61 | mixed)) ^ mixed;
        f64::from(mixed ^ mixed >> 14) / 4_294_967_296.0
    }

    fn one_of<'a>(&mut self, all: &[&'a str]) -> &'a str {
        let at = (self.next() * all.len() as f64) as usize;
        all.get(at).copied().unwrap_or_default()
    }

    /// One of `all`, those that are liked more often.
    fn parent<'a>(&mut self, all: &[&'a Fox]) -> Option<&'a Fox> {
        let weight = |fox: &Fox| (1.0 + f64::from(fox.fond)).sqrt();
        let whole: f64 = all.iter().map(|fox| weight(fox)).sum();
        let mut left = self.next() * whole;
        let found = all.iter().find(|fox| {
            left -= weight(fox);
            left < 0.0
        });
        found.or(all.last()).copied()
    }

    /// Of each gene one parent's, or now and then what is between.
    fn cross(&mut self, one: &[u8; GENES], other: &[u8; GENES]) -> [u8; GENES] {
        let mut genes = *one;
        for (gene, other) in genes.iter_mut().zip(other) {
            if self.next() >= 0.5 {
                *gene = match self.next() < 0.3 {
                    true => gene.midpoint(*other),
                    false => *other,
                };
            }
        }
        genes
    }

    fn mutate(&mut self, mut genes: [u8; GENES], wild: f64) -> [u8; GENES] {
        for gene in &mut genes {
            if self.next() >= 0.16 + wild * 0.34 {
                continue;
            }
            *gene = if self.next() < 0.12 + wild * 0.25 {
                (self.next() * 99.0).round() as u8
            } else {
                let far = (-2.0 * (1.0 - self.next()).ln()).sqrt();
                let by = far * (std::f64::consts::TAU * self.next()).cos() * (0.07 + wild * 0.2);
                (f64::from(*gene) + by * 99.0).round().clamp(0.0, 99.0) as u8
            };
        }
        genes
    }
}

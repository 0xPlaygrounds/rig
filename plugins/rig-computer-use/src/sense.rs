//! What she feels of the computer: how hard it works, its heat, memory and battery. Read every few
//! seconds while she is on the screen, on a thread of its own, which wakes the app only when that
//! would change what she does. Only Linux tells it; elsewhere she feels nothing.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Thread};
use std::time::Duration;

use rig_harness::prelude::Wake;

/// How long until she feels again, and how long on a battery.
const EVERY: Duration = Duration::from_secs(5);
const RARELY: Duration = Duration::from_secs(10);
/// Each how many-th time she feels the heat, which some computers are slow to tell.
const HEAT: u32 = 6;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Senses {
    /// In percent.
    cpu: u32,
    memory: u32,
    /// In degrees, if it is known.
    heat: Option<u32>,
    /// In percent, if there is one.
    battery: Option<u32>,
    plugged: bool,
    /// The program that works most, while the computer is busy.
    top: String,
    busy: bool,
    /// Something was felt at all.
    feels: bool,
}

impl Senses {
    pub fn busy(&self) -> bool {
        self.busy
    }

    pub fn hot(&self) -> bool {
        self.heat.is_some_and(|heat| heat > 80)
    }

    pub fn on_battery(&self) -> bool {
        self.battery.is_some() && !self.plugged
    }

    pub fn low(&self) -> bool {
        self.on_battery() && self.battery.is_some_and(|battery| battery < 20)
    }

    fn full(&self) -> bool {
        self.memory > 88
    }

    /// Whether it came to have power since `was`.
    pub fn has_power(&self, was: &Self) -> bool {
        was.feels && was.on_battery() && self.plugged
    }

    /// Whether what is new since `was` is about its power.
    pub fn is_urgent(&self, was: &Self) -> bool {
        was.feels && (self.on_battery() != was.on_battery() || self.low() && !was.low())
    }

    /// Whether she would do nothing else than with `was`.
    fn is_as(&self, was: &Self) -> bool {
        let all = |it: &Self| {
            [
                it.busy,
                it.hot(),
                it.low(),
                it.full(),
                it.on_battery(),
                it.feels,
            ]
        };
        all(self) == all(was)
    }

    /// What she says of what is new since `was`.
    pub fn news(&self, was: &Self) -> Option<String> {
        if !was.feels {
            return None;
        }
        let battery = self.battery.unwrap_or_default();
        Some(if self.has_power(was) {
            "mm, power".to_owned()
        } else if self.on_battery() && !was.on_battery() {
            "oh. unplugged".to_owned()
        } else if self.low() && !was.low() {
            format!("{battery}% left...")
        } else if self.busy && !was.busy {
            match self.top.as_str() {
                "" => "working hard".to_owned(),
                top => format!("{top}, wow"),
            }
        } else if self.hot() && !was.hot() {
            "warm in here".to_owned()
        } else if self.full() && !was.full() {
            "so full".to_owned()
        } else {
            return None;
        })
    }

    /// What she could say when asked how it is.
    pub fn report(&self) -> Vec<String> {
        if !self.feels {
            return vec!["mrrp".to_owned()];
        }
        let cpu = self.cpu;
        let mut all = match cpu {
            71.. => vec![format!("so busy, {cpu}%"), format!("{cpu}% busy, phew")],
            31.. => vec![format!("{cpu}% busy")],
            _ => vec![
                format!("all quiet, {cpu}%"),
                "nothing much going on".to_owned(),
            ],
        };
        if self.memory > 75 {
            all.push(format!("so full, {}% memory", self.memory));
        }
        if let Some(heat) = self.heat.filter(|_| self.hot()) {
            all.push(format!("{heat}°, too warm"));
        }
        if let Some(battery) = self.battery.filter(|_| self.on_battery()) {
            all.push(format!("{battery}% battery"));
        }
        all
    }
}

fn lock(felt: &Mutex<Senses>) -> MutexGuard<'_, Senses> {
    felt.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Feels the computer as long as the app runs.
pub struct Feeler {
    felt: Arc<Mutex<Senses>>,
    there: Arc<AtomicBool>,
    thread: Option<Thread>,
}

impl Feeler {
    pub fn start(wake: Wake) -> Self {
        let (felt, there) = (
            Arc::<Mutex<Senses>>::default(),
            Arc::new(AtomicBool::new(true)),
        );
        let (tell, needed) = (felt.clone(), there.clone());
        let feel = move || {
            let mut computer = Computer::new(PathBuf::from("/"));
            loop {
                while !needed.load(Ordering::Acquire) {
                    thread::park();
                }
                let was = lock(&tell).clone();
                let now = computer.feel(&was);
                let (same, rarely) = (now.is_as(&was), now.on_battery());
                *lock(&tell) = now;
                if !same {
                    wake.wake();
                }
                thread::park_timeout(if rarely { RARELY } else { EVERY });
            }
        };
        let feels = cfg!(target_os = "linux");
        let name = "fox-senses".to_owned();
        let thread = feels.then(|| thread::Builder::new().name(name).spawn(feel));
        let thread = thread.and_then(Result::ok);
        Self {
            felt,
            there,
            thread: thread.map(|thread| thread.thread().clone()),
        }
    }

    /// One that feels nothing.
    pub fn none() -> Self {
        Self {
            felt: Arc::default(),
            there: Arc::default(),
            thread: None,
        }
    }

    /// Whether she is on the screen. She feels nothing while she is not.
    pub fn is_needed(&self, needed: bool) {
        if self.there.swap(needed, Ordering::AcqRel) != needed
            && let Some(thread) = &self.thread
        {
            thread.unpark();
        }
    }

    pub fn felt(&self) -> Senses {
        lock(&self.felt).clone()
    }
}

/// Reads `/proc` and `/sys` below `root`.
struct Computer {
    root: PathBuf,
    times: u32,
    /// How long the processor worked and was idle, in its own ticks.
    worked: [u64; 2],
    /// How long each process did, while the computer is busy.
    programs: HashMap<PathBuf, u64>,
}

impl Computer {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            times: 0,
            worked: [0; 2],
            programs: HashMap::new(),
        }
    }

    fn read(&self, file: impl AsRef<Path>) -> String {
        let all = fs::read_to_string(self.root.join(file)).unwrap_or_default();
        all.trim().to_owned()
    }

    fn folders(&self, of: &str) -> Vec<PathBuf> {
        let all = fs::read_dir(self.root.join(of)).into_iter().flatten();
        all.flatten().map(|entry| entry.path()).collect()
    }

    fn feel(&mut self, was: &Senses) -> Senses {
        let stat = self.read("proc/stat");
        let ticks = stat.lines().next().unwrap_or_default();
        let ticks = ticks.split_whitespace().skip(1).take(8);
        let ticks: Vec<u64> = ticks.filter_map(|ticks| ticks.parse().ok()).collect();
        let idle: u64 = ticks.iter().skip(3).take(2).sum();
        let worked = ticks.iter().sum::<u64>() - idle;
        let before = std::mem::replace(&mut self.worked, [worked, idle]);
        let [worked, idle] = [
            worked.saturating_sub(before[0]),
            idle.saturating_sub(before[1]),
        ];
        let cpu = (100 * worked / (worked + idle).max(1)) as u32;
        // Since the computer began, the first time.
        let cpu = if before == [0; 2] { 0 } else { cpu };
        // Only once it lasts, and until it is over for good.
        let busy = if was.busy {
            cpu > 50
        } else {
            cpu > 75 && was.cpu > 75
        };

        let memory = self.read("proc/meminfo");
        let of = |name: &str| {
            let line = memory.lines().find_map(|line| line.strip_prefix(name));
            let number = line.and_then(|line| line.split_whitespace().next());
            number.and_then(|number| number.parse::<u64>().ok())
        };
        let (all, free) = (of("MemTotal:"), of("MemAvailable:"));
        let memory = all
            .zip(free)
            .map(|(all, free)| 100 - 100 * free.min(all) / all.max(1));

        let heat = match self.times.is_multiple_of(HEAT) {
            true => self.heat(),
            false => was.heat,
        };
        self.times += 1;
        let top = match cpu > 50 {
            true => self.top(),
            false => {
                self.programs.clear();
                String::new()
            }
        };
        let (battery, plugged) = self.power();
        Senses {
            cpu,
            memory: memory.unwrap_or_default() as u32,
            heat,
            battery,
            plugged,
            top,
            busy,
            feels: true,
        }
    }

    fn heat(&self) -> Option<u32> {
        let zones = self.folders("sys/class/thermal").into_iter();
        let heats = zones.filter_map(|zone| self.read(zone.join("temp")).parse::<u32>().ok());
        heats
            .map(|heat| heat / 1000)
            .filter(|heat| (1..130).contains(heat))
            .max()
    }

    fn power(&self) -> (Option<u32>, bool) {
        let (mut battery, mut plugged) = (None, false);
        for supply in self.folders("sys/class/power_supply") {
            let of = |name: &str| self.read(supply.join(name));
            // A mouse or a pen has one too, and says so.
            if of("type") == "Battery" && of("scope") != "Device" {
                battery = of("capacity").parse().ok().or(battery);
                plugged |= matches!(of("status").as_str(), "Charging" | "Full" | "Not charging");
            }
            plugged |= of("online") == "1";
        }
        (battery, plugged)
    }

    /// The name of the program that worked most since this was last asked.
    fn top(&mut self) -> String {
        let mut now = HashMap::new();
        let mut used = HashMap::<String, u64>::new();
        for process in self.folders("proc") {
            let number = process.file_name().and_then(|name| name.to_str());
            if !number.is_some_and(|name| name.bytes().all(|byte| byte.is_ascii_digit())) {
                continue;
            }
            let stat = self.read(process.join("stat"));
            let Some((name, rest)) = stat.rsplit_once(") ") else {
                continue;
            };
            let ticks = rest.split(' ').skip(11).take(2);
            let ticks: u64 = ticks.filter_map(|ticks| ticks.parse::<u64>().ok()).sum();
            if let (Some(before), Some((_, name))) =
                (self.programs.get(&process), name.split_once('('))
            {
                *used.entry(name.to_owned()).or_default() += ticks - ticks.min(*before);
            }
            now.insert(process, ticks);
        }
        self.programs = now;
        let most = used.into_iter().max_by_key(|(_, ticks)| *ticks);
        most.map(|(name, _)| name).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests;

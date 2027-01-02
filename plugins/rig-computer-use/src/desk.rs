//! A desktop an agent works on, its own or the person's: its screen, mouse, keyboard and windows.

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::input::Input;
use crate::person::Person;
use crate::screen::{Screen, first, follow, lock, shown_size, text};
use crate::system::{Host, OPENS_LATE, Windows};

/// How often a picture of the person's screen is taken at most: it is large, and often moves somewhere.
pub const FRAME: Duration = Duration::from_millis(80);
/// How long a program it opens has to show a window.
const LIMIT: Duration = Duration::from_secs(10);

/// A window that is open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: u64,
    pub app: String,
    pub title: String,
    pub focused: bool,
    /// The screens it is on, as far as the computer tells.
    pub on: Vec<u32>,
}

/// One of the screens of a computer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Monitor {
    pub id: u32,
    pub name: String,
    /// The size of its picture for an agent.
    pub size: [u32; 2],
    /// Its place among the others, and how much it takes up there.
    pub at: [i32; 2],
    pub takes: [i32; 2],
    /// Whether it hangs upright, which is 0, or how it is turned.
    pub turned: u32,
}

/// Where the mouse goes: a screen, and all of them together, each by its first corner and its size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Area {
    pub screen: [i32; 4],
    #[cfg(target_os = "linux")]
    pub all: [i32; 4],
}

impl Area {
    /// The screen `on` among `all`.
    fn of(all: &[Monitor], on: u32) -> Option<Self> {
        let screen = all.iter().find(|it| it.id == on)?;
        if screen.takes.iter().any(|side| *side <= 0) {
            return None;
        }
        let ([x, y], [width, height]) = (screen.at, screen.takes);
        #[cfg(target_os = "linux")]
        let all = {
            let least = |side: fn(&[i32; 2]) -> i32| all.iter().map(|it| side(&it.at)).min();
            let most = |side: fn(&[i32; 2]) -> i32| {
                all.iter().map(|it| side(&it.at) + side(&it.takes)).max()
            };
            let (left, top) = (least(|it| it[0])?, least(|it| it[1])?);
            [left, top, most(|it| it[0])? - left, most(|it| it[1])? - top]
        };
        Some(Self {
            screen: [x, y, width, height],
            #[cfg(target_os = "linux")]
            all,
        })
    }

    /// How far into all the screens a place in a picture of this `size` is, across and down, and of how
    /// many steps: so many that each place of the picture is a whole one.
    #[cfg(target_os = "linux")]
    pub fn place(&self, at: [u32; 2], size: [u32; 2]) -> [(u32, u32); 2] {
        let [left, top, wide, high] = self.screen;
        let [first, highest, across, down] = self.all;
        let along = |at: u32, size: u32, sides: [i32; 3]| {
            let [from, side, all] = sides.map(|side| side.max(0) as u32);
            (from * size + at * side, all * size)
        };
        let ([x, y], [width, height]) = (at, size);
        [
            along(x, width, [left - first, wide, across]),
            along(y, height, [top - highest, high, down]),
        ]
    }
}

impl Monitor {
    /// Where it is, seen from `other`.
    fn beside(&self, other: &Self) -> &'static str {
        let way = |side: fn(&[i32; 2]) -> i32| {
            let middle = |it: &Self| side(&it.at) * 2 + side(&it.takes);
            let apart = (side(&self.takes) + side(&other.takes)).max(1);
            (middle(self) - middle(other), apart)
        };
        let ((across, wide), (down, high)) = (way(|it| it[0]), way(|it| it[1]));
        let sideways = i64::from(across.abs()) * i64::from(high);
        match sideways > i64::from(down.abs()) * i64::from(wide) {
            true if across < 0 => "to the left",
            true => "to the right",
            false if down < 0 => "above",
            false => "below",
        }
    }
}

/// Where a desk is, and how a program starts there.
pub trait Place {
    fn tool_name(&self) -> &'static str;
    fn desk(&self) -> &Desk;

    /// Starts `argv`, which writes to `log`. Returns what tells how it ended, once it has: well, or
    /// with what.
    fn start(
        &self,
        argv: &[String],
        log: PathBuf,
    ) -> Result<Box<dyn FnMut() -> Result<Option<Result<(), String>>, String>>, String>;
}

pub struct Desk {
    pub host: Host,
    /// A folder of its own.
    pub dir: PathBuf,
    pub screen: Arc<Screen>,
    /// The mouse and the keyboard, plugged in as long as the desk is there.
    pub input: Mutex<Input>,
    windows: Mutex<Windows>,
    /// The screen in use, where it can be another one: on the person's own computer.
    monitor: Option<Mutex<Monitor>>,
    /// The window in front as of the last answer.
    pub front: Mutex<Option<u64>>,
    programs: AtomicU32,
}

impl Desk {
    /// The one at `host`, whose `screen` has a picture. `person` is whoever sits there, if it is their
    /// computer.
    pub fn new(
        host: Host,
        dir: PathBuf,
        screen: Arc<Screen>,
        person: Option<Arc<Person>>,
    ) -> Result<Self, String> {
        let size = screen.picture()?.size;
        let hands = host.hands(&dir)?;
        Ok(Self {
            input: Mutex::new(Input::new(hands, shown_size(size), person)),
            windows: Mutex::new(host.windows()?),
            monitor: None,
            front: Mutex::default(),
            host,
            dir,
            screen,
            programs: AtomicU32::new(0),
        })
    }

    pub fn windows(&self) -> Result<Vec<Window>, String> {
        lock(&self.windows).list()
    }

    /// Has it go over to another screen when need be, from the one with this number on.
    pub fn moves(mut self, on: u32) -> Self {
        let id = Monitor {
            id: on,
            ..Monitor::default()
        };
        self.monitor = Some(Mutex::new(id));
        self
    }

    /// The screens, where there can be several, and which one is used.
    pub fn monitors(&self) -> Result<(Vec<Monitor>, u32), String> {
        let Some(monitor) = &self.monitor else {
            return Ok((Vec::new(), 0));
        };
        let on = lock(monitor).id;
        let all = lock(&self.windows).monitors()?;
        // For when it is gone, or looks different.
        if let Some(now) = all.iter().find(|it| it.id == on) {
            lock(monitor).clone_from(now);
        }
        Ok((all, on))
    }

    /// The screen in use, as it is now. None where there is only ever one.
    pub fn monitor(&self) -> Result<Option<Monitor>, String> {
        let (all, on) = self.monitors()?;
        Ok(all.into_iter().find(|it| it.id == on))
    }

    /// Waits until the picture is that of the screen as it is now, which another scale or a turn take a
    /// moment for.
    pub fn catch_up(&self) -> Result<(), String> {
        let begun = Instant::now();
        while let Some(monitor) = self.monitor()? {
            let size = self.screen.picture()?.size;
            if shown_size(size) == monitor.size || begun.elapsed() > Duration::from_secs(1) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    }

    /// Where the mouse goes for a place on the screen in use, as they all are now.
    pub fn area(&self) -> Result<Option<Area>, String> {
        let (all, on) = self.monitors()?;
        Ok(Area::of(&all, on))
    }

    /// Uses `monitor` from here on: its picture, and the mouse goes to places on it. It goes there at
    /// once, as the focus may follow it.
    pub fn turn_to(&self, monitor: &Monitor) -> Result<(), String> {
        let Some(used) = &self.monitor else {
            return Ok(());
        };
        let mut input = lock(&self.input);
        let mut eye = self.host.eye(&self.dir, monitor.id)?;
        let (pixels, size) = first(&mut eye)?;
        let (all, _) = self.monitors()?;
        input.area = Area::of(&all, monitor.id);
        input.size = shown_size(size);
        let middle = input.size.map(|side| side / 2);
        self.screen.turn_to(monitor.id, pixels, size);
        lock(used).clone_from(monitor);
        let screen = Arc::downgrade(&self.screen);
        thread::Builder::new()
            .name("computer-screen".to_owned())
            .spawn(move || follow(&screen, eye, FRAME, || {}))
            .map_err(text)?;
        input.acting(|input| input.move_to(middle))
    }

    /// Goes to a screen that is left if the one in use is gone, and says so.
    pub fn stay(&self) -> Result<Option<String>, String> {
        let (all, on) = self.monitors()?;
        let Some(used) = &self.monitor else {
            return Ok(None);
        };
        let there = all.iter().find(|it| it.id == on);
        if there.is_some() && self.screen.picture().is_ok() {
            return Ok(None);
        }
        let name = lock(used).name.clone();
        let windows = self.windows()?;
        let front = windows.iter().find(|window| window.focused);
        let front = front.and_then(|window| all.iter().find(|it| window.on.contains(&it.id)));
        let left = there.or(front).or(all.first());
        let left = left.ok_or("the computer has no screen any more")?;
        self.turn_to(left)?;
        Ok(there
            .is_none()
            .then(|| format!("; {name} is gone, this is {}", left.name)))
    }

    /// Goes to the screen with the window in front, if that came there since the last answer, whoever
    /// brought it, or if what was done goes to it wherever it is, as keys do.
    pub fn follow_front(&self, goes_there: bool) -> Result<(), String> {
        let (all, on) = self.monitors()?;
        if all.len() < 2 {
            return Ok(());
        }
        let front = || Ok::<_, String>(self.windows()?.into_iter().find(|window| window.focused));
        let before = *lock(&self.front);
        let Some(window) = front()?.filter(|it| goes_there || Some(it.id) != before) else {
            return Ok(());
        };
        if window.on.is_empty() || window.on.contains(&on) {
            return Ok(());
        }
        if let Some(there) = all.iter().find(|it| window.on.contains(&it.id)) {
            self.turn_to(there)?;
            // The mouse may have come over another one.
            thread::sleep(Duration::from_millis(50));
            if front()?.is_none_or(|now| now.id != window.id) {
                self.focus(window.id)?;
            }
        }
        Ok(())
    }

    /// What an answer says of the screens: of which one the picture is, and which others there are. The
    /// window in `front` can be on any where the computer does not tell, as sway with one behind what
    /// fills the screen.
    pub fn screens(&self, front: Option<&Window>) -> Result<(String, String), String> {
        let (all, on) = self.monitors()?;
        let here = all.iter().find(|it| it.id == on).filter(|_| all.len() > 1);
        let Some(here) = here else {
            return Ok(Default::default());
        };
        let others = all.iter().filter(|it| it.id != on).map(|it| {
            let [width, height] = it.size;
            format!("{} ({width}x{height}, {})", it.name, it.beside(here))
        });
        let mut others = format!("; also there: {}", others.collect::<Vec<_>>().join(" and "));
        if front.is_some_and(|window| window.on.is_empty()) {
            others.push_str("; it is not known which one the window in front is on");
        }
        Ok((format!(" of {}", here.name), others))
    }

    /// On which screen a window is, as far as the computer tells. It can be there and not be seen.
    pub fn place(&self, window: &Window) -> Result<String, String> {
        let (all, on) = self.monitors()?;
        if all.len() < 2 {
            return Ok(String::new());
        }
        let on = if window.on.contains(&on) {
            Some(&on)
        } else {
            window.on.first()
        };
        let there = all.iter().find(|it| Some(&it.id) == on);
        Ok(there
            .map(|it| format!(" on {}", it.name))
            .unwrap_or_default())
    }

    /// Brings a window to the front.
    pub fn focus(&self, id: u64) -> Result<(), String> {
        lock(&self.windows).focus(id)
    }
}

/// Starts `argv` at `place`, and returns once there is a new window. Without one, says so once the
/// program ended or had its time.
pub fn open(place: &dyn Place, argv: &[String]) -> Result<Option<String>, String> {
    let desk = place.desk();
    let before: Vec<u64> = desk.windows()?.iter().map(|window| window.id).collect();
    let number = desk.programs.fetch_add(1, Ordering::Relaxed);
    let log = desk.dir.join(format!("program-{number}.log"));
    let mut ending = place.start(argv, log.clone())?;
    let mut until = Instant::now() + LIMIT;
    let mut ended = None;
    loop {
        // Asked before the windows are, so one it opened before it ended counts.
        if let Some(how) = ending()?.filter(|_| ended.is_none()) {
            let late = if how.is_ok() {
                OPENS_LATE
            } else {
                Duration::ZERO
            };
            until = until.min(Instant::now() + late);
            ended = Some(how);
        }
        let windows = desk.windows()?;
        if windows.iter().any(|window| !before.contains(&window.id)) {
            return Ok(None);
        }
        if Instant::now() >= until {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let mut said = String::new();
    if let Ok(log) = File::open(&log) {
        log.take(4_000).read_to_string(&mut said).ok();
    }
    let said = match said.trim() {
        "" => String::new(),
        said => format!(". It said: {said}"),
    };
    Ok(Some(match ended {
        // As a browser does that gives the address to one already open.
        Some(Ok(())) => {
            format!("it ended well without a window of its own, so look at the open ones{said}")
        }
        Some(Err(why)) => format!("it failed with {why}{said}"),
        None => format!(
            "it runs, but opened no window in {} s{said}",
            LIMIT.as_secs()
        ),
    }))
}

#[cfg(test)]
mod tests;

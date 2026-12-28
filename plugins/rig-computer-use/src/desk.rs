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
use crate::screen::{Screen, lock, shown_size};
use crate::system::{Host, OPENS_LATE, Windows};

/// How long a program it opens has to show a window.
const LIMIT: Duration = Duration::from_secs(10);

/// A window that is open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: u64,
    pub app: String,
    pub title: String,
    pub focused: bool,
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
        let size = shown_size(screen.picture()?.size);
        Ok(Self {
            input: Mutex::new(Input::new(host.hands(&dir)?, size, person)),
            windows: Mutex::new(host.windows()?),
            host,
            dir,
            screen,
            programs: AtomicU32::new(0),
        })
    }

    pub fn windows(&self) -> Result<Vec<Window>, String> {
        lock(&self.windows).list()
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

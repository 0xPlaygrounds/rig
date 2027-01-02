//! Following a screen: what is on it now, and when it has settled.

use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use crate::system::Eye;

/// The longest side of a picture an agent gets. Models shrink larger ones, and then their places
/// no longer fit.
const LONGEST: u32 = 1600;
/// How long starting may take.
pub const START: Duration = Duration::from_secs(10);

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn text(why: impl std::fmt::Display) -> String {
    why.to_string()
}

/// A path for a folder of this process's own, by what it is for. Those of processes that ended
/// without removing theirs go.
pub fn folder(kind: &str) -> PathBuf {
    static NUMBER: AtomicU32 = AtomicU32::new(0);
    let runtime = std::env::var_os("XDG_RUNTIME_DIR");
    let runtime = runtime.map_or_else(std::env::temp_dir, PathBuf::from);
    let prefix = format!("rig-{kind}-");
    for entry in runtime.read_dir().into_iter().flatten().flatten() {
        let name = entry.file_name();
        let owner = name.to_str().and_then(|name| name.strip_prefix(&prefix));
        let owner = owner.and_then(|rest| rest.split('-').next());
        let owner = owner.filter(|pid| pid.bytes().all(|b| b.is_ascii_digit()));
        if owner.is_some_and(|pid| pid.parse().is_ok_and(ended)) {
            fs::remove_dir_all(entry.path()).ok();
        }
    }
    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    runtime.join(format!("{prefix}{}-{number}", std::process::id()))
}

/// Whether no process has this id.
fn ended(pid: libc::pid_t) -> bool {
    // SAFETY: it takes plain integers, and signal 0 only asks.
    let told = unsafe { libc::kill(pid, 0) };
    told != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

/// Makes `dir` anew, for this person alone.
pub fn make(dir: &Path) -> Result<(), String> {
    fs::remove_dir_all(dir).ok();
    fs::DirBuilder::new().mode(0o700).create(dir).map_err(text)
}

/// The screen at one moment.
#[derive(Clone, Default)]
pub struct Picture {
    /// Blue, green, red and opaque alpha, a byte each.
    pub pixels: Arc<Vec<u8>>,
    pub size: [u32; 2],
    /// Which one it is: 0 before the first.
    pub count: u64,
    #[cfg(target_os = "linux")]
    pub frame: u64,
    /// The number of the screen it is of, where there can be several.
    pub on: u32,
    /// When much of it last changed.
    at: Option<Instant>,
}

impl Picture {
    #[cfg(test)]
    pub fn new(pixels: Vec<u8>, size: [u32; 2]) -> Self {
        Self {
            pixels: Arc::new(pixels),
            size,
            ..Self::default()
        }
    }

    /// The picture as agents get it, and the size their places are in.
    pub fn shown(&self) -> (Vec<u8>, [u32; 2]) {
        let size = shown_size(self.size);
        (shrink(&self.pixels, self.size, size), size)
    }

    /// [`shown`](Self::shown), ready to send.
    fn shot(&self) -> Result<Shot, String> {
        let (pixels, size) = self.shown();
        Ok(Shot {
            count: self.count,
            on: self.on,
            file: png(&pixels, size)?,
            pixels,
            size,
        })
    }

    /// `region` of what [`shown`](Self::shown) gives, from the picture itself and as large as is
    /// useful: its pixels, its size, and how many times larger than shown it is.
    pub fn closer(&self, [x, y, w, h]: [u32; 4]) -> Result<(Vec<u8>, [u32; 2], f32), String> {
        let shown = shown_size(self.size);
        within_picture([x, y, w, h], shown)?;
        let full = |v: u32, i: usize| {
            let (own, shown) = if i == 0 {
                (self.size[0], shown[0])
            } else {
                (self.size[1], shown[1])
            };
            (u64::from(v) * u64::from(own) / u64::from(shown)) as u32
        };
        let (left, top) = (full(x, 0), full(y, 1));
        let (width, height) = (full(x + w, 0) - left, full(y + h, 1) - top);
        let mut cut = Vec::new();
        for row in rows(&self.pixels, self.size[0], [left, top, width, height]) {
            cut.extend_from_slice(row.as_flattened());
        }
        let times = (1280 / width).min(800 / height);
        let (pixels, size) = if times > 1 {
            (
                repeat(&cut, width, times as usize),
                [width * times, height * times],
            )
        } else {
            let size = shown_size([width, height]);
            (shrink(&cut, [width, height], size), size)
        };
        Ok((pixels, size, size[0] as f32 / w as f32))
    }
}

/// A picture as an agent gets it.
pub struct Shot {
    /// Which picture it is of.
    pub count: u64,
    /// Of which screen.
    pub on: u32,
    pub pixels: Vec<u8>,
    pub size: [u32; 2],
    /// The same as a PNG file.
    pub file: Vec<u8>,
}

/// The size a picture of `size` is shown to agents in.
pub fn shown_size([width, height]: [u32; 2]) -> [u32; 2] {
    let over = width.max(height) as f32 / LONGEST as f32;
    if over <= 1.0 {
        return [width, height];
    }
    // A whole factor is sharper, if it does not cost much of the size.
    let over = if over.ceil() - over < 0.25 {
        over.ceil()
    } else {
        over
    };
    [width, height].map(|side| ((side as f32 / over).round() as u32).max(1))
}

/// Whether a `[x, y, width, height]` is in a picture of `size`.
pub fn within_picture([x, y, w, h]: [u32; 4], [width, height]: [u32; 2]) -> Result<(), String> {
    let inside = |from: u32, length: u32, most: u32| {
        length > 0 && from.checked_add(length).is_some_and(|end| end <= most)
    };
    if inside(x, w, width) && inside(y, h, height) {
        Ok(())
    } else {
        Err(format!(
            "[{x}, {y}, {w}, {h}] is not inside the {width}x{height} picture"
        ))
    }
}

/// The rows of a `[x, y, width, height]` in the picture `pixels`, `across` wide.
pub fn rows(
    pixels: &[u8],
    across: u32,
    [x, y, w, h]: [u32; 4],
) -> impl Iterator<Item = &[[u8; 4]]> {
    let rows = pixels.as_chunks::<4>().0.chunks(across.max(1) as usize);
    let rows = rows.skip(y as usize).take(h as usize);
    rows.filter_map(move |row| row.get(x as usize..(x + w) as usize))
}

/// `pixels` of a picture `width` wide, each `times` as wide and high.
fn repeat(pixels: &[u8], width: u32, times: usize) -> Vec<u8> {
    let mut large = Vec::with_capacity(pixels.len() * times * times);
    for row in pixels.as_chunks::<4>().0.chunks(width.max(1) as usize) {
        let row: Vec<u8> = row
            .iter()
            .flat_map(|pixel| std::iter::repeat_n(*pixel, times))
            .flatten()
            .collect();
        std::iter::repeat_n(&row, times).for_each(|row| large.extend_from_slice(row));
    }
    large
}

/// `pixels` made smaller, each new pixel the average of those it covers.
pub(crate) fn shrink(pixels: &[u8], from: [u32; 2], to: [u32; 2]) -> Vec<u8> {
    if from == to {
        return pixels.to_vec();
    }
    let [width, height] = from.map(|side| side as usize);
    let [across, down] = to.map(|side| side.max(1) as usize);
    let pixels = pixels.as_chunks::<4>().0;
    let mut small = Vec::with_capacity(across * down * 4);
    for y in 0..down {
        let covered = y * height / down..((y + 1) * height).div_ceil(down).min(height);
        for x in 0..across {
            let (left, right) = (
                x * width / across,
                ((x + 1) * width).div_ceil(across).min(width),
            );
            let mut sum = [0_u32; 3];
            let mut count = 0;
            for row in covered.clone() {
                let part = pixels.get(row * width + left..row * width + right);
                for [blue, green, red, _] in part.into_iter().flatten() {
                    let [b, g, r] = &mut sum;
                    *b += u32::from(*blue);
                    *g += u32::from(*green);
                    *r += u32::from(*red);
                    count += 1;
                }
            }
            small.extend(sum.map(|sum| (sum / count.max(1)) as u8));
            small.push(255);
        }
    }
    small
}

/// Whether much of the picture differs, by a pixel in 64. A clock or a spinner does not keep a
/// screen from having settled.
fn differs(then: &Picture, now: &[u8], size: [u32; 2]) -> bool {
    if then.size != size {
        return true;
    }
    let sample = |pixels| {
        let rows = <[u8]>::as_chunks::<4>(pixels)
            .0
            .chunks(size[0].max(1) as usize)
            .step_by(8);
        rows.flat_map(|row| row.iter().step_by(8))
    };
    let (mut looked, mut changed) = (0_u32, 0_u32);
    for (then, now) in sample(&then.pixels).zip(sample(now)) {
        looked += 1;
        changed += u32::from(then != now);
    }
    changed * 200 > looked
}

/// How long a screen is waited for.
#[derive(Clone, Copy)]
pub struct Wait {
    /// To answer.
    pub answer: Duration,
    /// To hold still.
    pub still: Duration,
}

impl Wait {
    /// For what a program does at once, such as showing what is typed.
    pub const SHORT: Self = Self {
        answer: Duration::from_millis(400),
        still: Duration::from_millis(120),
    };
    /// For what may load something, such as a page: shorter ones caught Wikipedia half drawn.
    pub const LONG: Self = Self {
        answer: Duration::from_millis(800),
        still: Duration::from_millis(200),
    };

    /// Until when, if it is `picture` that the screen shows now, for what was done until `done`, begun
    /// after picture `since`.
    pub fn until(self, picture: &Picture, since: u64, done: Instant) -> Instant {
        const MOST: Duration = Duration::from_millis(2_500);
        match picture.at {
            Some(at) if picture.count > since => (at.max(done) + self.still).min(done + MOST),
            // The first picture is worth the wait: without it there is nothing to show.
            _ if picture.count == 0 => done + START,
            _ => done + self.answer,
        }
    }
}

/// What the thread that follows a screen shares.
#[derive(Default)]
pub struct Screen {
    /// The newest picture, and why there are no more, once there are none.
    state: Mutex<(Picture, Option<String>)>,
    /// Counts the eyes that followed it. Only the last one's pictures are taken.
    eyes: AtomicU32,
    changed: Condvar,
    /// The last picture an agent got: most of an act's time would go into making it again.
    shot: Mutex<Option<Arc<Shot>>>,
}

impl Screen {
    #[cfg(any(test, target_os = "linux"))]
    pub fn show(&self, pixels: Vec<u8>, size: [u32; 2]) {
        let on = lock(&self.state).0.on;
        self.show_by(self.eyes.load(Ordering::SeqCst), on, pixels, size);
    }

    /// Goes over to the screen `on`, which looks like this, and gives the number of who follows it.
    pub fn turn_to(&self, on: u32, pixels: Vec<u8>, size: [u32; 2]) -> u32 {
        let eye = self.eyes.fetch_add(1, Ordering::SeqCst) + 1;
        self.show_by(eye, on, pixels, size);
        eye
    }

    /// Whether this eye is still the one.
    fn is_followed_by(&self, eye: u32) -> bool {
        self.eyes.load(Ordering::SeqCst) == eye
    }

    fn show_by(&self, eye: u32, on: u32, pixels: Vec<u8>, size: [u32; 2]) {
        let before = lock(&self.state).0.clone();
        let much = before.on != on || differs(&before, &pixels, size);
        let mut state = lock(&self.state);
        if !self.is_followed_by(eye) {
            return;
        }
        state.1 = None;
        state.0 = Picture {
            pixels: Arc::new(pixels),
            size,
            on,
            count: before.count + 1,
            #[cfg(target_os = "linux")]
            frame: {
                // Reopening a desktop resets count but must not reuse a viewer's cursor.
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            at: if much {
                Some(Instant::now())
            } else {
                before.at
            },
        };
        drop(state);
        self.changed.notify_all();
    }

    fn end(&self, eye: u32, why: String) {
        let mut state = lock(&self.state);
        if self.is_followed_by(eye) {
            state.1 = Some(why);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// The newest picture, or why there are no more.
    pub fn picture(&self) -> Result<Picture, String> {
        let state = lock(&self.state);
        match &state.1 {
            None => Ok(state.0.clone()),
            Some(why) => Err(format!("the screen is gone: {why}")),
        }
    }

    /// Wait for a change without joining the queue of tool calls.
    #[cfg(target_os = "linux")]
    pub fn after(&self, frame: u64) -> Option<Picture> {
        let (state, _) = self
            .changed
            .wait_timeout_while(
                lock(&self.state),
                Duration::from_secs(1),
                |(picture, error)| picture.frame == frame && error.is_none(),
            )
            .unwrap_or_else(PoisonError::into_inner);
        (state.1.is_none() && state.0.count != 0).then(|| state.0.clone())
    }

    /// The picture once the screen answered what was done until `done`, begun after picture `since`: it
    /// changed, then held still for a moment. What never holds still, such as a video, is not waited
    /// for long, nor is what does not answer.
    pub fn settled(&self, since: u64, done: Instant, wait: Wait) -> Result<Picture, String> {
        self.settle(since, done, wait, |_| {})
    }

    /// [`settled`](Self::settled), as an agent gets it. It is made while the screen is waited for.
    pub fn shot(&self, since: u64, done: Instant, wait: Wait) -> Result<Arc<Shot>, String> {
        let mut made = lock(&self.shot).clone().map(Ok);
        let mut make = |picture: &Picture| {
            if !matches!(&made, Some(Ok(shot)) if shot.count == picture.count) {
                made = Some(picture.shot().map(Arc::new));
            }
        };
        let picture = self.settle(since, done, wait, &mut make)?;
        make(&picture);
        let made = made.ok_or("there is no picture")??;
        *lock(&self.shot) = Some(made.clone());
        Ok(made)
    }

    /// Waits as [`settled`](Self::settled) says. `meanwhile` is given each picture that may be the one.
    fn settle(
        &self,
        since: u64,
        done: Instant,
        wait: Wait,
        mut meanwhile: impl FnMut(&Picture),
    ) -> Result<Picture, String> {
        let mut given = 0;
        let mut state = lock(&self.state);
        loop {
            if let Some(why) = &state.1 {
                return Err(format!("the screen is gone: {why}"));
            }
            let picture = &state.0;
            let until = wait.until(picture, since, done);
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(picture.clone());
            }
            if picture.count > since && given != picture.count {
                let picture = picture.clone();
                drop(state);
                given = picture.count;
                meanwhile(&picture);
                state = lock(&self.state);
                continue;
            }
            let waited = self.changed.wait_timeout(state, left);
            state = waited.unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}

/// Shows on `screen` what `eye` sees, at most every `every`, and calls `new` for each picture, until
/// it sees no more, another one follows, or the screen is dropped.
pub fn follow(screen: &Weak<Screen>, mut eye: Eye, every: Duration, new: impl Fn()) {
    let Some(number) = screen.upgrade().map(|it| it.eyes.load(Ordering::SeqCst)) else {
        return;
    };
    loop {
        thread::sleep(every);
        let next = eye.next();
        let Some(screen) = screen.upgrade() else {
            return;
        };
        if !screen.is_followed_by(number) {
            return;
        }
        match next {
            Ok(Some((pixels, size))) => {
                let on = lock(&screen.state).0.on;
                screen.show_by(number, on, pixels, size);
                new();
            }
            Ok(None) => {}
            Err(why) => return screen.end(number, why),
        }
    }
}

/// The first picture `eye` gives, for which starting may take its time.
pub fn first(eye: &mut Eye) -> Result<(Vec<u8>, [u32; 2]), String> {
    let begun = Instant::now();
    while begun.elapsed() < START {
        if let Some(first) = eye.next()? {
            return Ok(first);
        }
    }
    Err("the screen gave no picture".to_owned())
}

/// Blue, green, red and alpha `pixels` as a PNG file.
pub fn png(pixels: &[u8], [width, height]: [u32; 2]) -> Result<Vec<u8>, String> {
    let rgb: Vec<u8> = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[blue, green, red, _]| [red, green, blue])
        .collect();
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    // Filters make a screenshot no smaller, and take three times as long.
    encoder.set_filter(png::Filter::NoFilter);
    let mut writer = encoder.write_header().map_err(|why| why.to_string())?;
    writer
        .write_image_data(&rgb)
        .map_err(|why| why.to_string())?;
    writer.finish().map_err(|why| why.to_string())?;
    Ok(file)
}

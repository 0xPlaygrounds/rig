//! Following a screen: what is on it now, and when it has settled.

use std::fs::{self, File};
use std::os::fd::AsFd;
use std::os::unix::fs::{DirBuilderExt, FileExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_buffer::WlBuffer, wl_output::WlOutput, wl_registry::WlRegistry, wl_shm, wl_shm::WlShm,
    wl_shm_pool::WlShmPool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{Event as FrameEvent, Flags, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};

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
        if owner.is_some_and(|pid| !Path::new("/proc").join(pid).exists()) {
            fs::remove_dir_all(entry.path()).ok();
        }
    }
    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    runtime.join(format!("{prefix}{}-{number}", std::process::id()))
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
fn shrink(pixels: &[u8], from: [u32; 2], to: [u32; 2]) -> Vec<u8> {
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

/// What the thread that follows a screen shares.
#[derive(Default)]
pub struct Screen {
    /// The newest picture, and why there are no more, once there are none.
    state: Mutex<(Picture, Option<String>)>,
    changed: Condvar,
}

impl Screen {
    pub fn show(&self, pixels: Vec<u8>, size: [u32; 2]) {
        let before = lock(&self.state).0.clone();
        let much = differs(&before, &pixels, size);
        let mut state = lock(&self.state);
        state.0 = Picture {
            pixels: Arc::new(pixels),
            size,
            count: before.count + 1,
            at: if much {
                Some(Instant::now())
            } else {
                before.at
            },
        };
        drop(state);
        self.changed.notify_all();
    }

    pub fn end(&self, why: String) {
        lock(&self.state).1 = Some(why);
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

    /// The picture once the screen answered what was just done, begun after picture `since`: it
    /// changed, then held still for a moment, counted from now, since letting go of a key may
    /// change it too. What never holds still, such as a video, is not waited for long.
    pub fn settled(&self, since: u64) -> Result<Picture, String> {
        const ANSWER: Duration = Duration::from_millis(800);
        const STILL: Duration = Duration::from_millis(200);
        const MOST: Duration = Duration::from_millis(2_500);
        let begun = Instant::now();
        let mut state = lock(&self.state);
        loop {
            if let Some(why) = &state.1 {
                return Err(format!("the screen is gone: {why}"));
            }
            let until = match state.0.at {
                Some(at) if state.0.count > since => (at.max(begun) + STILL).min(begun + MOST),
                // The first picture is worth the wait: without it there is nothing to show.
                _ if state.0.count == 0 => begun + START,
                _ => begun + ANSWER,
            };
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(state.0.clone());
            }
            let waited = self.changed.wait_timeout(state, left);
            state = waited.unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Shows what `eye` sees, at most every `every`, until it sees no more or `go_on` says so; why
    /// it ended.
    pub fn follow(&self, mut eye: Eye, every: Duration, mut go_on: impl FnMut() -> bool) -> String {
        while go_on() {
            thread::sleep(every);
            match eye.next() {
                Ok((pixels, size)) => self.show(pixels, size),
                Err(why) => return why,
            }
        }
        "nobody looks any more".to_owned()
    }
}

/// Connects to the compositor at `socket`, or else to the person's own.
pub fn connect<S>(socket: Option<&Path>) -> Result<(GlobalList, EventQueue<S>), String>
where
    S: Dispatch<WlRegistry, GlobalListContents> + 'static,
{
    let connection = match socket {
        Some(socket) => Connection::from_socket(UnixStream::connect(socket).map_err(text)?),
        None => Connection::connect_to_env(),
    };
    registry_queue_init(&connection.map_err(text)?).map_err(text)
}

/// The shape the compositor gives a picture in: format, width, height and bytes a row.
#[derive(Clone, Copy, PartialEq)]
struct Layout(WEnum<wl_shm::Format>, u32, u32, u32);

/// Follows a screen: the compositor answers each request once something on it changed.
pub struct Eye {
    queue: EventQueue<Seen>,
    seen: Seen,
    copier: ZwlrScreencopyManagerV1,
    output: WlOutput,
    shm: WlShm,
    memory: File,
    buffer: Option<(WlBuffer, Layout)>,
}

/// What the compositor said about the frame asked for.
#[derive(Default)]
struct Seen {
    layout: Option<Layout>,
    listed: bool,
    upside_down: bool,
    copied: Option<bool>,
}

impl Eye {
    /// Looks at the first screen there, keeping its memory in `dir`.
    pub fn connect(socket: Option<&Path>, dir: &Path) -> Result<Self, String> {
        let (globals, queue) = connect::<Seen>(socket)?;
        let handle = queue.handle();
        let path = dir.join("picture");
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path);
        Ok(Self {
            copier: globals.bind(&handle, 3..=3, ()).map_err(text)?,
            output: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            shm: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            memory: memory.map_err(text)?,
            buffer: None,
            seen: Seen::default(),
            queue,
        })
    }

    /// The screen, once it changed since the last call; the first time, at once.
    pub fn next(&mut self) -> Result<(Vec<u8>, [u32; 2]), String> {
        use wl_shm::Format as F;
        let handle = self.queue.handle();
        self.seen = Seen::default();
        let frame = self.copier.capture_output(1, &self.output, &handle, ());
        while !self.seen.listed {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        let Some(layout @ Layout(WEnum::Value(format), width, height, stride)) = self.seen.layout
        else {
            return Err("the compositor offers no picture".to_owned());
        };
        if stride != width * 4
            || !matches!(
                format,
                F::Argb8888 | F::Xrgb8888 | F::Abgr8888 | F::Xbgr8888
            )
        {
            return Err(format!(
                "an unexpected picture: {width}x{height} {format:?}"
            ));
        }
        let bytes = stride * height;
        match &self.buffer {
            Some((buffer, before)) if *before == layout => frame.copy_with_damage(buffer),
            _ => {
                self.memory.set_len(bytes.into()).map_err(text)?;
                let signed = |value: u32| i32::try_from(value).map_err(text);
                let pool = self
                    .shm
                    .create_pool(self.memory.as_fd(), signed(bytes)?, &handle, ());
                let (w, h) = (signed(width)?, signed(height)?);
                let buffer = pool.create_buffer(0, w, h, signed(stride)?, format, &handle, ());
                pool.destroy();
                frame.copy(&buffer);
                self.buffer = Some((buffer, layout));
            }
        }
        while self.seen.copied.is_none() {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        frame.destroy();
        if self.seen.copied != Some(true) {
            return Err("the compositor could not copy the screen".to_owned());
        }
        let mut pixels = vec![0; bytes as usize];
        self.memory.read_exact_at(&mut pixels, 0).map_err(text)?;
        // Graphics cards give red first.
        let swapped = matches!(format, F::Abgr8888 | F::Xbgr8888);
        for [first, _, third, alpha] in pixels.as_chunks_mut::<4>().0 {
            if swapped {
                std::mem::swap(first, third);
            }
            // It means nothing in some of the formats.
            *alpha = 255;
        }
        if self.seen.upside_down {
            let rows = pixels.chunks(stride as usize).rev();
            pixels = rows.flatten().copied().collect();
        }
        Ok((pixels, [width, height]))
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Seen {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, ()> for Seen {
    fn event(
        seen: &mut Self,
        _: &ZwlrScreencopyFrameV1,
        event: FrameEvent,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            FrameEvent::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                seen.layout = Some(Layout(format, width, height, stride));
            }
            FrameEvent::BufferDone => seen.listed = true,
            FrameEvent::Flags {
                flags: WEnum::Value(flags),
            } => {
                seen.upside_down = flags.contains(Flags::YInvert);
            }
            FrameEvent::Ready { .. } => seen.copied = Some(true),
            FrameEvent::Failed => seen.copied = Some(false),
            _ => {}
        }
    }
}

delegate_noop!(Seen: ignore WlOutput);
delegate_noop!(Seen: ignore WlShm);
delegate_noop!(Seen: ignore WlShmPool);
delegate_noop!(Seen: ignore WlBuffer);
delegate_noop!(Seen: ignore ZwlrScreencopyManagerV1);

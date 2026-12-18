//! The engine thread of a desktop, whichever display server it runs: one connection driving
//! input, screenshots, and the clipboard, with calls run serially.

use std::fs::File;
use std::os::fd::AsFd;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rig_harness::rig_core::tool::CancelToken;

use crate::error::DesktopError;
use crate::schema::{MAX_TYPE_CHARS, MouseButton, ScrollDir};
use crate::wl::keymap::{KeyStroke, KeymapState};
use crate::wl::{make_pipe, set_nonblocking, signal};

const READY_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(2);
/// How often a waiting call checks whether it was stopped.
const CANCEL_POLL: Duration = Duration::from_millis(50);

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the `screen` tool and the clipboard need from a display server connection.
pub trait Drive {
    /// Verified output size in pixels.
    fn size(&self) -> [u32; 2];
    /// Runs queued calls and the connection's own events until the handle shuts down.
    fn serve(self, rx: &Receiver<Envelope>, wake: &File)
    where
        Self: Sized;
    /// Presses and releases `stroke` with its modifiers held.
    fn key(&mut self, stroke: KeyStroke) -> Result<(), DesktopError>;
    /// The keymap whose dynamic slots type other Unicode.
    fn keymap(&mut self) -> &mut KeymapState;
    /// Gives the display server the current keymap.
    fn upload_keymap(&mut self, deadline: Instant) -> Result<(), DesktopError>;
    /// Presses or releases `button` where the pointer is.
    fn button(&mut self, button: MouseButton, pressed: bool) -> Result<(), DesktopError>;
    /// Turns the wheel one notch.
    fn wheel(&mut self, direction: ScrollDir) -> Result<(), DesktopError>;
    /// Moves the pointer to `at`.
    fn move_to(&mut self, at: [u32; 2]) -> Result<(), DesktopError>;
    /// Captures the whole output or the `[x, y, width, height]` region as a PNG.
    fn screenshot(&mut self, region: Option<[u32; 4]>) -> Result<Screenshot, DesktopError>;
    /// Offers `text` as the isolated clipboard; a `secret` is never read back.
    fn clipboard_set(&mut self, text: String, secret: bool) -> Result<(), DesktopError>;
    /// Reads the isolated clipboard's exact UTF-8 text.
    fn clipboard_get(&mut self) -> Result<String, DesktopError>;

    /// Refuses a point outside the output.
    fn check_coords(&self, [x, y]: [u32; 2]) -> Result<(), DesktopError> {
        let [width, height] = self.size();
        if x >= width || y >= height {
            return Err(DesktopError::InvalidArgs(format!(
                "coordinates [{x}, {y}] out of bounds for {width}x{height} screen"
            )));
        }
        Ok(())
    }

    /// Types `text`, uploading the keymap once per run of at most [`keymap::SLOTS`] distinct
    /// non-QWERTY characters, and stops at `deadline` or when `cancel` fires. Returns the
    /// number of characters typed.
    /// A `secret`'s refusal never names the character it refused.
    fn type_text(
        &mut self,
        text: &str,
        secret: bool,
        deadline: Instant,
        cancel: &CancelToken,
    ) -> Result<usize, DesktopError> {
        let chars = KeymapState::validate_text(text, secret)?;
        if chars.len() > MAX_TYPE_CHARS {
            return Err(DesktopError::InvalidArgs(format!(
                "`type` text exceeds maximum {MAX_TYPE_CHARS} characters"
            )));
        }
        let mut rest = chars.as_slice();
        while !rest.is_empty() {
            let (len, strokes) = self.keymap().plan(rest);
            if self.keymap().needs_upload() {
                self.upload_keymap(deadline)?;
            }
            for stroke in strokes {
                if cancel.is_cancelled() {
                    return Err(DesktopError::Cancelled);
                }
                if Instant::now() >= deadline {
                    return Err(failed("`type` deadline exceeded; stopping input"));
                }
                self.key(stroke)?;
                thread::sleep(Duration::from_millis(8));
            }
            rest = rest.get(len.max(1)..).unwrap_or_default();
        }
        Ok(chars.len())
    }

    /// Moves to `at` and clicks `button` `clicks` times, checking `cancel` before each press.
    fn click(
        &mut self,
        at: [u32; 2],
        button: MouseButton,
        clicks: u8,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.move_to(at)?;
        thread::sleep(Duration::from_millis(12));
        for i in 0..clicks {
            if i > 0 {
                thread::sleep(Duration::from_millis(45));
            }
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            self.button(button, true)?;
            thread::sleep(Duration::from_millis(18));
            self.button(button, false)?;
        }
        Ok(())
    }

    /// Presses `button` at `from`, moves to `to` in steps, and releases; releases the button
    /// even if `cancel` fires mid-drag.
    fn drag(
        &mut self,
        from: [u32; 2],
        to: [u32; 2],
        button: MouseButton,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.check_coords(to)?;
        self.move_to(from)?;
        thread::sleep(Duration::from_millis(15));
        if cancel.is_cancelled() {
            return Err(DesktopError::Cancelled);
        }
        self.button(button, true)?;
        let ([fx, fy], [tx, ty]) = (from, to);
        let steps = 10;
        for step in 1..=steps {
            thread::sleep(Duration::from_millis(16));
            if cancel.is_cancelled() {
                let _ = self.button(button, false);
                return Err(DesktopError::Cancelled);
            }
            if let Err(e) = self.move_to([lerp(fx, tx, step, steps), lerp(fy, ty, step, steps)]) {
                let _ = self.button(button, false);
                return Err(e);
            }
        }
        thread::sleep(Duration::from_millis(40));
        self.button(button, false)
    }

    /// Moves to `at` and emits `amount` discrete wheel steps, stopping early if `cancel` fires.
    fn scroll(
        &mut self,
        at: [u32; 2],
        direction: ScrollDir,
        amount: u32,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.move_to(at)?;
        thread::sleep(Duration::from_millis(10));
        for _ in 0..amount {
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            self.wheel(direction)?;
            thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }
}

fn lerp(a: u32, b: u32, step: u32, steps: u32) -> u32 {
    let (a, b) = (i64::from(a), i64::from(b));
    u32::try_from(a + (b - a) * i64::from(step) / i64::from(steps)).unwrap_or(0)
}

/// Runs every queued call on `engine`, refusing expired ones. `false` once the handle shut
/// down.
pub(crate) fn run_jobs(engine: &mut dyn Drive, rx: &Receiver<Envelope>) -> bool {
    loop {
        match rx.try_recv() {
            Ok(Envelope { job, deadline }) if Instant::now() >= deadline => {
                job(Err(failed(
                    "desktop engine command expired before execution",
                )));
            }
            Ok(Envelope { job, .. }) => job(Ok(&mut *engine)),
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => return false,
        }
    }
}

/// Encoded PNG screenshot returned from the Wayland engine.
#[derive(Debug, Clone)]
pub struct Screenshot {
    /// Captured width in pixels.
    pub width: u32,
    /// Captured height in pixels.
    pub height: u32,
    /// PNG-encoded RGB bytes.
    pub png_bytes: Vec<u8>,
}

pub(crate) struct Envelope {
    job: Box<dyn FnOnce(Result<&mut dyn Drive, DesktopError>) + Send>,
    deadline: Instant,
}

/// Handle to the running desktop engine thread. Callers share it without a lock across their
/// waits, so a slow command never holds up another caller or [`shutdown`](Self::shutdown).
pub struct EngineHandle {
    tx: Mutex<Option<Sender<Envelope>>>,
    wake: File,
    done_rx: Mutex<Receiver<()>>,
    join: Mutex<Option<JoinHandle<()>>>,
    /// Verified output width in pixels.
    pub width: u32,
    /// Verified output height in pixels.
    pub height: u32,
}

impl EngineHandle {
    /// Spawns the engine thread, which runs `connect` and then serves calls until shutdown.
    /// Returns once `connect` has succeeded, or with its error.
    pub fn spawn<E: Drive>(
        connect: impl FnOnce() -> Result<E, DesktopError> + Send + 'static,
    ) -> Result<Self, DesktopError> {
        let (tx, rx) = mpsc::channel::<Envelope>();
        let (wake_rx, wake_tx) = make_pipe()?;
        set_nonblocking(wake_rx.as_fd())?;
        set_nonblocking(wake_tx.as_fd())?;
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let join = thread::Builder::new()
            .name("hd-engine".to_owned())
            .spawn(move || {
                match connect() {
                    Ok(engine) => {
                        let _ = ready_tx.send(Ok(engine.size()));
                        engine.serve(&rx, &File::from(wake_rx));
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
                let _ = done_tx.send(());
            })
            .map_err(|e| failed(format!("failed to spawn desktop engine thread: {e}")))?;

        match ready_rx.recv_timeout(READY_TIMEOUT) {
            Ok(Ok([width, height])) => Ok(Self {
                tx: Mutex::new(Some(tx)),
                wake: File::from(wake_tx),
                done_rx: Mutex::new(done_rx),
                join: Mutex::new(Some(join)),
                width,
                height,
            }),
            Ok(Err(e)) => {
                let _ = done_rx.recv_timeout(SHUTDOWN_JOIN_TIMEOUT);
                Err(e)
            }
            Err(_) => Err(failed("timed out waiting for desktop engine readiness")),
        }
    }

    /// Runs `work` on the engine thread and waits for its result until `deadline`, plus a
    /// second of slack, or until `cancel` fires. Work still queued at `deadline`, or when
    /// `cancel` has fired, is refused without running, so a stopped call never acts.
    pub fn run<T: Send + 'static>(
        &self,
        deadline: Instant,
        cancel: &CancelToken,
        work: impl FnOnce(&mut dyn Drive) -> Result<T, DesktopError> + Send + 'static,
    ) -> Result<T, DesktopError> {
        if cancel.is_cancelled() {
            return Err(DesktopError::Cancelled);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        let token = cancel.clone();
        let job: Box<dyn FnOnce(Result<&mut dyn Drive, DesktopError>) + Send> =
            Box::new(move |engine| {
                let result = engine.and_then(|engine| {
                    if token.is_cancelled() {
                        return Err(DesktopError::Cancelled);
                    }
                    work(engine)
                });
                let _ = reply_tx.send(result);
            });
        let tx = lock(&self.tx)
            .clone()
            .ok_or_else(|| failed("desktop engine is shut down"))?;
        tx.send(Envelope { job, deadline })
            .map_err(|_| failed("desktop engine thread is no longer running"))?;
        drop(tx);
        signal(&self.wake);
        let end = deadline + Duration::from_secs(1);
        loop {
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(failed("desktop engine command timed out"));
            }
            match reply_rx.recv_timeout(left.min(CANCEL_POLL)) {
                Ok(result) => return result,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(failed("desktop engine thread is no longer running"));
                }
            }
        }
    }

    /// Stops the engine thread with a bounded wait so close cannot hang indefinitely.
    pub fn shutdown(&self) {
        if lock(&self.tx).take().is_some() {
            signal(&self.wake);
        }
        let done = lock(&self.done_rx)
            .recv_timeout(SHUTDOWN_JOIN_TIMEOUT)
            .is_ok();
        let join = lock(&self.join).take();
        if done && let Some(join) = join {
            let _ = join.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

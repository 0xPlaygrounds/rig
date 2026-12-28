//! Seeing the main screen, through ScreenCaptureKit.

use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AllocAnyThread, DefinedClass, define_class, msg_send};
use objc2_core_foundation::CFRetained;
use objc2_core_graphics::{
    CGDisplayCopyDisplayMode, CGDisplayMode, CGMainDisplayID, kCGColorSpaceSRGB,
};
use objc2_core_media::{CMSampleBuffer, CMTime};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferGetHeight, CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};
use objc2_foundation::{NSArray, NSError};
use objc2_screen_capture_kit::{
    SCContentFilter, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamDelegate,
    SCStreamOutput, SCStreamOutputType,
};

use crate::screen::{START, lock};

/// Blue, green, red and alpha, a byte each.
const BGRA: u32 = u32::from_be_bytes(*b"BGRA");

/// What the system last said of the screen.
#[derive(Default)]
struct Told {
    /// The newest picture, until it is taken.
    frame: Option<(Vec<u8>, [u32; 2])>,
    /// Why there are no more.
    ended: Option<String>,
}

#[derive(Default)]
struct Frames {
    told: Mutex<Told>,
    changed: Condvar,
}

impl Frames {
    fn tell(&self, what: impl FnOnce(&mut Told)) {
        what(&mut lock(&self.told));
        self.changed.notify_all();
    }
}

define_class!(
    // SAFETY: NSObject asks nothing of its subclasses, and this has no `Drop`.
    #[unsafe(super(NSObject))]
    #[name = "RigComputerUseFrames"]
    #[ivars = Arc<Frames>]
    struct Receiver;

    // SAFETY: it asks nothing.
    unsafe impl NSObjectProtocol for Receiver {}

    // SAFETY: the method has the signature the protocol gives it.
    unsafe impl SCStreamOutput for Receiver {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        fn output(&self, _: &SCStream, sample: &CMSampleBuffer, _: SCStreamOutputType) {
            // SAFETY: the sample is valid for the length of this call. One without a picture says that
            // nothing changed.
            let picture = unsafe { sample.image_buffer() };
            if let Some(frame) = picture.and_then(|picture| copy(&picture)) {
                self.ivars().tell(|told| told.frame = Some(frame));
            }
        }
    }

    // SAFETY: the method has the signature the protocol gives it.
    unsafe impl SCStreamDelegate for Receiver {
        #[unsafe(method(stream:didStopWithError:))]
        fn stopped(&self, _: &SCStream, error: &NSError) {
            let why = error.localizedDescription().to_string();
            self.ivars().tell(|told| told.ended = Some(why));
        }
    }
);

fn copy(picture: &CVPixelBuffer) -> Option<(Vec<u8>, [u32; 2])> {
    let (width, height) = (
        CVPixelBufferGetWidth(picture),
        CVPixelBufferGetHeight(picture),
    );
    let across = CVPixelBufferGetBytesPerRow(picture);
    let flags = CVPixelBufferLockFlags::ReadOnly;
    // SAFETY: it is let go of below, before the picture can go.
    if unsafe { CVPixelBufferLockBaseAddress(picture, flags) } != 0 {
        return None;
    }
    let base = CVPixelBufferGetBaseAddress(picture).cast::<u8>();
    let mut pixels = Vec::with_capacity(width * height * 4);
    if !base.is_null() && across >= width * 4 {
        for row in 0..height {
            // SAFETY: while locked, the picture is `height` rows of `across` bytes, of which the first
            // `width * 4` are asked for.
            let row = unsafe { std::slice::from_raw_parts(base.add(row * across), width * 4) };
            pixels.extend_from_slice(row);
        }
    }
    // SAFETY: it was locked above with the same flags.
    unsafe { CVPixelBufferUnlockBaseAddress(picture, flags) };
    for [.., alpha] in pixels.as_chunks_mut::<4>().0 {
        *alpha = 255;
    }
    let whole = pixels.len() == width * height * 4 && !pixels.is_empty();
    whole.then_some((pixels, [width as u32, height as u32]))
}

/// Follows the main screen: the system sends a picture whenever something on it changed.
pub struct Eye {
    stream: Retained<SCStream>,
    receiver: Retained<Receiver>,
}

// SAFETY: a stream may be used from any thread, and what the receiver holds is behind a lock.
unsafe impl Send for Eye {}

/// What there is to see, on its way from the thread that found out.
struct Content(Retained<SCShareableContent>);

// SAFETY: it does not change once made.
unsafe impl Send for Content {}

fn reason(error: *mut NSError) -> String {
    // SAFETY: the system hands over a valid error or none.
    let error = unsafe { error.as_ref() };
    error.map_or_else(
        || "no reason given".to_owned(),
        |error| error.localizedDescription().to_string(),
    )
}

impl Eye {
    pub fn open() -> Result<Self, String> {
        let failed = |why: String| format!("macOS does not show the screen: {why}");
        let late = |_| failed("it did not answer in time".to_owned());
        let (tell, told) = channel();
        let answer = RcBlock::new(
            move |content: *mut SCShareableContent, error: *mut NSError| {
                // SAFETY: the system hands over valid content or none.
                let content = unsafe { Retained::retain(content) };
                tell.send(content.map(Content).ok_or_else(|| reason(error)))
                    .ok();
            },
        );
        // SAFETY: the block takes what this gives.
        unsafe { SCShareableContent::getShareableContentWithCompletionHandler(&answer) };
        let Content(content) = told.recv_timeout(START).map_err(late)?.map_err(failed)?;

        let main = CGMainDisplayID();
        // SAFETY: these only read.
        let displays = unsafe { content.displays() };
        let display = displays
            .iter()
            .find(|display| unsafe { display.displayID() } == main);
        let display = display.ok_or_else(|| failed("it has no main screen".to_owned()))?;
        // In the screen's own pixels, of which a point may be several.
        let mode: Option<CFRetained<CGDisplayMode>> = CGDisplayCopyDisplayMode(main);
        let width = CGDisplayMode::pixel_width(mode.as_deref());
        let height = CGDisplayMode::pixel_height(mode.as_deref());

        let frames = Arc::new(Frames::default());
        let receiver = Receiver::alloc().set_ivars(frames);
        // SAFETY: NSObject's `init` takes nothing.
        let receiver: Retained<Receiver> = unsafe { msg_send![super(receiver), init] };
        let queue = DispatchQueue::new("rig-computer-use-screen", None);
        // SAFETY: all of it is given what its documentation asks for, and the receiver outlives the
        // stream, as `Eye` keeps both.
        let stream = unsafe {
            let filter = SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                &display,
                &NSArray::new(),
            );
            let how = SCStreamConfiguration::new();
            how.setWidth(width);
            how.setHeight(height);
            how.setPixelFormat(BGRA);
            how.setColorSpaceName(kCGColorSpaceSRGB);
            how.setShowsCursor(true);
            // A dozen a second at most: this screen is large, and often moves somewhere.
            how.setMinimumFrameInterval(CMTime::new(8, 100));
            let stream = SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &how,
                Some(ProtocolObject::from_ref(&*receiver)),
            );
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    ProtocolObject::from_ref(&*receiver),
                    SCStreamOutputType::Screen,
                    Some(&queue),
                )
                .map_err(|why| failed(why.localizedDescription().to_string()))?;
            stream
        };
        let eye = Self { stream, receiver };
        let (tell, told) = channel();
        let answer = RcBlock::new(move |error: *mut NSError| {
            let done = if error.is_null() {
                Ok(())
            } else {
                Err(reason(error))
            };
            tell.send(done).ok();
        });
        // SAFETY: the block takes what this gives.
        unsafe { eye.stream.startCaptureWithCompletionHandler(Some(&answer)) };
        told.recv_timeout(START).map_err(late)?.map_err(failed)?;
        Ok(eye)
    }

    /// The screen, once it changed since the last call, or nothing if it did not for a moment.
    pub fn next(&mut self) -> Result<Option<(Vec<u8>, [u32; 2])>, String> {
        let frames = self.receiver.ivars();
        let told = lock(&frames.told);
        let waited = frames
            .changed
            .wait_timeout_while(told, Duration::from_millis(250), |told| {
                told.frame.is_none() && told.ended.is_none()
            });
        let mut told = waited.unwrap_or_else(PoisonError::into_inner).0;
        match told.ended.clone() {
            Some(why) => Err(why),
            None => Ok(told.frame.take()),
        }
    }
}

impl Drop for Eye {
    fn drop(&mut self) {
        // SAFETY: nothing waits for the answer.
        unsafe { self.stream.stopCaptureWithCompletionHandler(None) };
    }
}

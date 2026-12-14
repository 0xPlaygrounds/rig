//! Opt-in retention of frames read by the offline and HTTP drivers.

use std::sync::{Arc, Mutex, Weak};

use futures::TryStreamExt;

use super::{Encoded, Mode, Request, Response, Wire, WireFrame, decode_reply};
use crate::driver::{Exchange, Model, Opening, Transport};
use crate::error::ProviderError;
use crate::http_client::DynHttpClient;

/// An immutable prefix of the frames read before classification, including
/// rejected frames. These are sensitive, unredacted payloads after framing,
/// not HTTP chunks or the reconstructed response. Do not log them.
///
/// ```
/// use rig_core::wire::{FramePrefix, Mode, WireFrame};
/// use rig_core::providers::openai::OpenAIConfig;
/// use rig_core::decision::{DecisionRequest, Question};
/// let wire = OpenAIConfig::new("test").decisions("model");
/// let request = DecisionRequest::new("yes", vec![Question::predicate(None, "agrees")]);
/// let frames = [WireFrame::Text("{".into())];
/// let (result, prefix) = FramePrefix::decode(&wire, &request, Mode::Unary, frames, 1, 128);
/// assert!(result.is_err());
/// assert_eq!(prefix.frames().len(), 1);
/// ```
pub struct FramePrefix {
    frames: Vec<(usize, WireFrame)>,
    entries: usize,
    bytes: usize,
    limited: bool,
}

impl std::fmt::Debug for FramePrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FramePrefix")
            .field("frames", &self.frames.len())
            .field("limited", &self.limited)
            .finish()
    }
}

impl FramePrefix {
    fn new(entries: usize, bytes: usize) -> Self {
        Self {
            frames: Vec::new(),
            entries,
            bytes,
            limited: false,
        }
    }

    fn record(&mut self, reply: &mut Option<usize>, frame: &WireFrame) {
        if self.limited {
            return;
        }
        let len = frame.as_bytes().len();
        if self.entries == 0 || len > self.bytes {
            self.limited = true;
            return;
        }
        self.entries -= 1;
        self.bytes -= len;
        let id = *reply.get_or_insert(self.frames.len());
        self.frames.push((id, frame.clone()));
    }

    /// Pairs of reply identifier and frame in read order. The identifier is
    /// the position of that reply's first frame here, not an attempt number.
    /// Only frames with the same identifier belong to the same reply.
    pub fn frames(&self) -> &[(usize, WireFrame)] {
        &self.frames
    }

    /// Whether a frame would have exceeded either budget. False does not
    /// imply a complete reply: decoding can stop early or be cancelled.
    pub fn limited(&self) -> bool {
        self.limited
    }

    /// Run [`decode_reply`] unchanged, retaining at most `entries` whole
    /// frames totalling at most `bytes` payload bytes. Stop recording at the
    /// first frame that does not fit, without stopping decoding.
    pub fn decode<W: Wire<Frame = WireFrame>>(
        wire: &W,
        request: &Request<W>,
        mode: Mode,
        frames: impl IntoIterator<Item = WireFrame>,
        entries: usize,
        bytes: usize,
    ) -> (Result<Response<W>, ProviderError>, Self) {
        let mut prefix = Self::new(entries, bytes);
        let mut reply = None;
        let frames = frames
            .into_iter()
            .inspect(|frame| prefix.record(&mut reply, frame));
        (decode_reply(wire, request, mode, frames), prefix)
    }
}

#[derive(Clone)]
struct Capture {
    http: DynHttpClient,
    prefix: Weak<Mutex<FramePrefix>>,
}

impl<W: Wire<Payload = Encoded, Frame = WireFrame>> Transport<W> for Capture {
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        let opening = <DynHttpClient as Transport<W>>::send(&self.http, payload, exchange);
        let prefix = self.prefix.clone();
        Opening::new(async move {
            let mut reply = None;
            Ok(opening.await?.map_frames(move |frames| {
                frames.inspect_ok(move |frame| {
                    if let Some(prefix) = prefix.upgrade() {
                        crate::lock(&prefix).record(&mut reply, frame);
                    }
                })
            }))
        })
    }
}

impl<W: Wire<Payload = Encoded, Frame = WireFrame>> Model<W> {
    /// Capture sensitive HTTP reply frames until the returned function is
    /// called or dropped. Use a dedicated model for one call. All clones,
    /// retries and hedges share the `entries` and payload `bytes` budgets
    /// of [`FramePrefix::decode`]. Includes losing replies, not their
    /// outcome or winner identity. HTTP errors before framing leave no frame.
    ///
    /// Call the function after finishing or dropping the call or stream.
    /// Calling it earlier seals only the prefix so far. Neither case drains
    /// the stream. Dropping the function discards the capture.
    pub fn capture_frames(
        self,
        entries: usize,
        bytes: usize,
    ) -> (Model<W, impl Transport<W>>, impl FnOnce() -> FramePrefix) {
        let prefix = Arc::new(Mutex::new(FramePrefix::new(entries, bytes)));
        let model = self.map_transport(|_, http| Capture {
            http,
            prefix: Arc::downgrade(&prefix),
        });
        (model, move || {
            std::mem::replace(&mut *crate::lock(&prefix), FramePrefix::new(0, 0))
        })
    }
}

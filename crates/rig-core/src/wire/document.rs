//! What reads one reply: a [`Reader`] pairs a wire's decoder with the
//! document its events rebuild. Every known event of a reply whose
//! transport reported no whole document reaches the document before the
//! decoder decodes it, and what the document finishes with is the reply's
//! `raw`. A completion decoder cannot write `raw` itself, so a streamed
//! reply's `raw` has one owner per wire.
//!
//! ```
//! use rig_core::operation::Embedding;
//! use rig_core::wire::{Json, Reader, WireFrame};
//!
//! // An embedding reply that is one JSON document, which `Json` records.
//! fn reader() -> Reader<Embedding, WireFrame> {
//!     Reader::free(Json)
//! }
//! ```

use crate::error::ProviderError;
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::reply::Note;
use crate::wire::{Decoder, Flow, Free, Operation, Out, WireEvent, WireFrame};

/// One reply's decoder and the document its events rebuild, which
/// [`Wire::decoder`](super::Wire::decoder) makes afresh for each reply.
pub struct Reader<Op: Operation, Frame = WireFrame>(pub(crate) Box<dyn Read<Op, Frame>>);

impl<Op: Operation, Frame> Reader<Op, Frame> {
    /// Read with `decoder`, and record as `raw` what `document` rebuilds.
    /// The document is made at the reply's first known event, and never for
    /// a reply the transport reported whole.
    pub fn new<D, R>(decoder: D, document: fn() -> R) -> Self
    where
        D: Decoder<Op, Frame> + WasmCompatSend + WasmCompatSync + 'static,
        R: Reassemble<D::Event>,
    {
        Self::paired(decoder, Some(document))
    }

    /// Read with a `decoder` that records `raw` itself, which only an
    /// operation with [`Free`] events lets it. A completion wire must name
    /// the document that rebuilds its reply:
    ///
    /// ```compile_fail,E0271
    /// use rig_core::operation::Completion;
    /// use rig_core::providers::openai::responses_api::streaming::ResponsesDecoder;
    /// use rig_core::wire::Reader;
    ///
    /// let _ = Reader::<Completion>::free(ResponsesDecoder::new());
    /// ```
    pub fn free<D>(decoder: D) -> Self
    where
        Op: Operation<Emit = Free>,
        D: Decoder<Op, Frame> + WasmCompatSend + WasmCompatSync + 'static,
    {
        Self::paired(decoder, None::<fn() -> Unrecorded>)
    }

    /// Read a completion without its document, for a decoder's own tests.
    #[cfg(test)]
    pub(crate) fn undocumented<D>(decoder: D) -> Self
    where
        D: Decoder<Op, Frame> + WasmCompatSend + WasmCompatSync + 'static,
    {
        Self::paired(decoder, None::<fn() -> Unrecorded>)
    }

    fn paired<D, R>(decoder: D, make: Option<fn() -> R>) -> Self
    where
        D: Decoder<Op, Frame> + WasmCompatSend + WasmCompatSync + 'static,
        R: Reassemble<D::Event>,
    {
        Self(Box::new(Paired {
            decoder,
            make,
            document: None,
        }))
    }
}

/// A [`Reader`] with its decoder and document erased.
pub(crate) trait Read<Op: Operation, Frame>: WasmCompatSend + WasmCompatSync {
    /// Classify and decode one frame.
    fn read(&mut self, frame: Frame, out: Out<'_, Op>) -> Result<Flow, ProviderError>;

    /// [`Decoder::eof`].
    fn eof(&mut self, out: Out<'_, Op>) -> Result<Flow, ProviderError>;

    /// The document so far, once: a frame read after it rebuilds nothing.
    fn finish(&mut self) -> Option<serde_json::Value>;
}

struct Paired<D, R> {
    decoder: D,
    make: Option<fn() -> R>,
    document: Option<R>,
}

impl<Op, Frame, D, R> Read<Op, Frame> for Paired<D, R>
where
    Op: Operation,
    D: Decoder<Op, Frame> + WasmCompatSend + WasmCompatSync,
    R: Reassemble<D::Event>,
{
    fn read(&mut self, frame: Frame, mut out: Out<'_, Op>) -> Result<Flow, ProviderError> {
        match self.decoder.classify(frame) {
            WireEvent::Known(event) => {
                if !out.state.whole {
                    if let Some(make) = self.make.take() {
                        self.document = Some(make());
                    }
                    if let Some(document) = &mut self.document {
                        document.absorb(&event);
                    }
                }
                self.decoder.decode(event, out)
            }
            WireEvent::Unknown { event_type, value } => {
                let size = crate::json_utils::json_len(&value);
                out.note(Note::Unmodeled(event_type, size));
                out.unknown(value);
                Ok(Flow::More)
            }
            WireEvent::Corrupt(error) => Err(error.into()),
        }
    }

    fn eof(&mut self, out: Out<'_, Op>) -> Result<Flow, ProviderError> {
        self.decoder.eof(out)
    }

    fn finish(&mut self) -> Option<serde_json::Value> {
        self.make = None;
        self.document.take().map(R::finish)
    }
}

/// The document of a reader that has none.
enum Unrecorded {}

impl<Event> Reassemble<Event> for Unrecorded {
    fn absorb(&mut self, _event: &Event) {
        match *self {}
    }

    fn finish(self) -> serde_json::Value {
        match self {}
    }
}

/// Rebuilds one reply's provider document from its decoder's events.
///
/// A fresh value per reply. `absorb` sees every known event of the reply,
/// in arrival order, before the decoder decodes it; unknown and corrupt
/// frames never reach it. `finish` runs once, when the reply ends, fails or
/// is cut short; a reply that did not end yields the document so far, and
/// one with no known event has none.
pub trait Reassemble<Event>: WasmCompatSend + WasmCompatSync + 'static {
    /// Absorb one known event of the reply.
    fn absorb(&mut self, event: &Event);

    /// The document the absorbed events add up to. `Null` records none.
    fn finish(self) -> serde_json::Value;
}

/// An empty document records no reply.
pub(crate) fn object_or_null(
    fields: serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    if fields.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::Value::Object(fields)
    }
}

/// Keep `value` at `key` of a document being rebuilt: a non-null value
/// replaces, and `null` only fills an absent field. A value equal to the
/// one held, as most fields restate in every event, is not copied again.
/// When both are objects with identical key sets in the same order, changed
/// fields update in place so unchanged nested subtrees are not cloned.
pub(crate) fn keep(
    map: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
    value: &serde_json::Value,
) {
    match map.get_mut(key) {
        Some(held) if !value.is_null() => update_value(held, value),
        Some(_) => {}
        None => {
            map.insert(key.to_owned(), value.clone());
        }
    }
}

fn update_value(held: &mut serde_json::Value, value: &serde_json::Value) {
    if held == value {
        return;
    }
    if let (serde_json::Value::Object(held_map), serde_json::Value::Object(new_map)) =
        (&mut *held, value)
        && held_map.len() == new_map.len()
        && held_map.keys().eq(new_map.keys())
    {
        for ((_, held_val), (_, new_val)) in held_map.iter_mut().zip(new_map.iter()) {
            update_value(held_val, new_val);
        }
        return;
    }
    *held = value.clone();
}

/// The value at `key`, made an empty `kind` (a list or an object) when it is
/// absent or of another type.
pub(crate) fn slot<'a, T: Default>(
    map: &'a mut serde_json::Map<String, serde_json::Value>,
    key: &str,
    kind: fn(T) -> serde_json::Value,
) -> Option<&'a mut serde_json::Value> {
    if !map.contains_key(key) {
        map.insert(key.to_owned(), kind(T::default()));
    }
    let slot = map.get_mut(key)?;
    if std::mem::discriminant(slot) != std::mem::discriminant(&kind(T::default())) {
        *slot = kind(T::default());
    }
    Some(slot)
}

/// The list at `key` of `item`, made empty when it is absent or not a
/// list. `None` when `item` is not an object.
pub(crate) fn list<'a>(
    item: &'a mut serde_json::Value,
    key: &str,
) -> Option<&'a mut Vec<serde_json::Value>> {
    slot(item.as_object_mut()?, key, serde_json::Value::Array)?.as_array_mut()
}

/// The document `frames` rebuild: each frame `decoder` classifies as known
/// is handed to `reassembler`, as the driver hands it.
#[cfg(test)]
pub(crate) fn rebuild<Op, F, D, R>(
    decoder: &D,
    mut reassembler: R,
    frames: impl IntoIterator<Item = F>,
) -> serde_json::Value
where
    Op: Operation,
    D: super::Decoder<Op, F>,
    R: Reassemble<D::Event>,
{
    for frame in frames {
        if let super::WireEvent::Known(event) = decoder.classify(frame) {
            reassembler.absorb(&event);
        }
    }
    reassembler.finish()
}

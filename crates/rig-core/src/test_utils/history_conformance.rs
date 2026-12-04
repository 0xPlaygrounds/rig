//! Decoding a wire's frames the way the driver does, for tests: the
//! partial response a reply cut off leaves (a whole reply is
//! [`decode_reply`](crate::wire::decode_reply)'s). The history conformance
//! suite (the unpublished `rig-history-conformance` crate) and provider
//! tests build on these.

use serde_json::Value;

use crate::completion::{CompletionRequest, CompletionResponse};
use crate::driver::Emitted;
use crate::operation::Completion;
use crate::session::{Input, Machine};
use crate::streaming::{Item, StreamEvent};
use crate::wire::{Call, Mode, Operation, Reply, Wire};

/// What a reply cut off after `frames` leaves: the partial response a
/// consumer reads, with no provider end unless the frames carried it.
pub fn partial<W: Wire<Op = Completion>>(
    wire: &W,
    mode: Mode,
    frames: impl IntoIterator<Item = W::Frame>,
) -> (CompletionResponse, bool) {
    let (response, ended, _) = cut(wire, mode, frames);
    (response, ended)
}

/// [`partial`], with the items the consumer took, as a runtime that folds
/// them with [`delivered`](crate::streaming::delivered) holds them.
pub fn cut<W: Wire<Op = Completion>>(
    wire: &W,
    mode: Mode,
    frames: impl IntoIterator<Item = W::Frame>,
) -> (CompletionResponse, bool, Vec<Item<StreamEvent>>) {
    let describe = wire.describe();
    let request = CompletionRequest::new("restate");
    let fold = Completion::fold(&request, &mut Call::new(&describe, mode));
    let mut reply = crate::driver::Reply::new(fold, wire.decoder(), Some(wire.reassembler()));
    let mut emitted = Emitted::<Completion>::default();
    let mut failure = None;
    for frame in frames {
        match reply.step(std::time::Duration::ZERO, Input::Frame(frame), &mut emitted) {
            Ok(std::ops::ControlFlow::Continue(())) => {}
            Ok(std::ops::ControlFlow::Break(())) => break,
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
    }
    let mut shared = reply.state;
    let mut items = Vec::new();
    while let Some(item) = shared.take(&mut emitted.events) {
        match item {
            Ok(item) => items.push(item),
            Err(error) => {
                failure.get_or_insert(error);
            }
        }
    }
    let ended = shared.end.is_some();
    let response = shared.fold.partial(
        shared.end.as_ref(),
        &reply_of(describe.name),
        failure.as_ref(),
    );
    (response, ended, items)
}

fn reply_of(provider: &str) -> Reply {
    Reply {
        provider: provider.to_owned(),
        raw: Value::Null,
        provider_request_id: None,
    }
}

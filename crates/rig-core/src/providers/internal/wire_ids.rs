//! How a request spells its tool calls' ids on a wire that requires one. A
//! provider's id is sent as it is; an id rig issued is spelled as a
//! request-local alias, `tool-<n>` in order of first appearance, passed
//! through the target's id rules and taken by no other id of the request.
//! The spelling is deterministic, so the same history always encodes to the
//! same bytes. Encoders spell calls and results with [`WireIds::of`].

use std::borrow::{Borrow, Cow};
use std::collections::{HashMap, HashSet};

use crate::message::{AssistantContent, CallId, Message};

/// The wire spelling of every tool call and result of one request's
/// history, borrowed from it: only an alias is allocated.
#[derive(Debug, Default)]
pub struct WireIds<'h> {
    by_call: HashMap<&'h CallId, Cow<'h, str>>,
}

impl<'h> WireIds<'h> {
    /// The spelling of every call and result in `history` for `model` on
    /// `target`: a provider id as it stands, and an id rig issued as its
    /// `tool-<n>` alias passed through the target's id rules, so every id a
    /// request sends is one the wire accepts. No alias takes an id a hosted
    /// item holds ([`ReplayTarget::hosted_pair`]).
    ///
    /// [`ReplayTarget::hosted_pair`]: crate::completion::ReplayTarget::hosted_pair
    pub fn for_target(
        history: &'h [impl Borrow<Message>],
        target: &dyn crate::completion::ReplayTarget,
        model: &str,
    ) -> Self {
        fn blocks(message: &Message) -> &[AssistantContent] {
            match message {
                Message::Assistant(turn) => &turn.content,
                _ => &[],
            }
        }
        let ids = || {
            history.iter().flat_map(|message| {
                let message = message.borrow();
                blocks(message)
                    .iter()
                    .filter_map(AssistantContent::as_tool_call)
                    .map(|call| &call.id)
                    .chain(message.results().map(|result| &result.call))
            })
        };
        let count = ids().count();
        if count == 0 {
            return Self::default();
        }
        let mut by_call = HashMap::with_capacity(count / 2 + 1);
        let mut local = Vec::new();
        for id in ids() {
            match id {
                CallId::Provider(provider) => {
                    by_call
                        .entry(id)
                        .or_insert_with(|| Cow::Borrowed(provider.as_str()));
                }
                CallId::Local(_) => local.push(id),
            }
        }
        if local.is_empty() {
            return Self { by_call };
        }
        // Even provider and hosted ids after the first local call are reserved.
        let mut used: HashSet<_> = by_call.values().cloned().collect();
        for block in history.iter().flat_map(|message| blocks(message.borrow())) {
            if let AssistantContent::Opaque(opaque) = block
                && let Some((_, id)) = target.hosted_pair(&opaque.item)
            {
                used.insert(Cow::Owned(id));
            }
        }
        let mut next = 0usize;
        for id in local {
            by_call.entry(id).or_insert_with(|| {
                loop {
                    let alias = target.normalize_tool_call_id(&format!("tool-{next}"), model, None);
                    next += 1;
                    if used.insert(Cow::Owned(alias.clone())) {
                        break Cow::Owned(alias);
                    }
                }
            });
        }
        Self { by_call }
    }

    /// The wire spelling of `call`, when it is in the history.
    pub fn of(&self, call: &CallId) -> Option<&str> {
        self.by_call.get(call).map(|spelled| &**spelled)
    }

    /// The wire spelling of `call`: [`Self::of`], or the id as it stands for
    /// one outside the history the spellings were made for.
    pub fn spell(&self, call: &CallId) -> String {
        self.of(call)
            .map_or_else(|| call.wire().into_owned(), str::to_owned)
    }
}

/// `id` in the alphabet most wires take for call ids, `[A-Za-z0-9_-]`,
/// cut to `max` characters: every other character becomes `_`.
pub fn legal_call_id(id: &str, max: usize) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(max)
        .collect()
}

/// pi's `shortHash`: two 32-bit multiplicative hashes of the UTF-16 code
/// units, written in base 36.
pub(crate) fn short_hash(text: &str) -> String {
    fn base36(mut value: u32) -> String {
        let mut digits = Vec::new();
        loop {
            digits.push(char::from_digit(value % 36, 36).unwrap_or('0'));
            value /= 36;
            if value == 0 {
                break;
            }
        }
        digits.iter().rev().collect()
    }
    let (mut h1, mut h2) = (0xdead_beef_u32, 0x41c6_ce57_u32);
    for unit in text.encode_utf16().map(u32::from) {
        h1 = (h1 ^ unit).wrapping_mul(2_654_435_761);
        h2 = (h2 ^ unit).wrapping_mul(1_597_334_677);
    }
    h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2_246_822_507)
        ^ (h2 ^ (h2 >> 13)).wrapping_mul(3_266_489_909);
    h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2_246_822_507)
        ^ (h1 ^ (h1 >> 13)).wrapping_mul(3_266_489_909);
    format!("{}{}", base36(h2), base36(h1))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
pub(crate) mod tests;

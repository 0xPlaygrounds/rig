//! A family-typed handler key. A `Key<F>` is a
//! [`HandlerKey`] plus a proof, at the type level, of the family the
//! handler under it serves; it holds no reference to a dispatcher.
//!
//! ```
//! use rig_core::{completion::CompletionRequest, effect::Key};
//!
//! let key = Key::<CompletionRequest>::new_unchecked("model".into());
//! assert_eq!(key.as_str(), "model");
//! ```
//!
//! A key of one family is not a key of another:
//!
//! ```compile_fail,E0308
//! use rig_core::{completion::CompletionRequest, effect::{Key, ToolCallRequest}};
//!
//! let tool: Key<ToolCallRequest> = Key::new_unchecked("tool:add".into());
//! let _model: Key<CompletionRequest> = tool;
//! ```

use std::{fmt, hash::Hash, marker::PhantomData};

use serde::{Deserialize, Serialize};

use super::{Family, HandlerKey};

/// A handler key tagged with its effect family. Serializes as the underlying
/// string without the family tag. Deserialization and [`Self::new_unchecked`]
/// do not validate a registration; hosts must ensure the key serves `F`.
/// Implements `Send + Sync` independently of `F`.
#[derive(Serialize, Deserialize)]
#[serde(transparent, bound = "")]
pub struct Key<F: Family> {
    raw: HandlerKey,
    #[serde(skip)]
    _family: PhantomData<fn() -> F>,
}

impl<F: Family> Key<F> {
    /// Assert that `raw` serves `F`. The one place a family is asserted
    /// rather than proven: for a host that registered the handler itself
    /// and knows what it serves. A wrong assertion fails at bind time
    /// (`HandlerUnavailable`) or at the first dispatch, not silently.
    pub const fn new_unchecked(raw: HandlerKey) -> Self {
        Self {
            raw,
            _family: PhantomData,
        }
    }

    /// The wire key.
    pub const fn raw(&self) -> &HandlerKey {
        &self.raw
    }

    /// The wire key, by value.
    pub fn into_raw(self) -> HandlerKey {
        self.raw
    }

    /// The key as a string.
    pub fn as_str(&self) -> &str {
        self.raw.as_str()
    }
}

impl<F: Family> From<Key<F>> for HandlerKey {
    fn from(key: Key<F>) -> Self {
        key.raw
    }
}

impl<F: Family> AsRef<HandlerKey> for Key<F> {
    fn as_ref(&self) -> &HandlerKey {
        &self.raw
    }
}

// Written by hand: a derive would demand `F: Clone`, `F: PartialEq` and friends.
impl<F: Family> Clone for Key<F> {
    fn clone(&self) -> Self {
        Self::new_unchecked(self.raw.clone())
    }
}
impl<F: Family> PartialEq for Key<F> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}
impl<F: Family> Eq for Key<F> {}
impl<F: Family> PartialOrd for Key<F> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<F: Family> Ord for Key<F> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.raw.cmp(&other.raw)
    }
}
impl<F: Family> Hash for Key<F> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}
impl<F: Family> fmt::Debug for Key<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Key<{}>({:?})", F::FAMILY, self.raw.as_str())
    }
}
impl<F: Family> fmt::Display for Key<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.raw, f)
    }
}

// The phantom is `fn() -> F`, so the key crosses threads for every `F: Family`
// even when `F` is `!Sync` (or `!Send` on wasm).
const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    #[expect(dead_code)]
    const fn check<F: Family>() {
        assert_send_sync::<Key<F>>();
    }
};

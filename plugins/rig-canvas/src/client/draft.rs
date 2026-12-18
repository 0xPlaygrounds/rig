//! Addressed drafts: memory only, never persisted, revisioned.
//!
//! A draft names its recipient when made. Sending uses that recipient, never
//! whichever pane has focus, and retargeting is a separate operation. Edits
//! name the revision they were made against, so a late edit (such as a stale
//! speech result) cannot overwrite a newer keyboard correction.

use std::collections::BTreeMap;

use super::link::SessionId;

/// Who a draft goes to.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord,
)]
pub struct Recipient {
    /// The session.
    pub session: SessionId,
    /// The agent's id within it.
    pub agent: String,
}

/// A draft's id, unique for this window's run.
pub type DraftId = u64;

/// An unsent message.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Draft {
    /// Its id.
    pub id: DraftId,
    /// An optional name.
    pub name: Option<String>,
    /// Who it goes to.
    pub recipient: Recipient,
    /// Grows with each change.
    pub revision: u64,
    /// What it says.
    pub text: String,
    /// Whether `/` at the start is text rather than a command.
    pub literal: bool,
}

/// Why a draft operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftError {
    /// No such draft (sent or discarded).
    Missing(DraftId),
    /// The draft changed since the revision named.
    Stale {
        /// The revision the edit was made against.
        expected: u64,
        /// The draft's revision now.
        actual: u64,
    },
}

impl std::fmt::Display for DraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(id) => write!(f, "draft {id} is gone"),
            Self::Stale { expected, actual } => {
                write!(
                    f,
                    "draft changed (revision {actual}, edit made against {expected})"
                )
            }
        }
    }
}

/// The window's drafts. Dropping it drops their text; nothing is written.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct Drafts {
    next: DraftId,
    drafts: BTreeMap<DraftId, Draft>,
}

impl Drafts {
    /// A handoff must leave fresh ids above every retained draft.
    pub(super) fn valid_ids(&self) -> bool {
        self.next < DraftId::MAX
            && self
                .drafts
                .iter()
                .all(|(&id, draft)| id != 0 && id == draft.id && id <= self.next)
    }

    /// A new empty draft to `recipient`.
    pub fn create(&mut self, recipient: Recipient, name: Option<String>) -> DraftId {
        self.next += 1;
        let id = self.next;
        self.drafts.insert(
            id,
            Draft {
                id,
                name,
                recipient,
                revision: 0,
                text: String::new(),
                literal: true,
            },
        );
        id
    }

    /// The draft `id`.
    pub fn get(&self, id: DraftId) -> Option<&Draft> {
        self.drafts.get(&id)
    }

    /// Every draft, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &Draft> {
        self.drafts.values()
    }

    /// The newest draft to `recipient`.
    pub fn for_recipient(&self, recipient: &Recipient) -> Option<&Draft> {
        self.drafts
            .values()
            .rev()
            .find(|draft| &draft.recipient == recipient)
    }

    /// Replaces the text of `id`, made against `revision`; the new revision.
    pub fn set_text(
        &mut self,
        id: DraftId,
        revision: u64,
        text: impl Into<String>,
    ) -> Result<u64, DraftError> {
        let draft = self.checked(id, revision)?;
        let text = text.into();
        if draft.text != text {
            draft.text = text;
            draft.revision += 1;
        }
        Ok(draft.revision)
    }

    /// Sends `id` elsewhere: only on explicit request.
    pub fn retarget(
        &mut self,
        id: DraftId,
        revision: u64,
        recipient: Recipient,
    ) -> Result<u64, DraftError> {
        let draft = self.checked(id, revision)?;
        if draft.recipient != recipient {
            draft.recipient = recipient;
            draft.revision += 1;
        }
        Ok(draft.revision)
    }

    /// Removes `id` as made against `revision`, for sending.
    pub fn take(&mut self, id: DraftId, revision: u64) -> Result<Draft, DraftError> {
        self.checked(id, revision)?;
        self.drafts.remove(&id).ok_or(DraftError::Missing(id))
    }

    /// Drops `id` whatever its revision.
    pub fn discard(&mut self, id: DraftId) -> Option<Draft> {
        self.drafts.remove(&id)
    }

    /// Drops every draft to `session`, as on detach; how many had text.
    pub fn discard_session(&mut self, session: &str) -> usize {
        let before: Vec<DraftId> = self
            .drafts
            .values()
            .filter(|draft| draft.recipient.session == session)
            .map(|draft| draft.id)
            .collect();
        before
            .into_iter()
            .filter_map(|id| self.drafts.remove(&id))
            .filter(|draft| !draft.text.is_empty())
            .count()
    }

    fn checked(&mut self, id: DraftId, revision: u64) -> Result<&mut Draft, DraftError> {
        let draft = self.drafts.get_mut(&id).ok_or(DraftError::Missing(id))?;
        if draft.revision != revision {
            return Err(DraftError::Stale {
                expected: revision,
                actual: draft.revision,
            });
        }
        Ok(draft)
    }
}

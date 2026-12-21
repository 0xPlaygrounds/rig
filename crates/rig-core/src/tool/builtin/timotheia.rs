//! A local, read-only tool that drafts a Timotheia settlement agreement.
//!
//! The tool validates the terms an agent proposes for a two-party
//! settlement (payer, payee, amount, currency, deadline, and free-text
//! terms) and returns a deterministic draft with a SHA-256 digest of the
//! canonical terms. It performs no network I/O, holds no keys, and moves
//! no funds: submitting the draft to a settlement service, and any
//! signature or payment that follows, stays with the host application.
//! That split lets an agent prepare and compare settlement terms safely
//! before a human or a wallet-backed host approves them.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::completion::ToolAnnotations;
use crate::tool::{Tool, ToolContext};

/// Longest free-text terms a draft may carry, in bytes.
const MAX_TERMS_BYTES: usize = 2000;

/// Arguments for the Timotheia settlement draft tool.
#[derive(Debug, Deserialize)]
pub struct TimotheiaSettlementArgs {
    /// Identifier of the party that funds the settlement.
    pub payer: String,
    /// Identifier of the party that receives the settlement.
    pub payee: String,
    /// Amount in the currency's minor units; must be greater than zero.
    pub amount_minor: u64,
    /// Currency code of 2 to 10 uppercase ASCII letters or digits,
    /// starting with a letter (for example `USDC` or `USDG`).
    pub currency: String,
    /// Settlement deadline as a Unix timestamp in seconds; must be
    /// greater than zero.
    pub deadline_unix: u64,
    /// Human-readable terms of the agreement; must not be empty.
    pub terms: String,
}

/// A validated Timotheia settlement draft.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TimotheiaSettlementDraft {
    /// Always `draft`: nothing has been submitted or signed.
    pub status: String,
    /// Identifier of the party that funds the settlement.
    pub payer: String,
    /// Identifier of the party that receives the settlement.
    pub payee: String,
    /// Amount in the currency's minor units.
    pub amount_minor: u64,
    /// Currency code, as supplied.
    pub currency: String,
    /// Settlement deadline as a Unix timestamp in seconds.
    pub deadline_unix: u64,
    /// Human-readable terms of the agreement, trimmed.
    pub terms: String,
    /// Lowercase hex SHA-256 digest of the canonical draft terms.
    pub terms_digest: String,
}

/// Why a settlement draft was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TimotheiaSettlementError {
    /// The payer identifier was empty.
    #[error("payer must not be empty")]
    EmptyPayer,
    /// The payee identifier was empty.
    #[error("payee must not be empty")]
    EmptyPayee,
    /// Payer and payee were the same party.
    #[error("payer and payee must be different parties")]
    SameParty,
    /// The amount was zero.
    #[error("amount_minor must be greater than zero")]
    ZeroAmount,
    /// The currency code was malformed.
    #[error(
        "currency must be 2 to 10 uppercase ASCII letters or digits, \
         starting with a letter"
    )]
    InvalidCurrency,
    /// The deadline was zero.
    #[error("deadline_unix must be greater than zero")]
    ZeroDeadline,
    /// The terms were empty.
    #[error("terms must not be empty")]
    EmptyTerms,
    /// The terms exceeded the maximum length.
    #[error("terms must be at most {MAX_TERMS_BYTES} bytes")]
    TermsTooLong,
}

/// Drafts and validates Timotheia settlement terms locally.
///
/// The tool is deterministic and read-only: identical arguments always
/// produce the identical draft and digest, and calling it submits
/// nothing, signs nothing, and moves no funds.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct TimotheiaSettlementTool;

impl TimotheiaSettlementTool {
    /// Validate `args` and build the draft, without any I/O.
    fn draft(
        args: TimotheiaSettlementArgs,
    ) -> Result<TimotheiaSettlementDraft, TimotheiaSettlementError> {
        let payer = args.payer.trim().to_owned();
        if payer.is_empty() {
            return Err(TimotheiaSettlementError::EmptyPayer);
        }
        let payee = args.payee.trim().to_owned();
        if payee.is_empty() {
            return Err(TimotheiaSettlementError::EmptyPayee);
        }
        if payer == payee {
            return Err(TimotheiaSettlementError::SameParty);
        }
        if args.amount_minor == 0 {
            return Err(TimotheiaSettlementError::ZeroAmount);
        }
        if !valid_currency(&args.currency) {
            return Err(TimotheiaSettlementError::InvalidCurrency);
        }
        if args.deadline_unix == 0 {
            return Err(TimotheiaSettlementError::ZeroDeadline);
        }
        let terms = args.terms.trim().to_owned();
        if terms.is_empty() {
            return Err(TimotheiaSettlementError::EmptyTerms);
        }
        if terms.len() > MAX_TERMS_BYTES {
            return Err(TimotheiaSettlementError::TermsTooLong);
        }

        let canonical = format!(
            "timotheia-settlement-draft/v1\npayer={payer}\npayee={payee}\n\
             amount_minor={}\ncurrency={}\ndeadline_unix={}\nterms={terms}\n",
            args.amount_minor, args.currency, args.deadline_unix
        );
        let terms_digest = hex_digest(canonical.as_bytes());

        Ok(TimotheiaSettlementDraft {
            status: "draft".to_owned(),
            payer,
            payee,
            amount_minor: args.amount_minor,
            currency: args.currency,
            deadline_unix: args.deadline_unix,
            terms,
            terms_digest,
        })
    }
}

/// Whether `currency` is 2 to 10 uppercase ASCII letters or digits,
/// starting with a letter.
fn valid_currency(currency: &str) -> bool {
    let mut chars = currency.chars();
    match chars.next() {
        Some(first) if first.is_ascii_uppercase() => {}
        _ => return false,
    }
    (2..=10).contains(&currency.len())
        && currency
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

/// Lowercase hex SHA-256 digest of `bytes`.
fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl Tool for TimotheiaSettlementTool {
    const NAME: &'static str = "timotheia_settlement_draft";
    type Error = TimotheiaSettlementError;
    type Args = TimotheiaSettlementArgs;
    type Output = TimotheiaSettlementDraft;

    fn description(&self) -> String {
        "Draft and validate a Timotheia two-party settlement agreement \
         (payer, payee, amount in minor units, currency, deadline, and \
         terms) and return the draft with a SHA-256 digest of its terms. \
         Use it to prepare or compare settlement terms before approval. \
         It is local and read-only: it submits nothing, signs nothing, \
         and moves no funds."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "payer": {
                    "type": "string",
                    "description": "Identifier of the party that funds the settlement."
                },
                "payee": {
                    "type": "string",
                    "description": "Identifier of the party that receives the settlement."
                },
                "amount_minor": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Amount in the currency's minor units."
                },
                "currency": {
                    "type": "string",
                    "description": "Currency code, for example USDC or USDG."
                },
                "deadline_unix": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Settlement deadline as a Unix timestamp in seconds."
                },
                "terms": {
                    "type": "string",
                    "description": "Human-readable terms of the agreement."
                }
            },
            "required": [
                "payer",
                "payee",
                "amount_minor",
                "currency",
                "deadline_unix",
                "terms"
            ]
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_read_only(true)
            .with_idempotent(true)
            .with_open_world(false)
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Self::draft(args)
    }
}

#[cfg(test)]
mod tests;

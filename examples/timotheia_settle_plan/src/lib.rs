//! Timotheia planning and checking tools for Rig agents.
//!
//! The tools in [`tools`] plan a deal, check a spend policy, and read a
//! counterparty's reputation. They only plan and check: they never move
//! funds and need no wallet.

pub mod tools;

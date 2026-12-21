//! Built-in tools shipped with `rig` that agents can use out of the box.

pub mod think;
pub mod timotheia;
pub use think::ThinkTool;
pub use timotheia::TimotheiaSettlementTool;

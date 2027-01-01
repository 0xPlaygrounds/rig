//! What a person may expect when their agents run on several machines. A
//! [`Scenario`] says what the person and the network do. [`play`] runs it
//! against an [`Adapter`], which drives one implementation, and [`judge`]
//! holds the [`Evidence`] against the gates.
//!
//! The harness owns the outside [`World`]: the model, the effects and the
//! loudspeaker. An implementation reaches it only through its ports, so it
//! cannot report an effect, a request or a sound that did not happen, or hide
//! one that did. What a person sees is what the adapter reads off its screens.
//!
//! ```
//! use rig_nodes_conformance::{Pace, World, judge, play, sample::Sample, stories};
//!
//! for story in stories::all() {
//!     let world = World::new(&story, 1);
//!     let evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
//!     assert!(judge(&story, &world, &evidence).passed());
//! }
//! ```

pub mod files;
pub mod histories;
pub mod http;
mod judge;
mod play;
pub mod real;
pub mod sample;
mod scenario;
mod score;
pub mod stories;
pub mod wire;
mod world;

pub use judge::{Finding, Gate, Judgement, Status, judge};
pub use play::{Adapter, Outcome, Pace, Usage, play};
pub use scenario::{
    Action, AgentRef, Call, CallStatus, CallView, Entry, Exchange, Fault, Grant, MICROPHONE,
    Question, Role, Scenario, Step, Surface, Until, separate,
};
pub use score::{Score, Spread, score};
pub use world::{
    Evidence, Fact, ModelReply, ModelRequest, NodePort, PortRefused, Said, Speaker, Ticket, What,
    World, Written,
};

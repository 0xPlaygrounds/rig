//! What the kernel promises, held against runs nobody thought of.
//!
//! A [`Case`](case::Case) says what a person, a model and a few hostile
//! plugins do. The [`driver`] plays it on the real kernel, headless, on
//! simulated time and one thread, and keeps a [`timeline`]. Every law in
//! [`laws`] is judged on that timeline alone. [`seeded`] makes cases from
//! seeds; another generator is another module that makes `Case`s and calls
//! [`report::hold`].
//!
//! It is a test binary of its own because it sets up Bevy's task pools,
//! which are the process's, without threads.

mod case;
mod driver;
mod laws;
mod plugins;
mod pools;
mod probes;
mod report;
mod seeded;
mod sim;
mod timeline;

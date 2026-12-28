//! A check allocates the same for any length of the request's history.
//!
//! A binary of its own: its allocator counts the bytes of every test linked
//! with it.

use rig_core::completion::{CompletionRequest, Message};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::test_utils::RecordingHttpClient;

thread_local!(static ALLOCATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// The system allocator, adding up the bytes each thread asks of it.
struct Counted;

#[global_allocator]
static COUNTED: Counted = Counted;

// SAFETY: both calls are the system allocator's, with the caller's layout.
unsafe impl std::alloc::GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCATED.try_with(|bytes| bytes.set(bytes.get().saturating_add(layout.size())));
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(block, layout) }
    }
}

#[test]
fn a_check_costs_the_same_whatever_the_length_of_the_history() {
    let model = OpenAIConfig::new("test-key")
        .connect(RecordingHttpClient::new("{}"))
        .responses("gpt-4o");
    let cost = |messages: usize| {
        let mut request = CompletionRequest::new("say hi");
        let turn = std::sync::Arc::new(Message::user("again"));
        request.chat_history.resize(messages, turn);
        let before = ALLOCATED.get();
        let checked = model.check(&request).is_ok();
        (ALLOCATED.get() - before, checked)
    };
    // The first check also pays for what the process makes once.
    cost(2);
    assert_eq!(cost(1_000), cost(2));
}

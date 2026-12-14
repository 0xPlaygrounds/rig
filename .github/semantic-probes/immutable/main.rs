//! Draft-only matched evidence experiment. Run on one test thread.

mod ash;
mod elm;
mod iris;
mod pine;
mod scenarios;

use bytes::Bytes;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use rig_core::{decision::{Answer, DecisionRequest, Question}, wire::{Mode, WireFrame, decode_reply}};

#[derive(Clone)]
pub struct Input {
    pub queries: usize,
    pub frames: Vec<Bytes>,
    pub target: usize,
    pub location: String,
    pub field: String,
    pub limit: usize,
    pub complete: bool,
}

pub struct Trial {
    pub retained: Box<dyn std::fmt::Debug>,
    pub original: Option<Bytes>,
    pub answer: Option<String>,
    pub kept: usize,
    pub complete: bool,
    pub parses: usize,
}

#[derive(Clone, Copy, Default)]
struct Counts { allocations: usize, bytes: usize, live: isize }
thread_local!(static COUNTS: Cell<Counts> = const { Cell::new(Counts { allocations: 0, bytes: 0, live: 0 }) });

struct Counter;
#[global_allocator]
static ALLOC: Counter = Counter;

// SAFETY: delegates allocation and deallocation with the original layouts.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = COUNTS.try_with(|slot| {
                let mut c = slot.get();
                c.bytes = c.bytes.wrapping_add(layout.size());
                c.allocations = c.allocations.wrapping_add(1);
                c.live = c.live.wrapping_add(layout.size() as isize);
                slot.set(c);
            });
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = COUNTS.try_with(|slot| {
            let mut c = slot.get();
            c.live = c.live.wrapping_sub(layout.size() as isize);
            slot.set(c);
        });
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn jev() -> Input {
    let raw = br#"{ "model":"jev", "answers":{"cost/~net":{"type":"noul","noul":0.75,"unforeseen":{"comment":"PRIVATE-jev"}}}}"#;
    let request = DecisionRequest::new("case", vec![Question::predicate(Some("cost/~net".into()), "ok?")]);
    let reply = decode_reply(&rig_typesafeai::JevConfig::new("test"), &request, Mode::Unary, [WireFrame::Bytes(raw.to_vec())]);
    assert!(matches!(reply.as_ref().ok().and_then(|r| r.answers.first()),
        Some(Answer::Predicate { probability, .. }) if *probability == 0.75));
    Input { queries: 1, frames: vec![Bytes::from_static(raw)], target: 0, location: "/answers/cost~1~0net".into(),
        field: "/unforeseen/comment".into(), limit: raw.len(), complete: true }
}

// Cost control: simulate the existing absence of an evidence sidecar.
fn none(input: Input) -> Trial {
    Trial { retained: Box::new(()), original: None, answer: None, kept: 0, complete: input.complete, parses: 0 }
}

fn prefix(input: &Input) -> usize {
    let mut left = input.limit;
    input.frames.iter().take_while(|f| match left.checked_sub(f.len()) {
        Some(n) if left != 0 => { left = n; true }
        _ => false,
    }).count()
}

fn repeat(count: usize, mut query: impl FnMut() -> Option<String>) -> Option<String> {
    let mut last = None;
    for _ in 0..count {
        last = std::hint::black_box(query());
    }
    last
}

type Run = fn(Input) -> Trial;
fn measure(run: Run, input: &Input, expected: Option<&str>, baseline: bool) -> (usize,usize,isize,usize,usize,bool) {
    let before = COUNTS.get();
    let owned = Input {
        frames: input.frames.iter().map(|b| Bytes::copy_from_slice(b)).collect(),
        queries: input.queries, target: input.target, location: input.location.clone(), field: input.field.clone(),
        limit: input.limit, complete: input.complete,
    };
    let start = COUNTS.get();
    let Trial {retained, original, answer, kept, complete, parses} = run(owned);
    let end = COUNTS.get();
    let cap = if baseline {0} else {prefix(input)};
    let correct = kept == cap && complete == input.complete
        && original.as_ref() == input.frames.get(input.target).filter(|_| input.target < cap)
        && answer.as_deref() == expected.filter(|_| input.target < cap && input.queries != 0);
    drop((original, answer));
    let live = COUNTS.get().live - before.live;
    let private = !format!("{retained:?}").contains("PRIVATE");
    drop(retained);
    let residual = COUNTS.get().live - before.live;
    (end.allocations-start.allocations, end.bytes-start.bytes, live, parses, kept, correct && private && residual == 0)
}

#[tokio::test(flavor = "current_thread")]
async fn immutable_comparison() {
    let mut cases = scenarios::cases().await;
    let mut absent = jev();
    absent.field = "/unforeseen/missing".into();
    cases.push(("missing", absent, None));
    cases.push(("jev", jev(), Some("PRIVATE-jev")));
    let mut off = jev();
    off.limit = 0;
    cases.push(("disabled", off, None));
    let mut wide = jev();
    let data = serde_json::json!({"extra": "z".repeat(65536),"value":"PRIVATE-wide"}).to_string();
    wide.frames = vec![Bytes::from(data)];
    wide.limit = usize::MAX;
    wide.location.clear();
    wide.field = "/value".into();
    cases.push(("wide", wide, Some("PRIVATE-wide")));
    let mut edge = jev();
    edge.frames.push(Bytes::new());
    cases.push(("exact_budget", edge, Some("PRIVATE-jev")));
    let methods: [(&str, Run); 5] = [("none", none), ("iris", iris::trial), ("pine", pine::trial), ("elm", elm::trial), ("ash", ash::trial)];
    let mut failures = 0;
    for (id, run) in methods {
        let mut duplicate = jev();
        duplicate.frames = vec![Bytes::from_static(br#"{"x":"first","x":"last"}"#)];
        duplicate.location.clear();
        duplicate.field = "/x".into();
        let outcome = run(duplicate);
        println!("AMBIGUITY {id} selected_last={}", outcome.answer.as_deref() == Some("last"));
    }
    for queries in [0, 1, 8] {
    for (i, (name, input, expected)) in cases.iter_mut().enumerate() {
        input.queries = queries;
        let mut order = methods;
        order.rotate_left(i % methods.len());
        for (id, run) in order {
            let baseline = id == "none";
            let _ = measure(run, input, *expected, baseline);
            let result = measure(run, input, *expected, baseline);
            let repeat = measure(run, input, *expected, baseline);
            let (allocations, bytes, live, parses, kept, ok) = result;
            let stable = repeat == result;
            println!("EVIDENCE {name} {id} {queries} {allocations} {bytes} {live} {parses} {kept} {ok} {stable}");
            failures += usize::from(!ok || !stable);
        }
    }
    }
    assert_eq!(failures, 0);
}

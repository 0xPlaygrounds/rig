# Live calls

Whole voice calls, played by one application through Rig's own machines. Its other side is a fake of
[`rig-live-fakes`](../../../../test-support/rig-live-fakes) or the provider itself.

- **Every test run** plays each scene with each fake, holds the laws of `rig_core::kit::call` against it, loses the
  link at every moment, and checks that a planted mistake is noticed. It makes no real call.
- **The check** plays the same scenes with the real providers and tells where a fake does something else.

## The check

Run it before a release, after a change to the live voice code or a fake, and when a provider changes.

```sh
OPENAI_API_KEY=… GEMINI_API_KEY=… RIG_LIVE_CHECK="--cap 15" cargo test -p rig-cassette --all-features \
  --test integration live_calls::check -- --ignored --nocapture
```

**It makes real calls, which cost money.** So it is an ignored test that also fails without `RIG_LIVE_CHECK`, and
nothing else starts it. `--cap` bounds what a run can cost, by the clock and a high estimate of each model's rate.
`RIG_LIVE_CHECK=--help` tells the options.

It fails where:

- the fake lacks something every real call showed, or shows something none did: a kind of event after an act of
  the application, an error code, a status, a close code, or whether an id is null, new, or one seen before;
- the fake sends two events in the opposite order to every real call, where both are about one item or response, or
  at least twelve calls of the model had them in that order;
- a real call or the fake breaks one of the laws;
- a mistake planted in the fake goes unnoticed (`plants.rs`);
- a model or a scene got too few valid calls, for want of a key, under the cap, or because the calls never
  reached what they test.

It does not compare words, times or counts. What only some real calls show is variation, and is listed with its
rate in `report.txt`. A difference that stays is listed with its reason in `known.rs`.

When it finds drift, the provider is right. Change `rig-live-fakes/src/calls.rs`, and compare again with
`--replay DIR`, which makes no calls. Where Rig itself does the wrong thing on the changed fake, that is a bug in Rig.

**A new scene** starts as a `Scene`, its steps in `call.rs`, and a few real calls. Write its fake from those: a fake
written from what one believes passes the fix one believes in.

## Reading calls

Two forms of `RIG_LIVE_CHECK` read calls and make none:

- `show FILE...` prints a call as people read it: who said what, and what happened when.
- `compare DIR DIR` puts the calls of two versions of Rig side by side. It gives `k of n` with a 95% interval for
  each case, what went wrong in each call, and whether the difference is more than luck, however many cases are
  looked at. Make both sets at the same time, one with each version, and with enough `--runs`: 5 against 5 shows
  no less than a difference of all to none, and that only where few cases are compared. Telling 90% from 80% takes
  about 200 of each.

`clips/` is synthetic speech (OpenAI `gpt-4o-mini-tts`, voice `cedar`, 16 kHz), of the questions named in
`call.rs`. No recording of a person belongs there.

# rig-live-drift

Checks the fakes of [`rig-live-fakes`](../rig-live-fakes) against the real providers.

```sh
OPENAI_API_KEY=… GEMINI_API_KEY=… cargo run -p rig-live-drift
```

One application plays twelve short calls (`Scene` in `rig-live-fakes/src/calls.rs`: questions, interruptions, tools,
refused commands, a hangup and a model that does not exist) through Rig's own machines. Its other side is a fake of
`rig_live_fakes::calls`, and then the provider itself, several times. The check fails where:

- the fake lacks something every real call showed, or shows something none did: a kind of event after an act of
  the application, an error code, a status, a close code, or whether an id is null, new, or one seen before;
- the fake sends two events in the opposite order to every real call, where both are about one item or response, or
  at least twelve calls of the model had them in that order;
- a real call or the fake breaks one of the laws of `rig_core::kit::call`;
- a mistake planted in the fake goes unnoticed (`src/plants.rs`);
- a model or a scene got too few valid calls, for want of a key, under the cap, or because the calls never
  reached what they test.

It does not compare words, times or counts. What only some real calls show is variation, and is listed with its
rate in `report.txt`. A difference that stays is listed with its reason in `src/known.rs`.

It makes real calls, so nothing else runs it: `cargo test` and CI only play the fakes. `--cap` bounds what a run
can cost, by the clock and a high estimate of each model's rate. `--replay DIR` compares the calls of an
earlier run again and makes none. `--help` tells the rest.

Two commands read calls and make none:

- `show FILE...` prints a call as people read it: who said what, and what happened when.
- `compare DIR DIR` puts the calls of two versions of Rig side by side. It gives `k of n` with a 95% interval for
  each case, what went wrong in each call, and whether the difference is more than luck, however many cases are
  looked at. Make both sets at the same time, one with each version, and with enough `--runs`: 5 against 5 shows
  no less than a difference of all to none, and that only where few cases are compared. Telling 90% from 80% takes
  about 200 of each.

When it finds drift, the provider is right. Change `rig-live-fakes/src/calls.rs`, and replay. Where Rig itself does
the wrong thing on the changed fake, that is a bug in Rig.

`clips/` is synthetic speech (OpenAI `gpt-4o-mini-tts`, voice `cedar`, 16 kHz), of the questions named in
`src/call.rs`. No recording of a person belongs there.

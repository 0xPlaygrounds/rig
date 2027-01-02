# The two windows, measured

`bench.py` runs `examples/agent.rs`, the agent with its default plugins, once
with `--window` and once with `--servo`, on copies of the same recorded
sessions. Keys and wheel notches go in through the X server and pixels are
read from its framebuffer, so neither window reports about itself. The
`rig-servo` workflow runs it; set `BENCH` there to nothing for the
repetitions below.

## Results

28 December 2026, commit `190dd0714`, Servo 0.9.0. Every sample is in
[results/2026-12-28.json](results/2026-12-28.json). GitHub runner, 4 cores of
a Xeon Platinum 8573C, 16 GB, Ubuntu 24.04. 1280x720 under Xvfb. **There is no
GPU: OpenGL (Servo) and Vulkan (native) both run on the processor.** Compare
the columns. Do not read them as what a desktop feels like.

Median (lowest to 95th percentile), and the number of samples.

| | Native window | Servo window | n |
| --- | --- | --- | --- |
| Cold start, short session, ms | 1799 (1527–2847) | 2500 (2053–2663) | 10 |
| Cold start, long session, ms | 2082 (1741–2904) | 2872 (2446–4180) | 10 |
| Warm start, short session, ms | 280 (268–431) | 280 (230–343) | 10 |
| Warm start, long session, ms | 439 (401–545) | 435 (391–481) | 10 |
| Key to paint, 1 step, ms | 24.6 (13.8–26.9) | 8.3 (7.1–9.8) | 120 |
| Key to paint, 100 steps, ms | 24.8 (22.7–27.2) | 16.3 (12.7–18.8) | 120 |
| Key to paint, 500 steps, ms | 25.1 (21.1–27.1) | 43.8 (33.9–50.7) | 120 |
| The same, last 60 items laid out, ms | | 12.1 (10.1–18.9) | 54 |
| Streaming: last word to last paint, ms | 37 (28–1039) | 70 (54–73) | 5 |
| Streaming: updates a second | 31.6 (31.0–32.0) | 34.7 (33.5–36.2) | 5 |
| Streaming: longest gap, ms | 58 (55–70) | 69 (54–84) | 5 |
| Streaming: processor, % of a core | 272 (251–273) | 175 (161–176) | 5 |
| Streaming: peak memory, MiB | 297 (295–299) | 430 (420–441) | 5 |
| One wheel notch to paint, ms | 30.4 (26.9–33.0) | 24.6 (19.6–29.9) | 75 |
| Scrolling: gap between paints, ms | 22.6 (5.0–27.3) | 20.0 (11.4–25.4) | 869, 963 |
| Scrolling: processor, % of a core | 312 (311–312) | 152 (131–153) | 5 |
| Switching agents, ms | | 65 (39–195) | 96 |
| Idle, short session, processor, % | 6.3 (6.3–6.4) | 2.0 (1.9–2.0) | 3 |
| Idle, long session, processor, % | 6.2 (6.2–6.4) | 5.2 (3.4–5.2) | 3 |
| Idle, short session, memory, MiB | 254 (252–254) | 292 (291–297) | 3 |
| Idle, long session, memory, MiB | 294 (294–294) | 372 (367–373) | 3 |

With five or three samples the range is all there is; no test of significance
is claimed for those rows.

Editing the interface while a reply streams. The reply reached its end through
all of this.

| Edit | What happened | Verdict after |
| --- | --- | --- |
| Syntax error, throws at start, missing module | rejected, same window | 0.27–0.31 s |
| Does not send on Enter, hides the answer | rejected, same window | 5.3 s |
| Endless loop, empty page | rejected, same window | 10.3 s |
| A good edit, 10 times | shown | 1.03 s (0.95–1.05) |
| Browser process killed, 3 times | new window | 0.18–0.19 s |
| Passes, then hangs on a message | previous version | 10.4 s |

## What it says

- **Typing in a long conversation is the one clear loss.** Servo's cost grows
  with what is on the page; the native window's does not. Leaving all but the
  last 60 items out of the layout brings 44 ms back to 12, so it is the layout
  of the conversation, and a page can avoid it.
- **Memory is the price**: 38 to 78 MiB more at rest and about 130 more while
  streaming. The agent's own process shrinks to about 70 MiB; the browser's is
  300 to 356.
- Warm starts are the same. Cold ones are slower with Servo. Its first paint
  took 0.8 s here with no compiled shaders on disk.
- Servo used less of the processor in every phase. Much of that may be
  the software Vulkan the native window runs on, so expect less of a
  difference with a GPU.

## Workloads

- **Sessions** are recorded by the agent itself with `-p`, answered by
  `model.py`, a scripted OpenAI-compatible server. *Short* is one question.
  *100* and *500 steps* are that many replies with a list, a code block and a
  `read` call each, in 4 and 20 prompts. Both windows get copies of the same
  files, and a second, empty agent.
- **Cold start**: an empty home for the user and the page cache dropped.
  **Warm**: the home of earlier runs, so the driver has its compiled shaders.
  It ends with the first frame within 120 pixels of the final one.
- **Key to paint**: 40 single letters, 0.1 to 0.2 s apart, in 3 runs, to the
  first look with more than 60 changed pixels. A blinking caret changes fewer.
- **Streaming**: 900 words at 60 a second into the 500 steps.
- **Scrolling**: 60 notches a second for 4 s, three quarters of them up.
- **Idle**: 20 s after the screen came to rest.
- The order of the windows is random within each repetition.

## Limits

- No GPU, no compositor and no window manager. Real latency adds the display's
  and may order the windows differently. This needs a run on a desktop.
- The framebuffer is read about every millisecond on one of the four cores the
  windows draw with.
- The windows do not look alike. The native one draws syntax colors, expanded
  tool output and a moving sign while it works, which counts among its updates.
  A notch scrolls each by its own distance. Servo's page folds tool output.
- Memory is the proportional set size of the process tree. With software
  drawing it includes what would be on the GPU.
- The typing test of the last 60 items ended at the 58th letter of each run:
  Servo's text box did not break a word wider than itself. Since then the
  interface breaks such words and grows its box, and lists agents in a steady
  order. Neither is in these numbers.
- One machine, one day, scripted words at an even pace. Not measured: input
  methods, high-DPI screens, Wayland, macOS, screen readers, hours of use.

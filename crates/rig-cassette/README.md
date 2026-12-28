# rig-cassette

Rig's record/replay home: effect logs and runtime replay adapters, the native
HTTP cassette engine, the committed fixture corpora, and their verification suites.

| part | path | published |
|---|---|---|
| effect logs | `src/effect_log/` | yes, always |
| classic-agent replay adapter | `src/agent/` | yes, `agent` feature |
| native HTTP engine | `src/http/` | yes, `http` feature |
| live traffic recorder | `src/traffic.rs` | yes, `traffic` feature |
| the scrubber both share | `src/scrub.rs` | yes, `traffic` or `http` |
| provider cassettes | `fixtures/cassettes/<provider>/...yaml` | no (`exclude`) |
| agent effect-log goldens | `fixtures/effects/<name>.effects.json` | no (`exclude`) |
| the one test binary | `tests/integration.rs` | no (`exclude`) |
| cassette provider suites | `tests/providers/`, `tests/common/` | no (`exclude`) |
| effect-bus verification | `tests/verify/` | no (`exclude`) |
| minimal verification runner | `tests/minimal/Cargo.toml` (shared test sources) | no (`publish = false`, `exclude`) |

## Features and dependency direction

Defaults are empty. An effect-log-only consumer uses:

```toml
rig-cassette = { version = "0.47.0", default-features = false }
```

| features | public modules | additional normal dependencies |
|---|---|---|
| none | `effect_log` | core contracts, futures, serialization and base64 only |
| `jsonl` | `effect_log`, `effect_log::jsonl` (JSON-lines files, native, or a file of a session's store such as `SESSION_EFFECT_LOG`; a recording for replay that no restore reads) | `rig-memory` (its `Files` trait) |
| `agent` | `effect_log`, `agent` | `rig-agent`, without its default features |
| `traffic` | `effect_log`, `traffic` (every exchange through a transport as a scrubbed JSON line, native) | `tracing`, `url`, ordered/round-trip JSON |
| `http` | `effect_log`, `http`, `traffic` | the native HTTP server/client engine, Tokio, ordered/round-trip JSON |
| `bedrock` | `effect_log`, `http`, `traffic` | `http` plus Smithy event-stream decoding |

Effect logs alone acquire neither the agent runtime, HTTP clients/servers,
Tokio nor AWS dependencies. The agent integration is selectable on its own and
does not enable HTTP. These guarantees concern the selected normal dependency
graph; Cargo can still unify features requested by other dependencies in the
same build.

The dependency direction is cassette → runtime → core. The runtime does not
depend on cassette, including through optional features. The `rig` facade re-exports
this crate as `rig::cassette` behind its opt-in `cassette` feature; with the
facade's `agent` feature it also enables the cassette agent adapter. Direct
minimal consumers should depend on `rig-cassette`, rather than the facade's
default transport configuration.

The facade and provider helpers needed by this package's tests remain
version-less path dev-dependencies, omitted from its published manifest.
The facade dev-dependency explicitly enables its capability features so provider
suites retain the same test inventory without relying on workspace defaults.
Independent downstream graph guards live in `src/http/paths.rs` and
`tests/core/dependency_graph.rs`; they distinguish native-engine isolation from
the minimal library and the agent adapter.

## Effect logs and runtime integration

`rig_cassette::effect_log` owns `EffectLog`, `EffectLogRecorder`,
`EffectLogReplayer`, `RequestCheck`, header validation and stable hashing.
The recorder implements `rig_core::serve::Recorder`; the replayer implements
the ordinary core handler interface.

Effect records require `tool_output`: `null` means no publication and an object
means published values, including an empty map. Omitting it cannot establish
whether values were lost, so decoding rejects omission. Replayers publish these
values before resolving outcomes, including errors. Handlers must publish before
resolving and must exclude inbound context, secrets, and live capabilities.
Custom outcomes keep their JSON value in an explicit `payload` field. Nested tool
identities retain origin tags; bare-string identities are rejected. Logs validate
their data rather than a global format number; unknown header fields, including
`format`, are rejected. An interrupted run resumes from its saved state with
`EffectLog::tail` replayed.

Replay preserves recorded semantic families, model identities, and capabilities.
Conflicting declarations are rejected. Callers reapply executable middleware.
Inferred descriptors for logs without declarations cannot establish verified
program compatibility.

Drain the stream before taking a recording. With stream events retained,
`items_after_done` counts successful items after the first successful `Done`.
It is omitted when there are none. Error positions count items and errors,
not `Done` or the origin. Older logs with no boundary replay a successful
`Done` just before the first error, or after the last item if there was no
error. The exact boundary cannot be recovered from those logs. Use an updated
reader for recordings with a tail. An event log is not a transport recording:
extra terminal frames and intermediate usage updates are not captured.

For a classic agent, enable `agent`, retain an `EffectLogRecorder`, and pass a
clone to `AgentBuilder::record_to`. Use `keeping_stream_events()` instead of
`new()` when original stream item boundaries are required. After driving the
agent, import `rig_cassette::agent::AgentReplayExt` and call
`agent.stamp(recorder.take())` (or stamp `recorder.log()` for a snapshot).
The extension trait also supplies `run_spec_hash` and `check_replayable`.
For a host-owned handler table, attach the recorder with
`Handlers::record_to`. Replay registration is
`rig_cassette::agent::replay::register_all` (or `register_all_checking`).

## The engine
Enable `http` and import engine APIs from `rig_cassette::http`. This feature is
native-only and intentionally opts into both JSON features listed above.


Pass a fixture root containing provider directories to `ProviderCassette::start`,
`start_via(RecordVia::Direct, ..)`, `cassette_path` and `recorded_exchanges`:

```text
<fixture-root>/anthropic/completion.yaml
<fixture-root>/openai/nested/scenario.yaml
```

`CassetteSpec::new` preserves strict interaction order; `.unordered()` permits
matching any unused interaction. `finish` checks complete consumption and shuts
down the replay server. A replay session dropped without `finish` panics when
it still holds an unplayed interaction or a refused request, so a test that
returns early cannot pass on a recording it never played to the end. The guard
stays silent while the thread is already panicking, for a fully played session,
and after `finish_after_test_result` returns a test's own error. Invalid
fixtures and failed assertions panic, preserving the original test-support
behavior. Applications that record or replay outside a test use
`ProviderCassette::try_start_at` and `try_finish`, which return a
`CassetteError` for each of those failures instead. `try_finish` shuts the
session down whatever its outcome, so dropping it afterwards never panics.

`RIG_PROVIDER_TEST_MODE` defaults to `replay`. `record` contacts the configured
upstream and overwrites the selected fixture after scrubbing; `start` and
`start_via` read the mode from the environment, and a recording reaches the
provider through the proxy (`start`) or directly (`start_via(RecordVia::Direct, ..)`).
Consumers that stage candidates use `ProviderCassette::start_at` with an explicit
mode and exact path: a live capture records into a candidate path, and a
verification pass replays with `CassetteMode::Replay` even when the environment
asks for recording, so a candidate is never implicitly promoted to a fixture.
While a live run is in progress, `checkpoint_recording` writes the completed,
scrubbed exchanges to a partial path without finalizing the recording. A
session that dialled a link has no checkpoint: it writes nothing.

`RIG_CASSETTE_SNAPSHOTS` is off unless set. With `check`, a replay session
also compares each request body with the fixture's request snapshot,
`<fixture>.requests.json` (`request_snapshot`), and `finish` returns
`CassetteError::SnapshotMismatch` naming each difference by JSON pointer.
With `write`, the session rewrites the snapshot from the requests it received.
A snapshot holds only how a sent body differs from its recording, compared
after scrubbing as canonical JSON or as multipart parts, so a fixture whose
requests equal their recordings has none. This repository sets `check` for
its own cassette tests.

Replay compares request bodies exactly unless `RIG_CASSETTE_MATCHING=shape`
is set or the spec says `.shape_matched()`; `.exact_matched()` keeps exact
matching whatever the variable says. Shape matching still compares the
method, path, query and recorded headers exactly, but compares bodies by a
coarse key: the field structure, the order of arrays of objects, and the
values of `model`, `role`, `name` and `stream`, with every other value, the
types of content, tool schemas and tool arguments erased. A change to how a
request is written then replays without a new recording, and with snapshots
on in `check` mode the session fails until the snapshot holds the change.
Unordered shape matching serves, among the interactions with the request's
key, the one whose body is closest to the request's. This
repository sets `shape` for its own cassette tests.

Replay learns credential context from the incoming request's URL and headers
only. A value learned only from a recording's body that echoes in a
non-secret query parameter cannot be normalized on replay, so it fails to
match. This fails closed.

A recording only becomes the fixture when the test passed and the recording is
clean. A failed test's exchanges, and a recording `finish` refuses, go under
`attempt_root()` (`RIG_CASSETTE_ATTEMPT_DIR`, default `cassette-attempts` in the
target directory). `finish` refuses three kinds of recording:

- one holding an account failure that the cell did not declare: a refused
  credential, a spent quota, a rate limit or an empty balance, as classified
  by `reply_account_failure`, including a failure delivered inside a 2xx
  stream. Cells declare one with `CassetteSpec::expects_account_failure`,
  `ProviderCassette::expect_account_failure` or `bogus_api_key`.
- one in which an OpenAI or xAI Responses request stored a response that the
  session never deleted (`cassette_stored_state`).
- one with an exchange replay could not serve as it happened: a successful
  reply that did not arrive whole (a body that failed or was never read, or a
  stream that failed, was never read, or stopped anywhere but between two
  events of an event stream), a request that got no reply, or an exchange
  still under way five seconds after the test ended.

Both transports record through one `DirectRecorder`, the traffic recorder
below and one transport, a reqwest client that follows no redirect and
decodes no body in any build, whatever reqwest features other crates turn
on: the proxy is a local server that forwards each request to
the provider through them and streams the reply back, and `direct_http` is a
client that sends through them, turning a non-success reply into the error
providers expect of rig-reqwest on top. The recorder asks for every reply
uncompressed: it sends `accept-encoding: identity` whatever the client asked
for, and records the header as sent. It learns header credentials before the
header allowlist drops them, and scrubs and keeps every exchange the same
way; when the recording is read, the session's scrubber scrubs every kept
exchange again with all it learned. A response header off the allowlist is absent
from every recording, so a test that asserts a header is absent proves
nothing unless the header is on the allowlist.

A binary body with a binary media type (audio, images, video, PDF,
`application/octet-stream` and the like) has no text to scrub and is kept as
sent, so binary cassettes record and replay. A body that claims to be text or
JSON but cannot be read whole and scrubbed, or one that came compressed all
the same, is never kept as bytes: it is kept as `withheld: {bytes,
content_type}` with no body, and so is the reply to a request whose body was
withheld, which could echo it. Replay refuses such an exchange: the client
gets a 502 that names the interaction, and `finish` reports it. A multipart
upload is read part by part, its text parts scrubbed and its binary parts
kept as sent; a malformed one is withheld like any other body. A reply that
did not arrive whole is not kept at all; the recording is refused (above).

A redirect is not followed while recording. Each hop the client follows is an
exchange of its own, with its status and `location`; a `location` on the
provider's own origin is kept as its path, so the client follows it through
the proxy, and replay through the replay server. The proxy reads each reply
to its end whatever the client does, so a reply with no body and an error the
client stops reading are recorded whole; only an event stream ends with its
client. A transport of its own, such as the Bedrock connector, hands its
exchanges to `DirectRecorder::record_http_interaction`. A `direct_http`
multipart request is only logged in the ledger. A websocket upgrade reaches
the provider as a plain request: a rejected handshake is recorded like any
reply. An accepted one is a link, recorded through `ProviderCassette::links`.

### Links

A two-way link is recorded as the reply to the request that opened it. The
interaction's `then` holds `link` beside the status and headers: a format
number and one tape of the connection's messages in both directions, in the
order the session saw them.

```yaml
when: {path: /v1/socket, method: GET}
then:
  status: 101
  link:
    v: 1
    tape:
    - {dir: down, us: 812004, open: {}}
    - {dir: up, us: 812377, text: '{"type":"ask","n":1}'}
    - {dir: down, us: 1190112, text: '{"type":"done"}'}
    - {dir: up, us: 1190500, close: {}}
    - {dir: down, us: 1228400, close: {code: 1000, reason: ''}}
```

An entry has `dir` (`up` from this side, `down` from the peer), `us` (whole
microseconds since the session's one `Links::drive` began, never decreasing) and exactly one of
`open`, `text`, `close` and `end`. Entry 0 is the connection's `open`. A tape holds
at most one `up` close and exactly one `down` close, after which that side
sent nothing, or in its place one `end` as the last entry: the stream ended
with no close frame after this side's close. Replay refuses the dial of a
tape that ends with `end` unless the wire's `classify` keeps `Message::End`. A `text` may also hold
`binary: true`, a message the peer sent as a binary message that is UTF-8, and
`media`, described below. A rejected dial recorded
through `Links` is `link: {v: 1, rejected_us: 1200}` beside the refusal: the
microseconds, counted the same way, at which the refusal came. A reader
refuses any other `v`, an unknown key, and a tape that breaks these rules. The
recorder and the committed-fixture check refuse a fixture that holds a link
and is over 262,144 bytes; replay itself reads a longer one. The peer's pings
and pongs and the backend's reply to a peer's close are not recorded.

The engine names no provider. A wire's test support writes its `LinkRules`
once, and the cell runs inside the driver:

```rust,ignore
let links = cassette.links(RULES, live_backend);
let (sockets, clock) = (links.clone(), links.clone());
links.drive(async move { /* sessions on `sockets`, timed by `clock` */ }).await;
cassette.finish().await;
```

Call `drive` once for a cassette session: time zero is the first call's start.

Recording dials the real upstream origin with `live_backend` and copies each
message to the tape as the session hands it over or reads it: a message it
sends is held once the live socket took it. The rules and the capture share
one checked decode of each message, which reads its text twice; the session's
last scrub decodes what is held again. One more pass over each message comes
first: a syntax check that builds no value and has no limit of depth or of a
number's size. Text that is not one complete JSON document is plain text to the
rules, a fragment that repeats a key included. A document that repeats a key,
or that the decode cannot hold (a number out of range, nesting past its limit),
refuses the recording, and on replay it matches no entry.
`LinkRules::before_send` may refuse a text message or a close by returning
`false`. `LinkRules::classify` names the layout a message is held by:
`Layout::Whole`, or `Layout::Fields` with the fields kept, by JSON pointer
and type. A kind with no layout, a field, a list or an object outside its
layout (but not the message itself, as an empty list or object), a message
with a duplicate key, a binary message from this side or one from the peer
that is not UTF-8, a ping or pong from this side, a payload no layout declared
as media, and text the committed-fixture check refuses after scrubbing each
refuse the recording. What this side sends is then not forwarded. What
the peer sent still reaches the session, which reads it, and the recording is
refused. So do a transport error on a read or a write, a dial dropped before
its reply, a dial whose method or a query's name is a credential (checked
before the dial is made, and again when the session finishes, by which time
its messages may have named one), a link
that ended with no close from the peer (unless this side had closed and
`classify` keeps `Message::End`), and one still open five seconds
after the test ended. While recording, the session gets a transport error
by its kind and without its text.

When a session that dialled a link finishes, every value its scrubber learned
as a secret is searched for in the fixture it would write. A message the session
sent is held as replay will hold the same send, scrubbed by what the dial and
the link's own sends name and by nothing the session learned elsewhere: one
holding a value the peer or another exchange named a secret, before it was sent
or after, refuses the recording. The fixture is read
as written, in every key, string and number it parses to, and in each base64
body decoded as text. Each text read gives more texts to read: itself
percent-decoded whole, with `+` kept and with `+` read as a space, itself with
its JSON string escapes undone, and each number in it as JSON writes it. So a
value is found under any number of those layers, whether or not the text is
JSON, is complete, or repeats a key. Each distinct text is read once. The
search stops at the first value found, or when the next text would take it
past 64 bytes read for each byte it was given. Either refuses the recording
with the same sentence, so a refusal does not prove a secret was found: text
with that many distinct decodings is refused unread. Only the marks are kept,
and not those that fail the same search. Each refusal's text passes it too,
and so does the sentence said for a withheld refusal, which becomes `??` when
it fails. The search finds a value by the scrubber's own matching rules, which
match a secret shorter than eight characters at word boundaries only. It does
not find a value spelled another way: in base64 outside a fixture body, in
hex, in another letter case, or cut short.

Text of a message or of a close reason is held only after the scrubber read
the whole of it, so a credential one field names is removed from every
field. A failed test or a refused recording that dialled a link keeps no
exchange at all, HTTP ones included: its attempt file holds one line for the
dial and one for each entry reached, with the exchange's number, the entry's
number, direction and kind, and the engine's name for what refused it
(`before_send`, `classify`, `layout`, `duplicate key`, `json limit`, `binary`,
`control`, `payload`, `unsafe`, `transport error`). Text with an object key that begins
`$serde_json::private::`, at any depth, is not JSON to the scrubber or to a
comparison: serde_json reads an object whose first key is one of those
markers as the JSON its string holds, and which ones depends on its features.
A link message or close reason that is such a document is refused as `json limit`,
and one that repeats a key as `duplicate key`. A string value, an SSE `data` field and a body of no JSON media type
are scrubbed and compared as the text they are; where the body or `data` field
also repeats a key the body is withheld, as any that repeats one is. A body of a JSON
or JSON lines media type is withheld, and so is the whole of a multipart body
with a part that would itself be withheld and, with the `bedrock` feature, of
an event stream with such a payload: the fixture keeps the body's length and
content type, and replay refuses the exchange. Its messages name no request line. A replay that fails
names entries, directions, kinds and, for a mismatch, the JSON
pointer of the first difference by the recording's keys, and no value.

A recording that holds a link is written to its fixture only when
`RIG_CASSETTE_LINK_REPLAY` is set, and is refused otherwise. `cargo xtask cassette record` sets it, then replays the test with
no key and restores the fixture if that replay fails.

A rejected dial is answered at its recorded time on the link clock, so a
connect timeout that is shorter comes first, as it does for an accepted one.
Its body is captured as an HTTP reply's is, and so are its headers: replay
returns the ones the response header allowlist kept, so never the live reply's
`content-length`, `connection` or `upgrade`. One that is withheld is no reply
to serve: replay fails that dial at once, naming no request line, and `finish`
reports it.

Audio in a field a layout declares is never held. A field a layout lists as
`Kind::Media` is base64: the recorder decodes it, leaves `""` in the text, and holds a
descriptor in the entry's `media`: the field's JSON pointer (`at`), the
decoded length (`bytes`), and
`zero: true` when every byte is zero. One payload decodes to at most
1,048,576 bytes. Two descriptors never name one field. After the layout ran,
the gate refuses a run of 512 or more characters of the base64 alphabet
under any layout: in a string or a key, alone or inside a longer string, also
when it is wrapped into lines, and in text that is not JSON. The
committed-fixture check refuses a tape that holds one, in a message or a
close reason, and a tape with a message or a close reason recording refuses as a document: one
that repeats a key or that the decode cannot hold. That is a backstop,
not a proof: a shorter fragment in a field kept by `Layout::Whole` passes it,
so a wrapper gives every kind that can hold audio a `Layout::Fields`, and
keeps whole only kinds that cannot. On replay a `down`
entry's media is rebuilt to its length, as zeros when `zero` and as the byte
`0x01` otherwise, so a test asserts lengths, positions and silence, never
samples. A message the session sends is described the same way and compared
with its entry by length and silence, never by its samples: where the texts
agree, audio of another length at a media field, or silence where there was
sound, is a `LinkFault::Mismatch` at `/media`. A send the recorder would refuse, audio
at another field among them, matches no entry: a `LinkFault::Mismatch` with an empty
pointer, once it is of the kind of the next `up` entry and that entry's
`needs` were read. Its kind and its `needs` are checked first, as
`LinkFault::Unexpected` and `LinkFault::Early`. A cell's microphone is a committed synthetic clip
from `fixtures/clips`, admitted by the text it was made from in `clips.toml`;
the safety suite checks the folder against that list in every feature set.

Replay returns taped sockets. A dial matches only an interaction with
`then.link`, by the request line, and an HTTP request never matches one. A
dial whose `open` is due after its connect timeout on the link clock fails as
timed out, and leaves its tape unplayed. A failure is `CassetteError::Link`,
with the fixture's path and a `LinkFault`. On a tape:

- the k-th message the session sends is held as the recorder holds a send, by
  the same rules, and compared with the k-th `up` entry: JSON as canonical JSON, text that is not JSON as the same
  text, and a close by its code and the reason its layout keeps
  (`LinkFault::Mismatch` names the JSON pointer of the first difference, or `/media`
  for audio that differs in a message whose text agrees;
  `LinkFault::Unexpected` is a send the tape does not hold next, a binary message,
  ping or pong among them);
- `down` entries are delivered in tape order, each only after every earlier
  send that `LinkRules::causes` marks, and every earlier close, was made; an
  `end` ends the stream;
- a send like the first of a pair in `LinkRules::needs` is `LinkFault::Early` unless
  the nearest earlier event like the second, if there is one, was read;
- `finish` fails with the first failure a link kept, and otherwise with
  `LinkFault::Unplayed` while an entry was not played.

A number in JSON is compared as decoded, not as written. The rest of this
paragraph holds in a build without serde_json's `arbitrary_precision` feature.
The decoder holds an integer or an `f64`: an integer when the number has no
fraction or exponent and fits `u64`, or `i64` below zero; otherwise the nearest
`f64`, which `-0` is too. An integer equals only the same integer and a float
only an equal float. So `1.0` is not `1`, `1e2` is not `100` and `-0` is not
`0`, while `-0`, `0.0` and `-0.0` are equal, as are two decimals that decode to
one float.

No rule reads a recorded time. Replay time is virtual: `Links` is a
`rig_core::session::Clock` that only `Links::drive` moves. The driver polls
the body, and when it is pending and nothing woke it, makes the earliest
thing happen: a tape's next deliverable entry, or the clock's earliest timer,
an entry first at the same instant. When no entry can be delivered and no
timer is left to fire it fails with `LinkFault::Stalled`, naming the entry a missing
send holds back, if there is one. So the body holds every session and its
waits in the one future the driver polls, and makes no HTTP call: a taped
socket's reader or a timer polled outside it is `LinkFault::Undriven`. A body that
wakes itself for ever is not a stall: only a runner's own time limit, such as
nextest's, ends it.

The recorder appends every created stored response, file, cache,
interaction, conversation and vector store to the `ledger` module's
`ledger.jsonl` before the test can read the reply that names it: an event
stream's as each event arrives, its cut last event included, and a body's
when it ends, which the proxy holds the reply's last chunk back for. A
withheld body names nothing the ledger can read.
`ledger::clean_up` deletes what the ledger still holds. The `cassette_tool`
example exposes both checks and the cleanup pass.

When an older fixture omits a non-UTF-8 multipart request body, replay accepts
multipart input without comparing its missing bytes; provider unit tests must
cover the multipart shape. Other requests with an absent recorded body must be
empty. SSE and ordinary binary
responses require only `http`. Enable `bedrock` for Smithy event-stream decoding
and scrubbing; its Smithy dependencies are absent otherwise.

The engine retains credential scrubbing, strict request matching, and safety
validation; scrubbing also redacts every key shape `rig_core::redact` knows,
in text, bodies and headers. Provider-issued values (ids, signatures, encrypted reasoning,
cache keys, cursors, generated images) are recorded verbatim, and request
matching compares recorded bytes as they are. Repository-specific source
scans and fixture censuses remain with each caller. Rig's adapter in
`test-support/rig-test-support/src/cassettes.rs` is a thin path binding that
supplies `crates/rig-cassette/fixtures/cassettes`; a downstream can supply
`fixtures/cassettes` of its own instead. `Retry-After` response headers retain
canonical seconds or HTTP dates for replay diagnostics; malformed values are
discarded instead of persisting arbitrary server text. Home-directory paths are
scrubbed separately because credential scans cannot identify operator names or
cache layouts. Only paths at the beginning of a string value are eligible,
preserving embedded public URLs and the model basename. Spaces remain part of
the path to avoid leaking account names.

Echoes of credentials from secret headers, named query/form/multipart
parameters and explicit JSON credential fields are learned from three bytes.
Values below eight bytes match only at alphanumeric word boundaries; longer
values match as substrings. Cookie values, Traffic-only bare `token` fields
and prose require eight bytes.

## Live traffic

[`traffic::TrafficLog`](https://docs.rs/rig-cassette/latest/rig_cassette/traffic/index.html)
defines the live recorder and its JSON-line format. The scrubber's `Traffic`
purpose keeps every response header but credentials and keeps timestamps as
sent; the `Cassette` purpose keeps the fixture rules. The coding agent's
[`rig-plugins/traffic` plugin](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/traffic.md) documents session recording.

A traffic line writes a JSON request body against an earlier one by top-level
field (`request.after`, `request.keep`). The effect log's delta lines look
alike but encode rig's typed messages and point into other records' outcomes
(the reply, the tool results), so the two encode different things and each
rebuilds on its own.

## The corpora

`fixtures/cassettes/<provider>/` holds the recorded HTTP interactions the
provider suites in this package replay. `fixtures/effects/*.effects.json` holds
agent-produced effect logs. All fixtures are data: they are
regenerated by their producer, never edited by hand, and never regenerated to
make a check pass. `.gitattributes` exempts the cassettes from the
blank-at-eof whitespace check because SSE bodies legitimately end in a blank
line.

No corpus is embedded with `include_*!`; the binaries read them at runtime
from `CARGO_MANIFEST_DIR`, which is why `exclude` can keep them out of the
published tarball (the crates.io 10 MiB upload limit is enforced server-side
and never surfaces in `cargo publish --dry-run`).

## The recording loop

Background, not an instruction to record: recording contacts a real provider
and is a deliberate, separately authorized act.

A golden is produced from the recorded HTTP in three steps:

1. **Record the HTTP.** The producer test runs against the real provider under
   `RIG_PROVIDER_TEST_MODE=record`, on its own exact test filter, and writes a
   cassette under `fixtures/cassettes/`. The golden call is a no-op in that
   mode.
2. **Produce the agent golden.** The same producer runs again in replay mode under
   `RIG_REGENERATE_GOLDEN=1`, so the golden is generated from the *replayed*
   cassette and holds exactly the bytes replay serves.
3. **Replay the goldens.** The suite here replays them with no provider behind any
   key. A change in what the program asks (a kind), what it was answered (an
   outcome) or how a stream was delivered (its events) fails the replay naming
   the record and the JSON pointer of the difference. Fix forward, and
   re-record live when the change is intended, never by hand-editing a golden.

Hooks are program (the header names them; a different stack is refused before
the first dispatch); tools are record (a replayer answers them); nothing the
engine mints is random, so the same program produces the same log twice.

Agent producers live in this package (`tests/providers/*/cassette/corpus_*.rs`)
and the root package (`tests/core/golden_*.rs`); the shared matrix driver is
`tests/common/corpus_matrix.rs` with its `corpus_matrix/` modules.
`tests/core/golden_pairing.rs` enforces one producer per golden.

## The verification suite

`tests/verify/main.rs` is the root of the `verify` suite, one module of the
package's one test binary (`tests/integration.rs`): every matrix below is a
module of it. The shared corpus implementation (`tests/corpus/mod.rs`, which
holds the program table and the dimension table of an effect trace as a whole)
is declared once at the binary's root, beside the providers' corpus matrices
that also use it.

The unpublished `rig-cassette-minimal` package in `tests/minimal/Cargo.toml`
links the same `verify` suite and corpus into its own one binary
(`tests/minimal/integration.rs`) and reuses the effect-log and classic replay
unit-test sources through its `effect_log` suite. It depends on
`rig-cassette` with only `agent`, without the native HTTP engine, facade or
provider helpers. Testing the main cassette package does not prove this
isolation: its dev-dependencies enable the native engine.

CI runs the minimal binary separately with zero retries, and the shared
verification suite through the default-member graph with two. The all-features
workspace run excludes the nested package to avoid repeating the same sources
with unified features. `core-all` separately retains the migrated classic replay
unit tests; the default/all-features cassette library executes all migrated
library regressions. The planner tracks both the shared test entrypoints and
the shared library regression sources.

| matrix | module | subject |
|---|---|---|
| — | `golden_replay.rs` | the original corpus: ten goldens, both agent interpreters |
| A | `corpus_retrieval.rs` | retrieval effects |
| B | `corpus_hooks.rs` | the hook surface |
| C | `corpus_serving.rs` | serving policy, routing and bus ownership |
| D | `corpus_outcome.rs` | continuation, cancellation and failure outcomes |
| E | `corpus_request_shape.rs` | request-shape axes that change the spec hash |
| F | `corpus_endings.rs` | hook-ended runs |
| G | `corpus_invalid.rs` | invalid tool calls, streamed and ignored |
| H | `corpus_output.rs` | output modes |
| I | `corpus_host.rs` | a host's own families over the host's bus |
| J | `corpus_memory.rs` | memory operations |
| K | `corpus_delta.rs` | the delta wire |
| L | `corpus_resume.rs` | resumption under everything |
| M | `corpus_shaping.rs` | per-turn shaping |
| N | `corpus_breadth.rs` | provider breadth for the pass-2 shapes |
| O | `corpus_oracle.rs` | the oracle and the header |
| P | `corpus_layers.rs` | layers |
| Q | `corpus_causal.rs` | causal dispatch |
| S | `corpus_header.rs` | the header's new types |
| T | `corpus_leftovers.rs` | remaining header and outcome shapes, and `Denied` |

Each module's doc states what its matrix pins; its `Cell` and `Program`
constants are the census. Beside the matrices, `golden_refusal.rs`
proves a stale golden refuses rather than passing on a different trace,
`record_replay.rs` and `durable_execution.rs` pin recording and interrupted
runs, `interpreters_agree.rs` states interpreter agreement as a proptest
property, and `log_header.rs` pins the header.

The two agent interpreters (the classic runner and the direct `AgentRun`
driver, both in `tests/corpus/mod.rs`) replay the goldens their matrices
enumerate, including cancelled streams: the replayer answers the record as the
cancel it was, after the events it kept. A producer listed in
`fixtures/in-test-goldens.txt` replays its log record by record through its own
replayers by effect id instead of comparing it with a committed file.

## What lives where

- here: effect logs, concrete replay adapters, the cassette engine,
  `fixtures/cassettes/`, agent goldens in `fixtures/effects/`, every
  cassette-backed provider suite with its producers, and the behaviour of the
  classic agent's handlers (record and replay, durable execution, the two
  interpreters agreeing);
- the root package's `tests/core`: guards that scan the source tree and the
  fixture runners (they need the repository root), plus the one-producer-per-
  golden pairing guard;
- the root package's `tests/providers`: the live-only provider suites of
  providers with no recorded corpus;
- `rig-core`/`rig-agent` unit tests: anything that needs crate-private types.

## Running

```sh
RIG_PROVIDER_TEST_MODE=replay cargo nextest run --locked -p rig-cassette-minimal -E 'test(/^effect_log::/)' --retries 0
RIG_PROVIDER_TEST_MODE=replay cargo test --locked -p rig-cassette --lib --all-features
RIG_PROVIDER_TEST_MODE=replay cargo nextest run --locked -p rig-cassette --all-features -E 'test(/^verify::/)'
RIG_PROVIDER_TEST_MODE=replay cargo nextest run --locked -p rig-cassette-minimal --all-features --retries 0
RIG_PROVIDER_TEST_MODE=replay cargo nextest run --locked -p rig-cassette --all-features -E 'test(/^<provider>::/)'
```

`RIG_REGENERATE_GOLDEN` must be unset for all of them. The lane owners of these
executions, including their retry policies and the default-member graph twins,
are in `xtask/src/verify/checks.rs` (`tests`, `effect-corpus`,
`bus-verification`).

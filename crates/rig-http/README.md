# rig-http

The transport contracts every [Rig](https://github.com/0xPlaygrounds/rig)
provider sends through:

- `http_client`: `HttpClientExt`, the trait a transport implements; `DynHttpClient`, an erased
  client with middleware (`HttpMiddleware`); request framing, multipart forms and the error type;
- `ws_client`: the websocket contract, an accepted socket as a sink and a
  stream of frames;
- `wasm_compat`: the `Send`/`Sync` bounds and boxed futures that relax on
  browser wasm;
- `runtime` (feature `tokio`, native): the tokio runtime the bundled
  transports poll their I/O in, from any executor;
- `tungstenite` (native): the optional websocket backend.

By default this crate brings in neither Tokio nor a transport. `rig-reqwest`
provides the bundled HTTP transport. `rig-core` re-exports the contracts at
`rig_core::http_client`, `rig_core::ws_client` and `rig_core::wasm_compat`.

A transport author depends on `rig-http` alone and implements
`HttpClientExt`:

```rust
use rig_http::http_client::{HttpClientExt, DynHttpClient};

fn erase(client: impl HttpClientExt + Clone + 'static) -> DynHttpClient {
    DynHttpClient::new(client)
}
```

`send` returns a future for `Result<Response<ResponseBody>, Error>`. Every
HTTP status is a reply. Use `ResponseBody::Complete(bytes)` for one chunk,
`ResponseBody::Empty` for none, or `ResponseBody::stream(source)` for lazy
chunks. The body implements `Stream`. Consume it with `read_bounded(limit)`
for a prefix and any read failure, or `read_all()` for an unlimited read.

The `test-utils` feature adds HTTP client doubles for tests.

## Native websockets

`rig_http::tungstenite::TungsteniteClient` implements `WebSocketClientExt`
without reqwest. Enable `tungstenite` for plain `ws://`, or choose
`tungstenite-rustls` (WebPKI roots) or `tungstenite-native-tls` for `wss://`.
Each TLS feature enables the backend. Cargo unifies features, so select just
one stack across all users of tokio-tungstenite for a single-stack build.
On wasm these features add no backend. Pass a browser implementation of
`WebSocketClientExt` to `connect_with` instead.

`connect` returns the handshake status and headers with the socket as a sink
and a stream of frames. `rig-core` owns the protocols.

The backend also works when the caller has no tokio runtime (Bevy task pools, smol, `futures::executor`): the caller still owns and polls the socket, and each poll enters the context of `rig_http::runtime`, the lazily started fallback runtime `rig-reqwest` uses too. A cancelled read leaves unread frames in the socket, and dropping both halves closes it. Reading on demand is the backpressure for slow consumers.

Every socket is opened with the settings rig-core's link contract asks of a one-socket edge (`crates/rig-core/CONTRACT.md`, "A folded link: one socket"), so that a flush means the bytes left user space:

| Setting | Linux, Android | macOS, Windows, the BSDs |
|---|---|---|
| tungstenite's write buffer | 0 bytes | 0 bytes |
| `TCP_NODELAY` | set | set |
| kernel backlog of unsent bytes | `TCP_NOTSENT_LOWAT` of 4 KiB | not bounded |

A setting that cannot be applied fails `connect` with the system's error. No bound on how long a control frame waits behind frames already handed over is claimed on any system: this backend has not been run against the contract's pass mark, and where the backlog is not bounded a frame also waits behind whatever the operating system buffered.

### Server side

A server keeps its own listener and handshake. `rig_http::tungstenite::accepted` turns an upgraded `WebSocketStream` over any tokio I/O into the same `WebSocket`, with status 101 and empty headers. Build the stream with `write_buffer_size(0)`, or `accepted` refuses it. Call `rig_http::tungstenite::tune` on the accepted `TcpStream` before TLS or an HTTP upgrade takes it: it sets the two TCP options in the table above, and `accepted` cannot check that it ran. The backend's automatic pong and close replies are not reported to the caller.

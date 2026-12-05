# rig-tungstenite

The bundled [`tokio-tungstenite`](https://docs.rs/tokio-tungstenite) websocket backend for [Rig](https://crates.io/crates/rig): `TungsteniteClient`, a `WebSocketClientExt` implementation. It depends only on `rig-http`, which holds the websocket contract.

`rig-core` owns every websocket *protocol*, written against the transport-agnostic `rig_http::ws_client` contract (re-exported at `rig_core::ws_client`). This crate owns only the socket, exactly as `rig-reqwest` owns only the HTTP transport: `connect` returns the handshake's status and headers with the socket as a sink and a stream of frames. With rig-core's `tungstenite` feature, on native targets, a session opens over this backend with no backend named; without it, pass `&TungsteniteClient::new()` where a session takes a backend.

It also works when the caller has no tokio runtime (Bevy task pools, smol, `futures::executor`): the caller still owns and polls the socket, and each poll enters the context of `rig_http::runtime`, the lazily started fallback runtime `rig-reqwest` uses too. A cancelled read leaves unread frames in the socket, and dropping both halves closes it. Reading on demand is the backpressure for slow consumers.

Every socket is opened with the settings rig-core's link contract asks of a one-socket edge (`crates/rig-core/CONTRACT.md`, "A folded link: one socket"), so that a flush means the bytes left user space:

| Setting | Linux, Android | macOS, Windows, the BSDs |
|---|---|---|
| tungstenite's write buffer | 0 bytes | 0 bytes |
| `TCP_NODELAY` | set | set |
| kernel backlog of unsent bytes | `TCP_NOTSENT_LOWAT` of 4 KiB | not bounded |

A setting that cannot be applied fails `connect` with the system's error. No bound on how long a control frame waits behind frames already handed over is claimed on any system: this backend has not been run against the contract's pass mark, and where the backlog is not bounded a frame also waits behind whatever the operating system buffered.

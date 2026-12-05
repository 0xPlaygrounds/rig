# rig-tungstenite

The bundled [`tokio-tungstenite`](https://docs.rs/tokio-tungstenite) websocket backend for [Rig](https://crates.io/crates/rig): `TungsteniteClient`, a `WebSocketClientExt` implementation. It depends only on `rig-http`, which holds the websocket contract.

`rig-core` owns every websocket *protocol*, written against the transport-agnostic `rig_http::ws_client` contract (re-exported at `rig_core::ws_client`). This crate owns only the socket, exactly as `rig-reqwest` owns only the HTTP transport: `connect` returns the handshake's status and headers with the socket as a sink and a stream of frames. With rig-core's `tungstenite` feature, on native targets, a session opens over this backend with no backend named; without it, pass `&TungsteniteClient::new()` where a session takes a backend.

It also works when the caller has no tokio runtime (Bevy task pools, smol, `futures::executor`): the caller still owns and polls the socket, and each poll enters the context of `rig_http::runtime`, the lazily started fallback runtime `rig-reqwest` uses too. A cancelled read leaves unread frames in the socket, and dropping both halves closes it. Reading on demand is the backpressure for slow consumers.

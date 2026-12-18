//! A presentation-only desktop subscription, cancelled by dropping the handle.
use super::{Wake, attach, runtime};
use serde_json::{Value, json};
use std::{
    io,
    sync::{Arc, Mutex},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Notify, oneshot};

pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub png: bool,
    pub bytes: Vec<u8>,
}
/// Where the agent's input last left the pointer, in desktop pixels. Servers before
/// pointer reports never send one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pointer {
    pub x: u32,
    pub y: u32,
    /// Any button held.
    pub pressed: bool,
    /// Presses so far: a change is a click, however briefly it was held.
    pub presses: u64,
}
pub enum Update {
    Frame(Frame),
    Clear,
    Error(String),
    /// Read through [`Preview::pointer`], never [`Preview::take`].
    Pointer(Pointer),
}
type Slot = Arc<Mutex<Option<Update>>>;
pub struct Preview {
    slot: Slot,
    pointer: Arc<Mutex<Option<Pointer>>>,
    consumed: Arc<Notify>,
    _stop: oneshot::Sender<()>,
}
impl Preview {
    pub fn start(session: String, agent: String, wake: Wake) -> io::Result<Self> {
        let slot = Slot::default();
        let pointer = Arc::<Mutex<Option<Pointer>>>::default();
        let consumed = Arc::new(Notify::new());
        let (stop, quit) = oneshot::channel();
        let handle = Self {
            slot: slot.clone(),
            pointer: pointer.clone(),
            consumed: consumed.clone(),
            _stop: stop,
        };
        let rt = runtime()?;
        std::thread::Builder::new().name("native-preview".into()).spawn(move||{
   // The pointer is kept apart, so it never displaces a frame; a clear or error ends it.
   let set_pointer=|at|{if let Ok(mut p)=pointer.lock(){*p=at;}};
   let emit=|update|{
    match update{
     Update::Pointer(at)=>set_pointer(Some(at)),
     update=>{
      if !matches!(update,Update::Frame(_)){set_pointer(None);}
      if let Ok(mut s)=slot.lock(){*s=Some(update);}
     }
    }
    wake();
   };
   rt.block_on(async{tokio::select!{_=quit=>{},result=receive(&session,&agent,&emit,&consumed)=>if let Err(e)=result{emit(Update::Error(e.to_string()));}}});
  })?;
        Ok(handle)
    }
    pub fn take(&self) -> Option<Update> {
        let update = self.slot.lock().ok()?.take()?;
        if matches!(update, Update::Frame(_)) {
            self.consumed.notify_one();
        }
        Some(update)
    }
    /// The latest pointer of the desktop shown, until it is cleared.
    pub fn pointer(&self) -> Option<Pointer> {
        *self.pointer.lock().ok()?
    }
}
async fn write(w: &mut (impl AsyncWriteExt + Unpin + ?Sized), msg: Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(&msg)?;
    w.write_u32_le(u32::try_from(bytes.len()).map_err(io::Error::other)?)
        .await?;
    w.write_u32_le(0).await?;
    w.write_all(&bytes).await?;
    w.flush().await
}
async fn receive(
    session: &str,
    agent: &str,
    emit: &impl Fn(Update),
    consumed: &Notify,
) -> io::Result<()> {
    let mut channel = attach(session, true).await?;
    let stream = &mut channel.stream;
    let encoding = if session.contains('/') { "png" } else { "raw" };
    follow(stream, agent, encoding, emit, consumed).await
}

async fn follow(
    stream: &mut (impl AsyncReadExt + AsyncWriteExt + Unpin + ?Sized),
    agent: &str,
    encoding: &str,
    emit: &impl Fn(Update),
    consumed: &Notify,
) -> io::Result<()> {
    let mut sub = 0u64;
    let mut active = None;
    loop {
        let n = stream.read_u32_le().await?;
        let m = stream.read_u32_le().await?;
        if n > 65536 || m > 16777216 {
            return Err(io::Error::other("oversized desktop frame"));
        }
        let mut header = vec![0; n as usize];
        let mut bytes = vec![0; m as usize];
        stream.read_exact(&mut header).await?;
        stream.read_exact(&mut bytes).await?;
        let msg: Value = serde_json::from_slice(&header)?;
        let number = |name: &str| {
            msg.get(name)
                .and_then(Value::as_u64)
                .ok_or_else(|| io::Error::other("invalid frame metadata"))
        };
        let text = |name: &str| msg.get(name).and_then(Value::as_str);
        match text("type") {
            Some("desktops") => {
                let next = msg
                    .get("desktops")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .find(|d| d.get("agent").and_then(Value::as_str) == Some(agent))
                    .and_then(|d| d.get("id")?.as_str())
                    .map(String::from);
                if next != active {
                    sub = sub.wrapping_add(1);
                    active = next;
                    emit(Update::Clear);
                    if let Some(id) = &active {
                        write(stream,json!({"v":1,"type":"subscribe","sub":sub,"desktop":id,"encoding":encoding,"max_fps":10})).await?;
                    }
                }
            }
            Some("closed") if number("sub")? == sub => {
                active = None;
                emit(Update::Clear);
            }
            Some("frame")
                if number("sub")? == sub
                    && active.is_some()
                    && active.as_deref() == text("desktop") =>
            {
                let width = u32::try_from(number("width")?).map_err(io::Error::other)?;
                let height = u32::try_from(number("height")?).map_err(io::Error::other)?;
                let png = encoding == "png";
                if text("encoding") != Some(encoding)
                    || width == 0
                    || height == 0
                    || width > 8192
                    || height > 8192
                    || (!png && width * height * 4 != m)
                {
                    return Err(io::Error::other("invalid desktop dimensions"));
                }
                emit(Update::Frame(Frame {
                    width,
                    height,
                    png,
                    bytes,
                }));
                consumed.notified().await;
                write(stream, json!({"type":"ack","sub":sub,"seq":number("seq")?})).await?;
            }
            Some("pointer")
                if number("sub")? == sub
                    && active.is_some()
                    && active.as_deref() == text("desktop") =>
            {
                let coordinate = |name| u32::try_from(number(name)?).map_err(io::Error::other);
                emit(Update::Pointer(Pointer {
                    x: coordinate("x")?,
                    y: coordinate("y")?,
                    pressed: number("buttons")? != 0,
                    presses: number("presses")?,
                }));
            }
            Some("error") => {
                let message = text("message").unwrap_or("preview error");
                // A capture can fail before the desktop is unregistered.
                // Only a connection error ends discovery of its replacement.
                if msg.get("sub").is_none_or(Value::is_null) {
                    return Err(io::Error::other(message.to_owned()));
                }
                if number("sub")? == sub && active.take().is_some() {
                    emit(Update::Error(message.to_owned()));
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_the_watched_desktops_pointer_is_reported() -> io::Result<()> {
        let (mut server, mut client) = tokio::io::duplex(4096);
        let pointer = |sub: u64, desktop: &str, x: u32| {
            json!({"type":"pointer","sub":sub,"desktop":desktop,"x":x,"y":2,"buttons":1,
                "presses":3,"from_a_later_server":true})
        };
        for msg in [
            pointer(1, "d", 9),
            json!({"type":"desktops","desktops":[{"agent":"a","id":"d"},{"agent":"b","id":"e"}]}),
            pointer(0, "d", 9),
            pointer(1, "e", 9),
            pointer(1, "d", 5),
            json!({"type":"some_later_message","sub":1}),
            json!({"type":"closed","sub":1,"desktop":"d"}),
            pointer(1, "d", 7),
        ] {
            write(&mut server, msg).await?;
        }
        server.shutdown().await?;
        let seen = std::cell::RefCell::new(Vec::new());
        let observe = |update| {
            seen.borrow_mut().push(match update {
                Update::Pointer(at) => Some(at),
                _ => None,
            })
        };
        let ended = follow(&mut client, "a", "png", &observe, &Notify::new()).await;
        if !ended.is_err_and(|e| e.kind() == io::ErrorKind::UnexpectedEof) {
            return Err(io::Error::other(
                "a pointer or unknown message ended the stream",
            ));
        }
        let at = Pointer {
            x: 5,
            y: 2,
            pressed: true,
            presses: 3,
        };
        // The clear on subscribing, the one pointer of its subscription, then its close.
        if seen.into_inner() != [None, Some(at), None] {
            return Err(io::Error::other("wrong pointers reported"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn capture_failure_does_not_end_desktop_discovery() -> io::Result<()> {
        let (mut server, mut client) = tokio::io::duplex(4096);
        let listing = |id: &str| json!({"type":"desktops","desktops":[{"agent":"a","id":id}]});
        for msg in [
            listing("old"),
            json!({"type":"error","sub":1,"message":"capture ended"}),
            listing("new"),
            json!({"type":"error","sub":1,"message":"late error"}),
            json!({"type":"error","sub":null,"message":"connection ended"}),
        ] {
            write(&mut server, msg).await?;
        }
        server.shutdown().await?;
        let errors = std::cell::RefCell::new(Vec::new());
        let observe = |update| {
            if let Update::Error(reason) = update {
                errors.borrow_mut().push(reason);
            }
        };
        let result = follow(&mut client, "a", "raw", &observe, &Notify::new()).await;
        if errors.into_inner() != ["capture ended"] {
            return Err(io::Error::other("wrong subscription errors reported"));
        }
        if !result.is_err_and(|e| e.to_string() == "connection ended") {
            return Err(io::Error::other("discovery ended before connection error"));
        }
        drop(client);
        for expected in ["old", "new"] {
            let n = server.read_u32_le().await?;
            if server.read_u32_le().await? != 0 {
                return Err(io::Error::other("unexpected subscription payload"));
            }
            let mut bytes = vec![0; n as usize];
            server.read_exact(&mut bytes).await?;
            let msg: Value = serde_json::from_slice(&bytes)?;
            if msg.get("desktop").and_then(Value::as_str) != Some(expected) {
                return Err(io::Error::other(format!(
                    "expected subscription to {expected}"
                )));
            }
        }
        Ok(())
    }
}

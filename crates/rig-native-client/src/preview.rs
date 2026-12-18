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
pub enum Update {
    Frame(Frame),
    Clear,
    Error(String),
}
type Slot = Arc<Mutex<Option<Update>>>;
pub struct Preview {
    slot: Slot,
    consumed: Arc<Notify>,
    _stop: oneshot::Sender<()>,
}
impl Preview {
    pub fn start(session: String, agent: String, wake: Wake) -> io::Result<Self> {
        let slot = Slot::default();
        let consumed = Arc::new(Notify::new());
        let (stop, quit) = oneshot::channel();
        let handle = Self {
            slot: slot.clone(),
            consumed: consumed.clone(),
            _stop: stop,
        };
        let rt = runtime()?;
        std::thread::Builder::new().name("native-preview".into()).spawn(move||{
   let emit=|update|{if let Ok(mut s)=slot.lock(){*s=Some(update);}wake();};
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
                return Err(io::Error::other(format!("expected subscription to {expected}")));
            }
        }
        Ok(())
    }
}

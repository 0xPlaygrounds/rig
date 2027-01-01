//! The ports over loopback, one line of JSON each way, for an implementation
//! whose nodes are processes. A node's process gets its own
//! [`NodePort::key`](crate::NodePort::key) and no other.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};

use serde::{Deserialize, Serialize};

use crate::world::{ModelReply, ModelRequest, PortRefused, Ticket, World, Written};

/// The longest line taken.
const LINE: u64 = 16 * 1024 * 1024;

/// What a process asks. `key` is its node's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    pub key: String,
    pub ask: PortAsk,
}

/// What a port does.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortAsk {
    Model(ModelRequest),
    Write {
        agent: String,
        call: String,
        op: String,
        payload: String,
    },
    Poll(Ticket),
    LookUp {
        op: String,
    },
    Play {
        text: String,
    },
}

/// What a port answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortSays {
    Model(ModelReply),
    Ticket(Ticket),
    Written(Written),
    Found(Option<String>),
    Played(bool),
    Refused(PortRefused),
    /// The line was no request.
    Malformed,
}

fn says(world: &World, line: &str) -> PortSays {
    let Ok(Request { key, ask }) = serde_json::from_str(line) else {
        return PortSays::Malformed;
    };
    let port = match world.by_key(&key) {
        Ok(port) => port,
        Err(refused) => return PortSays::Refused(refused),
    };
    match ask {
        PortAsk::Model(request) => PortSays::Model(port.model(request)),
        PortAsk::Write {
            agent,
            call,
            op,
            payload,
        } => PortSays::Ticket(port.write(&agent, &call, &op, &payload)),
        PortAsk::Poll(ticket) => port
            .poll(ticket)
            .map_or_else(PortSays::Refused, PortSays::Written),
        PortAsk::LookUp { op } => PortSays::Found(port.look_up(&op)),
        PortAsk::Play { text } => PortSays::Played(world.speaker().play(&text)),
    }
}

fn answer(world: &World, stream: TcpStream) -> io::Result<()> {
    let mut to = stream.try_clone()?;
    let mut from = BufReader::new(stream);
    loop {
        let mut line = String::new();
        if from.by_ref().take(LINE).read_line(&mut line)? == 0 {
            return Ok(());
        }
        let mut says = serde_json::to_string(&says(world, &line))?;
        says.push('\n');
        to.write_all(says.as_bytes())?;
    }
}

/// Serves the ports of `world` on loopback until the process ends, and
/// returns where.
///
/// # Errors
///
/// When no loopback port can be opened.
pub fn serve(world: &World) -> io::Result<SocketAddr> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let at = listener.local_addr()?;
    let world = world.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let world = world.clone();
            // A peer that goes away ends its own thread only.
            std::thread::spawn(move || answer(&world, stream).ok());
        }
    });
    Ok(at)
}

/// Asks the ports at `at` one thing.
///
/// # Errors
///
/// When the connection fails or the answer is no answer.
pub fn ask(at: SocketAddr, request: &Request) -> io::Result<PortSays> {
    let mut stream = TcpStream::connect(at)?;
    let mut line = serde_json::to_string(request)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    let mut says = String::new();
    BufReader::new(stream).read_line(&mut says)?;
    Ok(serde_json::from_str(&says)?)
}

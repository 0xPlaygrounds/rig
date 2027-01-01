//! `nodes-port write <op> <payload>`: the effect of a tool, for any program
//! that can run a command. It waits for the result and prints it.
//! `NODES_PORT` is the address of the ports, and `NODES_KEY` the key of the
//! machine it runs on.

use std::error::Error;
use std::process::ExitCode;
use std::time::Duration;

use rig_nodes_conformance::Written;
use rig_nodes_conformance::wire::{PortAsk, PortSays, Request, ask};

fn run() -> Result<String, Box<dyn Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [does, op, payload] = words.as_slice() else {
        return Err("usage: nodes-port write <op> <payload>".into());
    };
    if does != "write" {
        return Err(format!("there is no `{does}`").into());
    }
    let (at, key) = (std::env::var("NODES_PORT")?, std::env::var("NODES_KEY")?);
    let at = at.parse()?;
    let send = |what| {
        let key = key.clone();
        ask(at, &Request { key, ask: what })
    };
    let write = PortAsk::Write {
        agent: String::new(),
        op: op.clone(),
        payload: payload.clone(),
    };
    let PortSays::Ticket(ticket) = send(write)? else {
        return Err("the write was not taken".into());
    };
    loop {
        match send(PortAsk::Poll(ticket))? {
            PortSays::Written(Written::Pending) => std::thread::sleep(Duration::from_millis(5)),
            PortSays::Written(Written::Done { result }) => return Ok(result),
            _ => {
                return Err("the result was lost. It may have partly run; check before \
                            running it again."
                    .into());
            }
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(result) => {
            println!("{result}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

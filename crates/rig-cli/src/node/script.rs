//! Shell access to the same conversations as the paired terminal.
use super::{
    ensure, find,
    remote::{call, machine_target},
};
use rig_harness_protocol::launch::Launch;
use rig_nodes::{Cursor, Op, Origin, Reader, Reply, Row, RowKind, Target};
use serde_json::{Value, json};
use std::{error::Error, time::Duration};
use uuid::Uuid;

pub(super) fn run(launch: &Launch, args: &[&str]) -> Result<Value, Box<dyn Error>> {
    ensure(launch)?;
    let (mut target, args) = match args {
        ["--node", machine, rest @ ..] => (machine_target(launch, machine)?, rest),
        _ => (
            Target {
                node: "local".into(),
                session: String::new(),
                agent: String::new(),
            },
            args,
        ),
    };
    let id = Uuid::new_v4().to_string();
    if let ["start", folder, options @ ..] = args {
        let model = match options {
            [] => None,
            ["--model" | "-m", model] => Some((*model).to_owned()),
            _ => return Err(super::USAGE.into()),
        };
        let op = Op::Start {
            id: id.clone(),
            folder: (*folder).into(),
            resume: None,
            model,
        };
        return match call(launch, &target, op)? {
            Reply::Starting => Ok(json!({"start":id})),
            Reply::Failed(why) => Err(why.into()),
            reply => Err(format!("start: {reply:?}").into()),
        };
    }
    let Reply::Sessions(rows) = call(launch, &target, Op::Sessions)? else {
        return Err("cannot list sessions".into());
    };
    let (session, agent) = match args {
        ["list"] => return Ok(json!(rows)),
        ["call", session, rest @ ..] if rest.len() <= 1 => (*session, rest.first()),
        ["stop", session, "--yes"] => (*session, None),
        ["send" | "wait", session, _, rest @ ..] if rest.len() <= 1 => (*session, rest.first()),
        _ => return Err(super::USAGE.into()),
    };
    let row = find(&rows, session).ok_or("no unique live session")?;
    target.session = row.id.clone();
    let incarnation = row.incarnation.clone();
    if let ["stop", ..] = args {
        return match call(launch, &target, Op::Stop { id, incarnation })? {
            Reply::Stopping => Ok(json!({"stopping":row.id})),
            reply => Err(format!("stop: {reply:?}").into()),
        };
    }
    target.agent = row
        .agents
        .iter()
        .find(|a| agent.is_none_or(|wanted| a.agent == *wanted))
        .ok_or("no such live agent")?
        .agent
        .clone();
    if let ["call", ..] = args {
        use std::io::Read;
        let mut body = Vec::new();
        std::io::stdin().take(65537).read_to_end(&mut body)?;
        if body.len() > 65536 {
            return Err("call exceeds 64 KiB".into());
        }
        let request: Value =
            serde_json::from_slice(&body).map_err(|_| "expected a JSON call on stdin")?;
        let (_, mut answer) = super::request(
            &launch.home(),
            json!({"invoke":[[target,incarnation],id,request]}),
        )?;
        return Ok(answer
            .get_mut("response")
            .ok_or("missing call response")?
            .take());
    }
    let scoped = |op| {
        call(
            launch,
            &target,
            Op::Attached {
                incarnation: incarnation.clone(),
                op: Box::new(op),
            },
        )
    };
    match args {
        ["send", _, text, ..] => {
            let op = Op::Submit {
                attached: Vec::new(),
                continues: None,
                id: id.clone(),
                text: (*text).into(),
                queue: true,
                from: Origin::Program {
                    name: "rig node json".into(),
                },
            };
            match scoped(op).map_err(|why| format!("uncertain send {id}: {why}"))? {
                Reply::Accepted { .. } => {
                    Ok(json!({"id":id,"agent":target.agent,"session":row.id}))
                }
                reply => Err(format!("send {id}: {reply:?}").into()),
            }
        }
        ["wait", _, message, ..] => wait(Reader::new(target.clone()), message, scoped),
        _ => Err(super::USAGE.into()),
    }
}

fn wait(
    mut reader: Reader,
    message: &str,
    scoped: impl Fn(Op) -> std::io::Result<Reply>,
) -> Result<Value, Box<dyn Error>> {
    let mut request = reader.next();
    loop {
        let reply = scoped(request.op.clone())?;
        if let Reply::Rejected(why) = reply {
            return Err(format!("wait: {why:?}").into());
        }
        reader
            .take(&request, reply)
            .ok_or("invalid conversation reply")?;
        let mut rows = reader.rows().iter();
        if let Some(sent) = rows.find(|r| r.sent.as_deref() == Some(message)) {
            if reader.turn().is_none() && sent.kind == RowKind::Report {
                let row = answer(rows)?;
                return complete(row, reader.at().ok_or("missing cursor")?, scoped);
            }
        } else if let Some(older) = reader.older() {
            request = older;
            continue;
        } else {
            return Err("message not found".into());
        }
        std::thread::sleep(Duration::from_millis(300));
        request = reader.next();
    }
}
// A later prompt must never donate its answer to a failed or interrupted turn.
fn answer<'a>(rows: impl Iterator<Item = &'a Row>) -> Result<&'a Row, Box<dyn Error>> {
    let mut answer = None;
    for row in rows {
        match row.kind {
            RowKind::User | RowKind::Report => break,
            RowKind::Notice if row.id.starts_with("turn ") => return Err(row.text.clone().into()),
            RowKind::Tool => answer = None,
            RowKind::Agent if row.id != "live" => answer = Some(row),
            _ => {}
        }
    }
    answer.ok_or_else(|| "no distinct answer to this message".into())
}

fn complete(
    row: &Row,
    at: &Cursor,
    scoped: impl Fn(Op) -> std::io::Result<Reply>,
) -> Result<Value, Box<dyn Error>> {
    if !row.cut {
        return Ok(json!(row));
    }

    let mut data = String::new();
    loop {
        let op = Op::Whole {
            at: at.clone(),
            row: row.id.clone(),
            from: data.len(),
        };
        let Reply::Part { text, more } = scoped(op)? else {
            return Err("answer changed".into());
        };
        data.push_str(&text);
        if text.is_empty() || data.len() > 8 * 1024 * 1024 {
            return Err("invalid or oversized answer".into());
        }
        if !more {
            let whole: Row = serde_json::from_str(&data)?;
            if whole.id != row.id || whole.kind != row.kind || whole.cut {
                return Err("invalid answer".into());
            }
            return Ok(json!(whole));
        }
    }
}

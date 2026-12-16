//! Workspace files through the running agent's grants. Never fall back to local I/O.
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;

const USAGE: &str = "files read PATH [FIRST [COUNT]] | image PATH | write PATH [--empty] < text | edit PATH [--all] < pairs.json";

fn input() -> Result<String, Box<dyn std::error::Error>> {
    const LIMIT: u64 = 16 * 1024 * 1024;
    let mut text = String::new();
    io::stdin()
        .lock()
        .take(LIMIT + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 > LIMIT || text.contains('\0') {
        return Err("expected text without NUL, at most 16 MiB".into());
    }
    Ok(text)
}

fn request(name: &str, args: Value, image: bool) -> Result<String, Box<dyn std::error::Error>> {
    let socket = std::env::var_os("RIG_TOOL_SOCKET")
        .ok_or("run with Rig home Cargo; no file service connection")?;
    let mut stream = UnixStream::connect(socket)?;
    let message = json!({"name":name,"args":args,"attach_image":image});
    serde_json::to_writer(&mut stream, &message)?;
    stream.write_all(b"\n")?;
    let mut reply = String::new();
    BufReader::new(stream.take(8 * 1024 * 1024)).read_line(&mut reply)?;
    let value: Value = serde_json::from_str(&reply)?;
    let text = value
        .get("text")
        .and_then(Value::as_str)
        .ok_or("invalid file service response")?;
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(text.to_owned().into());
    }
    if image && value.get("attached").and_then(Value::as_bool) != Some(true) {
        return Err(
            "host did not confirm a typed attachment; upgrade the bridge or check the file".into(),
        );
    }
    Ok(text.to_owned())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [op, path, flags @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    match op.as_str() {
        "read" if flags.len() <= 2 => {
            if matches!(
                path.rsplit('.')
                    .next()
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .as_str(),
                "png" | "jpg" | "jpeg" | "gif" | "webp"
            ) {
                return Err("use files image PATH for images".into());
            }
            let first = flags
                .first()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(1);
            let count = flags
                .get(1)
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(200);
            let text = request(
                "read",
                json!({"path":path,"offset":first,"limit":count}),
                false,
            )?;
            for (i, line) in text.lines().enumerate() {
                println!("{:>6}  {line}", first.saturating_add(i));
            }
        }
        "image" if flags.is_empty() => println!("{}", request("read", json!({"path":path}), true)?),
        "write" if flags.is_empty() || flags == ["--empty"] => {
            let content = input()?;
            if content.is_empty() && flags.is_empty() {
                return Err("use --empty for intentional empty writes".into());
            }
            println!(
                "{}",
                request("write", json!({"path":path,"content":content}), false)?
            );
        }
        "edit" if flags.is_empty() || flags == ["--all"] => {
            let pairs: Vec<[String; 2]> = serde_json::from_str(&input()?)?;
            if pairs.is_empty() || pairs.iter().any(|[old, _]| old.is_empty()) {
                return Err("supply nonempty [old,new] pairs".into());
            }
            let edits = pairs.into_iter().map(|[old, new]| {
                json!({"old_text":old, "new_text":new, "replace_all":!flags.is_empty()})
            }).collect::<Vec<_>>();
            println!(
                "{}",
                request("edit", json!({"path":path,"edits":edits}), false)?
            );
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}");
        return;
    }
    if let Err(error) = run() {
        eprintln!("files: {error}");
        std::process::exit(1);
    }
}

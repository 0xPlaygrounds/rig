//! Read or propose a complete selection for the Focus corpus plugin.
use rig_host::{call_tool, json, serde_json};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let op = args.next().unwrap_or_else(|| "read".to_owned());
    let version = args.next();
    let snapshot = call_tool("focus_memory", json!({"op":"read"}))?;
    if op == "read" && version.is_none() {
        println!("{snapshot}");
        return Ok(());
    }
    if !matches!(op.as_str(), "preview" | "set" | "reset") {
        return Err(
            "usage: focus read | preview VERSION [ID ...] | set VERSION [ID ...] | reset VERSION"
                .into(),
        );
    }
    let info: serde_json::Value = serde_json::from_str(&snapshot)?;
    let expected = version.ok_or("pass selection_version from read")?;
    if info
        .get("selection_version")
        .and_then(serde_json::Value::as_str)
        != Some(expected.as_str())
    {
        return Err("selection changed; read again".into());
    }
    let hide = args
        .map(|s| s.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()?;
    let base = info.get("base").ok_or("missing snapshot version")?;
    let result = call_tool("focus_memory", json!({"op":op,"base":base,"hide":hide}))?;
    println!("{result}");
    Ok(())
}

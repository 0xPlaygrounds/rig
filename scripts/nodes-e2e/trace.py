"""Timestamp actual dial attempts in the CI checkout and private Iroh copy.

No event can carry a credential or any application data.
"""

from pathlib import Path
import os


def mark(event):
    return '''{
        use std::io::Write as _;
        if let Some(path) = std::env::var_os("E2E_TRACE")
            && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path)
            && let Ok(now) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            let line = format!("{:.6} {} EVENT\\n", now.as_secs_f64(), std::process::id());
            let _ = file.write_all(line.as_bytes());
        }
    }
    '''.replace('EVENT', event)


def patch(path, edits):
    source = path.read_text()
    for old, new in edits:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    path.write_text(source)


actor = Path(os.environ['LAB']) / 'iroh/src/socket/transports/relay/actor.rs'
dial = 'let client = match self.run_dialing()'
ready = 'self.metrics.relay_conns_success.inc();'
patch(actor, [(dial, mark('relay-dial') + dial), (ready, mark('relay-ready') + ready)])
pairing = Path('crates/rig-nodes/src/network/pairing.rs')
connect = 'let conn = self.node.endpoint.connect(id, PAIRED).await?;'
admitted = 'book.outgoing.insert(id, conn.clone());'
patch(pairing, [
    (connect, mark('peer-dial') + connect),
    (admitted, admitted + '\n' + mark('peer-admitted')),
])
network = Path('crates/rig-nodes/src/network.rs')
reply = 'let response = recv.read_to_end(MAX_REPLY).await?;'
patch(network, [(reply, """
    let kind = match &request.op {
        Op::List => "list",
        Op::Read { .. } => "rows",
        _ => "other",
    };
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let stream = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if request.op.reads() { """ + mark('{stream}:{kind}:read-send') + """ }
    """ + reply + """
    if request.op.reads() { """ + mark('{stream}:{kind}:read-reply') + ' }')])

"""Bind the earlier 90 faults to the exam revision. Unchanged patches are copied; the rest get the same change at its new place."""
import difflib, subprocess, sys
from pathlib import Path
SHA='ab107e720a193771ba6e073a3d722b0e9cd66753'
v=Path(__file__).resolve().parent.parent; out=v/'exam'
GONE={'kC1':'every held start is unattended now, there is no branch to take wrongly',
      'kD1':'a second view and its terminal-query filter are gone','kD6':'the same filter',
      'kD2':'the holder no longer parses a paste opener per view'}
rows={}
for f in (v/'held/first.tsv',v/'next/draw.tsv'):
    for line in f.read_text().splitlines():
        k,s,path,t=line.split('\t'); rows[k]=(s,path,t)
n='crates/rig-cli/src/node.rs'; r='crates/rig-cli/src/run.rs'; h='plugins/rig-workspaces/src/hold/'
b=h+'holder.rs'; a=h+'attach.rs'; d=h+'detach.rs'
E={}
def at(k,path,*c): E[k]=(path,c)
L='let layout = HoldLayout::new(home.root()).launcher();'
find='args.push(home.find(named)?.to_string().into());'
at('hA1',b,'let lock = Binding::acquire(layout, &config.name)?;','''let mut config = config.clone();
        let lock = match Binding::acquire(layout, &config.name) {
            Err(HoldError::AlreadyHeld(_)) => { config.name.push_str("-second"); Binding::acquire(layout, &config.name)? }
            other => other?,
        };''')
att='["attach"] => return show(&layout, None)'
at('hA2',n,att,'["attach"] => return show(&HoldLayout::new(home.root()), None)')
at('hA3',n,att,'["attach"] => return show(&HoldLayout::new(std::env::home_dir().ok_or("no home")?.join(".rig")).launcher(), None)')
at('hA5R',n,att,'["attach"] => return show(&HoldLayout::new(home.root().parent().ok_or("no parent")?).launcher(), None)')
at('hB3',n,'home.find(named)?.to_string()','home.saved_sessions().into_iter().max_by_key(|(_, d)| d.log().metadata().and_then(|m| m.modified()).ok()).ok_or("none")?.0.to_string()')
at('hB4',n,'if let [_, _, named] = words {','if let [_, _, named] = words && home.find(named).is_ok() {')
at('hB6',r,'let session = claimed.id.clone();\n        let said = match step {','let session = claimed.id.clone();\n        if matches!(step, Step::Restart { to: None, .. }) { claimed.lock.take(); }\n        let said = match step {')
at('hC4',n,'Err(HoldError::AlreadyHeld(_)) => {\n                    return','Err(HoldError::AlreadyHeld(_)) => {\n                    if let Ok(Some(current)) = Held::contact(&layout, HELD) { let _ = current.stop(GRACE); }\n                    return',
   'if Held::contact(&layout, HELD)?.is_some() {','if let Some(current) = Held::contact(&layout, HELD)? {\n                let _ = current.stop(GRACE);')
at('hC5',b,'Err(error) => {\n                pty.abort()?;\n                return Err(error.into());\n            }','Err(_) => {}')
at('hC6',n,'Err("no rig is held here; `rig node start` starts one".into())','Ok(ExitCode::SUCCESS)')
at('hC7',n,'let mut args = vec![UNATTENDED.into(), TERMINAL_OPTION.into()];','let mut args = vec![UNATTENDED.into(), TERMINAL_OPTION.into()];\n            if std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var_os("DISPLAY").is_some() { args.pop(); }')
at('hD3',a,'input = Input::Detaching;\n                            prefix','[prefix, vec![28, 28]].concat()')
at('hD5',a,'input = Input::Detaching;\n                            prefix','let _ = prefix; input = Input::Detaching;\n                            Vec::new()')
def replay(k,cond):
    call='''handle_client_read(
                        client,
                        &mut pty,
                        &mut pty_in_buf,
                        &mut pending_bounce,
                        layout.is_launcher().then_some(&mut paste),
                    );'''
    at(k,b,'let mut pending_bounce: Option<PendingBounce> = None;','let mut replay = Vec::<u8>::new();\n        let mut missed = false;\n        let mut pending_bounce: Option<PendingBounce> = None;',
       'header.copy_from_slice(&data_header(n));','missed |= clients.iter().all(|c| c.state != ClientState::Attached);\n                            header.copy_from_slice(&data_header(n));',
       call,'let opening = client.state == ClientState::Handshake;\n                    let before = pty_in_buf.len();\n                    '+call+'''
                    if opening && client.state == ClientState::Attached && '''+cond+''' {
                        pty_in_buf.extend(replay.drain(..));
                        missed = false;
                    } else if pty_in_buf.len() > before {
                        replay.extend(pty_in_buf.iter().skip(before).copied());
                    }''')
replay('hD4','replay.iter().any(|b| matches!(*b, 10 | 13))'); replay('hF1','missed')
at('hD7',n,'match initial.map_or_else(|| attach(layout, HELD), attach::initial) {','match initial.map_or_else(|| attach(layout, HELD), attach::initial).or_else(|error| { if matches!(error, HoldError::Disconnected) { std::thread::sleep(Duration::from_millis(500)); attach(layout, HELD) } else { Err(error) } }) {')
at('hE2',n,'let ask = words == ["stop"];','let ask = words == ["stop"] && launch.terminal;')
at('j03',n,find,'home.find(named)?; args.push((*named).into());')
at('j07',a,'stdout.write_all(&bytes)?;','if bytes.len()>8 { stdout.write_all(&bytes)?; }')
at('j09',d,'self.single(&mut out);\n                out.push(byte);','let prefix = self.pressed.is_some(); self.single(&mut out);\n                if !prefix { out.push(byte); }')
at('j11',b,'pty_in_buf.extend(b"\\x1b[201~");','pty_in_buf.extend(b"\\x1b[201~\\r");')
at('j12',b,'pty_in_buf.extend(bytes);','let mut bytes=bytes; if let Some(i)=bytes.iter().position(|c| matches!(*c,10|13)) && i+1<bytes.len() { bytes.remove(i); } pty_in_buf.extend(bytes);')
at('kA3',n,L,'let layout = HoldLayout::new(home.root().to_string_lossy().trim_end().to_string()).launcher();')
at('kC2',r,'return Err(format!(\n                    "missing {}; set it or start at a terminal",\n                    variable.to_string_lossy()\n                )\n                .into());','return Err("failed to start".into());')
at('kD3',d,'if IGNORE.contains(&key) {','if IGNORE.contains(&key) { self.pressed=None;')
at('kD4',a,'\\x1b[?1049h\\x1b[?2004hRig','\\x1b[?1049hRig')
at('kD5',a,'if !was_ready || !ready || discarding {','let _ = was_ready; if discarding {')
at('kD7',a,'if !launcher && let Some(guard) = &mut raw_guard {','if let Some(guard) = &mut raw_guard {')
src=Path(sys.argv[1]); draw=[]
for k,(s,path,t) in rows.items():
    if k in GONE: continue
    if k in E:
        path,c=E[k]
        old=(src/path).read_text(); new=old
        for x,y in zip(c[::2],c[1::2],strict=True):
            assert new.count(x)==1,(k,x,new.count(x)); new=new.replace(x,y)
        text=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path))
    else:
        text=(v/('held' if k[0]=='h' else 'next')/(k+'.patch')).read_text()
    (out/(k+'.patch')).write_text(text)
    assert subprocess.run(['git','apply','--check',out/(k+'.patch')],cwd=src).returncode==0,k
    draw.append('\t'.join((k,s,path,'rebound' if k in E else 'same',t)))
(out/'draw.tsv').write_text('\n'.join(draw)+'\n')
(out/'gone.tsv').write_text(''.join(f'{k}\t{rows[k][0]}\t{rows[k][2]}\t{w}\n' for k,w in GONE.items()))
print(len(draw),sum('\tserious\t' in x for x in draw))

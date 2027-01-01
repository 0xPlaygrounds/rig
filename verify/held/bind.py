"""Generate independent single-fault unified diffs from the frozen source, not a local checkout."""
import difflib, subprocess
from pathlib import Path
sha='c5a657f94d728e632227f5876b3fb3faab4f969a'
out=Path(__file__).parent
rows={r.split('\t')[0]:r.split('\t')[1:] for r in (out.parent/'a/held.tsv').read_text().splitlines()}
manifest=[]
def bind(key,path,*edits,replace=None):
    k='h'+key
    severity,harm=rows[k]
    if replace:
        k+='R'; harm=replace
    src=subprocess.check_output(['git','show',sha+':'+path],text=True)
    dst=src
    for a,b in zip(edits[::2],edits[1::2],strict=True):
        assert dst.count(a)==1,(key,a,dst.count(a))
        dst=dst.replace(a,b)
    (out/(k+'.patch')).write_text(''.join(difflib.unified_diff(src.splitlines(True),dst.splitlines(True),'a/'+path,'b/'+path)))
    manifest.append('\t'.join([k,severity,path,harm]))
h='plugins/rig-workspaces/src/hold/'
n='crates/rig-cli/src/node.rs'; run='crates/rig-cli/src/run.rs'; p='crates/rig-harness-protocol/src/lib.rs'
s=h+'state.rs'; a=h+'attach.rs'; b=h+'holder.rs'; ecs='crates/rig-ecs/src/'
bind('A1',b,'let lock = Binding::acquire(layout, &config.name)?;', '''let mut config = config.clone();
        let lock = match Binding::acquire(layout, &config.name) {
            Err(HoldError::AlreadyHeld(_)) => {
                config.name.push_str("-second");
                Binding::acquire(layout, &config.name)?
            }
            other => other?,
        };''')
bind('A2',n,'["attach"] => return show(&layout)', '["attach"] => return show(&HoldLayout::new(home.root()))')
bind('A3',n,'["attach"] => return show(&layout)', '["attach"] => return show(&HoldLayout::new(std::env::home_dir().ok_or("no home")?.join(".rig")).launcher())')
bind('A4',s,'io::ErrorKind::ConnectionRefused => {}','io::ErrorKind::ConnectionRefused => return Err(err.into()),')
bind('A5',n,'["attach"] => return show(&layout)', '["attach"] => return show(&HoldLayout::new(home.root().parent().ok_or("no parent")?).launcher())',replace='Attach in a nested home selects the containing home instead.')
bind('A6',n,'Err(_) => "not answering"','Err(_) => "none"')
bind('A7',s,'if identity(&self.path).ok() == Some(self.identity) {','if self.path.exists() {')
bind('B1',run,'lock: Some(lock),','lock: if reason == StartReason::Resumed { None } else { Some(lock) },')
bind('B2',p,'Err(std::fs::TryLockError::WouldBlock) => Ok(None),','Err(std::fs::TryLockError::WouldBlock) => Ok(Some(SessionLock { dir: self.clone(), file })),')
bind('B3',n,'home.find(named)?.to_string()', 'home.saved_sessions().into_iter().max_by_key(|(_, d)| d.log().metadata().and_then(|m| m.modified()).ok()).ok_or("none")?.0.to_string()')
bind('B4',n,'if let [_, _, named] = words {','if let [_, _, named] = words && home.find(named).is_ok() {')
bind('B5',run,'claimed.directory = saved;', 'claimed.directory = here.map(Path::to_path_buf).or(saved);')
bind('B6',run,'let session = claimed.id.clone();\n        let said = match step {','let session = claimed.id.clone();\n        if matches!(step, Step::Restart { to: None, .. }) { claimed.lock.take(); }\n        let said = match step {')
bind('B7',p,'self.hold_lock(true)\n','if self.launcher_lock().exists() { return Ok(None); }\n        self.hold_lock(true)\n',replace='A stale launcher lock file after exit blocks a later resume.')
bind('C1',n,'run.heard_ready() && run.took_screen() && !is_free(&run.lock())','held.leader != 0')
bind('C2',n,'run.heard_ready() && run.took_screen() && !is_free(&run.lock())','(run.heard_ready() && run.took_screen() && !is_free(&run.lock())) || home.runs().read_dir().into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().parse().is_ok_and(|pid| pid != held.leader && home.run(pid).heard_ready()))')
bind('C3',b,'None => Err(HoldError::StartupFailed(\n                "holder exited before socket became ready".into(),\n            )),','None => Ok(()),')
bind('C4',n,'let mut holder = start_detached(&layout, &config, &program)?;', '''let mut holder = start_detached(&layout, &config, &program).inspect_err(|_| {
                if let Ok(Some(current)) = Held::contact(&layout, HELD) { let _ = current.stop(GRACE); }
            })?;''')
bind('C5',b,'if let Err(error) = ready() {\n            pty.abort()?;\n            return Err(error.into());\n        }','let _ = ready();')
bind('C6',n,'Err("no rig is held here; `rig node start` starts one".into())','Ok(ExitCode::SUCCESS)')
bind('C7',n,'let mut args = vec![TERMINAL_OPTION.into()];','let mut args = vec![TERMINAL_OPTION.into()];\n            if std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var_os("DISPLAY").is_some() { args.clear(); }')
bind('D1',b,'clients.retain(|c| c.state != ClientState::Closed);','let had_views = !clients.is_empty();\n            clients.retain(|c| c.state != ClientState::Closed);\n            if had_views && clients.is_empty() { stop_requested.store(true, Ordering::SeqCst); }')
bind('D2',b,'let _ = pty.resize(cols, alt_rows);','let _ = alt_rows;')
bind('D3',a,'input = Input::Detaching;\n                            prefix','[prefix, vec![28, 28]].concat()')
def replay(key,condition):
    bind(key,b,'let mut pending_bounce: Option<PendingBounce> = None;', 'let mut replay = Vec::<u8>::new();\n        let mut missed = false;\n        let mut pending_bounce: Option<PendingBounce> = None;', 'header.copy_from_slice(&data_header(n));','missed |= clients.iter().all(|c| c.state != ClientState::Attached);\n                            header.copy_from_slice(&data_header(n));','handle_client_read(client, &mut pty, &mut pty_in_buf, &mut pending_bounce);','''let opening = client.state == ClientState::Handshake;
                    let before = pty_in_buf.len();
                    handle_client_read(client, &mut pty, &mut pty_in_buf, &mut pending_bounce);
                    if opening && client.state == ClientState::Attached && '''+condition+''' {
                        pty_in_buf.extend(replay.drain(..));
                        missed = false;
                    } else if pty_in_buf.len() > before {
                        replay.extend(pty_in_buf.iter().skip(before).copied());
                    }''')
replay('D4','replay.iter().any(|b| matches!(*b, 10 | 13))')
bind('D5',a,'input = Input::Detaching;\n                            prefix','input = Input::Detaching;\n                            Vec::new()')
bind('D6',b,'                self.flush_nonblocking();','                let _ = self.stream.set_nonblocking(false);\n                self.flush_nonblocking();')
bind('D7',n,'match attach(layout, HELD) {','match attach(layout, HELD).or_else(|error| { if matches!(error, HoldError::Disconnected) { std::thread::sleep(Duration::from_millis(500)); attach(layout, HELD) } else { Err(error) } }) {')
bind('E1',n,'held.stop(GRACE + Duration::from_secs(10))','Held::contact(&layout, HELD)?.ok_or("gone")?.stop(GRACE + Duration::from_secs(10))')
bind('E2',n,'let ask = words == ["stop"];','let ask = words == ["stop"] && launch.terminal;')
bind('E3',n,'Ok(answer.trim().eq_ignore_ascii_case("y"))','Ok(answer.trim().is_empty() || answer.trim().eq_ignore_ascii_case("y"))')
bind('E4',n,'Held::contact(&layout, HELD)?.ok_or("no Rig is held here")?', 'Held::contact(&layout, HELD)?.or(Held::contact(&HoldLayout::new(home.root()), HELD)?).ok_or("no Rig is held here")?')
bind('E5',s,'stream.write_all(&[STOP])?;\n        let mut reply = [0];','stream.write_all(&[STOP])?;\n        if stream.peer_addr().is_ok() { return Ok(()); }\n        let mut reply = [0];')
bind('E6',b,'pty.kill_all();\n                phase = Killed;', 'phase = Killed;')
bind('E7',n,'Held::contact(&layout, HELD)?.ok_or("no Rig is held here")?', 'Held::contact(&HoldLayout::new(home.root()), HELD)?.or(Held::contact(&layout, HELD)?).ok_or("no Rig is held here")?',replace='When both terminals exist, stop the user workspace instead of the held terminal. No unrelated process signalling.')
replay('F1','missed')
bind('F2',ecs+'restore.rs','commands.spawn((call, Restored, Interrupted));','commands.spawn((call, Restored));')
bind('F3',ecs+'inbox.rs','let keeps = accepted || restored || exiting.is_some();','let keeps = !accepted && (restored || exiting.is_some());')
bind('F4',ecs+'inbox.rs','conversation.remove_aside(id);\n    }\n}', 'let _ = id;\n    }\n}')
bind('F5','crates/rig-memory/src/format.rs','entries: given(self.entries, "entries")?,','entries: given(self.entries, "entries")?.into_iter().filter(|e| !matches!(e.message.as_ref(), rig_core::completion::Message::User { .. })).collect(),')
bind('F6',ecs+'turn.rs','_ if cancelled => "was stopped before it finished",','_ if cancelled => "failed",')
bind('F7',ecs+'stage.rs','unsaved.as_ref().filter(|_| changes)', 'unsaved.as_ref().filter(|_| false)')
(out/'first.tsv').write_text('\n'.join(manifest)+'\n')

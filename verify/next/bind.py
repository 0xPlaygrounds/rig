from pathlib import Path
import difflib, subprocess
out=Path(__file__).parent
sha='d9efdc286c8981c91ffd7961ee8406a489d5c71c'
fresh={k:(s,t) for k,s,t in [x.split('\t') for x in (out.parent/'held/fresh.tsv').read_text().splitlines()]}
manifest=[]
def fault(k,path,*changes,desc=None,serious=False):
    if k.startswith('j'):
        s,t=fresh[k[:3]]
        if desc: t=desc
    else:
        s='serious' if serious else 'minor';t=desc
    src=subprocess.check_output(['git','show',sha+':'+path],text=True); dst=src
    for a,b in zip(changes[::2],changes[1::2],strict=True):
        assert dst.count(a)==1,(k,a,dst.count(a))
        dst=dst.replace(a,b)
    (out/(k+'.patch')).write_text(''.join(difflib.unified_diff(src.splitlines(True),dst.splitlines(True),'a/'+path,'b/'+path)))
    manifest.append('\t'.join([k,s,path,t]))
h='plugins/rig-workspaces/src/hold/'
n='crates/rig-cli/src/node.rs'; r='crates/rig-cli/src/run.rs'; p='crates/rig-harness-protocol/src/lib.rs'
s=h+'state.rs'; a=h+'attach.rs'; b=h+'holder.rs'; d=h+'detach.rs'; ecs='crates/rig-ecs/src/'
fault('j01',p,'return Ok(id);\n        }\n        let mut named', '''if let Some((alias, _)) = self.saved_sessions().into_iter().find(|(_,dir)| dir.name().ok().flatten().as_deref()==Some(wanted)) { return Ok(alias); }
            return Ok(id);
        }
        let mut named''')
fault('j02',p,'[id] => Ok(id.clone()),','[id, ..] => Ok(id.clone()),')
fault('j03',n,'args.push(home.find(named)?.to_string().into());','home.find(named)?; args.push((*named).into());')
fault('j04R',r,'Err(failure) => Ok((\n            current,\n            Some(format!("Could not switch sessions: {failure}.")),\n        )),','Err(_) => claim(home, Start::New, current.directory.as_deref()),',desc='An occupied switch silently starts a new session instead of keeping the current session for subsequent input.')
fault('j05',r,'let mut screen = Screen::new(&launch);','let original_session=claimed.id.clone(); let mut screen = Screen::new(&launch);','OsString::from(claimed.id.as_str())','OsString::from(original_session.as_str())')
fault('j06',n,'Ok(u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from))','Ok(ExitCode::SUCCESS)')
fault('j07',a,'stdout.write_all(&bytes)?;','if bytes.len()>8 { stdout.write_all(&bytes)?; }')
fault('j08',b,'*pending_bounce = None;\n                        if pty.size()', 'if pty.size()')
fault('j09',d,'self.single(&mut out);\n                out.push(byte);','let prefix = self.pressed.is_some(); self.single(&mut out);\n                if !prefix { out.push(byte); }')
fault('j10',a,'if terminate.load(Ordering::SeqCst) {','if terminate.load(Ordering::SeqCst) { std::mem::forget(raw_guard);')
fault('j11',b,r'pty_in_buf.extend(b"\x1b[201~");',r'pty_in_buf.extend(b"\x1b[201~\r");')
fault('j12',b,'pty_in_buf.extend(bytes);',r'''let mut bytes=bytes; if let Some(i)=bytes.iter().position(|c| matches!(*c,10|13)) && i+1<bytes.len() { bytes.remove(i); } pty_in_buf.extend(bytes);''')
fault('j13',b,'flush(queue, |bytes| pty.write_nonblocking(bytes))','flush(queue, |bytes| pty.write_nonblocking(bytes).map(|n| if n>0 && n<bytes.len() { 1 } else { n }))')
fault('j14',n,'Ok(Some(held)) if held.stopping => "stopping"','Ok(Some(held)) if held.stopping => "running"')
fault('j15',s,'for mut stream in self.stopping {','for mut stream in self.stopping.into_iter().take(1) {')
fault('j16',n,'Ok(answer.trim().eq_ignore_ascii_case("y"))','Ok(!answer.trim().is_empty())')
fault('j17',r,'if !left.heard {','if !left.heard || matches!(left.end, AgentEnd::Reload) {')
fault('j18',ecs+'inbox.rs','if aside.author.from.as_ref().is_none_or(|of| of == owner) {','if true {')
fault('j19',ecs+'restore.rs','#[derive(Serialize, Deserialize)]\n#[serde(tag = "state"', '#[derive(Serialize, Deserialize, Clone)]\n#[serde(tag = "state"', 'let owed = placed(&calls, &items);','''let mut owed = placed(&calls, &items);
    for i in 1..calls.len() {
        if let Some(first) = calls.iter().position(|(_,id)| *id == calls[i].1) { owed[i]=owed[first]; }
    }''','marks.get_mut(i?)?.take()?.1','marks.get(i?)?.as_ref()?.1.clone()')
fault('j20','crates/rig-memory/src/writer.rs','if retryable(&error) {\n                            Failure::pause','if retryable(&error) {\n                            log.pending.clear(); Failure::pause')
# Adaptive areas 4/6/4/7/6/1.
fault('kA1',n,'println!("{}", status(&home, &layout))','println!("{}", status(&home, &HoldLayout::new(home.root())))',desc='Status reads the workspace namespace even while a real node is running.')
fault('kA2',h+'paths.rs','let socket = fs::symlink_metadata(path)?;', 'let socket = fs::metadata(path)?;',desc='An individual socket alias selects the wrong holder despite distinct real held directories.',serious=True)
fault('kA3',n,'let layout = HoldLayout::new(home.root()).launcher();','let layout = HoldLayout::new(home.root().to_string_lossy().trim_end().to_string()).launcher();',desc='Distinct home names differing in final spaces collapse to one endpoint for commands.',serious=True)
fault('kA4',s,'Binding::acquire(layout, name)?;\n                    }\n                    return Ok(None);','return Err(HoldError::AlreadyHeld(name.to_owned()));\n                    }\n                    return Ok(None);',desc='A leftover but unlocked name file alone makes status report a busy owner after a crash.')
fault('kB1',p,'if name.as_deref() == Some(wanted) {','if name.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(wanted)) {',desc='Case-folded resume selects a different saved project instead of refusing an absent exact name.',serious=True)
fault('kB2',p,'let wanted = name_or_id.trim();','let wanted = name_or_id.split_whitespace().next().unwrap_or("");',desc='A multiword session name resolves to the first word and selects another project.',serious=True)
fault('kB3',r,'let staged = home.staged_for(&current.id);','let mut next=next; next.lock.take(); let staged = home.staged_for(&current.id);',desc='A successful switch releases the target lock even though the next agent is running.',serious=True)
fault('kB4',r,'let staged = home.staged_for(&current.id);','let mut next=next; next.directory=current.directory.clone(); let staged = home.staged_for(&current.id);',desc='A successful switch opens the destination session but keeps editing the old project.',serious=True)
fault('kB5',r,'AgentEnd::Refused(_) => false,','AgentEnd::Refused(_) => true,',desc='Refused resume commits a temporary fallback working directory before a successful start.',serious=True)
fault('kB6',p,'let text = fs::optional(fs::read_to_string(self.directory()))?;', 'let text = fs::read_to_string(self.directory()).ok();',desc='Unreadable saved project path treated as absent; resume executes in an unrelated invoking directory.',serious=True)
fault('kC1',n,'if !view {','if !launch.terminal {',desc='TTY input with redirected output can block on a secret prompt with no view.')
fault('kC2',n,'"missing RIG_SECRET_{name}; set it or start at a terminal"','"failed to start"',desc='Missing-secret start omits the actionable variable name.')
fault('kC3',n,'return show(&layout, Some(link));','return show(&layout, None);',desc='Initial interactive view drops the bound link and opens another owner after a launch-to-view handover.',serious=True)
fault('kC4',n,'if run.heard_ready() && run.took_screen() && !is_free(&run.lock()) {','if run.heard_ready() && !is_free(&run.lock()) {',desc='Status says running when the launcher is locked and ready but the terminal screen has not been taken.')
fault('kD1',b,'index != 0 || !client.question.is_empty()', 'index > 1 || !client.question.is_empty()',desc='The two newest views both receive a terminal query instead of just the newest.')
fault('kD2',b,'if launcher {\n                        client.input(&bytes);','if launcher {\n                        client.matched=0; client.input(&bytes);',desc='A split paste opener is not recognized, so disconnect leaves the next view inside the paste.')
fault('kD3',d,'if IGNORE.contains(&key) {','if IGNORE.contains(&key) { self.pressed=None;',desc='An enhanced release cancels the first press so two real presses never detach.')
fault('kD4',a,r'stdout.write_all(b"\x1b[?1049h\x1b[?2004h")?;',r'stdout.write_all(b"\x1b[?1049h")?;',desc='Before the first frame, terminal paste is not bracketed and lines can be submitted without Enter.',serious=True)
fault('kD5',a,'waiting.is_none() && input == Input::Open','input == Input::Open',desc='Forward fast keystrokes into the still-unconfigured terminal before input modes are acknowledged.')
fault('kD6',b,'self.question.clear();','self.question.clear(); data.push(27);',desc='An inactive mirror leaves a stray Escape instead of suppressing a terminal query completely.')
fault('kD7',a,'if !launcher && let Some(guard) = &mut raw_guard {','if let Some(guard) = &mut raw_guard {',desc='Program exit through the launcher skips the attaching terminal mode reset.')
fault('kE1',n,'Ok(answer.trim().eq_ignore_ascii_case("y"))','Ok(answer.trim().to_ascii_lowercase().starts_with(\'y\'))',desc='A response starting with y but not exactly y authorizes a stop.')
fault('kE2',n,'if ask && !launch.terminal {','if ask && !launch.terminal && !std::io::stdout().is_terminal() {',desc='Piped y silently authorizes stop when stdout alone is a terminal.')
fault('kE3',s,'if reply != [DONE] {','if false {',desc='Stop reports success for a malformed acknowledgement.')
fault('kE4',n,'held.stop(GRACE + Duration::from_secs(10))','held.stop(Duration::from_millis(100))',desc='CLI fails to wait for an ordinary graceful stop longer than one tenth second.')
fault('kE5',n,'["stop"] | ["stop", "--yes"] => {','["stop", ..] => {',desc='An unknown option such as --help after stop is treated as permission to terminate.')
fault('kE6',n,'let ask = words == ["stop"];','let ask = words == ["stop"] || launch.terminal;',desc='Explicit --yes still prompts on an interactive terminal.')
fault('kF1',ecs+'restore.rs','if !accepted && message.author == Author::user() {','if !accepted && message.author == Author::user() { conversation.remove_aside(mark.id); continue; }\n        if !accepted && message.author == Author::user() {',desc='User text caught during shutdown disappears instead of being handed back to the editor.',serious=True)
(out/'draw.tsv').write_text('\n'.join(manifest)+'\n')

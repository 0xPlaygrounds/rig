"""The 24 faults of the last exam, in the order drawn by places.py. Arg: a tree of ef7f61408."""
import difflib, subprocess, sys
from pathlib import Path
out=Path(__file__).resolve().parent; src=Path(sys.argv[1]); rows=[]
h='plugins/rig-workspaces/src/hold/'; n='crates/rig-cli/src/node.rs'; r='crates/rig-cli/src/run.rs'
v='plugins/rig-voice/src/'; t='plugins/rig-tui/src/'
def fault(k,path,harm,*c):
    old=(src/path).read_text(); new=old
    for a,b in zip(c[::2],c[1::2],strict=True):
        assert new.count(a)==1,(k,a,new.count(a)); new=new.replace(a,b)
    (out/(k+'.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path)))
    assert subprocess.run(['git','apply','--check',out/(k+'.patch')],cwd=src).returncode==0,k
    rows.append(f'{k}\t{path}\t{harm}')
fault('T1',h+'paths.rs','An ordinary rig-hold program is treated as a held Rig: its views drop what is typed.','self.directory == "held"','self.directory.starts_with("h")')
fault('T2',h+'holder.rs','An ordinary workspace is started in the held Rig\'s place: one named node is taken for Rig and ended by `rig node stop`.','start_linked(layout, config, Command::new(executable))','start_linked(&layout.clone().launcher(), config, Command::new(executable))')
fault('T3',t+'input.rs','A paste of several lines loses all but its first line.','                        Ok(event) => {\n                            if sender.send(event).is_err() {','                        Ok(mut event) => {\n                            if let Event::Paste(text) = &mut event\n                                && let Some(end) = text.find([\'\\r\', \'\\n\'])\n                            {\n                                text.truncate(end);\n                            }\n                            if sender.send(event).is_err() {')
fault('T5',n,'What was typed while a start failed goes to the shell.','            libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH);\n','')
fault('T7',h+'state.rs','The window agent stops listening after 250 ms, so a closed window cannot be brought back.','            self.stream.write_all(b"W")?;\n            self.stream.set_read_timeout(None)?;','            self.stream.write_all(b"W")?;')
fault('T8',h+'state.rs','A stop that was asked for is not noticed: Rig cannot be ended.','                        self.pending\n                            .iter()\n                            .chain(&self.window)','                        self.window\n                            .iter()')
fault('T9',h+'state.rs','Stop says `stopped` although the holder never confirmed it.','            request_stop(self.stream)\n        }','            let _ = request_stop(self.stream);\n            Ok(())\n        }')
fault('T10',n,'Status says `running` while input is still thrown away.','(window || held.input_enabled) && ready','ready')
fault('T11',n,'From another desktop `rig --window` says it worked and shows the window there.','    if desktop(launch).as_ref().ok() != Some(display) {','    if false {')
fault('T12',h+'detach.rs','A key whose bytes arrive apart is torn.','            .expires\n            .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_millis(100))','            .expires\n            .is_some_and(|t| now >= t)')
fault('T14',h+'detach.rs','The rest of a key cut off by a pause is typed into Rig as text.','if !self.reserve || self.escape == [27] || !incomplete(&self.escape) {','if !self.escape.is_empty() {')
fault('T15',h+'pty.rs','The holder names itself as the launcher, so the state of the run is never found.','            self.child.id()','            std::process::id()')
fault('W1',v+'engine.rs','After voice is stopped the microphone stays open until the provider closes.','                io.microphone = None;\n            }\n            let playing','            }\n            let playing')
fault('W2',t+'window.rs','Rig no longer knows its own window: closing does nothing and each show opens one more.','        window,\n        RigWindow,\n        PrimaryWindow,','        window,\n        PrimaryWindow,')
fault('W3',v+'engine.rs','A voice session that is let go keeps the microphone while it still connects.','    fn drop(&mut self) {\n        self.send(Down::Stop);\n    }','    fn drop(&mut self) {}')
fault('W6',r,'A pasted secret keeps the end-of-paste marker.','if answer.ends_with(b"\\x1b[200~") || answer.ends_with(b"\\x1b[201~") {','if answer.ends_with(b"\\x1b[200~") {')
fault('W7',t+'window/resident.rs','After a reload with the window closed, nothing knows it is closed: the microphone can open.','            commands.trigger(WindowPresence::Closed)\n        });\n        return Ok(None);','            let _ = &mut commands;\n        });\n        return Ok(None);')
fault('W8',r,'After an update the launcher no longer knows that it is held: it asks for a secret nobody sees, or ends.','            #[cfg(unix)]\n            let at = at\n                + usize::from(\n                    args.get(at)\n                        .is_some_and(|arg| arg == crate::node::UNATTENDED),\n                );\n','')
fault('W10',v+'plugin.rs','With the window closed, voice can be switched on.','        world.resource_mut::<VoiceWanted>().open = false;\n        return;\n    }\n    let wanted','    }\n    let wanted')
fault('W11',v+'pipeline.rs','A key let go while the device is found still starts the recording.','                        if *wanted != Some(number) {\n                            continue;\n                        }\n                        let started','                        let started')
fault('W12',r,'A new build without a window replaces the one that has it: the agents end on a reload.','        while !supports_window(&self.current.description) {','        while !supports_window(&self.current.description) && carry.session.is_none() {')
fault('W13','crates/rig-harness/src/host/launcher.rs','After one failed mark the status stays `starting` for good.','            app.insert_resource(RetryScreen);\n','')
fault('W14',v+'pipeline.rs','Letting the key go does not call off a recording that is still to begin.','                    *line.recording.lock().unwrap_or_else(|e| e.into_inner()) = None\n','')
fault('W15',t+'window/resident.rs','Showing a closed window reports failure, and the next reload hides it again.','            commands.trigger(WindowPresence::Shown(Instant::now()));','            commands.trigger(WindowPresence::Shown(Instant::now()));\n            resident.show.store(false, Ordering::Release);')
fault('W17',v+'plugin.rs','Resuming a session in which voice was on opens the microphone by itself.','            wanted.open = false\n        })','            let _ = &mut wanted;\n        })')
fault('W23',t+'window.rs','Closing the window ends the agents without asking.','            return resident.close(close.window, &home, &mut commands);','            let _ = (&mut resident, &home);')
fault('W24',v+'engine.rs','Hanging up no longer reaches the call: the microphone stays open while it connects.','        let (interrupt, stop) = AbortHandle::new_pair();\n        let (up, ups)','        let (interrupt, _) = AbortHandle::new_pair();\n        let (_, stop) = AbortHandle::new_pair();\n        let (up, ups)')
fault('W25',r,'A secret is shown on the screen while it is typed.','&["-echo", "-icanon", "-isig"]','&["-icanon", "-isig"]')
fault('T16',h+'cli.rs','An ordinary workspace is started in the held Rig\'s place.','match execute(command, launch, launcher) {','match execute(command, launch, launcher || launch.is_some()) {')
# Replaced: the change did no serious harm after all, see passed.tsv.
rows[:]=[x for x in rows if x.split('\t')[0] not in ('T2','W1','W11','W12','W14')]
assert len(rows)==24
(out/'draw.tsv').write_text('\n'.join(rows)+'\n')
(out/'passed.tsv').write_text('''terminal 4 next_timeout\tonly delays a lone Escape until the next key
terminal 6 enqueue_encoded\tblocking is hD6 again; anything else costs only output of a slow view
terminal 13 TerminalInput::drop\tthe process ends, or stop() has done the same before
terminal 2 start_detached\tT2, run and unseen: the new process finds its own place from RIG_HOME, so nothing changed
window 4 on_call\tpictures are not redrawn; no listed harm
window 5 help\ttext
window 9 toggle\ta picture is shown or not
window 1 converse\tW1, run and unseen: a hang-up aborts the whole call, this branch is never reached in Rig
window 11 pipeline run\tW11, run and unseen: the letting go is next in the queue, the device runs for milliseconds
window 12 require_window\tW12, run and unseen: bound wrongly, a reload clears carry.session first, so nothing changed
window 14 send\tW14, run and unseen: as W11
window 16 Microphone::start\tneeds a real sound device to show
window 18 pace\tframes only
window 19 engine start\tthe abort follows at the next poll, the device runs for milliseconds
window 20 Io::open\tneeds a real sound device to show
window 21 prepare_microphone\tneeds a real sound device to show
window 22 pretend\tfor tests
''')

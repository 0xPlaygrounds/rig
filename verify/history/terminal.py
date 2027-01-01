"""Linux adapter for generated histories. No shell interprets terminal bytes."""
import errno
import fcntl
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import socket
import subprocess as sp
import termios
import threading
import time

from model import ATOMS, Model, Violation, check, require

RIG = Path(os.environ.get('HELD_BIN', 'target/debug')).resolve()/'rig'
HOLD = RIG.with_name('rig-hold')


def await_(probe, seconds=3):
    end = time.monotonic()+seconds
    while not (found := probe()) and time.monotonic()<end:
        time.sleep(.01)
    return found


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ')[-1][0] not in 'ZX'
    except (FileNotFoundError, ProcessLookupError):
        return False


def parent(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().split(') ')[-1].split()[1])


class Client:
    def __init__(self, lab, argv, tty):
        self.master = None
        self.data = bytearray()
        if tty:
            self.master, self.slave = pty.openpty()
            self.orig = termios.tcgetattr(self.slave)
            termios.tcsetwinsize(self.slave, (30,100))
            stdin = stdout = self.slave
        else:
            stdin,stdout = sp.DEVNULL,sp.PIPE
        self.p=sp.Popen(argv, env=lab.env, cwd=lab.lab, stdin=stdin, stdout=stdout, stderr=sp.STDOUT)
        lab.clients.append(self)

    def read(self):
        fd=self.master if self.master is not None else self.p.stdout.fileno()
        while select.select([fd],[],[],0)[0]:
            block=os.read(fd,65536)
            if not block:
                break
            self.data.extend(block)
        return bytes(self.data)

    def until(self, token):
        if not await_(lambda: token in self.read()):
            raise Violation('terminal-output',token,self.data[-260:])

    def send(self, data):
        check('view-active',None,self.p.poll())
        os.write(self.master,data)

    def exit(self, rule, seconds=3):
        if not await_(lambda: self.p.poll() is not None,seconds):
            raise Violation(rule,'exited',self.read()[-220:])
        return self.p.returncode

    def shell(self):
        check('restore-tty', self.orig,termios.tcgetattr(self.slave))
        if select.select([self.slave],[],[],.015)[0]:
            check('shell-input',b'',os.read(self.slave,4096))

    def dispose(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait(timeout=3)
        if self.master is not None:
            os.close(self.master)
            os.close(self.slave)
        else:
            self.p.stdout.close()


class Terminal:
    def __init__(self, path, disk=None):
        self.lab=path
        path.mkdir()
        self.home=path/'home'
        if disk:
            self.home.symlink_to(disk,target_is_directory=True)
        self.home.mkdir(exist_ok=True)
        self.disk=disk
        self.env=dict(HOME=str(path),RIG_HOME=str(self.home),RIG_SOURCE=str(Path.cwd()),
                      HISTORY=str(path),PATH=os.environ['FIXTURE']+':/usr/bin:/bin',
                      FIXTURE=os.environ['FIXTURE'],SCRIPTED_AGENT=os.environ['SCRIPTED_AGENT'],
                      TERM='xterm-256color',LANG='C.UTF-8')
        self.rig=path/'rig'
        try:
            os.link(RIG,self.rig)
        except OSError:
            shutil.copy2(RIG,self.rig)
        self.m=Model()
        self.clients=[]
        self.view=self.pending=self.asked=None
        self.gate=''
        self.pid=0
        self.events=path/'events'
        self.events.touch()
        self.event_offset=0
        for number,name in enumerate(('oak','elm','oak tree','1'),1):
            session=self.home/'sessions'/str(number)
            session.mkdir(parents=True)
            (session/'saved').touch()
            (session/'name').write_text(name)
            project=self.lab/name
            project.mkdir()
            (session/'directory').write_text(str(project))

    def cleanup(self):
        if hasattr(self,'run') and self.run.exists():
            self.run.chmod(0o700)
        for client in self.clients:
            client.dispose()
        # Descendants can outlive every process that Python directly spawned.
        token=b'HISTORY='+os.fsencode(self.lab)
        for _ in range(2):
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    if token in (proc/'environ').read_bytes().split(b'\0'):
                        os.kill(int(proc.name),signal.SIGKILL)
                except OSError:
                    pass
        if self.disk:
            for path in self.disk.iterdir():
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()

    def command(self,*args):
        return sp.run([self.rig,'node',*args],env=self.env,cwd=self.lab,stdin=sp.DEVNULL,
                      stdout=sp.PIPE,stderr=sp.PIPE,timeout=4)

    def status(self):
        return self.command('status').stdout.decode().strip()

    def expect(self,status):
        if status=='running' and (self.lab/'old').exists():
            status='starting'
        check('status',status,self.status())

    def event(self, name, exclude=0):
        def lookup():
            for line in reversed(self.events.read_bytes()[self.event_offset:].decode().splitlines()):
                phase,pid,session,run,cwd=line.split('\t')
                if phase==name and int(pid)!=exclude and (name=='enter' or int(pid)==self.pid):
                    return int(pid),session,Path(run),Path(cwd)
        found=await_(lookup)
        if not found:
            raise Violation('agent-'+name, 'event', [p.read()[-160:] for p in self.clients])
        return found

    def born(self, old=0):
        self.pid,session,self.run,cwd=self.event('enter',old)
        self.launcher=int(self.run.name)
        self.holder=parent(self.launcher)
        if self.m.writer:
            check('session', self.m.writer, session)
        else:
            check('new-session',False,session in '1234' and len(session)==1)
            self.m.writer=session
        named={'1':'oak','2':'elm','3':'oak tree','4':'1'}
        if session in named:
            check('project', self.lab/named[session], cwd)
        self.ledger=self.lab/f'input-{self.pid}'
        self.m.text=b''

    def reached(self):
        self.event('ready',self.old_pid)
        self.m.ready=True
        if self.view:
            self.view.until(f'VIEW:{self.pid}'.encode())
        elif self.pending:
            check('start-result',0,self.pending.exit('start-result'))
        self.pending=None
        self.gate=''
        # An attended start says `running` once the launcher has opened input, within its next poll.
        await_(lambda:self.status()!='starting',1)
        self.expect('running')

    def verify(self):
        if self.gate or not self.m.owner:
            return
        check('agent-survives',True,live(self.pid))
        self.expect(self.m.status)
        agents={int(line.split('\t')[1]) for line in self.events.read_text().splitlines()
                if line.startswith('enter\t')}
        check('live-writer', {self.pid}, {pid for pid in agents if live(pid)})
        lock=self.home/'sessions'/self.m.writer/'launcher.lock'
        with lock.open('a') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise Violation('writer-lock','held','free')
        self.bytes()

    def bytes(self):
        if self.m.ready and self.ledger.stat().st_size < len(self.m.text):
            await_(lambda:self.ledger.stat().st_size>=len(self.m.text),.6)
        check('input' if self.m.ready else 'before-ready',self.m.text,self.ledger.read_bytes())

    def start(self, attached, target, gate, race=False):
        self.old_pid=self.pid
        self.event_offset=self.events.stat().st_size
        session={'oak':'1','elm':'2','oak tree':'3'}.get(target,target)
        self.m.start(session)
        self.gate=gate
        if gate:
            (self.lab/gate).touch()
        if gate=='early-mode':
            (self.lab/'before-ready').touch()
        argv=[self.rig,'node','start']+(['-r',target] if target else [])
        client=Client(self,argv,attached)
        if race:
            other=Client(self,argv,attached)
            if not await_(lambda:client.p.poll() not in (0,None) or other.p.poll() not in (0,None)):
                raise Violation('exclusive-start','one loser','both stayed')
            if client.p.returncode not in (None,0):
                client,other=other,client
            check('exclusive-start',True,other.exit('exclusive-start')!=0)
        self.pending=client
        if attached:
            self.view=client
            self.m.present()
        if gate=='gate':
            check('build-reached',True,bool(await_((self.lab/'builds').exists)))
            return
        self.born(self.old_pid)
        if gate in ('early-mode','before-ready'):
            self.event('screen', self.old_pid)
            if self.view:
                self.view.until(b'\x1b[?2004h')
            if gate=='early-mode':
                self.view.until(f'VIEW:{self.pid}'.encode())
        if not gate:
            self.reached()

    def open(self):
        require(self.m.owner and self.m.ready)
        old=self.view
        self.view=Client(self,[self.rig,'node','attach'],True)
        self.view.until(f'VIEW:{self.pid}'.encode())
        self.m.present()
        if old:
            old.exit('takeover')
            old.shell()

    def focus(self):
        if not self.view:
            self.open()

    def close(self):
        self.focus()
        self.view.send(b'\x1c\x1c')
        check('detach',0,self.view.exit('detach'))
        self.view.shell()
        self.view=None

    def stop(self):
        require(self.m.owner and self.m.ready)
        out=self.command('stop','--yes')
        check('confirmed-stop',0,out.returncode)
        check('ended',False,live(self.pid))
        if self.view:
            self.view.exit('view-ended')
            self.view.shell()
        self.view=None
        self.m.end()
        self.expect('none')

    def advance(self, op, *args):
        if op=='start':
            self.start(*args)
        elif op=='race':
            self.start(args[1],args[0],'',True)
        elif op=='status':
            if self.gate=='gate':
                # The build stays in the caller's window. Nothing is held, and the caller is told so.
                self.expect('none')
                check('build-says-so',True,bool(await_(lambda:b'Not yet in the background' in self.pending.read(),1)))
            else:
                self.expect(self.m.status)
        elif op=='stop-building':
            require(self.gate=='gate')
            check('stoppable-build',0,self.command('stop','--yes').returncode)
            check('build-goes-on',None,self.pending.p.poll())
        elif op=='interrupt':
            require(self.gate=='gate')
            self.pending.p.send_signal(signal.SIGINT)
            self.pending.exit('cancel-build')
            self.expect('none')
            self.gate=''
            self.m.end()
        elif op=='release':
            require(self.gate)
            (self.lab/'before-ready').unlink(missing_ok=True)
            (self.lab/self.gate).unlink(missing_ok=True)
            if self.gate=='gate':
                self.born(self.old_pid)
            if hasattr(self,'denied'):
                self.event('ready',self.old_pid)
            else:
                self.reached()
        elif op=='deny':
            require(self.gate in ('before-screen','before-ready'))
            self.denied=args[0]
            if self.denied=='space':
                require(self.disk)
                info=os.statvfs(self.disk)
                require(info.f_blocks*info.f_frsize<=16*1024*1024 and info.f_files<=4096)
                fill=self.disk/'filler'
                fill.mkdir()
                try:
                    for i in range(info.f_files+1):
                        (fill/str(i)).touch()
                except OSError as error:
                    if error.errno!=errno.ENOSPC:
                        raise
                else:
                    raise Invalid()
            else:
                self.run.chmod(0o500)
        elif op=='restore':
            require(hasattr(self,'denied') and not (self.lab/self.gate).exists())
            if self.denied=='space':
                shutil.rmtree(self.disk/'filler')
            else:
                self.run.chmod(0o700)
            if not await_(lambda:self.status()=='running' or not live(self.pid),1.5):
                marks=[k for k in ('screen','ready') if (self.run/k).exists()]
                raise Violation('recover-'+self.gate,'running or ended',(self.status(),marks))
            if live(self.pid):
                self.reached()
            else:
                self.m.end()
                self.gate=''
        elif op in ('open','close','stop'):
            getattr(self,op)()
        elif op=='input':
            self.focus()
            atom=ATOMS[args[0]]
            self.view.send(atom)
            self.m.send(self.m.current,atom)
            if not self.m.ready:
                time.sleep(.12)
            self.bytes()
        elif op=='part':
            self.focus()
            key,n,pause,end=args
            atom=ATOMS[key]
            prior=self.m.text
            self.view.send(atom[:n])
            time.sleep(pause/1000)
            if end=='finish':
                self.view.send(atom[n:])
                self.m.send(self.m.current,atom)
                self.bytes()
            else:
                if end=='die':
                    self.view.p.kill()
                    self.view.exit('death')
                    self.view=None
                self.open()
                # Accept a closed prefix of a paste, but no torn delimiter or key.
                actual=self.ledger.read_bytes()
                choices=[prior]
                if n==1 and pause>=100 and atom[:1]==b'\x1b':
                    choices.append(prior+b'\x1b')  # By then it is an Escape key.
                if key==7 and n>=6:
                    choices.append(prior+atom[:min(n,len(atom)-6)]+atom[-6:])
                if actual not in choices:
                    raise Violation('incomplete-key',choices,actual)
                self.m.text=actual
                self.advance('input',0)
        elif op=='resize':
            self.focus()
            size=tuple(args)
            termios.tcsetwinsize(self.view.master,size)
            self.view.p.send_signal(signal.SIGWINCH)
            with open(f'/proc/{self.pid}/fd/0','rb',buffering=0) as slave:
                await_(lambda:termios.tcgetwinsize(slave)==size,.7)
                check('resize',size,termios.tcgetwinsize(slave))
        elif op in ('ask','refuse'):
            require(self.m.ready)
            self.asked=Client(self,[self.rig,'node','stop'],True)
            self.asked.until(b'[y/N]')
            self.m.pending_stop=self.m.owner
            if op=='refuse':
                self.advance('answer',*(args or ('n',)))
        elif op=='answer':
            require(self.asked)
            self.asked.send(args[0].encode()+b'\n')
            code=self.asked.exit('answered')
            if self.m.pending_stop!=self.m.owner and args[0]=='y':
                check('late-answer',True,code!=0)
            self.asked=None
        elif op=='unknown':
            require(not self.m.owner)
            out=self.command('start','-r',args[0])
            check('unknown-name',(True,'none'),(out.returncode!=0,self.status()))
            check('unknown-started',b'',self.events.read_bytes())
        elif op=='twin':
            require(self.m.ready)
            mine=self.env['RIG_HOME']
            self.env['RIG_HOME']=mine+' '
            Path(mine+' ').mkdir(exist_ok=True)
            try:
                check('twin-status','none',self.status())
                check('twin-stop',True,self.command('stop','--yes').returncode!=0)
                other=Client(self,[self.rig,'node','attach'],True)
                check('twin-attach',True,other.exit('twin-attach')!=0)
            finally:
                self.env['RIG_HOME']=mine
        elif op=='flood':
            require(self.m.ready)
            self.focus()
            data=b'\x1b[200~pay\n'+b'x'*args[0]+b'\x1b[201~'
            os.kill(self.pid,signal.SIGSTOP)
            view=self.view
            writer=threading.Thread(target=lambda:[os.write(view.master,data[i:i+2048]) for i in range(0,len(data),2048)],daemon=True)
            writer.start()
            time.sleep(.3)
            os.kill(self.pid,signal.SIGCONT)
            self.m.send(self.m.current,data)
            await_(lambda:self.ledger.stat().st_size>=len(self.m.text),3)
            time.sleep(.1)
            got=self.ledger.read_bytes()
            if got!=self.m.text:
                raise Violation('flood',(len(self.m.text),1),(len(got),got.count(b'pay\n')))
        elif op=='stale':
            require(self.m.ready==(args[0]=='launcher'))
            # The launcher still waits to promote the dead agent's build: another holds the lock.
            if args[0]=='agent':
                self.start(False,'','before-ready')
                with (self.home/'bin/lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    (self.lab/'before-ready').unlink()
                    self.event('ready',self.old_pid)
                    time.sleep(.15)
                    os.kill(self.pid,signal.SIGKILL)
                    check('agent-died',True,bool(await_(lambda:not live(self.pid))))
                    time.sleep(.4)
                    check('dead-ready',False,self.status()=='running')
                self.gate=''
            else:
                os.kill(self.launcher,signal.SIGKILL)
                await_(lambda:not live(self.launcher))
                check('dead-ready',False,self.status()=='running')
            self.m.end()
        elif op=='fallback':
            require(not self.m.owner)
            (self.home/'bin').mkdir(exist_ok=True)
            shutil.copy2(Path(os.environ['FIXTURE'])/'agent',self.home/'bin/good')
            (self.lab/'old').touch()
            self.old_pid=self.pid
            self.event_offset=self.events.stat().st_size
            self.m.start('')
            self.view=Client(self,[self.rig,'node','start'],True)
            self.m.present()
            self.born(self.old_pid)
            self.view.until(f'VIEW:{self.pid}'.encode())
            self.m.ready=True
            time.sleep(1)
        elif op=='program':
            require(self.m.ready)
            self.focus()
            atom=ATOMS[args[0]]
            (self.lab/'next').write_text('program')
            (self.lab/'next').replace(self.lab/'action')
            self.view.until(b'PROGRAM')
            self.view.send(atom)
            self.m.send(self.m.current,atom)
            await_(lambda:self.ledger.stat().st_size>=len(self.m.text),.6)
            check('program-input',self.m.text,self.ledger.read_bytes())
            if args[1]:
                (self.lab/'no-mouse').touch()
            (self.lab/'program-done').touch()
            self.event('back')
            time.sleep(.05)
        elif op=='transition':
            self.focus()
            n,delay=args
            (self.lab/'before-ready').touch()
            self.old_pid=self.pid
            self.event_offset=self.events.stat().st_size
            self.m.ready=False
            (self.lab/'next').write_text('reload')
            (self.lab/'next').replace(self.lab/'action')
            self.born(self.old_pid)
            self.event('screen',self.old_pid)
            self.expect('starting')
            atom=ATOMS[-1]
            self.view.send(atom[:n])
            time.sleep(delay/1000)
            (self.lab/'before-ready').unlink()
            self.reached()
            self.view.send(atom[n:])
            await_(lambda:self.ledger.stat().st_size>=len(atom),.6)
            # Once open, input stays open across a reload, and a paste stays whole.
            check('cross-ready',atom,self.ledger.read_bytes())
            self.m.text=atom
        elif op=='restart':
            require(self.m.ready)
            action=args[0]
            if action=='switch':
                self.m.writer='1' if self.m.writer!='1' else '2'
                action+=' '+self.m.writer
            if action=='update':
                replacement=self.lab/'updated'
                shutil.copy2(RIG,replacement)
                replacement.replace(self.rig)
                action='reload'
            self.old_pid=self.pid
            self.event_offset=self.events.stat().st_size
            self.m.ready=False
            temp=self.lab/'next'
            temp.write_text(action)
            temp.replace(self.lab/'action')
            self.born(self.old_pid)
            check('previous-writer',False,live(self.old_pid))
            self.reached()
            if args[0]=='update':
                check('new-launcher',True,Path(f'/proc/{self.launcher}/exe').samefile(self.rig))
        elif op in ('pause','kill'):
            require(self.m.ready)
            who=args[0]
            if who=='view':
                self.focus()
            pid={'agent':self.pid,'launcher':self.launcher,'holder':self.holder,
                 'view':self.view.p.pid if self.view else None}[who]
            if op=='pause':
                os.kill(pid,signal.SIGSTOP)
                try:
                    time.sleep(.025)
                    self.expect('not answering' if who=='holder' else 'running')
                finally:
                    os.kill(pid,signal.SIGCONT)
            else:
                os.kill(pid,signal.SIGKILL)
                if who=='view':
                    self.view.exit('kill-view')
                    self.view=None
                    self.open()
                else:
                    if not await_(lambda: not any(map(live,[self.pid,self.launcher,self.holder])),3):
                        raise Violation('unowned-'+who,'all ended',self.status())
                    self.m.end()
                    self.expect('none')
        elif op=='old':
            require(not self.m.owner)
            held=self.home/'held'
            held.mkdir(mode=0o700)
            if args[0]=='socket':
                for name in ('node.ctl','term-node.sock'):
                    with socket.socket(socket.AF_UNIX) as sock:
                        sock.bind(str(held/name))
            elif args[0]=='lock':
                (held/'node.lock').touch()
            else:
                old=self.home/'run/9999999'
                old.mkdir(parents=True)
                for name in ('ready','screen','lock'):
                    (old/name).touch()
            self.expect('none')
        elif op=='ordinary':
            self.other=Client(self,[HOLD,'run','tool','--','sh','-c',
                'stty raw -echo; touch alive; exec cat > ordinary'],False)
            check('ordinary-start',True,bool(await_((self.lab/'alive').exists)))
            self.view=Client(self,[HOLD,'attach','tool'],True)
            check('ordinary-attached',True,bool(await_(lambda:termios.tcgetattr(self.view.slave)!=self.view.orig)))
        elif op=='return':
            require(hasattr(self,'other'))
            prefix,amount=args
            tail=b'shell\n'*amount
            if prefix==0:
                self.view.send(b'\x1c\x1c'+tail)
            else:
                self.view.p.send_signal(signal.SIGSTOP)
                time.sleep(.03)
                if prefix==1:
                    self.view.p.terminate()
                else:
                    self.other.p.terminate()
                self.view.send(tail)
                self.view.p.send_signal(signal.SIGCONT)
            self.view.exit('ordinary-return')
            self.view.shell()
        else:
            raise Invalid()

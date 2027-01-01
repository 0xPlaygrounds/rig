import os, pathlib, subprocess, tempfile
from pathlib import Path
rig = Path('target/debug/rig').resolve()
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    lab=Path(tmp)
    home=lab/'home'
    env=dict(HOME=tmp,PATH=os.environ['FIXTURE']+':/usr/bin:/bin',TERM='xterm',RIG_HOME=str(home),RIG_SOURCE=str(Path.cwd()),HISTORY=tmp,FIXTURE=os.environ['FIXTURE'],SCRIPTED_AGENT=os.environ['SCRIPTED_AGENT'])
    def node(*args):
        return subprocess.run([rig,'node',*args],env=env,cwd=lab,stdin=subprocess.DEVNULL,timeout=10)
    try:
        node('start').check_returncode()
        print((lab/'events').read_text())
    finally:
        for p in [lab/'builds',home/'build.log',*home.glob('run/*/*.log'),*home.glob('sessions/*/*.log')]:
            if p.is_file(): print(p,p.read_text()[-1200:])
        node('status')
        node('stop','--yes')

"""Two real terminal launches per measurement, using frozen builds and a fresh home."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import time
from terminal import Terminal


def sample(pkg):
    procs={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            exe=Path(os.readlink(p/'exe'))
            if pkg not in exe.parents:
                continue
            cmd=(p/'cmdline').read_bytes().split(b'\0')
            if exe.name!='rig':
                role='agent'
            elif cmd[1:3]==[b'node',b'serve']:
                role='daemon'
            elif cmd[1:2]==[b'--notify-ready-v2']:
                role='holder'
            elif cmd[1:2]==[b'--held-unattended']:
                role='owner'
            else:
                role='launcher'
            fields=(p/'stat').read_text().rsplit(')',1)[1].split()
            ticks=int(fields[11])+int(fields[12])
            mem={s.split(':')[0]:int(s.split()[1]) for s in (p/'smaps_rollup').read_text().splitlines()[1:] if s.startswith(('Rss:', 'Pss:'))}
            procs[p.name]=(role,ticks,mem['Pss'],mem['Rss'])
        except (PermissionError,FileNotFoundError,ProcessLookupError):
            continue
    return procs


def measure(source,nodes):
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='cost.') as tmp:
        pkg=Path(tmp)
        shutil.copytree(source,pkg,copy_function=os.link,dirs_exist_ok=True)
        a=Terminal(pkg,measure=True)
        b=Terminal(pkg,measure=True)
        try:
            time.sleep(3)
            first=sample(pkg)
            print('PROCESSES', first,flush=True)
            roles=[v[0] for v in first.values()]
            assert roles.count('agent')==2 and roles.count('launcher')==2 and roles.count('daemon')==int(nodes)
            assert roles.count('holder')==roles.count('owner')==2*int(nodes)
            start=time.monotonic()
            time.sleep(20)
            second=sample(pkg)
            dt=time.monotonic()-start
            assert first.keys()==second.keys()
            def stats(keys):
                return dict(pss_mib=round(sum(second[k][2] for k in keys)/1024,2),
                            rss_mib=round(sum(second[k][3] for k in keys)/1024,2),
                            cpu_pct=round(100*sum(second[k][1]-first[k][1] for k in keys)/os.sysconf('SC_CLK_TCK')/dt,3))
            result=dict(cold_ms=round(a.ready*1000,1),warm_ms=round(b.ready*1000,1),**stats(first))
            if nodes:
                for role in ('daemon','owner','holder'):
                    result[role]=stats([k for k in first if first[k][0]==role])
            return result
        finally:
            if nodes:
                sp.run([pkg/'run','stop-all'],timeout=40,check=True)
            if not nodes:
                for child in (a,b):
                    os.kill(child.pid,15)
            assert b.close()
            assert a.close()
            (pkg/'home/scripted-url').unlink(missing_ok=True)


samples={'plain':[], 'nodes':[]}
for order in (['plain','nodes'],['nodes','plain'],['plain','nodes'],['nodes','plain']):
    for mode in order:
        sample_result=measure(Path(sys.argv[1])/mode,mode=='nodes')
        samples[mode].append(sample_result)
        print('SAMPLE',mode,json.dumps(sample_result),flush=True)
for mode,runs in samples.items():
    print('MEDIAN',mode,json.dumps({key:statistics.median(row[key] for row in runs) for key in runs[0] if not isinstance(runs[0][key],dict)}))

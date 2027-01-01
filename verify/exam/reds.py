"""For each fault: suites red 3/3 with the first failing line of each, and the model's catch."""
import glob, re, sys
from collections import defaultdict
root=sys.argv[1]; runs=defaultdict(lambda: defaultdict(list)); where={}
for p in glob.glob(root+'/old-*/results.tsv'):
    d=p.rsplit('/',1)[0]
    for l in open(p):
        k,s,t,rc,_=l.split('\t'); runs[k][s].append(int(rc)); where[k]=d
for k in sorted(runs):
    if k=='baseline': print('baseline',{s:set(v) for s,v in runs[k].items()}); continue
    row=[]
    for s,v in runs[k].items():
        bad=sum(x!=0 for x in v)
        if not bad: continue
        text=open(f'{where[k]}/{k}-{s}-1.log',errors='replace').read()
        if s in('holder','cli','core'): hit=sorted({m.split('::')[-1] for m in re.findall(r"thread '([^']+)'.*panicked",text)})[:5]
        else: hit=[x[:110] for x in text.splitlines() if re.match(r'FAIL|AssertionError|TimeoutError|RuntimeError|Traceback .*',x) and not x.startswith('Trace')][:3]
        row.append(f'{s} {bad}/{len(v)} {hit}')
    print(k,' | '.join(row) or '-')
